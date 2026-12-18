from std.math import cos, sin
from std.utils.numerics import inf

from max.algorithm import parallelize

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
)
from magma.autograd.attributes import AttributeVector


struct ROPE:
    """Rotary Position Embedding (half-split / Llama convention) op.

    Applies 2D rotary rotations to the trailing `(T, D)` dimensions of any
    floating-point tensor of rank >= 2 with even `D`:

    $$y_{t, i} = x_{t, i} \\cos\\theta_{t, i} - x_{t, i + D/2} \\sin\\theta_{t, i}$$
    $$y_{t, i + D/2} = x_{t, i} \\sin\\theta_{t, i} + x_{t, i + D/2} \\cos\\theta_{t, i}$$

    where $\\theta_{t, i} = (t + \\text{offset}) \\cdot \\text{base}^{-2i / D}$.
    """

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        comptime if dt.is_floating_point():
            comptime rank = t1_shape.rank()
            comptime assert rank >= 2, "OP.ROPE requires rank >= 2"
            comptime seq_len = t1_shape[rank - 2]
            comptime head_dim = t1_shape[rank - 1]
            comptime assert head_dim % 2 == 0, "OP.ROPE requires even head_dim"
            comptime half_d = head_dim // 2
            comptime total_rows = t1_shape.num_elements() // head_dim
            comptime acc_dt = accum_dtype[dt]()

            comptime base_attr = attributes["base"]
            comptime base: Float64 = (
                base_attr.value().to_scalar[
                    DType.float64
                ]() if base_attr else 10000.0
            )
            comptime offset_attr = attributes["offset"]
            comptime offset: Int = (
                offset_attr.value().to_int() if offset_attr else 0
            )

            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def work(row: Int) {imm res_ptr, imm t1_ptr}:
                var pos = Float64((row % seq_len) + offset)
                var base_idx = row * head_dim
                for i in range(half_d):
                    var inv_freq = 1.0 / (
                        base ** (2.0 * Float64(i) / Float64(head_dim))
                    )
                    var angle = pos * inv_freq
                    var c = Scalar[acc_dt](cos(angle))
                    var s = Scalar[acc_dt](sin(angle))
                    var x1 = t1_ptr.unsafe_load(base_idx + i).cast[acc_dt]()
                    var x2 = t1_ptr.unsafe_load(base_idx + half_d + i).cast[
                        acc_dt
                    ]()
                    res_ptr.unsafe_store(
                        base_idx + i, (x1 * c - x2 * s).cast[dt]()
                    )
                    res_ptr.unsafe_store(
                        base_idx + half_d + i, (x1 * s + x2 * c).cast[dt]()
                    )

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(work, total_rows)
            else:
                for row in range(total_rows):
                    work(row)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t1_grad: MutTensorView[dt, _],
    ):
        comptime if dt.is_floating_point():
            comptime rank = t1_shape.rank()
            comptime assert rank >= 2, "OP.ROPE requires rank >= 2"
            comptime seq_len = t1_shape[rank - 2]
            comptime head_dim = t1_shape[rank - 1]
            comptime assert head_dim % 2 == 0, "OP.ROPE requires even head_dim"
            comptime half_d = head_dim // 2
            comptime total_rows = t1_shape.num_elements() // head_dim
            comptime acc_dt = accum_dtype[dt]()

            comptime base_attr = attributes["base"]
            comptime base: Float64 = (
                base_attr.value().to_scalar[
                    DType.float64
                ]() if base_attr else 10000.0
            )
            comptime offset_attr = attributes["offset"]
            comptime offset: Int = (
                offset_attr.value().to_int() if offset_attr else 0
            )

            var ug_ptr = ug.data()
            var grad_ptr = t1_grad.data()

            def work(row: Int) {imm ug_ptr, imm grad_ptr}:
                var pos = Float64((row % seq_len) + offset)
                var base_idx = row * head_dim
                for i in range(half_d):
                    var inv_freq = 1.0 / (
                        base ** (2.0 * Float64(i) / Float64(head_dim))
                    )
                    var angle = pos * inv_freq
                    var c = Scalar[acc_dt](cos(angle))
                    var s = Scalar[acc_dt](sin(angle))
                    var g1 = ug_ptr.unsafe_load(base_idx + i).cast[acc_dt]()
                    var g2 = ug_ptr.unsafe_load(base_idx + half_d + i).cast[
                        acc_dt
                    ]()
                    var dx1 = (
                        grad_ptr.unsafe_load(base_idx + i).cast[acc_dt]()
                        + g1 * c
                        + g2 * s
                    )
                    var dx2 = (
                        grad_ptr.unsafe_load(base_idx + half_d + i).cast[
                            acc_dt
                        ]()
                        - g1 * s
                        + g2 * c
                    )
                    grad_ptr.unsafe_store(base_idx + i, dx1.cast[dt]())
                    grad_ptr.unsafe_store(base_idx + half_d + i, dx2.cast[dt]())

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(work, total_rows)
            else:
                for row in range(total_rows):
                    work(row)


struct CAUSAL_MASK:
    """Upper-triangular causal attention mask (`col > row -> -inf`).

    Masks strictly future positions on the trailing `(T_q, T_k)` dimensions so
    softmax assigns exact `0.0` probability to future tokens, and blocks
    gradient flow through masked positions on backward.
    """

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        comptime if dt.is_floating_point():
            comptime rank = t1_shape.rank()
            comptime assert rank >= 2, "OP.CAUSAL_MASK requires rank >= 2"
            comptime t_q = t1_shape[rank - 2]
            comptime t_k = t1_shape[rank - 1]
            comptime total_rows = t1_shape.num_elements() // t_k

            var res_ptr = res.data()
            var t1_ptr = t1.data()
            var neg_inf = -inf[dt]()

            def work(row: Int) {imm res_ptr, imm t1_ptr, imm neg_inf}:
                var q_pos = row % t_q
                var base_idx = row * t_k
                for col in range(t_k):
                    if col > q_pos:
                        res_ptr.unsafe_store(base_idx + col, neg_inf)
                    else:
                        res_ptr.unsafe_store(
                            base_idx + col, t1_ptr.unsafe_load(base_idx + col)
                        )

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(work, total_rows)
            else:
                for row in range(total_rows):
                    work(row)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t1_grad: MutTensorView[dt, _],
    ):
        comptime if dt.is_floating_point():
            comptime rank = t1_shape.rank()
            comptime assert rank >= 2, "OP.CAUSAL_MASK requires rank >= 2"
            comptime t_q = t1_shape[rank - 2]
            comptime t_k = t1_shape[rank - 1]
            comptime total_rows = t1_shape.num_elements() // t_k
            comptime acc_dt = accum_dtype[dt]()

            var ug_ptr = ug.data()
            var grad_ptr = t1_grad.data()

            def work(row: Int) {imm ug_ptr, imm grad_ptr}:
                var q_pos = row % t_q
                var base_idx = row * t_k
                var limit = q_pos + 1 if q_pos + 1 < t_k else t_k
                for col in range(limit):
                    var acc = (
                        grad_ptr.unsafe_load(base_idx + col).cast[acc_dt]()
                        + ug_ptr.unsafe_load(base_idx + col).cast[acc_dt]()
                    )
                    grad_ptr.unsafe_store(base_idx + col, acc.cast[dt]())

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(work, total_rows)
            else:
                for row in range(total_rows):
                    work(row)
