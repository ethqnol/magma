from max.algorithm import parallelize
from std.algorithm.functional import vectorize
from std.math import exp, max, sqrt
from std.os import abort

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.autograd.attributes import Attribute, AttributeVector

from .matmul import (
    batched_dot_backward,
    batched_dot_bias,
    matmul_result_shape,
)
from .norm import _row_mean_rstd, _row_rrms


struct DOT_ADD:
    """Fused matrix multiplication plus 1D bias epilogue (`X @ W + b`)."""

    @staticmethod
    def result_shape(
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ) -> TensorShape:
        """Validate operand shapes and return `matmul_result_shape`."""
        var tb_attr = attributes["transpose_b"]
        var trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        var out_shape = matmul_result_shape(
            t1_shape, t2_shape, transpose_b=trans_b
        )
        var out_dim = out_shape[out_shape.rank() - 1]
        if b_shape.rank() != 1 or b_shape[0] != out_dim:
            abort("DOT_ADD bias must have 1D shape matching output features")
        return out_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
    ):
        """Compute `res = t1 @ t2 + b` in a single tiled pass."""
        comptime tb_attr = attributes["transpose_b"]
        comptime trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        batched_dot_bias[t1_shape, t2_shape, trans_b](res, t1, t2, b)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Accumulate gradients for `t1`, `t2`, or 1D bias `b`."""
        comptime tb_attr = attributes["transpose_b"]
        comptime trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        comptime if tensor_id < 2:
            batched_dot_backward[
                tensor_id, ug_shape, t1_shape, t2_shape, trans_b
            ](ug, t1, t2, grad)
        else:
            comptime N = b_shape[0]
            comptime M_total = ug_shape.num_elements() // N
            comptime acc_dt = accum_dtype[dt]()
            comptime width = nelts_of[dt]()
            var ug_ptr = ug.data()
            var grad_ptr = grad.data()

            comptime if dt == acc_dt:
                for m in range(M_total):
                    var base = m * N

                    def db_inplace[
                        w_sz: Int
                    ](n: Int) {imm grad_ptr, imm ug_ptr, imm base}:
                        var g_old = grad_ptr.unsafe_load[width=w_sz](n).cast[
                            acc_dt
                        ]()
                        var du = ug_ptr.unsafe_load[width=w_sz](base + n).cast[
                            acc_dt
                        ]()
                        grad_ptr.unsafe_store(n, (g_old + du).cast[dt]())

                    vectorize[width](N, db_inplace)
            else:
                var acc = List[Scalar[acc_dt]](
                    length=N, fill=Scalar[acc_dt](0.0)
                )
                var acc_ptr = acc.unsafe_ptr()
                for m in range(M_total):
                    var base = m * N

                    def db_step[
                        w_sz: Int
                    ](n: Int) {imm acc_ptr, imm ug_ptr, imm base}:
                        acc_ptr.unsafe_store(
                            n,
                            acc_ptr.unsafe_load[width=w_sz](n)
                            + ug_ptr.unsafe_load[width=w_sz](base + n).cast[
                                acc_dt
                            ](),
                        )

                    vectorize[width](N, db_step)

                def flush_b[w_sz: Int](n: Int) {imm grad_ptr, imm acc_ptr}:
                    var g_old = grad_ptr.unsafe_load[width=w_sz](n).cast[
                        acc_dt
                    ]()
                    grad_ptr.unsafe_store(
                        n,
                        (g_old + acc_ptr.unsafe_load[width=w_sz](n)).cast[dt](),
                    )

                vectorize[width](N, flush_b)


struct FUSED_SOFTMAX:
    """Fused numerically stable scaled and optionally causal row softmax."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        """Return output probability shape matching `t1_shape`."""
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _], x: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Compute `softmax(mask(x * scale))` along the trailing axis."""
        comptime rank = t1_shape.rank()
        comptime assert rank >= 1, "OP.FUSED_SOFTMAX requires rank >= 1"
        comptime C = t1_shape[rank - 1]
        comptime total_rows = t1_shape.num_elements() // C
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime scale_attr = attributes["scale"]
        comptime scale_f64: Float64 = (
            scale_attr.value().to_scalar[DType.float64]() if scale_attr else 1.0
        )
        comptime causal_attr = attributes["causal"]
        comptime causal: Int = (
            causal_attr.value().to_int() if causal_attr else 0
        )
        comptime if causal != 0:
            comptime assert (
                rank >= 2
            ), "OP.FUSED_SOFTMAX causal=1 requires rank >= 2"
        comptime t_q = t1_shape[rank - 2] if rank >= 2 else 1

        comptime if acc_dt.is_floating_point():
            var scale = Scalar[acc_dt](scale_f64)
            var res_ptr = res.data()
            var x_ptr = x.data()
            var zero = Scalar[dt](0.0)

            def row_fw(row: Int) {imm res_ptr, imm x_ptr, imm scale, imm zero}:
                var base = row * C
                var limit = C
                comptime if causal != 0:
                    var q_pos = row % t_q
                    limit = q_pos + 1 if q_pos + 1 < C else C

                var first = x_ptr[unsafe_offset=base].cast[acc_dt]() * scale
                var max_v = SIMD[acc_dt, width](first)
                var max_t = first

                def max_step[
                    w_sz: Int
                ](c: Int) {
                    mut max_v, mut max_t, imm x_ptr, imm base, imm scale
                }:
                    comptime if w_sz == width:
                        max_v = max(
                            max_v,
                            x_ptr.unsafe_load[width=width](base + c).cast[
                                acc_dt
                            ]()
                            * scale,
                        )
                    else:
                        max_t = max(
                            max_t,
                            (
                                x_ptr.unsafe_load[width=w_sz](base + c).cast[
                                    acc_dt
                                ]()
                                * scale
                            ).reduce_max(),
                        )

                vectorize[width](limit, max_step)
                var row_max = max(max_v.reduce_max(), max_t)

                var sum_exp = Scalar[acc_dt](0.0)
                for c in range(limit):
                    var v = x_ptr[unsafe_offset=base + c].cast[acc_dt]() * scale
                    var e = exp(v - row_max)
                    res_ptr.unsafe_store(base + c, e.cast[dt]())
                    sum_exp += e

                var inv_sum = Scalar[acc_dt](1.0) / sum_exp

                def scale_step[
                    w_sz: Int
                ](c: Int) {imm res_ptr, imm base, imm inv_sum}:
                    var p = (
                        res_ptr.unsafe_load[width=w_sz](base + c).cast[acc_dt]()
                        * inv_sum
                    )
                    res_ptr.unsafe_store(base + c, p.cast[dt]())

                vectorize[width](limit, scale_step)

                var tail_len = C - limit
                if tail_len > 0:

                    def zero_step[
                        w_sz: Int
                    ](c: Int) {imm res_ptr, imm base, imm limit, imm zero}:
                        res_ptr.unsafe_store(
                            base + limit + c, SIMD[dt, w_sz](zero)
                        )

                    vectorize[width](tail_len, zero_step)

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(row_fw, total_rows)
            else:
                for row in range(total_rows):
                    row_fw(row)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        probs: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate `scale * probs * (ug - sum(ug * probs))`."""
        comptime rank = t1_shape.rank()
        comptime assert rank >= 1, "OP.FUSED_SOFTMAX requires rank >= 1"
        comptime C = t1_shape[rank - 1]
        comptime total_rows = t1_shape.num_elements() // C
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime scale_attr = attributes["scale"]
        comptime scale_f64: Float64 = (
            scale_attr.value().to_scalar[DType.float64]() if scale_attr else 1.0
        )
        comptime causal_attr = attributes["causal"]
        comptime causal: Int = (
            causal_attr.value().to_int() if causal_attr else 0
        )
        comptime t_q = t1_shape[rank - 2] if rank >= 2 else 1

        comptime if acc_dt.is_floating_point():
            var scale = Scalar[acc_dt](scale_f64)
            var ug_ptr = ug.data()
            var p_ptr = probs.data()
            var g_ptr = grad.data()

            def row_bw(row: Int) {imm ug_ptr, imm p_ptr, imm g_ptr, imm scale}:
                var base = row * C
                var limit = C
                comptime if causal != 0:
                    var q_pos = row % t_q
                    limit = q_pos + 1 if q_pos + 1 < C else C

                var dot_v = SIMD[acc_dt, width](0.0)
                var dot_t = Scalar[acc_dt](0.0)

                def dot_step[
                    w_sz: Int
                ](c: Int) {
                    mut dot_v, mut dot_t, imm ug_ptr, imm p_ptr, imm base
                }:
                    comptime if w_sz == width:
                        var du = ug_ptr.unsafe_load[width=width](base + c).cast[
                            acc_dt
                        ]()
                        var p = p_ptr.unsafe_load[width=width](base + c).cast[
                            acc_dt
                        ]()
                        dot_v = du.fma(p, dot_v)
                    else:
                        var du = ug_ptr.unsafe_load[width=w_sz](base + c).cast[
                            acc_dt
                        ]()
                        var p = p_ptr.unsafe_load[width=w_sz](base + c).cast[
                            acc_dt
                        ]()
                        dot_t += (du * p).reduce_add()

                vectorize[width](limit, dot_step)
                var dot = dot_v.reduce_add() + dot_t

                def store_step[
                    w_sz: Int
                ](c: Int) {
                    imm ug_ptr,
                    imm p_ptr,
                    imm g_ptr,
                    imm base,
                    imm scale,
                    imm dot,
                }:
                    var p = p_ptr.unsafe_load[width=w_sz](base + c).cast[
                        acc_dt
                    ]()
                    var du = ug_ptr.unsafe_load[width=w_sz](base + c).cast[
                        acc_dt
                    ]()
                    var dx = scale * p * (du - dot)
                    var g_old = g_ptr.unsafe_load[width=w_sz](base + c).cast[
                        acc_dt
                    ]()
                    g_ptr.unsafe_store(base + c, (g_old + dx).cast[dt]())

                vectorize[width](limit, store_step)

            comptime if (
                t1_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and total_rows >= 2
            ):
                parallelize(row_bw, total_rows)
            else:
                for row in range(total_rows):
                    row_bw(row)


struct ADD_RMSNORM:
    """Fused residual addition and RMSNorm returning `(normed, sum)`."""

    @staticmethod
    def result_shape(
        a_shape: TensorShape, b_shape: TensorShape, w_shape: TensorShape
    ) -> TensorShape:
        """Validate operand shapes and return normalized output shape."""
        if a_shape != b_shape or a_shape.rank() < 1:
            abort("ADD_RMSNORM requires matching inputs with rank >= 1")
        var d_dim = a_shape[a_shape.rank() - 1]
        if w_shape.rank() != 1 or w_shape[0] != d_dim:
            abort("ADD_RMSNORM weight must have shape (D,)")
        return a_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        y: MutTensorView[dt, _],
        s: MutTensorView[dt, _],
        a: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute `s = a + b` and `y = RMSNorm(s, w)` in one row pass."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var y_ptr = y.data()
            var s_ptr = s.data()
            var a_ptr = a.data()
            var b_ptr = b.data()
            var w_ptr = w.data()

            def row_fw(
                n: Int,
            ) {
                imm y_ptr,
                imm s_ptr,
                imm a_ptr,
                imm b_ptr,
                imm w_ptr,
                imm eps,
                imm inv_d,
            }:
                var base = n * D
                var sq_v = SIMD[acc_dt, width](0.0)
                var sq_t = Scalar[acc_dt](0.0)

                def add_sq_step[
                    w_sz: Int
                ](d: Int) {
                    mut sq_v,
                    mut sq_t,
                    imm s_ptr,
                    imm a_ptr,
                    imm b_ptr,
                    imm base,
                }:
                    comptime if w_sz == width:
                        var s_val = a_ptr.unsafe_load[width=width](
                            base + d
                        ) + b_ptr.unsafe_load[width=width](base + d)
                        s_ptr.unsafe_store(base + d, s_val)
                        var sv = s_val.cast[acc_dt]()
                        sq_v = sv.fma(sv, sq_v)
                    else:
                        var s_val = a_ptr.unsafe_load[width=w_sz](
                            base + d
                        ) + b_ptr.unsafe_load[width=w_sz](base + d)
                        s_ptr.unsafe_store(base + d, s_val)
                        var sv = s_val.cast[acc_dt]()
                        sq_t += (sv * sv).reduce_add()

                vectorize[width](D, add_sq_step)
                var rrms = Scalar[acc_dt](1.0) / sqrt(
                    (sq_v.reduce_add() + sq_t) * inv_d + eps
                )

                def out_step[
                    w_sz: Int
                ](d: Int) {imm y_ptr, imm s_ptr, imm w_ptr, imm base, imm rrms}:
                    var sv = s_ptr.unsafe_load[width=w_sz](base + d).cast[
                        acc_dt
                    ]()
                    var out_v = (
                        sv
                        * rrms
                        * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    )
                    y_ptr.unsafe_store(base + d, out_v.cast[dt]())

                vectorize[width](D, out_step)

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_fw, N)
            else:
                for n in range(N):
                    row_fw(n)

    @staticmethod
    def backward_dx[
        dt: DType,
        //,
        req_a: Bool,
        req_b: Bool,
        same_ab: Bool,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        ds: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        da: MutTensorView[dt, _],
        db: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradients into residual branches `a` and `b`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var dy_ptr = dy.data()
            var ds_ptr = ds.data()
            var s_ptr = s.data()
            var w_ptr = w.data()
            var da_ptr = da.data()
            var db_ptr = db.data()

            def row_bw(
                n: Int,
            ) {
                imm dy_ptr,
                imm ds_ptr,
                imm s_ptr,
                imm w_ptr,
                imm da_ptr,
                imm db_ptr,
                imm eps,
                imm inv_d,
            }:
                var base = n * D
                var rrms = _row_rrms[dt, acc_dt](s_ptr, base, D, eps)
                var rrms2 = rrms * rrms

                var c_v = SIMD[acc_dt, width](0.0)
                var c_t = Scalar[acc_dt](0.0)

                def c_step[
                    w_sz: Int
                ](d: Int) {
                    mut c_v, mut c_t, imm dy_ptr, imm s_ptr, imm w_ptr, imm base
                }:
                    comptime if w_sz == width:
                        var s_d = s_ptr.unsafe_load[width=width](base + d).cast[
                            acc_dt
                        ]()
                        var dy_w = (
                            dy_ptr.unsafe_load[width=width](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=width](d).cast[acc_dt]()
                        )
                        c_v = dy_w.fma(s_d, c_v)
                    else:
                        var s_d = s_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        var dy_w = (
                            dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        c_t += (dy_w * s_d).reduce_add()

                vectorize[width](D, c_step)
                var c = (c_v.reduce_add() + c_t) * inv_d * rrms2

                def store_step[
                    w_sz: Int
                ](d: Int) {
                    imm dy_ptr,
                    imm ds_ptr,
                    imm s_ptr,
                    imm w_ptr,
                    imm da_ptr,
                    imm db_ptr,
                    imm base,
                    imm rrms,
                    imm c,
                }:
                    var s_d = s_ptr.unsafe_load[width=w_sz](base + d).cast[
                        acc_dt
                    ]()
                    var dy_w = (
                        dy_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    )
                    var dx_norm = rrms * (dy_w - s_d * c)
                    var dx_tot = (
                        ds_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        + dx_norm
                    )
                    comptime if same_ab:
                        var ga = da_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        da_ptr.unsafe_store(
                            base + d, (ga + dx_tot + dx_tot).cast[dt]()
                        )
                    else:
                        comptime if req_a:
                            var ga = da_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot).cast[dt]()
                            )
                        comptime if req_b:
                            var gb = db_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            db_ptr.unsafe_store(
                                base + d, (gb + dx_tot).cast[dt]()
                            )

                vectorize[width](D, store_step)

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_bw, N)
            else:
                for n in range(N):
                    row_bw(n)

    @staticmethod
    def backward_dw[
        dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        dw: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradients into RMSNorm weight `w`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var dy_ptr = dy.data()
            var s_ptr = s.data()
            var dw_ptr = dw.data()

            comptime if dt == acc_dt:
                for n in range(N):
                    var base = n * D
                    var rrms = _row_rrms[dt, acc_dt](s_ptr, base, D, eps)

                    def dw_inplace[
                        w_sz: Int
                    ](d: Int) {
                        imm dw_ptr, imm dy_ptr, imm s_ptr, imm base, imm rrms
                    }:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * rrms
                        )
                        var du = dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        var g_old = dw_ptr.unsafe_load[width=w_sz](d).cast[
                            acc_dt
                        ]()
                        dw_ptr.unsafe_store(d, du.fma(xhat, g_old).cast[dt]())

                    vectorize[width](D, dw_inplace)
            else:
                var acc = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                var acc_ptr = acc.unsafe_ptr()
                for n in range(N):
                    var base = n * D
                    var rrms = _row_rrms[dt, acc_dt](s_ptr, base, D, eps)

                    def dw_step[
                        w_sz: Int
                    ](d: Int) {
                        imm acc_ptr, imm dy_ptr, imm s_ptr, imm base, imm rrms
                    }:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * rrms
                        )
                        var du = dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        acc_ptr.unsafe_store(
                            d, du.fma(xhat, acc_ptr.unsafe_load[width=w_sz](d))
                        )

                    vectorize[width](D, dw_step)

                def flush_w[w_sz: Int](d: Int) {imm dw_ptr, imm acc_ptr}:
                    var g_old = dw_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    dw_ptr.unsafe_store(
                        d,
                        (g_old + acc_ptr.unsafe_load[width=w_sz](d)).cast[dt](),
                    )

                vectorize[width](D, flush_w)

    @staticmethod
    def backward_all[
        dt: DType,
        //,
        req_a: Bool,
        req_b: Bool,
        req_w: Bool,
        same_ab: Bool,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        ds: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        da: MutTensorView[dt, _],
        db: MutTensorView[dt, _],
        dw: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Fused serial backward for `da`, `db`, and `dw` in one row pass."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var dy_ptr = dy.data()
            var ds_ptr = ds.data()
            var s_ptr = s.data()
            var w_ptr = w.data()
            var da_ptr = da.data()
            var db_ptr = db.data()
            var dw_ptr = dw.data()

            comptime need_acc_w = req_w and (dt != acc_dt)
            var acc_w = List[Scalar[acc_dt]](
                length=D if need_acc_w else 0, fill=Scalar[acc_dt](0.0)
            )
            var acc_w_ptr = acc_w.unsafe_ptr()

            for n in range(N):
                var base = n * D
                var rrms = _row_rrms[dt, acc_dt](s_ptr, base, D, eps)

                comptime if req_a or req_b:
                    var rrms2 = rrms * rrms
                    var c_v = SIMD[acc_dt, width](0.0)
                    var c_t = Scalar[acc_dt](0.0)

                    def c_dw_step[
                        w_sz: Int
                    ](d: Int) {
                        mut c_v,
                        mut c_t,
                        imm dy_ptr,
                        imm s_ptr,
                        imm w_ptr,
                        imm dw_ptr,
                        imm acc_w_ptr,
                        imm base,
                        imm rrms,
                    }:
                        comptime if w_sz == width:
                            var s_d = s_ptr.unsafe_load[width=width](
                                base + d
                            ).cast[acc_dt]()
                            var du = dy_ptr.unsafe_load[width=width](
                                base + d
                            ).cast[acc_dt]()
                            var dy_w = (
                                du
                                * w_ptr.unsafe_load[width=width](d).cast[
                                    acc_dt
                                ]()
                            )
                            c_v = dy_w.fma(s_d, c_v)
                            comptime if req_w:
                                var xhat = s_d * rrms
                                comptime if dt == acc_dt:
                                    var gw = dw_ptr.unsafe_load[width=width](
                                        d
                                    ).cast[acc_dt]()
                                    dw_ptr.unsafe_store(
                                        d, du.fma(xhat, gw).cast[dt]()
                                    )
                                else:
                                    var gw = acc_w_ptr.unsafe_load[width=width](
                                        d
                                    )
                                    acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))
                        else:
                            var s_d = s_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var du = dy_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var dy_w = (
                                du
                                * w_ptr.unsafe_load[width=w_sz](d).cast[
                                    acc_dt
                                ]()
                            )
                            c_t += (dy_w * s_d).reduce_add()
                            comptime if req_w:
                                var xhat = s_d * rrms
                                comptime if dt == acc_dt:
                                    var gw = dw_ptr.unsafe_load[width=w_sz](
                                        d
                                    ).cast[acc_dt]()
                                    dw_ptr.unsafe_store(
                                        d, du.fma(xhat, gw).cast[dt]()
                                    )
                                else:
                                    var gw = acc_w_ptr.unsafe_load[width=w_sz](
                                        d
                                    )
                                    acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))

                    vectorize[width](D, c_dw_step)
                    var c = (c_v.reduce_add() + c_t) * inv_d * rrms2

                    def store_dx[
                        w_sz: Int
                    ](d: Int) {
                        imm dy_ptr,
                        imm ds_ptr,
                        imm s_ptr,
                        imm w_ptr,
                        imm da_ptr,
                        imm db_ptr,
                        imm base,
                        imm rrms,
                        imm c,
                    }:
                        var s_d = s_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        var dy_w = (
                            dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        var dx_norm = rrms * (dy_w - s_d * c)
                        var dx_tot = (
                            ds_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            + dx_norm
                        )
                        comptime if same_ab:
                            var ga = da_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot + dx_tot).cast[dt]()
                            )
                        else:
                            comptime if req_a:
                                var ga = da_ptr.unsafe_load[width=w_sz](
                                    base + d
                                ).cast[acc_dt]()
                                da_ptr.unsafe_store(
                                    base + d, (ga + dx_tot).cast[dt]()
                                )
                            comptime if req_b:
                                var gb = db_ptr.unsafe_load[width=w_sz](
                                    base + d
                                ).cast[acc_dt]()
                                db_ptr.unsafe_store(
                                    base + d, (gb + dx_tot).cast[dt]()
                                )

                    vectorize[width](D, store_dx)
                elif req_w:

                    def dw_only[
                        w_sz: Int
                    ](d: Int) {
                        imm dy_ptr,
                        imm s_ptr,
                        imm dw_ptr,
                        imm acc_w_ptr,
                        imm base,
                        imm rrms,
                    }:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * rrms
                        )
                        var du = dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        comptime if dt == acc_dt:
                            var gw = dw_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            dw_ptr.unsafe_store(d, du.fma(xhat, gw).cast[dt]())
                        else:
                            var gw = acc_w_ptr.unsafe_load[width=w_sz](d)
                            acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))

                    vectorize[width](D, dw_only)

            comptime if need_acc_w:

                def flush_all_w[w_sz: Int](d: Int) {imm dw_ptr, imm acc_w_ptr}:
                    var gw = dw_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    dw_ptr.unsafe_store(
                        d,
                        (gw + acc_w_ptr.unsafe_load[width=w_sz](d)).cast[dt](),
                    )

                vectorize[width](D, flush_all_w)


struct ADD_LAYERNORM:
    """Fused residual addition and LayerNorm returning `(normed, sum)`."""

    @staticmethod
    def result_shape(
        a_shape: TensorShape,
        b_shape: TensorShape,
        w_shape: TensorShape,
        bias_shape: TensorShape,
    ) -> TensorShape:
        """Validate operand shapes and return normalized output shape."""
        if a_shape != b_shape or a_shape.rank() < 1:
            abort("ADD_LAYERNORM requires matching inputs with rank >= 1")
        var d_dim = a_shape[a_shape.rank() - 1]
        if (
            w_shape.rank() != 1
            or bias_shape.rank() != 1
            or w_shape[0] != d_dim
            or bias_shape[0] != d_dim
        ):
            abort("ADD_LAYERNORM weight and bias must have shape (D,)")
        return a_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        y: MutTensorView[dt, _],
        s: MutTensorView[dt, _],
        a: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute `s = a + b` and `y = LayerNorm(s, w, bias)`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-5))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var y_ptr = y.data()
            var s_ptr = s.data()
            var a_ptr = a.data()
            var b_ptr = b.data()
            var w_ptr = w.data()
            var bias_ptr = bias.data()

            def row_fw(
                n: Int,
            ) {
                imm y_ptr,
                imm s_ptr,
                imm a_ptr,
                imm b_ptr,
                imm w_ptr,
                imm bias_ptr,
                imm eps,
                imm inv_d,
            }:
                var base = n * D
                var mean_v = SIMD[acc_dt, width](0.0)
                var mean_t = Scalar[acc_dt](0.0)

                def add_mean_step[
                    w_sz: Int
                ](d: Int) {
                    mut mean_v,
                    mut mean_t,
                    imm s_ptr,
                    imm a_ptr,
                    imm b_ptr,
                    imm base,
                }:
                    comptime if w_sz == width:
                        var s_val = a_ptr.unsafe_load[width=width](
                            base + d
                        ) + b_ptr.unsafe_load[width=width](base + d)
                        s_ptr.unsafe_store(base + d, s_val)
                        mean_v += s_val.cast[acc_dt]()
                    else:
                        var s_val = a_ptr.unsafe_load[width=w_sz](
                            base + d
                        ) + b_ptr.unsafe_load[width=w_sz](base + d)
                        s_ptr.unsafe_store(base + d, s_val)
                        mean_t += s_val.cast[acc_dt]().reduce_add()

                vectorize[width](D, add_mean_step)
                var mean = (mean_v.reduce_add() + mean_t) * inv_d

                var var_v = SIMD[acc_dt, width](0.0)
                var var_t = Scalar[acc_dt](0.0)

                def var_step[
                    w_sz: Int
                ](d: Int) {mut var_v, mut var_t, imm s_ptr, imm base, imm mean}:
                    comptime if w_sz == width:
                        var diff = (
                            s_ptr.unsafe_load[width=width](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        )
                        var_v = diff.fma(diff, var_v)
                    else:
                        var diff = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        )
                        var_t += (diff * diff).reduce_add()

                vectorize[width](D, var_step)
                var rstd = Scalar[acc_dt](1.0) / sqrt(
                    (var_v.reduce_add() + var_t) * inv_d + eps
                )

                def out_step[
                    w_sz: Int
                ](d: Int) {
                    imm y_ptr,
                    imm s_ptr,
                    imm w_ptr,
                    imm bias_ptr,
                    imm base,
                    imm mean,
                    imm rstd,
                }:
                    var xhat = (
                        s_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        - mean
                    ) * rstd
                    var out_v = xhat.fma(
                        w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt](),
                        bias_ptr.unsafe_load[width=w_sz](d).cast[acc_dt](),
                    )
                    y_ptr.unsafe_store(base + d, out_v.cast[dt]())

                vectorize[width](D, out_step)

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_fw, N)
            else:
                for n in range(N):
                    row_fw(n)

    @staticmethod
    def backward_dx[
        dt: DType,
        //,
        req_a: Bool,
        req_b: Bool,
        same_ab: Bool,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        ds: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        da: MutTensorView[dt, _],
        db: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradients into residual branches `a` and `b`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-5))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var dy_ptr = dy.data()
            var ds_ptr = ds.data()
            var s_ptr = s.data()
            var w_ptr = w.data()
            var da_ptr = da.data()
            var db_ptr = db.data()

            def row_bw(
                n: Int,
            ) {
                imm dy_ptr,
                imm ds_ptr,
                imm s_ptr,
                imm w_ptr,
                imm da_ptr,
                imm db_ptr,
                imm eps,
                imm inv_d,
            }:
                var base = n * D
                var stats = _row_mean_rstd[dt, acc_dt](s_ptr, base, D, eps)
                var mean = stats[0]
                var rstd = stats[1]

                var s1_v = SIMD[acc_dt, width](0.0)
                var s2_v = SIMD[acc_dt, width](0.0)
                var s1_t = Scalar[acc_dt](0.0)
                var s2_t = Scalar[acc_dt](0.0)

                def reduce_step[
                    w_sz: Int
                ](d: Int) {
                    mut s1_v,
                    mut s2_v,
                    mut s1_t,
                    mut s2_t,
                    imm dy_ptr,
                    imm s_ptr,
                    imm w_ptr,
                    imm base,
                    imm mean,
                    imm rstd,
                }:
                    comptime if w_sz == width:
                        var xhat = (
                            s_ptr.unsafe_load[width=width](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        ) * rstd
                        var dy_w = (
                            dy_ptr.unsafe_load[width=width](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=width](d).cast[acc_dt]()
                        )
                        s1_v += dy_w
                        s2_v = dy_w.fma(xhat, s2_v)
                    else:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        ) * rstd
                        var dy_w = (
                            dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        s1_t += dy_w.reduce_add()
                        s2_t += (dy_w * xhat).reduce_add()

                vectorize[width](D, reduce_step)
                var s1 = (s1_v.reduce_add() + s1_t) * inv_d
                var s2 = (s2_v.reduce_add() + s2_t) * inv_d

                def store_step[
                    w_sz: Int
                ](d: Int) {
                    imm dy_ptr,
                    imm ds_ptr,
                    imm s_ptr,
                    imm w_ptr,
                    imm da_ptr,
                    imm db_ptr,
                    imm base,
                    imm mean,
                    imm rstd,
                    imm s1,
                    imm s2,
                }:
                    var xhat = (
                        s_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        - mean
                    ) * rstd
                    var dy_w = (
                        dy_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    )
                    var dx_norm = rstd * (dy_w - (s1 + xhat * s2))
                    var dx_tot = (
                        ds_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        + dx_norm
                    )
                    comptime if same_ab:
                        var ga = da_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        da_ptr.unsafe_store(
                            base + d, (ga + dx_tot + dx_tot).cast[dt]()
                        )
                    else:
                        comptime if req_a:
                            var ga = da_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot).cast[dt]()
                            )
                        comptime if req_b:
                            var gb = db_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            db_ptr.unsafe_store(
                                base + d, (gb + dx_tot).cast[dt]()
                            )

                vectorize[width](D, store_step)

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_bw, N)
            else:
                for n in range(N):
                    row_bw(n)

    @staticmethod
    def backward_params[
        dt: DType,
        //,
        req_w: Bool,
        req_bias: Bool,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        dw: MutTensorView[dt, _],
        dbias: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradients into LayerNorm `weight` and `bias`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-5))
                .to_scalar[acc_dt]()
            )
            var dy_ptr = dy.data()
            var s_ptr = s.data()
            var dw_ptr = dw.data()
            var db_ptr = dbias.data()

            comptime need_acc_w = req_w and (dt != acc_dt)
            comptime need_acc_b = req_bias and (dt != acc_dt)
            var acc_w = List[Scalar[acc_dt]](
                length=D if need_acc_w else 0, fill=Scalar[acc_dt](0.0)
            )
            var acc_b = List[Scalar[acc_dt]](
                length=D if need_acc_b else 0, fill=Scalar[acc_dt](0.0)
            )
            var acc_w_ptr = acc_w.unsafe_ptr()
            var acc_b_ptr = acc_b.unsafe_ptr()

            for n in range(N):
                var base = n * D
                var mean = Scalar[acc_dt](0.0)
                var rstd = Scalar[acc_dt](0.0)
                comptime if req_w:
                    var stats = _row_mean_rstd[dt, acc_dt](s_ptr, base, D, eps)
                    mean = stats[0]
                    rstd = stats[1]

                def params_step[
                    w_sz: Int
                ](d: Int) {
                    imm dw_ptr,
                    imm db_ptr,
                    imm acc_w_ptr,
                    imm acc_b_ptr,
                    imm dy_ptr,
                    imm s_ptr,
                    imm base,
                    imm mean,
                    imm rstd,
                }:
                    var du = dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                        acc_dt
                    ]()
                    comptime if req_w:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        ) * rstd
                        comptime if dt == acc_dt:
                            var gw = dw_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            dw_ptr.unsafe_store(d, du.fma(xhat, gw).cast[dt]())
                        else:
                            var gw = acc_w_ptr.unsafe_load[width=w_sz](d)
                            acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))
                    comptime if req_bias:
                        comptime if dt == acc_dt:
                            var gb = db_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            db_ptr.unsafe_store(d, (gb + du).cast[dt]())
                        else:
                            var gb = acc_b_ptr.unsafe_load[width=w_sz](d)
                            acc_b_ptr.unsafe_store(d, gb + du)

                vectorize[width](D, params_step)

            comptime if need_acc_w:

                def flush_w[w_sz: Int](d: Int) {imm dw_ptr, imm acc_w_ptr}:
                    var g_old = dw_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    dw_ptr.unsafe_store(
                        d,
                        (g_old + acc_w_ptr.unsafe_load[width=w_sz](d)).cast[
                            dt
                        ](),
                    )

                vectorize[width](D, flush_w)

            comptime if need_acc_b:

                def flush_b[w_sz: Int](d: Int) {imm db_ptr, imm acc_b_ptr}:
                    var g_old = db_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    db_ptr.unsafe_store(
                        d,
                        (g_old + acc_b_ptr.unsafe_load[width=w_sz](d)).cast[
                            dt
                        ](),
                    )

                vectorize[width](D, flush_b)

    @staticmethod
    def backward_all[
        dt: DType,
        //,
        req_a: Bool,
        req_b: Bool,
        req_w: Bool,
        req_bias: Bool,
        same_ab: Bool,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        dy: ImmTensorView[dt, _],
        ds: ImmTensorView[dt, _],
        s: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        da: MutTensorView[dt, _],
        db: MutTensorView[dt, _],
        dw: MutTensorView[dt, _],
        dbias: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Fused serial backward for `da`, `db`, `dw`, and `dbias`."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-5))
                .to_scalar[acc_dt]()
            )
            var inv_d = Scalar[acc_dt](1.0 / Float64(D))
            var dy_ptr = dy.data()
            var ds_ptr = ds.data()
            var s_ptr = s.data()
            var w_ptr = w.data()
            var da_ptr = da.data()
            var db_ptr = db.data()
            var dw_ptr = dw.data()
            var dbias_ptr = dbias.data()

            comptime need_acc_w = req_w and (dt != acc_dt)
            comptime need_acc_b = req_bias and (dt != acc_dt)
            var acc_w = List[Scalar[acc_dt]](
                length=D if need_acc_w else 0, fill=Scalar[acc_dt](0.0)
            )
            var acc_b = List[Scalar[acc_dt]](
                length=D if need_acc_b else 0, fill=Scalar[acc_dt](0.0)
            )
            var acc_w_ptr = acc_w.unsafe_ptr()
            var acc_b_ptr = acc_b.unsafe_ptr()

            for n in range(N):
                var base = n * D
                var mean = Scalar[acc_dt](0.0)
                var rstd = Scalar[acc_dt](0.0)
                comptime if req_a or req_b or req_w:
                    var stats = _row_mean_rstd[dt, acc_dt](s_ptr, base, D, eps)
                    mean = stats[0]
                    rstd = stats[1]

                comptime if req_a or req_b:
                    var s1_v = SIMD[acc_dt, width](0.0)
                    var s2_v = SIMD[acc_dt, width](0.0)
                    var s1_t = Scalar[acc_dt](0.0)
                    var s2_t = Scalar[acc_dt](0.0)

                    def reduce_params_step[
                        w_sz: Int
                    ](d: Int) {
                        mut s1_v,
                        mut s2_v,
                        mut s1_t,
                        mut s2_t,
                        imm dy_ptr,
                        imm s_ptr,
                        imm w_ptr,
                        imm dw_ptr,
                        imm dbias_ptr,
                        imm acc_w_ptr,
                        imm acc_b_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                    }:
                        comptime if w_sz == width:
                            var xhat = (
                                s_ptr.unsafe_load[width=width](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var du = dy_ptr.unsafe_load[width=width](
                                base + d
                            ).cast[acc_dt]()
                            var dy_w = (
                                du
                                * w_ptr.unsafe_load[width=width](d).cast[
                                    acc_dt
                                ]()
                            )
                            s1_v += dy_w
                            s2_v = dy_w.fma(xhat, s2_v)
                            comptime if req_w:
                                comptime if dt == acc_dt:
                                    var gw = dw_ptr.unsafe_load[width=width](
                                        d
                                    ).cast[acc_dt]()
                                    dw_ptr.unsafe_store(
                                        d, du.fma(xhat, gw).cast[dt]()
                                    )
                                else:
                                    var gw = acc_w_ptr.unsafe_load[width=width](
                                        d
                                    )
                                    acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))
                            comptime if req_bias:
                                comptime if dt == acc_dt:
                                    var gb = dbias_ptr.unsafe_load[width=width](
                                        d
                                    ).cast[acc_dt]()
                                    dbias_ptr.unsafe_store(
                                        d, (gb + du).cast[dt]()
                                    )
                                else:
                                    var gb = acc_b_ptr.unsafe_load[width=width](
                                        d
                                    )
                                    acc_b_ptr.unsafe_store(d, gb + du)
                        else:
                            var xhat = (
                                s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var du = dy_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var dy_w = (
                                du
                                * w_ptr.unsafe_load[width=w_sz](d).cast[
                                    acc_dt
                                ]()
                            )
                            s1_t += dy_w.reduce_add()
                            s2_t += (dy_w * xhat).reduce_add()
                            comptime if req_w:
                                comptime if dt == acc_dt:
                                    var gw = dw_ptr.unsafe_load[width=w_sz](
                                        d
                                    ).cast[acc_dt]()
                                    dw_ptr.unsafe_store(
                                        d, du.fma(xhat, gw).cast[dt]()
                                    )
                                else:
                                    var gw = acc_w_ptr.unsafe_load[width=w_sz](
                                        d
                                    )
                                    acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))
                            comptime if req_bias:
                                comptime if dt == acc_dt:
                                    var gb = dbias_ptr.unsafe_load[width=w_sz](
                                        d
                                    ).cast[acc_dt]()
                                    dbias_ptr.unsafe_store(
                                        d, (gb + du).cast[dt]()
                                    )
                                else:
                                    var gb = acc_b_ptr.unsafe_load[width=w_sz](
                                        d
                                    )
                                    acc_b_ptr.unsafe_store(d, gb + du)

                    vectorize[width](D, reduce_params_step)
                    var s1 = (s1_v.reduce_add() + s1_t) * inv_d
                    var s2 = (s2_v.reduce_add() + s2_t) * inv_d

                    def store_dx[
                        w_sz: Int
                    ](d: Int) {
                        imm dy_ptr,
                        imm ds_ptr,
                        imm s_ptr,
                        imm w_ptr,
                        imm da_ptr,
                        imm db_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                        imm s1,
                        imm s2,
                    }:
                        var xhat = (
                            s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        ) * rstd
                        var dy_w = (
                            dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        var dx_norm = rstd * (dy_w - (s1 + xhat * s2))
                        var dx_tot = (
                            ds_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            + dx_norm
                        )
                        comptime if same_ab:
                            var ga = da_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot + dx_tot).cast[dt]()
                            )
                        else:
                            comptime if req_a:
                                var ga = da_ptr.unsafe_load[width=w_sz](
                                    base + d
                                ).cast[acc_dt]()
                                da_ptr.unsafe_store(
                                    base + d, (ga + dx_tot).cast[dt]()
                                )
                            comptime if req_b:
                                var gb = db_ptr.unsafe_load[width=w_sz](
                                    base + d
                                ).cast[acc_dt]()
                                db_ptr.unsafe_store(
                                    base + d, (gb + dx_tot).cast[dt]()
                                )

                    vectorize[width](D, store_dx)
                elif req_w or req_bias:

                    def params_only[
                        w_sz: Int
                    ](d: Int) {
                        imm dw_ptr,
                        imm dbias_ptr,
                        imm acc_w_ptr,
                        imm acc_b_ptr,
                        imm dy_ptr,
                        imm s_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                    }:
                        var du = dy_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        comptime if req_w:
                            var xhat = (
                                s_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            comptime if dt == acc_dt:
                                var gw = dw_ptr.unsafe_load[width=w_sz](d).cast[
                                    acc_dt
                                ]()
                                dw_ptr.unsafe_store(
                                    d, du.fma(xhat, gw).cast[dt]()
                                )
                            else:
                                var gw = acc_w_ptr.unsafe_load[width=w_sz](d)
                                acc_w_ptr.unsafe_store(d, du.fma(xhat, gw))
                        comptime if req_bias:
                            comptime if dt == acc_dt:
                                var gb = dbias_ptr.unsafe_load[width=w_sz](
                                    d
                                ).cast[acc_dt]()
                                dbias_ptr.unsafe_store(d, (gb + du).cast[dt]())
                            else:
                                var gb = acc_b_ptr.unsafe_load[width=w_sz](d)
                                acc_b_ptr.unsafe_store(d, gb + du)

                    vectorize[width](D, params_only)

            comptime if need_acc_w:

                def flush_all_w[w_sz: Int](d: Int) {imm dw_ptr, imm acc_w_ptr}:
                    var gw = dw_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    dw_ptr.unsafe_store(
                        d,
                        (gw + acc_w_ptr.unsafe_load[width=w_sz](d)).cast[dt](),
                    )

                vectorize[width](D, flush_all_w)

            comptime if need_acc_b:

                def flush_all_b[
                    w_sz: Int
                ](d: Int) {imm dbias_ptr, imm acc_b_ptr}:
                    var gb = dbias_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    dbias_ptr.unsafe_store(
                        d,
                        (gb + acc_b_ptr.unsafe_load[width=w_sz](d)).cast[dt](),
                    )

                vectorize[width](D, flush_all_b)
