from max.algorithm import parallelize
from std.math import exp, log
from std.os import abort

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
)


struct CROSS_ENTROPY_IDX:
    """Fused numerically stable CrossEntropyLoss for integer targets."""

    @staticmethod
    def result_shape(
        logits_shape: TensorShape, targets_shape: TensorShape
    ) -> TensorShape:
        """Return scalar mean-reduced loss shape `(1,)`."""
        if logits_shape.rank() < 2:
            abort("CrossEntropyLoss logits must have rank >= 2")
        if targets_shape.rank() != logits_shape.rank() - 1:
            abort(
                "CrossEntropyLoss integer targets rank must equal"
                " logits.rank() - 1"
            )
        for i in range(targets_shape.rank()):
            if logits_shape[i] != targets_shape[i]:
                abort(
                    "CrossEntropyLoss logits and targets batch shape mismatch"
                )
        return TensorShape(1)

    @staticmethod
    def forward[
        F: DType,
        I: DType,
        //,
        logits_shape: TensorShape,
        targets_shape: TensorShape,
    ](
        res: MutTensorView[F, _],
        logits: ImmTensorView[F, _],
        targets: ImmTensorView[I, _],
    ) where (F.is_floating_point() and I.is_integral()):
        """Compute mean cross-entropy loss with max-shifted log-sum-exp."""
        comptime N = targets_shape.num_elements()
        comptime C = logits_shape[logits_shape.rank() - 1]
        comptime acc_dt = accum_dtype[F]()
        comptime assert (
            logits_shape.num_elements() == N * C
        ), "CrossEntropyLoss logits/targets shape mismatch"

        comptime if acc_dt.is_floating_point():
            var total_loss = Scalar[acc_dt](0.0)
            for n in range(N):
                var tgt = Int(targets[n])
                if tgt < 0 or tgt >= C:
                    abort("CrossEntropyLoss target index out of bounds")
                var base = n * C
                var row_max = logits[base].cast[acc_dt]()
                for c in range(1, C):
                    var v = logits[base + c].cast[acc_dt]()
                    if v > row_max:
                        row_max = v
                var sum_exp = Scalar[acc_dt](0.0)
                for c in range(C):
                    sum_exp += exp(logits[base + c].cast[acc_dt]() - row_max)
                total_loss += (
                    row_max - logits[base + tgt].cast[acc_dt]()
                ) + log(sum_exp)
            res[0] = (total_loss / Scalar[acc_dt](N)).cast[F]()

    @staticmethod
    def backward[
        F: DType,
        I: DType,
        //,
        ug_shape: TensorShape,
        logits_shape: TensorShape,
        targets_shape: TensorShape,
    ](
        ug: ImmTensorView[F, _],
        logits: ImmTensorView[F, _],
        targets: ImmTensorView[I, _],
        grad_logits: MutTensorView[F, _],
    ) where (F.is_floating_point() and I.is_integral()):
        """Accumulate `(softmax(logits) - one_hot(targets)) * ug / N`."""
        comptime N = targets_shape.num_elements()
        comptime C = logits_shape[logits_shape.rank() - 1]
        comptime acc_dt = accum_dtype[F]()
        comptime assert (
            logits_shape.num_elements() == N * C
        ), "CrossEntropyLoss logits/targets shape mismatch"

        comptime if acc_dt.is_floating_point():
            var scale = ug[0].cast[acc_dt]() / Scalar[acc_dt](N)
            var log_ptr = logits.data()
            var tgt_ptr = targets.data()
            var gl_ptr = grad_logits.data()

            def row_bw(
                n: Int,
            ) {imm log_ptr, imm tgt_ptr, imm gl_ptr, imm scale}:
                var tgt = Int(tgt_ptr[unsafe_offset=n])
                if tgt < 0 or tgt >= C:
                    abort("CrossEntropyLoss target index out of bounds")
                var base = n * C
                var row_max = log_ptr[unsafe_offset=base].cast[acc_dt]()
                for c in range(1, C):
                    var v = log_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    if v > row_max:
                        row_max = v
                var sum_exp = Scalar[acc_dt](0.0)
                for c in range(C):
                    sum_exp += exp(
                        log_ptr[unsafe_offset=base + c].cast[acc_dt]() - row_max
                    )
                var inv_sum = Scalar[acc_dt](1.0) / sum_exp
                for c in range(C):
                    var prob = (
                        exp(
                            log_ptr[unsafe_offset=base + c].cast[acc_dt]()
                            - row_max
                        )
                        * inv_sum
                    )
                    var target_val = Scalar[acc_dt](
                        1.0
                    ) if c == tgt else Scalar[acc_dt](0.0)
                    var g_old = gl_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    gl_ptr.unsafe_store(
                        base + c,
                        (g_old + scale * (prob - target_val)).cast[F](),
                    )

            comptime if N * C >= PARALLEL_ELEM_THRESHOLD and N >= 2:
                parallelize(row_bw, N)
            else:
                for n in range(N):
                    row_bw(n)
