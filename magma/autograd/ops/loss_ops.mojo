from max.algorithm import parallelize
from std.algorithm.functional import vectorize
from std.math import exp, log, max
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

from .mlops import SILU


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


struct L1_LOSS:
    """Mean Absolute Error (L1) loss operator."""

    @staticmethod
    def result_shape(
        pred_shape: TensorShape, target_shape: TensorShape
    ) -> TensorShape:
        """Validate matching shapes and return scalar shape `(1,)`."""
        if pred_shape != target_shape:
            abort("L1Loss pred and target shapes must match")
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType,
        //,
        pred_shape: TensorShape,
        target_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        pred: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute mean `|pred - target|`."""
        comptime N = pred_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            comptime width = nelts_of[acc_dt]()
            var pred_ptr = pred.data()
            var tgt_ptr = target.data()
            var acc_v = SIMD[acc_dt, width](0.0)
            var acc_t = Scalar[acc_dt](0.0)

            def step[
                w: Int
            ](idx: Int) {mut acc_v, mut acc_t, imm pred_ptr, imm tgt_ptr}:
                comptime if w == width:
                    var diff = (
                        pred_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                        - tgt_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                    )
                    acc_v += abs(diff)
                else:
                    var diff = (
                        pred_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                        - tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    )
                    acc_t += abs(diff).reduce_add()

            vectorize[width](N, step)
            res[0] = ((acc_v.reduce_add() + acc_t) / Scalar[acc_dt](N)).cast[
                dt
            ]()

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        pred_shape: TensorShape,
        target_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        pred: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate subgradient of mean L1 loss."""
        comptime N = pred_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var scale = ug[0].cast[acc_dt]() / Scalar[acc_dt](N)
            comptime if tensor_id == 1:
                scale = -scale
            var pred_ptr = pred.data()
            var tgt_ptr = target.data()
            var g_ptr = grad.data()

            def step[
                w: Int
            ](idx: Int) {imm pred_ptr, imm tgt_ptr, imm g_ptr, imm scale}:
                var d = (
                    pred_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    - tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                )
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var sgn = d.gt(zero).select(one, d.lt(zero).select(-one, zero))
                var old = g_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                g_ptr.unsafe_store(
                    idx, (old + SIMD[acc_dt, w](scale) * sgn).cast[dt]()
                )

            vectorize[nelts_of[acc_dt]()](N, step)


struct HUBER_LOSS:
    """Mean Huber (smooth L1 with `delta`) loss operator."""

    @staticmethod
    def result_shape(
        pred_shape: TensorShape, target_shape: TensorShape
    ) -> TensorShape:
        """Validate matching shapes and return scalar shape `(1,)`."""
        if pred_shape != target_shape:
            abort("HuberLoss pred and target shapes must match")
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType,
        //,
        pred_shape: TensorShape,
        target_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _],
        pred: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute mean Huber loss with threshold `delta`."""
        comptime delta_f64 = attributes["delta"].or_else(
            Attribute("delta", 1.0)
        ).to_scalar[DType.float64]()
        comptime assert delta_f64 > 0.0, "HuberLoss delta must be > 0"
        comptime N = pred_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            comptime width = nelts_of[acc_dt]()
            var delta = Scalar[acc_dt](delta_f64)
            var pred_ptr = pred.data()
            var tgt_ptr = target.data()
            var acc_v = SIMD[acc_dt, width](0.0)
            var acc_t = Scalar[acc_dt](0.0)

            def step[
                w: Int
            ](idx: Int) {
                mut acc_v, mut acc_t, imm pred_ptr, imm tgt_ptr, imm delta
            }:
                comptime if w == width:
                    var d = (
                        pred_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                        - tgt_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                    )
                    var ad = abs(d)
                    var dv = SIMD[acc_dt, width](delta)
                    var half = SIMD[acc_dt, width](0.5)
                    acc_v += ad.lt(dv).select(
                        half * d * d, dv * (ad - half * dv)
                    )
                else:
                    var d = (
                        pred_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                        - tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    )
                    var ad = abs(d)
                    var dv = SIMD[acc_dt, w](delta)
                    var half = SIMD[acc_dt, w](0.5)
                    acc_t += (
                        ad.lt(dv)
                        .select(half * d * d, dv * (ad - half * dv))
                        .reduce_add()
                    )

            vectorize[width](N, step)
            res[0] = ((acc_v.reduce_add() + acc_t) / Scalar[acc_dt](N)).cast[
                dt
            ]()

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        pred_shape: TensorShape,
        target_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        pred: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradient of mean Huber loss."""
        comptime delta_f64 = attributes["delta"].or_else(
            Attribute("delta", 1.0)
        ).to_scalar[DType.float64]()
        comptime assert delta_f64 > 0.0, "HuberLoss delta must be > 0"
        comptime N = pred_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var delta = Scalar[acc_dt](delta_f64)
            var scale = ug[0].cast[acc_dt]() / Scalar[acc_dt](N)
            comptime if tensor_id == 1:
                scale = -scale
            var pred_ptr = pred.data()
            var tgt_ptr = target.data()
            var g_ptr = grad.data()

            def step[
                w: Int
            ](idx: Int) {
                imm pred_ptr, imm tgt_ptr, imm g_ptr, imm scale, imm delta
            }:
                var d = (
                    pred_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    - tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                )
                var dv = SIMD[acc_dt, w](delta)
                var gd = d.clamp(-dv, dv)
                var old = g_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                g_ptr.unsafe_store(
                    idx, (old + SIMD[acc_dt, w](scale) * gd).cast[dt]()
                )

            vectorize[nelts_of[acc_dt]()](N, step)


struct BCE_WITH_LOGITS:
    """Numerically stable mean binary cross-entropy with logits operator."""

    @staticmethod
    def result_shape(
        logits_shape: TensorShape, target_shape: TensorShape
    ) -> TensorShape:
        """Validate matching shapes and return scalar shape `(1,)`."""
        if logits_shape != target_shape:
            abort("BCEWithLogitsLoss logits and target shapes must match")
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType,
        //,
        logits_shape: TensorShape,
        target_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        logits: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute mean `max(z, 0) - z*t + log(1 + exp(-|z|))`."""
        comptime N = logits_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            comptime width = nelts_of[acc_dt]()
            var log_ptr = logits.data()
            var tgt_ptr = target.data()
            var acc_v = SIMD[acc_dt, width](0.0)
            var acc_t = Scalar[acc_dt](0.0)

            def step[
                w: Int
            ](idx: Int) {mut acc_v, mut acc_t, imm log_ptr, imm tgt_ptr}:
                comptime if w == width:
                    var z = log_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                    var t = tgt_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
                    var zero = SIMD[acc_dt, width](0.0)
                    var one = SIMD[acc_dt, width](1.0)
                    acc_v += max(z, zero) - z * t + log(one + exp(-abs(z)))
                else:
                    var z = log_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    var t = tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    var zero = SIMD[acc_dt, w](0.0)
                    var one = SIMD[acc_dt, w](1.0)
                    acc_t += (
                        max(z, zero) - z * t + log(one + exp(-abs(z)))
                    ).reduce_add()

            vectorize[width](N, step)
            res[0] = ((acc_v.reduce_add() + acc_t) / Scalar[acc_dt](N)).cast[
                dt
            ]()

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        logits_shape: TensorShape,
        target_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        logits: ImmTensorView[dt, _],
        target: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradient of mean BCEWithLogitsLoss."""
        comptime N = logits_shape.num_elements()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var scale = ug[0].cast[acc_dt]() / Scalar[acc_dt](N)
            var log_ptr = logits.data()
            var tgt_ptr = target.data()
            var g_ptr = grad.data()

            def step[
                w: Int
            ](idx: Int) {imm log_ptr, imm tgt_ptr, imm g_ptr, imm scale}:
                var z = log_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var old = g_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                comptime if tensor_id == 0:
                    var t = tgt_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                    var dz = SILU._sigmoid_safe(z) - t
                    g_ptr.unsafe_store(
                        idx, (old + SIMD[acc_dt, w](scale) * dz).cast[dt]()
                    )
                else:
                    g_ptr.unsafe_store(
                        idx, (old - SIMD[acc_dt, w](scale) * z).cast[dt]()
                    )

            vectorize[nelts_of[acc_dt]()](N, step)
