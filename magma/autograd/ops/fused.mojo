from max.algorithm import parallelize
from std.math import exp, sqrt
from std.os import abort

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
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
        t1_shape: TensorShape, t2_shape: TensorShape, b_shape: TensorShape
    ) -> TensorShape:
        """Validate operand shapes and return `matmul_result_shape`."""
        var out_shape = matmul_result_shape(t1_shape, t2_shape)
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
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
    ):
        """Compute `res = t1 @ t2 + b` in a single tiled pass."""
        batched_dot_bias[t1_shape, t2_shape](res, t1, t2, b)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        b_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Accumulate gradients for `t1`, `t2`, or 1D bias `b`."""
        comptime if tensor_id < 2:
            batched_dot_backward[tensor_id, ug_shape, t1_shape, t2_shape](
                ug, t1, t2, grad
            )
        else:
            comptime N = b_shape[0]
            comptime M_total = ug_shape.num_elements() // N
            comptime acc_dt = accum_dtype[dt]()
            var acc = List[Scalar[acc_dt]](length=N, fill=Scalar[acc_dt](0.0))
            var ug_ptr = ug.data()
            for m in range(M_total):
                var base = m * N
                for n in range(N):
                    acc[n] += ug_ptr[unsafe_offset=base + n].cast[acc_dt]()
            var grad_ptr = grad.data()
            for n in range(N):
                var g_old = grad_ptr[unsafe_offset=n].cast[acc_dt]()
                grad_ptr.unsafe_store(n, (g_old + acc[n]).cast[dt]())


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

                var row_max = x_ptr[unsafe_offset=base].cast[acc_dt]() * scale
                for c in range(1, limit):
                    var v = x_ptr[unsafe_offset=base + c].cast[acc_dt]() * scale
                    if v > row_max:
                        row_max = v

                var sum_exp = Scalar[acc_dt](0.0)
                for c in range(limit):
                    var v = x_ptr[unsafe_offset=base + c].cast[acc_dt]() * scale
                    var e = exp(v - row_max)
                    res_ptr.unsafe_store(base + c, e.cast[dt]())
                    sum_exp += e

                var inv_sum = Scalar[acc_dt](1.0) / sum_exp
                for c in range(limit):
                    var p = (
                        res_ptr[unsafe_offset=base + c].cast[acc_dt]() * inv_sum
                    )
                    res_ptr.unsafe_store(base + c, p.cast[dt]())

                for c in range(limit, C):
                    res_ptr.unsafe_store(base + c, zero)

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

                var dot = Scalar[acc_dt](0.0)
                for c in range(limit):
                    dot += (
                        ug_ptr[unsafe_offset=base + c].cast[acc_dt]()
                        * p_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    )

                for c in range(limit):
                    var p = p_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    var du = ug_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    var dx = scale * p * (du - dot)
                    var g_old = g_ptr[unsafe_offset=base + c].cast[acc_dt]()
                    g_ptr.unsafe_store(base + c, (g_old + dx).cast[dt]())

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
                var sq_sum = Scalar[acc_dt](0.0)
                for d in range(D):
                    var s_val = (
                        a_ptr[unsafe_offset=base + d]
                        + b_ptr[unsafe_offset=base + d]
                    )
                    s_ptr.unsafe_store(base + d, s_val)
                    var sv = s_val.cast[acc_dt]()
                    sq_sum += sv * sv
                var rrms = Scalar[acc_dt](1.0) / sqrt(sq_sum * inv_d + eps)
                for d in range(D):
                    var sv = s_ptr[unsafe_offset=base + d].cast[acc_dt]()
                    var out_v = (
                        sv * rrms * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    y_ptr.unsafe_store(base + d, out_v.cast[dt]())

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
                var c = Scalar[acc_dt](0.0)
                for d in range(D):
                    var s_d = s_ptr[unsafe_offset=base + d].cast[acc_dt]()
                    var dy_w = (
                        dy_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    c += dy_w * s_d
                c *= inv_d

                for d in range(D):
                    var s_d = s_ptr[unsafe_offset=base + d].cast[acc_dt]()
                    var dy_w = (
                        dy_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    var dx_norm = rrms * (dy_w - s_d * rrms2 * c)
                    var dx_tot = (
                        ds_ptr[unsafe_offset=base + d].cast[acc_dt]() + dx_norm
                    )
                    comptime if same_ab:
                        var ga = da_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        da_ptr.unsafe_store(
                            base + d, (ga + dx_tot + dx_tot).cast[dt]()
                        )
                    else:
                        comptime if req_a:
                            var ga = da_ptr[unsafe_offset=base + d].cast[
                                acc_dt
                            ]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot).cast[dt]()
                            )
                        comptime if req_b:
                            var gb = db_ptr[unsafe_offset=base + d].cast[
                                acc_dt
                            ]()
                            db_ptr.unsafe_store(
                                base + d, (gb + dx_tot).cast[dt]()
                            )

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

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var acc = List[Scalar[acc_dt]](length=D, fill=Scalar[acc_dt](0.0))
            var s_ptr = s.data()
            for n in range(N):
                var base = n * D
                var rrms = _row_rrms[dt, acc_dt](s_ptr, base, D, eps)
                for d in range(D):
                    var xhat = s[base + d].cast[acc_dt]() * rrms
                    acc[d] += dy[base + d].cast[acc_dt]() * xhat
            for d in range(D):
                var g_old = dw[d].cast[acc_dt]()
                dw[d] = (g_old + acc[d]).cast[dt]()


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
                var mean = Scalar[acc_dt](0.0)
                for d in range(D):
                    var s_val = (
                        a_ptr[unsafe_offset=base + d]
                        + b_ptr[unsafe_offset=base + d]
                    )
                    s_ptr.unsafe_store(base + d, s_val)
                    mean += s_val.cast[acc_dt]()
                mean *= inv_d

                var var_sum = Scalar[acc_dt](0.0)
                for d in range(D):
                    var diff = (
                        s_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                    )
                    var_sum += diff * diff
                var rstd = Scalar[acc_dt](1.0) / sqrt(var_sum * inv_d + eps)

                for d in range(D):
                    var xhat = (
                        s_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                    ) * rstd
                    var out_v = (
                        xhat * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        + bias_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    y_ptr.unsafe_store(base + d, out_v.cast[dt]())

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

                var s1 = Scalar[acc_dt](0.0)
                var s2 = Scalar[acc_dt](0.0)
                for d in range(D):
                    var xhat = (
                        s_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                    ) * rstd
                    var dy_w = (
                        dy_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    s1 += dy_w
                    s2 += dy_w * xhat

                for d in range(D):
                    var xhat = (
                        s_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                    ) * rstd
                    var dy_w = (
                        dy_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    var dx_norm = rstd * (dy_w - (s1 + xhat * s2) * inv_d)
                    var dx_tot = (
                        ds_ptr[unsafe_offset=base + d].cast[acc_dt]() + dx_norm
                    )
                    comptime if same_ab:
                        var ga = da_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        da_ptr.unsafe_store(
                            base + d, (ga + dx_tot + dx_tot).cast[dt]()
                        )
                    else:
                        comptime if req_a:
                            var ga = da_ptr[unsafe_offset=base + d].cast[
                                acc_dt
                            ]()
                            da_ptr.unsafe_store(
                                base + d, (ga + dx_tot).cast[dt]()
                            )
                        comptime if req_b:
                            var gb = db_ptr[unsafe_offset=base + d].cast[
                                acc_dt
                            ]()
                            db_ptr.unsafe_store(
                                base + d, (gb + dx_tot).cast[dt]()
                            )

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

        comptime if acc_dt.is_floating_point():
            comptime if req_w:
                var eps = (
                    attributes["eps"]
                    .or_else(Attribute("eps", 1e-5))
                    .to_scalar[acc_dt]()
                )
                var acc_w = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                var s_ptr = s.data()
                for n in range(N):
                    var base = n * D
                    var stats = _row_mean_rstd[dt, acc_dt](s_ptr, base, D, eps)
                    var mean = stats[0]
                    var rstd = stats[1]
                    for d in range(D):
                        var xhat = (s[base + d].cast[acc_dt]() - mean) * rstd
                        acc_w[d] += dy[base + d].cast[acc_dt]() * xhat
                for d in range(D):
                    var g_old = dw[d].cast[acc_dt]()
                    dw[d] = (g_old + acc_w[d]).cast[dt]()

            comptime if req_bias:
                var acc_b = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                for n in range(N):
                    var base = n * D
                    for d in range(D):
                        acc_b[d] += dy[base + d].cast[acc_dt]()
                for d in range(D):
                    var g_old = dbias[d].cast[acc_dt]()
                    dbias[d] = (g_old + acc_b[d]).cast[dt]()
