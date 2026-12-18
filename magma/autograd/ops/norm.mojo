from max.algorithm import parallelize
from std.math import sqrt
from std.os import abort

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
)
from magma.autograd.attributes import Attribute, AttributeVector


@always_inline
def _row_mean_rstd[
    dt: DType, acc_dt: DType
](
    x_ptr: ImmPointer[Scalar[dt], _],
    base: Int,
    d_dim: Int,
    eps: Scalar[acc_dt],
) -> Tuple[Scalar[acc_dt], Scalar[acc_dt]] where acc_dt.is_floating_point():
    var inv_d = Scalar[acc_dt](1.0 / Float64(d_dim))
    var mean = Scalar[acc_dt](0.0)
    for d in range(d_dim):
        mean += x_ptr[unsafe_offset=base + d].cast[acc_dt]()
    mean *= inv_d

    var var_sum = Scalar[acc_dt](0.0)
    for d in range(d_dim):
        var diff = x_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
        var_sum += diff * diff
    var rstd = Scalar[acc_dt](1.0) / sqrt(var_sum * inv_d + eps)
    return (mean, rstd)


@always_inline
def _row_rrms[
    dt: DType, acc_dt: DType
](
    x_ptr: ImmPointer[Scalar[dt], _],
    base: Int,
    d_dim: Int,
    eps: Scalar[acc_dt],
) -> Scalar[acc_dt] where acc_dt.is_floating_point():
    var inv_d = Scalar[acc_dt](1.0 / Float64(d_dim))
    var sq_sum = Scalar[acc_dt](0.0)
    for d in range(d_dim):
        var v = x_ptr[unsafe_offset=base + d].cast[acc_dt]()
        sq_sum += v * v
    return Scalar[acc_dt](1.0) / sqrt(sq_sum * inv_d + eps)


struct LAYERNORM:
    """Fused Layer Normalization over the trailing feature dimension."""

    @staticmethod
    def result_shape(
        x_shape: TensorShape, w_shape: TensorShape, b_shape: TensorShape
    ) -> TensorShape:
        """Validate parameter shapes and return `x_shape`."""
        if x_shape.rank() < 1:
            abort("LAYERNORM requires input rank >= 1")
        var d_dim = x_shape[x_shape.rank() - 1]
        if (
            w_shape.rank() != 1
            or b_shape.rank() != 1
            or w_shape[0] != d_dim
            or b_shape[0] != d_dim
        ):
            abort("LAYERNORM weight and bias must have shape (D,)")
        return x_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _],
        x: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Forward pass of LayerNorm using two-pass centered variance."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-5))
                .to_scalar[acc_dt]()
            )
            var res_ptr = res.data()
            var x_ptr = x.data()
            var w_ptr = w.data()
            var b_ptr = b.data()

            def row_fw(
                n: Int,
            ) {imm res_ptr, imm x_ptr, imm w_ptr, imm b_ptr, imm eps}:
                var base = n * D
                var stats = _row_mean_rstd[dt, acc_dt](x_ptr, base, D, eps)
                var mean = stats[0]
                var rstd = stats[1]
                for d in range(D):
                    var xhat = (
                        x_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                    ) * rstd
                    var y = (
                        xhat * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        + b_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    res_ptr.unsafe_store(base + d, y.cast[dt]())

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_fw, N)
            else:
                for n in range(N):
                    row_fw(n)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        x: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        b: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward pass of LayerNorm accumulating gradients for x, w, or b."""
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

            comptime if tensor_id == 0:
                var ug_ptr = ug.data()
                var x_ptr = x.data()
                var w_ptr = w.data()
                var g_ptr = grad.data()

                def row_bw(
                    n: Int,
                ) {
                    imm ug_ptr,
                    imm x_ptr,
                    imm w_ptr,
                    imm g_ptr,
                    imm eps,
                    imm inv_d,
                }:
                    var base = n * D
                    var stats = _row_mean_rstd[dt, acc_dt](x_ptr, base, D, eps)
                    var mean = stats[0]
                    var rstd = stats[1]

                    var s1 = Scalar[acc_dt](0.0)
                    var s2 = Scalar[acc_dt](0.0)
                    for d in range(D):
                        var xhat = (
                            x_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                        ) * rstd
                        var dy = (
                            ug_ptr[unsafe_offset=base + d].cast[acc_dt]()
                            * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        )
                        s1 += dy
                        s2 += dy * xhat

                    for d in range(D):
                        var xhat = (
                            x_ptr[unsafe_offset=base + d].cast[acc_dt]() - mean
                        ) * rstd
                        var dy = (
                            ug_ptr[unsafe_offset=base + d].cast[acc_dt]()
                            * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        )
                        var dx = rstd * (dy - (s1 + xhat * s2) * inv_d)
                        var g_old = g_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        g_ptr.unsafe_store(base + d, (g_old + dx).cast[dt]())

                comptime if (
                    x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
                ):
                    parallelize(row_bw, N)
                else:
                    for n in range(N):
                        row_bw(n)
            elif tensor_id == 1:
                var acc = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                var x_ptr = x.data()
                for n in range(N):
                    var base = n * D
                    var stats = _row_mean_rstd[dt, acc_dt](x_ptr, base, D, eps)
                    var mean = stats[0]
                    var rstd = stats[1]
                    for d in range(D):
                        var xhat = (x[base + d].cast[acc_dt]() - mean) * rstd
                        acc[d] += ug[base + d].cast[acc_dt]() * xhat
                for d in range(D):
                    var g_old = grad[d].cast[acc_dt]()
                    grad[d] = (g_old + acc[d]).cast[dt]()
            else:
                var acc = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                for n in range(N):
                    var base = n * D
                    for d in range(D):
                        acc[d] += ug[base + d].cast[acc_dt]()
                for d in range(D):
                    var g_old = grad[d].cast[acc_dt]()
                    grad[d] = (g_old + acc[d]).cast[dt]()


struct RMSNORM:
    """Fused Root Mean Square Normalization over the trailing dimension."""

    @staticmethod
    def result_shape(x_shape: TensorShape, w_shape: TensorShape) -> TensorShape:
        """Validate weight shape and return `x_shape`."""
        if x_shape.rank() < 1:
            abort("RMSNORM requires input rank >= 1")
        var d_dim = x_shape[x_shape.rank() - 1]
        if w_shape.rank() != 1 or w_shape[0] != d_dim:
            abort("RMSNORM weight must have shape (D,)")
        return x_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _],
        x: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Forward pass of RMSNorm."""
        comptime D = x_shape[x_shape.rank() - 1]
        comptime N = x_shape.num_elements() // D
        comptime acc_dt = accum_dtype[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = (
                attributes["eps"]
                .or_else(Attribute("eps", 1e-6))
                .to_scalar[acc_dt]()
            )
            var res_ptr = res.data()
            var x_ptr = x.data()
            var w_ptr = w.data()

            def row_fw(n: Int) {imm res_ptr, imm x_ptr, imm w_ptr, imm eps}:
                var base = n * D
                var rrms = _row_rrms[dt, acc_dt](x_ptr, base, D, eps)
                for d in range(D):
                    var y = (
                        x_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        * rrms
                        * w_ptr[unsafe_offset=d].cast[acc_dt]()
                    )
                    res_ptr.unsafe_store(base + d, y.cast[dt]())

            comptime if (
                x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
            ):
                parallelize(row_fw, N)
            else:
                for n in range(N):
                    row_fw(n)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        x: ImmTensorView[dt, _],
        w: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward pass of RMSNorm accumulating gradients for x or weight."""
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

            comptime if tensor_id == 0:
                var ug_ptr = ug.data()
                var x_ptr = x.data()
                var w_ptr = w.data()
                var g_ptr = grad.data()

                def row_bw(
                    n: Int,
                ) {
                    imm ug_ptr,
                    imm x_ptr,
                    imm w_ptr,
                    imm g_ptr,
                    imm eps,
                    imm inv_d,
                }:
                    var base = n * D
                    var rrms = _row_rrms[dt, acc_dt](x_ptr, base, D, eps)
                    var rrms2 = rrms * rrms
                    var c = Scalar[acc_dt](0.0)
                    for d in range(D):
                        var x_d = x_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        var dy = (
                            ug_ptr[unsafe_offset=base + d].cast[acc_dt]()
                            * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        )
                        c += dy * x_d
                    c *= inv_d

                    for d in range(D):
                        var x_d = x_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        var dy = (
                            ug_ptr[unsafe_offset=base + d].cast[acc_dt]()
                            * w_ptr[unsafe_offset=d].cast[acc_dt]()
                        )
                        var dx = rrms * (dy - x_d * rrms2 * c)
                        var g_old = g_ptr[unsafe_offset=base + d].cast[acc_dt]()
                        g_ptr.unsafe_store(base + d, (g_old + dx).cast[dt]())

                comptime if (
                    x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
                ):
                    parallelize(row_bw, N)
                else:
                    for n in range(N):
                        row_bw(n)
            else:
                var acc = List[Scalar[acc_dt]](
                    length=D, fill=Scalar[acc_dt](0.0)
                )
                var x_ptr = x.data()
                for n in range(N):
                    var base = n * D
                    var rrms = _row_rrms[dt, acc_dt](x_ptr, base, D, eps)
                    for d in range(D):
                        var xhat = x[base + d].cast[acc_dt]() * rrms
                        acc[d] += ug[base + d].cast[acc_dt]() * xhat
                for d in range(D):
                    var g_old = grad[d].cast[acc_dt]()
                    grad[d] = (g_old + acc[d]).cast[dt]()
