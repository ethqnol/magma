from max.algorithm import parallelize
from std.algorithm.functional import vectorize
from std.math import sqrt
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


@always_inline
def _row_mean_rstd[
    dt: DType, acc_dt: DType
](
    x_ptr: ImmPointer[Scalar[dt], _],
    base: Int,
    d_dim: Int,
    eps: Scalar[acc_dt],
) -> Tuple[Scalar[acc_dt], Scalar[acc_dt]] where acc_dt.is_floating_point():
    comptime width = nelts_of[dt]()
    var inv_d = Scalar[acc_dt](1.0 / Float64(d_dim))

    var sum_v = SIMD[acc_dt, width](0.0)
    var sum_t = Scalar[acc_dt](0.0)

    def mean_step[w: Int](d: Int) {mut sum_v, mut sum_t, imm x_ptr, imm base}:
        comptime if w == width:
            sum_v += x_ptr.unsafe_load[width=width](base + d).cast[acc_dt]()
        else:
            sum_t += (
                x_ptr.unsafe_load[width=w](base + d).cast[acc_dt]().reduce_add()
            )

    vectorize[width](d_dim, mean_step)
    var mean = (sum_v.reduce_add() + sum_t) * inv_d

    var var_v = SIMD[acc_dt, width](0.0)
    var var_t = Scalar[acc_dt](0.0)

    def var_step[
        w: Int
    ](d: Int) {mut var_v, mut var_t, imm x_ptr, imm base, imm mean}:
        comptime if w == width:
            var diff = (
                x_ptr.unsafe_load[width=width](base + d).cast[acc_dt]() - mean
            )
            var_v = diff.fma(diff, var_v)
        else:
            var diff = (
                x_ptr.unsafe_load[width=w](base + d).cast[acc_dt]() - mean
            )
            var_t += (diff * diff).reduce_add()

    vectorize[width](d_dim, var_step)
    var rstd = Scalar[acc_dt](1.0) / sqrt(
        (var_v.reduce_add() + var_t) * inv_d + eps
    )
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
    comptime width = nelts_of[dt]()
    var inv_d = Scalar[acc_dt](1.0 / Float64(d_dim))

    var sq_v = SIMD[acc_dt, width](0.0)
    var sq_t = Scalar[acc_dt](0.0)

    def sq_step[w: Int](d: Int) {mut sq_v, mut sq_t, imm x_ptr, imm base}:
        comptime if w == width:
            var v = x_ptr.unsafe_load[width=width](base + d).cast[acc_dt]()
            sq_v = v.fma(v, sq_v)
        else:
            var v = x_ptr.unsafe_load[width=w](base + d).cast[acc_dt]()
            sq_t += (v * v).reduce_add()

    vectorize[width](d_dim, sq_step)
    return Scalar[acc_dt](1.0) / sqrt((sq_v.reduce_add() + sq_t) * inv_d + eps)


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
        comptime width = nelts_of[dt]()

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

                def norm_step[
                    w_sz: Int
                ](d: Int) {
                    imm res_ptr,
                    imm x_ptr,
                    imm w_ptr,
                    imm b_ptr,
                    imm base,
                    imm mean,
                    imm rstd,
                }:
                    var xhat = (
                        x_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        - mean
                    ) * rstd
                    var y = xhat.fma(
                        w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt](),
                        b_ptr.unsafe_load[width=w_sz](d).cast[acc_dt](),
                    )
                    res_ptr.unsafe_store(base + d, y.cast[dt]())

                vectorize[width](D, norm_step)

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
        comptime width = nelts_of[dt]()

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
                        imm ug_ptr,
                        imm x_ptr,
                        imm w_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                    }:
                        comptime if w_sz == width:
                            var xhat = (
                                x_ptr.unsafe_load[width=width](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var dy = (
                                ug_ptr.unsafe_load[width=width](base + d).cast[
                                    acc_dt
                                ]()
                                * w_ptr.unsafe_load[width=width](d).cast[
                                    acc_dt
                                ]()
                            )
                            s1_v += dy
                            s2_v = dy.fma(xhat, s2_v)
                        else:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var dy = (
                                ug_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                * w_ptr.unsafe_load[width=w_sz](d).cast[
                                    acc_dt
                                ]()
                            )
                            s1_t += dy.reduce_add()
                            s2_t += (dy * xhat).reduce_add()

                    vectorize[width](D, reduce_step)
                    var s1 = (s1_v.reduce_add() + s1_t) * inv_d
                    var s2 = (s2_v.reduce_add() + s2_t) * inv_d

                    def store_step[
                        w_sz: Int
                    ](d: Int) {
                        imm ug_ptr,
                        imm x_ptr,
                        imm w_ptr,
                        imm g_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                        imm s1,
                        imm s2,
                    }:
                        var xhat = (
                            x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            - mean
                        ) * rstd
                        var dy = (
                            ug_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        var dx = rstd * (dy - (s1 + xhat * s2))
                        var g_old = g_ptr.unsafe_load[width=w_sz](
                            base + d
                        ).cast[acc_dt]()
                        g_ptr.unsafe_store(base + d, (g_old + dx).cast[dt]())

                    vectorize[width](D, store_step)

                comptime if (
                    x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
                ):
                    parallelize(row_bw, N)
                else:
                    for n in range(N):
                        row_bw(n)
            elif tensor_id == 1:
                var ug_ptr = ug.data()
                var x_ptr = x.data()
                var g_ptr = grad.data()

                comptime if dt == acc_dt:
                    for n in range(N):
                        var base = n * D
                        var stats = _row_mean_rstd[dt, acc_dt](
                            x_ptr, base, D, eps
                        )
                        var mean = stats[0]
                        var rstd = stats[1]

                        def dw_inplace[
                            w_sz: Int
                        ](d: Int) {
                            imm g_ptr,
                            imm ug_ptr,
                            imm x_ptr,
                            imm base,
                            imm mean,
                            imm rstd,
                        }:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var du = ug_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            g_ptr.unsafe_store(
                                d, du.fma(xhat, g_old).cast[dt]()
                            )

                        vectorize[width](D, dw_inplace)
                else:
                    var acc = List[Scalar[acc_dt]](
                        length=D, fill=Scalar[acc_dt](0.0)
                    )
                    var acc_ptr = acc.unsafe_ptr()
                    for n in range(N):
                        var base = n * D
                        var stats = _row_mean_rstd[dt, acc_dt](
                            x_ptr, base, D, eps
                        )
                        var mean = stats[0]
                        var rstd = stats[1]

                        def dw_step[
                            w_sz: Int
                        ](d: Int) {
                            imm acc_ptr,
                            imm ug_ptr,
                            imm x_ptr,
                            imm base,
                            imm mean,
                            imm rstd,
                        }:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var du = ug_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            acc_ptr.unsafe_store(
                                d,
                                du.fma(
                                    xhat, acc_ptr.unsafe_load[width=w_sz](d)
                                ),
                            )

                        vectorize[width](D, dw_step)

                    def flush_w[w_sz: Int](d: Int) {imm g_ptr, imm acc_ptr}:
                        var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                            acc_dt
                        ]()
                        g_ptr.unsafe_store(
                            d,
                            (g_old + acc_ptr.unsafe_load[width=w_sz](d)).cast[
                                dt
                            ](),
                        )

                    vectorize[width](D, flush_w)
            else:
                var ug_ptr = ug.data()
                var g_ptr = grad.data()

                comptime if dt == acc_dt:
                    for n in range(N):
                        var base = n * D

                        def db_inplace[
                            w_sz: Int
                        ](d: Int) {imm g_ptr, imm ug_ptr, imm base}:
                            var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            var du = ug_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            g_ptr.unsafe_store(d, (g_old + du).cast[dt]())

                        vectorize[width](D, db_inplace)
                else:
                    var acc = List[Scalar[acc_dt]](
                        length=D, fill=Scalar[acc_dt](0.0)
                    )
                    var acc_ptr = acc.unsafe_ptr()
                    for n in range(N):
                        var base = n * D

                        def db_step[
                            w_sz: Int
                        ](d: Int) {imm acc_ptr, imm ug_ptr, imm base}:
                            acc_ptr.unsafe_store(
                                d,
                                acc_ptr.unsafe_load[width=w_sz](d)
                                + ug_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ](),
                            )

                        vectorize[width](D, db_step)

                    def flush_b[w_sz: Int](d: Int) {imm g_ptr, imm acc_ptr}:
                        var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                            acc_dt
                        ]()
                        g_ptr.unsafe_store(
                            d,
                            (g_old + acc_ptr.unsafe_load[width=w_sz](d)).cast[
                                dt
                            ](),
                        )

                    vectorize[width](D, flush_b)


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
        comptime width = nelts_of[dt]()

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

                def rms_step[
                    w_sz: Int
                ](d: Int) {
                    imm res_ptr, imm x_ptr, imm w_ptr, imm base, imm rrms
                }:
                    var y = (
                        x_ptr.unsafe_load[width=w_sz](base + d).cast[acc_dt]()
                        * rrms
                        * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                    )
                    res_ptr.unsafe_store(base + d, y.cast[dt]())

                vectorize[width](D, rms_step)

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
        comptime width = nelts_of[dt]()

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

                    var c_v = SIMD[acc_dt, width](0.0)
                    var c_t = Scalar[acc_dt](0.0)

                    def c_step[
                        w_sz: Int
                    ](d: Int) {
                        mut c_v,
                        mut c_t,
                        imm ug_ptr,
                        imm x_ptr,
                        imm w_ptr,
                        imm base,
                    }:
                        comptime if w_sz == width:
                            var x_d = x_ptr.unsafe_load[width=width](
                                base + d
                            ).cast[acc_dt]()
                            var dy = (
                                ug_ptr.unsafe_load[width=width](base + d).cast[
                                    acc_dt
                                ]()
                                * w_ptr.unsafe_load[width=width](d).cast[
                                    acc_dt
                                ]()
                            )
                            c_v = dy.fma(x_d, c_v)
                        else:
                            var x_d = x_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var dy = (
                                ug_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                * w_ptr.unsafe_load[width=w_sz](d).cast[
                                    acc_dt
                                ]()
                            )
                            c_t += (dy * x_d).reduce_add()

                    vectorize[width](D, c_step)
                    var c = (c_v.reduce_add() + c_t) * inv_d * rrms2

                    def dx_step[
                        w_sz: Int
                    ](d: Int) {
                        imm ug_ptr,
                        imm x_ptr,
                        imm w_ptr,
                        imm g_ptr,
                        imm base,
                        imm rrms,
                        imm c,
                    }:
                        var x_d = x_ptr.unsafe_load[width=w_sz](base + d).cast[
                            acc_dt
                        ]()
                        var dy = (
                            ug_ptr.unsafe_load[width=w_sz](base + d).cast[
                                acc_dt
                            ]()
                            * w_ptr.unsafe_load[width=w_sz](d).cast[acc_dt]()
                        )
                        var dx = rrms * (dy - x_d * c)
                        var g_old = g_ptr.unsafe_load[width=w_sz](
                            base + d
                        ).cast[acc_dt]()
                        g_ptr.unsafe_store(base + d, (g_old + dx).cast[dt]())

                    vectorize[width](D, dx_step)

                comptime if (
                    x_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and N >= 2
                ):
                    parallelize(row_bw, N)
                else:
                    for n in range(N):
                        row_bw(n)
            else:
                var ug_ptr = ug.data()
                var x_ptr = x.data()
                var g_ptr = grad.data()

                comptime if dt == acc_dt:
                    for n in range(N):
                        var base = n * D
                        var rrms = _row_rrms[dt, acc_dt](x_ptr, base, D, eps)

                        def dw_inplace[
                            w_sz: Int
                        ](d: Int) {
                            imm g_ptr, imm ug_ptr, imm x_ptr, imm base, imm rrms
                        }:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                * rrms
                            )
                            var du = ug_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                                acc_dt
                            ]()
                            g_ptr.unsafe_store(
                                d, du.fma(xhat, g_old).cast[dt]()
                            )

                        vectorize[width](D, dw_inplace)
                else:
                    var acc = List[Scalar[acc_dt]](
                        length=D, fill=Scalar[acc_dt](0.0)
                    )
                    var acc_ptr = acc.unsafe_ptr()
                    for n in range(N):
                        var base = n * D
                        var rrms = _row_rrms[dt, acc_dt](x_ptr, base, D, eps)

                        def dw_step[
                            w_sz: Int
                        ](d: Int) {
                            imm acc_ptr,
                            imm ug_ptr,
                            imm x_ptr,
                            imm base,
                            imm rrms,
                        }:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + d).cast[
                                    acc_dt
                                ]()
                                * rrms
                            )
                            var du = ug_ptr.unsafe_load[width=w_sz](
                                base + d
                            ).cast[acc_dt]()
                            acc_ptr.unsafe_store(
                                d,
                                du.fma(
                                    xhat, acc_ptr.unsafe_load[width=w_sz](d)
                                ),
                            )

                        vectorize[width](D, dw_step)

                    def flush_w[w_sz: Int](d: Int) {imm g_ptr, imm acc_ptr}:
                        var g_old = g_ptr.unsafe_load[width=w_sz](d).cast[
                            acc_dt
                        ]()
                        g_ptr.unsafe_store(
                            d,
                            (g_old + acc_ptr.unsafe_load[width=w_sz](d)).cast[
                                dt
                            ](),
                        )

                    vectorize[width](D, flush_w)


struct GROUPNORM:
    """Group Normalization over `(N, C, ...)` split into `G` channel groups."""

    @staticmethod
    def result_shape(
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ) -> TensorShape:
        """Validate group/channel shapes and return `x_shape`."""
        if x_shape.rank() < 2:
            abort("GROUPNORM requires input rank >= 2")
        var num_groups = (
            attributes["num_groups"]
            .or_else(Attribute("num_groups", 1))
            .to_int()
        )
        var C = x_shape[1]
        if num_groups <= 0 or C % num_groups != 0:
            abort("GROUPNORM requires num_groups > 0 dividing C")
        if (
            w_shape.rank() != 1
            or b_shape.rank() != 1
            or w_shape[0] != C
            or b_shape[0] != C
        ):
            abort("GROUPNORM weight and bias must have shape (C,)")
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
        weight: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Compute group-normalized output with affine scale and shift."""
        comptime G = attributes["num_groups"].or_else(
            Attribute("num_groups", 1)
        ).to_int()
        comptime eps_f64 = attributes["eps"].or_else(
            Attribute("eps", 1e-5)
        ).to_scalar[DType.float64]()
        comptime N = x_shape[0]
        comptime C = x_shape[1]
        comptime total = x_shape.num_elements()
        comptime S = total // (N * C)
        comptime C_g = C // G
        comptime M = C_g * S
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = Scalar[acc_dt](eps_f64)
            var x_ptr = x.data()
            var w_ptr = weight.data()
            var b_ptr = bias.data()
            var y_ptr = res.data()

            def run_group(
                ng: Int,
            ) {imm x_ptr, imm w_ptr, imm b_ptr, imm y_ptr, imm eps}:
                var g = ng % G
                var g_base = ng * M
                var stats = _row_mean_rstd[dt, acc_dt](x_ptr, g_base, M, eps)
                var mean = stats[0]
                var rstd = stats[1]
                for cl in range(C_g):
                    var c = g * C_g + cl
                    var gamma = w_ptr[unsafe_offset=c].cast[acc_dt]()
                    var beta = b_ptr[unsafe_offset=c].cast[acc_dt]()
                    var base = g_base + cl * S

                    def norm_step[
                        w_sz: Int
                    ](s: Int) {
                        imm x_ptr,
                        imm y_ptr,
                        imm base,
                        imm mean,
                        imm rstd,
                        imm gamma,
                        imm beta,
                    }:
                        var x_v = x_ptr.unsafe_load[width=w_sz](base + s).cast[
                            acc_dt
                        ]()
                        var xhat = (x_v - mean) * rstd
                        y_ptr.unsafe_store(
                            base + s, (xhat * gamma + beta).cast[dt]()
                        )

                    vectorize[width](S, norm_step)

            comptime if total >= PARALLEL_ELEM_THRESHOLD and N * G >= 2:
                parallelize(run_group, N * G)
            else:
                for ng in range(N * G):
                    run_group(ng)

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
        weight: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Accumulate gradients for GROUPNORM (`dx`, `dgamma`, or `dbeta`)."""
        comptime G = attributes["num_groups"].or_else(
            Attribute("num_groups", 1)
        ).to_int()
        comptime eps_f64 = attributes["eps"].or_else(
            Attribute("eps", 1e-5)
        ).to_scalar[DType.float64]()
        comptime N = x_shape[0]
        comptime C = x_shape[1]
        comptime total = x_shape.num_elements()
        comptime S = total // (N * C)
        comptime C_g = C // G
        comptime M = C_g * S
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = Scalar[acc_dt](eps_f64)
            var ug_ptr = ug.data()
            var x_ptr = x.data()
            var w_ptr = weight.data()
            var g_ptr = grad.data()

            comptime if tensor_id == 0:
                var inv_m = Scalar[acc_dt](1.0 / Float64(M))

                def dx_group(
                    ng: Int,
                ) {
                    imm ug_ptr,
                    imm x_ptr,
                    imm w_ptr,
                    imm g_ptr,
                    imm eps,
                    imm inv_m,
                }:
                    var g = ng % G
                    var g_base = ng * M
                    var stats = _row_mean_rstd[dt, acc_dt](
                        x_ptr, g_base, M, eps
                    )
                    var mean = stats[0]
                    var rstd = stats[1]

                    var sum_gw_v = SIMD[acc_dt, width](0.0)
                    var sum_gw_t = Scalar[acc_dt](0.0)
                    var sum_gwx_v = SIMD[acc_dt, width](0.0)
                    var sum_gwx_t = Scalar[acc_dt](0.0)
                    for cl in range(C_g):
                        var c = g * C_g + cl
                        var gamma = w_ptr[unsafe_offset=c].cast[acc_dt]()
                        var base = g_base + cl * S

                        def red_step[
                            w_sz: Int
                        ](s: Int) {
                            mut sum_gw_v,
                            mut sum_gw_t,
                            mut sum_gwx_v,
                            mut sum_gwx_t,
                            imm ug_ptr,
                            imm x_ptr,
                            imm base,
                            imm mean,
                            imm rstd,
                            imm gamma,
                        }:
                            comptime if w_sz == width:
                                var xhat = (
                                    x_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mean
                                ) * rstd
                                var gw = (
                                    ug_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    * gamma
                                )
                                sum_gw_v += gw
                                sum_gwx_v = gw.fma(xhat, sum_gwx_v)
                            else:
                                var xhat = (
                                    x_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mean
                                ) * rstd
                                var gw = (
                                    ug_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    * gamma
                                )
                                sum_gw_t += gw.reduce_add()
                                sum_gwx_t += (gw * xhat).reduce_add()

                        vectorize[width](S, red_step)

                    var sum_gw = (sum_gw_v.reduce_add() + sum_gw_t) * inv_m
                    var sum_gwx = (sum_gwx_v.reduce_add() + sum_gwx_t) * inv_m

                    for cl in range(C_g):
                        var c = g * C_g + cl
                        var gamma = w_ptr[unsafe_offset=c].cast[acc_dt]()
                        var base = g_base + cl * S

                        def dx_step[
                            w_sz: Int
                        ](s: Int) {
                            imm ug_ptr,
                            imm x_ptr,
                            imm g_ptr,
                            imm base,
                            imm mean,
                            imm rstd,
                            imm gamma,
                            imm sum_gw,
                            imm sum_gwx,
                        }:
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + s).cast[
                                    acc_dt
                                ]()
                                - mean
                            ) * rstd
                            var gw = (
                                ug_ptr.unsafe_load[width=w_sz](base + s).cast[
                                    acc_dt
                                ]()
                                * gamma
                            )
                            var dx = rstd * (gw - sum_gw - xhat * sum_gwx)
                            var old = g_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            g_ptr.unsafe_store(base + s, (old + dx).cast[dt]())

                        vectorize[width](S, dx_step)

                comptime if total >= PARALLEL_ELEM_THRESHOLD and N * G >= 2:
                    parallelize(dx_group, N * G)
                else:
                    for ng in range(N * G):
                        dx_group(ng)

            elif tensor_id == 1:

                def dw_group(
                    g: Int,
                ) {imm ug_ptr, imm x_ptr, imm g_ptr, imm eps}:
                    for cl in range(C_g):
                        var c = g * C_g + cl
                        var acc = Scalar[acc_dt](0.0)
                        for n in range(N):
                            var g_base = (n * G + g) * M
                            var stats = _row_mean_rstd[dt, acc_dt](
                                x_ptr, g_base, M, eps
                            )
                            var mean = stats[0]
                            var rstd = stats[1]
                            var base = g_base + cl * S
                            var v_acc = SIMD[acc_dt, width](0.0)
                            var t_acc = Scalar[acc_dt](0.0)

                            def dw_step[
                                w_sz: Int
                            ](s: Int) {
                                mut v_acc,
                                mut t_acc,
                                imm ug_ptr,
                                imm x_ptr,
                                imm base,
                                imm mean,
                                imm rstd,
                            }:
                                comptime if w_sz == width:
                                    var xhat = (
                                        x_ptr.unsafe_load[width=width](
                                            base + s
                                        ).cast[acc_dt]()
                                        - mean
                                    ) * rstd
                                    var du = ug_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    v_acc = du.fma(xhat, v_acc)
                                else:
                                    var xhat = (
                                        x_ptr.unsafe_load[width=w_sz](
                                            base + s
                                        ).cast[acc_dt]()
                                        - mean
                                    ) * rstd
                                    var du = ug_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    t_acc += (du * xhat).reduce_add()

                            vectorize[width](S, dw_step)
                            acc += v_acc.reduce_add() + t_acc
                        g_ptr.unsafe_store(
                            c,
                            (g_ptr[unsafe_offset=c].cast[acc_dt]() + acc).cast[
                                dt
                            ](),
                        )

                comptime if total >= PARALLEL_ELEM_THRESHOLD and G >= 2:
                    parallelize(dw_group, G)
                else:
                    for g in range(G):
                        dw_group(g)

            else:

                def db_ch(c: Int) {imm ug_ptr, imm g_ptr}:
                    var v_acc = SIMD[acc_dt, width](0.0)
                    var t_acc = Scalar[acc_dt](0.0)
                    for n in range(N):
                        var base = (n * C + c) * S

                        def db_step[
                            w_sz: Int
                        ](s: Int) {mut v_acc, mut t_acc, imm ug_ptr, imm base}:
                            comptime if w_sz == width:
                                v_acc += ug_ptr.unsafe_load[width=width](
                                    base + s
                                ).cast[acc_dt]()
                            else:
                                t_acc += (
                                    ug_ptr.unsafe_load[width=w_sz](base + s)
                                    .cast[acc_dt]()
                                    .reduce_add()
                                )

                        vectorize[width](S, db_step)
                    var acc = v_acc.reduce_add() + t_acc
                    g_ptr.unsafe_store(
                        c,
                        (g_ptr[unsafe_offset=c].cast[acc_dt]() + acc).cast[
                            dt
                        ](),
                    )

                comptime if total >= PARALLEL_ELEM_THRESHOLD and C >= 2:
                    parallelize(db_ch, C)
                else:
                    for c in range(C):
                        db_ch(c)


struct BATCHNORM2D:
    """Stateful 2D Batch Normalization over `(N, C, H, W)` tensors."""

    @staticmethod
    def forward[
        dt: DType,
        save_dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        b_shape: TensorShape,
        attributes: AttributeVector,
    ](
        y: MutTensorView[dt, _],
        save_mean: MutTensorView[save_dt, _],
        save_invstd: MutTensorView[save_dt, _],
        running_mean: MutTensorView[dt, _],
        running_var: MutTensorView[dt, _],
        x: ImmTensorView[dt, _],
        weight: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
        training: Bool,
    ) where (dt.is_floating_point() and save_dt.is_floating_point()):
        """Compute BatchNorm2d forward pass and update running stats."""
        comptime eps_f64 = attributes["eps"].or_else(
            Attribute("eps", 1e-5)
        ).to_scalar[DType.float64]()
        comptime mom_f64 = attributes["momentum"].or_else(
            Attribute("momentum", 0.1)
        ).to_scalar[DType.float64]()
        comptime N = x_shape[0]
        comptime C = x_shape[1]
        comptime S = x_shape[2] * x_shape[3]
        comptime M = N * S
        comptime total = N * C * S
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var eps = Scalar[acc_dt](eps_f64)
            var momentum = Scalar[acc_dt](mom_f64)
            var one_minus_m = Scalar[acc_dt](1.0) - momentum
            var inv_m = Scalar[acc_dt](1.0 / Float64(M))
            var bessel = Scalar[acc_dt](
                Float64(M) / Float64(M - 1)
            ) if M > 1 else Scalar[acc_dt](0.0)

            var y_ptr = y.data()
            var sm_ptr = save_mean.data()
            var si_ptr = save_invstd.data()
            var rm_ptr = running_mean.data()
            var rv_ptr = running_var.data()
            var x_ptr = x.data()
            var w_ptr = weight.data()
            var b_ptr = bias.data()

            def run_ch(
                c: Int,
            ) {
                imm y_ptr,
                imm sm_ptr,
                imm si_ptr,
                imm rm_ptr,
                imm rv_ptr,
                imm x_ptr,
                imm w_ptr,
                imm b_ptr,
                imm eps,
                imm momentum,
                imm one_minus_m,
                imm inv_m,
                imm bessel,
                imm training,
            }:
                var mu: Scalar[acc_dt]
                var invstd: Scalar[acc_dt]
                if training:
                    var sum_v = SIMD[acc_dt, width](0.0)
                    var sum_t = Scalar[acc_dt](0.0)
                    for n in range(N):
                        var base = (n * C + c) * S

                        def m_step[
                            w_sz: Int
                        ](s: Int) {mut sum_v, mut sum_t, imm x_ptr, imm base}:
                            comptime if w_sz == width:
                                sum_v += x_ptr.unsafe_load[width=width](
                                    base + s
                                ).cast[acc_dt]()
                            else:
                                sum_t += (
                                    x_ptr.unsafe_load[width=w_sz](base + s)
                                    .cast[acc_dt]()
                                    .reduce_add()
                                )

                        vectorize[width](S, m_step)
                    mu = (sum_v.reduce_add() + sum_t) * inv_m

                    var var_v = SIMD[acc_dt, width](0.0)
                    var var_t = Scalar[acc_dt](0.0)
                    for n in range(N):
                        var base = (n * C + c) * S

                        def v_step[
                            w_sz: Int
                        ](s: Int) {
                            mut var_v, mut var_t, imm x_ptr, imm base, imm mu
                        }:
                            comptime if w_sz == width:
                                var diff = (
                                    x_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                )
                                var_v = diff.fma(diff, var_v)
                            else:
                                var diff = (
                                    x_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                )
                                var_t += (diff * diff).reduce_add()

                        vectorize[width](S, v_step)
                    var var_biased = (var_v.reduce_add() + var_t) * inv_m
                    invstd = Scalar[acc_dt](1.0) / sqrt(var_biased + eps)

                    var var_unbiased = var_biased * bessel
                    var old_rm = rm_ptr[unsafe_offset=c].cast[acc_dt]()
                    var old_rv = rv_ptr[unsafe_offset=c].cast[acc_dt]()
                    rm_ptr.unsafe_store(
                        c, (one_minus_m * old_rm + momentum * mu).cast[dt]()
                    )
                    rv_ptr.unsafe_store(
                        c,
                        (one_minus_m * old_rv + momentum * var_unbiased).cast[
                            dt
                        ](),
                    )
                else:
                    mu = rm_ptr[unsafe_offset=c].cast[acc_dt]()
                    invstd = Scalar[acc_dt](1.0) / sqrt(
                        rv_ptr[unsafe_offset=c].cast[acc_dt]() + eps
                    )

                sm_ptr.unsafe_store(c, mu.cast[save_dt]())
                si_ptr.unsafe_store(c, invstd.cast[save_dt]())

                var gamma = w_ptr[unsafe_offset=c].cast[acc_dt]()
                var beta = b_ptr[unsafe_offset=c].cast[acc_dt]()
                for n in range(N):
                    var base = (n * C + c) * S

                    def n_step[
                        w_sz: Int
                    ](s: Int) {
                        imm x_ptr,
                        imm y_ptr,
                        imm base,
                        imm mu,
                        imm invstd,
                        imm gamma,
                        imm beta,
                    }:
                        var x_v = x_ptr.unsafe_load[width=w_sz](base + s).cast[
                            acc_dt
                        ]()
                        var y_v = (x_v - mu) * invstd * gamma + beta
                        y_ptr.unsafe_store(base + s, y_v.cast[dt]())

                    vectorize[width](S, n_step)

            comptime if total >= PARALLEL_ELEM_THRESHOLD and C >= 2:
                parallelize(run_ch, C)
            else:
                for c in range(C):
                    run_ch(c)

    @staticmethod
    def backward_dx[
        dt: DType,
        save_dt: DType,
        //,
        x_shape: TensorShape,
        w_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        x: ImmTensorView[dt, _],
        weight: ImmTensorView[dt, _],
        save_mean: ImmTensorView[save_dt, _],
        save_invstd: ImmTensorView[save_dt, _],
        grad_x: MutTensorView[dt, _],
        training: Bool,
    ) where (dt.is_floating_point() and save_dt.is_floating_point()):
        """Accumulate input gradient `grad_x` for BatchNorm2d."""
        comptime N = x_shape[0]
        comptime C = x_shape[1]
        comptime S = x_shape[2] * x_shape[3]
        comptime M = N * S
        comptime total = N * C * S
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var inv_m = Scalar[acc_dt](1.0 / Float64(M))
            var ug_ptr = ug.data()
            var x_ptr = x.data()
            var w_ptr = weight.data()
            var sm_ptr = save_mean.data()
            var si_ptr = save_invstd.data()
            var gx_ptr = grad_x.data()

            def dx_ch(
                c: Int,
            ) {
                imm ug_ptr,
                imm x_ptr,
                imm w_ptr,
                imm sm_ptr,
                imm si_ptr,
                imm gx_ptr,
                imm inv_m,
                imm training,
            }:
                var mu = sm_ptr[unsafe_offset=c].cast[acc_dt]()
                var invstd = si_ptr[unsafe_offset=c].cast[acc_dt]()
                var gamma = w_ptr[unsafe_offset=c].cast[acc_dt]()
                var scale = gamma * invstd

                if training:
                    var sum_dy_v = SIMD[acc_dt, width](0.0)
                    var sum_dy_t = Scalar[acc_dt](0.0)
                    var sum_dyx_v = SIMD[acc_dt, width](0.0)
                    var sum_dyx_t = Scalar[acc_dt](0.0)
                    for n in range(N):
                        var base = (n * C + c) * S

                        def red_step[
                            w_sz: Int
                        ](s: Int) {
                            mut sum_dy_v,
                            mut sum_dy_t,
                            mut sum_dyx_v,
                            mut sum_dyx_t,
                            imm ug_ptr,
                            imm x_ptr,
                            imm base,
                            imm mu,
                            imm invstd,
                        }:
                            comptime if w_sz == width:
                                var dy = ug_ptr.unsafe_load[width=width](
                                    base + s
                                ).cast[acc_dt]()
                                var xhat = (
                                    x_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                ) * invstd
                                sum_dy_v += dy
                                sum_dyx_v = dy.fma(xhat, sum_dyx_v)
                            else:
                                var dy = ug_ptr.unsafe_load[width=w_sz](
                                    base + s
                                ).cast[acc_dt]()
                                var xhat = (
                                    x_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                ) * invstd
                                sum_dy_t += dy.reduce_add()
                                sum_dyx_t += (dy * xhat).reduce_add()

                        vectorize[width](S, red_step)

                    var mean_dy = (sum_dy_v.reduce_add() + sum_dy_t) * inv_m
                    var mean_dyx = (sum_dyx_v.reduce_add() + sum_dyx_t) * inv_m

                    for n in range(N):
                        var base = (n * C + c) * S

                        def write_step[
                            w_sz: Int
                        ](s: Int) {
                            imm ug_ptr,
                            imm x_ptr,
                            imm gx_ptr,
                            imm base,
                            imm mu,
                            imm invstd,
                            imm scale,
                            imm mean_dy,
                            imm mean_dyx,
                        }:
                            var dy = ug_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            var xhat = (
                                x_ptr.unsafe_load[width=w_sz](base + s).cast[
                                    acc_dt
                                ]()
                                - mu
                            ) * invstd
                            var dx = scale * (dy - mean_dy - xhat * mean_dyx)
                            var old = gx_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            gx_ptr.unsafe_store(base + s, (old + dx).cast[dt]())

                        vectorize[width](S, write_step)
                else:
                    for n in range(N):
                        var base = (n * C + c) * S

                        def eval_step[
                            w_sz: Int
                        ](s: Int) {imm ug_ptr, imm gx_ptr, imm base, imm scale}:
                            var dy = ug_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            var old = gx_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            gx_ptr.unsafe_store(
                                base + s, (old + dy * scale).cast[dt]()
                            )

                        vectorize[width](S, eval_step)

            comptime if total >= PARALLEL_ELEM_THRESHOLD and C >= 2:
                parallelize(dx_ch, C)
            else:
                for c in range(C):
                    dx_ch(c)

    @staticmethod
    def backward_params[
        dt: DType,
        save_dt: DType,
        //,
        req_w: Bool,
        req_b: Bool,
        x_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        x: ImmTensorView[dt, _],
        save_mean: ImmTensorView[save_dt, _],
        save_invstd: ImmTensorView[save_dt, _],
        grad_w: MutTensorView[dt, _],
        grad_b: MutTensorView[dt, _],
    ) where (dt.is_floating_point() and save_dt.is_floating_point()):
        """Accumulate affine parameter gradients `grad_w` and `grad_b`."""
        comptime N = x_shape[0]
        comptime C = x_shape[1]
        comptime S = x_shape[2] * x_shape[3]
        comptime total = N * C * S
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        comptime if acc_dt.is_floating_point():
            var ug_ptr = ug.data()
            var x_ptr = x.data()
            var sm_ptr = save_mean.data()
            var si_ptr = save_invstd.data()
            var gw_ptr = grad_w.data()
            var gb_ptr = grad_b.data()

            def param_ch(
                c: Int,
            ) {
                imm ug_ptr,
                imm x_ptr,
                imm sm_ptr,
                imm si_ptr,
                imm gw_ptr,
                imm gb_ptr,
            }:
                var mu = sm_ptr[unsafe_offset=c].cast[acc_dt]()
                var invstd = si_ptr[unsafe_offset=c].cast[acc_dt]()
                var sum_dy_v = SIMD[acc_dt, width](0.0)
                var sum_dy_t = Scalar[acc_dt](0.0)
                var sum_dyx_v = SIMD[acc_dt, width](0.0)
                var sum_dyx_t = Scalar[acc_dt](0.0)
                for n in range(N):
                    var base = (n * C + c) * S

                    def p_step[
                        w_sz: Int
                    ](s: Int) {
                        mut sum_dy_v,
                        mut sum_dy_t,
                        mut sum_dyx_v,
                        mut sum_dyx_t,
                        imm ug_ptr,
                        imm x_ptr,
                        imm base,
                        imm mu,
                        imm invstd,
                    }:
                        comptime if w_sz == width:
                            var dy = ug_ptr.unsafe_load[width=width](
                                base + s
                            ).cast[acc_dt]()
                            comptime if req_b:
                                sum_dy_v += dy
                            comptime if req_w:
                                var xhat = (
                                    x_ptr.unsafe_load[width=width](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                ) * invstd
                                sum_dyx_v = dy.fma(xhat, sum_dyx_v)
                        else:
                            var dy = ug_ptr.unsafe_load[width=w_sz](
                                base + s
                            ).cast[acc_dt]()
                            comptime if req_b:
                                sum_dy_t += dy.reduce_add()
                            comptime if req_w:
                                var xhat = (
                                    x_ptr.unsafe_load[width=w_sz](
                                        base + s
                                    ).cast[acc_dt]()
                                    - mu
                                ) * invstd
                                sum_dyx_t += (dy * xhat).reduce_add()

                    vectorize[width](S, p_step)

                comptime if req_w:
                    var acc_w = sum_dyx_v.reduce_add() + sum_dyx_t
                    gw_ptr.unsafe_store(
                        c,
                        (gw_ptr[unsafe_offset=c].cast[acc_dt]() + acc_w).cast[
                            dt
                        ](),
                    )
                comptime if req_b:
                    var acc_b = sum_dy_v.reduce_add() + sum_dy_t
                    gb_ptr.unsafe_store(
                        c,
                        (gb_ptr[unsafe_offset=c].cast[acc_dt]() + acc_b).cast[
                            dt
                        ](),
                    )

            comptime if total >= PARALLEL_ELEM_THRESHOLD and C >= 2:
                parallelize(param_ch, C)
            else:
                for c in range(C):
                    param_ch(c)
