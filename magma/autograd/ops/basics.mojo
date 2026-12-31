"""Implement forward and backward operations for basic tensor manipulations."""

from std.algorithm.functional import vectorize
from std.math import exp, log
from std.memory import unsafe_memcpy
from std.utils.index import IndexList
from std.utils.numerics import inf, isinf

from magma import (
    ImmTensorView,
    MutTensorView,
    Tensor,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.ops.matmul import (
    batched_dot,
    batched_dot_backward,
    matmul_result_shape,
)
from magma.nn.tensor import MAX_RANK
from magma.utils.math_util import add, div, mul, sub
from magma.utils.tensorutils import (
    accumulate_grad,
    accumulate_op,
    broadcast_calculate_strides,
    broadcast_shapes,
    elwise_op,
    elwise_pow,
    elwise_transform,
    get_real_index,
    get_reduce_shape,
    tmax,
    tmean,
    transpose,
    tsum,
)


struct ADD:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ):
        """Forward pass of the add operation."""
        elwise_op[t1_shape, t2_shape, add](res, t1, t2)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of element wise addition."""
        comptime grad_shape = t1_shape if tensor_id == 0 else t2_shape

        comptime if grad_shape == TensorShape(1) and ug_shape != TensorShape(1):
            grad[0] = grad[0] + tsum(ug)
        else:
            accumulate_grad[grad_shape, ug_shape](grad, ug)


struct SUB:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ):
        """Forward pass of the subtraction operation."""
        elwise_op[t1_shape, t2_shape, sub](res, t1, t2)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of element wise subtraction."""
        comptime if tensor_id == 0:
            comptime if (
                t1_shape == TensorShape(1) and ug_shape != TensorShape(1)
            ):
                grad[0] = grad[0] + tsum(ug)
            else:
                accumulate_grad[t1_shape, ug_shape](grad, ug)
        else:
            comptime if t2_shape == ug_shape:
                accumulate_op[sub](grad, ug)
            elif t2_shape == TensorShape(1):
                grad[0] = grad[0] - tsum(ug)
            else:
                comptime size = ug_shape.rank()
                comptime strides = broadcast_calculate_strides[
                    size, t2_shape, ug_shape
                ]()
                var grad_ptr = grad.data()
                var ug_ptr = ug.data()

                def vec_sub_bw[w: Int](i: Int) {imm grad_ptr, imm ug_ptr}:
                    var index = get_real_index[size, strides, ug_shape](i)
                    grad_ptr[unsafe_offset=index] -= ug_ptr[unsafe_offset=i]

                vectorize[1](ug_shape.num_elements(), vec_sub_bw)


struct MUL:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ):
        """Forward pass of the multiplication operation."""
        elwise_op[t1_shape, t2_shape, mul](res, t1, t2)

    @staticmethod
    def _backward_side[
        dt: DType,
        //,
        ug_shape: TensorShape,
        grad_shape: TensorShape,
        other_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        other: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()
        var grad_ptr = grad.data()
        var ug_ptr = ug.data()
        var other_ptr = other.data()

        comptime if grad_shape == ug_shape and other_shape == ug_shape:

            def vec_mul_bw[
                w: Int
            ](i: Int) {imm grad_ptr, imm ug_ptr, imm other_ptr}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i)
                    * other_ptr.unsafe_load[width=w](i),
                )

            vectorize[width](ug_shape.num_elements(), vec_mul_bw)

        elif grad_shape == ug_shape and other_shape == TensorShape(1):
            var s = other_ptr[]

            def vec_mul_bw_scalar_other[
                w: Int
            ](i: Int) {imm grad_ptr, imm ug_ptr, imm s}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i) * s,
                )

            vectorize[width](ug_shape.num_elements(), vec_mul_bw_scalar_other)

        elif grad_shape == TensorShape(1) and other_shape == ug_shape:
            var acc = Scalar[acc_dt](0)

            def vec_mul_bw_scalar_grad[
                w: Int
            ](i: Int) {mut acc, imm ug_ptr, imm other_ptr}:
                acc += (
                    ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    * other_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                ).reduce_add()

            vectorize[width](ug_shape.num_elements(), vec_mul_bw_scalar_grad)
            grad[0] = grad[0] + acc.cast[dt]()

        else:
            comptime size = ug_shape.rank()
            comptime g_strides = broadcast_calculate_strides[
                size, grad_shape, ug_shape
            ]()
            comptime o_strides = broadcast_calculate_strides[
                size, other_shape, ug_shape
            ]()

            def vec_mul_bw_bcast[
                w: Int
            ](i: Int) {imm grad_ptr, imm ug_ptr, imm other_ptr}:
                var g_i = get_real_index[size, g_strides, ug_shape](i)
                var o_i = get_real_index[size, o_strides, ug_shape](i)
                grad_ptr[unsafe_offset=g_i] += (
                    ug_ptr[unsafe_offset=i] * other_ptr[unsafe_offset=o_i]
                )

            vectorize[1](ug_shape.num_elements(), vec_mul_bw_bcast)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of element wise multiplication."""
        comptime if tensor_id == 0:
            Self._backward_side[ug_shape, t1_shape, t2_shape](ug, t2, grad)
        else:
            Self._backward_side[ug_shape, t2_shape, t1_shape](ug, t1, grad)


struct DIV:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Forward operation of element wise division."""
        elwise_op[t1_shape, t2_shape, div](res, t1, t2)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of element wise division."""
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var t2_ptr = t2.data()
        var ug_ptr = ug.data()

        comptime if tensor_id == 0:
            comptime if t1_shape == ug_shape and t2_shape == ug_shape:

                def vec_div_bw_lhs[
                    w: Int
                ](i: Int) {imm grad_ptr, imm ug_ptr, imm t2_ptr}:
                    grad_ptr.unsafe_store(
                        i,
                        grad_ptr.unsafe_load[width=w](i)
                        + ug_ptr.unsafe_load[width=w](i)
                        / t2_ptr.unsafe_load[width=w](i),
                    )

                vectorize[width](ug_shape.num_elements(), vec_div_bw_lhs)

            elif t1_shape == ug_shape and t2_shape == TensorShape(1):
                var s = t2_ptr[]

                def vec_div_bw_lhs_scalar_rhs[
                    w: Int
                ](i: Int) {imm grad_ptr, imm ug_ptr, imm s}:
                    grad_ptr.unsafe_store(
                        i,
                        grad_ptr.unsafe_load[width=w](i)
                        + ug_ptr.unsafe_load[width=w](i) / s,
                    )

                vectorize[width](
                    ug_shape.num_elements(), vec_div_bw_lhs_scalar_rhs
                )

            elif t1_shape == TensorShape(1) and t2_shape == ug_shape:
                var acc = Scalar[acc_dt](0)

                def vec_div_bw_scalar_lhs[
                    w: Int
                ](i: Int) {mut acc, imm ug_ptr, imm t2_ptr}:
                    acc += (
                        ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                        / t2_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    ).reduce_add()

                vectorize[width](ug_shape.num_elements(), vec_div_bw_scalar_lhs)
                grad[0] = grad[0] + acc.cast[dt]()

            else:
                comptime size = ug_shape.rank()
                comptime g_strides = broadcast_calculate_strides[
                    size, t1_shape, ug_shape
                ]()
                comptime o_strides = broadcast_calculate_strides[
                    size, t2_shape, ug_shape
                ]()

                def vec_div_bw_lhs_bcast[
                    w: Int
                ](i: Int) {imm grad_ptr, imm ug_ptr, imm t2_ptr}:
                    var g_i = get_real_index[size, g_strides, ug_shape](i)
                    var o_i = get_real_index[size, o_strides, ug_shape](i)
                    grad_ptr[unsafe_offset=g_i] += (
                        ug_ptr[unsafe_offset=i] / t2_ptr[unsafe_offset=o_i]
                    )

                vectorize[1](ug_shape.num_elements(), vec_div_bw_lhs_bcast)

        else:
            comptime if t1_shape == ug_shape and t2_shape == ug_shape:

                def vec_div_bw_rhs[
                    w: Int
                ](i: Int) {imm grad_ptr, imm t1_ptr, imm t2_ptr, imm ug_ptr}:
                    grad_ptr.unsafe_store(
                        i,
                        grad_ptr.unsafe_load[width=w](i)
                        + (
                            -t1_ptr.unsafe_load[width=w](i)
                            / (t2_ptr.unsafe_load[width=w](i) ** 2)
                            * ug_ptr.unsafe_load[width=w](i)
                        ),
                    )

                vectorize[width](ug_shape.num_elements(), vec_div_bw_rhs)

            elif t2_shape == TensorShape(1) and t1_shape == ug_shape:
                var factor = Scalar[acc_dt](-1.0) / (t2[0].cast[acc_dt]() ** 2)
                var acc = Scalar[acc_dt](0)

                def vec_div_bw_scalar_rhs[
                    w: Int
                ](i: Int) {mut acc, imm t1_ptr, imm ug_ptr, imm factor}:
                    acc += (
                        factor
                        * t1_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                        * ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    ).reduce_add()

                vectorize[width](ug_shape.num_elements(), vec_div_bw_scalar_rhs)
                grad[0] = grad[0] + acc.cast[dt]()

            else:
                comptime size = ug_shape.rank()
                comptime strides1 = broadcast_calculate_strides[
                    size, t1_shape, ug_shape
                ]()
                comptime strides2 = broadcast_calculate_strides[
                    size, t2_shape, ug_shape
                ]()

                def vec_div_bw_bcast[
                    w: Int
                ](i: Int) {imm grad_ptr, imm t1_ptr, imm t2_ptr, imm ug_ptr}:
                    var index1 = get_real_index[size, strides1, ug_shape](i)
                    var index2 = get_real_index[size, strides2, ug_shape](i)
                    grad_ptr[unsafe_offset=index2] += (
                        -t1_ptr[unsafe_offset=index1]
                        / (t2_ptr[unsafe_offset=index2] ** 2)
                        * ug_ptr[unsafe_offset=i]
                    )

                vectorize[1](ug_shape.num_elements(), vec_div_bw_bcast)


struct DOT:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ) -> TensorShape:
        var tb_attr = attributes["transpose_b"]
        var trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        return matmul_result_shape(t1_shape, t2_shape, transpose_b=trans_b)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ):
        """Forward pass of the dot operation."""
        comptime tb_attr = attributes["transpose_b"]
        comptime trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        batched_dot[t1_shape, t2_shape, trans_b](res, t1, t2)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of dot product."""
        comptime tb_attr = attributes["transpose_b"]
        comptime trans_b = tb_attr.value().to_int() != 0 if tb_attr else False
        batched_dot_backward[tensor_id, ug_shape, t1_shape, t2_shape, trans_b](
            ug, t1, t2, grad
        )


struct EXP:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType, //, t1_shape: TensorShape
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward operation of exp (with exact `exp(-inf) == 0.0`)."""
        var res_ptr = res.data()
        var t1_ptr = t1.data()
        var neg_inf = -inf[dt]()

        def v_exp[w: Int](i: Int) {imm res_ptr, imm t1_ptr, imm neg_inf}:
            var v = t1_ptr.unsafe_load[width=w](i)
            var out = v.eq(neg_inf).select(SIMD[dt, w](0), exp(v))
            res_ptr.unsafe_store(i, out)

        vectorize[nelts_of[dt]()](t1_shape.num_elements(), v_exp)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t1_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of exp."""
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_exp_bw[w: Int](i: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                i,
                grad_ptr.unsafe_load[width=w](i)
                + exp(t1_ptr.unsafe_load[width=w](i))
                * ug_ptr.unsafe_load[width=w](i),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_exp_bw)


struct LOG:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType, //, t1_shape: TensorShape
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward operation of log."""
        elwise_transform[log](res, t1)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t1_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of log."""
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_log_bw[w: Int](i: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                i,
                grad_ptr.unsafe_load[width=w](i)
                + ug_ptr.unsafe_load[width=w](i)
                / t1_ptr.unsafe_load[width=w](i),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_log_bw)


struct POW:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType, //, t1_shape: TensorShape, t2_shape: TensorShape
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Forward operation of element wise pow."""
        elwise_pow(res, t1, Int(t2[0]))

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of element wise pow."""
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()
        var a = t2[0].cast[acc_dt]()
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        comptime epsilon = Scalar[acc_dt](1e-12)

        comptime if tensor_id == 0:

            def vec_pow_bw_x[
                w: Int
            ](i: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr, imm a}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + (
                        a
                        * (
                            (
                                t1_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                                + epsilon
                            )
                            ** (a - 1)
                        )
                        * ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    ).cast[dt](),
                )

            vectorize[width](t1_shape.num_elements(), vec_pow_bw_x)

        else:
            comptime if acc_dt.is_floating_point():
                var acc = Scalar[acc_dt](0)

                def vec_pow_bw_y[
                    w: Int
                ](i: Int) {mut acc, imm t1_ptr, imm ug_ptr, imm a}:
                    var t1_acc = t1_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    var temp_log = log(t1_acc)
                    var temp_log_is_inf = isinf(temp_log)
                    temp_log = temp_log_is_inf.select(
                        SIMD[acc_dt, w](0), temp_log
                    )
                    acc += (
                        (t1_acc**a)
                        * temp_log
                        * ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
                    ).reduce_add()

                vectorize[width](ug_shape.num_elements(), vec_pow_bw_y)
                grad[0] = grad[0] + acc.cast[dt]()


struct SUM:
    @staticmethod
    def result_shape(
        t_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var axis = attributes["axis"]
        if axis:
            return get_reduce_shape(t_shape, axis.value().to_int())
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape, attributes: AttributeVector
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the sum operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tsum(res, t, axis.value().to_int())
        else:
            res[0] = tsum(t)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of sum."""
        Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of sum."""
        comptime if ug_shape == TensorShape(1):
            accumulate_op[add](grad, ug[0])
        else:
            accumulate_op[t_shape, ug_shape, add](grad, ug)


struct MEAN:
    @staticmethod
    def result_shape(
        t_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var axis = attributes["axis"]
        if axis:
            return get_reduce_shape(t_shape, axis.value().to_int())
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape, attributes: AttributeVector
    ](
        res: MutTensorView[dt, _], t: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of the mean operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tmean(res, t, axis.value().to_int())
        else:
            res[0] = tmean(t)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of mean."""
        comptime axis = attributes["axis"]
        comptime if axis:
            Self.backward[ug_shape, t_shape](ug, t, axis.value().to_int(), grad)
        else:
            Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of mean."""
        var grad_val = Scalar[dt](1.0 / Float64(t_shape.num_elements())) * ug[0]
        accumulate_op[add](grad, grad_val)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        axis: Int,
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of mean."""
        var scale = Scalar[dt](1.0 / Float64(t_shape[axis]))
        comptime if t_shape == ug_shape:
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()

            def v_mean_eq[w: Int](i: Int) {imm grad_ptr, imm ug_ptr, imm scale}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i) * scale,
                )

            vectorize[nelts_of[dt]()](t_shape.num_elements(), v_mean_eq)
        else:
            comptime size = t_shape.rank()
            comptime strides = broadcast_calculate_strides[
                size, ug_shape, t_shape
            ]()
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()

            def v_mean_bw[w: Int](i: Int) {imm grad_ptr, imm ug_ptr, imm scale}:
                var index = get_real_index[size, strides, t_shape](i)
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](index) * scale,
                )

            vectorize[1](t_shape.num_elements(), v_mean_bw)


struct MAX:
    @staticmethod
    def result_shape(
        t_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var axis = attributes["axis"]
        if axis:
            return get_reduce_shape(t_shape, axis.value().to_int())
        return TensorShape(1)

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape, attributes: AttributeVector
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the max operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tmax(res, t, axis.value().to_int())
        else:
            res[0] = tmax(t)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of max."""
        comptime axis = attributes["axis"]
        comptime if axis:
            Self.backward[ug_shape, t_shape](ug, t, axis.value().to_int(), grad)
        else:
            Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of max."""
        var max_res = tmax(t)
        var sum_eq: Scalar[dt] = 0
        for i in range(t.num_elements()):
            if t[i] == max_res:
                sum_eq += 1

        var contrib = (Scalar[dt](1) / sum_eq) * ug[0]
        for i in range(grad.num_elements()):
            if t[i] == max_res:
                grad[i] += contrib

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        axis: Int,
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of max."""
        comptime strides = t_shape.strides()
        var ug_elems = ug_shape.num_elements()

        for i in range(ug_elems):
            var index_base = (i % strides[axis]) + (i // strides[axis]) * (
                strides[axis] * t.dim(axis)
            )
            var max_val = t[index_base]
            for j in range(1, t.dim(axis)):
                var val = t[index_base + j * strides[axis]]
                if val > max_val:
                    max_val = val

            var count_1s: Scalar[dt] = 0
            for j in range(t.dim(axis)):
                var index = index_base + j * strides[axis]
                if t[index] == max_val:
                    count_1s += 1
            var factor = (Scalar[dt](1) / count_1s) * ug[i]
            for j in range(t.dim(axis)):
                var index = index_base + j * strides[axis]
                if t[index] == max_val:
                    grad[index] += factor


struct TRANSPOSE:
    @staticmethod
    def result_shape(
        t_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var rank = t_shape.rank()
        var shape = IndexList[MAX_RANK](0)

        var axes = attributes["axes"]
        if axes:
            var axes_shape = axes.value().to_shape()
            for i in range(rank):
                shape[i] = t_shape[axes_shape[i]]
        else:
            for i in range(rank):
                shape[i] = t_shape[rank - i - 1]

        return TensorShape(rank=rank, shape=shape)

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape, attributes: AttributeVector
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the transpose operation."""
        comptime axes = attributes["axes"]
        comptime if axes:
            var axes_shape = axes.value().to_shape()
            transpose(res, t, axes_shape)
        else:

            def create_transpose_axes() -> TensorShape:
                var rank = t_shape.rank()
                var axes = IndexList[MAX_RANK](0)
                for i in range(rank):
                    axes[i] = rank - i - 1
                return TensorShape(rank=rank, shape=axes)

            comptime axes_shape = create_transpose_axes()
            transpose(res, t, axes_shape)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of transpose."""
        comptime axes = attributes["axes"]

        comptime if axes:

            def create_inverse_axes() -> TensorShape:
                var axes_shape = axes.value().to_shape()
                var rank = axes_shape.rank()
                var axes_shape_inv = IndexList[MAX_RANK](0)

                for i in range(rank):
                    axes_shape_inv[axes_shape[i]] = i

                return TensorShape(rank=rank, shape=axes_shape_inv)

            comptime axes_shape_inv = create_inverse_axes()
            transpose[accumulate=True](grad, ug, axes_shape_inv)
        else:

            def create_transpose_axes() -> TensorShape:
                var rank = t_shape.rank()
                var axes = IndexList[MAX_RANK](0)
                for i in range(rank):
                    axes[i] = rank - i - 1
                return TensorShape(rank=rank, shape=axes)

            comptime axes_shape_inv = create_transpose_axes()
            transpose[accumulate=True](grad, ug, axes_shape_inv)


struct FLATTEN:
    @staticmethod
    def result_shape(t_shape: TensorShape) -> TensorShape:
        return TensorShape(t_shape.num_elements())

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the flatten operation."""
        unsafe_memcpy(
            dest=res.data(), src=t.data(), count=t_shape.num_elements()
        )

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of flatten."""
        accumulate_op[add](grad, ug)


struct RESHAPE:
    @staticmethod
    def result_shape(
        t_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var new_shape = attributes["shape"]
        if not new_shape:
            return TensorShape(-1)
        return new_shape.value().to_shape()

    @staticmethod
    def forward[
        dt: DType, //, t_shape: TensorShape
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the reshape operation."""
        unsafe_memcpy(
            dest=res.data(), src=t.data(), count=t_shape.num_elements()
        )

    @staticmethod
    def backward[
        dt: DType, //, ug_shape: TensorShape, t_shape: TensorShape
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of reshape."""
        accumulate_op[add](grad, ug)


struct FMA:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape, t3_shape: TensorShape
    ) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        t3_shape: TensorShape,
    ](
        res: MutTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        t3: ImmTensorView[dt, _],
    ):
        """Forward pass of the fma operation."""
        var res_ptr = res.data()
        var t1_ptr = t1.data()
        var t2_ptr = t2.data()
        var t3_ptr = t3.data()

        def vec_fma[
            w: Int
        ](i: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr, imm t3_ptr}:
            res_ptr.unsafe_store(
                i,
                t1_ptr.unsafe_load[width=w](i).fma(
                    t2_ptr.unsafe_load[width=w](i),
                    t3_ptr.unsafe_load[width=w](i),
                ),
            )

        vectorize[nelts_of[dt]()](t1_shape.num_elements(), vec_fma)

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        t3_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        t2: ImmTensorView[dt, _],
        t3: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of fma."""
        comptime width = nelts_of[dt]()
        comptime if tensor_id == 0:
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()
            var t2_ptr = t2.data()

            def vec_fma_bw0[
                w: Int
            ](i: Int) {imm grad_ptr, imm ug_ptr, imm t2_ptr}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i)
                    * t2_ptr.unsafe_load[width=w](i),
                )

            vectorize[width](ug_shape.num_elements(), vec_fma_bw0)
        elif tensor_id == 1:
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()
            var t1_ptr = t1.data()

            def vec_fma_bw1[
                w: Int
            ](i: Int) {imm grad_ptr, imm ug_ptr, imm t1_ptr}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i)
                    * t1_ptr.unsafe_load[width=w](i),
                )

            vectorize[width](ug_shape.num_elements(), vec_fma_bw1)
        else:
            accumulate_op[add](grad, ug)


struct CAST:
    """Element-wise dtype cast operator."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        src_dt: DType,
        dst_dt: DType,
        //,
        t1_shape: TensorShape,
    ](res: MutTensorView[dst_dt, _], t1: ImmTensorView[src_dt, _]):
        """Forward pass of element-wise cast."""
        var n = t1_shape.num_elements()
        comptime if src_dt == dst_dt:
            unsafe_memcpy(
                dest=res.data().unsafe_bitcast[Scalar[src_dt]](),
                src=t1.data(),
                count=n,
            )
        elif src_dt == DType.bool:
            for i in range(n):
                res[i] = Scalar[dst_dt](1) if t1[i] else Scalar[dst_dt](0)
        elif dst_dt == DType.bool:
            for i in range(n):
                res[i] = Scalar[dst_dt](t1[i] != 0)
        else:
            var res_ptr = res.data()
            var t1_ptr = t1.data()
            comptime width = min(nelts_of[src_dt](), nelts_of[dst_dt]())

            def vec_cast[w: Int](i: Int) {imm res_ptr, imm t1_ptr}:
                res_ptr.unsafe_store(
                    i, t1_ptr.unsafe_load[width=w](i).cast[dst_dt]()
                )

            vectorize[width](n, vec_cast)

    @staticmethod
    def backward[
        src_dt: DType,
        dst_dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
    ](ug: ImmTensorView[dst_dt, _], grad: MutTensorView[src_dt, _]):
        """Backward pass of element-wise cast."""
        comptime if src_dt.is_floating_point() and dst_dt.is_floating_point():
            var n = ug_shape.num_elements()
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()
            comptime width = min(nelts_of[src_dt](), nelts_of[dst_dt]())

            def vec_cast_bw[w: Int](i: Int) {imm grad_ptr, imm ug_ptr}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i).cast[src_dt](),
                )

            vectorize[width](n, vec_cast_bw)


struct ABS:
    """Elementwise absolute value operator."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        """Return output shape matching `t1_shape`."""
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _],):
        """Compute elementwise absolute value `|t1|`."""
        var n = t1_shape.num_elements()
        var res_ptr = res.data()
        var t1_ptr = t1.data()
        comptime width = nelts_of[dt]()

        def vec_abs[w: Int](i: Int) {imm res_ptr, imm t1_ptr}:
            var x = t1_ptr.unsafe_load[width=w](i)
            res_ptr.unsafe_store(i, abs(x))

        vectorize[width](n, vec_abs)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Accumulate `ug * sign(t1)` with `sign(0) = 0`."""
        comptime acc_dt = accum_dtype[dt]()
        var n = ug_shape.num_elements()
        var ug_ptr = ug.data()
        var t1_ptr = t1.data()
        var grad_ptr = grad.data()
        comptime width = nelts_of[dt]()

        def vec_abs_bw[w: Int](i: Int) {imm ug_ptr, imm t1_ptr, imm grad_ptr}:
            var x = t1_ptr.unsafe_load[width=w](i).cast[acc_dt]()
            var zero = SIMD[acc_dt, w](0)
            var one = SIMD[acc_dt, w](1)
            var sgn = x.gt(zero).select(one, x.lt(zero).select(-one, zero))
            var du = ug_ptr.unsafe_load[width=w](i).cast[acc_dt]()
            var g_old = grad_ptr.unsafe_load[width=w](i).cast[acc_dt]()
            grad_ptr.unsafe_store(i, du.fma(sgn, g_old).cast[dt]())

        vectorize[width](n, vec_abs_bw)
