"""Implement forward and backward operations for basic tensor manipulations."""

from std.algorithm.functional import vectorize
from std.math import exp, log
from std.memory import unsafe_memcpy
from std.utils.index import IndexList
from std.utils.numerics import isinf

from magma import Tensor, TensorShape, dtype, nelts
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.ops.matmul import dot, dot_transpose_t1, dot_transpose_t2
from magma.nn.tensor import MAX_RANK
from magma.utils.math_util import add, div, mul, sub
from magma.utils.tensorutils import (
    accumulate_op,
    broadcast_calculate_strides,
    broadcast_shapes,
    elwise_op,
    elwise_pow,
    elwise_transform,
    fill,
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
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward pass of the add operation."""
        elwise_op[t1_shape, t2_shape, add](res, t1, t2)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of element wise addition."""
        return ug.copy()


struct SUB:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward pass of the subtraction operation."""
        elwise_op[t1_shape, t2_shape, sub](res, t1, t2)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of element wise subtraction."""
        comptime if tensor_id == 0:
            return ug.copy()
        else:
            var res_grad = Tensor[dtype](ug_shape)
            elwise_op[mul](res_grad, ug, Scalar[dtype](-1.0))
            return res_grad^


struct MUL:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward pass of the multiplication operation."""
        elwise_op[t1_shape, t2_shape, mul](res, t1, t2)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of element wise multiplication."""
        comptime if tensor_id == 0:
            var res_grad = Tensor[dtype](ug_shape)
            elwise_op[ug_shape, t2_shape, mul](res_grad, ug, t2)
            return res_grad^
        else:
            var res_grad = Tensor[dtype](ug_shape)
            elwise_op[ug_shape, t1_shape, mul](res_grad, ug, t1)
            return res_grad^


struct DIV:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return broadcast_shapes(t1_shape, t2_shape)

    @staticmethod
    def forward[
        t1_shape: TensorShape, t2_shape: TensorShape
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward operation of element wise division."""
        elwise_op[t1_shape, t2_shape, div](res, t1, t2)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of element wise division."""
        comptime if tensor_id == 0:
            var res_grad = Tensor[dtype](ug_shape)
            elwise_op[ug_shape, t2_shape, div](res_grad, ug, t2)
            return res_grad^
        else:
            comptime broadcast = (t1_shape != t2_shape)
            comptime is_scalar = (t2_shape == TensorShape(1))
            var res_grad = Tensor[dtype](ug_shape)
            var res_ptr = res_grad.data()
            var t1_ptr = t1.data()
            var t2_ptr = t2.data()
            var ug_ptr = ug.data()

            comptime if is_scalar:
                var factor: Scalar[dtype] = -1.0 / (t2[0] ** 2)

                def vec_div_bw_scalar[
                    w: Int
                ](i: Int) {imm res_ptr, imm t1_ptr, imm ug_ptr, imm factor}:
                    res_ptr.unsafe_store(
                        i,
                        factor
                        * t1_ptr.unsafe_load[width=w](i)
                        * ug_ptr.unsafe_load[width=w](i),
                    )

                vectorize[nelts](ug_shape.num_elements(), vec_div_bw_scalar)

            elif broadcast and not is_scalar:
                comptime size = ug_shape.rank()
                comptime strides1 = broadcast_calculate_strides[
                    size, t1_shape, ug_shape
                ]()
                comptime strides2 = broadcast_calculate_strides[
                    size, t2_shape, ug_shape
                ]()

                def vec_div_bw_broadcast[
                    w: Int
                ](i: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr, imm ug_ptr}:
                    var index1 = get_real_index[size, strides1, ug_shape](i)
                    var index2 = get_real_index[size, strides2, ug_shape](i)
                    res_ptr.unsafe_store(
                        i,
                        -t1_ptr.unsafe_load[width=w](index1)
                        / (t2_ptr.unsafe_load[width=w](index2) ** 2)
                        * ug_ptr.unsafe_load[width=w](i),
                    )

                vectorize[1](ug_shape.num_elements(), vec_div_bw_broadcast)

            else:

                def vec_div_bw[
                    w: Int
                ](i: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr, imm ug_ptr}:
                    res_ptr.unsafe_store(
                        i,
                        -t1_ptr.unsafe_load[width=w](i)
                        / (t2_ptr.unsafe_load[width=w](i) ** 2)
                        * ug_ptr.unsafe_load[width=w](i),
                    )

                vectorize[nelts](ug_shape.num_elements(), vec_div_bw)

            return res_grad^


struct DOT:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return TensorShape(t1_shape[0], t2_shape[1])

    @staticmethod
    def forward[
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward pass of the dot operation."""
        dot[t1_shape, t2_shape](res, t1, t2)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of dot product."""
        comptime if tensor_id == 0:
            var res_grad = Tensor[dtype](t1_shape)
            dot_transpose_t2[ug_shape, t2_shape](res_grad, ug, t2)
            return res_grad^
        else:
            var res_grad = Tensor[dtype](t2_shape)
            dot_transpose_t1[t1_shape, ug_shape](res_grad, t1, ug)
            return res_grad^


struct EXP:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        t1_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype]):
        """Forward operation of exp."""
        elwise_transform[exp](res, t1)

    @staticmethod
    def backward[
        ug_shape: TensorShape,
        t1_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], mut grad: Tensor[dtype]):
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

        vectorize[nelts](ug_shape.num_elements(), vec_exp_bw)


struct LOG:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        t1_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype]):
        """Forward operation of log."""
        elwise_transform[log](res, t1)

    @staticmethod
    def backward[
        ug_shape: TensorShape,
        t1_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], mut grad: Tensor[dtype]):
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

        vectorize[nelts](ug_shape.num_elements(), vec_log_bw)


struct POW:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, t2_shape: TensorShape
    ) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
        """Forward operation of element wise pow."""
        elwise_pow(res, t1, Int(t2[0]))

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
    ](ug: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]) -> Tensor[dtype]:
        """Backward operation of element wise pow."""
        var res_grad: Tensor[dtype]
        var a = t2[0]
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        comptime epsilon = 1e-12

        comptime if tensor_id == 0:
            res_grad = Tensor[dtype](t1_shape)
            var res_ptr = res_grad.data()

            def vec_pow_bw_x[
                w: Int
            ](i: Int) {imm res_ptr, imm t1_ptr, imm ug_ptr, imm a}:
                res_ptr.unsafe_store(
                    i,
                    a
                    * ((t1_ptr.unsafe_load[width=w](i) + epsilon) ** (a - 1))
                    * ug_ptr.unsafe_load[width=w](i),
                )

            vectorize[nelts](t1_shape.num_elements(), vec_pow_bw_x)

        else:
            res_grad = Tensor[dtype](t2_shape)
            var acc: Scalar[dtype] = 0

            def vec_pow_bw_y[
                w: Int
            ](i: Int) {mut acc, imm t1_ptr, imm ug_ptr, imm a}:
                var temp_log = log(t1_ptr.unsafe_load[width=w](i))
                var temp_log_is_inf = isinf(temp_log)
                temp_log = temp_log_is_inf.select(SIMD[dtype, w](0), temp_log)
                acc += (
                    (t1_ptr.unsafe_load[width=w](i) ** a)
                    * temp_log
                    * ug_ptr.unsafe_load[width=w](i)
                ).reduce_add()

            vectorize[nelts](ug_shape.num_elements(), vec_pow_bw_y)
            res_grad[0] = acc

        return res_grad^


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
        t_shape: TensorShape, attributes: AttributeVector
    ](mut res: Tensor[dtype], t: Tensor[dtype]):
        """Forward pass of the sum operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tsum(res, t, axis.value().to_int())
        else:
            res[0] = tsum(t)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape, attributes: AttributeVector
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
        """Backward operation of sum."""
        Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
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
        t_shape: TensorShape, attributes: AttributeVector
    ](mut res: Tensor[dtype], t: Tensor[dtype]):
        """Forward pass of the mean operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tmean(res, t, axis.value().to_int())
        else:
            res[0] = tmean(t)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape, attributes: AttributeVector
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
        """Backward operation of mean."""
        comptime axis = attributes["axis"]
        comptime if axis:
            Self.backward[ug_shape, t_shape](ug, t, axis.value().to_int(), grad)
        else:
            Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
        """Backward operation of mean."""
        var grad_val = (
            Scalar[dtype](1.0 / Float64(t_shape.num_elements())) * ug[0]
        )
        accumulate_op[add](grad, grad_val)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], axis: Int, mut grad: Tensor[dtype]):
        """Backward operation of mean."""
        var scale = Scalar[dtype](1.0 / Float64(t_shape[axis]))
        comptime if t_shape == ug_shape:
            var grad_ptr = grad.data()
            var ug_ptr = ug.data()

            def v_mean_eq[w: Int](i: Int) {imm grad_ptr, imm ug_ptr, imm scale}:
                grad_ptr.unsafe_store(
                    i,
                    grad_ptr.unsafe_load[width=w](i)
                    + ug_ptr.unsafe_load[width=w](i) * scale,
                )

            vectorize[nelts](t_shape.num_elements(), v_mean_eq)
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
        t_shape: TensorShape, attributes: AttributeVector
    ](mut res: Tensor[dtype], t: Tensor[dtype]):
        """Forward pass of the max operation."""
        comptime axis = attributes["axis"]
        comptime if axis:
            tmax(res, t, axis.value().to_int())
        else:
            res[0] = tmax(t)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape, attributes: AttributeVector
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
        """Backward operation of max."""
        comptime axis = attributes["axis"]
        comptime if axis:
            Self.backward[ug_shape, t_shape](ug, t, axis.value().to_int(), grad)
        else:
            Self.backward[ug_shape, t_shape](ug, t, grad)

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
        """Backward operation of max."""
        var max_res = tmax(t)
        var sum_eq: Scalar[dtype] = 0
        for i in range(t.num_elements()):
            if t[i] == max_res:
                sum_eq += 1

        var contrib = (1 / sum_eq) * ug[0]
        for i in range(grad.num_elements()):
            if t[i] == max_res:
                grad[i] += contrib

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], axis: Int, mut grad: Tensor[dtype]):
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

            var count_1s: Scalar[dtype] = 0
            for j in range(t.dim(axis)):
                var index = index_base + j * strides[axis]
                if t[index] == max_val:
                    count_1s += 1
            var factor = (1 / count_1s) * ug[i]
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
        t_shape: TensorShape, attributes: AttributeVector
    ](mut res: Tensor[dtype], t: Tensor[dtype]):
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
        ug_shape: TensorShape, t_shape: TensorShape, attributes: AttributeVector
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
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
    def forward[t_shape: TensorShape](mut res: Tensor[dtype], t: Tensor[dtype]):
        """Forward pass of the flatten operation."""
        unsafe_memcpy(
            dest=res.data(), src=t.data(), count=t_shape.num_elements()
        )

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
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
    def forward[t_shape: TensorShape](mut res: Tensor[dtype], t: Tensor[dtype]):
        """Forward pass of the reshape operation."""
        unsafe_memcpy(
            dest=res.data(), src=t.data(), count=t_shape.num_elements()
        )

    @staticmethod
    def backward[
        ug_shape: TensorShape, t_shape: TensorShape
    ](ug: Tensor[dtype], t: Tensor[dtype], mut grad: Tensor[dtype]):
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
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        t3_shape: TensorShape,
    ](
        mut res: Tensor[dtype],
        t1: Tensor[dtype],
        t2: Tensor[dtype],
        t3: Tensor[dtype],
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

        vectorize[nelts](t1_shape.num_elements(), vec_fma)

    @staticmethod
    def backward[
        tensor_id: Int,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        t2_shape: TensorShape,
        t3_shape: TensorShape,
    ](
        ug: Tensor[dtype],
        t1: Tensor[dtype],
        t2: Tensor[dtype],
        t3: Tensor[dtype],
        mut grad: Tensor[dtype],
    ):
        """Backward operation of fma."""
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

            vectorize[nelts](ug_shape.num_elements(), vec_fma_bw0)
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

            vectorize[nelts](ug_shape.num_elements(), vec_fma_bw1)
        else:
            accumulate_op[add](grad, ug)
