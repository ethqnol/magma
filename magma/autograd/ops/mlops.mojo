from std.algorithm.functional import vectorize
from std.math import erf, exp, log, max, min, tanh
from std.memory import unsafe_memcpy
from std.utils.numerics import max_finite, min_finite
from max.algorithm import parallelize

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
    dtype,
    nelts_of,
)
from magma.autograd.attributes import Attribute, AttributeVector
from magma.utils.math_util import add
from magma.utils.tensorutils import accumulate_op, elwise_transform


struct SIGMOID:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    @always_inline
    def sigmoid[
        type: DType, simd_width: SIMDLength, //
    ](x: SIMD[type, simd_width]) -> SIMD[
        type, simd_width
    ] where type.is_floating_point():
        return 1 / (1 + exp(-x))

    @staticmethod
    @always_inline
    def sigmoid_bw[
        type: DType, simd_width: SIMDLength, //
    ](x: SIMD[type, simd_width]) -> SIMD[
        type, simd_width
    ] where type.is_floating_point():
        var s = Self.sigmoid(x)
        return s * (1 - s)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward operation of sigmoid."""
        elwise_transform[Self.sigmoid](res, t1)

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
    ) where dt.is_floating_point():
        """Backward operation of sigmoid."""
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_sigmoid_bw[
            w: Int
        ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                idx,
                grad_ptr.unsafe_load[width=w](idx)
                + Self.sigmoid_bw(t1_ptr.unsafe_load[width=w](idx))
                * ug_ptr.unsafe_load[width=w](idx),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_sigmoid_bw)


struct RELU:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    @always_inline
    def relu[
        type: DType, simd_width: Int
    ](x: SIMD[type, simd_width]) -> SIMD[type, simd_width]:
        return x.gt(0).select(x, SIMD[type, simd_width](0))

    @staticmethod
    @always_inline
    def relu_bw[
        type: DType, simd_width: Int
    ](x: SIMD[type, simd_width]) -> SIMD[type, simd_width]:
        return x.gt(0).select(
            SIMD[type, simd_width](1), SIMD[type, simd_width](0)
        )

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        """Forward operation of relu."""
        var res_ptr = res.data()
        var t1_ptr = t1.data()

        def vec_relu[w: Int](idx: Int) {imm res_ptr, imm t1_ptr}:
            res_ptr.unsafe_store(
                idx, Self.relu(t1_ptr.unsafe_load[width=w](idx))
            )

        vectorize[nelts_of[dt]()](t1_shape.num_elements(), vec_relu)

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
        """Backward operation of relu."""
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_relu_bw[
            w: Int
        ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                idx,
                grad_ptr.unsafe_load[width=w](idx)
                + Self.relu_bw(t1_ptr.unsafe_load[width=w](idx))
                * ug_ptr.unsafe_load[width=w](idx),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_relu_bw)


struct LEAKYRELU:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward operation of leaky_relu."""

        def leaky_relu[
            type: DType,
            simd_width: SIMDLength,
            //,
        ](x: SIMD[type, simd_width]) -> SIMD[
            type, simd_width
        ] where type.is_floating_point():
            var negative_slope = (
                attributes["negative_slope"]
                .or_else(Attribute("negative_slope", 0.01))
                .to_scalar[type]()
            )
            return x.gt(0).select(x, x * negative_slope)

        elwise_transform[leaky_relu](res, t1)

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
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of leaky_relu."""

        @always_inline
        def leaky_relu_bw[
            type: DType, simd_width: Int
        ](x: SIMD[type, simd_width]) -> SIMD[type, simd_width]:
            var negative_slope = (
                attributes["negative_slope"]
                .or_else(Attribute("negative_slope", 0.01))
                .to_scalar[type]()
            )
            return x.gt(0).select(
                SIMD[type, simd_width](1),
                SIMD[type, simd_width](negative_slope),
            )

        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_leaky_relu_bw[
            w: Int
        ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                idx,
                grad_ptr.unsafe_load[width=w](idx)
                + leaky_relu_bw(t1_ptr.unsafe_load[width=w](idx))
                * ug_ptr.unsafe_load[width=w](idx),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_leaky_relu_bw)


struct TANH:
    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    @always_inline
    def tanh[
        type: DType, simd_width: SIMDLength, //
    ](x: SIMD[type, simd_width]) -> SIMD[
        type, simd_width
    ] where type.is_floating_point():
        return (exp(x) - exp(-x)) / (exp(x) + exp(-x))

    @staticmethod
    @always_inline
    def tanh_bw[
        type: DType, simd_width: SIMDLength, //
    ](x: SIMD[type, simd_width]) -> SIMD[
        type, simd_width
    ] where type.is_floating_point():
        var t = Self.tanh(x)
        return 1 - t * t

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward operation of tanh."""
        elwise_transform[Self.tanh](res, t1)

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
    ) where dt.is_floating_point():
        """Backward operation of tanh."""
        var grad_ptr = grad.data()
        var t1_ptr = t1.data()
        var ug_ptr = ug.data()

        def vec_tanh_bw[
            w: Int
        ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
            grad_ptr.unsafe_store(
                idx,
                grad_ptr.unsafe_load[width=w](idx)
                + Self.tanh_bw(t1_ptr.unsafe_load[width=w](idx))
                * ug_ptr.unsafe_load[width=w](idx),
            )

        vectorize[nelts_of[dt]()](ug_shape.num_elements(), vec_tanh_bw)


struct CLIP:
    @staticmethod
    def result_shape(t_shape: TensorShape) -> TensorShape:
        return t_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
        """Forward pass of the clip operation."""
        comptime min_attr = attributes["min"]
        comptime max_attr = attributes["max"]

        var min_val: Scalar[dt]
        comptime if min_attr:
            min_val = min_attr.value().to_scalar[dt]()
        else:
            min_val = min_finite[dt]()

        var max_val: Scalar[dt]
        comptime if max_attr:
            max_val = max_attr.value().to_scalar[dt]()
        else:
            max_val = max_finite[dt]()

        var res_ptr = res.data()
        var t_ptr = t.data()

        def vec_clip[
            w: Int
        ](i: Int) {imm res_ptr, imm t_ptr, imm min_val, imm max_val}:
            res_ptr.unsafe_store(
                i, t_ptr.unsafe_load[width=w](i).clamp(min_val, max_val)
            )

        vectorize[nelts_of[dt]()](t_shape.num_elements(), vec_clip)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        ug: ImmTensorView[dt, _],
        t: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of clip."""
        comptime min_attr = attributes["min"]
        comptime max_attr = attributes["max"]

        var min_val: Scalar[dt]
        comptime if min_attr:
            min_val = min_attr.value().to_scalar[dt]()
        else:
            min_val = min_finite[dt]()

        var max_val: Scalar[dt]
        comptime if max_attr:
            max_val = max_attr.value().to_scalar[dt]()
        else:
            max_val = max_finite[dt]()

        var grad_ptr = grad.data()
        var t_ptr = t.data()
        var ug_ptr = ug.data()

        def vec_clip_bw[
            w: Int
        ](
            i: Int,
        ) {
            imm grad_ptr, imm t_ptr, imm ug_ptr, imm min_val, imm max_val
        }:
            var val = t_ptr.unsafe_load[width=w](i)
            var cur = grad_ptr.unsafe_load[width=w](i)
            grad_ptr.unsafe_store(
                i,
                (val.ge(min_val) & val.le(max_val)).select(
                    cur + ug_ptr.unsafe_load[width=w](i), cur
                ),
            )

        vectorize[nelts_of[dt]()](t_shape.num_elements(), vec_clip_bw)


struct SQUEEZE:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var dim = attributes["dims"]
        var dims_to_squeeze = dim.value().to_shape() if dim else TensorShape()

        var new_shape = List[Int]()
        for i in range(t1_shape.rank()):
            if (not dim and t1_shape[i] == 1) or (
                i in dims_to_squeeze and t1_shape[i] == 1
            ):
                continue
            new_shape.append(t1_shape[i])

        return TensorShape(new_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        unsafe_memcpy(dest=res.data(), src=t1.data(), count=t1.num_elements())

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
        accumulate_op[add](grad, ug)


struct UNSQUEEZE:
    @staticmethod
    def result_shape(
        t1_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var dim = attributes["dims"]
        var dims_to_squeeze = dim.value().to_shape() if dim else TensorShape()

        var new_rank = t1_shape.rank() + dims_to_squeeze.rank()

        var new_shape = List[Int]()
        var j = 0
        for i in range(new_rank):
            if i in dims_to_squeeze or i - new_rank in dims_to_squeeze:
                new_shape.append(1)
            else:
                new_shape.append(t1_shape[j])
                j += 1

        return TensorShape(new_shape)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        unsafe_memcpy(dest=res.data(), src=t1.data(), count=t1.num_elements())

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
        accumulate_op[add](grad, ug)


struct SLICE:
    @staticmethod
    def adjust_boundary(slice: Int, dim_size: Int) -> Int:
        var s = slice if slice >= 0 else dim_size + slice
        return max(min(s, dim_size), 0)

    @staticmethod
    def default_starts(shape: List[Int]) -> List[Int]:
        return List[Int](length=len(shape), fill=0)

    @staticmethod
    def default_ends(shape: List[Int]) -> List[Int]:
        return shape.copy()

    @staticmethod
    def default_steps(shape: List[Int]) -> List[Int]:
        return List[Int](length=len(shape), fill=1)

    @staticmethod
    def default_axes(shape: TensorShape) -> List[Int]:
        var axes = List[Int]()
        for i in range(shape.rank()):
            axes.append(i)
        return axes^

    @staticmethod
    def result_shape(
        t1_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var starts_attr = attributes["starts"]
        var ends_attr = attributes["ends"]
        if not starts_attr or not ends_attr:
            return t1_shape

        var starts = starts_attr.value().to_list()
        var ends = ends_attr.value().to_list()
        var steps_attr = attributes["steps"]
        var steps = (
            steps_attr.value().to_list() if steps_attr else Self.default_steps(
                starts
            )
        )
        var axes_attr = attributes["axes"]
        var axes = (
            axes_attr.value().to_list() if axes_attr else Self.default_axes(
                t1_shape
            )
        )

        var new_shape = t1_shape
        for i in range(len(starts)):
            var axis = axes[i]
            new_shape[axis] = len(
                range(
                    start=Self.adjust_boundary(starts[i], t1_shape[axis]),
                    end=Self.adjust_boundary(ends[i], t1_shape[axis]),
                    step=steps[i],
                )
            )

        return new_shape

    @staticmethod
    def reorder_positions[
        id: Int
    ](original: List[Int], axes: List[Int], t1_shape: List[Int]) -> TensorShape:
        var updated: List[Int]

        comptime if id == 0:
            updated = Self.default_starts(t1_shape)
        elif id == 1:
            updated = Self.default_ends(t1_shape)
        else:
            updated = Self.default_steps(t1_shape)

        for i in range(len(axes)):
            var axis = axes[i]
            updated[axis] = original[i] if id == 2 else Self.adjust_boundary(
                original[i], t1_shape[axis]
            )

        return TensorShape(updated)

    @staticmethod
    def recursive_iters_slice[
        shape: TensorShape,
        original_shape: TensorShape,
        steps: TensorShape,
        starts: TensorShape,
        ends: TensorShape,
        backward_op: Bool = False,
        dt: DType = dtype,
    ](
        res_ptr: MutPointer[Scalar[dt], _],
        t1_ptr: ImmPointer[Scalar[dt], _],
        last_dims: Int,
        position: Int,
        last_position: Int,
        idx: Int,
        idx_original: Int,
    ):
        comptime strides = shape.strides()
        comptime t1_strides = original_shape.strides()

        var idx_temp = idx
        var idx_original_temp = (
            starts[position] * t1_strides[position] + idx_original
        )

        if position == last_position + 1:
            comptime last_pos = shape.rank() - 1
            comptime stride = t1_strides[last_pos] * steps[last_pos]

            def v_slice[
                w: Int
            ](k: Int) {
                imm res_ptr, imm t1_ptr, imm idx_temp, mut idx_original_temp
            }:
                comptime if not backward_op:
                    comptime if steps[last_pos] == 1:
                        res_ptr.unsafe_store(
                            idx_temp + k,
                            t1_ptr.unsafe_load[width=w](idx_original_temp),
                        )
                    else:
                        res_ptr.unsafe_store(
                            idx_temp + k,
                            t1_ptr.unsafe_offset(
                                idx_original_temp
                            ).unsafe_strided_load[width=w](stride),
                        )
                else:
                    comptime if steps[last_pos] == 1:
                        res_ptr.unsafe_store(
                            idx_original_temp,
                            res_ptr.unsafe_load[width=w](idx_original_temp)
                            + t1_ptr.unsafe_load[width=w](idx_temp + k),
                        )
                    else:
                        var dst = res_ptr.unsafe_offset(idx_original_temp)
                        dst.unsafe_strided_store[width=w](
                            dst.unsafe_strided_load[width=w](stride)
                            + t1_ptr.unsafe_load[width=w](idx_temp + k),
                            stride,
                        )

                idx_original_temp += stride * w

            vectorize[nelts_of[dt]()](last_dims, v_slice)
            return

        for _ in range(shape[position]):
            Self.recursive_iters_slice[
                shape, original_shape, steps, starts, ends, backward_op, dt
            ](
                res_ptr,
                t1_ptr,
                last_dims,
                position + 1,
                last_position,
                idx_temp,
                idx_original_temp,
            )

            idx_temp += strides[position]
            idx_original_temp += steps[position] * t1_strides[position]

    @staticmethod
    def slice_kernel[
        dt: DType,
        //,
        res_shape: TensorShape,
        original_shape: TensorShape,
        steps: TensorShape,
        starts: TensorShape,
        ends: TensorShape,
        backward_op: Bool = False,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        comptime strides = original_shape.strides()

        var last_dims = 1
        var positions_to_skip = 0
        for i in range(res_shape.rank() - 1, -1, -1):
            if steps[i] != 1 and i != res_shape.rank() - 1:
                break
            last_dims *= res_shape[i]
            positions_to_skip += 1
            if starts[i] != 0 or ends[i] != original_shape[i] or steps[i] != 1:
                break

        var first_dims = 1
        var start_position = 0
        for i in range(res_shape.rank() - positions_to_skip):
            if steps[i] != 1 or starts[i] != 0 or ends[i] != original_shape[i]:
                break
            first_dims *= res_shape[i]
            start_position += 1

        var middle_dims = res_shape.num_elements() // last_dims // first_dims
        var res_ptr = res.data()
        var t1_ptr = t1.data()
        var last_pos = res_shape.rank() - 1 - positions_to_skip
        var orig_stride = (
            0 if start_position == 0 else strides[start_position - 1]
        )

        def p_slice(
            i: Int,
        ) {
            imm res_ptr,
            imm t1_ptr,
            imm last_dims,
            imm start_position,
            imm last_pos,
            imm middle_dims,
            imm orig_stride,
        }:
            Self.recursive_iters_slice[
                res_shape, original_shape, steps, starts, ends, backward_op, dt
            ](
                res_ptr,
                t1_ptr,
                last_dims,
                start_position,
                last_pos,
                i * middle_dims * last_dims,
                i * orig_stride,
            )

        if (
            res_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
            and first_dims >= 2
        ):
            parallelize(p_slice, first_dims)
        else:
            for i in range(first_dims):
                p_slice(i)

    @staticmethod
    def _extract_axes[
        t1_shape: TensorShape, attributes: AttributeVector
    ]() -> List[Int]:
        comptime axes_attr = attributes["axes"]
        comptime if axes_attr:
            return axes_attr.value().to_list()
        else:
            return Self.default_axes(t1_shape)

    @staticmethod
    def _extract_steps[
        t1_shape: TensorShape, attributes: AttributeVector
    ](axes: List[Int],) -> TensorShape:
        comptime steps_attr = attributes["steps"]
        comptime if steps_attr:
            return Self.reorder_positions[2](
                steps_attr.value().to_list(), axes, t1_shape.to_list()
            )
        else:
            return TensorShape(Self.default_steps(t1_shape.to_list()))

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
        comptime axes = Self._extract_axes[t1_shape, attributes]()
        comptime starts = Self.reorder_positions[0](
            attributes["starts"]
            .or_else(Attribute("starts", TensorShape(0)))
            .to_list(),
            axes,
            t1_shape.to_list(),
        )
        comptime ends = Self.reorder_positions[1](
            attributes["ends"]
            .or_else(Attribute("ends", TensorShape(0)))
            .to_list(),
            axes,
            t1_shape.to_list(),
        )
        comptime steps = Self._extract_steps[t1_shape, attributes](axes)
        comptime res_shape = Self.result_shape(t1_shape, attributes)

        Self.slice_kernel[res_shape, t1_shape, steps, starts, ends, False](
            res, t1
        )

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        attributes: AttributeVector = AttributeVector(),
    ](
        ug: ImmTensorView[dt, _],
        t1: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        comptime axes = Self._extract_axes[t1_shape, attributes]()
        comptime starts = Self.reorder_positions[0](
            attributes["starts"]
            .or_else(Attribute("starts", TensorShape(0)))
            .to_list(),
            axes,
            t1_shape.to_list(),
        )
        comptime ends = Self.reorder_positions[1](
            attributes["ends"]
            .or_else(Attribute("ends", TensorShape(0)))
            .to_list(),
            axes,
            t1_shape.to_list(),
        )
        comptime steps = Self._extract_steps[t1_shape, attributes](axes)

        Self.slice_kernel[ug_shape, t1_shape, steps, starts, ends, True](
            grad, ug
        )


struct SILU:
    """SiLU (Swish) activation operator: `x * sigmoid(x)`."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    @always_inline
    def _sigmoid_safe[
        type: DType, simd_width: Int
    ](x: SIMD[type, simd_width]) -> SIMD[
        type, simd_width
    ] where type.is_floating_point():
        var zero = SIMD[type, simd_width](0.0)
        var one = SIMD[type, simd_width](1.0)
        var e = exp(-abs(x))
        return x.ge(zero).select(one, e) / (one + e)

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of SiLU activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def vec_silu[w: Int](idx: Int) {imm res_ptr, imm t1_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var y = x * Self._sigmoid_safe(x)
                res_ptr.unsafe_store(idx, y.cast[dt]())

            vectorize[nelts_of[acc_dt]()](t1_shape.num_elements(), vec_silu)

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
    ) where dt.is_floating_point():
        """Backward pass of SiLU activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var grad_ptr = grad.data()
            var t1_ptr = t1.data()
            var ug_ptr = ug.data()

            def vec_silu_bw[
                w: Int
            ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var g = ug_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var one = SIMD[acc_dt, w](1.0)
                var s = Self._sigmoid_safe(x)
                var dsilu = s * (one + x * (one - s))
                var acc = grad_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                grad_ptr.unsafe_store(idx, (acc + g * dsilu).cast[dt]())

            vectorize[nelts_of[acc_dt]()](ug_shape.num_elements(), vec_silu_bw)


struct GELU:
    """Gaussian Error Linear Unit operator (exact or tanh approximation)."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of GELU activation."""
        comptime approx = attributes["approximate"].or_else(
            Attribute("approximate", "none")
        ).to_string()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def vec_gelu[w: Int](idx: Int) {imm res_ptr, imm t1_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var half = SIMD[acc_dt, w](0.5)
                var one = SIMD[acc_dt, w](1.0)
                comptime if approx == "tanh":
                    var k = SIMD[acc_dt, w](0.7978845608028654)
                    var c = SIMD[acc_dt, w](0.044715)
                    var u = k * (x + c * x * x * x)
                    var y = half * x * (one + tanh(u))
                    res_ptr.unsafe_store(idx, y.cast[dt]())
                else:
                    var inv_sqrt2 = SIMD[acc_dt, w](0.7071067811865475)
                    var y = half * x * (one + erf(x * inv_sqrt2))
                    res_ptr.unsafe_store(idx, y.cast[dt]())

            vectorize[nelts_of[acc_dt]()](t1_shape.num_elements(), vec_gelu)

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
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward pass of GELU activation."""
        comptime approx = attributes["approximate"].or_else(
            Attribute("approximate", "none")
        ).to_string()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var grad_ptr = grad.data()
            var t1_ptr = t1.data()
            var ug_ptr = ug.data()

            def vec_gelu_bw[
                w: Int
            ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var g = ug_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var half = SIMD[acc_dt, w](0.5)
                var one = SIMD[acc_dt, w](1.0)
                var acc = grad_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                comptime if approx == "tanh":
                    var k = SIMD[acc_dt, w](0.7978845608028654)
                    var c = SIMD[acc_dt, w](0.044715)
                    var u = k * (x + c * x * x * x)
                    var t = tanh(u)
                    var du = k * (one + SIMD[acc_dt, w](3.0) * c * x * x)
                    var dgelu = half * (one + t) + half * x * (one - t * t) * du
                    grad_ptr.unsafe_store(idx, (acc + g * dgelu).cast[dt]())
                else:
                    var inv_sqrt2 = SIMD[acc_dt, w](0.7071067811865475)
                    var inv_sqrt2pi = SIMD[acc_dt, w](0.3989422804014327)
                    var cdf = half * (one + erf(x * inv_sqrt2))
                    var pdf = inv_sqrt2pi * exp(-half * x * x)
                    var dgelu = cdf + x * pdf
                    grad_ptr.unsafe_store(idx, (acc + g * dgelu).cast[dt]())

            vectorize[nelts_of[acc_dt]()](ug_shape.num_elements(), vec_gelu_bw)


struct ELU:
    """Exponential Linear Unit operator: `x` if `x > 0` else `alpha*(e^x-1)`."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of ELU activation."""
        comptime alpha_f64 = attributes["alpha"].or_else(
            Attribute("alpha", 1.0)
        ).to_scalar[DType.float64]()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var alpha = Scalar[acc_dt](alpha_f64)
            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def vec_elu[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm alpha}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var a = SIMD[acc_dt, w](alpha)
                var y = x.gt(zero).select(x, a * (exp(x) - one))
                res_ptr.unsafe_store(idx, y.cast[dt]())

            vectorize[nelts_of[acc_dt]()](t1_shape.num_elements(), vec_elu)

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
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward pass of ELU activation."""
        comptime alpha_f64 = attributes["alpha"].or_else(
            Attribute("alpha", 1.0)
        ).to_scalar[DType.float64]()
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var alpha = Scalar[acc_dt](alpha_f64)
            var grad_ptr = grad.data()
            var t1_ptr = t1.data()
            var ug_ptr = ug.data()

            def vec_elu_bw[
                w: Int
            ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr, imm alpha}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var g = ug_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var a = SIMD[acc_dt, w](alpha)
                var delu = x.gt(zero).select(one, a * exp(x))
                var acc = grad_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                grad_ptr.unsafe_store(idx, (acc + g * delu).cast[dt]())

            vectorize[nelts_of[acc_dt]()](ug_shape.num_elements(), vec_elu_bw)


struct MISH:
    """Mish activation operator: `x * tanh(softplus(x))`."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of Mish activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def vec_mish[w: Int](idx: Int) {imm res_ptr, imm t1_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var thresh = SIMD[acc_dt, w](20.0)
                var sp = max(x, zero) + log(one + exp(-abs(x)))
                var y = x.gt(thresh).select(x, x * tanh(sp))
                res_ptr.unsafe_store(idx, y.cast[dt]())

            vectorize[nelts_of[acc_dt]()](t1_shape.num_elements(), vec_mish)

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
    ) where dt.is_floating_point():
        """Backward pass of Mish activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var grad_ptr = grad.data()
            var t1_ptr = t1.data()
            var ug_ptr = ug.data()

            def vec_mish_bw[
                w: Int
            ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var g = ug_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var thresh = SIMD[acc_dt, w](20.0)
                var sp = max(x, zero) + log(one + exp(-abs(x)))
                var t = tanh(sp)
                var s = SILU._sigmoid_safe(x)
                var dmish = x.gt(thresh).select(one, t + x * (one - t * t) * s)
                var acc = grad_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                grad_ptr.unsafe_store(idx, (acc + g * dmish).cast[dt]())

            vectorize[nelts_of[acc_dt]()](ug_shape.num_elements(), vec_mish_bw)


struct HARDSWISH:
    """Hardswish activation operator: `x * clamp(x + 3, 0, 6) / 6`."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
    ](
        res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Forward pass of Hardswish activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var res_ptr = res.data()
            var t1_ptr = t1.data()

            def vec_hs[w: Int](idx: Int) {imm res_ptr, imm t1_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var neg3 = SIMD[acc_dt, w](-3.0)
                var pos3 = SIMD[acc_dt, w](3.0)
                var inv6 = SIMD[acc_dt, w](1.0 / 6.0)
                var mid = x * (x + pos3) * inv6
                var y = x.le(neg3).select(zero, x.ge(pos3).select(x, mid))
                res_ptr.unsafe_store(idx, y.cast[dt]())

            vectorize[nelts_of[acc_dt]()](t1_shape.num_elements(), vec_hs)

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
    ) where dt.is_floating_point():
        """Backward pass of Hardswish activation."""
        comptime acc_dt = accum_dtype[dt]()
        comptime if acc_dt.is_floating_point():
            var grad_ptr = grad.data()
            var t1_ptr = t1.data()
            var ug_ptr = ug.data()

            def vec_hs_bw[
                w: Int
            ](idx: Int) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
                var x = t1_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var g = ug_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                var zero = SIMD[acc_dt, w](0.0)
                var one = SIMD[acc_dt, w](1.0)
                var two = SIMD[acc_dt, w](2.0)
                var neg3 = SIMD[acc_dt, w](-3.0)
                var pos3 = SIMD[acc_dt, w](3.0)
                var inv6 = SIMD[acc_dt, w](1.0 / 6.0)
                var dmid = (two * x + pos3) * inv6
                var dhs = x.le(neg3).select(zero, x.ge(pos3).select(one, dmid))
                var acc = grad_ptr.unsafe_load[width=w](idx).cast[acc_dt]()
                grad_ptr.unsafe_store(idx, (acc + g * dhs).cast[dt]())

            vectorize[nelts_of[acc_dt]()](ug_shape.num_elements(), vec_hs_bw)
