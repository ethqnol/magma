from std.algorithm.functional import vectorize
from std.math import max, min, sqrt
from std.utils.index import IndexList
from std.utils.numerics import min_finite
from max.algorithm import parallelize

from magma import Tensor, TensorShape, dtype, nelts
from magma.nn.tensor import MAX_RANK
from magma.utils.math_util import add, div, max_simd, mul, sub


@always_inline
def fill[dtype: DType](mut t: Tensor[dtype], val: Scalar[dtype]):
    var t_ptr = t.data()

    def fill_vec[w: Int](idx: Int) {imm t_ptr, imm val}:
        t_ptr.unsafe_store(idx, SIMD[dtype, w](val))

    vectorize[nelts](t.num_elements(), fill_vec)


# ----- Functions to access positions in tensor data -----
@always_inline
def get_real_index[
    size: Int, strides_shape: IndexList[size], broadcast_shape: TensorShape
](i: Int) -> Int:
    var index_res = 0
    var linear_index = i

    comptime for dim in range(size):
        comptime j = size - 1 - dim
        comptime stride_value = strides_shape[j]
        comptime shape_value = broadcast_shape[j]

        var div_val, mod_val = divmod(linear_index, shape_value)
        index_res += mod_val * stride_value
        linear_index = div_val

    return index_res


# ----- Broadcast functions -----
@always_inline
def broadcast_shapes(s1: TensorShape, s2: TensorShape) -> TensorShape:
    var ndim = max(s1.rank(), s2.rank())
    var diff = abs(s1.rank() - s2.rank())

    var big = s1 if s1.rank() > s2.rank() else s2
    var small = s2 if s1.rank() > s2.rank() else s1

    var res = IndexList[MAX_RANK](-1)

    for i in range(ndim - 1, diff - 1, -1):
        var a = big[i]
        var b = small[i - diff]
        if b == a:
            res[i] = a
        elif a == 1 or b == 1:
            res[i] = a * b
        else:
            print(
                t"[ERROR] Shapes {s1} and {s2} cannot be broadcasted together."
            )

    for i in range(diff - 1, -1, -1):
        res[i] = big[i]

    return TensorShape(rank=ndim, shape=res)


@always_inline
def broadcast_shapes(*s: TensorShape) -> TensorShape:
    var result_shape = s[0]

    for i in range(1, len(s)):
        result_shape = broadcast_shapes(result_shape, s[i])

    return result_shape


@always_inline
def broadcast_calculate_strides[
    size: Int, shape: TensorShape, broadcast_shape: TensorShape
]() -> IndexList[size]:
    comptime shape_rank = shape.rank()
    comptime diff = size - shape_rank

    var strides = IndexList[size](0)

    var stride = 1
    for i in range(shape_rank - 1, -1, -1):
        if shape[i] != 1:
            strides[i + diff] = stride
            stride *= shape[i]

    return strides


# ----- Element-wise unary operations -----
@always_inline
def elwise_transform[
    func: def[dtype: DType, width: SIMDLength, //](
        x: SIMD[dtype, width]
    ) thin -> SIMD[dtype, width] where dtype.is_floating_point(),
](mut res: Tensor[dtype], t: Tensor[dtype]):
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t_ptr}:
        res_ptr.unsafe_store(idx, func(t_ptr.unsafe_load[width=w](idx)))

    vectorize[nelts](t.num_elements(), vecmath)


def elwise_transform[
    func: def[dtype: DType, width: SIMDLength, //](
        x: SIMD[dtype, width]
    ) thin -> SIMD[dtype, width] where dtype.is_floating_point(),
](mut t: Tensor[dtype]):
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm t_ptr}:
        t_ptr.unsafe_store(idx, func(t_ptr.unsafe_load[width=w](idx)))

    vectorize[nelts](t.num_elements(), vecmath)


# ----- Element-wise binary operations -----
@always_inline
def elwise_pow(mut res: Tensor[dtype], t: Tensor[dtype], x: Int):
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecpow[w: Int](idx: Int) {imm res_ptr, imm t_ptr, imm x}:
        res_ptr.unsafe_store(idx, t_ptr.unsafe_load[width=w](idx) ** x)

    vectorize[nelts](t.num_elements(), vecpow)


@always_inline
def elwise_op[
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
    comptime broadcast: Bool = (t1_shape != t2_shape)
    comptime is_scalar: Bool = (t2_shape == TensorShape(1))

    comptime if t2_shape == TensorShape(1):
        elwise_op[func](res, t1, t2[0])
    elif t1_shape == TensorShape(1):
        elwise_op[func](res, t1[0], t2)
    elif broadcast and not is_scalar:
        comptime res_shape = broadcast_shapes(t1_shape, t2_shape)
        broadcast_elwise_op[t1_shape, t2_shape, res_shape, func](res, t1, t2)
    else:
        elwise_op[func](res, t1, t2)


@always_inline
def elwise_op[
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
    """Element-wise operation on two tensors of equal shape."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()
    var t2_ptr = t2.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr}:
        res_ptr.unsafe_store(
            idx,
            func[dtype, w](
                t1_ptr.unsafe_load[width=w](idx),
                t2_ptr.unsafe_load[width=w](idx),
            ),
        )

    vectorize[nelts](t1.num_elements(), vecmath)


@always_inline
def elwise_op[
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t1: Tensor[dtype], a: Scalar[dtype]):
    """Element-wise operation on a tensor and a scalar."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dtype, w](t1_ptr.unsafe_load[width=w](idx), a)
        )

    vectorize[nelts](t1.num_elements(), vecmath)


@always_inline
def elwise_op[
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], a: Scalar[dtype], t1: Tensor[dtype]):
    """Element-wise operation on a scalar and a tensor."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dtype, w](a, t1_ptr.unsafe_load[width=w](idx))
        )

    vectorize[nelts](t1.num_elements(), vecmath)


def broadcast_elwise_op[
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    res_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
    comptime size = res_shape.rank()
    comptime strides1 = broadcast_calculate_strides[size, t1_shape, res_shape]()
    comptime strides2 = broadcast_calculate_strides[size, t2_shape, res_shape]()

    var res_ptr = res.data()
    var t1_ptr = t1.data()
    var t2_ptr = t2.data()

    def vec_op[w: Int](i: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr}:
        var index1 = get_real_index[size, strides1, res_shape](i)
        var index2 = get_real_index[size, strides2, res_shape](i)

        res_ptr.unsafe_store(
            i,
            func[dtype, w](
                t1_ptr.unsafe_load[width=w](index1),
                t2_ptr.unsafe_load[width=w](index2),
            ),
        )

    vectorize[1](res.num_elements(), vec_op)


@always_inline
def accumulate_op[
    res_shape: TensorShape,
    t1_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t1: Tensor[dtype]):
    comptime if res_shape == t1_shape:
        accumulate_op[func](res, t1)
        return

    comptime size = res_shape.rank()
    comptime strides1 = broadcast_calculate_strides[size, t1_shape, res_shape]()

    var res_ptr = res.data()
    var t1_ptr = t1.data()

    def vec_op[w: Int](i: Int) {imm res_ptr, imm t1_ptr}:
        var index1 = get_real_index[size, strides1, res_shape](i)
        res_ptr.unsafe_store(
            i,
            func[dtype, w](
                res_ptr.unsafe_load[width=w](i),
                t1_ptr.unsafe_load[width=w](index1),
            ),
        )

    vectorize[1](res.num_elements(), vec_op)


@always_inline
def accumulate_op[
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], t: Tensor[dtype]):
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t_ptr}:
        res_ptr.unsafe_store(
            idx,
            func[dtype, w](
                res_ptr.unsafe_load[width=w](idx),
                t_ptr.unsafe_load[width=w](idx),
            ),
        )

    vectorize[nelts](t.num_elements(), vecmath)


@always_inline
def accumulate_op[
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](mut res: Tensor[dtype], a: Scalar[dtype]):
    var res_ptr = res.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dtype, w](res_ptr.unsafe_load[width=w](idx), a)
        )

    vectorize[nelts](res.num_elements(), vecmath)


@always_inline
def accumulate_grad(mut grad: Tensor[dtype], res_grad: Tensor[dtype]):
    accumulate_op[add](grad, res_grad)


@always_inline
def accumulate_grad[
    grad_shape: TensorShape, res_grad_shape: TensorShape
](mut grad: Tensor[dtype], res_grad: Tensor[dtype]):
    comptime if grad_shape == res_grad_shape:
        accumulate_op[add](grad, res_grad)
    elif res_grad_shape == TensorShape(1):
        accumulate_op[add](grad, res_grad[0])
    elif grad_shape != res_grad_shape:
        comptime size = res_grad_shape.rank()
        comptime strides_grad = broadcast_calculate_strides[
            size, grad_shape, res_grad_shape
        ]()

        var grad_ptr = grad.data()
        var res_grad_ptr = res_grad.data()

        def vec_op[w: Int](i: Int) {imm grad_ptr, imm res_grad_ptr}:
            var index = get_real_index[size, strides_grad, res_grad_shape](i)
            grad_ptr[unsafe_offset=index] += res_grad_ptr.unsafe_load[width=w](
                i
            ).reduce_add()

        vectorize[1](res_grad.num_elements(), vec_op)


# ---- Transform functions -----
@always_inline
def transpose_2D[t_shape: TensorShape](t: Tensor[dtype]) -> Tensor[dtype]:
    var t_new = Tensor[dtype](t_shape[1], t_shape[0])

    comptime stride = t_shape[0]
    var res_ptr = t_new.data()
    var t_ptr = t.data()
    var cols = t.dim(1)

    def proc_row(i: Int) {imm res_ptr, imm t_ptr, imm cols}:
        def proc_column[w: Int](j: Int) {imm res_ptr, imm t_ptr, imm i}:
            res_ptr.unsafe_offset(j * t_shape[0] + i).unsafe_strided_store[
                width=w
            ](t_ptr.unsafe_load[width=w](i * t_shape[1] + j), stride)

        vectorize[nelts](cols, proc_column)

    parallelize(proc_row, t_shape[0])

    return t_new^


@always_inline
def transpose_2D[
    t_shape: TensorShape
](t: ImmPointer[Scalar[dtype], _]) -> List[Scalar[dtype]]:
    var t_new = List[Scalar[dtype]](
        length=t_shape[1] * t_shape[0], fill=Scalar[dtype](0)
    )

    comptime stride = t_shape[0]
    var res_ptr = t_new.unsafe_ptr()

    def proc_row(i: Int) {imm res_ptr, imm t}:
        def proc_column[w: Int](j: Int) {imm res_ptr, imm t, imm i}:
            res_ptr.unsafe_offset(j * t_shape[0] + i).unsafe_strided_store[
                width=w
            ](t.unsafe_load[width=w](i * t_shape[1] + j), stride)

        vectorize[nelts](t_shape[1], proc_column)

    parallelize(proc_row, t_shape[0])

    return t_new^


# ----- Reduction functions -----
@always_inline
def reduce[
    op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width], y: SIMD[type, simd_width]
    ) thin -> SIMD[type, simd_width],
    reduce_op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width]
    ) thin -> Scalar[type],
](t: Tensor[dtype], starting_value: SIMD[dtype, nelts]) -> Scalar[dtype]:
    var m: SIMD[dtype, nelts] = starting_value
    var t_ptr = t.data()

    def vecreduce[_nelts: Int](idx: Int) {mut m, imm t_ptr}:
        comptime if _nelts == 1:
            m[0] = op[dtype, 1](m[0], t_ptr.unsafe_load[width=1](idx)[0])[0]
        else:
            m = op[dtype, nelts](m, t_ptr.unsafe_load[width=nelts](idx))

    vectorize[nelts](t.num_elements(), vecreduce)
    return reduce_op[dtype, nelts](m)


def get_reduce_shape(t: TensorShape, axis: Int) -> TensorShape:
    var rank = t.rank()
    var new_shape = IndexList[MAX_RANK](0)
    for i in range(rank):
        if i == axis:
            new_shape[i] = 1
        else:
            new_shape[i] = t[i]
    return TensorShape(rank=rank, shape=new_shape)


@always_inline
def reduce[
    op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width], y: SIMD[type, simd_width]
    ) thin -> SIMD[type, simd_width],
    reduce_op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width]
    ) thin -> Scalar[type],
](
    mut res: Tensor[dtype],
    t: Tensor[dtype],
    axis: Int,
    starting_value: SIMD[dtype, nelts],
):
    var strides = t.strides()
    var stride_axis = strides[axis]
    var axis_len = t.dim(axis)
    var res_ptr = res.data()
    var t_ptr = t.data()

    def parallel_reduce(
        i: Int,
    ) {
        imm res_ptr,
        imm t_ptr,
        imm starting_value,
        imm stride_axis,
        imm axis_len,
    }:
        var m: SIMD[dtype, nelts] = starting_value

        var index_base = (i % stride_axis) + (i // stride_axis) * (
            stride_axis * axis_len
        )

        def axisreduce[
            _nelts: Int
        ](j: Int) {mut m, imm t_ptr, imm index_base, imm stride_axis}:
            var index = index_base + j * stride_axis
            comptime if _nelts == 1:
                m[0] = op[dtype, 1](
                    m[0],
                    t_ptr.unsafe_offset(index).unsafe_strided_load[width=1](
                        stride_axis
                    )[0],
                )[0]
            else:
                m = op[dtype, nelts](
                    m,
                    t_ptr.unsafe_offset(index).unsafe_strided_load[width=nelts](
                        stride_axis
                    ),
                )

        vectorize[nelts](axis_len, axisreduce)

        res_ptr[unsafe_offset=i] = reduce_op[dtype, nelts](m)

    parallelize(parallel_reduce, t.num_elements() // axis_len)


@always_inline
def _reduce_sum[
    type: DType, simd_width: Int
](x: SIMD[type, simd_width]) -> Scalar[type]:
    return x.reduce_add()


@always_inline
def tsum(t: Tensor[dtype]) -> Scalar[dtype]:
    var starting_value = SIMD[dtype, nelts](0)
    return reduce[add, _reduce_sum](t, starting_value)


@always_inline
def tmean(t: Tensor[dtype]) -> Scalar[dtype]:
    return tsum(t) / Scalar[dtype](t.num_elements())


@always_inline
def tstd(t: Tensor[dtype]) -> Scalar[dtype]:
    var mu: Scalar[dtype] = tmean(t)
    var variance: Scalar[dtype] = 0
    var t_ptr = t.data()

    def vecvar[w: Int](idx: Int) {mut variance, imm t_ptr, imm mu}:
        var diff = t_ptr.unsafe_load[width=w](idx) - mu
        variance += (diff * diff).reduce_add()

    vectorize[nelts](t.num_elements(), vecvar)

    return sqrt(variance / Scalar[dtype](t.num_elements()))


@always_inline
def tsum(mut res: Tensor[dtype], t: Tensor[dtype], axis: Int):
    var starting_value = SIMD[dtype, nelts](0)
    reduce[add, _reduce_sum](res, t, axis, starting_value)


@always_inline
def tmean(mut res: Tensor[dtype], t: Tensor[dtype], axis: Int):
    var num_elements_axis = Scalar[dtype](t.dim(axis))
    tsum(res, t, axis)
    accumulate_op[div](res, num_elements_axis)


@always_inline
def tstd(mut res: Tensor[dtype], t: Tensor[dtype], axis: Int):
    var mu = Tensor[dtype](get_reduce_shape(t.shape(), axis))
    tmean(mu, t, axis)

    var num_elements_axis = Scalar[dtype](t.dim(axis))
    var strides = t.strides()
    var strides_mu = mu.strides()
    var stride_axis = strides[axis]
    var t_shape = t.shape()
    var mu_shape = mu.shape()
    var t_ptr = t.data()

    def get_t_index(
        i: Int,
        j: Int,
        axis: Int,
        shape: TensorShape,
        strides: IndexList[MAX_RANK],
    ) -> Int:
        var index_res = 0
        for k in range(shape.rank()):
            if k == axis:
                index_res += j * strides[k]
            else:
                index_res += (i % shape[k]) * strides[k]
        return index_res

    def get_mu_index(
        i: Int, axis: Int, shape: TensorShape, strides: IndexList[MAX_RANK]
    ) -> Int:
        var index_res = 0
        for k in range(shape.rank()):
            if k != axis:
                index_res += (i % shape[k]) * strides[k]
        return index_res

    for i in range(t.num_elements() // t.dim(axis)):
        var mu_index = get_mu_index(i, axis, mu_shape, strides_mu)
        var mu_val = mu[mu_index]
        var acc: Scalar[dtype] = 0

        def vecvar[
            w: Int
        ](
            j: Int,
        ) {
            mut acc,
            imm t_ptr,
            imm i,
            imm axis,
            imm t_shape,
            imm strides,
            imm stride_axis,
            imm mu_val,
        }:
            var t_index = get_t_index(i, j, axis, t_shape, strides)
            var diff = (
                t_ptr.unsafe_offset(t_index).unsafe_strided_load[width=w](
                    stride_axis
                )
                - mu_val
            )
            acc += (diff * diff).reduce_add()

        vectorize[nelts](t.dim(axis), vecvar)

        res[i] = acc / num_elements_axis

    elwise_transform[sqrt](res)


@always_inline
def _reduce_max[
    type: DType, simd_width: Int
](x: SIMD[type, simd_width]) -> Scalar[type]:
    return x.reduce_max()


@always_inline
def tmax(t: Tensor[dtype]) -> Scalar[dtype]:
    var starting_value = SIMD[dtype, nelts](min_finite[dtype]())
    return reduce[max_simd, _reduce_max](t, starting_value)


@always_inline
def tmax(mut res: Tensor[dtype], t: Tensor[dtype], axis: Int):
    var starting_value = SIMD[dtype, nelts](min_finite[dtype]())
    reduce[max_simd, _reduce_max](res, t, axis, starting_value)


@always_inline
def get_transpose_shape(t: TensorShape, axes: TensorShape) -> TensorShape:
    var rank = t.rank()
    var new_shape = IndexList[MAX_RANK](0)

    for i in range(rank):
        new_shape[i] = t[axes[i]]

    return TensorShape(rank=rank, shape=new_shape)


@always_inline
def transpose(t: Tensor[dtype], axes: TensorShape) -> Tensor[dtype]:
    var t_new_shape = get_transpose_shape(t.shape(), axes)
    var t_new = Tensor[dtype](t_new_shape)

    transpose(t_new, t, axes)

    return t_new^


@always_inline
def transpose[
    accumulate: Bool = False
](mut res: Tensor[dtype], t: Tensor[dtype], axes: TensorShape):
    """Create a new transposed tensor of the given tensor t."""
    var original_strides = t.strides()
    var transposed_strides = res.strides()

    var position_of_last_rank_new_shape = 0

    for i in range(axes.rank()):
        if t.rank() - 1 == axes[i]:
            position_of_last_rank_new_shape = i

    var res_ptr = res.data()
    var t_ptr = t.data()
    var t_shape = t.shape()
    var last_dim = t.dim(t.rank() - 1)
    var out_stride = transposed_strides[position_of_last_rank_new_shape]

    def p_transpose(
        i: Int,
    ) {
        imm res_ptr,
        imm t_ptr,
        imm last_dim,
        imm t_shape,
        imm original_strides,
        imm transposed_strides,
        imm axes,
        imm out_stride,
    }:
        def v_transpose[
            w: Int
        ](
            j: Int,
        ) {
            imm res_ptr,
            imm t_ptr,
            imm i,
            imm last_dim,
            imm t_shape,
            imm original_strides,
            imm transposed_strides,
            imm axes,
            imm out_stride,
        }:
            var new_index = 0
            var original_index = i * last_dim + j
            var linear_index = original_index
            for k in range(t_shape.rank()):
                var stride = original_strides[axes[k]]
                var index = linear_index // stride % t_shape[axes[k]]
                new_index += index * transposed_strides[k]

            comptime if accumulate:
                var dst_ptr = res_ptr.unsafe_offset(new_index)
                var cur = dst_ptr.unsafe_strided_load[width=w](out_stride)
                dst_ptr.unsafe_strided_store[width=w](
                    cur + t_ptr.unsafe_load[width=w](original_index),
                    out_stride,
                )
            else:
                res_ptr.unsafe_offset(new_index).unsafe_strided_store[width=w](
                    t_ptr.unsafe_load[width=w](original_index),
                    out_stride,
                )

        vectorize[nelts](last_dim, v_transpose)

    parallelize(p_transpose, t.num_elements() // last_dim)
