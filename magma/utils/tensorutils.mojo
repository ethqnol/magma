from std.algorithm.functional import vectorize
from std.math import max, min, sqrt
from std.memory import unsafe_memcpy, unsafe_stack_allocation
from std.utils.index import IndexList
from std.utils.numerics import min_finite
from max.algorithm import parallelize

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    Tensor,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.nn.tensor import MAX_RANK
from magma.utils.math_util import add, div, max_simd, mul, sub


@always_inline
def fill[dt: DType, //](t: MutTensorView[dt, _], val: Scalar[dt]):
    """Fill all elements of `t` with scalar `val`."""
    var t_ptr = t.data()

    def fill_vec[w: Int](idx: Int) {imm t_ptr, imm val}:
        t_ptr.unsafe_store(idx, SIMD[dt, w](val))

    vectorize[nelts_of[dt]()](t.num_elements(), fill_vec)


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
    dt: DType,
    //,
    func: def[dtype: DType, width: SIMDLength, //](
        x: SIMD[dtype, width]
    ) thin -> SIMD[dtype, width] where dtype.is_floating_point(),
](
    res: MutTensorView[dt, _], t: ImmTensorView[dt, _]
) where dt.is_floating_point():
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t_ptr}:
        res_ptr.unsafe_store(idx, func(t_ptr.unsafe_load[width=w](idx)))

    vectorize[nelts_of[dt]()](t.num_elements(), vecmath)


def elwise_transform[
    dt: DType,
    //,
    func: def[dtype: DType, width: SIMDLength, //](
        x: SIMD[dtype, width]
    ) thin -> SIMD[dtype, width] where dtype.is_floating_point(),
](t: MutTensorView[dt, _]) where dt.is_floating_point():
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm t_ptr}:
        t_ptr.unsafe_store(idx, func(t_ptr.unsafe_load[width=w](idx)))

    vectorize[nelts_of[dt]()](t.num_elements(), vecmath)


# ----- Element-wise binary operations -----
@always_inline
def elwise_pow[
    dt: DType, //
](res: MutTensorView[dt, _], t: ImmTensorView[dt, _], x: Int):
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecpow[w: Int](idx: Int) {imm res_ptr, imm t_ptr, imm x}:
        res_ptr.unsafe_store(idx, t_ptr.unsafe_load[width=w](idx) ** x)

    vectorize[nelts_of[dt]()](t.num_elements(), vecpow)


@always_inline
def elwise_op[
    dt: DType,
    //,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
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
    dt: DType,
    //,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
    """Element-wise operation on two tensors of equal shape."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()
    var t2_ptr = t2.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr}:
        res_ptr.unsafe_store(
            idx,
            func[dt, w](
                t1_ptr.unsafe_load[width=w](idx),
                t2_ptr.unsafe_load[width=w](idx),
            ),
        )

    vectorize[nelts_of[dt]()](t1.num_elements(), vecmath)


@always_inline
def elwise_op[
    dt: DType,
    //,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _], a: Scalar[dt]):
    """Element-wise operation on a tensor and a scalar."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dt, w](t1_ptr.unsafe_load[width=w](idx), a)
        )

    vectorize[nelts_of[dt]()](t1.num_elements(), vecmath)


@always_inline
def elwise_op[
    dt: DType,
    //,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](res: MutTensorView[dt, _], a: Scalar[dt], t1: ImmTensorView[dt, _]):
    """Element-wise operation on a scalar and a tensor."""
    var res_ptr = res.data()
    var t1_ptr = t1.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t1_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dt, w](a, t1_ptr.unsafe_load[width=w](idx))
        )

    vectorize[nelts_of[dt]()](t1.num_elements(), vecmath)


def broadcast_elwise_op[
    dt: DType,
    //,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    res_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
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
            func[dt, w](
                t1_ptr.unsafe_load[width=w](index1),
                t2_ptr.unsafe_load[width=w](index2),
            ),
        )

    vectorize[1](res.num_elements(), vec_op)


@always_inline
def accumulate_op[
    dt: DType,
    //,
    res_shape: TensorShape,
    t1_shape: TensorShape,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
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
            func[dt, w](
                res_ptr.unsafe_load[width=w](i),
                t1_ptr.unsafe_load[width=w](index1),
            ),
        )

    vectorize[1](res.num_elements(), vec_op)


@always_inline
def accumulate_op[
    dt: DType,
    //,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](res: MutTensorView[dt, _], t: ImmTensorView[dt, _]):
    var res_ptr = res.data()
    var t_ptr = t.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm t_ptr}:
        res_ptr.unsafe_store(
            idx,
            func[dt, w](
                res_ptr.unsafe_load[width=w](idx),
                t_ptr.unsafe_load[width=w](idx),
            ),
        )

    vectorize[nelts_of[dt]()](t.num_elements(), vecmath)


@always_inline
def accumulate_op[
    dt: DType,
    //,
    func: def[dtype: DType, nelts: Int](
        x: SIMD[dtype, nelts], y: SIMD[dtype, nelts]
    ) thin -> SIMD[dtype, nelts],
](res: MutTensorView[dt, _], a: Scalar[dt]):
    var res_ptr = res.data()

    def vecmath[w: Int](idx: Int) {imm res_ptr, imm a}:
        res_ptr.unsafe_store(
            idx, func[dt, w](res_ptr.unsafe_load[width=w](idx), a)
        )

    vectorize[nelts_of[dt]()](res.num_elements(), vecmath)


@always_inline
def accumulate_grad[
    dt: DType, //
](grad: MutTensorView[dt, _], res_grad: ImmTensorView[dt, _]):
    accumulate_op[add](grad, res_grad)


@always_inline
def accumulate_grad[
    dt: DType, //, grad_shape: TensorShape, res_grad_shape: TensorShape
](grad: MutTensorView[dt, _], res_grad: ImmTensorView[dt, _]):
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
def transpose_2D[
    dt: DType, //, t_shape: TensorShape
](t: ImmTensorView[dt, _]) -> Tensor[dt]:
    var t_new = Tensor[dt](t_shape[1], t_shape[0])

    comptime stride = t_shape[0]
    var res_ptr = t_new.data()
    var t_ptr = t.data()
    var cols = t.dim(1)

    def proc_row(i: Int) {imm res_ptr, imm t_ptr, imm cols}:
        def proc_column[w: Int](j: Int) {imm res_ptr, imm t_ptr, imm i}:
            res_ptr.unsafe_offset(j * t_shape[0] + i).unsafe_strided_store[
                width=w
            ](t_ptr.unsafe_load[width=w](i * t_shape[1] + j), stride)

        vectorize[nelts_of[dt]()](cols, proc_column)

    comptime if (
        t_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and t_shape[0] >= 2
    ):
        parallelize(proc_row, t_shape[0])
    else:
        for i in range(t_shape[0]):
            proc_row(i)

    return t_new^


@always_inline
def transpose_2D[
    t_shape: TensorShape, dt: DType = DType.float32
](t: ImmPointer[Scalar[dt], _]) -> List[Scalar[dt]]:
    var t_new = List[Scalar[dt]](
        length=t_shape[1] * t_shape[0], fill=Scalar[dt](0)
    )

    comptime stride = t_shape[0]
    var res_ptr = t_new.unsafe_ptr()

    def proc_row(i: Int) {imm res_ptr, imm t}:
        def proc_column[w: Int](j: Int) {imm res_ptr, imm t, imm i}:
            res_ptr.unsafe_offset(j * t_shape[0] + i).unsafe_strided_store[
                width=w
            ](t.unsafe_load[width=w](i * t_shape[1] + j), stride)

        vectorize[nelts_of[dt]()](t_shape[1], proc_column)

    comptime if (
        t_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and t_shape[0] >= 2
    ):
        parallelize(proc_row, t_shape[0])
    else:
        for i in range(t_shape[0]):
            proc_row(i)

    return t_new^


# ----- Reduction functions -----
@always_inline
def reduce[
    dt: DType,
    //,
    acc_dt: DType,
    op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width], y: SIMD[type, simd_width]
    ) thin -> SIMD[type, simd_width],
    reduce_op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width]
    ) thin -> Scalar[type],
](t: ImmTensorView[dt, _], starting_value: Scalar[acc_dt]) -> Scalar[acc_dt]:
    comptime width = nelts_of[dt]()
    var m = SIMD[acc_dt, width](starting_value)
    var t_ptr = t.data()

    def vecreduce[_nelts: Int](idx: Int) {mut m, imm t_ptr}:
        comptime if _nelts == 1:
            m[0] = op[acc_dt, 1](
                m[0], t_ptr.unsafe_load[width=1](idx).cast[acc_dt]()
            )[0]
        else:
            m = op[acc_dt, width](
                m, t_ptr.unsafe_load[width=width](idx).cast[acc_dt]()
            )

    vectorize[width](t.num_elements(), vecreduce)
    return reduce_op[acc_dt, width](m)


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
    dt: DType,
    //,
    acc_dt: DType,
    op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width], y: SIMD[type, simd_width]
    ) thin -> SIMD[type, simd_width],
    reduce_op: def[type: DType, simd_width: Int](
        x: SIMD[type, simd_width]
    ) thin -> Scalar[type],
](
    res: MutTensorView[dt, _],
    t: ImmTensorView[dt, _],
    axis: Int,
    starting_value: Scalar[acc_dt],
    scale: Scalar[acc_dt] = Scalar[acc_dt](1),
):
    comptime width = nelts_of[dt]()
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
        imm scale,
        imm stride_axis,
        imm axis_len,
    }:
        var m = SIMD[acc_dt, width](starting_value)

        var index_base = (i % stride_axis) + (i // stride_axis) * (
            stride_axis * axis_len
        )

        def axisreduce[
            _nelts: Int
        ](j: Int) {mut m, imm t_ptr, imm index_base, imm stride_axis}:
            var index = index_base + j * stride_axis
            comptime if _nelts == 1:
                m[0] = op[acc_dt, 1](
                    m[0],
                    t_ptr.unsafe_offset(index)
                    .unsafe_strided_load[width=1](stride_axis)
                    .cast[acc_dt]()[0],
                )[0]
            else:
                m = op[acc_dt, width](
                    m,
                    t_ptr.unsafe_offset(index)
                    .unsafe_strided_load[width=width](stride_axis)
                    .cast[acc_dt](),
                )

        vectorize[width](axis_len, axisreduce)

        res_ptr[unsafe_offset=i] = (reduce_op[acc_dt, width](m) * scale).cast[
            dt
        ]()

    var n_reduce = t.num_elements() // axis_len
    if t.num_elements() >= PARALLEL_ELEM_THRESHOLD and n_reduce >= 2:
        parallelize(parallel_reduce, n_reduce)
    else:
        for i in range(n_reduce):
            parallel_reduce(i)


@always_inline
def _reduce_sum[
    type: DType, simd_width: Int
](x: SIMD[type, simd_width]) -> Scalar[type]:
    return x.reduce_add()


@always_inline
def tsum[dt: DType, //](t: ImmTensorView[dt, _]) -> Scalar[dt]:
    comptime acc_dt = accum_dtype[dt]()
    return reduce[acc_dt, add, _reduce_sum](t, Scalar[acc_dt](0)).cast[dt]()


@always_inline
def tmean[
    dt: DType, //
](t: ImmTensorView[dt, _]) -> Scalar[dt] where dt.is_floating_point():
    comptime acc_dt = accum_dtype[dt]()
    var total = reduce[acc_dt, add, _reduce_sum](t, Scalar[acc_dt](0))
    return (total / Scalar[acc_dt](t.num_elements())).cast[dt]()


@always_inline
def tstd[
    dt: DType, //
](t: ImmTensorView[dt, _]) -> Scalar[dt] where dt.is_floating_point():
    comptime acc_dt = accum_dtype[dt]()
    var mu = tmean(t).cast[acc_dt]()
    var variance = Scalar[acc_dt](0)
    var t_ptr = t.data()

    def vecvar[w: Int](idx: Int) {mut variance, imm t_ptr, imm mu}:
        var diff = t_ptr.unsafe_load[width=w](idx).cast[acc_dt]() - mu
        variance += (diff * diff).reduce_add()

    vectorize[nelts_of[dt]()](t.num_elements(), vecvar)

    return sqrt(variance / Scalar[acc_dt](t.num_elements())).cast[dt]()


@always_inline
def tsum[
    dt: DType, //
](res: MutTensorView[dt, _], t: ImmTensorView[dt, _], axis: Int):
    comptime acc_dt = accum_dtype[dt]()
    reduce[acc_dt, add, _reduce_sum](res, t, axis, Scalar[acc_dt](0))


@always_inline
def tmean[
    dt: DType, //
](
    res: MutTensorView[dt, _], t: ImmTensorView[dt, _], axis: Int
) where dt.is_floating_point():
    comptime acc_dt = accum_dtype[dt]()
    var inv_len = Scalar[acc_dt](1) / Scalar[acc_dt](t.dim(axis))
    reduce[acc_dt, add, _reduce_sum](
        res, t, axis, Scalar[acc_dt](0), scale=inv_len
    )


@always_inline
def tstd[
    dt: DType, //
](
    res: MutTensorView[dt, _], t: ImmTensorView[dt, _], axis: Int
) where dt.is_floating_point():
    comptime acc_dt = accum_dtype[dt]()
    var mu = Tensor[dt](get_reduce_shape(t.shape(), axis))
    tmean(mu, t, axis)

    var num_elements_axis = Scalar[acc_dt](t.dim(axis))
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
        var mu_val = mu[mu_index].cast[acc_dt]()
        var acc = Scalar[acc_dt](0)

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
                t_ptr.unsafe_offset(t_index)
                .unsafe_strided_load[width=w](stride_axis)
                .cast[acc_dt]()
                - mu_val
            )
            acc += (diff * diff).reduce_add()

        vectorize[nelts_of[dt]()](t.dim(axis), vecvar)

        res[i] = (acc / num_elements_axis).cast[dt]()

    elwise_transform[sqrt](res)


@always_inline
def _reduce_max[
    type: DType, simd_width: Int
](x: SIMD[type, simd_width]) -> Scalar[type]:
    return x.reduce_max()


@always_inline
def tmax[dt: DType, //](t: ImmTensorView[dt, _]) -> Scalar[dt]:
    return reduce[dt, max_simd, _reduce_max](t, min_finite[dt]())


@always_inline
def tmax[
    dt: DType, //
](res: MutTensorView[dt, _], t: ImmTensorView[dt, _], axis: Int):
    reduce[dt, max_simd, _reduce_max](res, t, axis, min_finite[dt]())


@always_inline
def get_transpose_shape(t: TensorShape, axes: TensorShape) -> TensorShape:
    var rank = t.rank()
    var new_shape = IndexList[MAX_RANK](0)

    for i in range(rank):
        new_shape[i] = t[axes[i]]

    return TensorShape(rank=rank, shape=new_shape)


@always_inline
def transpose[
    dt: DType, //
](t: ImmTensorView[dt, _], axes: TensorShape) -> Tensor[dt]:
    var t_new_shape = get_transpose_shape(t.shape(), axes)
    var t_new = Tensor[dt](t_new_shape)

    transpose(t_new, t, axes)

    return t_new^


@always_inline
def transpose[
    dt: DType, //, accumulate: Bool = False
](res: MutTensorView[dt, _], t: ImmTensorView[dt, _], axes: TensorShape):
    """Create a new transposed tensor of the given tensor t."""
    var res_ptr = res.data()
    var t_ptr = t.data()
    var t_shape = t.shape()
    var rank = t_shape.rank()
    var n_elems = t_shape.num_elements()

    if n_elems == 0:
        return

    # Fast path 1: 4D head permute `(B, A, C, D) <-> (B, C, A, D)`.
    if (
        rank == 4
        and axes.rank() == 4
        and axes[0] == 0
        and axes[1] == 2
        and axes[2] == 1
        and axes[3] == 3
    ):
        var a_dim = t_shape[1]
        var c_dim = t_shape[2]
        var d_dim = t_shape[3]
        var ac = a_dim * c_dim
        var total_slices = t_shape[0] * ac

        def perm_slice(
            s: Int,
        ) {imm res_ptr, imm t_ptr, imm a_dim, imm c_dim, imm d_dim, imm ac}:
            var b = s // ac
            var rem = s % ac
            var a = rem // c_dim
            var c = rem % c_dim
            var src_off = s * d_dim
            var dst_off = ((b * c_dim + c) * a_dim + a) * d_dim

            comptime if accumulate:
                var dp = res_ptr.unsafe_offset(dst_off)
                var sp = t_ptr.unsafe_offset(src_off)

                def acc_vec[w: Int](d: Int) {imm dp, imm sp}:
                    dp.unsafe_store(
                        d,
                        dp.unsafe_load[width=w](d) + sp.unsafe_load[width=w](d),
                    )

                vectorize[nelts_of[dt]()](d_dim, acc_vec)
            else:
                unsafe_memcpy(
                    dest=res_ptr.unsafe_offset(dst_off),
                    src=t_ptr.unsafe_offset(src_off),
                    count=d_dim,
                )

        if n_elems >= PARALLEL_ELEM_THRESHOLD and total_slices >= 2:
            parallelize(perm_slice, total_slices)
        else:
            for s in range(total_slices):
                perm_slice(s)
        return

    # Fast path 2: cache-tiled last-two-axes transpose `(..., M, N) -> (..., N, M)`.
    var is_last2 = rank >= 2 and axes.rank() == rank
    if is_last2:
        for i in range(rank - 2):
            if axes[i] != i:
                is_last2 = False
                break
        if (
            is_last2
            and axes[rank - 2] == rank - 1
            and axes[rank - 1] == rank - 2
        ):
            var m_dim = t_shape[rank - 2]
            var n_dim = t_shape[rank - 1]
            var mn = m_dim * n_dim
            var b_total = n_elems // mn
            comptime TILE = 16
            var num_m_tiles = (m_dim + TILE - 1) // TILE
            var num_n_tiles = (n_dim + TILE - 1) // TILE
            var total_tasks = b_total * num_m_tiles

            def tiled_last2(
                tid: Int,
            ) {
                imm res_ptr,
                imm t_ptr,
                imm m_dim,
                imm n_dim,
                imm mn,
                imm num_m_tiles,
                imm num_n_tiles,
            }:
                var b = tid // num_m_tiles
                var mt = tid % num_m_tiles
                var r0 = mt * TILE
                var r_len = min(TILE, m_dim - r0)
                var base = b * mn
                var tile = unsafe_stack_allocation[TILE * TILE, Scalar[dt]]()

                for nt in range(num_n_tiles):
                    var c0 = nt * TILE
                    var c_len = min(TILE, n_dim - c0)
                    for r in range(r_len):
                        var src_row = base + (r0 + r) * n_dim + c0
                        for c in range(c_len):
                            tile.unsafe_store(
                                c * TILE + r, t_ptr[unsafe_offset=src_row + c]
                            )
                    for c in range(c_len):
                        var dst_row = base + (c0 + c) * m_dim + r0
                        var dp = res_ptr.unsafe_offset(dst_row)
                        var tp = tile.unsafe_offset(c * TILE)

                        comptime if accumulate:

                            def store_acc[w: Int](r: Int) {imm dp, imm tp}:
                                dp.unsafe_store(
                                    r,
                                    dp.unsafe_load[width=w](r)
                                    + tp.unsafe_load[width=w](r),
                                )

                            vectorize[nelts_of[dt]()](r_len, store_acc)
                        else:
                            unsafe_memcpy(dest=dp, src=tp, count=r_len)

            if n_elems >= PARALLEL_ELEM_THRESHOLD and total_tasks >= 2:
                parallelize(tiled_last2, total_tasks)
            else:
                for tid in range(total_tasks):
                    tiled_last2(tid)
            return

    var original_strides = t.strides()
    var transposed_strides = res.strides()

    var position_of_last_rank_new_shape = 0

    for i in range(axes.rank()):
        if t.rank() - 1 == axes[i]:
            position_of_last_rank_new_shape = i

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

        vectorize[nelts_of[dt]()](last_dim, v_transpose)

    var n_outer = t_shape.num_elements() // last_dim
    if t_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD and n_outer >= 2:
        parallelize(p_transpose, n_outer)
    else:
        for i in range(n_outer):
            p_transpose(i)
