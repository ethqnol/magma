from std.math import exp
from std.sys import size_of
from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import (
    ImmTensorView,
    MutTensorView,
    OP,
    Tensor,
    TensorInput,
    TensorShape,
    accum_dtype,
    dtype_byte_width,
    nelts_of,
)
from magma.autograd.attributes import AttributeVector
from magma.autograd.ops.ops import forward_op
from magma.utils.tensorutils import fill


def scale_view[
    dt: DType
](
    dst: MutTensorView[dt, _], src: ImmTensorView[dt, _], factor: Scalar[dt]
) where dt.is_floating_point():
    for i in range(src.num_elements()):
        dst[i] = src[i] * factor


def read_sum[dt: DType](src: ImmTensorView[dt, _]) -> Float64:
    var acc: Float64 = 0.0
    for i in range(src.num_elements()):
        acc += Float64(src[i])
    return acc


def count_pack[*Ts: TensorInput](*inputs: *Ts) -> Int:
    var total = 0
    comptime for i in range(inputs.__len__()):
        total += inputs[i].num_elements()
    return total


def first_pack_dtype[*Ts: TensorInput](*inputs: *Ts) -> DType:
    comptime assert inputs.__len__() > 0
    return Ts[0].ElementDType


def test_dtype_helpers() raises:
    assert_equal(comptime (accum_dtype[DType.float16]()), DType.float32)
    assert_equal(comptime (accum_dtype[DType.bfloat16]()), DType.float32)
    assert_equal(comptime (accum_dtype[DType.float32]()), DType.float32)
    assert_equal(comptime (accum_dtype[DType.float64]()), DType.float64)
    assert_equal(comptime (accum_dtype[DType.int32]()), DType.int32)
    assert_equal(dtype_byte_width(DType.bool), 1)
    assert_equal(dtype_byte_width(DType.float16), 2)
    assert_equal(dtype_byte_width(DType.bfloat16), 2)
    assert_equal(dtype_byte_width(DType.float32), 4)
    assert_equal(dtype_byte_width(DType.float64), 8)
    assert_equal(dtype_byte_width(DType.int32), 4)
    assert_equal(dtype_byte_width(DType.int64), 8)
    assert_equal(comptime (nelts_of[DType.float32]() > 0), True)


def test_implicit_view_coercions() raises:
    var src = Tensor[DType.float32](2, 3)
    var dst = Tensor[DType.float32](2, 3)
    for i in range(6):
        src[i] = Float32(i + 1)

    # Owning Tensor -> MutTensorView and ImmTensorView implicitly
    scale_view(dst, src, Float32(2.5))
    for i in range(6):
        assert_almost_equal(dst[i], Float32(i + 1) * 2.5, atol=1e-6, rtol=1e-6)

    # MutTensorView -> ImmTensorView implicitly
    var mv = dst.mut_view()
    mv[0] = Float32(10.0)
    var total = read_sum(mv)
    assert_almost_equal(total, 10.0 + 5.0 + 7.5 + 10.0 + 12.5 + 15.0)

    # View round-trip back to owning Tensor
    var materialized = dst.view().to_tensor()
    assert_equal(materialized.shape(), TensorShape(2, 3))
    assert_almost_equal(materialized[0], Float32(10.0), atol=1e-6, rtol=1e-6)


def test_tensor_cast_across_dtypes() raises:
    var t_f32 = Tensor[DType.float32](2, 2)
    t_f32[0] = 1.5
    t_f32[1] = -2.25
    t_f32[2] = 3.0
    t_f32[3] = 0.0

    var t_f64 = t_f32.cast[DType.float64]()
    var t_bf16 = t_f32.cast[DType.bfloat16]()
    var t_f16 = t_f32.cast[DType.float16]()
    assert_almost_equal(t_f64[0], 1.5, atol=1e-12, rtol=1e-12)
    assert_almost_equal(t_f64[1], -2.25, atol=1e-12, rtol=1e-12)
    assert_almost_equal(Float32(t_bf16[0]), Float32(1.5), atol=1e-2, rtol=1e-2)
    assert_almost_equal(Float32(t_f16[1]), Float32(-2.25), atol=1e-3, rtol=1e-3)

    var t_i32 = Tensor[DType.int32](3)
    t_i32[0] = -7
    t_i32[1] = 0
    t_i32[2] = 42
    var t_i64 = t_i32.cast[DType.int64]()
    assert_equal(t_i64[0], Int64(-7))
    assert_equal(t_i64[1], Int64(0))
    assert_equal(t_i64[2], Int64(42))


def test_heterogeneous_tensor_input_pack_and_bytes() raises:
    var ids = Tensor[DType.int32](3)
    ids[0] = 10
    ids[1] = 20
    ids[2] = 30
    var x_bf16 = Tensor[DType.bfloat16](2, 2)
    var x_f64 = Tensor[DType.float64](5)

    assert_equal(count_pack(ids, x_bf16, x_f64, x_f64.view()), 17)
    assert_equal(first_pack_dtype(ids, x_f64), DType.int32)

    var nbytes = ids.num_elements() * size_of[Scalar[DType.int32]]()
    var raw = List[UInt8](length=nbytes, fill=0)
    ids.copy_bytes_to(raw.unsafe_ptr())
    var out_ptr = raw.unsafe_ptr().unsafe_bitcast[Int32]()
    assert_equal(out_ptr[unsafe_offset=0], Int32(10))
    assert_equal(out_ptr[unsafe_offset=1], Int32(20))
    assert_equal(out_ptr[unsafe_offset=2], Int32(30))


def check_float_kernels[
    dt: DType, tol: Float64
]() raises where dt.is_floating_point():
    comptime shape_a = TensorShape(2, 3)
    comptime shape_b = TensorShape(3, 2)
    comptime empty_attrs = AttributeVector()

    var a = Tensor[dt](shape_a)
    var b = Tensor[dt](shape_a)
    for i in range(6):
        a[i] = Scalar[dt](Float64(i + 1) * 0.5)
        b[i] = Scalar[dt](1.0)

    var res_add = Tensor[dt](shape_a)
    forward_op[OP.ADD, shape_a, shape_a, empty_attrs](res_add, a, b)
    for i in range(6):
        assert_almost_equal(
            Float64(res_add[i]),
            Float64(i + 1) * 0.5 + 1.0,
            atol=tol,
            rtol=tol,
        )

    var w = Tensor[dt](shape_b)
    fill(w, Scalar[dt](2.0))
    var res_dot = Tensor[dt](2, 2)
    forward_op[OP.DOT, shape_a, shape_b, empty_attrs](res_dot, a, w)
    # Row 0: (0.5 + 1.0 + 1.5) * 2 = 6.0; Row 1: (2.0 + 2.5 + 3.0) * 2 = 15.0
    assert_almost_equal(Float64(res_dot[0]), 6.0, atol=tol, rtol=tol)
    assert_almost_equal(Float64(res_dot[2]), 15.0, atol=tol, rtol=tol)

    var res_exp = Tensor[dt](shape_a)
    forward_op[OP.EXP, shape_a, empty_attrs](res_exp, a)
    assert_almost_equal(Float64(res_exp[0]), exp(0.5), atol=tol, rtol=tol)

    var res_sum = Tensor[dt](1)
    forward_op[OP.SUM, shape_a, empty_attrs](res_sum, a)
    assert_almost_equal(Float64(res_sum[0]), 10.5, atol=tol, rtol=tol)

    var res_mean = Tensor[dt](1)
    forward_op[OP.MEAN, shape_a, empty_attrs](res_mean, a)
    assert_almost_equal(Float64(res_mean[0]), 1.75, atol=tol, rtol=tol)

    var res_t = Tensor[dt](shape_b)
    forward_op[OP.TRANSPOSE, shape_a, empty_attrs](res_t, a)
    assert_almost_equal(Float64(res_t[1]), Float64(a[3]), atol=tol, rtol=tol)


def test_multi_dtype_kernels() raises:
    check_float_kernels[DType.float64, 1e-12]()
    check_float_kernels[DType.bfloat16, 2e-2]()
    check_float_kernels[DType.float16, 1e-2]()

    comptime shape_i = TensorShape(2, 3)
    comptime empty_attrs = AttributeVector()
    var x = Tensor[DType.int32](shape_i)
    var y = Tensor[DType.int32](shape_i)
    for i in range(6):
        x[i] = Int32(i + 1)
        y[i] = Int32(10)

    var z = Tensor[DType.int32](shape_i)
    forward_op[OP.ADD, shape_i, shape_i, empty_attrs](z, x, y)
    assert_equal(z[0], Int32(11))
    assert_equal(z[5], Int32(16))

    var s = Tensor[DType.int32](1)
    forward_op[OP.SUM, shape_i, empty_attrs](s, x)
    assert_equal(s[0], Int32(21))

    var r = Tensor[DType.int32](6)
    forward_op[OP.RESHAPE, shape_i, empty_attrs](r, x)
    assert_equal(r[4], Int32(5))

    var tr = Tensor[DType.int32](3, 2)
    forward_op[OP.TRANSPOSE, shape_i, empty_attrs](tr, x)
    assert_equal(tr[1], Int32(4))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
