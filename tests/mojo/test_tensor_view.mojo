from std.sys import size_of
from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import (
    ImmTensorView,
    MutTensorView,
    Tensor,
    TensorInput,
    TensorShape,
    accum_dtype,
    dtype_byte_width,
    nelts_of,
)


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
