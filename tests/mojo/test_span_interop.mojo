from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
from magma import Graph, OP, Tensor, TensorShape


def _check_from_columns_dtype[dt: DType]() raises:
    comptime N = 135
    comptime F = 5
    var cols_storage = List[List[Scalar[dt]]]()
    for c in range(F):
        var col = List[Scalar[dt]](capacity=N)
        for r in range(N):
            col.append(Scalar[dt](r * F + c))
        cols_storage.append(col^)

    var spans = List[Span[Scalar[dt], origin_of(cols_storage)]]()
    for c in range(F):
        spans.append(
            Span(
                unsafe_ptr=cols_storage[c]
                .unsafe_ptr()
                .unsafe_origin_cast[origin_of(cols_storage)](),
                length=N,
            )
        )

    var mat = Tensor[dt].from_columns(spans)
    assert_equal(mat.rank(), 2)
    assert_equal(mat.dim(0), N)
    assert_equal(mat.dim(1), F)
    for r in range(N):
        for c in range(F):
            assert_equal(mat[r * F + c], Scalar[dt](r * F + c))

    var col2 = mat.column(2)
    assert_equal(col2.rank(), 1)
    assert_equal(col2.dim(0), N)
    for r in range(N):
        assert_equal(col2[r], Scalar[dt](r * F + 2))

    # Single-column fast path
    var single = List[Span[Scalar[dt], origin_of(cols_storage)]]()
    single.append(
        Span(
            unsafe_ptr=cols_storage[3]
            .unsafe_ptr()
            .unsafe_origin_cast[origin_of(cols_storage)](),
            length=N,
        )
    )
    var mat1 = Tensor[dt].from_columns(single)
    assert_equal(mat1.dim(0), N)
    assert_equal(mat1.dim(1), 1)
    for r in range(N):
        assert_equal(mat1[r], Scalar[dt](r * F + 3))


def test_tensor_as_span_and_as_mut_span_zero_copy() raises:
    var t = Tensor[DType.float32](2, 3)
    for i in range(6):
        t[i] = Float32(i + 1)

    var ro = t.as_span()
    assert_equal(len(ro), 6)
    for i in range(6):
        assert_almost_equal(Float64(ro[i]), Float64(i + 1), atol=1e-6)

    var rw = t.as_mut_span()
    rw[0] = Float32(42.0)
    rw[5] = Float32(-7.5)
    assert_almost_equal(Float64(t[0]), 42.0, atol=1e-6)
    assert_almost_equal(Float64(t[5]), -7.5, atol=1e-6)


def test_tensor_view_as_span_from_model() raises:
    def build() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 3))
        var y = g.op(OP.ADD, x, 2.0)
        g.out(y)
        return g^

    comptime g = build()
    comptime y_sym = g.outputs[0]
    var m = nn.Model[g](inference_only=True, allocate_grads=False)
    var x = Tensor[DType.float32](2, 3)
    for i in range(6):
        x[i] = Float32(i)
    m.run(x)

    var out_span = m.tensor(y_sym).as_span()
    assert_equal(len(out_span), 6)
    for i in range(6):
        assert_almost_equal(Float64(out_span[i]), Float64(i + 2), atol=1e-6)


def test_from_span_1d_shaped_empty_and_errors() raises:
    var buf = List[Float32]()
    for i in range(12):
        buf.append(Float32(i) * 0.5)

    var t1 = Tensor[DType.float32].from_span(Span(buf))
    assert_equal(t1.rank(), 1)
    assert_equal(t1.dim(0), 12)
    for i in range(12):
        assert_almost_equal(Float64(t1[i]), Float64(i) * 0.5, atol=1e-6)

    var t2 = Tensor[DType.float32].from_span(Span(buf), TensorShape(2, 2, 3))
    assert_equal(t2.rank(), 3)
    assert_equal(t2.dim(0), 2)
    assert_equal(t2.dim(1), 2)
    assert_equal(t2.dim(2), 3)
    for i in range(12):
        assert_almost_equal(Float64(t2[i]), Float64(i) * 0.5, atol=1e-6)

    var empty_buf = List[Float32]()
    var te = Tensor[DType.float32].from_span(Span(empty_buf))
    assert_equal(te.num_elements(), 0)

    var raised = False
    try:
        _ = Tensor[DType.float32].from_span(Span(buf), TensorShape(3, 5))
    except:
        raised = True
    assert_true(raised)


def test_from_columns_and_column_roundtrip_multi_dtype() raises:
    _check_from_columns_dtype[DType.float32]()
    _check_from_columns_dtype[DType.float64]()
    _check_from_columns_dtype[DType.int32]()
    _check_from_columns_dtype[DType.int64]()
    _check_from_columns_dtype[DType.bfloat16]()

    var a: List[Float32] = [1.0, 2.0, 3.0]
    var b: List[Float32] = [4.0, 5.0]
    var empty_cols = List[Span[Float32, origin_of(a)]]()
    var empty_err = False
    try:
        _ = Tensor[DType.float32].from_columns(empty_cols)
    except:
        empty_err = True
    assert_true(empty_err)

    var bad_cols = List[Span[Float32, origin_of(a)]]()
    bad_cols.append(
        Span(
            unsafe_ptr=a.unsafe_ptr().unsafe_origin_cast[origin_of(a)](),
            length=len(a),
        )
    )
    bad_cols.append(
        Span(
            unsafe_ptr=b.unsafe_ptr().unsafe_origin_cast[origin_of(a)](),
            length=len(b),
        )
    )
    var mismatch_err = False
    try:
        _ = Tensor[DType.float32].from_columns(bad_cols)
    except:
        mismatch_err = True
    assert_true(mismatch_err)

    var empty_a = List[Float32]()
    var empty_c = List[Span[Float32, origin_of(empty_a)]]()
    empty_c.append(
        Span(
            unsafe_ptr=empty_a.unsafe_ptr().unsafe_origin_cast[
                origin_of(empty_a)
            ](),
            length=0,
        )
    )
    empty_c.append(
        Span(
            unsafe_ptr=empty_a.unsafe_ptr().unsafe_origin_cast[
                origin_of(empty_a)
            ](),
            length=0,
        )
    )
    var t_empty = Tensor[DType.float32].from_columns(empty_c)
    assert_equal(t_empty.dim(0), 0)
    assert_equal(t_empty.dim(1), 2)

    var t1d = Tensor[DType.float32](4)
    var non2d_err = False
    try:
        _ = t1d.column(0)
    except:
        non2d_err = True
    assert_true(non2d_err)

    var t2d = Tensor[DType.float32](2, 3)
    var oob_err = False
    try:
        _ = t2d.column(3)
    except:
        oob_err = True
    assert_true(oob_err)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
