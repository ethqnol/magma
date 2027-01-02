from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.utils.rand_utils import MersenneTwister
from magma.utils.tensorutils import transpose


def test_dot_transpose_b_explicit_and_unaligned() raises:
    # Unaligned M=7, K=11, N=19 exercises packed microkernel + remainder tiles.
    def create_graph(use_tb: Bool) -> Graph:
        var g = Graph()
        var a = g.input(TensorShape(7, 11), trainable=True)
        var b = g.input(TensorShape(19, 11), trainable=True)
        var bias = g.input(TensorShape(19), trainable=True)
        var out: Symbol
        if use_tb:
            out = g.op(
                OP.DOT_ADD,
                a,
                b,
                bias,
                attributes=AttributeVector(Attribute("transpose_b", 1)),
            )
        else:
            var bt = g.op(
                OP.TRANSPOSE,
                b,
                attributes=AttributeVector(
                    Attribute("axes", TensorShape(1, 0))
                ),
            )
            out = g.op(OP.DOT_ADD, a, bt, bias)
        g.out(out)
        return g^

    comptime g_tb = create_graph(True)
    comptime g_ref = create_graph(False)

    var m_tb = nn.Model[g_tb](inference_only=True)
    var m_ref = nn.Model[g_ref](inference_only=True)

    var prng = MersenneTwister(123)
    var a = Tensor[DType.float32](7, 11)
    var b_nk = Tensor[DType.float32](19, 11)
    var bias = Tensor[DType.float32](19)
    var ug = Tensor[DType.float32](7, 19)
    for i in range(7 * 11):
        a[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for n in range(19):
        for k in range(11):
            b_nk[n * 11 + k] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for n in range(19):
        bias[n] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(7 * 19):
        ug[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5

    m_tb.run(a, b_nk, bias)
    m_tb.backward(ug)
    m_ref.run(a, b_nk, bias)
    m_ref.backward(ug)

    comptime out_tb = g_tb.outputs[0]
    comptime out_ref = g_ref.outputs[0]
    comptime a_tb = g_tb.inputs[0]
    comptime b_tb = g_tb.inputs[1]
    comptime bias_tb = g_tb.inputs[2]
    comptime a_ref = g_ref.inputs[0]
    comptime b_ref = g_ref.inputs[1]
    comptime bias_ref = g_ref.inputs[2]
    for i in range(7 * 19):
        assert_almost_equal(
            Float64(m_tb.tensor(out_tb)[i]),
            Float64(m_ref.tensor(out_ref)[i]),
            atol=1e-5,
        )
    for i in range(7 * 11):
        assert_almost_equal(
            Float64(m_tb.grad(a_tb)[i]),
            Float64(m_ref.grad(a_ref)[i]),
            atol=1e-4,
        )
    for i in range(19 * 11):
        assert_almost_equal(
            Float64(m_tb.grad(b_tb)[i]),
            Float64(m_ref.grad(b_ref)[i]),
            atol=1e-4,
        )
    for i in range(19):
        assert_almost_equal(
            Float64(m_tb.grad(bias_tb)[i]),
            Float64(m_ref.grad(bias_ref)[i]),
            atol=1e-5,
        )


def test_transpose_dot_fusion_2d_and_4d() raises:
    def build_2d(compile_it: Bool) -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(5, 13), trainable=True)
        var w = g.input(TensorShape(17, 13), trainable=True)
        var wt = g.op(OP.TRANSPOSE, w)
        var y = g.op(OP.DOT, x, wt)
        g.out(y)
        if compile_it:
            g.compile()
        return g^

    comptime g2_raw = build_2d(False)
    comptime g2_cmp = build_2d(True)
    comptime g2_tb = g2_cmp.nodes[0].attributes["transpose_b"].value().to_int()
    comptime out_cmp = g2_cmp.outputs[0]
    comptime out_raw = g2_raw.outputs[0]
    comptime x_cmp = g2_cmp.inputs[0]
    comptime x_raw = g2_raw.inputs[0]
    comptime w_cmp = g2_cmp.inputs[1]
    comptime w_raw = g2_raw.inputs[1]
    assert_equal(g2_cmp.compile_stats.fused_ops, 1)
    assert_equal(comptime (len(g2_cmp.nodes)), 1)
    assert_true(g2_tb == 1)

    var m_raw = nn.Model[g2_raw](inference_only=True)
    var m_cmp = nn.Model[g2_cmp](inference_only=True)
    var prng = MersenneTwister(77)
    var x = Tensor[DType.float32](5, 13)
    var w = Tensor[DType.float32](17, 13)
    var ug = Tensor[DType.float32](5, 17)
    for i in range(5 * 13):
        x[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(17 * 13):
        w[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(5 * 17):
        ug[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5

    m_raw.run(x, w)
    m_raw.backward(ug)
    m_cmp.run(x, w)
    m_cmp.backward(ug)

    for i in range(5 * 17):
        assert_almost_equal(
            Float64(m_cmp.tensor(out_cmp)[i]),
            Float64(m_raw.tensor(out_raw)[i]),
            atol=1e-5,
        )
    for i in range(5 * 13):
        assert_almost_equal(
            Float64(m_cmp.grad(x_cmp)[i]),
            Float64(m_raw.grad(x_raw)[i]),
            atol=1e-5,
        )
    for i in range(17 * 13):
        assert_almost_equal(
            Float64(m_cmp.grad(w_cmp)[i]),
            Float64(m_raw.grad(w_raw)[i]),
            atol=1e-5,
        )


def test_tiled_and_4d_head_permute_transpose() raises:
    # Unaligned 2D tiled transpose (17 x 19) forward + accumulate backward.
    var src2 = Tensor[DType.float32](17, 19)
    var dst2 = Tensor[DType.float32](19, 17)
    var acc2 = Tensor[DType.float32](19, 17)
    for r in range(17):
        for c in range(19):
            src2[r * 19 + c] = Float32(r * 100 + c)
            acc2[c * 17 + r] = Float32(1.5)
    transpose[accumulate=False](dst2.mut_view(), src2.view(), TensorShape(1, 0))
    transpose[accumulate=True](acc2.mut_view(), src2.view(), TensorShape(1, 0))
    for r in range(17):
        for c in range(19):
            var expected = Float64(r * 100 + c)
            assert_almost_equal(Float64(dst2[c * 17 + r]), expected, atol=1e-5)
            assert_almost_equal(
                Float64(acc2[c * 17 + r]), expected + 1.5, atol=1e-5
            )

    # Unaligned 4D head permute `(2, 7, 3, 13) -> (2, 3, 7, 13)`.
    var src4 = Tensor[DType.float32](2, 7, 3, 13)
    var dst4 = Tensor[DType.float32](2, 3, 7, 13)
    var acc4 = Tensor[DType.float32](2, 3, 7, 13)
    for b in range(2):
        for a in range(7):
            for c in range(3):
                for d in range(13):
                    var val = Float32(((b * 7 + a) * 3 + c) * 13 + d)
                    src4[((b * 7 + a) * 3 + c) * 13 + d] = val
                    acc4[((b * 3 + c) * 7 + a) * 13 + d] = Float32(-2.0)
    var axes4 = TensorShape(0, 2, 1, 3)
    transpose[accumulate=False](dst4.mut_view(), src4.view(), axes4)
    transpose[accumulate=True](acc4.mut_view(), src4.view(), axes4)
    for b in range(2):
        for a in range(7):
            for c in range(3):
                for d in range(13):
                    var expected = Float64(((b * 7 + a) * 3 + c) * 13 + d)
                    var out_idx = ((b * 3 + c) * 7 + a) * 13 + d
                    assert_almost_equal(
                        Float64(dst4[out_idx]), expected, atol=1e-5
                    )
                    assert_almost_equal(
                        Float64(acc4[out_idx]), expected - 2.0, atol=1e-5
                    )


def test_zero_copy_reshape_flatten_aliasing() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 3, 4), trainable=True)
        var h = g.mul(x, 2.0)
        var r = g.op(
            OP.RESHAPE,
            h,
            attributes=AttributeVector(Attribute("shape", TensorShape(6, 4))),
        )
        var f = g.op(OP.FLATTEN, r)
        # Fanout using both reshaped view and flattened view.
        var s1 = g.op(
            OP.RESHAPE,
            f,
            attributes=AttributeVector(Attribute("shape", TensorShape(6, 4))),
        )
        var out = g.add(r, s1)
        g.out(out)
        g.compile()
        return g^

    comptime g = create_graph()
    comptime x_sym = g.inputs[0]
    comptime h_sym = g.nodes[0].outputs[0]
    comptime r_sym = g.nodes[1].outputs[0]
    comptime f_sym = g.nodes[2].outputs[0]
    comptime out_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    var x = Tensor[DType.float32](2, 3, 4)
    var ug = Tensor[DType.float32](6, 4)
    for i in range(24):
        x[i] = Float32(i + 1)
        ug[i] = Float32(i % 5) - 2.0

    model.run(x)
    model.backward(ug)

    var h_v = model.tensor(h_sym)
    var r_v = model.tensor(r_sym)
    var f_v = model.tensor(f_sym)
    assert_equal(r_v.shape(), TensorShape(6, 4))
    assert_equal(f_v.shape(), TensorShape(24))
    assert_true(r_v.data() == h_v.data())
    assert_true(f_v.data() == h_v.data())

    for i in range(24):
        assert_almost_equal(
            Float64(model.tensor(out_sym)[i]),
            Float64(x[i]) * 4.0,
            atol=1e-5,
        )
        assert_almost_equal(
            Float64(model.grad(x_sym)[i]),
            Float64(ug[i]) * 4.0,
            atol=1e-5,
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
