from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Tensor, TensorShape
from magma.utils.rand_utils import MersenneTwister


def check_float_tensor_ops[
    dt: DType
]() raises where dt.is_floating_point() and dt.is_numeric():
    comptime N = 13  # non-SIMD-multiple length
    var a = Tensor[dt](N)
    var b = Tensor[dt](N)
    for i in range(N):
        a[i] = Scalar[dt](Float64(i) - 5.5)
        b[i] = Scalar[dt](Float64((i % 4) + 1))

    var s = a + b
    var d = a - b
    var p = a * b
    var q = a / b
    var neg = -a

    var ar = a + 2.5
    var al = 2.5 + a
    var sr = a - 1.5
    var sl = 10.0 - a
    var mr = a * -1.0
    var ml = -1.0 * a
    var dr = a / 2.0
    var dl = 4.0 / b

    var tol = 1e-5 if dt == DType.float32 else 1e-12
    for i in range(N):
        var av = Float64(a[i])
        var bv = Float64(b[i])
        assert_almost_equal(Float64(s[i]), av + bv, atol=tol)
        assert_almost_equal(Float64(d[i]), av - bv, atol=tol)
        assert_almost_equal(Float64(p[i]), av * bv, atol=tol)
        assert_almost_equal(Float64(q[i]), av / bv, atol=tol)
        assert_almost_equal(Float64(neg[i]), -av, atol=tol)
        assert_almost_equal(Float64(ar[i]), av + 2.5, atol=tol)
        assert_almost_equal(Float64(al[i]), 2.5 + av, atol=tol)
        assert_almost_equal(Float64(sr[i]), av - 1.5, atol=tol)
        assert_almost_equal(Float64(sl[i]), 10.0 - av, atol=tol)
        assert_almost_equal(Float64(mr[i]), av * -1.0, atol=tol)
        assert_almost_equal(Float64(ml[i]), -1.0 * av, atol=tol)
        assert_almost_equal(Float64(dr[i]), av / 2.0, atol=tol)
        assert_almost_equal(Float64(dl[i]), 4.0 / bv, atol=tol)

    var m = a.copy()
    m += b
    m -= 1.0
    m *= 2.0
    m /= b
    for i in range(N):
        var av = Float64(a[i])
        var bv = Float64(b[i])
        assert_almost_equal(
            Float64(m[i]), ((av + bv) - 1.0) * 2.0 / bv, atol=tol
        )

    var m2 = a.copy()
    m2 += 3.0
    m2 -= b
    m2 *= b
    m2 /= 2.0
    for i in range(N):
        var av = Float64(a[i])
        var bv = Float64(b[i])
        assert_almost_equal(
            Float64(m2[i]), ((av + 3.0) - bv) * bv / 2.0, atol=tol
        )


def test_tensor_arithmetic_float32_and_float64() raises:
    check_float_tensor_ops[DType.float32]()
    check_float_tensor_ops[DType.float64]()


def test_tensor_arithmetic_int32() raises:
    comptime N = 11
    var a = Tensor[DType.int32](N)
    var b = Tensor[DType.int32](N)
    for i in range(N):
        a[i] = Int32(i * 3 - 9)
        b[i] = Int32((i % 3) + 1)

    var s = a + b
    var d = a - b
    var p = a * b
    var neg = -a
    var mr = a * 2
    var ml = 2 * a
    var sl = 10 - a
    var ar = a + 5

    for i in range(N):
        assert_equal(s[i], a[i] + b[i])
        assert_equal(d[i], a[i] - b[i])
        assert_equal(p[i], a[i] * b[i])
        assert_equal(neg[i], -a[i])
        assert_equal(mr[i], a[i] * 2)
        assert_equal(ml[i], 2 * a[i])
        assert_equal(sl[i], 10 - a[i])
        assert_equal(ar[i], a[i] + 5)

    var m = a.copy()
    m += b
    m -= 2
    m *= 3
    for i in range(N):
        assert_equal(m[i], (a[i] + b[i] - 2) * 3)


def test_graph_shorthands_and_abs() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(7), trainable=True)
        var y = g.input(TensorShape(7), trainable=True)
        var diff = g.sub(x, y)
        var shifted = g.add(diff, 1.0)
        var scaled = g.mul(2.0, shifted)
        var halved = g.div(scaled, 4.0)
        var negated = g.neg(halved)
        var out = g.add(g.abs(negated), F.abs(g, diff))
        g.out(out)
        g.compile()
        return g^

    comptime g = create_graph()
    comptime x_sym = g.inputs[0]
    comptime y_sym = g.inputs[1]
    comptime out_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    var x = Tensor[DType.float32](7)
    var y = Tensor[DType.float32](7)
    var ug = Tensor[DType.float32](7)
    # Cover diff < 0, diff == 0, diff == -1 (negated == 0), diff > 0
    var x_vals: List[Float32] = [-3.0, 0.0, -1.0, 2.0, 4.0, -0.5, 1.5]
    var y_vals: List[Float32] = [1.0, 0.0, 0.0, 2.0, 1.0, 0.5, 1.5]
    for i in range(7):
        x[i] = x_vals[i]
        y[i] = y_vals[i]
        ug[i] = Float32(i + 1)

    model.run(x, y)
    model.backward(ug)

    var out = model.tensor(out_sym)
    var dx = model.grad(x_sym)
    var dy = model.grad(y_sym)
    for i in range(7):
        var diff = Float64(x[i] - y[i])
        var neg_val = -0.5 * (diff + 1.0)
        var expected = abs(neg_val) + abs(diff)
        assert_almost_equal(Float64(out[i]), expected, atol=1e-5)

        var s_neg = 1.0 if neg_val > 0.0 else (-1.0 if neg_val < 0.0 else 0.0)
        var s_diff = 1.0 if diff > 0.0 else (-1.0 if diff < 0.0 else 0.0)
        var d_diff = (-0.5 * s_neg + s_diff) * Float64(ug[i])
        assert_almost_equal(Float64(dx[i]), d_diff, atol=1e-5)
        assert_almost_equal(Float64(dy[i]), -d_diff, atol=1e-5)


def test_mersenne_twister_standard_and_seed_300() raises:
    var mt_std = MersenneTwister(5489)
    var first = mt_std.next()
    assert_equal(first, bitcast[DType.int32](UInt32(3499211612)))

    var mt_a = MersenneTwister(300)
    var mt_b = MersenneTwister(300)
    var nonzero = 0
    var distinct = 0
    var prev = mt_a.next()
    assert_equal(prev, mt_b.next())
    if prev != 0:
        nonzero += 1
    for _ in range(15):
        var va = mt_a.next()
        var vb = mt_b.next()
        assert_equal(va, vb)
        if va != 0:
            nonzero += 1
        if va != prev:
            distinct += 1
        prev = va

    assert_true(nonzero >= 14)
    assert_true(distinct >= 14)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
