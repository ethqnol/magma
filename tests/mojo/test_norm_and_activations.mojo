from std.math import erf, exp, isnan, sqrt, tanh
from std.testing import TestSuite, assert_almost_equal, assert_true
from std.utils.numerics import isinf

from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.params import Param
import magma.nn.functional as F
from magma.nn import (
    LayerNorm,
    MSELoss,
    Model,
    RMSNorm,
    SwiGLU,
    optim,
)


def make_range_tensor[
    dt: DType
](shape: TensorShape, scale: Float64 = 0.25) -> List[Scalar[dt]]:
    var n = shape.num_elements()
    var out = List[Scalar[dt]](capacity=n)
    for i in range(n):
        var centered = Float64((i % 9) - 4) * scale
        out.append(Scalar[dt](centered))
    return out^


def test_silu_forward_backward_and_extreme() raises:
    comptime vals: List[Float32] = [
        -100.0,
        -2.0,
        -0.5,
        0.0,
        0.5,
        2.0,
        100.0,
        -10.0,
        -1.0,
        -0.25,
        0.25,
        1.0,
        10.0,
        3.5,
    ]

    def create_graph() -> Graph:
        var g = Graph()
        var x = g.param(
            TensorShape(2, 7),
            init=Param(materialize[vals]()),
        )
        var y = F.silu(g, x)
        var fanout = g.op(OP.MUL, x, 0.5)
        var out = g.op(OP.ADD, y, fanout)
        g.out(y)
        g.loss(out)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime y_sym = g.outputs[0]
    var model = Model[g]()
    _ = model.forward()
    model.backward()

    var y = model.tensor[DType.float32](y_sym)
    var gx = model.grad[DType.float32](x_sym)
    var ref_vals = materialize[vals]()
    for i in range(14):
        var xv = Float64(ref_vals[i])
        var s = 1.0 / (1.0 + exp(-xv)) if xv >= 0.0 else exp(xv) / (
            1.0 + exp(xv)
        )
        var exp_y = Float32(xv * s)
        var exp_gx = Float32(s * (1.0 + xv * (1.0 - s)) + 0.5)
        assert_true(not isnan(y[i]) and not isinf(y[i]))
        assert_true(not isnan(gx[i]) and not isinf(gx[i]))
        assert_almost_equal(y[i], exp_y, atol=1e-5, rtol=1e-5)
        assert_almost_equal(gx[i], exp_gx, atol=1e-5, rtol=1e-5)


def check_gelu_dtype[dt: DType, approx: String](atol: Float64) raises:
    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var init_v = make_range_tensor[dt](TensorShape(2, 7), 0.35)
        var x = g.param(TensorShape(2, 7), init=Param(init_v), dtype=dt)
        var y = F.gelu(g, x, approximate=approx)
        g.out(y)
        g.loss(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime y_sym = g.outputs[0]
    var model = Model[g, dt]()
    _ = model.forward()
    model.backward()

    var x = model.tensor[dt](x_sym)
    var y = model.tensor[dt](y_sym)
    var gx = model.grad[dt](x_sym)

    for i in range(14):
        var xv = Float64(x[i])
        var exp_y: Float64
        var exp_dx: Float64
        if approx == "tanh":
            var k = 0.7978845608028654
            var c = 0.044715
            var t = tanh(k * (xv + c * xv * xv * xv))
            var du = k * (1.0 + 3.0 * c * xv * xv)
            exp_y = 0.5 * xv * (1.0 + t)
            exp_dx = 0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * du
        else:
            var inv_s2 = 0.7071067811865475
            var inv_s2pi = 0.3989422804014327
            var cdf = 0.5 * (1.0 + erf(xv * inv_s2))
            var pdf = inv_s2pi * exp(-0.5 * xv * xv)
            exp_y = xv * cdf
            exp_dx = cdf + xv * pdf
        assert_almost_equal(Float64(y[i]), exp_y, atol=atol, rtol=atol)
        assert_almost_equal(Float64(gx[i]), exp_dx, atol=atol, rtol=atol)


def test_gelu_exact_and_tanh_forward_backward() raises:
    check_gelu_dtype[DType.float32, "none"](1e-5)
    check_gelu_dtype[DType.float32, "tanh"](1e-5)
    check_gelu_dtype[DType.float64, "none"](1e-12)
    check_gelu_dtype[DType.float64, "tanh"](1e-12)


def test_layernorm_and_rmsnorm_invariants() raises:
    # 1) Shifted large-mean float32 input verifies two-pass centered variance.
    comptime shifted: List[Float32] = [
        9997.0,
        9998.0,
        9999.0,
        10000.0,
        10001.0,
        10002.0,
        10003.0,
    ]

    def create_shift_ln() -> Graph:
        var g = Graph()
        var x = g.param(
            TensorShape(1, 7),
            init=Param(materialize[shifted]()),
        )
        var norm = LayerNorm(eps=1e-5)
        var ln = norm(g, x)
        g.out(ln)
        g.loss(ln)
        return g^

    comptime shift_g = create_shift_ln()
    comptime ln_w = shift_g.params.symbols[1]
    comptime ln_b = shift_g.params.symbols[2]
    assert_true(not ln_w.weight_decay)
    assert_true(not ln_b.weight_decay)

    var sm = Model[shift_g]()
    var ln_out = sm.forward()
    var mean_y: Float64 = 0.0
    var var_y: Float64 = 0.0
    for d in range(7):
        mean_y += Float64(ln_out[d])
    mean_y /= 7.0
    for d in range(7):
        var v = Float64(ln_out[d]) - mean_y
        var_y += v * v
    var_y /= 7.0
    assert_almost_equal(mean_y, 0.0, atol=1e-5, rtol=1e-5)
    assert_almost_equal(var_y, 1.0, atol=1e-4, rtol=1e-4)

    # 2) Check RMSNorm weight_decay == False and fanout accumulation (+=) for both norms.
    def create_fanout_norm_graph[dt: DType, use_ln: Bool]() -> Graph:
        var g = Graph(default_dtype=dt)
        var init_x = make_range_tensor[dt](TensorShape(2, 3, 5), 0.3)
        var x = g.param(TensorShape(2, 3, 5), init=Param(init_x), dtype=dt)
        var y: Symbol
        comptime if use_ln:
            var ln = LayerNorm()
            y = ln(g, x)
        else:
            var rn = RMSNorm()
            y = rn(g, x)
        var sum_y = g.op(OP.SUM, y)
        var aux_x = g.op(OP.SUM, g.op(OP.MUL, x, 0.25))
        var total = g.op(OP.ADD, sum_y, aux_x)
        g.out(y)
        g.loss(total)
        return g^

    def check_norm_fanout[dt: DType, use_ln: Bool](atol: Float64) raises:
        comptime fg = create_fanout_norm_graph[dt, use_ln]()
        comptime x_sym = fg.params.symbols[0]
        comptime w_sym = fg.params.symbols[1]
        assert_true(not w_sym.weight_decay)

        def create_pure_norm() -> Graph:
            var g = Graph(default_dtype=dt)
            var init_x = make_range_tensor[dt](TensorShape(2, 3, 5), 0.3)
            var x = g.param(TensorShape(2, 3, 5), init=Param(init_x), dtype=dt)
            var y: Symbol
            comptime if use_ln:
                var ln = LayerNorm()
                y = ln(g, x)
            else:
                var rn = RMSNorm()
                y = rn(g, x)
            var sum_y = g.op(OP.SUM, y)
            g.out(y)
            g.loss(sum_y)
            return g^

        comptime pg = create_pure_norm()
        comptime px_sym = pg.params.symbols[0]
        var fm = Model[fg, dt]()
        var pm = Model[pg, dt]()
        _ = fm.forward()
        fm.backward()
        _ = pm.forward()
        pm.backward()

        var g_fan = fm.grad[dt](x_sym)
        var g_pure = pm.grad[dt](px_sym)
        for i in range(30):
            assert_almost_equal(
                Float64(g_fan[i]),
                Float64(g_pure[i]) + 0.25,
                atol=atol,
                rtol=atol,
            )

    check_norm_fanout[DType.float32, True](1e-5)
    check_norm_fanout[DType.float64, True](1e-12)
    check_norm_fanout[DType.bfloat16, True](5e-2)
    check_norm_fanout[DType.float32, False](1e-5)
    check_norm_fanout[DType.float64, False](1e-12)
    check_norm_fanout[DType.bfloat16, False](5e-2)


def check_swiglu_block[dt: DType]() raises:
    def create_block() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(2, 3, 4), dtype=dt)
        var target = g.input(TensorShape(2, 3, 4), dtype=dt)
        var rn = RMSNorm()
        var swiglu = SwiGLU(hidden_dim=6, bias=False)
        var ln = LayerNorm()
        var h = swiglu(g, rn(g, x))
        var y = ln(g, g.op(OP.ADD, x, h))
        var loss = MSELoss()(g, y, target)
        g.out(y)
        g.loss(loss)
        return g^

    comptime g = create_block()
    comptime w0 = g.params.symbols[0]
    var model = Model[g, dt]()
    var opt = optim.Adam[g](model.parameters, lr=0.05)

    var x = Tensor[dt](2, 3, 4)
    var tgt = Tensor[dt](2, 3, 4)
    for i in range(24):
        x[i] = Scalar[dt](Float64((i % 5) - 2) * 0.4)
        tgt[i] = Scalar[dt](Float64((i % 3) - 1) * 0.5)

    var w_before = model.tensor[dt](w0).to_tensor()
    var first_loss: Float64 = 0.0
    var last_loss: Float64 = 0.0
    for step_idx in range(6):
        var loss = Float64(model.forward(x, tgt)[0])
        assert_true(not isnan(loss))
        if step_idx == 0:
            first_loss = loss
        last_loss = loss
        opt.zero_grad()
        model.backward()
        opt.step()

    assert_true(last_loss < first_loss)
    var w_after = model.tensor[dt](w0).to_tensor()
    var delta: Float64 = 0.0
    for i in range(w_after.num_elements()):
        delta += abs(Float64(w_after[i]) - Float64(w_before[i]))
    assert_true(delta > 0.0)


def test_swiglu_block_forward_backward_and_adam() raises:
    check_swiglu_block[DType.float32]()
    check_swiglu_block[DType.bfloat16]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
