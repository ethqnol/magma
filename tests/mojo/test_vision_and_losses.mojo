from std.math import exp, isfinite, log, tanh
from std.testing import TestSuite, assert_almost_equal, assert_true
from std.utils.index import IndexList

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.nn import (
    AvgPool2d,
    BCEWithLogitsLoss,
    BatchNorm2d,
    ConvTranspose2d,
    ELU,
    GroupNorm,
    Hardswish,
    HuberLoss,
    L1Loss,
    LayerNorm,
    Mish,
    Model,
)


def make_act_graph(dt: DType = DType.float32) -> Graph:
    var g = Graph(default_dtype=dt)
    var x = g.input(TensorShape(5), trainable=True, dtype=dt)
    var elu_m = ELU(alpha=0.5)
    var mish_m = Mish()
    var hs_m = Hardswish()
    var y0 = elu_m(g, x)
    var y1 = mish_m(g, x)
    var y2 = hs_m(g, x)
    var y_sum = g.op(OP.ADD, g.op(OP.ADD, y0, y1), y2)
    g.out(y0)
    g.out(y1)
    g.out(y2)
    g.out(y_sum)
    return g^


def test_activations_elu_mish_hardswish() raises:
    comptime g = make_act_graph(DType.float32)
    comptime x_sym = g.inputs[0]
    comptime y_elu = g.outputs[0]
    comptime y_mish = g.outputs[1]
    comptime y_hs = g.outputs[2]
    var m = Model[g, DType.float32](inference_only=True)

    var vals: List[Float32] = [-100.0, -3.0, 0.0, 3.0, 100.0]
    var x = Tensor[DType.float32](5)
    for i in range(5):
        x[i] = vals[i]

    var outs = m.inference(x)
    var o_elu = outs[0].copy()
    var o_mish = outs[1].copy()
    var o_hs = outs[2].copy()

    # Exact ELU(alpha=0.5)
    assert_almost_equal(o_elu[0], Float32(-0.5), atol=1e-6)
    assert_almost_equal(
        o_elu[1], Float32(0.5 * (exp(Float64(-3.0)) - 1.0)), atol=1e-6
    )
    assert_almost_equal(o_elu[2], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_elu[3], Float32(3.0), atol=1e-6)
    assert_almost_equal(o_elu[4], Float32(100.0), atol=1e-6)

    # Exact Mish boundaries and zero/saturation behavior
    for i in range(5):
        assert_true(isfinite(o_mish[i]))
    assert_almost_equal(o_mish[0], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_mish[2], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_mish[4], Float32(100.0), atol=1e-6)
    var sp_m3 = log(1.0 + exp(Float64(-3.0)))
    assert_almost_equal(o_mish[1], Float32(-3.0 * tanh(sp_m3)), atol=1e-6)

    # Exact Hardswish
    assert_almost_equal(o_hs[0], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_hs[1], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_hs[2], Float32(0.0), atol=1e-6)
    assert_almost_equal(o_hs[3], Float32(3.0), atol=1e-6)
    assert_almost_equal(o_hs[4], Float32(100.0), atol=1e-6)

    # Fanout gradient accumulation across all three activations
    var ug = Tensor[DType.float32](5)
    for i in range(5):
        ug[i] = 1.0
    m.parameters.grads.set_zero()
    m.backward(ug)
    var gx = m.grad[DType.float32](x_sym)
    for i in range(5):
        assert_true(isfinite(gx[i]))
    # x = 0: dELU=0.5, dMish=tanh(ln2)=0.6, dHardswish=0.5
    var t0 = tanh(log(Float64(2.0)))
    assert_almost_equal(gx[2], Float32(0.5 + t0 + 0.5), atol=1e-6)
    # x = 100: dELU=1, dMish=1, dHardswish=1
    assert_almost_equal(gx[4], Float32(3.0), atol=1e-6)

    # Verify bfloat16 compiles and executes cleanly with finite outputs/grads
    comptime g_bf = make_act_graph(DType.bfloat16)
    comptime x_bf_sym = g_bf.inputs[0]
    var m_bf = Model[g_bf, DType.bfloat16](inference_only=True)
    var x_bf = Tensor[DType.bfloat16](5)
    var ug_bf = Tensor[DType.bfloat16](5)
    for i in range(5):
        x_bf[i] = Scalar[DType.bfloat16](vals[i])
        ug_bf[i] = Scalar[DType.bfloat16](1.0)
    var outs_bf = m_bf.inference(x_bf)
    m_bf.backward(ug_bf)
    var gx_bf = m_bf.grad[DType.bfloat16](x_bf_sym)
    for i in range(5):
        assert_true(isfinite(outs_bf[3][i]))
        assert_true(isfinite(gx_bf[i]))
    assert_almost_equal(Float32(outs_bf[0][0]), Float32(-0.5), atol=1e-2)
    assert_almost_equal(Float32(gx_bf[4]), Float32(3.0), atol=1e-2)
    _ = y_elu
    _ = y_mish
    _ = y_hs


def make_l1_graph() -> Graph:
    var g = Graph()
    var pred = g.input(TensorShape(3), trainable=True)
    var tgt = g.input(TensorShape(3), trainable=True)
    var crit = L1Loss()
    g.loss(crit(g, pred, tgt))
    return g^


def make_huber_graph() -> Graph:
    var g = Graph()
    var pred = g.input(TensorShape(4), trainable=True)
    var tgt = g.input(TensorShape(4), trainable=True)
    var crit = HuberLoss(delta=1.0)
    g.loss(crit(g, pred, tgt))
    return g^


def make_bce_graph() -> Graph:
    var g = Graph()
    var logits = g.input(TensorShape(3), trainable=True)
    var tgt = g.input(TensorShape(3), trainable=True)
    var crit = BCEWithLogitsLoss()
    g.loss(crit(g, logits, tgt))
    return g^


def test_losses_l1_huber_bce() raises:
    # L1Loss exact values & subgradient at diff == 0
    comptime g_l1 = make_l1_graph()
    var m_l1 = Model[g_l1]()
    var p1 = Tensor[DType.float32](3)
    var t1 = Tensor[DType.float32](3)
    p1[0] = 1.0
    p1[1] = 2.0
    p1[2] = 5.0
    t1[0] = 1.0
    t1[1] = 4.0
    t1[2] = 2.0
    var loss_l1 = m_l1.forward(p1, t1)[0]
    assert_almost_equal(loss_l1, Float32(5.0 / 3.0), atol=1e-6)
    m_l1.parameters.grads.set_zero()
    m_l1.backward()
    comptime p1_sym = g_l1.inputs[0]
    comptime t1_sym = g_l1.inputs[1]
    var gp1 = m_l1.grad[DType.float32](p1_sym)
    var gt1 = m_l1.grad[DType.float32](t1_sym)
    assert_almost_equal(gp1[0], Float32(0.0), atol=1e-6)
    assert_almost_equal(gp1[1], Float32(-1.0 / 3.0), atol=1e-6)
    assert_almost_equal(gp1[2], Float32(1.0 / 3.0), atol=1e-6)
    assert_almost_equal(gt1[0], Float32(0.0), atol=1e-6)
    assert_almost_equal(gt1[1], Float32(1.0 / 3.0), atol=1e-6)
    assert_almost_equal(gt1[2], Float32(-1.0 / 3.0), atol=1e-6)

    # HuberLoss piecewise boundary (|d| < delta vs |d| >= delta)
    comptime g_hub = make_huber_graph()
    var m_hub = Model[g_hub]()
    var p2 = Tensor[DType.float32](4)
    var t2 = Tensor[DType.float32](4)
    p2[0] = 0.5
    p2[1] = 2.0
    p2[2] = -2.0
    p2[3] = 1.0
    for i in range(4):
        t2[i] = 0.0
    var loss_hub = m_hub.forward(p2, t2)[0]
    assert_almost_equal(loss_hub, Float32(0.90625), atol=1e-6)
    m_hub.parameters.grads.set_zero()
    m_hub.backward()
    comptime p2_sym = g_hub.inputs[0]
    comptime t2_sym = g_hub.inputs[1]
    var gp2 = m_hub.grad[DType.float32](p2_sym)
    var gt2 = m_hub.grad[DType.float32](t2_sym)
    assert_almost_equal(gp2[0], Float32(0.125), atol=1e-6)
    assert_almost_equal(gp2[1], Float32(0.25), atol=1e-6)
    assert_almost_equal(gp2[2], Float32(-0.25), atol=1e-6)
    assert_almost_equal(gp2[3], Float32(0.25), atol=1e-6)
    for i in range(4):
        assert_almost_equal(gt2[i], -gp2[i], atol=1e-6)

    # BCEWithLogitsLoss extreme logits (+/-100) stability & both grads
    comptime g_bce = make_bce_graph()
    var m_bce = Model[g_bce]()
    var z = Tensor[DType.float32](3)
    var y = Tensor[DType.float32](3)
    z[0] = -100.0
    z[1] = 0.0
    z[2] = 100.0
    y[0] = 0.0
    y[1] = 1.0
    y[2] = 1.0
    var loss_bce = m_bce.forward(z, y)[0]
    assert_true(isfinite(loss_bce))
    assert_almost_equal(loss_bce, Float32(log(Float64(2.0)) / 3.0), atol=1e-6)
    m_bce.parameters.grads.set_zero()
    m_bce.backward()
    comptime z_sym = g_bce.inputs[0]
    comptime y_sym = g_bce.inputs[1]
    var gz = m_bce.grad[DType.float32](z_sym)
    var gy = m_bce.grad[DType.float32](y_sym)
    for i in range(3):
        assert_true(isfinite(gz[i]))
        assert_true(isfinite(gy[i]))
    assert_almost_equal(gz[0], Float32(0.0), atol=1e-6)
    assert_almost_equal(gz[1], Float32(-0.5 / 3.0), atol=1e-6)
    assert_almost_equal(gz[2], Float32(0.0), atol=1e-6)
    assert_almost_equal(gy[0], Float32(100.0 / 3.0), atol=1e-4)
    assert_almost_equal(gy[1], Float32(0.0), atol=1e-6)
    assert_almost_equal(gy[2], Float32(-100.0 / 3.0), atol=1e-4)


def make_avgpool_graph(include_pad: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(1, 1, 2, 2), trainable=True)
    var pool = AvgPool2d(
        kernel_size=IndexList[2](2, 2),
        stride=IndexList[2](2, 2),
        padding=IndexList[2](1, 1),
        count_include_pad=include_pad,
    )
    g.out(pool(g, x))
    return g^


def make_gn_ln_graph(compiled: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 4, 2, 2), trainable=True)
    var gn1 = GroupNorm(num_groups=1, num_channels=4)
    var gnc = GroupNorm(num_groups=4, num_channels=4)
    var y1 = gn1(g, x)
    var yc = gnc(g, x)
    var flat = g.op(
        OP.RESHAPE,
        x,
        attributes=AttributeVector(Attribute("shape", TensorShape(2, 16))),
    )
    var ln = LayerNorm(normalized_shape=16)
    var y_ln = ln(g, flat)
    g.out(y1)
    g.out(yc)
    g.out(y_ln)
    if compiled:
        g.compile()
    return g^


def test_avgpool2d_and_groupnorm_invariants() raises:
    comptime g_inc = make_avgpool_graph(True)
    comptime g_exc = make_avgpool_graph(False)
    var m_inc = Model[g_inc, DType.float32](inference_only=True)
    var m_exc = Model[g_exc, DType.float32](inference_only=True)

    var x = Tensor[DType.float32](1, 1, 2, 2)
    x[0] = 1.0
    x[1] = 2.0
    x[2] = 3.0
    x[3] = 4.0
    var ug = Tensor[DType.float32](1, 1, 2, 2)
    for i in range(4):
        ug[i] = 1.0

    var o_inc = m_inc.inference(x)[0].copy()
    var o_exc = m_exc.inference(x)[0].copy()
    m_inc.backward(ug)
    m_exc.backward(ug)
    comptime g_inc_in = g_inc.inputs[0]
    comptime g_exc_in = g_exc.inputs[0]
    var g_inc_x = m_inc.grad[DType.float32](g_inc_in)
    var g_exc_x = m_exc.grad[DType.float32](g_exc_in)

    for i in range(4):
        assert_almost_equal(o_inc[i], Float32(i + 1) / Float32(4.0), atol=1e-6)
        assert_almost_equal(o_exc[i], Float32(i + 1), atol=1e-6)
        assert_almost_equal(g_inc_x[i], Float32(0.25), atol=1e-6)
        assert_almost_equal(g_exc_x[i], Float32(1.0), atol=1e-6)

    # GroupNorm(1, C) matches LayerNorm; GroupNorm(C, C) normalizes each channel
    comptime g_u = make_gn_ln_graph(False)
    comptime g_c = make_gn_ln_graph(True)
    var mu = Model[g_u, DType.float32](inference_only=True)
    var mc = Model[g_c, DType.float32](inference_only=True)

    var xg = Tensor[DType.float32](2, 4, 2, 2)
    for i in range(32):
        xg[i] = Float32(i) * Float32(0.25) - Float32(3.0)

    var out_u = mu.inference(xg)
    var out_c = mc.inference(xg)
    for i in range(32):
        assert_almost_equal(out_u[0][i], out_u[2][i], atol=1e-5)
        assert_almost_equal(out_u[0][i], out_c[0][i], atol=1e-6)
        assert_almost_equal(out_u[1][i], out_c[1][i], atol=1e-6)

    # Verify each channel in GroupNorm(4, 4) has mean ~ 0
    for n in range(2):
        for c in range(4):
            var s = Float64(0.0)
            for p in range(4):
                s += Float64(out_u[1][(n * 4 + c) * 4 + p])
            assert_almost_equal(s / 4.0, 0.0, atol=1e-5)


def make_convt_graph() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 2, 2, 2), trainable=True)
    var ct = ConvTranspose2d(
        in_channels=2,
        out_channels=3,
        kernel_size=IndexList[2](2, 2),
        stride=IndexList[2](2, 2),
        padding=IndexList[2](0, 0),
        output_padding=IndexList[2](1, 1),
    )
    var y = ct(g, x)
    g.out(y)
    return g^


def make_bn_graph(affine: Bool, compiled: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 2, 2, 2), trainable=True)
    var bn = BatchNorm2d(num_features=2, eps=1e-5, momentum=0.25, affine=affine)
    var y = bn(g, x)
    g.out(y)
    if compiled:
        g.compile()
    return g^


def test_convtranspose2d_and_batchnorm2d_state() raises:
    # ConvTranspose2d output_padding + bias untouched corner + adjoint check
    comptime g_ct = make_convt_graph()
    var m_ct = Model[g_ct, DType.float32](inference_only=True)
    comptime b_sym = g_ct.params.symbols[1]
    comptime ct_in_sym = g_ct.inputs[0]
    var b_view = m_ct.parameters.tensors.mut_view[DType.float32](b_sym)
    b_view[0] = 0.5
    b_view[1] = -0.25
    b_view[2] = 1.25

    var x_ct = Tensor[DType.float32](2, 2, 2, 2)
    for i in range(16):
        x_ct[i] = Float32(i + 1) * Float32(0.1)

    var y_ct = m_ct.inference(x_ct)[0].copy()
    assert_true(y_ct.shape() == TensorShape(2, 3, 5, 5))
    # Last row/col are untouched by stride=2, k=2, output_padding=1 -> pure bias
    assert_almost_equal(y_ct[4 * 5 + 4], Float32(0.5), atol=1e-6)
    assert_almost_equal(y_ct[25 + 4 * 5 + 4], Float32(-0.25), atol=1e-6)
    assert_almost_equal(y_ct[50 + 4 * 5 + 4], Float32(1.25), atol=1e-6)

    # Zero bias for exact linear adjoint check: <ConvT(x), u> == <x, dL/dx>
    b_view[0] = 0.0
    b_view[1] = 0.0
    b_view[2] = 0.0
    var y0 = m_ct.inference(x_ct)[0].copy()
    var u = Tensor[DType.float32](2, 3, 5, 5)
    for i in range(150):
        u[i] = Float32((i % 7) - 3) * Float32(0.2)
    m_ct.parameters.grads.set_zero()
    m_ct.backward(u)
    var gx = m_ct.grad[DType.float32](ct_in_sym)
    var lhs = Float64(0.0)
    for i in range(150):
        lhs += Float64(y0[i]) * Float64(u[i])
    var rhs = Float64(0.0)
    for i in range(16):
        rhs += Float64(x_ct[i]) * Float64(gx[i])
    assert_almost_equal(lhs, rhs, atol=1e-4)

    # BatchNorm2d Bessel running stats in train(), frozen stats in eval()
    comptime g_bn = make_bn_graph(True, False)
    comptime g_bn_c = make_bn_graph(True, True)
    comptime g_bn_noaff = make_bn_graph(False, False)
    var m_bn = Model[g_bn, DType.float32](inference_only=True)
    var m_bn_c = Model[g_bn_c, DType.float32](inference_only=True)
    var m_bn_na = Model[g_bn_noaff, DType.float32](inference_only=True)

    var x_bn = Tensor[DType.float32](2, 2, 2, 2)
    # Channel 0 values: [1, 2, 3, 4, 5, 6, 7, 8] -> mean=4.5, var_b=5.25, var_u=6.0
    # Channel 1 values: [2, 2, 2, 2, 4, 4, 4, 4] -> mean=3.0, var_b=1.0, var_u=8/7
    for n in range(2):
        for p in range(4):
            x_bn[(n * 2 + 0) * 4 + p] = Float32(n * 4 + p + 1)
            x_bn[(n * 2 + 1) * 4 + p] = Float32(2 + n * 2)

    m_bn.train()
    m_bn_c.train()
    var y_bn = m_bn.inference(x_bn)[0].copy()
    var y_bn_c = m_bn_c.inference(x_bn)[0].copy()
    for i in range(16):
        assert_almost_equal(y_bn[i], y_bn_c[i], atol=1e-6)

    comptime rm_sym = g_bn.params.symbols[2]
    comptime rv_sym = g_bn.params.symbols[3]
    var rm = m_bn.tensor[DType.float32](rm_sym)
    var rv = m_bn.tensor[DType.float32](rv_sym)
    assert_almost_equal(rm[0], Float32(0.25 * 4.5), atol=1e-5)
    assert_almost_equal(rm[1], Float32(0.25 * 3.0), atol=1e-5)
    assert_almost_equal(rv[0], Float32(0.75 * 1.0 + 0.25 * 6.0), atol=1e-5)
    assert_almost_equal(
        rv[1], Float32(0.75 * 1.0 + 0.25 * (8.0 / 7.0)), atol=1e-5
    )

    # Save stats, switch to eval(), confirm running stats do not change
    var rm0 = rm[0]
    var rv0 = rv[0]
    m_bn.eval()
    var x_eval = Tensor[DType.float32](2, 2, 2, 2)
    for i in range(16):
        x_eval[i] = Float32(10.0 + Float64(i))
    _ = m_bn.inference(x_eval)
    assert_almost_equal(m_bn.tensor[DType.float32](rm_sym)[0], rm0, atol=1e-7)
    assert_almost_equal(m_bn.tensor[DType.float32](rv_sym)[0], rv0, atol=1e-7)

    # affine=False keeps weight/bias non-trainable and still backprops dx
    comptime na_w_tr = g_bn_noaff.params.symbols[0].trainable
    comptime na_b_tr = g_bn_noaff.params.symbols[1].trainable
    comptime na_in_sym = g_bn_noaff.inputs[0]
    assert_true(not na_w_tr)
    assert_true(not na_b_tr)
    _ = m_bn_na.inference(x_bn)
    var ug_bn = Tensor[DType.float32](2, 2, 2, 2)
    for i in range(16):
        ug_bn[i] = Float32(i + 1) * Float32(0.1)
    m_bn_na.backward(ug_bn)
    var gx_na = m_bn_na.grad[DType.float32](na_in_sym)
    var grad_sum = Float64(0.0)
    for i in range(16):
        assert_true(isfinite(gx_na[i]))
        grad_sum += Float64(gx_na[i])
    # For BatchNorm2d train backward, sum of dx across (N, H, W) is 0 per channel
    assert_almost_equal(grad_sum, 0.0, atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
