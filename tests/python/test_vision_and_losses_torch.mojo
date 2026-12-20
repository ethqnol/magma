from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal
from std.utils.index import IndexList

import magma.nn.functional as F
from magma import Graph, ImmTensorView, Tensor, TensorShape
from magma.autograd.params import Param
from magma.nn import (
    AvgPool2d,
    BCEWithLogitsLoss,
    BatchNorm2d,
    Conv2d,
    ConvTranspose2d,
    ELU,
    GroupNorm,
    Hardswish,
    HuberLoss,
    L1Loss,
    MSELoss,
    Mish,
    Model,
    optim,
)
from tests import to_numpy, to_tensor


def make_f64(n: Int, seed_val: Int, scale: Float64 = 1.0) -> List[Float64]:
    var state = UInt64(seed_val) * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9
    var out = List[Float64](capacity=n)
    for _ in range(n):
        state = state * 6364136223846793005 + 1442695040888963407
        var u = Float64((state >> 11) & 0x1FFFFF) / Float64(0x200000)
        out.append((u * 2.0 - 1.0) * scale)
    return out^


def make_f32_tensor(
    shape: TensorShape, seed_val: Int, scale: Float64 = 1.0
) -> Tensor[DType.float32]:
    var vals = make_f64(shape.num_elements(), seed_val, scale)
    var t = Tensor[DType.float32](shape)
    for i in range(shape.num_elements()):
        t[i] = Float32(vals[i])
    return t^


def make_bf16_tensor(
    shape: TensorShape, seed_val: Int, scale: Float64 = 1.0
) -> Tensor[DType.bfloat16]:
    var vals = make_f64(shape.num_elements(), seed_val, scale)
    var t = Tensor[DType.bfloat16](shape)
    for i in range(shape.num_elements()):
        t[i] = Scalar[DType.bfloat16](vals[i])
    return t^


def assert_close_f32(
    a: Tensor[DType.float32],
    b: Tensor[DType.float32],
    atol: Float64 = 1e-5,
) raises:
    for i in range(a.num_elements()):
        assert_almost_equal(a[i], b[i], atol=atol)


def assert_view_close_f32(
    a: ImmTensorView[DType.float32, _],
    b: Tensor[DType.float32],
    atol: Float64 = 1e-5,
) raises:
    for i in range(a.num_elements()):
        assert_almost_equal(a[i], b[i], atol=atol)


def make_single_act_graph(kind: Int, dt: DType, alpha: Float64 = 1.0) -> Graph:
    var g = Graph(default_dtype=dt)
    var x = g.input(TensorShape(23), trainable=True, dtype=dt)
    if kind == 0:
        var m = ELU(alpha=alpha)
        g.out(m(g, x))
    elif kind == 1:
        var m = Mish()
        g.out(m(g, x))
    else:
        var m = Hardswish()
        g.out(m(g, x))
    return g^


def check_act_case[kind: Int, dt: DType, alpha: Float64](atol: Float64) raises:
    var torch = Python.import_module("torch")
    var torch_F = Python.import_module("torch.nn.functional")
    comptime g = make_single_act_graph(kind, dt, alpha)
    comptime in_sym = g.inputs[0]
    var model = Model[g, dt](inference_only=True)

    var vals = make_f64(23, 101 + kind * 7, 4.0)
    var x = Tensor[dt](23)
    var ug = Tensor[dt](23)
    var ug_vals = make_f64(23, 203 + kind * 5, 1.0)
    for i in range(23):
        x[i] = Scalar[dt](vals[i])
        ug[i] = Scalar[dt](ug_vals[i])

    var y = model.inference(x)[0].copy()
    model.parameters.grads.set_zero()
    model.backward(ug)
    var gx = model.grad[dt](in_sym)

    var x_f32 = Tensor[DType.float32](23)
    var ug_f32 = Tensor[DType.float32](23)
    for i in range(23):
        x_f32[i] = Float32(x[i])
        ug_f32[i] = Float32(ug[i])
    var py_td = torch.bfloat16 if dt == DType.bfloat16 else torch.float32
    var py_x = (
        torch.from_numpy(to_numpy(x_f32))
        .to(py_td)
        .detach()
        .requires_grad_(True)
    )
    var py_ug = torch.from_numpy(to_numpy(ug_f32)).to(py_td)
    var py_y: PythonObject
    comptime if kind == 0:
        py_y = torch_F.elu(py_x, alpha=alpha)
    elif kind == 1:
        py_y = torch_F.mish(py_x)
    else:
        py_y = torch_F.hardswish(py_x)
    _ = py_y.backward(py_ug)
    var exp_y = to_tensor(py_y.detach().float().numpy())
    var exp_gx = to_tensor(py_x.grad.detach().float().numpy())

    for i in range(23):
        assert_almost_equal(Float32(y[i]), exp_y[i], atol=atol)
        assert_almost_equal(Float32(gx[i]), exp_gx[i], atol=atol)


def test_activations_torch_parity() raises:
    check_act_case[0, DType.float32, 1.0](1e-5)
    check_act_case[0, DType.float32, 0.25](1e-5)
    check_act_case[1, DType.float32, 1.0](1e-5)
    check_act_case[2, DType.float32, 1.0](1e-5)
    check_act_case[0, DType.bfloat16, 0.25](5e-2)
    check_act_case[1, DType.bfloat16, 1.0](5e-2)
    check_act_case[2, DType.bfloat16, 1.0](5e-2)


def make_loss_graph(kind: Int, delta: Float64 = 1.0) -> Graph:
    var g = Graph()
    var pred = g.input(TensorShape(19), trainable=True)
    var tgt = g.input(TensorShape(19), trainable=True)
    if kind == 0:
        var crit = L1Loss()
        g.loss(crit(g, pred, tgt))
    elif kind == 1:
        var crit = HuberLoss(delta=delta)
        g.loss(crit(g, pred, tgt))
    else:
        var crit = BCEWithLogitsLoss()
        g.loss(crit(g, pred, tgt))
    return g^


def check_loss_case[kind: Int, delta: Float64](extreme: Bool) raises:
    var torch = Python.import_module("torch")
    var torch_F = Python.import_module("torch.nn.functional")
    comptime g = make_loss_graph(kind, delta)
    comptime p_sym = g.inputs[0]
    comptime t_sym = g.inputs[1]
    var model = Model[g]()

    var p = make_f32_tensor(TensorShape(19), 31 + kind * 13, 3.0)
    var t = make_f32_tensor(TensorShape(19), 47 + kind * 17, 1.0)
    if kind == 2:
        for i in range(19):
            t[i] = Float32(i % 2)
        if extreme:
            p[0] = -50.0
            p[1] = 50.0
            p[2] = 0.0
    var loss_val = model.forward(p, t)[0]
    model.parameters.grads.set_zero()
    model.backward()
    var gp = model.grad[DType.float32](p_sym)
    var gt = model.grad[DType.float32](t_sym)

    var py_p = torch.from_numpy(to_numpy(p)).clone().requires_grad_(True)
    var py_t = torch.from_numpy(to_numpy(t)).clone().requires_grad_(True)
    var py_loss: PythonObject
    comptime if kind == 0:
        py_loss = torch_F.l1_loss(py_p, py_t)
    elif kind == 1:
        py_loss = torch_F.huber_loss(py_p, py_t, delta=delta)
    else:
        py_loss = torch_F.binary_cross_entropy_with_logits(py_p, py_t)
    _ = py_loss.backward()

    var exp_l = to_tensor(py_loss.detach().reshape(1).numpy())[0]
    var exp_gp = to_tensor(py_p.grad.detach().numpy())
    var exp_gt = to_tensor(py_t.grad.detach().numpy())
    assert_almost_equal(loss_val, exp_l, atol=1e-5)
    assert_view_close_f32(gp, exp_gp, atol=1e-5)
    assert_view_close_f32(gt, exp_gt, atol=1e-5)


def test_losses_torch_parity() raises:
    check_loss_case[0, 1.0](False)
    check_loss_case[1, 1.0](False)
    check_loss_case[1, 0.5](False)
    check_loss_case[2, 1.0](False)
    check_loss_case[2, 1.0](True)


def make_avgpool_parity_graph(
    k_h: Int, k_w: Int, s_h: Int, s_w: Int, p_h: Int, p_w: Int, inc: Bool
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 3, 6, 5), trainable=True)
    var pool = AvgPool2d(
        kernel_size=IndexList[2](k_h, k_w),
        stride=IndexList[2](s_h, s_w),
        padding=IndexList[2](p_h, p_w),
        count_include_pad=inc,
    )
    g.out(pool(g, x))
    return g^


def check_avgpool_case[
    k_h: Int, k_w: Int, s_h: Int, s_w: Int, p_h: Int, p_w: Int, inc: Bool
]() raises:
    var torch = Python.import_module("torch")
    var torch_F = Python.import_module("torch.nn.functional")
    var builtins = Python.import_module("builtins")
    comptime g = make_avgpool_parity_graph(k_h, k_w, s_h, s_w, p_h, p_w, inc)
    comptime in_sym = g.inputs[0]
    comptime out_shape = g.outputs[0].shape
    var model = Model[g, DType.float32](inference_only=True)

    var x = make_f32_tensor(TensorShape(2, 3, 6, 5), 71)
    var ug = make_f32_tensor(out_shape, 79)
    var y = model.inference(x)[0].copy()
    model.parameters.grads.set_zero()
    model.backward(ug)
    var gx = model.grad[DType.float32](in_sym)

    var py_x = torch.from_numpy(to_numpy(x)).clone().requires_grad_(True)
    var py_ug = torch.from_numpy(to_numpy(ug)).clone()
    var py_y = torch_F.avg_pool2d(
        py_x,
        kernel_size=builtins.tuple(Python.list(k_h, k_w)),
        stride=builtins.tuple(Python.list(s_h, s_w)),
        padding=builtins.tuple(Python.list(p_h, p_w)),
        count_include_pad=inc,
    )
    _ = py_y.backward(py_ug)
    assert_close_f32(y, to_tensor(py_y.detach().numpy()), atol=1e-5)
    assert_view_close_f32(gx, to_tensor(py_x.grad.detach().numpy()), atol=1e-5)


def test_avgpool2d_torch_parity() raises:
    check_avgpool_case[2, 2, 2, 2, 0, 0, True]()
    check_avgpool_case[3, 2, 2, 1, 1, 0, True]()
    check_avgpool_case[3, 2, 2, 1, 1, 0, False]()


def make_gn_graph(shape: TensorShape, groups: Int, compiled: Bool) -> Graph:
    var g = Graph()
    var x = g.input(shape, trainable=True)
    var gn = GroupNorm(num_groups=groups, num_channels=shape[1], eps=1e-5)
    g.out(gn(g, x))
    if compiled:
        g.compile()
    return g^


def check_gn_case[shape: TensorShape, groups: Int, compiled: Bool]() raises:
    var torch = Python.import_module("torch")
    var torch_F = Python.import_module("torch.nn.functional")
    comptime g = make_gn_graph(shape, groups, compiled)
    comptime x_sym = g.inputs[0]
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]
    var model = Model[g, DType.float32](inference_only=True)

    var w = make_f32_tensor(TensorShape(shape[1]), 113)
    var b = make_f32_tensor(TensorShape(shape[1]), 127)
    var x = make_f32_tensor(shape, 131)
    var ug = make_f32_tensor(shape, 137)
    model.parameters.tensors.copy_in(w_sym, w)
    model.parameters.tensors.copy_in(b_sym, b)

    var y = model.inference(x)[0].copy()
    model.parameters.grads.set_zero()
    model.backward(ug)
    var gx = model.grad[DType.float32](x_sym)
    var gw = model.grad[DType.float32](w_sym)
    var gb = model.grad[DType.float32](b_sym)

    var py_x = torch.from_numpy(to_numpy(x)).clone().requires_grad_(True)
    var py_w = torch.from_numpy(to_numpy(w)).clone().requires_grad_(True)
    var py_b = torch.from_numpy(to_numpy(b)).clone().requires_grad_(True)
    var py_ug = torch.from_numpy(to_numpy(ug)).clone()
    var py_y = torch_F.group_norm(
        py_x, groups, weight=py_w, bias=py_b, eps=1e-5
    )
    _ = py_y.backward(py_ug)

    assert_close_f32(y, to_tensor(py_y.detach().numpy()), atol=1e-5)
    assert_view_close_f32(gx, to_tensor(py_x.grad.detach().numpy()), atol=1e-5)
    assert_view_close_f32(gw, to_tensor(py_w.grad.detach().numpy()), atol=1e-4)
    assert_view_close_f32(gb, to_tensor(py_b.grad.detach().numpy()), atol=1e-4)


def test_groupnorm_torch_parity() raises:
    check_gn_case[TensorShape(2, 6, 4, 5), 3, False]()
    check_gn_case[TensorShape(2, 6, 4, 5), 1, False]()
    check_gn_case[TensorShape(2, 6, 4, 5), 6, True]()
    check_gn_case[TensorShape(4, 6), 2, False]()


def make_convt_parity_graph(
    s_h: Int,
    s_w: Int,
    p_h: Int,
    p_w: Int,
    op_h: Int,
    op_w: Int,
    d_h: Int,
    d_w: Int,
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 3, 4, 5), trainable=True)
    var ct = ConvTranspose2d(
        in_channels=3,
        out_channels=4,
        kernel_size=IndexList[2](3, 2),
        stride=IndexList[2](s_h, s_w),
        padding=IndexList[2](p_h, p_w),
        output_padding=IndexList[2](op_h, op_w),
        dilation=IndexList[2](d_h, d_w),
    )
    g.out(ct(g, x))
    return g^


def check_convt_case[
    s_h: Int,
    s_w: Int,
    p_h: Int,
    p_w: Int,
    op_h: Int,
    op_w: Int,
    d_h: Int,
    d_w: Int,
]() raises:
    var torch = Python.import_module("torch")
    var torch_F = Python.import_module("torch.nn.functional")
    var builtins = Python.import_module("builtins")
    comptime g = make_convt_parity_graph(
        s_h, s_w, p_h, p_w, op_h, op_w, d_h, d_w
    )
    comptime x_sym = g.inputs[0]
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]
    comptime out_shape = g.outputs[0].shape
    var model = Model[g, DType.float32](inference_only=True)

    var x = make_f32_tensor(TensorShape(2, 3, 4, 5), 149)
    var w = make_f32_tensor(TensorShape(3, 4, 3, 2), 151, 0.5)
    var b = make_f32_tensor(TensorShape(4), 157, 0.5)
    var ug = make_f32_tensor(out_shape, 163, 0.5)
    model.parameters.tensors.copy_in(w_sym, w)
    model.parameters.tensors.copy_in(b_sym, b)

    var y = model.inference(x)[0].copy()
    model.parameters.grads.set_zero()
    model.backward(ug)
    var gx = model.grad[DType.float32](x_sym)
    var gw = model.grad[DType.float32](w_sym)
    var gb = model.grad[DType.float32](b_sym)

    var py_x = torch.from_numpy(to_numpy(x)).clone().requires_grad_(True)
    var py_w = torch.from_numpy(to_numpy(w)).clone().requires_grad_(True)
    var py_b = torch.from_numpy(to_numpy(b)).clone().requires_grad_(True)
    var py_ug = torch.from_numpy(to_numpy(ug)).clone()
    var py_y = torch_F.conv_transpose2d(
        py_x,
        py_w,
        py_b,
        stride=builtins.tuple(Python.list(s_h, s_w)),
        padding=builtins.tuple(Python.list(p_h, p_w)),
        output_padding=builtins.tuple(Python.list(op_h, op_w)),
        dilation=builtins.tuple(Python.list(d_h, d_w)),
    )
    _ = py_y.backward(py_ug)

    assert_close_f32(y, to_tensor(py_y.detach().numpy()), atol=1e-4)
    assert_view_close_f32(gx, to_tensor(py_x.grad.detach().numpy()), atol=1e-4)
    assert_view_close_f32(gw, to_tensor(py_w.grad.detach().numpy()), atol=1e-4)
    assert_view_close_f32(gb, to_tensor(py_b.grad.detach().numpy()), atol=1e-4)


def test_convtranspose2d_torch_parity() raises:
    check_convt_case[1, 1, 0, 0, 0, 0, 1, 1]()
    check_convt_case[2, 2, 1, 1, 1, 1, 1, 1]()
    check_convt_case[1, 1, 1, 0, 0, 0, 2, 1]()


def make_bn_cnn_graph(compiled: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(3, 2, 6, 6), trainable=True)
    var target = g.input(TensorShape(3, 4, 3, 3))
    var conv = Conv2d(
        in_channels=2,
        out_channels=4,
        kernel_size=IndexList[2](3, 3),
        padding=IndexList[2](1, 1),
    )
    var bn = BatchNorm2d(num_features=4, eps=1e-5, momentum=0.2, affine=True)
    var act = Mish()
    var pool = AvgPool2d(kernel_size=IndexList[2](2, 2))
    var y = pool(g, act(g, bn(g, conv(g, x))))
    g.out(y)
    var crit = MSELoss()
    g.loss(crit(g, y, target))
    if compiled:
        g.compile()
    return g^


def test_batchnorm2d_torch_parity() raises:
    var torch = Python.import_module("torch")
    var torch_nn = Python.import_module("torch.nn")
    var torch_optim = Python.import_module("torch.optim")

    comptime g = make_bn_cnn_graph(True)
    comptime x_sym = g.inputs[0]
    comptime cw_sym = g.params.symbols[0]
    comptime cb_sym = g.params.symbols[1]
    comptime bw_sym = g.params.symbols[2]
    comptime bb_sym = g.params.symbols[3]
    comptime rm_sym = g.params.symbols[4]
    comptime rv_sym = g.params.symbols[5]

    var model = Model[g]()
    var opt = optim.AdamW[g](
        model.parameters, lr=1e-2, weight_decay=0.01, epsilon=1e-5
    )

    var cw = make_f32_tensor(TensorShape(4, 2, 3, 3), 211, 0.3)
    var cb = make_f32_tensor(TensorShape(4), 223, 0.2)
    var bw = make_f32_tensor(TensorShape(4), 227, 1.0)
    var bb = make_f32_tensor(TensorShape(4), 229, 0.2)
    model.parameters.tensors.copy_in(cw_sym, cw)
    model.parameters.tensors.copy_in(cb_sym, cb)
    model.parameters.tensors.copy_in(bw_sym, bw)
    model.parameters.tensors.copy_in(bb_sym, bb)

    var py_conv = torch_nn.Conv2d(2, 4, 3, padding=1)
    var py_bn = torch_nn.BatchNorm2d(4, eps=1e-5, momentum=0.2, affine=True)
    var py_act = torch_nn.Mish()
    var py_pool = torch_nn.AvgPool2d(2)
    var ng = torch.no_grad()
    _ = ng.__enter__()
    _ = py_conv.weight.copy_(torch.from_numpy(to_numpy(cw)))
    _ = py_conv.bias.copy_(torch.from_numpy(to_numpy(cb)))
    _ = py_bn.weight.copy_(torch.from_numpy(to_numpy(bw)))
    _ = py_bn.bias.copy_(torch.from_numpy(to_numpy(bb)))
    _ = ng.__exit__(Python.none(), Python.none(), Python.none())

    var decay_params = Python.list(py_conv.weight)
    var nodecay_params = Python.list(py_conv.bias, py_bn.weight, py_bn.bias)
    var pg0 = Python.dict()
    pg0["params"] = decay_params
    pg0["weight_decay"] = 0.01
    var pg1 = Python.dict()
    pg1["params"] = nodecay_params
    pg1["weight_decay"] = 0.0
    var py_opt = torch_optim.AdamW(Python.list(pg0, pg1), lr=1e-2, eps=1e-5)

    model.train()
    _ = py_bn.train()
    for step in range(3):
        var x = make_f32_tensor(TensorShape(3, 2, 6, 6), 300 + step * 11, 1.0)
        var tgt = make_f32_tensor(TensorShape(3, 4, 3, 3), 400 + step * 13, 1.0)

        var loss_m = model.forward(x, tgt)[0]
        opt.zero_grad()
        model.backward()

        var py_x = torch.from_numpy(to_numpy(x)).clone().requires_grad_(True)
        var py_tgt = torch.from_numpy(to_numpy(tgt)).clone()
        var py_y = py_pool(py_act(py_bn(py_conv(py_x))))
        var py_loss = ((py_tgt - py_y) ** 2).mean()
        py_opt.zero_grad()
        _ = py_loss.backward()

        var exp_loss = to_tensor(py_loss.detach().reshape(1).numpy())[0]
        assert_almost_equal(loss_m, exp_loss, atol=1e-4)
        assert_view_close_f32(
            model.grad[DType.float32](x_sym),
            to_tensor(py_x.grad.detach().numpy()),
            atol=1e-4,
        )
        assert_view_close_f32(
            model.grad[DType.float32](bw_sym),
            to_tensor(py_bn.weight.grad.detach().numpy()),
            atol=1e-4,
        )
        assert_view_close_f32(
            model.grad[DType.float32](bb_sym),
            to_tensor(py_bn.bias.grad.detach().numpy()),
            atol=1e-4,
        )
        # Step 0 verifies exact stats (1e-5); steps 1-2 reflect ~1e-7 zero
        # conv.bias gradient rounding amplified slightly by AdamW.
        var stat_tol = 1e-5 if step == 0 else 5e-5
        assert_view_close_f32(
            model.tensor[DType.float32](rm_sym),
            to_tensor(py_bn.running_mean.detach().numpy()),
            atol=stat_tol,
        )
        assert_view_close_f32(
            model.tensor[DType.float32](rv_sym),
            to_tensor(py_bn.running_var.detach().numpy()),
            atol=stat_tol,
        )

        opt.step()
        py_opt.step()

    # Switch to eval() mode: verify forward, eval-mode backward, and frozen stats
    var rm_before = model.tensor[DType.float32](rm_sym).to_tensor()
    var rv_before = model.tensor[DType.float32](rv_sym).to_tensor()
    model.eval()
    _ = py_bn.eval()

    var xe = make_f32_tensor(TensorShape(3, 2, 6, 6), 555, 1.5)
    var tg = make_f32_tensor(TensorShape(3, 4, 3, 3), 577, 1.0)
    var le = model.forward(xe, tg)[0]
    opt.zero_grad()
    model.backward()

    var py_xe = torch.from_numpy(to_numpy(xe)).clone().requires_grad_(True)
    var py_tg = torch.from_numpy(to_numpy(tg)).clone()
    var py_ye = py_pool(py_act(py_bn(py_conv(py_xe))))
    var py_le = ((py_tg - py_ye) ** 2).mean()
    py_opt.zero_grad()
    _ = py_le.backward()

    assert_almost_equal(
        le, to_tensor(py_le.detach().reshape(1).numpy())[0], atol=1e-4
    )
    assert_view_close_f32(
        model.grad[DType.float32](x_sym),
        to_tensor(py_xe.grad.detach().numpy()),
        atol=1e-4,
    )
    assert_view_close_f32(
        model.grad[DType.float32](bw_sym),
        to_tensor(py_bn.weight.grad.detach().numpy()),
        atol=1e-4,
    )
    assert_view_close_f32(
        model.tensor[DType.float32](rm_sym), rm_before, atol=1e-7
    )
    assert_view_close_f32(
        model.tensor[DType.float32](rv_sym), rv_before, atol=1e-7
    )

    # Verify affine=False forward, grad_x, and running stats vs PyTorch
    comptime g_na = make_bn_noaff_graph()
    comptime na_x_sym = g_na.inputs[0]
    comptime na_rm_sym = g_na.params.symbols[2]
    comptime na_rv_sym = g_na.params.symbols[3]
    var m_na = Model[g_na, DType.float32](inference_only=True)
    var py_bn_na = torch_nn.BatchNorm2d(4, eps=1e-5, momentum=0.2, affine=False)
    _ = py_bn_na.train()
    m_na.train()

    var x_na = make_f32_tensor(TensorShape(3, 4, 3, 3), 601, 1.2)
    var ug_na = make_f32_tensor(TensorShape(3, 4, 3, 3), 613, 0.8)
    var y_na = m_na.inference(x_na)[0].copy()
    m_na.parameters.grads.set_zero()
    m_na.backward(ug_na)

    var py_x_na = torch.from_numpy(to_numpy(x_na)).clone().requires_grad_(True)
    var py_ug_na = torch.from_numpy(to_numpy(ug_na)).clone()
    var py_y_na = py_bn_na(py_x_na)
    _ = py_y_na.backward(py_ug_na)

    assert_close_f32(y_na, to_tensor(py_y_na.detach().numpy()), atol=1e-5)
    assert_view_close_f32(
        m_na.grad[DType.float32](na_x_sym),
        to_tensor(py_x_na.grad.detach().numpy()),
        atol=1e-5,
    )
    assert_view_close_f32(
        m_na.tensor[DType.float32](na_rm_sym),
        to_tensor(py_bn_na.running_mean.detach().numpy()),
        atol=1e-5,
    )
    assert_view_close_f32(
        m_na.tensor[DType.float32](na_rv_sym),
        to_tensor(py_bn_na.running_var.detach().numpy()),
        atol=1e-5,
    )


def make_bn_noaff_graph() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(3, 4, 3, 3), trainable=True)
    var bn = BatchNorm2d(num_features=4, eps=1e-5, momentum=0.2, affine=False)
    g.out(bn(g, x))
    return g^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
