from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal
from std.utils.numerics import inf, max_finite

from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.params import Param
import magma.nn.functional as F
from magma.nn import (
    CosineAnnealingLR,
    Linear,
    LinearLR,
    MSELoss,
    Model,
    RMSNorm,
    optim,
)
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def make_f64_data(n: Int, seed_val: Int, scale: Float64 = 0.5) -> List[Float64]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float64](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(v * scale)
    return out^


def _torch_dtype[dt: DType](torch: PythonObject) raises -> PythonObject:
    comptime if dt == DType.bfloat16:
        return torch.bfloat16
    elif dt == DType.float64:
        return torch.float64
    return torch.float32


def _from_torch(py_t: PythonObject) raises -> Tensor[DType.float64]:
    var np_arr = py_t.detach().cpu().double().numpy()
    return to_tensor[DType.float64](np_arr)


def check_adamw_torch_parity[dt: DType](atol: Float64) raises:
    comptime D = 5
    comptime H = 7

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(2, D), dtype=dt)
        var tgt = g.input(TensorShape(2, D), dtype=dt)

        var w1r = make_f64_data(D * H, 11, 0.4)
        var b1r = make_f64_data(H, 22, 0.2)
        var w2r = make_f64_data(H * D, 33, 0.4)
        var b2r = make_f64_data(D, 44, 0.2)

        var w1v = List[Scalar[dt]](capacity=D * H)
        var b1v = List[Scalar[dt]](capacity=H)
        var w2v = List[Scalar[dt]](capacity=H * D)
        var b2v = List[Scalar[dt]](capacity=D)
        for i in range(D * H):
            w1v.append(Scalar[dt](w1r[i]))
            w2v.append(Scalar[dt](w2r[i]))
        for i in range(H):
            b1v.append(Scalar[dt](b1r[i]))
        for i in range(D):
            b2v.append(Scalar[dt](b2r[i]))

        var w1 = g.param(
            TensorShape(D, H), init=Param(w1v), dtype=dt, weight_decay=True
        )
        var b1 = g.param(
            TensorShape(H), init=Param(b1v), dtype=dt, weight_decay=False
        )
        var norm_w = g.param(
            TensorShape(H),
            init=Param(List[Scalar[dt]](length=H, fill=Scalar[dt](1.0))),
            dtype=dt,
            weight_decay=False,
        )
        var w2 = g.param(
            TensorShape(H, D), init=Param(w2v), dtype=dt, weight_decay=True
        )
        var b2 = g.param(
            TensorShape(D), init=Param(b2v), dtype=dt, weight_decay=False
        )

        var h = g.op(OP.ADD, g.op(OP.DOT, x, w1), b1)
        h = g.op(OP.RMSNORM, h, norm_w)
        h = F.gelu(g, h)
        var out = g.op(OP.ADD, g.op(OP.DOT, h, w2), b2)
        g.out(out)
        var loss = MSELoss()(g, out, tgt)
        g.loss(loss)
        return g^

    comptime g = create_graph()
    comptime w1_sym = g.params.symbols[0]
    comptime b1_sym = g.params.symbols[1]
    comptime nw_sym = g.params.symbols[2]
    comptime w2_sym = g.params.symbols[3]
    comptime b2_sym = g.params.symbols[4]

    var model = Model[g, dt]()
    var opt = optim.AdamW[g](
        model.parameters,
        lr=1e-2,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.1,
    )

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = _torch_dtype[dt](torch)

    var tw1 = (
        torch.from_numpy(to_numpy(model.tensor[dt](w1_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var tb1 = (
        torch.from_numpy(to_numpy(model.tensor[dt](b1_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var tnw = (
        torch.from_numpy(to_numpy(model.tensor[dt](nw_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var tw2 = (
        torch.from_numpy(to_numpy(model.tensor[dt](w2_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var tb2 = (
        torch.from_numpy(to_numpy(model.tensor[dt](b2_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )

    var decay_group = Python.dict()
    var decay_params = Python.list()
    decay_params.append(tw1)
    decay_params.append(tw2)
    decay_group["params"] = decay_params
    decay_group["weight_decay"] = 0.1

    var no_decay_group = Python.dict()
    var no_decay_params = Python.list()
    no_decay_params.append(tb1)
    no_decay_params.append(tnw)
    no_decay_params.append(tb2)
    no_decay_group["params"] = no_decay_params
    no_decay_group["weight_decay"] = 0.0

    var groups = Python.list()
    groups.append(decay_group)
    groups.append(no_decay_group)

    var py_opt = torch.optim.AdamW(groups, lr=1e-2, eps=1e-8)
    var norm_shape = Python.list()
    norm_shape.append(H)

    for step_idx in range(6):
        var xr = make_f64_data(2 * D, 100 + step_idx, 0.8)
        var tr = make_f64_data(2 * D, 200 + step_idx, 0.8)
        var x_t = Tensor[dt](2, D)
        var tgt_t = Tensor[dt](2, D)
        for i in range(2 * D):
            x_t[i] = Scalar[dt](xr[i])
            tgt_t[i] = Scalar[dt](tr[i])

        var mojo_loss = model.forward(x_t, tgt_t)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        var tx = torch.from_numpy(to_numpy(x_t)).to(py_dt)
        var ttgt = torch.from_numpy(to_numpy(tgt_t)).to(py_dt)
        var py_h = torch.matmul(tx, tw1) + tb1
        py_h = F_torch.rms_norm(py_h, norm_shape, weight=tnw, eps=1e-6)
        py_h = F_torch.gelu(py_h)
        var py_out = torch.matmul(py_h, tw2) + tb2
        var py_loss = F_torch.mse_loss(py_out, ttgt)
        py_opt.zero_grad()
        _ = py_loss.backward()
        py_opt.step()

        assert_almost_equal(
            Float64(mojo_loss),
            Float64(py=py_loss.item()),
            atol=atol,
            rtol=atol,
        )

    var ref_w1 = _from_torch(tw1)
    var ref_b1 = _from_torch(tb1)
    var ref_nw = _from_torch(tnw)
    var ref_w2 = _from_torch(tw2)
    var ref_b2 = _from_torch(tb2)

    for i in range(D * H):
        assert_almost_equal(
            Float64(model.tensor[dt](w1_sym)[i]),
            ref_w1[i],
            atol=atol,
            rtol=atol,
        )
        assert_almost_equal(
            Float64(model.tensor[dt](w2_sym)[i]),
            ref_w2[i],
            atol=atol,
            rtol=atol,
        )
    for i in range(H):
        assert_almost_equal(
            Float64(model.tensor[dt](b1_sym)[i]),
            ref_b1[i],
            atol=atol,
            rtol=atol,
        )
        assert_almost_equal(
            Float64(model.tensor[dt](nw_sym)[i]),
            ref_nw[i],
            atol=atol,
            rtol=atol,
        )
    for i in range(D):
        assert_almost_equal(
            Float64(model.tensor[dt](b2_sym)[i]),
            ref_b2[i],
            atol=atol,
            rtol=atol,
        )


def test_adamw_torch_parity() raises:
    check_adamw_torch_parity[DType.float32](1e-5)
    check_adamw_torch_parity[DType.float64](1e-11)


def check_sgd_torch_parity(
    momentum: Float64, dampening: Float64, weight_decay: Float64, nesterov: Bool
) raises:
    comptime D = 6

    def create_graph() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.input(TensorShape(2, D), dtype=DType.float64)
        var w = g.param(
            TensorShape(D, D),
            init=Param(make_f64_data(D * D, 71, 0.5)),
            dtype=DType.float64,
            weight_decay=True,
        )
        var b = g.param(
            TensorShape(D),
            init=Param(make_f64_data(D, 72, 0.5)),
            dtype=DType.float64,
            weight_decay=False,
        )
        var y = g.op(OP.ADD, g.op(OP.DOT, x, w), b)
        var loss = g.op(OP.MEAN, g.op(OP.MUL, y, y))
        g.out(y)
        g.loss(loss)
        return g^

    comptime g = create_graph()
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]

    var model = Model[g, DType.float64]()
    var opt = optim.SGD[g](
        model.parameters,
        lr=0.05,
        momentum=momentum,
        dampening=dampening,
        weight_decay=weight_decay,
        nesterov=nesterov,
    )

    var torch = Python.import_module("torch")
    var tw = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](w_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )
    var tb = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](b_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )

    var decay_group = Python.dict()
    var dp = Python.list()
    dp.append(tw)
    decay_group["params"] = dp
    decay_group["weight_decay"] = weight_decay

    var no_decay_group = Python.dict()
    var ndp = Python.list()
    ndp.append(tb)
    no_decay_group["params"] = ndp
    no_decay_group["weight_decay"] = 0.0

    var groups = Python.list()
    groups.append(decay_group)
    groups.append(no_decay_group)

    var py_opt = torch.optim.SGD(
        groups,
        lr=0.05,
        momentum=momentum,
        dampening=dampening,
        nesterov=nesterov,
    )

    for step_idx in range(5):
        var xr = make_f64_data(2 * D, 300 + step_idx, 0.7)
        var x_t = Tensor[DType.float64](2, D)
        for i in range(2 * D):
            x_t[i] = xr[i]

        _ = model.forward(x_t)
        opt.zero_grad()
        model.backward()
        opt.step()

        var tx = torch.from_numpy(to_numpy(x_t))
        var py_y = torch.matmul(tx, tw) + tb
        var py_loss = (py_y * py_y).mean()
        py_opt.zero_grad()
        _ = py_loss.backward()
        py_opt.step()

    var ref_w = _from_torch(tw)
    var ref_b = _from_torch(tb)
    for i in range(D * D):
        assert_almost_equal(
            model.tensor[DType.float64](w_sym)[i],
            ref_w[i],
            atol=1e-11,
            rtol=1e-11,
        )
    for i in range(D):
        assert_almost_equal(
            model.tensor[DType.float64](b_sym)[i],
            ref_b[i],
            atol=1e-11,
            rtol=1e-11,
        )


def test_sgd_torch_parity() raises:
    check_sgd_torch_parity(0.0, 0.0, 0.1, False)
    check_sgd_torch_parity(0.9, 0.3, 0.05, False)
    check_sgd_torch_parity(0.9, 0.0, 0.05, True)


def test_clip_grad_norm_torch_parity() raises:
    comptime N1 = 7
    comptime N2 = 5

    def create_graph() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.input(TensorShape(N1), dtype=DType.float64)
        var w1 = g.param(
            TensorShape(N1),
            init=Param(List[Float64](length=N1, fill=1.0)),
            dtype=DType.float64,
        )
        var w2 = g.param(
            TensorShape(N2),
            init=Param(List[Float64](length=N2, fill=1.0)),
            dtype=DType.float64,
        )
        var y = g.op(OP.ADD, x, w1)
        g.out(y)
        g.loss(g.op(OP.ADD, g.op(OP.SUM, y), g.op(OP.SUM, w2)))
        return g^

    comptime g = create_graph()
    comptime w1_sym = g.params.symbols[0]
    comptime w2_sym = g.params.symbols[1]

    var torch = Python.import_module("torch")
    var g1_vals = make_f64_data(N1, 501, 4.0)
    var g2_vals = make_f64_data(N2, 502, 4.0)

    var norm_types = List[Float64]()
    norm_types.append(2.0)
    norm_types.append(1.0)
    norm_types.append(inf[DType.float64]())

    for k in range(len(norm_types)):
        var nt = norm_types[k]
        var model = Model[g, DType.float64]()
        var t1 = Tensor[DType.float64](N1)
        var t2 = Tensor[DType.float64](N2)
        for i in range(N1):
            model.parameters.grads.mut_view[DType.float64](w1_sym)[i] = g1_vals[
                i
            ]
            t1[i] = g1_vals[i]
        for i in range(N2):
            model.parameters.grads.mut_view[DType.float64](w2_sym)[i] = g2_vals[
                i
            ]
            t2[i] = g2_vals[i]

        var mojo_norm = optim.clip_grad_norm[g](
            model.parameters, max_norm=1.5, norm_type=nt
        )

        var p1 = torch.zeros(N1, dtype=torch.float64, requires_grad=True)
        var p2 = torch.zeros(N2, dtype=torch.float64, requires_grad=True)
        p1.grad = torch.from_numpy(to_numpy(t1)).clone()
        p2.grad = torch.from_numpy(to_numpy(t2)).clone()
        var plist = Python.list()
        plist.append(p1)
        plist.append(p2)
        var py_norm = torch.nn.utils.clip_grad_norm_(
            plist, max_norm=1.5, norm_type=nt
        )

        assert_almost_equal(
            mojo_norm, Float64(py=py_norm.item()), atol=1e-11, rtol=1e-11
        )
        var ref_g1 = _from_torch(p1.grad)
        var ref_g2 = _from_torch(p2.grad)
        for i in range(N1):
            assert_almost_equal(
                model.grad[DType.float64](w1_sym)[i],
                ref_g1[i],
                atol=1e-11,
                rtol=1e-11,
            )
        for i in range(N2):
            assert_almost_equal(
                model.grad[DType.float64](w2_sym)[i],
                ref_g2[i],
                atol=1e-11,
                rtol=1e-11,
            )


def test_schedulers_torch_parity() raises:
    comptime g = Graph()
    var torch = Python.import_module("torch")
    var p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    var plist = Python.list()
    plist.append(p)

    # LinearLR parity
    var py_opt1 = torch.optim.SGD(plist, lr=0.1)
    var py_lin = torch.optim.lr_scheduler.LinearLR(
        py_opt1, start_factor=0.2, end_factor=1.0, total_iters=6
    )
    var mojo_lin = LinearLR(
        base_lr=0.1, start_factor=0.2, end_factor=1.0, total_iters=6
    )
    for step_idx in range(12):
        var py_lr = Float64(py=py_lin.get_last_lr()[0])
        assert_almost_equal(
            mojo_lin.lr_at(step_idx), py_lr, atol=1e-12, rtol=1e-12
        )
        _ = py_opt1.step()
        _ = py_lin.step()

    # CosineAnnealingLR parity
    var py_opt2 = torch.optim.SGD(plist, lr=0.1)
    var py_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        py_opt2, T_max=8, eta_min=0.005
    )
    var mojo_cos = CosineAnnealingLR(base_lr=0.1, t_max=8, eta_min=0.005)
    for step_idx in range(15):
        var py_lr = Float64(py=py_cos.get_last_lr()[0])
        assert_almost_equal(
            mojo_cos.lr_at(step_idx), py_lr, atol=1e-12, rtol=1e-12
        )
        _ = py_opt2.step()
        _ = py_cos.step()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
