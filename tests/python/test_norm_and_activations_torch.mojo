from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal
from std.utils.numerics import max_finite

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
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def make_f64_data(n: Int, seed_val: Int, scale: Float64 = 0.5) -> List[Float64]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float64](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(v * scale)
    return out^


def make_f32_data(n: Int, seed_val: Int, scale: Float64 = 0.5) -> List[Float32]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float32](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(Float32(v * scale))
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


def check_activation_torch_parity[
    dt: DType, kind: String, approx: String
](atol: Float64) raises:
    comptime shape = TensorShape(2, 3, 7)

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var raw = make_f64_data(42, 17, 1.5)
        var init_v = List[Scalar[dt]](capacity=42)
        for i in range(42):
            init_v.append(Scalar[dt](raw[i]))
        var x = g.param(shape, init=Param(init_v), dtype=dt)
        var y: Symbol
        if kind == "silu":
            y = F.silu(g, x)
        else:
            y = F.gelu(g, x, approximate=approx)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime y_sym = g.outputs[0]
    var model = Model[g, dt](inference_only=True)

    var ug = Tensor[dt](shape)
    var ug_vals = make_f64_data(42, 99, 1.0)
    for i in range(42):
        ug[i] = Scalar[dt](ug_vals[i])

    model.run()
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = _torch_dtype[dt](torch)
    var py_x_src = model.tensor[dt](x_sym).to_tensor()
    var t_x = (
        torch.from_numpy(to_numpy(py_x_src))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var t_ug = torch.from_numpy(to_numpy(ug)).to(py_dt)

    var py_y: PythonObject
    comptime if kind == "silu":
        py_y = F_torch.silu(t_x)
    else:
        py_y = F_torch.gelu(t_x, approximate=approx)
    _ = py_y.backward(t_ug)

    var mojo_y = model.tensor[dt](y_sym)
    var mojo_dx = model.grad[dt](x_sym)
    var ref_y = _from_torch(py_y)
    var ref_dx = _from_torch(t_x.grad)

    for i in range(42):
        assert_almost_equal(
            Float64(mojo_y[i]), Float64(ref_y[i]), atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_dx[i]), Float64(ref_dx[i]), atol=atol, rtol=atol
        )


def test_silu_and_gelu_torch_parity() raises:
    check_activation_torch_parity[DType.float32, "silu", "none"](1e-5)
    check_activation_torch_parity[DType.float64, "silu", "none"](1e-10)
    check_activation_torch_parity[DType.bfloat16, "silu", "none"](5e-2)

    check_activation_torch_parity[DType.float32, "gelu", "none"](1e-5)
    check_activation_torch_parity[DType.float64, "gelu", "none"](1e-10)
    check_activation_torch_parity[DType.bfloat16, "gelu", "none"](5e-2)

    check_activation_torch_parity[DType.float32, "gelu", "tanh"](1e-5)
    check_activation_torch_parity[DType.float64, "gelu", "tanh"](1e-10)
    check_activation_torch_parity[DType.bfloat16, "gelu", "tanh"](5e-2)


def check_layernorm_torch_parity[
    dt: DType, shape: TensorShape
](atol: Float64) raises:
    comptime n_elem = shape.num_elements()
    comptime d_dim = shape[shape.rank() - 1]

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var xr = make_f64_data(n_elem, 123, 1.2)
        var wr = make_f64_data(d_dim, 456, 0.8)
        var br = make_f64_data(d_dim, 789, 0.5)
        var xv = List[Scalar[dt]](capacity=n_elem)
        var wv = List[Scalar[dt]](capacity=d_dim)
        var bv = List[Scalar[dt]](capacity=d_dim)
        for i in range(n_elem):
            xv.append(Scalar[dt](xr[i]))
        for d in range(d_dim):
            wv.append(Scalar[dt](wr[d] + 1.0))
            bv.append(Scalar[dt](br[d]))
        var x = g.param(shape, init=Param(xv), dtype=dt)
        var w = g.param(TensorShape(d_dim), init=Param(wv), dtype=dt)
        var b = g.param(TensorShape(d_dim), init=Param(bv), dtype=dt)
        var y = g.op(OP.LAYERNORM, x, w, b)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime w_sym = g.params.symbols[1]
    comptime b_sym = g.params.symbols[2]
    comptime y_sym = g.outputs[0]
    var model = Model[g, dt](inference_only=True)

    var ug = Tensor[dt](shape)
    var ugr = make_f64_data(n_elem, 321, 1.0)
    for i in range(n_elem):
        ug[i] = Scalar[dt](ugr[i])

    model.run()
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = _torch_dtype[dt](torch)
    var mx = model.tensor[dt](x_sym).to_tensor()
    var mw = model.tensor[dt](w_sym).to_tensor()
    var mb = model.tensor[dt](b_sym).to_tensor()
    var t_x = (
        torch.from_numpy(to_numpy(mx)).to(py_dt).detach().requires_grad_(True)
    )
    var t_w = (
        torch.from_numpy(to_numpy(mw)).to(py_dt).detach().requires_grad_(True)
    )
    var t_b = (
        torch.from_numpy(to_numpy(mb)).to(py_dt).detach().requires_grad_(True)
    )
    var t_ug = torch.from_numpy(to_numpy(ug)).to(py_dt)

    var norm_shape = Python.list()
    norm_shape.append(d_dim)
    var py_y = F_torch.layer_norm(
        t_x, norm_shape, weight=t_w, bias=t_b, eps=1e-5
    )
    _ = py_y.backward(t_ug)

    var ref_y = _from_torch(py_y)
    var ref_dx = _from_torch(t_x.grad)
    var ref_dw = _from_torch(t_w.grad)
    var ref_db = _from_torch(t_b.grad)

    var mojo_y = model.tensor[dt](y_sym)
    var mojo_dx = model.grad[dt](x_sym)
    var mojo_dw = model.grad[dt](w_sym)
    var mojo_db = model.grad[dt](b_sym)

    for i in range(n_elem):
        assert_almost_equal(
            Float64(mojo_y[i]), Float64(ref_y[i]), atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_dx[i]), Float64(ref_dx[i]), atol=atol, rtol=atol
        )
    for d in range(d_dim):
        assert_almost_equal(
            Float64(mojo_dw[d]), Float64(ref_dw[d]), atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_db[d]), Float64(ref_db[d]), atol=atol, rtol=atol
        )


def test_layernorm_torch_parity() raises:
    check_layernorm_torch_parity[DType.float32, TensorShape(3, 7)](1e-5)
    check_layernorm_torch_parity[DType.float64, TensorShape(3, 7)](1e-10)
    check_layernorm_torch_parity[DType.bfloat16, TensorShape(3, 7)](5e-2)
    check_layernorm_torch_parity[DType.float32, TensorShape(2, 4, 5)](1e-5)
    check_layernorm_torch_parity[DType.float64, TensorShape(2, 4, 5)](1e-10)
    check_layernorm_torch_parity[DType.bfloat16, TensorShape(2, 4, 5)](5e-2)


def check_rmsnorm_torch_parity[
    dt: DType, shape: TensorShape
](atol: Float64) raises:
    comptime n_elem = shape.num_elements()
    comptime d_dim = shape[shape.rank() - 1]

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var xr = make_f64_data(n_elem, 246, 1.2)
        var wr = make_f64_data(d_dim, 357, 0.8)
        var xv = List[Scalar[dt]](capacity=n_elem)
        var wv = List[Scalar[dt]](capacity=d_dim)
        for i in range(n_elem):
            xv.append(Scalar[dt](xr[i]))
        for d in range(d_dim):
            wv.append(Scalar[dt](wr[d] + 1.0))
        var x = g.param(shape, init=Param(xv), dtype=dt)
        var w = g.param(TensorShape(d_dim), init=Param(wv), dtype=dt)
        var y = g.op(OP.RMSNORM, x, w)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime w_sym = g.params.symbols[1]
    comptime y_sym = g.outputs[0]
    var model = Model[g, dt](inference_only=True)

    var ug = Tensor[dt](shape)
    var ugr = make_f64_data(n_elem, 654, 1.0)
    for i in range(n_elem):
        ug[i] = Scalar[dt](ugr[i])

    model.run()
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = _torch_dtype[dt](torch)
    var mx = model.tensor[dt](x_sym).to_tensor()
    var mw = model.tensor[dt](w_sym).to_tensor()
    var t_x = (
        torch.from_numpy(to_numpy(mx)).to(py_dt).detach().requires_grad_(True)
    )
    var t_w = (
        torch.from_numpy(to_numpy(mw)).to(py_dt).detach().requires_grad_(True)
    )
    var t_ug = torch.from_numpy(to_numpy(ug)).to(py_dt)

    var norm_shape = Python.list()
    norm_shape.append(d_dim)
    var py_y = F_torch.rms_norm(t_x, norm_shape, weight=t_w, eps=1e-6)
    _ = py_y.backward(t_ug)

    var ref_y = _from_torch(py_y)
    var ref_dx = _from_torch(t_x.grad)
    var ref_dw = _from_torch(t_w.grad)

    var mojo_y = model.tensor[dt](y_sym)
    var mojo_dx = model.grad[dt](x_sym)
    var mojo_dw = model.grad[dt](w_sym)

    for i in range(n_elem):
        assert_almost_equal(
            Float64(mojo_y[i]), Float64(ref_y[i]), atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_dx[i]), Float64(ref_dx[i]), atol=atol, rtol=atol
        )
    for d in range(d_dim):
        assert_almost_equal(
            Float64(mojo_dw[d]), Float64(ref_dw[d]), atol=atol, rtol=atol
        )


def test_rmsnorm_torch_parity() raises:
    check_rmsnorm_torch_parity[DType.float32, TensorShape(3, 7)](1e-5)
    check_rmsnorm_torch_parity[DType.float64, TensorShape(3, 7)](1e-10)
    check_rmsnorm_torch_parity[DType.bfloat16, TensorShape(3, 7)](5e-2)
    check_rmsnorm_torch_parity[DType.float32, TensorShape(2, 4, 5)](1e-5)
    check_rmsnorm_torch_parity[DType.float64, TensorShape(2, 4, 5)](1e-10)
    check_rmsnorm_torch_parity[DType.bfloat16, TensorShape(2, 4, 5)](5e-2)


def test_pre_norm_swiglu_block_adam_torch_parity() raises:
    comptime D = 4
    comptime H = 6
    comptime w_gate_init = make_f32_data(D * H, 10)
    comptime w_up_init = make_f32_data(D * H, 20)
    comptime w_down_init = make_f32_data(H * D, 30)

    def create_block() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 3, D))
        var tgt = g.input(TensorShape(2, 3, D))

        var rms_w = g.param(
            TensorShape(D),
            init=Param(List[Float32](length=D, fill=Float32(1.0))),
            weight_decay=False,
        )
        var xn = g.op(OP.RMSNORM, x, rms_w)

        var w_gate = g.param(
            TensorShape(D, H), init=Param(materialize[w_gate_init]())
        )
        var w_up = g.param(
            TensorShape(D, H), init=Param(materialize[w_up_init]())
        )
        var w_down = g.param(
            TensorShape(H, D), init=Param(materialize[w_down_init]())
        )

        var gate = F.silu(g, g.op(OP.DOT, xn, w_gate))
        var up = g.op(OP.DOT, xn, w_up)
        var ff = g.op(OP.DOT, g.op(OP.MUL, gate, up), w_down)

        var ln_w = g.param(
            TensorShape(D),
            init=Param(List[Float32](length=D, fill=Float32(1.0))),
            weight_decay=False,
        )
        var ln_b = g.param(
            TensorShape(D),
            init=Param(List[Float32](length=D, fill=Float32(0.0))),
            weight_decay=False,
        )
        var y = g.op(OP.LAYERNORM, g.op(OP.ADD, x, ff), ln_w, ln_b)
        var loss = MSELoss()(g, y, tgt)
        g.out(y)
        g.loss(loss)
        return g^

    comptime g = create_block()
    comptime rms_sym = g.params.symbols[0]
    comptime wg_sym = g.params.symbols[1]
    comptime wu_sym = g.params.symbols[2]
    comptime wd_sym = g.params.symbols[3]
    comptime lnw_sym = g.params.symbols[4]
    comptime lnb_sym = g.params.symbols[5]

    var model = Model[g]()
    comptime lr: Float64 = 0.01
    var opt = optim.Adam[g](model.parameters, lr=lr)

    var x = Tensor[DType.float32](2, 3, D)
    var tgt = Tensor[DType.float32](2, 3, D)
    for i in range(24):
        x[i] = Float32((i % 7) - 3) * 0.35
        tgt[i] = Float32((i % 5) - 2) * 0.25

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_x = torch.from_numpy(to_numpy(x))
    var t_tgt = torch.from_numpy(to_numpy(tgt))
    var t_rms = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](rms_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_wg = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](wg_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_wu = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](wu_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_wd = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](wd_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_lnw = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](lnw_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_lnb = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](lnb_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var py_opt = torch.optim.Adam(
        [t_rms, t_wg, t_wu, t_wd, t_lnw, t_lnb], lr=lr
    )
    var norm_shape = Python.list()
    norm_shape.append(D)

    for _ in range(5):
        var m_loss = model.forward(x, tgt)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        var py_xn = F_torch.rms_norm(t_x, norm_shape, weight=t_rms, eps=1e-6)
        var py_ff = torch.matmul(
            F_torch.silu(torch.matmul(py_xn, t_wg)) * torch.matmul(py_xn, t_wu),
            t_wd,
        )
        var py_y = F_torch.layer_norm(
            t_x + py_ff, norm_shape, weight=t_lnw, bias=t_lnb, eps=1e-5
        )
        var py_loss = F_torch.mse_loss(py_y, t_tgt)
        _ = py_opt.zero_grad()
        _ = py_loss.backward()
        _ = py_opt.step()

        assert_almost_equal(
            Float64(m_loss), Float64(py=py_loss.item()), atol=1e-5, rtol=1e-5
        )

    var py_wd = to_tensor[DType.float32](t_wd.detach().cpu().numpy())
    var m_wd = model.tensor[DType.float32](wd_sym)
    for i in range(H * D):
        assert_almost_equal(m_wd[i], py_wd[i], atol=1e-5, rtol=1e-5)

    # Exercise nn.SwiGLU API directly as well.
    def create_swiglu_helper() -> Graph:
        var sg = Graph()
        var sx = sg.input(TensorShape(2, 3, D))
        var swiglu = SwiGLU(H)
        _ = swiglu(sg, sx)
        return sg^

    comptime _sg = create_swiglu_helper()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
