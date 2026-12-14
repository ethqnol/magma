from std.python import Python
from std.testing import TestSuite, assert_almost_equal
from std.utils.numerics import max_finite

from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.params import Param
import magma.nn.functional as F
from magma.nn import MSELoss, Model, optim
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def make_f64_weights(n: Int, seed_val: Int) -> List[Float64]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float64](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(v * 0.2)
    return out^


def make_bf16_weights(n: Int, seed_val: Int) -> List[BFloat16]:
    var prng = MersenneTwister(seed_val)
    var out = List[BFloat16](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(BFloat16(v * 0.25))
    return out^


def test_float64_mlp_adam_torch_parity() raises:
    comptime w1_init = make_f64_weights(4 * 6, 11)
    comptime b1_init = make_f64_weights(6, 22)
    comptime w2_init = make_f64_weights(6 * 2, 33)
    comptime b2_init = make_f64_weights(2, 44)

    def create_mlp() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.input(TensorShape(5, 4))
        var y = g.input(TensorShape(5, 2))
        var w1 = g.param(TensorShape(4, 6), init=Param(materialize[w1_init]()))
        var b1 = g.param(TensorShape(6), init=Param(materialize[b1_init]()))
        var w2 = g.param(TensorShape(6, 2), init=Param(materialize[w2_init]()))
        var b2 = g.param(TensorShape(2), init=Param(materialize[b2_init]()))

        var h = F.relu(g, g.op(OP.ADD, g.op(OP.DOT, x, w1), b1))
        var pred = g.op(OP.ADD, g.op(OP.DOT, h, w2), b2)
        var loss = MSELoss()(g, pred, y)
        g.out(pred)
        g.loss(loss)
        return g^

    comptime graph = create_mlp()
    comptime w1_sym = graph.params.symbols[0]
    comptime b1_sym = graph.params.symbols[1]
    comptime w2_sym = graph.params.symbols[2]
    comptime b2_sym = graph.params.symbols[3]
    var model = Model[graph, DType.float64]()
    comptime lr: Float64 = 0.01
    var opt = optim.Adam[graph](model.parameters, lr=lr)

    var x = Tensor[DType.float64](5, 4)
    var y = Tensor[DType.float64](5, 2)
    for i in range(x.num_elements()):
        x[i] = Float64((i % 7) - 3) * 0.3
    for i in range(y.num_elements()):
        y[i] = Float64((i % 5) - 2) * 0.4

    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    var t_x = torch.from_numpy(to_numpy(x))
    var t_y = torch.from_numpy(to_numpy(y))
    var t_w1 = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](w1_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_b1 = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](b1_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_w2 = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](w2_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_b2 = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](b2_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var py_opt = torch.optim.Adam([t_w1, t_b1, t_w2, t_b2], lr=lr)

    for _ in range(5):
        var mojo_loss = model.forward(x, y)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        var py_h = F.relu(torch.matmul(t_x, t_w1) + t_b1)
        var py_pred = torch.matmul(py_h, t_w2) + t_b2
        var py_loss = F.mse_loss(py_pred, t_y)
        _ = py_opt.zero_grad()
        _ = py_loss.backward()
        _ = py_opt.step()

        assert_almost_equal(
            mojo_loss,
            Float64(py=py_loss.item()),
            atol=1e-10,
            rtol=1e-10,
        )

    var py_w2 = to_tensor[DType.float64](t_w2.detach().cpu().numpy())
    var mojo_w2 = model.tensor[DType.float64](w2_sym)
    for i in range(py_w2.num_elements()):
        assert_almost_equal(mojo_w2[i], py_w2[i], atol=1e-10, rtol=1e-10)


def test_bfloat16_cast_linear_torch_parity() raises:
    comptime w_init = make_bf16_weights(4 * 3, 77)
    comptime b_init = make_bf16_weights(3, 88)

    def create_graph() -> Graph:
        var g = Graph(default_dtype=DType.bfloat16)
        var x = g.input(TensorShape(3, 4), dtype=DType.bfloat16)
        var y = g.input(TensorShape(3, 3), dtype=DType.float32)
        var w = g.param(
            TensorShape(4, 3),
            init=Param(materialize[w_init]()),
            dtype=DType.bfloat16,
        )
        var b = g.param(
            TensorShape(3),
            init=Param(materialize[b_init]()),
            dtype=DType.bfloat16,
        )
        var lin = g.op(OP.ADD, g.op(OP.DOT, x, w), b)
        var logits_f32 = g.cast(lin, DType.float32)
        var loss = MSELoss()(g, logits_f32, y)
        g.out(logits_f32)
        g.loss(loss)
        return g^

    comptime graph = create_graph()
    comptime w_sym = graph.params.symbols[0]
    comptime b_sym = graph.params.symbols[1]
    var model = Model[graph]()

    var x = Tensor[DType.bfloat16](3, 4)
    for i in range(x.num_elements()):
        x[i] = BFloat16(Float64((i % 5) - 2) * 0.5)
    var y = Tensor[DType.float32](3, 3)
    for i in range(y.num_elements()):
        y[i] = Float32((i % 4) - 1) * 0.25

    var mojo_loss = model.forward(x, y)[0]
    model.backward()

    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    var t_x = torch.from_numpy(to_numpy(x)).to(torch.bfloat16)
    var t_y = torch.from_numpy(to_numpy(y))
    var t_w = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.bfloat16](w_sym).to_tensor())
        )
        .to(torch.bfloat16)
        .detach()
        .requires_grad_(True)
    )
    var t_b = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.bfloat16](b_sym).to_tensor())
        )
        .to(torch.bfloat16)
        .detach()
        .requires_grad_(True)
    )

    var py_lin = torch.matmul(t_x, t_w) + t_b
    var py_loss = F.mse_loss(py_lin.float(), t_y)
    _ = py_loss.backward()

    assert_almost_equal(
        mojo_loss, Float32(py=py_loss.item()), atol=1e-2, rtol=1e-2
    )

    var py_dw = to_tensor[DType.float32](
        t_w.grad.float().detach().cpu().numpy()
    )
    var py_db = to_tensor[DType.float32](
        t_b.grad.float().detach().cpu().numpy()
    )
    var mojo_dw = model.grad[DType.bfloat16](w_sym)
    var mojo_db = model.grad[DType.bfloat16](b_sym)

    for i in range(py_dw.num_elements()):
        assert_almost_equal(Float32(mojo_dw[i]), py_dw[i], atol=5e-2, rtol=5e-2)
    for i in range(py_db.num_elements()):
        assert_almost_equal(Float32(mojo_db[i]), py_db[i], atol=5e-2, rtol=5e-2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
