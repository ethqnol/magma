from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Tensor, TensorShape
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def _from_torch(py_t: PythonObject) raises -> Tensor[DType.float64]:
    var np_arr = py_t.detach().cpu().double().numpy()
    return to_tensor[DType.float64](np_arr)


def test_abs_torch_parity() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(3, 5), trainable=True)
        var y = g.add(g.abs(x), F.abs(g, g.sub(x, 0.5)))
        g.out(y)
        g.compile()
        return g^

    comptime g = create_graph()
    comptime x_sym = g.inputs[0]
    comptime y_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    comptime N = 15
    var x = Tensor[DType.float32](3, 5)
    var ug = Tensor[DType.float32](3, 5)
    var x_vals: List[Float32] = [
        -2.5,
        0.0,
        0.5,
        1.2,
        -0.5,
        3.0,
        -1.0,
        0.25,
        0.75,
        -4.0,
        0.0,
        2.0,
        -0.1,
        0.5,
        1.8,
    ]
    var prng = MersenneTwister(300)
    for i in range(N):
        x[i] = x_vals[i]
        ug[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5

    model.run(x)
    model.backward(ug)

    var torch = Python.import_module("torch")
    var t_x = torch.from_numpy(to_numpy(x)).detach().requires_grad_(True)
    var t_ug = torch.from_numpy(to_numpy(ug))
    var py_y = torch.abs(t_x) + torch.abs(t_x - 0.5)
    py_y.backward(t_ug)

    var y_out = model.tensor(y_sym)
    var py_y_arr = _from_torch(py_y)
    var py_dx = _from_torch(t_x.grad)
    for i in range(N):
        assert_almost_equal(Float64(y_out[i]), py_y_arr[i], atol=1e-5)
        assert_almost_equal(Float64(model.grad(x_sym)[i]), py_dx[i], atol=1e-5)


def test_composite_shorthands_bce_torch_parity() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var e1 = g.input(TensorShape(2, 4), trainable=True)
        var e2 = g.input(TensorShape(2, 4), trainable=True)
        var ctx = g.input(TensorShape(2, 4), trainable=True)
        var y = g.input(TensorShape(2, 4), trainable=False)

        var sum_a = g.add(e1, e2)
        var diff_a = g.sub(e1, e2)
        var abs_a = g.abs(diff_a)
        var neg_a = g.neg(sum_a)
        var feat = g.concat(abs_a, neg_a, ctx, dim=1)
        var logits = g.div(
            g.mul(g.add(g.sub(e1, e2), g.abs(ctx)), 1.5),
            2.0,
        )
        var loss = F.binary_cross_entropy_with_logits(g, logits, y)
        g.out(feat)
        g.loss(loss)
        g.compile()
        return g^

    comptime g = create_graph()
    comptime e1_sym = g.inputs[0]
    comptime e2_sym = g.inputs[1]
    comptime ctx_sym = g.inputs[2]
    comptime feat_sym = g.outputs[0]

    var model = nn.Model[g]()
    var e1 = Tensor[DType.float32](2, 4)
    var e2 = Tensor[DType.float32](2, 4)
    var ctx = Tensor[DType.float32](2, 4)
    var y = Tensor[DType.float32](2, 4)
    var prng = MersenneTwister(42)
    for i in range(8):
        e1[i] = Float32(prng.next() & 0x7FFF) / 16384.0 - 1.0
        e2[i] = Float32(prng.next() & 0x7FFF) / 16384.0 - 1.0
        ctx[i] = Float32(prng.next() & 0x7FFF) / 16384.0 - 1.0
        y[i] = Float32(i % 2)

    var loss_val = model.forward(e1, e2, ctx, y)[0]
    model.parameters.grads.set_zero()
    model.backward()

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_e1 = torch.from_numpy(to_numpy(e1)).detach().requires_grad_(True)
    var t_e2 = torch.from_numpy(to_numpy(e2)).detach().requires_grad_(True)
    var t_ctx = torch.from_numpy(to_numpy(ctx)).detach().requires_grad_(True)
    var t_y = torch.from_numpy(to_numpy(y))

    var py_feat = torch.cat(
        Python.list(torch.abs(t_e1 - t_e2), -(t_e1 + t_e2), t_ctx), dim=1
    )
    var py_logits = (((t_e1 - t_e2) + torch.abs(t_ctx)) * 1.5) / 2.0
    var py_loss = F_torch.binary_cross_entropy_with_logits(py_logits, t_y)
    py_loss.backward()

    var py_loss_f = Float64(to_tensor(py_loss.detach().reshape(1).numpy())[0])
    assert_almost_equal(Float64(loss_val), py_loss_f, atol=1e-5)

    var feat_out = model.tensor(feat_sym)
    var py_feat_arr = _from_torch(py_feat)
    for i in range(24):
        assert_almost_equal(Float64(feat_out[i]), py_feat_arr[i], atol=1e-5)

    var py_de1 = _from_torch(t_e1.grad)
    var py_de2 = _from_torch(t_e2.grad)
    var py_dctx = _from_torch(t_ctx.grad)
    for i in range(8):
        assert_almost_equal(
            Float64(model.grad(e1_sym)[i]), py_de1[i], atol=1e-5
        )
        assert_almost_equal(
            Float64(model.grad(e2_sym)[i]), py_de2[i], atol=1e-5
        )
        assert_almost_equal(
            Float64(model.grad(ctx_sym)[i]), py_dctx[i], atol=1e-5
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
