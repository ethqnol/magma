from std.python import Python, PythonObject
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.nn import optim
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def _from_torch(py_t: PythonObject) raises -> Tensor[DType.float64]:
    var np_arr = py_t.detach().cpu().double().numpy()
    return to_tensor[DType.float64](np_arr)


def test_tied_lm_head_and_sdpa_glue_ops_torch_parity() raises:
    comptime B = 2
    comptime T = 5
    comptime H = 2
    comptime D_HEAD = 4
    comptime D = H * D_HEAD
    comptime V = 11

    def build_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(B, T, D), trainable=True)
        var wte = g.input(TensorShape(V, D), trainable=True)
        var tgt = g.input(TensorShape(B, T, V))

        var perm = AttributeVector(Attribute("axes", TensorShape(0, 2, 1, 3)))
        var hd = AttributeVector(
            Attribute("shape", TensorShape(B, T, H, D_HEAD))
        )
        var q = g.op(
            OP.TRANSPOSE, g.op(OP.RESHAPE, x, attributes=hd), attributes=perm
        )
        var k = g.op(
            OP.TRANSPOSE, g.op(OP.RESHAPE, x, attributes=hd), attributes=perm
        )
        var v = g.op(
            OP.TRANSPOSE, g.op(OP.RESHAPE, x, attributes=hd), attributes=perm
        )
        var ctx = F.scaled_dot_product_attention(g, q, k, v, is_causal=True)
        var ctx_m = g.op(
            OP.RESHAPE,
            g.op(OP.TRANSPOSE, ctx, attributes=perm),
            attributes=AttributeVector(
                Attribute("shape", TensorShape(B, T, D))
            ),
        )
        # Tied LM head: TRANSPOSE(wte) -> DOT fuses to transpose_b=1.
        var wt = g.op(OP.TRANSPOSE, wte)
        var logits = g.op(OP.DOT, ctx_m, wt)
        g.out(logits)
        g.loss(F.mse_loss(g, logits, tgt))
        g.compile()
        return g^

    comptime g = build_graph()
    comptime x_sym = g.inputs[0]
    comptime w_sym = g.inputs[1]
    assert_true(g.compile_stats.fused_ops >= 3)
    assert_true(g.compile_stats.reused_buffers > 0)

    var model = nn.Model[g]()
    var prng = MersenneTwister(2026)
    var x = Tensor[DType.float32](B, T, D)
    var wte = Tensor[DType.float32](V, D)
    var tgt = Tensor[DType.float32](B, T, V)
    for i in range(B * T * D):
        x[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(V * D):
        wte[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(B * T * V):
        tgt[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5

    var l_m = model.forward(x, wte, tgt)[0]
    model.parameters.grads.set_zero()
    model.backward()

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_x = torch.from_numpy(to_numpy(x)).detach().requires_grad_(True)
    var t_w = torch.from_numpy(to_numpy(wte)).detach().requires_grad_(True)
    var t_tgt = torch.from_numpy(to_numpy(tgt))

    var qkv = t_x.view(B, T, H, D_HEAD).transpose(1, 2)
    var py_ctx = F_torch.scaled_dot_product_attention(
        qkv, qkv, qkv, is_causal=True
    )
    var py_ctx_m = py_ctx.transpose(1, 2).contiguous().view(B, T, D)
    var py_logits = torch.matmul(py_ctx_m, t_w.t())
    var py_loss = F_torch.mse_loss(py_logits, t_tgt)
    py_loss.backward()

    var py_loss_f = Float64(to_tensor(py_loss.detach().reshape(1).numpy())[0])
    assert_almost_equal(Float64(l_m), py_loss_f, atol=1e-5)

    var py_dx = _from_torch(t_x.grad)
    var py_dw = _from_torch(t_w.grad)
    for i in range(B * T * D):
        assert_almost_equal(Float64(model.grad(x_sym)[i]), py_dx[i], atol=1e-4)
    for i in range(V * D):
        assert_almost_equal(Float64(model.grad(w_sym)[i]), py_dw[i], atol=1e-4)


def test_fused_dot_add_transpose_b_adamw_torch_parity() raises:
    comptime M = 6
    comptime K = 10
    comptime N = 13

    def build_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(M, K), trainable=True)
        var tgt = g.input(TensorShape(M, N))
        var prng = MersenneTwister(99)
        var w_vals = List[Float32](capacity=N * K)
        var b_vals = List[Float32](capacity=N)
        for _ in range(N * K):
            w_vals.append(Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5)
        for _ in range(N):
            b_vals.append(Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5)
        var w = g.param(TensorShape(N, K), init=Param(w_vals))
        var b = g.param(TensorShape(N), init=Param(b_vals), weight_decay=False)
        var y = g.op(OP.ADD, g.op(OP.DOT, x, g.op(OP.TRANSPOSE, w)), b)
        g.out(y)
        g.loss(F.mse_loss(g, y, tgt))
        g.compile()
        return g^

    comptime g = build_graph()
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]
    comptime n0_op = g.nodes[0].operator
    comptime n0_tb = g.nodes[0].attributes["transpose_b"].value().to_int()
    assert_equal(g.compile_stats.fused_ops, 2)
    assert_true(n0_op == OP.DOT_ADD)
    assert_true(n0_tb == 1)

    var model = nn.Model[g]()
    var opt = optim.AdamW[g](model.parameters, lr=0.01, weight_decay=0.01)

    var x = Tensor[DType.float32](M, K)
    var tgt = Tensor[DType.float32](M, N)
    var prng = MersenneTwister(55)
    for i in range(M * K):
        x[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5
    for i in range(M * N):
        tgt[i] = Float32(prng.next() & 0x7FFF) / 32768.0 - 0.5

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_x = torch.from_numpy(to_numpy(x))
    var t_tgt = torch.from_numpy(to_numpy(tgt))
    var t_w = torch.nn.Parameter(
        torch.from_numpy(to_numpy(model.tensor(w_sym).to_tensor())).clone()
    )
    var t_b = torch.nn.Parameter(
        torch.from_numpy(to_numpy(model.tensor(b_sym).to_tensor())).clone()
    )
    var grp1 = Python.dict()
    grp1["params"] = Python.list(t_w)
    grp1["weight_decay"] = 0.01
    var grp2 = Python.dict()
    grp2["params"] = Python.list(t_b)
    grp2["weight_decay"] = 0.0
    var py_opt = torch.optim.AdamW(Python.list(grp1, grp2), lr=0.01)

    for _ in range(3):
        var l_m = model.forward(x, tgt)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        py_opt.zero_grad()
        var py_y = F_torch.linear(t_x, t_w, t_b)
        var py_loss = F_torch.mse_loss(py_y, t_tgt)
        py_loss.backward()
        py_opt.step()

        var py_loss_f = Float64(
            to_tensor(py_loss.detach().reshape(1).numpy())[0]
        )
        assert_almost_equal(Float64(l_m), py_loss_f, atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
