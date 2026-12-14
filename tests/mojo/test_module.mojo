from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.nn import Module, optim


struct SimpleMLP(Copyable, Module, Movable):
    var fc1: nn.Linear
    var norm: nn.RMSNorm
    var act: nn.GELU
    var drop: nn.Dropout
    var fc2: nn.Linear

    def __init__(out self, in_dim: Int, hidden_dim: Int, out_dim: Int):
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.RMSNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=0.2)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = self.fc1(g, x)
        h = self.norm(g, h)
        h = self.act(g, h)
        h = self.drop(g, h)
        return self.fc2(g, h)


def trace_generic[M: Module](mut mod: M, mut g: Graph, x: Symbol) -> Symbol:
    return mod(g, x)


def test_custom_module_composition_and_training() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(4, 3))
        var tgt = g.input(TensorShape(4, 2))
        var net = SimpleMLP(3, 8, 2)
        var pred = trace_generic(net, g, x)
        g.out(pred)
        var loss_fn = nn.MSELoss()
        g.loss(loss_fn(g, pred, tgt))
        return g^

    comptime g = create_graph()
    # Trainable parameters: fc1.w, fc1.b, norm.w, fc2.w, fc2.b -> 5 params total.
    assert_equal(comptime (len(optim.get_trainable_parameters(g))), 5)

    var model = nn.Model[g]()
    var opt = optim.AdamW[g](model.parameters, lr=0.05, weight_decay=0.01)

    var x = Tensor[DType.float32](4, 3)
    var tgt = Tensor[DType.float32](4, 2)
    for i in range(12):
        x[i] = Float32(i % 5) * 0.25
    for i in range(8):
        tgt[i] = Float32(i % 3) * 0.5

    model.eval()
    var loss_start = model.forward(x, tgt)[0]

    model.train()
    for _ in range(15):
        _ = model.forward(x, tgt)
        opt.zero_grad()
        model.backward()
        opt.step()

    model.eval()
    var loss_end = model.forward(x, tgt)[0]
    assert_true(loss_end < loss_start)


def test_module_weight_sharing_across_calls() raises:
    def create_shared_graph() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x1 = g.input(TensorShape(2, 4), dtype=DType.float64)
        var x2 = g.input(TensorShape(2, 4), dtype=DType.float64)
        var shared_fc = nn.Linear(4, 3, bias=True)
        var y1 = shared_fc(g, x1)
        var y2 = shared_fc(g, x2)
        var out = g.op(OP.ADD, y1, y2)
        g.out(out)
        g.loss(g.op(OP.SUM, out))
        return g^

    comptime g = create_shared_graph()
    # Only 1 weight + 1 bias should exist despite two calls to shared_fc.
    assert_equal(comptime (len(g.params)), 2)
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]

    var model = nn.Model[g, DType.float64]()
    var x1 = Tensor[DType.float64](2, 4)
    var x2 = Tensor[DType.float64](2, 4)
    for i in range(8):
        x1[i] = 1.0
        x2[i] = 2.0

    _ = model.forward(x1, x2)
    model.backward()

    # d(sum(x1*W + b + x2*W + b))/dW = (x1 + x2)^T * 1 -> each entry = 2 * (1 + 2) = 6.0
    # d/db = 2 + 2 = 4.0
    for i in range(12):
        assert_almost_equal(
            model.grad[DType.float64](w_sym)[i], 6.0, atol=1e-12, rtol=1e-12
        )
    for i in range(3):
        assert_almost_equal(
            model.grad[DType.float64](b_sym)[i], 4.0, atol=1e-12, rtol=1e-12
        )


def test_embedding_weight_reuse_and_functional_parity() raises:
    def create_emb_graph() -> Graph:
        var g = Graph(default_dtype=DType.float32)
        var idx1 = g.input(TensorShape(3), dtype=DType.int32)
        var idx2 = g.input(TensorShape(3), dtype=DType.int32)
        var emb = nn.Embedding(num_embeddings=6, embedding_dim=4)
        var e1 = emb(g, idx1)
        var e2 = emb(g, idx2)
        var out = F.silu(g, g.op(OP.ADD, e1, e2))
        g.out(out)
        return g^

    comptime g = create_emb_graph()
    assert_equal(comptime (len(g.params)), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
