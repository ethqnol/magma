from std.math import isnan
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)
from std.utils.numerics import isinf

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.params import Param
from magma.nn import Module, optim


def check_rope_invariants[dt: DType](atol: Float64) raises:
    comptime B = 2
    comptime H = 3
    comptime T = 6
    comptime D = 8

    def create_rope_graph[offset: Int]() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(B, H, T, D), dtype=dt)
        var y = F.rope(g, x, base=10000.0, offset=offset)
        g.out(y)
        return g^

    comptime g0 = create_rope_graph[0]()
    comptime g3 = create_rope_graph[3]()
    comptime y0_sym = g0.outputs[0]
    comptime y3_sym = g3.outputs[0]
    var m0 = nn.Model[g0, dt](inference_only=True)
    var m3 = nn.Model[g3, dt](inference_only=True)

    var x = Tensor[dt](B, H, T, D)
    for i in range(B * H * T * D):
        x[i] = Scalar[dt](Float64((i % 11) - 5) * 0.3)

    m0.run(x)
    m3.run(x)
    var y0 = m0.tensor[dt](y0_sym)
    _ = m3.tensor[dt](y3_sym)

    # 1. Orthogonality: ||RoPE(x)||_2^2 == ||x||_2^2 for every (b, h, t).
    for row in range(B * H * T):
        var norm_x: Float64 = 0.0
        var norm_y: Float64 = 0.0
        for d in range(D):
            var vx = Float64(x[row * D + d])
            var vy = Float64(y0[row * D + d])
            norm_x += vx * vx
            norm_y += vy * vy
        assert_almost_equal(norm_y, norm_x, atol=atol, rtol=atol)

    # 2. Position 0 with offset=0 is exact identity.
    for d in range(D):
        assert_almost_equal(Float64(y0[d]), Float64(x[d]), atol=atol, rtol=atol)

    # 3. Offset shift: y3 at t=0 matches y0 at t=3 when input vector is identical.
    var x_const = Tensor[dt](1, 1, T, D)
    for t in range(T):
        for d in range(D):
            x_const[t * D + d] = Scalar[dt](Float64(d + 1) * 0.25)

    def create_const_graph[offset: Int]() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(1, 1, T, D), dtype=dt)
        g.out(F.rope(g, x, base=10000.0, offset=offset))
        return g^

    comptime gc0 = create_const_graph[0]()
    comptime gc3 = create_const_graph[3]()
    comptime yc0_sym = gc0.outputs[0]
    comptime yc3_sym = gc3.outputs[0]
    var mc0 = nn.Model[gc0, dt](inference_only=True)
    var mc3 = nn.Model[gc3, dt](inference_only=True)
    mc0.run(x_const)
    mc3.run(x_const)
    var yc0 = mc0.tensor[dt](yc0_sym)
    var yc3 = mc3.tensor[dt](yc3_sym)
    for d in range(D):
        assert_almost_equal(
            Float64(yc3[d]), Float64(yc0[3 * D + d]), atol=atol, rtol=atol
        )


def test_rope_orthogonality_relative_position_and_fanout() raises:
    check_rope_invariants[DType.float32](1e-5)
    check_rope_invariants[DType.float64](1e-12)
    check_rope_invariants[DType.bfloat16](5e-2)

    # Relative-position inner product theorem:
    # <RoPE(q, 1), RoPE(k, 4)> == <RoPE(q, 2), RoPE(k, 5)>
    comptime T = 6
    comptime D = 8

    def create_qk() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var q = g.input(TensorShape(1, T, D), dtype=DType.float64)
        var k = g.input(TensorShape(1, T, D), dtype=DType.float64)
        g.out(F.rope(g, q))
        g.out(F.rope(g, k))
        return g^

    comptime gqk = create_qk()
    comptime rq_sym = gqk.outputs[0]
    comptime rk_sym = gqk.outputs[1]
    var mqk = nn.Model[gqk, DType.float64](inference_only=True)
    var q_t = Tensor[DType.float64](1, T, D)
    var k_t = Tensor[DType.float64](1, T, D)
    for t in range(T):
        for d in range(D):
            q_t[t * D + d] = Float64(d + 1) * 0.2
            k_t[t * D + d] = Float64((d % 3) - 1) * 0.4 + 0.1
    mqk.run(q_t, k_t)
    var rq = mqk.tensor[DType.float64](rq_sym)
    var rk = mqk.tensor[DType.float64](rk_sym)
    var dot_1_4: Float64 = 0.0
    var dot_2_5: Float64 = 0.0
    for d in range(D):
        dot_1_4 += rq[1 * D + d] * rk[4 * D + d]
        dot_2_5 += rq[2 * D + d] * rk[5 * D + d]
    assert_almost_equal(dot_1_4, dot_2_5, atol=1e-12, rtol=1e-12)

    # Fan-out accumulation (+=) in ROPE.backward:
    # y = RoPE(x) + 0.5 * x -> dx = R^T(ug) + 0.5 * ug
    def create_fanout() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.param(
            TensorShape(1, 3, 4),
            init=Param(List[Float64](length=12, fill=1.0)),
            dtype=DType.float64,
        )
        var r = F.rope(g, x)
        var y = g.op(OP.ADD, r, g.op(OP.MUL, x, 0.5))
        g.out(y)
        g.loss(g.op(OP.SUM, y))
        return g^

    def create_pure() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.param(
            TensorShape(1, 3, 4),
            init=Param(List[Float64](length=12, fill=1.0)),
            dtype=DType.float64,
        )
        var r = F.rope(g, x)
        g.out(r)
        g.loss(g.op(OP.SUM, r))
        return g^

    comptime gf = create_fanout()
    comptime gp = create_pure()
    comptime xf_sym = gf.params.symbols[0]
    comptime xp_sym = gp.params.symbols[0]
    var mf = nn.Model[gf, DType.float64]()
    var mp = nn.Model[gp, DType.float64]()
    _ = mf.forward()
    mf.backward()
    _ = mp.forward()
    mp.backward()
    for i in range(12):
        assert_almost_equal(
            mf.grad[DType.float64](xf_sym)[i],
            mp.grad[DType.float64](xp_sym)[i] + 0.5,
            atol=1e-12,
            rtol=1e-12,
        )


def check_causal_mask[dt: DType](atol: Float64) raises:
    comptime T = 5

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var s = g.param(
            TensorShape(1, 2, T, T),
            init=Param(
                List[Scalar[dt]](length=2 * T * T, fill=Scalar[dt](0.5))
            ),
            dtype=dt,
        )
        var masked = F.causal_mask(g, s)
        var probs = F.softmax(g, masked, axis=3)
        g.out(probs)
        return g^

    comptime g = create_graph()
    comptime s_sym = g.params.symbols[0]
    comptime p_sym = g.outputs[0]
    var model = nn.Model[g, dt](inference_only=True)
    model.run()

    var probs = model.tensor[dt](p_sym)
    for h in range(2):
        for r in range(T):
            var row_sum: Float64 = 0.0
            for c in range(T):
                var v = Float64(probs[(h * T + r) * T + c])
                assert_true(not isnan(v) and not isinf(v))
                if c > r:
                    assert_equal(v, 0.0)
                else:
                    assert_almost_equal(
                        v, 1.0 / Float64(r + 1), atol=atol, rtol=atol
                    )
                row_sum += v
            assert_almost_equal(row_sum, 1.0, atol=atol, rtol=atol)

    var ug = Tensor[dt](1, 2, T, T)
    for i in range(2 * T * T):
        ug[i] = Scalar[dt](Float64((i % 5) - 2) * 0.3)
    model.backward(ug)
    var ds = model.grad[dt](s_sym)
    for h in range(2):
        for r in range(T):
            for c in range(T):
                var gv = Float64(ds[(h * T + r) * T + c])
                assert_true(not isnan(gv) and not isinf(gv))
                if c > r:
                    assert_equal(gv, 0.0)


def test_causal_mask_zero_future_leakage_and_no_nan() raises:
    check_causal_mask[DType.float32](1e-5)
    check_causal_mask[DType.float64](1e-12)
    check_causal_mask[DType.bfloat16](5e-2)


struct TransformerBlock(Copyable, Module, Movable):
    var norm1: nn.RMSNorm
    var attn: nn.MultiHeadAttention
    var norm2: nn.RMSNorm
    var ffn: nn.SwiGLU

    def __init__(out self, d_model: Int, n_heads: Int, n_kv_heads: Int):
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            num_kv_heads=n_kv_heads,
            bias=False,
            is_causal=True,
            use_rope=True,
            dropout_p=0.1,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.SwiGLU(d_model, hidden_dim=d_model * 2, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.norm1(g, x)))
        return g.op(OP.ADD, h, self.ffn(g, self.norm2(g, h)))


def test_transformer_block_causality_and_training() raises:
    comptime B = 2
    comptime T = 4
    comptime D = 8

    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(B, T, D))
        var tgt = g.input(TensorShape(B, T, D))
        var block = TransformerBlock(D, n_heads=4, n_kv_heads=2)
        var y = block(g, x)
        g.out(y)
        g.loss(F.mse_loss(g, y, tgt))
        return g^

    comptime g = create_graph()
    comptime y_sym = g.outputs[0]
    var model = nn.Model[g](seed=42)

    var x1 = Tensor[DType.float32](B, T, D)
    var x2 = Tensor[DType.float32](B, T, D)
    var tgt = Tensor[DType.float32](B, T, D)
    for i in range(B * T * D):
        var v = Float32((i % 7) - 3) * 0.25
        x1[i] = v
        x2[i] = v
        tgt[i] = Float32((i % 5) - 2) * 0.2

    # Perturb ONLY the last token (t = 3) in batch 0.
    for d in range(D):
        x2[(0 * T + 3) * D + d] = 10.0

    # In eval mode, causal attention must leave tokens t=0,1,2 bit-identical!
    model.eval()
    model.run(x1, tgt)
    var out1 = model.tensor(y_sym).to_tensor()
    model.run(x2, tgt)
    var out2 = model.tensor(y_sym).to_tensor()
    for t in range(3):
        for d in range(D):
            assert_equal(out1[t * D + d], out2[t * D + d])

    # Verify training converges cleanly with AdamW + Dropout.
    var opt = optim.AdamW[g](model.parameters, lr=0.02, weight_decay=0.01)
    model.eval()
    var loss_start = model.forward(x1, tgt)[0]

    model.train()
    for _ in range(15):
        _ = model.forward(x1, tgt)
        opt.zero_grad()
        model.backward()
        _ = optim.clip_grad_norm[g](model.parameters, max_norm=1.0)
        opt.step()

    model.eval()
    var loss_end = model.forward(x1, tgt)[0]
    assert_true(not isnan(loss_end) and loss_end < loss_start)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
