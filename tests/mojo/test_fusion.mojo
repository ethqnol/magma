from std.random import seed as rand_seed
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import CompileOptions, Graph, OP, Tensor, TensorShape
from magma.autograd.params import Param
from magma.autograd.passes import fuse_ops
from magma.nn import Module, optim


def test_dot_add_fusion_2d_and_3d_parity() raises:
    def build_graph(
        compile_it: Bool, options: CompileOptions = CompileOptions()
    ) -> Graph:
        var g = Graph()
        var x2 = g.input(TensorShape(3, 5), trainable=True)
        var x3 = g.input(TensorShape(2, 4, 7), trainable=True)
        var tgt = g.input(TensorShape(2, 4, 9))

        var w2 = g.param(
            TensorShape(5, 7),
            init=Param("random_uniform", -0.4, 0.4),
        )
        var b2 = g.param(
            TensorShape(7),
            init=Param("random_uniform", -0.2, 0.2),
            weight_decay=False,
        )
        # Test commutative ADD(bias, DOT(x, w)).
        var h2 = g.op(OP.ADD, b2, g.op(OP.DOT, x2, w2))
        var h2_b = g.op(OP.SUM, h2)

        var fc3 = nn.Linear(7, 9)
        var h3 = fc3(g, x3)
        var pred = g.op(OP.ADD, h3, h2_b)
        g.out(pred)
        g.loss(F.mse_loss(g, pred, tgt))
        if compile_it:
            g.compile(options)
        return g^

    comptime raw_g = build_graph(False)
    comptime comp_g = build_graph(True, CompileOptions())

    assert_true(comp_g.compile_stats.fused_ops >= 2)
    assert_true(comptime (len(comp_g.nodes)) < comptime (len(raw_g.nodes)))

    var dot_add_count = 0
    comptime for i in range(len(comp_g.nodes)):
        comptime if comp_g.nodes[i].operator == OP.DOT_ADD:
            dot_add_count += 1
    assert_equal(dot_add_count, 2)

    rand_seed(11)
    var m_raw = nn.Model[raw_g](seed=11)
    rand_seed(11)
    var m_comp = nn.Model[comp_g](seed=11)
    var opt_raw = optim.AdamW[raw_g](
        m_raw.parameters, lr=0.02, weight_decay=0.01
    )
    var opt_comp = optim.AdamW[comp_g](
        m_comp.parameters, lr=0.02, weight_decay=0.01
    )

    var x2 = Tensor[DType.float32](3, 5)
    var x3 = Tensor[DType.float32](2, 4, 7)
    var tgt = Tensor[DType.float32](2, 4, 9)
    for i in range(15):
        x2[i] = Float32((i % 7) - 3) * 0.2
    for i in range(56):
        x3[i] = Float32((i % 11) - 5) * 0.15
    for i in range(72):
        tgt[i] = Float32((i % 5) - 2) * 0.1

    comptime raw_x3 = raw_g.inputs[1]
    comptime comp_x3 = comp_g.inputs[1]

    for _ in range(3):
        var l_raw = m_raw.forward(x2, x3, tgt)[0]
        var l_comp = m_comp.forward(x2, x3, tgt)[0]
        assert_almost_equal(Float64(l_comp), Float64(l_raw), atol=1e-5)

        opt_raw.zero_grad()
        opt_comp.zero_grad()
        m_raw.backward()
        m_comp.backward()

        for i in range(56):
            assert_almost_equal(
                Float64(m_comp.grad(comp_x3)[i]),
                Float64(m_raw.grad(raw_x3)[i]),
                atol=1e-5,
            )

        opt_raw.step()
        opt_comp.step()


def test_fused_softmax_variants_and_sdpa_parity() raises:
    def build_sdpa_graph(compile_it: Bool) -> Graph:
        var g = Graph()
        var q = g.input(TensorShape(2, 2, 5, 6), trainable=True)
        var k = g.input(TensorShape(2, 2, 5, 6), trainable=True)
        var v = g.input(TensorShape(2, 2, 5, 6), trainable=True)
        var tgt = g.input(TensorShape(2, 2, 5, 6))

        var ctx = F.scaled_dot_product_attention(g, q, k, v, is_causal=True)
        g.out(ctx)
        g.loss(F.mse_loss(g, ctx, tgt))
        if compile_it:
            g.compile()
        return g^

    comptime raw_g = build_sdpa_graph(False)
    comptime comp_g = build_sdpa_graph(True)

    assert_equal(comp_g.compile_stats.fused_ops, 1)
    assert_true(comp_g.compile_stats.removed_params >= 1)
    assert_equal(comptime (len(comp_g.nodes)), comptime (len(raw_g.nodes)) - 6)

    var has_fused_sm = False
    comptime for i in range(len(comp_g.nodes)):
        comptime if comp_g.nodes[i].operator == OP.FUSED_SOFTMAX:
            has_fused_sm = True
    assert_true(has_fused_sm)

    var m_raw = nn.Model[raw_g]()
    var m_comp = nn.Model[comp_g]()

    var q = Tensor[DType.float32](2, 2, 5, 6)
    var k = Tensor[DType.float32](2, 2, 5, 6)
    var v = Tensor[DType.float32](2, 2, 5, 6)
    var tgt = Tensor[DType.float32](2, 2, 5, 6)
    for i in range(120):
        q[i] = Float32((i % 9) - 4) * 0.25
        k[i] = Float32(((i * 3) % 7) - 3) * 0.2
        v[i] = Float32(((i * 5) % 11) - 5) * 0.15
        tgt[i] = Float32((i % 5) - 2) * 0.1

    var l_raw = m_raw.forward(q, k, v, tgt)[0]
    var l_comp = m_comp.forward(q, k, v, tgt)[0]
    assert_almost_equal(Float64(l_comp), Float64(l_raw), atol=1e-5)

    m_raw.backward()
    m_comp.backward()
    comptime for idx in range(3):
        comptime rq = raw_g.inputs[idx]
        comptime cq = comp_g.inputs[idx]
        for i in range(120):
            assert_almost_equal(
                Float64(m_comp.grad(cq)[i]),
                Float64(m_raw.grad(rq)[i]),
                atol=1e-5,
            )


def test_add_rmsnorm_and_add_layernorm_prenorm_and_self_add_parity() raises:
    def build_graph(compile_it: Bool) -> Graph:
        var g = Graph()
        var a = g.input(TensorShape(2, 4, 7), trainable=True)
        var b = g.input(TensorShape(2, 4, 7), trainable=True)
        var tgt = g.input(TensorShape(2, 4, 7))

        var rms = nn.RMSNorm(7)
        var ln = nn.LayerNorm(7)

        # Pre-Norm fan-out: `s1 = a + b` feeds BOTH rms and downstream ADD.
        var s1 = g.op(OP.ADD, a, b)
        var n1 = rms(g, s1)
        var s2 = g.op(OP.ADD, s1, n1)
        var n2 = ln(g, s2)
        # Edge case: self-add (`n2 + n2`) into a second RMSNorm.
        var rms2 = nn.RMSNorm(7)
        var out = rms2(g, g.op(OP.ADD, n2, n2))

        g.out(out)
        g.loss(F.mse_loss(g, out, tgt))
        if compile_it:
            g.compile()
        return g^

    comptime raw_g = build_graph(False)
    comptime comp_g = build_graph(True)

    assert_equal(comp_g.compile_stats.fused_ops, 3)

    rand_seed(33)
    var m_raw = nn.Model[raw_g]()
    rand_seed(33)
    var m_comp = nn.Model[comp_g]()

    var a = Tensor[DType.float32](2, 4, 7)
    var b = Tensor[DType.float32](2, 4, 7)
    var tgt = Tensor[DType.float32](2, 4, 7)
    for i in range(56):
        a[i] = Float32((i % 7) - 3) * 0.25
        b[i] = Float32(((i * 3) % 9) - 4) * 0.2
        tgt[i] = Float32((i % 5) - 2) * 0.1

    var l_raw = m_raw.forward(a, b, tgt)[0]
    var l_comp = m_comp.forward(a, b, tgt)[0]
    assert_almost_equal(Float64(l_comp), Float64(l_raw), atol=1e-5)

    m_raw.backward()
    m_comp.backward()
    comptime for idx in range(2):
        comptime rs = raw_g.inputs[idx]
        comptime cs = comp_g.inputs[idx]
        for i in range(56):
            assert_almost_equal(
                Float64(m_comp.grad(cs)[i]),
                Float64(m_raw.grad(rs)[i]),
                atol=1e-5,
            )

    comptime for p in range(len(raw_g.params)):
        comptime rp = raw_g.params.symbols[p]
        comptime cp = comp_g.params.symbols[p]
        comptime if rp.trainable and rp.dtype.is_floating_point():
            for k in range(comptime (rp.shape.num_elements())):
                assert_almost_equal(
                    Float64(m_comp.grad(cp)[k]),
                    Float64(m_raw.grad(rp)[k]),
                    atol=1e-5,
                )


def test_full_compiled_transformer_fusion_plus_buffer_reuse() raises:
    def build_transformer(
        compile_it: Bool, options: CompileOptions = CompileOptions()
    ) -> Graph:
        comptime B = 2
        comptime T = 4
        comptime V = 12
        comptime D = 8

        var g = Graph()
        var tokens = g.input(
            TensorShape(B, T), trainable=False, dtype=DType.int32
        )
        var targets = g.input(
            TensorShape(B, T), trainable=False, dtype=DType.int32
        )

        var emb = nn.Embedding(V, D)
        var ln1 = nn.LayerNorm(D)
        var attn1 = nn.MultiHeadAttention(
            embed_dim=D,
            num_heads=2,
            bias=True,
            is_causal=True,
            use_rope=True,
            dropout_p=0.2,
        )
        var rms1 = nn.RMSNorm(D)
        var fc_up1 = nn.Linear(D, D)
        var fc_down1 = nn.Linear(D, D)
        var ln2 = nn.LayerNorm(D)
        var attn2 = nn.MultiHeadAttention(
            embed_dim=D,
            num_heads=2,
            bias=True,
            is_causal=True,
            use_rope=True,
            dropout_p=0.2,
        )
        var head = nn.Linear(D, V)

        var h = emb(g, tokens)
        h = g.op(OP.ADD, h, attn1(g, ln1(g, h)))
        h = g.op(OP.ADD, h, fc_down1(g, F.gelu(g, fc_up1(g, rms1(g, h)))))
        h = g.op(OP.ADD, h, attn2(g, ln2(g, h)))
        var logits = head(g, h)
        g.out(logits)
        g.loss(F.cross_entropy(g, logits, targets))

        if compile_it:
            g.compile(options)
        return g^

    comptime raw_g = build_transformer(False)
    comptime comp_g = build_transformer(True, CompileOptions())
    comptime inf_g = build_transformer(
        True, CompileOptions(inference_only=True)
    )

    assert_true(comp_g.compile_stats.fused_ops >= 8)
    assert_true(comp_g.compile_stats.reused_buffers > 0)
    assert_true(inf_g.compile_stats.reused_buffers > 0)

    rand_seed(77)
    var m_raw = nn.Model[raw_g](seed=55)
    rand_seed(77)
    var m_comp = nn.Model[comp_g](seed=55)
    rand_seed(77)
    var m_inf = nn.Model[inf_g](seed=55)

    assert_true(
        m_comp.parameters.tensors.total_bytes()
        < m_raw.parameters.tensors.total_bytes()
    )
    assert_true(
        m_inf.parameters.tensors.total_bytes()
        < m_comp.parameters.tensors.total_bytes()
    )

    var opt_raw = optim.AdamW[raw_g](
        m_raw.parameters, lr=0.02, weight_decay=0.01
    )
    var opt_comp = optim.AdamW[comp_g](
        m_comp.parameters, lr=0.02, weight_decay=0.01
    )

    var tokens = Tensor[DType.int32](2, 4)
    var targets = Tensor[DType.int32](2, 4)
    for i in range(8):
        tokens[i] = Int32((i * 3 + 1) % 12)
        targets[i] = Int32((i * 5 + 2) % 12)

    m_raw.train()
    m_comp.train()
    for _ in range(3):
        var l_raw = m_raw.forward(tokens, targets)[0]
        var l_comp = m_comp.forward(tokens, targets)[0]
        assert_almost_equal(Float64(l_comp), Float64(l_raw), atol=1e-5)

        opt_raw.zero_grad()
        opt_comp.zero_grad()
        m_raw.backward()
        m_comp.backward()
        opt_raw.step()
        opt_comp.step()

    m_raw.eval()
    m_inf.eval()
    # Sync inf weights to raw's initial seed state before comparing fresh eval.
    rand_seed(77)
    var m_raw0 = nn.Model[raw_g](seed=55)
    m_raw0.eval()
    var y_raw = m_raw0.inference(tokens, targets)[0].copy()
    var y_inf = m_inf.inference(tokens, targets)[0].copy()
    for i in range(y_raw.num_elements()):
        assert_almost_equal(Float64(y_inf[i]), Float64(y_raw[i]), atol=1e-5)


def test_fusion_opt_out_and_idempotence() raises:
    var g = Graph()
    var x = g.input(TensorShape(2, 4), trainable=True)
    var fc = nn.Linear(4, 4)
    var ln = nn.LayerNorm(4)
    var y = ln(g, g.op(OP.ADD, x, fc(g, x)))
    g.out(y)

    # Opt-out preserves unfused ops.
    var g_no_fuse = g.copy()
    g_no_fuse.compile(CompileOptions(fuse_ops=False))
    assert_equal(g_no_fuse.compile_stats.fused_ops, 0)

    # Full compile + second pass idempotence.
    g.compile()
    assert_true(g.compile_stats.fused_ops >= 2)
    var count1 = len(g.nodes)
    g.compile()
    assert_equal(g.compile_stats.fused_ops, 0)
    assert_equal(len(g.nodes), count1)

    # Standalone fuse_ops helper returns 0 on already-fused graph.
    assert_equal(fuse_ops(g), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
