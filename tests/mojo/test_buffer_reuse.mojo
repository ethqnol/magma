from std.random import seed as rand_seed
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import (
    Collection,
    CompileOptions,
    Graph,
    OP,
    Symbol,
    Tensor,
    TensorShape,
)
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.passes import plan_activation_buffers
from magma.nn import Module, optim


def test_collection_alias_and_bytes() raises:
    var coll = Collection()
    var s0 = Symbol(0, DType.float32, TensorShape(2, 3), True)
    var s1 = Symbol(1, DType.float32, TensorShape(2, 3), True)
    var s2 = Symbol(2, DType.float32, TensorShape(2, 3), True)
    var s3 = Symbol(3, DType.float32, TensorShape(4, 1), False)

    coll.append_zero(TensorShape(2, 3), DType.float32, s0)
    coll.append_zero(TensorShape(4, 1), DType.float32, s3)
    coll.alias_symbol(s1, s0)
    coll.alias_symbol_by_id(s2, s0.name)

    assert_equal(len(coll), 2)
    assert_equal(coll.total_bytes(), (6 + 4) * 4)
    assert_equal(coll.get_index(s1), coll.get_index(s0))
    assert_equal(coll.get_index(s2), coll.get_index(s0))
    assert_equal(coll.shape_of(s1), TensorShape(2, 3))
    assert_equal(coll.dtype_of(s2), DType.float32)

    # Writes through one alias are visible through the owner and other aliases.
    var v1 = coll.mut_view[DType.float32](s1)
    for i in range(6):
        v1[i] = Float32(i + 1) * 0.5
    var v0 = coll.view[DType.float32](s0)
    var v2 = coll.view[DType.float32](s2)
    for i in range(6):
        assert_equal(v0[i], Float32(i + 1) * 0.5)
        assert_equal(v2[i], Float32(i + 1) * 0.5)

    # Copy preserves isolation from source writes and clears independently.
    var cloned = coll.copy()
    coll.set_zero()
    for i in range(6):
        assert_equal(coll.view[DType.float32](s0)[i], Float32(0.0))
        assert_equal(cloned.view[DType.float32](s2)[i], Float32(i + 1) * 0.5)


def _build_transformer_graph(
    compile_it: Bool, options: CompileOptions = CompileOptions()
) -> Graph:
    comptime B = 2
    comptime T = 4
    comptime V = 12
    comptime D = 8

    var g = Graph()
    var tokens = g.input(TensorShape(B, T), trainable=False, dtype=DType.int32)
    var targets = g.input(TensorShape(B, T), trainable=False, dtype=DType.int32)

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
    var rms2 = nn.RMSNorm(D)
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
    var rms3 = nn.RMSNorm(D)
    var fc_up2 = nn.Linear(D, D)
    var fc_down2 = nn.Linear(D, D)
    var head = nn.Linear(D, V)

    var h = emb(g, tokens)
    h = g.op(OP.ADD, h, attn1(g, ln1(g, h)))
    h = g.op(OP.ADD, h, fc_down1(g, F.gelu(g, fc_up1(g, rms2(g, h)))))
    h = g.op(OP.ADD, h, attn2(g, ln2(g, h)))
    h = g.op(OP.ADD, h, fc_down2(g, F.gelu(g, fc_up2(g, rms3(g, h)))))

    var logits = head(g, rms3(g, h))
    g.out(logits)
    g.loss(F.cross_entropy(g, logits, targets))

    if compile_it:
        g.compile(options)
    return g^


def test_training_buffer_reuse_transformer_parity() raises:
    comptime raw_g = _build_transformer_graph(False)
    comptime comp_g = _build_transformer_graph(
        True, CompileOptions(fuse_ops=False)
    )

    comptime stats = comp_g.compile_stats
    assert_true(stats.compiled)
    assert_false(stats.inference_only)
    assert_true(stats.reused_buffers > 0)
    assert_true(stats.activation_slots_after < stats.activation_slots_before)
    assert_true(stats.activation_bytes_after < stats.activation_bytes_before)

    rand_seed(42)
    var m_raw = nn.Model[raw_g](seed=77)
    rand_seed(42)
    var m_comp = nn.Model[comp_g](seed=77)

    assert_equal(
        len(m_comp.parameters.tensors),
        len(m_raw.parameters.tensors) - stats.reused_buffers,
    )
    assert_true(
        m_comp.parameters.tensors.total_bytes()
        < m_raw.parameters.tensors.total_bytes()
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
        assert_equal(l_comp, l_raw)

        opt_raw.zero_grad()
        opt_comp.zero_grad()
        m_raw.backward()
        m_comp.backward()

        comptime for p in range(len(raw_g.params)):
            comptime sym_r = raw_g.params.symbols[p]
            comptime sym_c = comp_g.params.symbols[p]
            comptime if sym_r.trainable and sym_r.dtype.is_floating_point():
                comptime n = sym_r.shape.num_elements()
                for k in range(n):
                    assert_equal(m_comp.grad(sym_c)[k], m_raw.grad(sym_r)[k])

        opt_raw.step()
        opt_comp.step()

        comptime for p in range(len(raw_g.params)):
            comptime sym_r = raw_g.params.symbols[p]
            comptime sym_c = comp_g.params.symbols[p]
            comptime n = sym_r.shape.num_elements()
            for k in range(n):
                assert_equal(m_comp.tensor(sym_c)[k], m_raw.tensor(sym_r)[k])


def _build_deep_residual_mlp(
    compile_it: Bool, options: CompileOptions = CompileOptions()
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(4, 16))
    var l0 = nn.Linear(16, 16)
    var l1 = nn.Linear(16, 16)
    var l2 = nn.Linear(16, 16)
    var l3 = nn.Linear(16, 16)
    var head = nn.Linear(16, 4)

    var h = F.relu(g, l0(g, x))
    h = g.op(OP.ADD, h, F.gelu(g, l1(g, h)))
    h = g.op(OP.ADD, h, F.silu(g, l2(g, h)))
    h = g.op(OP.ADD, h, F.tanh(g, l3(g, h)))
    var out = head(g, h)
    g.out(out)

    if compile_it:
        g.compile(options)
    return g^


def test_inference_only_aggressive_reuse_parity() raises:
    comptime raw_g = _build_deep_residual_mlp(False)
    comptime train_g = _build_deep_residual_mlp(
        True, CompileOptions(inference_only=False, fuse_ops=False)
    )
    comptime inf_g = _build_deep_residual_mlp(
        True, CompileOptions(inference_only=True, fuse_ops=False)
    )

    assert_true(inf_g.compile_stats.inference_only)
    assert_false(train_g.compile_stats.inference_only)
    assert_true(
        inf_g.compile_stats.reused_buffers
        > train_g.compile_stats.reused_buffers
    )
    assert_true(
        inf_g.compile_stats.activation_bytes_after
        < train_g.compile_stats.activation_bytes_after
    )

    rand_seed(123)
    var m_raw = nn.Model[raw_g](inference_only=True)
    rand_seed(123)
    var m_inf = nn.Model[inf_g](inference_only=True)

    assert_equal(len(m_inf.parameters.grads), 0)
    assert_equal(
        len(m_inf.parameters.tensors),
        len(m_raw.parameters.tensors) - inf_g.compile_stats.reused_buffers,
    )
    assert_true(
        m_inf.parameters.tensors.total_bytes()
        < m_raw.parameters.tensors.total_bytes()
    )

    m_raw.eval()
    m_inf.eval()

    for step in range(3):
        var x = Tensor[DType.float32](4, 16)
        for i in range(64):
            x[i] = Float32(((i + step * 7) % 13) - 6) * 0.15
        var out_raw = m_raw.inference(x)[0].copy()
        var out_inf = m_inf.inference(x)[0].copy()
        for i in range(out_raw.num_elements()):
            assert_equal(out_inf[i], out_raw[i])


def _build_split_concat_fanout_graph(
    compile_it: Bool, options: CompileOptions = CompileOptions()
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 6), trainable=True)
    var tgt = g.input(TensorShape(2, 2))

    # Multi-output split into 3 equal-shaped branches.
    var sections: List[Int] = [2, 2, 2]
    var parts = g.split(x, sections, dim=1)

    # Diamond fan-out from parts[0], plus reuse candidates on parts[1]/[2].
    var a = F.relu(g, parts[0])
    var b = F.tanh(g, a)
    var c = F.sigmoid(g, a)
    var diamond = g.op(OP.ADD, b, c)

    var p1 = F.dropout(g, parts[1], p=0.25)
    var p2 = F.dropout(g, parts[2], p=0.25)

    var cat = g.concat(diamond, p1, p2, dim=1)
    var res = g.op(
        OP.RESHAPE,
        cat,
        attributes=AttributeVector(Attribute("shape", TensorShape(2, 3, 2))),
    )
    var slice_parts = g.split(res, [1, 1, 1], dim=1)
    var sq = g.op(OP.SQUEEZE, slice_parts[1])
    var fc = nn.Linear(2, 2)
    var pred = fc(g, g.op(OP.ADD, sq, p2))
    g.out(pred)
    g.loss(F.mse_loss(g, pred, tgt))

    if compile_it:
        g.compile(options)
    return g^


def test_multi_output_split_concat_and_diamond_fanout() raises:
    comptime raw_g = _build_split_concat_fanout_graph(False)
    comptime train_g = _build_split_concat_fanout_graph(
        True, CompileOptions(inference_only=False)
    )
    comptime inf_g = _build_split_concat_fanout_graph(
        True, CompileOptions(inference_only=True)
    )

    assert_true(inf_g.compile_stats.reused_buffers > 0)

    rand_seed(88)
    var m_raw = nn.Model[raw_g](seed=31)
    rand_seed(88)
    var m_train = nn.Model[train_g](seed=31)
    rand_seed(88)
    var m_inf = nn.Model[inf_g](inference_only=True, seed=31)

    var x = Tensor[DType.float32](2, 6)
    var tgt = Tensor[DType.float32](2, 2)
    for i in range(12):
        x[i] = Float32((i % 7) - 3) * 0.2
    for i in range(4):
        tgt[i] = Float32(i) * 0.1 - 0.15

    # Training parity (forward + backward, including multiple Dropout masks).
    m_raw.train()
    m_train.train()
    var l_raw = m_raw.forward(x, tgt)[0]
    var l_train = m_train.forward(x, tgt)[0]
    assert_equal(l_train, l_raw)
    m_raw.backward()
    m_train.backward()
    comptime raw_x = raw_g.inputs[0]
    comptime train_x = train_g.inputs[0]
    for i in range(12):
        assert_equal(m_train.grad(train_x)[i], m_raw.grad(raw_x)[i])

    # Inference-only parity.
    m_raw.eval()
    m_inf.eval()
    var y_raw = m_raw.inference(x, tgt)[0].copy()
    var y_inf = m_inf.inference(x, tgt)[0].copy()
    for i in range(4):
        assert_equal(y_inf[i], y_raw[i])


def test_reuse_opt_out_and_idempotence() raises:
    comptime raw_g = _build_deep_residual_mlp(False)
    comptime opt_out_g = _build_deep_residual_mlp(
        True, CompileOptions(reuse_buffers=False, fuse_ops=False)
    )

    assert_equal(opt_out_g.compile_stats.reused_buffers, 0)
    assert_equal(
        opt_out_g.compile_stats.activation_slots_after,
        opt_out_g.compile_stats.activation_slots_before,
    )
    assert_equal(
        opt_out_g.compile_stats.activation_bytes_after,
        opt_out_g.compile_stats.activation_bytes_before,
    )
    assert_equal(comptime (len(opt_out_g.buffer_aliases)), 0)

    rand_seed(9)
    var m_raw = nn.Model[raw_g](inference_only=True)
    rand_seed(9)
    var m_opt_out = nn.Model[opt_out_g](inference_only=True)
    assert_equal(
        len(m_opt_out.parameters.tensors), len(m_raw.parameters.tensors)
    )

    # Idempotence: second compile() makes zero further rewrites and keeps the
    # same node count, buffer reuse plan, and memory footprint.
    var g_idem = _build_deep_residual_mlp(False)
    g_idem.compile(CompileOptions(inference_only=True))
    var stats1 = g_idem.compile_stats
    var aliases1 = g_idem.buffer_aliases.copy()
    g_idem.compile(CompileOptions(inference_only=True))
    var stats2 = g_idem.compile_stats
    assert_equal(stats2.fused_ops, 0)
    assert_equal(stats2.removed_nodes, 0)
    assert_equal(stats2.nodes_after, stats1.nodes_after)
    assert_equal(stats2.activation_slots_after, stats1.activation_slots_after)
    assert_equal(stats2.reused_buffers, stats1.reused_buffers)
    assert_equal(stats2.activation_bytes_after, stats1.activation_bytes_after)
    assert_equal(len(g_idem.buffer_aliases), len(aliases1))
    for i in range(len(aliases1)):
        assert_equal(g_idem.buffer_aliases[i], aliases1[i])

    # Standalone pass wrapper works directly and unrooted graph stays unaliased.
    var g_empty = Graph()
    var gx = g_empty.input(TensorShape(2, 4))
    var fc = nn.Linear(4, 4)
    _ = F.relu(g_empty, fc(g_empty, gx))
    var empty_plan = plan_activation_buffers(g_empty, inference_only=True)
    assert_equal(empty_plan[0], 0)
    assert_equal(empty_plan[1], 0)
    assert_equal(len(g_empty.buffer_aliases), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
