from std.random import seed as rand_seed
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import CompileOptions, Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.passes import (
    eliminate_dead_nodes,
    schedule_inference_first,
    validate_graph,
)
from magma.nn import Module, optim
from magma.nn.model import n_inference_nodes


def _build_live_and_dead_graph(include_dead: Bool, compile_it: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(3, 4))
    var tgt = g.input(TensorShape(3, 2))

    var fc1 = nn.Linear(4, 3)
    var fc2 = nn.Linear(3, 2)
    var h = F.relu(g, fc1(g, x))
    var pred = fc2(g, h)
    g.out(pred)

    if include_dead:
        var dead_fc = nn.Linear(4, 5)
        var dead_act = F.relu(g, dead_fc(g, x))
        _ = g.op(OP.SUM, dead_act)

    g.loss(F.mse_loss(g, pred, tgt))
    if compile_it:
        g.compile(CompileOptions(fuse_ops=False))
    return g^


def test_dce_prunes_dead_branches_and_params() raises:
    comptime clean_g = _build_live_and_dead_graph(False, False)
    comptime compiled_g = _build_live_and_dead_graph(True, True)

    assert_false(clean_g.compile_stats.compiled)
    assert_true(compiled_g.compile_stats.compiled)
    assert_true(compiled_g.compile_stats.removed_nodes > 0)
    assert_equal(compiled_g.compile_stats.removed_params, 2)
    assert_equal(
        compiled_g.compile_stats.nodes_after,
        comptime (len(clean_g.nodes)),
    )
    assert_equal(
        compiled_g.compile_stats.params_after,
        comptime (len(clean_g.params)),
    )
    assert_equal(
        comptime (len(compiled_g.nodes)), comptime (len(clean_g.nodes))
    )
    assert_equal(
        comptime (len(compiled_g.params)), comptime (len(clean_g.params))
    )

    rand_seed(17)
    var m_clean = nn.Model[clean_g](seed=17)
    rand_seed(17)
    var m_comp = nn.Model[compiled_g](seed=17)
    var opt_clean = optim.AdamW[clean_g](
        m_clean.parameters, lr=0.05, weight_decay=0.01
    )
    var opt_comp = optim.AdamW[compiled_g](
        m_comp.parameters, lr=0.05, weight_decay=0.01
    )

    var x = Tensor[DType.float32](3, 4)
    var tgt = Tensor[DType.float32](3, 2)
    for i in range(12):
        x[i] = Float32((i % 5) - 2) * 0.25
    for i in range(6):
        tgt[i] = Float32(i % 3) * 0.4 - 0.3

    for _ in range(5):
        var l_clean = m_clean.forward(x, tgt)[0]
        var l_comp = m_comp.forward(x, tgt)[0]
        assert_equal(l_comp, l_clean)

        opt_clean.zero_grad()
        opt_comp.zero_grad()
        m_clean.backward()
        m_comp.backward()
        opt_clean.step()
        opt_comp.step()

    var out_clean = m_clean.inference(x, tgt)[0].copy()
    var out_comp = m_comp.inference(x, tgt)[0].copy()
    for i in range(out_clean.num_elements()):
        assert_equal(out_comp[i], out_clean[i])


def _build_multi_output_graph(include_dead: Bool, compile_it: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 6), trainable=True)
    var tgt = g.input(TensorShape(2, 2))

    var drop = nn.Dropout(p=0.3)
    var h = drop(g, x)
    var sections: List[Int] = [2, 2, 2]
    var parts = g.split(h, sections, dim=1)
    var fc = nn.Linear(2, 2)
    var pred = fc(g, parts[1])
    g.out(pred)
    g.loss(F.mse_loss(g, pred, tgt))

    if include_dead:
        var dead_fc = nn.Linear(6, 4)
        _ = F.relu(g, dead_fc(g, x))

    if compile_it:
        g.compile(CompileOptions(fuse_ops=False))
    return g^


def test_dce_preserves_multi_output_nodes_and_dropout_mask() raises:
    comptime clean_g = _build_multi_output_graph(False, False)
    comptime compiled_g = _build_multi_output_graph(True, True)
    comptime clean_x = clean_g.inputs[0]
    comptime comp_x = compiled_g.inputs[0]

    assert_equal(
        comptime (len(compiled_g.nodes)), comptime (len(clean_g.nodes))
    )
    assert_equal(
        comptime (len(compiled_g.params)), comptime (len(clean_g.params))
    )

    rand_seed(42)
    var m_clean = nn.Model[clean_g](seed=42)
    rand_seed(42)
    var m_comp = nn.Model[compiled_g](seed=42)

    var x = Tensor[DType.float32](2, 6)
    var tgt = Tensor[DType.float32](2, 2)
    for i in range(12):
        x[i] = Float32(i + 1) * 0.15
    for i in range(4):
        tgt[i] = Float32(i) * 0.2

    # Training mode: Dropout mask output must remain intact for backward().
    m_clean.train()
    m_comp.train()
    var l_clean = m_clean.forward(x, tgt)[0]
    var l_comp = m_comp.forward(x, tgt)[0]
    assert_equal(l_comp, l_clean)
    m_clean.backward()
    m_comp.backward()
    for i in range(12):
        assert_equal(m_comp.grad(comp_x)[i], m_clean.grad(clean_x)[i])

    # Eval mode parity.
    m_clean.eval()
    m_comp.eval()
    var inf_clean = m_clean.inference(x, tgt)[0].copy()
    var inf_comp = m_comp.inference(x, tgt)[0].copy()
    for i in range(4):
        assert_equal(inf_comp[i], inf_clean[i])


def test_dce_options_no_roots_and_idempotence() raises:
    # 1. prune_unused_params=False removes dead nodes while keeping params.
    var g1 = _build_live_and_dead_graph(True, False)
    var orig_params = len(g1.params)
    g1.compile(CompileOptions(prune_unused_params=False))
    assert_true(g1.compile_stats.removed_nodes > 0)
    assert_equal(g1.compile_stats.removed_params, 0)
    assert_equal(len(g1.params), orig_params)

    # 2. Idempotence: second compile() makes zero changes.
    var nodes_after_first = len(g1.nodes)
    g1.compile(CompileOptions(prune_unused_params=False))
    assert_equal(g1.compile_stats.removed_nodes, 0)
    assert_equal(g1.compile_stats.nodes_after, nodes_after_first)

    # 3. Graph with no outputs and no loss_out is a safe no-op.
    var g_empty_roots = Graph()
    var x = g_empty_roots.input(TensorShape(2, 3))
    var fc = nn.Linear(3, 2)
    _ = fc(g_empty_roots, x)
    var before_nodes = len(g_empty_roots.nodes)
    g_empty_roots.compile(CompileOptions(fuse_ops=False))
    assert_equal(g_empty_roots.compile_stats.removed_nodes, 0)
    assert_equal(len(g_empty_roots.nodes), before_nodes)

    # 4. Direct pass helper wrappers under magma.autograd.passes work cleanly.
    var g_direct = _build_live_and_dead_graph(True, False)
    validate_graph(g_direct)
    var counts = eliminate_dead_nodes(g_direct)
    assert_true(counts[0] > 0)
    assert_equal(counts[1], 2)
    var inf_n = schedule_inference_first(g_direct)
    assert_true(inf_n > 0)
    assert_true(inf_n < len(g_direct.nodes))


def _build_interleaved_aux_loss_graph(compile_it: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 4), trainable=True)
    var tgt = g.input(TensorShape(2, 2))
    var aux_tgt = g.input(TensorShape(2, 4))

    var fc1 = nn.Linear(4, 4)
    var h = F.relu(g, fc1(g, x))

    # Auxiliary loss nodes constructed BEFORE the final inference head.
    var aux_loss = F.mse_loss(g, h, aux_tgt)

    var fc2 = nn.Linear(4, 2)
    var pred = fc2(g, h)
    g.out(pred)

    var main_loss = F.mse_loss(g, pred, tgt)
    g.loss(g.op(OP.ADD, main_loss, aux_loss))

    if compile_it:
        g.compile()
    return g^


def test_inference_first_scheduling_separates_loss_nodes() raises:
    comptime raw_g = _build_interleaved_aux_loss_graph(False)
    comptime comp_g = _build_interleaved_aux_loss_graph(True)

    comptime raw_inf_n = n_inference_nodes(raw_g)
    comptime comp_inf_n = n_inference_nodes(comp_g)

    assert_true(Bool(raw_inf_n))
    assert_true(Bool(comp_inf_n))
    assert_equal(comp_inf_n.value(), comp_g.compile_stats.inference_nodes)
    assert_true(comp_inf_n.value() < raw_inf_n.value())
    assert_true(comp_inf_n.value() < comptime (len(comp_g.nodes)))

    rand_seed(55)
    var m_raw = nn.Model[raw_g](seed=55)
    rand_seed(55)
    var m_comp = nn.Model[comp_g](seed=55)

    var x = Tensor[DType.float32](2, 4)
    var tgt = Tensor[DType.float32](2, 2)
    var aux_tgt = Tensor[DType.float32](2, 4)
    for i in range(8):
        x[i] = Float32(i + 1) * 0.2
        aux_tgt[i] = Float32(8 - i) * 0.1
    for i in range(4):
        tgt[i] = Float32(i) * 0.3

    var inf_raw = m_raw.inference(x, tgt, aux_tgt)[0].copy()
    var inf_comp = m_comp.inference(x, tgt, aux_tgt)[0].copy()
    for i in range(4):
        assert_equal(inf_comp[i], inf_raw[i])

    var l_raw = m_raw.forward(x, tgt, aux_tgt)[0]
    var l_comp = m_comp.forward(x, tgt, aux_tgt)[0]
    assert_equal(l_comp, l_raw)
    m_raw.backward()
    m_comp.backward()
    comptime raw_x = raw_g.inputs[0]
    comptime comp_x = comp_g.inputs[0]
    for i in range(8):
        assert_equal(m_comp.grad(comp_x)[i], m_raw.grad(raw_x)[i])


def _build_shared_weight_graph(include_dead: Bool, compile_it: Bool) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 4), trainable=True)
    var tgt = g.input(TensorShape(2, 3))

    var shared = nn.Linear(4, 3)
    var live = shared(g, x)
    g.out(live)
    g.loss(F.mse_loss(g, live, tgt))

    if include_dead:
        var dead_use = F.relu(g, shared(g, x))
        _ = g.op(OP.SUM, dead_use)

    if compile_it:
        g.compile(CompileOptions(fuse_ops=False))
    return g^


def test_dce_shared_weights_across_live_and_dead_branches() raises:
    comptime clean_g = _build_shared_weight_graph(False, False)
    comptime comp_g = _build_shared_weight_graph(True, True)

    # Dead branch nodes are pruned, while shared weight & bias stay live.
    assert_true(comp_g.compile_stats.removed_nodes > 0)
    assert_equal(comp_g.compile_stats.removed_params, 0)
    assert_equal(comptime (len(comp_g.nodes)), comptime (len(clean_g.nodes)))
    assert_equal(comptime (len(comp_g.params)), comptime (len(clean_g.params)))

    rand_seed(99)
    var m_clean = nn.Model[clean_g](seed=99)
    rand_seed(99)
    var m_comp = nn.Model[comp_g](seed=99)

    var x = Tensor[DType.float32](2, 4)
    var tgt = Tensor[DType.float32](2, 3)
    for i in range(8):
        x[i] = Float32(i - 3) * 0.25
    for i in range(6):
        tgt[i] = Float32(i) * 0.1

    var l_clean = m_clean.forward(x, tgt)[0]
    var l_comp = m_comp.forward(x, tgt)[0]
    assert_equal(l_comp, l_clean)

    m_clean.backward()
    m_comp.backward()
    comptime clean_w = clean_g.params.symbols[0]
    comptime comp_w = comp_g.params.symbols[0]
    for i in range(12):
        assert_equal(m_comp.grad(comp_w)[i], m_clean.grad(clean_w)[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
