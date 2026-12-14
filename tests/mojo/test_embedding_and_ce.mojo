from std.math import exp, isnan, log
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.params import Param
from magma.nn import CrossEntropyLoss, Embedding, Model, optim


def check_embedding_scatter_add[F: DType, I: DType](atol: Float64) raises:
    comptime V = 4
    comptime D = 5

    def create_graph() -> Graph:
        var g = Graph(default_dtype=F)
        var idx = g.input(TensorShape(2, 3), dtype=I)
        var w_init = List[Scalar[F]](capacity=V * D)
        for v in range(V):
            for d in range(D):
                w_init.append(Scalar[F](Float64(v * 10 + d) * 0.25))
        var w = g.param(TensorShape(V, D), init=Param(w_init), dtype=F)
        var out = g.op(OP.EMBEDDING, w, idx)
        g.out(out)
        return g^

    comptime graph = create_graph()
    comptime w_sym = graph.params.symbols[0]
    comptime out_sym = graph.outputs[0]
    var model = Model[graph, F](inference_only=True)

    var idx = Tensor[I](2, 3)
    # Row 1 appears 3 times (positions 0, 2, 4); row 0, 2, 3 appear once each.
    idx[0] = Scalar[I](1)
    idx[1] = Scalar[I](0)
    idx[2] = Scalar[I](1)
    idx[3] = Scalar[I](3)
    idx[4] = Scalar[I](1)
    idx[5] = Scalar[I](2)

    model.run(idx)
    var out = model.tensor[F](out_sym)
    assert_equal(out.shape(), TensorShape(2, 3, D))

    for pos in range(6):
        var row = Int(idx[pos])
        for d in range(D):
            var expected = Float64(row * 10 + d) * 0.25
            assert_almost_equal(
                Float64(out[pos * D + d]), expected, atol=atol, rtol=atol
            )

    var ug = Tensor[F](2, 3, D)
    for pos in range(6):
        for d in range(D):
            ug[pos * D + d] = Scalar[F](Float64((pos + 1) * (d + 1)) * 0.1)

    model.backward(ug)
    var dw = model.grad[F](w_sym)

    for d in range(D):
        var g_row0 = Float64(ug[1 * D + d])
        var g_row1 = (
            Float64(ug[0 * D + d])
            + Float64(ug[2 * D + d])
            + Float64(ug[4 * D + d])
        )
        var g_row2 = Float64(ug[5 * D + d])
        var g_row3 = Float64(ug[3 * D + d])
        assert_almost_equal(
            Float64(dw[0 * D + d]), g_row0, atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(dw[1 * D + d]), g_row1, atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(dw[2 * D + d]), g_row2, atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(dw[3 * D + d]), g_row3, atol=atol, rtol=atol
        )


def test_embedding_int32_int64_float32_bfloat16() raises:
    check_embedding_scatter_add[DType.float32, DType.int32](1e-5)
    check_embedding_scatter_add[DType.float32, DType.int64](1e-5)
    check_embedding_scatter_add[DType.bfloat16, DType.int32](5e-2)

    # Verify nn.Embedding 1D indices and weight_dtype override.
    def create_layer_graph() -> Graph:
        var g = Graph()
        var idx = g.input(TensorShape(4), dtype=DType.int32)
        var emb = Embedding(
            num_embeddings=5,
            embedding_dim=3,
            weight_dtype=DType.bfloat16,
        )
        var e = emb(g, idx)
        g.out(e)
        return g^

    comptime lg = create_layer_graph()
    comptime e_sym = lg.outputs[0]
    assert_equal(comptime (e_sym.shape), TensorShape(4, 3))
    assert_equal(comptime (e_sym.dtype), DType.bfloat16)
    var lm = Model[lg, DType.bfloat16](inference_only=True)
    var idx_1d = Tensor[DType.int32](4)
    idx_1d[0] = 4
    idx_1d[1] = 0
    idx_1d[2] = 2
    idx_1d[3] = 4
    lm.run(idx_1d)
    var out_1d = lm.tensor[DType.bfloat16](e_sym)
    for d in range(3):
        assert_almost_equal(
            Float32(out_1d[0 * 3 + d]),
            Float32(out_1d[3 * 3 + d]),
            atol=1e-5,
            rtol=1e-5,
        )


def test_cross_entropy_idx_2d_3d_extreme_and_fanout() raises:
    # 1) Extreme logits numerical stability: [-1000, 1000, 999] target=1 -> log(1 + exp(-1))
    def create_extreme_param_graph() -> Graph:
        var g = Graph()
        var targets = g.input(TensorShape(1), dtype=DType.int32)
        var logits = g.param(
            TensorShape(1, 3),
            init=Param([Float32(-1000.0), Float32(1000.0), Float32(999.0)]),
        )
        var loss = CrossEntropyLoss()(g, logits, targets)
        g.out(loss)
        g.loss(loss)
        return g^

    comptime epg = create_extreme_param_graph()
    comptime ep_logits = epg.params.symbols[0]
    var epm = Model[epg]()
    var t_idx = Tensor[DType.int32](1)
    t_idx[0] = 1
    var loss_val = epm.forward(t_idx)[0]
    var exp_val = Float32(log(1.0 + exp(-1.0)))
    assert_true(not isnan(loss_val))
    assert_almost_equal(loss_val, exp_val, atol=1e-5, rtol=1e-5)
    epm.backward()
    var g_logits = epm.grad[DType.float32](ep_logits)
    assert_true(not isnan(g_logits[0]))
    var p2 = Float32(exp(-1.0) / (1.0 + exp(-1.0)))
    assert_almost_equal(g_logits[0], Float32(0.0), atol=1e-6, rtol=1e-6)
    assert_almost_equal(g_logits[1], -p2, atol=1e-5, rtol=1e-5)
    assert_almost_equal(g_logits[2], p2, atol=1e-5, rtol=1e-5)

    # 2) 3D [2, 2, 4] + [2, 2] int64 targets + fanout accumulation (logits -> CE + 0.5*sum(logits)).
    def create_3d_fanout_graph() -> Graph:
        var g = Graph()
        var targets = g.input(TensorShape(2, 2), dtype=DType.int64)
        var w_init = List[Float32](capacity=16)
        for i in range(16):
            w_init.append(Float32(i % 4) * 0.3 - 0.4)
        var logits = g.param(TensorShape(2, 2, 4), init=Param(w_init))
        var ce = CrossEntropyLoss()(g, logits, targets)
        var aux = g.op(OP.MUL, g.op(OP.SUM, logits), 0.5)
        var total = g.op(OP.ADD, ce, aux)
        g.out(total)
        g.loss(total)
        return g^

    comptime fg = create_3d_fanout_graph()
    comptime f_logits = fg.params.symbols[0]
    var fm = Model[fg]()
    var targets_3d = Tensor[DType.int64](2, 2)
    targets_3d[0] = 0
    targets_3d[1] = 2
    targets_3d[2] = 1
    targets_3d[3] = 3
    var total_loss = fm.forward(targets_3d)[0]
    assert_true(not isnan(total_loss))
    fm.backward()
    var grad_fanout = fm.grad[DType.float32](f_logits)

    # Compare against pure CE-only graph on identical logits: grad_fanout == grad_ce + 0.5.
    def create_3d_ce_graph() -> Graph:
        var g = Graph()
        var targets = g.input(TensorShape(2, 2), dtype=DType.int64)
        var w_init = List[Float32](capacity=16)
        for i in range(16):
            w_init.append(Float32(i % 4) * 0.3 - 0.4)
        var logits = g.param(TensorShape(2, 2, 4), init=Param(w_init))
        var ce = CrossEntropyLoss()(g, logits, targets)
        g.out(ce)
        g.loss(ce)
        return g^

    comptime cg = create_3d_ce_graph()
    comptime c_logits = cg.params.symbols[0]
    var cm = Model[cg]()
    _ = cm.forward(targets_3d)
    cm.backward()
    var grad_ce = cm.grad[DType.float32](c_logits)
    for i in range(16):
        assert_almost_equal(
            grad_fanout[i], grad_ce[i] + 0.5, atol=1e-5, rtol=1e-5
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
