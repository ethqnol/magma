from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
)

from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.params import Param
from magma.nn import Dropout, Model


def test_train_eval_mode_and_determinism() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(32))
        var drop = Dropout(p=0.5)
        var y = drop(g, x)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime y_sym = g.outputs[0]

    var model = Model[g](inference_only=True, seed=123)
    assert_true(model.is_training())

    var x = Tensor[DType.float32](32)
    for i in range(32):
        x[i] = Float32(i + 1)

    # Eval mode: exact identity, deterministic, does not advance RNG.
    model.eval()
    assert_false(model.is_training())
    var rng_before = model.rng_state
    model.run(x)
    assert_equal(model.rng_state, rng_before)
    for i in range(32):
        assert_equal(model.tensor(y_sym)[i], x[i])

    # train(False) also sets eval mode; train() re-enables training mode.
    model.train(True)
    assert_true(model.is_training())
    model.train(False)
    assert_false(model.is_training())
    model.train()
    assert_true(model.is_training())

    # Deterministic replay with set_seed.
    model.set_seed(777)
    model.run(x)
    var first_run = model.tensor(y_sym).to_tensor()

    model.run(x)
    var second_run = model.tensor(y_sym).to_tensor()

    var diffs = 0
    for i in range(32):
        if first_run[i] != second_run[i]:
            diffs += 1
    assert_true(diffs > 0)

    model.set_seed(777)
    model.run(x)
    for i in range(32):
        assert_equal(model.tensor(y_sym)[i], first_run[i])


def test_dropout_saved_mask_exact_backward_with_zero_inputs() raises:
    comptime N = 40
    comptime p: Float64 = 0.4
    comptime scale: Float64 = 1.0 / (1.0 - p)

    def create_graph() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x_vals = List[Float64](capacity=N)
        for i in range(N):
            # Even indices are 0.0 to catch naive `y != 0` mask inference bugs.
            x_vals.append(0.0 if i % 2 == 0 else 2.5)
        var x = g.param(TensorShape(N), init=Param(x_vals), dtype=DType.float64)
        var drop = Dropout(p=p)
        var y = drop(g, x)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime y_sym = g.nodes[0].outputs[0]
    comptime mask_sym = g.nodes[0].outputs[1]

    var model = Model[g, DType.float64](inference_only=True, seed=99)
    var ug = Tensor[DType.float64](N)
    for i in range(N):
        ug[i] = 0.5 + 0.1 * Float64(i)

    model.train()
    model.run()
    # Flip to eval() BEFORE backward: backward must still match the forward pass.
    model.eval()
    model.backward(ug)

    var kept_zero_count = 0
    for i in range(N):
        var kept = model.tensor[DType.bool](mask_sym)[i]
        var x_val = model.tensor[DType.float64](x_sym)[i]
        var y_val = model.tensor[DType.float64](y_sym)[i]
        var dx_val = model.grad[DType.float64](x_sym)[i]
        if kept:
            if i % 2 == 0:
                kept_zero_count += 1
            assert_almost_equal(y_val, x_val * scale, atol=1e-12, rtol=1e-12)
            assert_almost_equal(dx_val, ug[i] * scale, atol=1e-12, rtol=1e-12)
        else:
            assert_equal(y_val, 0.0)
            assert_equal(dx_val, 0.0)
    assert_true(kept_zero_count > 0)


def test_dropout_edge_probabilities_and_fanout_accumulation() raises:
    comptime N = 16

    # p == 0.0: exact identity in train mode.
    def create_p0() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.param(
            TensorShape(N),
            init=Param(List[Float64](length=N, fill=3.0)),
            dtype=DType.float64,
        )
        var drop = Dropout(p=0.0)
        var y = drop(g, x)
        g.out(y)
        return g^

    comptime g0 = create_p0()
    comptime y0_sym = g0.outputs[0]
    comptime x0_sym = g0.params.symbols[0]
    var m0 = Model[g0, DType.float64](inference_only=True)
    var ug = Tensor[DType.float64](N)
    for i in range(N):
        ug[i] = 1.25
    m0.run()
    m0.backward(ug)
    for i in range(N):
        assert_equal(m0.tensor[DType.float64](y0_sym)[i], 3.0)
        assert_equal(m0.grad[DType.float64](x0_sym)[i], 1.25)

    # p == 1.0: all zeros, no NaN/Inf.
    def create_p1() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.param(
            TensorShape(N),
            init=Param(List[Float64](length=N, fill=3.0)),
            dtype=DType.float64,
        )
        var drop = Dropout(p=1.0)
        var y = drop(g, x)
        g.out(y)
        return g^

    comptime g1 = create_p1()
    comptime y1_sym = g1.outputs[0]
    comptime x1_sym = g1.params.symbols[0]
    var m1 = Model[g1, DType.float64](inference_only=True)
    m1.run()
    m1.backward(ug)
    for i in range(N):
        assert_equal(m1.tensor[DType.float64](y1_sym)[i], 0.0)
        assert_equal(m1.grad[DType.float64](x1_sym)[i], 0.0)

    # Residual fan-out: y = x + Dropout(x, p=0.5).
    def create_residual() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.param(
            TensorShape(N),
            init=Param(List[Float64](length=N, fill=2.0)),
            dtype=DType.float64,
        )
        var drop = Dropout(p=0.5)
        var d = drop(g, x)
        var y = g.op(OP.ADD, x, d)
        g.out(y)
        return g^

    comptime gr = create_residual()
    comptime xr_sym = gr.params.symbols[0]
    comptime mask_r = gr.nodes[0].outputs[1]
    var mr = Model[gr, DType.float64](inference_only=True, seed=55)
    mr.run()
    mr.backward(ug)
    for i in range(N):
        var kept = mr.tensor[DType.bool](mask_r)[i]
        var expected_dx = 1.25 + (2.5 if kept else 0.0)
        assert_almost_equal(
            mr.grad[DType.float64](xr_sym)[i],
            expected_dx,
            atol=1e-12,
            rtol=1e-12,
        )


def check_dropout_stats[dt: DType]() raises:
    comptime N = 4096
    comptime p: Float64 = 0.3

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(N), dtype=dt)
        var drop = Dropout(p=p)
        var y = drop(g, x)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime y_sym = g.outputs[0]
    comptime mask_sym = g.nodes[0].outputs[1]

    var model = Model[g, dt](inference_only=True, seed=2026)
    var x = Tensor[dt](N)
    for i in range(N):
        x[i] = Scalar[dt](1.0)

    model.train()
    model.run(x)

    var dropped = 0
    var sum_y: Float64 = 0.0
    for i in range(N):
        if not model.tensor[DType.bool](mask_sym)[i]:
            dropped += 1
        sum_y += Float64(model.tensor[dt](y_sym)[i])

    var drop_rate = Float64(dropped) / Float64(N)
    var mean_y = sum_y / Float64(N)
    assert_true(drop_rate > 0.25 and drop_rate < 0.35)
    assert_true(mean_y > 0.92 and mean_y < 1.08)

    model.eval()
    model.run(x)
    for i in range(N):
        assert_equal(model.tensor[dt](y_sym)[i], Scalar[dt](1.0))


def test_dropout_statistical_rate_and_multi_dtype() raises:
    check_dropout_stats[DType.float32]()
    check_dropout_stats[DType.float64]()
    check_dropout_stats[DType.bfloat16]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
