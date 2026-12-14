from std.math import cos, pi, sqrt
from std.testing import TestSuite, assert_almost_equal, assert_equal
from std.utils.numerics import inf

from magma import dtype
from magma.autograd import Graph, OP
from magma.autograd.params import Param
from magma.nn import (
    CosineAnnealingLR,
    LRScheduler,
    LinearLR,
    Model,
    Optimizer,
    Tensor,
    TensorShape,
    WarmupCosineLR,
    optim,
)
from magma.utils.tensorutils import fill


def create_param_graph[size: Int]() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(1, size))
    var w = g.param(
        TensorShape(1, size),
        init=Param(List[Scalar[dtype]](length=size, fill=Scalar[dtype](1.0))),
    )
    var y = g.op(OP.ADD, x, w)
    g.out(y)
    g.loss(y)
    return g^


def run_generic_step[O: Optimizer](mut opt: O, lr: Scalar[dtype]):
    opt.set_lr(lr)
    opt.step()


def test_adam_closed_form_non_simd() raises:
    comptime size = 13
    comptime g = create_param_graph[size]()
    comptime w_sym = g.params.symbols[0]

    var model = Model[g]()
    var opt = optim.Adam[g](model.parameters, lr=0.1, beta1=0.9, beta2=0.999)

    assert_equal(opt.get_lr(), Scalar[dtype](0.1))

    # Verify closed-form Adam updates across 3 steps on non-SIMD size=13.
    var x_in = Tensor[dtype](1, size)
    fill(x_in, 0.0)

    var p_exp: Float64 = 1.0
    var m_exp: Float64 = 0.0
    var v_exp: Float64 = 0.0
    comptime b1: Float64 = 0.9
    comptime b2: Float64 = 0.999
    comptime eps: Float64 = 1e-8

    for step_idx in range(1, 4):
        _ = model.forward(x_in)
        opt.zero_grad()
        # Set heterogeneous per-element gradients to catch SIMD/tail bugs.
        for i in range(size):
            model.parameters.grads.mut_view(w_sym)[i] = Scalar[dtype](0.25)
        opt.step()

        var grad: Float64 = 0.25
        m_exp = b1 * m_exp + (1.0 - b1) * grad
        v_exp = b2 * v_exp + (1.0 - b2) * grad * grad
        var m_hat = m_exp / (1.0 - b1**step_idx)
        var v_hat = v_exp / (1.0 - b2**step_idx)
        p_exp = p_exp - 0.1 * (m_hat / (sqrt(v_hat) + eps))

        for i in range(size):
            assert_almost_equal(
                model.parameters.tensors.view(w_sym)[i],
                Scalar[dtype](p_exp),
                atol=1e-6,
                rtol=1e-6,
            )


def test_optimizer_trait_zero_grad_and_heterogeneous_tails() raises:
    comptime size = 37
    comptime g = create_param_graph[size]()
    comptime w_sym = g.params.symbols[0]

    var model = Model[g]()
    var opt = optim.Adam[g](model.parameters, lr=0.05)

    for i in range(size):
        model.parameters.grads.mut_view(w_sym)[i] = Scalar[dtype](
            Float64(i + 1) * 0.1
        )

    run_generic_step(opt, Scalar[dtype](0.02))
    assert_equal(opt.get_lr(), Scalar[dtype](0.02))

    # Every coordinate including SIMD tail should be updated by step 1:
    # m_hat = g, v_hat = g^2 -> update = -lr * sign(g) = -0.02
    for i in range(size):
        assert_almost_equal(
            model.parameters.tensors.view(w_sym)[i],
            Scalar[dtype](0.98),
            atol=1e-6,
            rtol=1e-6,
        )

    opt.zero_grad()
    for i in range(size):
        assert_equal(model.parameters.grads.view(w_sym)[i], Scalar[dtype](0.0))


def create_two_param_graph[dt: DType, size: Int]() -> Graph:
    var g = Graph(default_dtype=dt)
    var x = g.input(TensorShape(1, size), dtype=dt)
    var w = g.param(
        TensorShape(1, size),
        init=Param(List[Scalar[dt]](length=size, fill=Scalar[dt](2.0))),
        dtype=dt,
        weight_decay=True,
    )
    var b = g.param(
        TensorShape(1, size),
        init=Param(List[Scalar[dt]](length=size, fill=Scalar[dt](-1.5))),
        dtype=dt,
        weight_decay=False,
    )
    var y = g.op(OP.ADD, g.op(OP.MUL, x, w), b)
    g.out(y)
    g.loss(y)
    return g^


def test_adamw_decoupled_wd_and_no_decay_flag() raises:
    comptime size = 13
    comptime g = create_two_param_graph[DType.float64, size]()
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]

    var model = Model[g, DType.float64]()
    comptime lr: Float64 = 0.05
    comptime b1: Float64 = 0.9
    comptime b2: Float64 = 0.999
    comptime eps: Float64 = 1e-8
    comptime wd: Float64 = 0.2
    var opt = optim.AdamW[g](
        model.parameters,
        lr=lr,
        beta1=b1,
        beta2=b2,
        epsilon=eps,
        weight_decay=wd,
    )

    var w_exp: Float64 = 2.0
    var mw_exp: Float64 = 0.0
    var vw_exp: Float64 = 0.0

    var b_exp: Float64 = -1.5
    var mb_exp: Float64 = 0.0
    var vb_exp: Float64 = 0.0

    for step_idx in range(1, 5):
        var gw = 0.3 * Float64(step_idx)
        var gb = -0.2 * Float64(step_idx)
        for i in range(size):
            model.parameters.grads.mut_view[DType.float64](w_sym)[i] = gw
            model.parameters.grads.mut_view[DType.float64](b_sym)[i] = gb
        opt.step()

        # Decoupled weight decay applies to w, NOT to b, and NOT into moments.
        w_exp = w_exp - lr * wd * w_exp
        mw_exp = b1 * mw_exp + (1.0 - b1) * gw
        vw_exp = b2 * vw_exp + (1.0 - b2) * gw * gw
        w_exp = w_exp - lr * (
            (mw_exp / (1.0 - b1**step_idx))
            / (sqrt(vw_exp / (1.0 - b2**step_idx)) + eps)
        )

        mb_exp = b1 * mb_exp + (1.0 - b1) * gb
        vb_exp = b2 * vb_exp + (1.0 - b2) * gb * gb
        b_exp = b_exp - lr * (
            (mb_exp / (1.0 - b1**step_idx))
            / (sqrt(vb_exp / (1.0 - b2**step_idx)) + eps)
        )

        for i in range(size):
            assert_almost_equal(
                model.parameters.tensors.view[DType.float64](w_sym)[i],
                w_exp,
                atol=1e-12,
                rtol=1e-12,
            )
            assert_almost_equal(
                model.parameters.tensors.view[DType.float64](b_sym)[i],
                b_exp,
                atol=1e-12,
                rtol=1e-12,
            )


def test_sgd_plain_momentum_dampening_nesterov_and_wd() raises:
    comptime size = 11
    comptime g = create_two_param_graph[DType.float64, size]()
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]

    # 1. Plain SGD with weight_decay=0.1 (only applied to w).
    var m1 = Model[g, DType.float64]()
    var opt1 = optim.SGD[g](m1.parameters, lr=0.1, weight_decay=0.1)
    var w1: Float64 = 2.0
    var b1: Float64 = -1.5
    for step_idx in range(1, 4):
        var gw = 0.4 * Float64(step_idx)
        var gb = -0.3 * Float64(step_idx)
        for i in range(size):
            m1.parameters.grads.mut_view[DType.float64](w_sym)[i] = gw
            m1.parameters.grads.mut_view[DType.float64](b_sym)[i] = gb
        opt1.step()
        w1 = w1 - 0.1 * (gw + 0.1 * w1)
        b1 = b1 - 0.1 * gb
        for i in range(size):
            assert_almost_equal(
                m1.parameters.tensors.view[DType.float64](w_sym)[i],
                w1,
                atol=1e-12,
                rtol=1e-12,
            )
            assert_almost_equal(
                m1.parameters.tensors.view[DType.float64](b_sym)[i],
                b1,
                atol=1e-12,
                rtol=1e-12,
            )

    # 2. Momentum + dampening + weight_decay (checks step-1 b_1 = g_1!).
    var m2 = Model[g, DType.float64]()
    var opt2 = optim.SGD[g](
        m2.parameters, lr=0.05, momentum=0.9, dampening=0.25, weight_decay=0.05
    )
    var w2: Float64 = 2.0
    var b2: Float64 = -1.5
    var vw2: Float64 = 0.0
    var vb2: Float64 = 0.0
    for step_idx in range(1, 5):
        var gw = 0.25 * Float64(step_idx)
        var gb = -0.15 * Float64(step_idx)
        for i in range(size):
            m2.parameters.grads.mut_view[DType.float64](w_sym)[i] = gw
            m2.parameters.grads.mut_view[DType.float64](b_sym)[i] = gb
        opt2.step()
        var dw = gw + 0.05 * w2
        var db = gb
        if step_idx == 1:
            vw2 = dw
            vb2 = db
        else:
            vw2 = 0.9 * vw2 + 0.75 * dw
            vb2 = 0.9 * vb2 + 0.75 * db
        w2 = w2 - 0.05 * vw2
        b2 = b2 - 0.05 * vb2
        for i in range(size):
            assert_almost_equal(
                m2.parameters.tensors.view[DType.float64](w_sym)[i],
                w2,
                atol=1e-12,
                rtol=1e-12,
            )
            assert_almost_equal(
                m2.parameters.tensors.view[DType.float64](b_sym)[i],
                b2,
                atol=1e-12,
                rtol=1e-12,
            )

    # 3. Nesterov momentum + weight_decay.
    var m3 = Model[g, DType.float64]()
    var opt3 = optim.SGD[g](
        m3.parameters,
        lr=0.05,
        momentum=0.9,
        dampening=0.0,
        weight_decay=0.05,
        nesterov=True,
    )
    var w3: Float64 = 2.0
    var b3: Float64 = -1.5
    var vw3: Float64 = 0.0
    var vb3: Float64 = 0.0
    for step_idx in range(1, 5):
        var gw = 0.2 * Float64(step_idx)
        var gb = -0.1 * Float64(step_idx)
        for i in range(size):
            m3.parameters.grads.mut_view[DType.float64](w_sym)[i] = gw
            m3.parameters.grads.mut_view[DType.float64](b_sym)[i] = gb
        opt3.step()
        var dw = gw + 0.05 * w3
        var db = gb
        if step_idx == 1:
            vw3 = dw
            vb3 = db
        else:
            vw3 = 0.9 * vw3 + dw
            vb3 = 0.9 * vb3 + db
        w3 = w3 - 0.05 * (dw + 0.9 * vw3)
        b3 = b3 - 0.05 * (db + 0.9 * vb3)
        for i in range(size):
            assert_almost_equal(
                m3.parameters.tensors.view[DType.float64](w_sym)[i],
                w3,
                atol=1e-12,
                rtol=1e-12,
            )
            assert_almost_equal(
                m3.parameters.tensors.view[DType.float64](b_sym)[i],
                b3,
                atol=1e-12,
                rtol=1e-12,
            )


def test_clip_grad_norm_l2_l1_linf_and_edge_cases() raises:
    comptime size = 5
    comptime g = create_two_param_graph[DType.float64, size]()
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]

    var model = Model[g, DType.float64]()
    # Fill w_grad = 3.0 (5 elems), b_grad = -4.0 (5 elems)
    # L2 norm = sqrt(5*9 + 5*16) = sqrt(125)
    for i in range(size):
        model.parameters.grads.mut_view[DType.float64](w_sym)[i] = 3.0
        model.parameters.grads.mut_view[DType.float64](b_sym)[i] = -4.0

    var expected_l2 = sqrt(125.0)
    var n_no_clip = optim.clip_grad_norm[g](model.parameters, max_norm=20.0)
    assert_almost_equal(n_no_clip, expected_l2, atol=1e-12, rtol=1e-12)
    # Gradients should be untouched when total_norm <= max_norm.
    assert_almost_equal(
        model.parameters.grads.view[DType.float64](w_sym)[0],
        3.0,
        atol=1e-12,
        rtol=1e-12,
    )

    # Clip to max_norm=2.0.
    var n_clipped = optim.clip_grad_norm[g](model.parameters, max_norm=2.0)
    assert_almost_equal(n_clipped, expected_l2, atol=1e-12, rtol=1e-12)
    var scale = 2.0 / (expected_l2 + 1e-6)
    for i in range(size):
        assert_almost_equal(
            model.parameters.grads.view[DType.float64](w_sym)[i],
            3.0 * scale,
            atol=1e-12,
            rtol=1e-12,
        )
        assert_almost_equal(
            model.parameters.grads.view[DType.float64](b_sym)[i],
            -4.0 * scale,
            atol=1e-12,
            rtol=1e-12,
        )

    # Test L1 and L-inf norms.
    for i in range(size):
        model.parameters.grads.mut_view[DType.float64](w_sym)[i] = 1.0
        model.parameters.grads.mut_view[DType.float64](b_sym)[i] = -5.0
    var l1 = optim.clip_grad_norm[g](
        model.parameters, max_norm=100.0, norm_type=1.0
    )
    assert_almost_equal(l1, 30.0, atol=1e-12, rtol=1e-12)
    var linf = optim.clip_grad_norm[g](
        model.parameters, max_norm=2.5, norm_type=inf[DType.float64]()
    )
    assert_almost_equal(linf, 5.0, atol=1e-12, rtol=1e-12)
    var inf_scale = 2.5 / (5.0 + 1e-6)
    assert_almost_equal(
        model.parameters.grads.view[DType.float64](b_sym)[0],
        -5.0 * inf_scale,
        atol=1e-12,
        rtol=1e-12,
    )

    # Edge case: max_norm == 0.0 zeros all finite grads, and zero grads stay 0.
    _ = optim.clip_grad_norm[g](model.parameters, max_norm=0.0)
    for i in range(size):
        assert_equal(model.parameters.grads.view[DType.float64](w_sym)[i], 0.0)
        assert_equal(model.parameters.grads.view[DType.float64](b_sym)[i], 0.0)
    var zero_norm = optim.clip_grad_norm[g](model.parameters, max_norm=1.0)
    assert_equal(zero_norm, 0.0)


def step_scheduler_generic[
    S: LRScheduler, O: Optimizer
](mut sched: S, mut opt: O) -> Float64:
    return sched.step(opt)


def test_lr_schedulers_closed_form_and_trait() raises:
    comptime g = create_param_graph[4]()
    var model = Model[g]()
    var opt = optim.AdamW[g](model.parameters, lr=0.1)

    # 1. LinearLR
    var lin = LinearLR(
        base_lr=0.1, start_factor=0.2, end_factor=1.0, total_iters=4
    )
    assert_almost_equal(lin.get_last_lr(), 0.02, atol=1e-12, rtol=1e-12)
    _ = lin.apply(opt)
    assert_almost_equal(opt.get_lr_f64(), 0.02, atol=1e-12, rtol=1e-12)
    assert_almost_equal(
        step_scheduler_generic(lin, opt), 0.04, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(
        step_scheduler_generic(lin, opt), 0.06, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(
        step_scheduler_generic(lin, opt), 0.08, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(
        step_scheduler_generic(lin, opt), 0.10, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(
        step_scheduler_generic(lin, opt), 0.10, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(opt.get_lr_f64(), 0.10, atol=1e-12, rtol=1e-12)

    # total_iters == 0 edge case
    var lin0 = LinearLR(
        base_lr=0.1, start_factor=0.2, end_factor=0.5, total_iters=0
    )
    assert_almost_equal(lin0.lr_at(0), 0.05, atol=1e-12, rtol=1e-12)

    # 2. CosineAnnealingLR
    var cos_sched = CosineAnnealingLR(base_lr=0.1, t_max=10, eta_min=0.01)
    assert_almost_equal(cos_sched.lr_at(0), 0.1, atol=1e-12, rtol=1e-12)
    assert_almost_equal(cos_sched.lr_at(5), 0.055, atol=1e-12, rtol=1e-12)
    assert_almost_equal(cos_sched.lr_at(10), 0.01, atol=1e-12, rtol=1e-12)
    assert_almost_equal(cos_sched.lr_at(20), 0.1, atol=1e-12, rtol=1e-12)

    # 3. WarmupCosineLR (clamped at min_lr after total_steps)
    var wc = WarmupCosineLR(
        base_lr=0.1, warmup_steps=4, total_steps=12, min_lr=0.01
    )
    assert_almost_equal(wc.lr_at(0), 0.0, atol=1e-12, rtol=1e-12)
    assert_almost_equal(wc.lr_at(2), 0.05, atol=1e-12, rtol=1e-12)
    assert_almost_equal(wc.lr_at(4), 0.1, atol=1e-12, rtol=1e-12)
    assert_almost_equal(wc.lr_at(8), 0.055, atol=1e-12, rtol=1e-12)
    assert_almost_equal(wc.lr_at(12), 0.01, atol=1e-12, rtol=1e-12)
    assert_almost_equal(wc.lr_at(25), 0.01, atol=1e-12, rtol=1e-12)
    for _ in range(4):
        _ = wc.step(opt)
    assert_almost_equal(opt.get_lr_f64(), 0.1, atol=1e-12, rtol=1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
