from std.math import sqrt
from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import dtype
from magma.autograd import Graph, OP
from magma.autograd.params import Param
from magma.nn import Model, Optimizer, Tensor, TensorShape, optim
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
