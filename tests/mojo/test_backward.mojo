from std.math import exp, log
from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import dtype, nelts
from magma.autograd import Graph, OP
from magma.autograd.attributes import AttributeVector, Attribute
from magma.autograd.params import Param
from magma.nn import Model, Tensor, TensorShape
from magma.utils.tensorutils import fill, tsum


from tests import (
    test_unary_op_backward,
    test_binary_op_backward,
    test_ternary_op_backward,
)


def test_ADD() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1 = Tensor[dtype](t1_shape)
    var t2 = Tensor[dtype](t2_shape)
    var ug = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(t2, 2.0)
    fill(ug, 1.0)

    var expected_grad = Tensor[dtype](ug_shape)
    fill(expected_grad, 1.0)
    test_binary_op_backward[OP.ADD, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad, expected_grad
    )


def test_SUB() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1 = Tensor[dtype](t1_shape)
    var t2 = Tensor[dtype](t2_shape)
    var ug = Tensor[dtype](ug_shape)
    fill(t1, 2.0)
    fill(t2, 1.0)
    fill(ug, 1.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    var expected_grad2 = Tensor[dtype](t2_shape)
    fill(expected_grad1, 1.0)
    fill(expected_grad2, -1.0)
    test_binary_op_backward[OP.SUB, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )


def test_MUL() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var t2: Tensor[dtype] = Tensor[dtype](t2_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(t2, 2.0)
    fill(ug, 1.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    var expected_grad2 = Tensor[dtype](t2_shape)
    fill(expected_grad1, 2.0)
    fill(expected_grad2, 1.0)
    test_binary_op_backward[OP.MUL, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )


def test_DIV() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var t2: Tensor[dtype] = Tensor[dtype](t2_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(t2, 2.0)
    fill(ug, 1.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    var expected_grad2 = Tensor[dtype](t2_shape)
    fill(expected_grad1, 1.0 / 2.0)
    fill(expected_grad2, Scalar[dtype](-1.0 / (2.0**2)))
    test_binary_op_backward[OP.DIV, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )


def test_DOT() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(3, 2)
    comptime ug_shape = TensorShape(2, 2)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var t2: Tensor[dtype] = Tensor[dtype](t2_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(t2, 2.0)
    fill(ug, 1.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    var expected_grad2 = Tensor[dtype](t2_shape)
    fill(expected_grad1, 4.0)
    fill(expected_grad2, 2.0)
    test_binary_op_backward[OP.DOT, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )


def test_DOT_batched_and_broadcast() raises:
    # Case 1: 3D batched backward (2, 3, 4) @ (2, 4, 2) with ug (2, 3, 2)
    comptime b_t1_shape = TensorShape(2, 3, 4)
    comptime b_t2_shape = TensorShape(2, 4, 2)
    comptime b_ug_shape = TensorShape(2, 3, 2)
    var bt1 = Tensor[dtype](b_t1_shape)
    var bt2 = Tensor[dtype](b_t2_shape)
    var bug = Tensor[dtype](b_ug_shape)
    var expected_bgrad1 = Tensor[dtype](b_t1_shape)
    var expected_bgrad2 = Tensor[dtype](b_t2_shape)

    for i in range(12):
        bt1[i] = 1.0
        bt1[12 + i] = 2.0
        expected_bgrad1[i] = 6.0
        expected_bgrad1[12 + i] = 2.0
    for i in range(8):
        bt2[i] = 3.0
        bt2[8 + i] = 0.5
        expected_bgrad2[i] = 3.0
        expected_bgrad2[8 + i] = 12.0
    for i in range(6):
        bug[i] = 1.0
        bug[6 + i] = 2.0

    test_binary_op_backward[OP.DOT, b_t1_shape, b_t2_shape, b_ug_shape](
        bt1, bt2, bug, expected_bgrad1, expected_bgrad2
    )

    # Case 2: 3D x 2D broadcast backward (2, 3, 4) @ (4, 2) sums grad into (4, 2)
    comptime c_t2_shape = TensorShape(4, 2)
    var ct2 = Tensor[dtype](c_t2_shape)
    fill(ct2, 1.5)
    var expected_cgrad1 = Tensor[dtype](b_t1_shape)
    for i in range(12):
        expected_cgrad1[i] = 3.0
        expected_cgrad1[12 + i] = 6.0
    var expected_cgrad2 = Tensor[dtype](c_t2_shape)
    fill(expected_cgrad2, 15.0)

    test_binary_op_backward[OP.DOT, b_t1_shape, c_t2_shape, b_ug_shape](
        bt1, ct2, bug, expected_cgrad1, expected_cgrad2
    )


def test_EXP() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 2.0)
    fill(ug, 5.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    fill(expected_grad1, 5.0 * exp(Scalar[dtype](2.0)))
    test_unary_op_backward[OP.EXP, t1_shape, ug_shape](t1, ug, expected_grad1)


def test_LOG() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 2.0)
    fill(ug, 5.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    fill(expected_grad1, 5.0 / 2.0)
    test_unary_op_backward[OP.LOG, t1_shape, ug_shape](t1, ug, expected_grad1)


def test_POW() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime t2_shape = TensorShape(1)
    comptime ug_shape = TensorShape(2, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var t2: Tensor[dtype] = Tensor[dtype](t2_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 2.0)
    t2[0] = 2
    fill(ug, 1.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    var expected_grad2 = Tensor[dtype](t2_shape)
    fill(expected_grad1, 4.0)
    var temp = Tensor[dtype](2, 3)
    fill(temp, (2**2) * log(Scalar[dtype](2.0)))
    expected_grad2[0] = tsum(temp)

    test_binary_op_backward[OP.POW, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )

    fill(t1, 0.0)
    fill(t2, 0)
    fill(ug, 1.0)
    fill(expected_grad1, 0.0)
    fill(expected_grad2, 0.0)

    test_binary_op_backward[OP.POW, t1_shape, t2_shape, ug_shape](
        t1, t2, ug, expected_grad1, expected_grad2
    )


def test_SUM() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(ug, 9.0)

    var expected_grad1 = Tensor[dtype](t1_shape)
    fill(expected_grad1, 9.0)
    test_unary_op_backward[OP.SUM, t1_shape, ug_shape](t1, ug, expected_grad1)


def test_SUM_0() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(1, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    ug[0] = 0.0
    ug[1] = 1.0
    ug[2] = 2.0

    comptime attributes = AttributeVector(Attribute("axis", 0))
    var expected_grad1 = Tensor[dtype](t1_shape)
    for i in range(expected_grad1.num_elements()):
        expected_grad1[i] = Scalar[dtype](i % 3)

    test_unary_op_backward[OP.SUM, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad1
    )


def test_SUM_1() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    ug[0] = 0.0
    ug[1] = 1.0

    comptime attributes = AttributeVector(Attribute("axis", 1))
    var expected_grad1 = Tensor[dtype](t1_shape)
    for i in range(expected_grad1.num_elements()):
        expected_grad1[i] = Scalar[dtype](0 if i < 3 else 1)

    test_unary_op_backward[OP.SUM, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad1
    )


def test_MAX() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    t1[0] = 2.0
    t1[1] = 2.0
    fill(ug, 9.0)

    var expected_grad = Tensor[dtype](t1_shape)
    expected_grad[0] = 4.5
    expected_grad[1] = 4.5
    test_unary_op_backward[OP.MAX, t1_shape, ug_shape](t1, ug, expected_grad)


def test_MAX_0() raises:
    comptime t1_shape = TensorShape(2, 3, 2)
    comptime ug_shape = TensorShape(1, 3, 2)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    for i in range(t1.num_elements()):
        t1[i] = Scalar[dtype](i + 1)
    t1[0] = 7.0

    fill(ug, 2.0)

    comptime attributes = AttributeVector(Attribute("axis", 0))
    var expected_grad = Tensor[dtype](t1_shape)
    expected_grad[0] = 1.0
    expected_grad[6] = 1.0
    expected_grad[7] = 2.0
    expected_grad[8] = 2.0
    expected_grad[9] = 2.0
    expected_grad[10] = 2.0
    expected_grad[11] = 2.0

    test_unary_op_backward[OP.MAX, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad
    )


def test_MAX_1() raises:
    comptime t1_shape = TensorShape(2, 3, 2)
    comptime ug_shape = TensorShape(2, 1, 2)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    for i in range(t1.num_elements()):
        t1[i] = Scalar[dtype](i + 1)
    t1[0] = 5.0
    fill(ug, 2.0)

    comptime attributes = AttributeVector(Attribute("axis", 1))
    var expected_grad = Tensor[dtype](t1_shape)
    expected_grad[0] = 1.0
    expected_grad[4] = 1.0
    expected_grad[5] = 2.0
    expected_grad[10] = 2.0
    expected_grad[11] = 2.0

    test_unary_op_backward[OP.MAX, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad
    )


def test_MAX_2() raises:
    comptime t1_shape = TensorShape(2, 3, 2)
    comptime ug_shape = TensorShape(2, 3, 1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    for i in range(t1.num_elements()):
        t1[i] = Scalar[dtype](i + 1)
    t1[0] = 2.0
    fill(ug, 2.0)

    comptime attributes = AttributeVector(Attribute("axis", 2))
    var expected_grad = Tensor[dtype](t1_shape)
    expected_grad[0] = 1.0
    expected_grad[1] = 1.0
    expected_grad[3] = 2.0
    expected_grad[5] = 2.0
    expected_grad[7] = 2.0
    expected_grad[9] = 2.0
    expected_grad[11] = 2.0

    test_unary_op_backward[OP.MAX, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad
    )


def test_MEAN() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(ug, 9.0)

    var expected_grad = Tensor[dtype](t1_shape)
    fill(expected_grad, 9.0 / 6.0)
    test_unary_op_backward[OP.MEAN, t1_shape, ug_shape](t1, ug, expected_grad)


def test_MEAN_0() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(1, 3)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(ug, 3.0)

    comptime attributes = AttributeVector(Attribute("axis", 0))
    var expected_grad = Tensor[dtype](t1_shape)
    for i in range(expected_grad.num_elements()):
        expected_grad[i] = Scalar[dtype](1.0 / Float64(t1_shape[0]) * 3.0)

    test_unary_op_backward[OP.MEAN, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad
    )


def test_MEAN_1() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(2, 1)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(t1, 1.0)
    fill(ug, 3.0)

    comptime attributes = AttributeVector(Attribute("axis", 1))
    var expected_grad = Tensor[dtype](t1_shape)
    for i in range(expected_grad.num_elements()):
        expected_grad[i] = Scalar[dtype](1.0 / Float64(t1_shape[1]) * 3.0)

    test_unary_op_backward[OP.MEAN, t1_shape, ug_shape, attributes](
        t1, ug, expected_grad
    )


def test_TRANSPOSE() raises:
    comptime t1_shape = TensorShape(2, 3, 4)
    comptime ug_shape = TensorShape(4, 3, 2)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)

    def arange(mut t: Tensor[dtype]):
        var n = t.num_elements()
        for i in range(n):
            t[i] = Scalar[dtype](i + 1)

    arange(t1)
    arange(ug)

    # No attributes is reversion the order
    var expected_grad = Tensor[dtype](t1_shape)
    var t1_strides = t1_shape.strides()
    for i in range(ug_shape[0]):
        for j in range(ug_shape[1]):
            for k in range(ug_shape[2]):
                expected_grad[k * t1_strides[0] + j * t1_strides[1] + i] = ug[
                    i * ug_shape[1] * ug_shape[2] + j * ug_shape[2] + k
                ]

    test_unary_op_backward[OP.TRANSPOSE, t1_shape, ug_shape](
        t1, ug, expected_grad
    )

    # Test Transpose 1, 2, 0
    comptime ug_shape_2 = TensorShape(3, 4, 2)
    ug = Tensor[dtype](ug_shape_2)
    arange(ug)

    comptime attributes_2 = AttributeVector(
        Attribute("axes", TensorShape(1, 2, 0))
    )
    expected_grad = Tensor[dtype](t1_shape)
    for i in range(ug_shape_2[0]):
        for j in range(ug_shape_2[1]):
            for k in range(ug_shape_2[2]):
                expected_grad[k * t1_strides[0] + i * t1_strides[1] + j] = ug[
                    i * ug_shape_2[1] * ug_shape_2[2] + j * ug_shape_2[2] + k
                ]

    test_unary_op_backward[OP.TRANSPOSE, t1_shape, ug_shape_2, attributes_2](
        t1, ug, expected_grad
    )


def test_FLATTEN() raises:
    comptime t1_shape = TensorShape(2, 3)
    comptime ug_shape = TensorShape(t1_shape.num_elements())
    var t1 = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    fill(ug, 1.0)
    assert_equal(ug.dim(0), 6)

    var expected_grad1 = Tensor[dtype](t1_shape)
    fill(expected_grad1, 1.0)
    test_unary_op_backward[OP.FLATTEN, t1_shape, ug_shape](
        t1, ug, expected_grad1
    )


def test_RESHAPE() raises:
    comptime t1_shape = TensorShape(2, 2, 5)
    comptime ug_shape = TensorShape(2, 10)

    var t1 = Tensor[dtype](t1_shape)
    var ug: Tensor[dtype] = Tensor[dtype](ug_shape)
    var expected_grad = Tensor[dtype](t1_shape)
    for i in range(20):
        ug[i] = Scalar[dtype](i + 1)
        expected_grad[i] = Scalar[dtype](i + 1)

    test_unary_op_backward[OP.RESHAPE, t1_shape, ug_shape](
        t1, ug, expected_grad
    )


def create_fanout_graph() -> Graph:
    var g = Graph()
    var z = g.input(TensorShape(2, 3))
    var x = g.param(
        TensorShape(2, 3),
        init=Param(
            [
                Scalar[dtype](1.0),
                Scalar[dtype](2.0),
                Scalar[dtype](3.0),
                Scalar[dtype](-1.0),
                Scalar[dtype](0.0),
                Scalar[dtype](4.0),
            ]
        ),
    )
    var x2 = g.op(OP.MUL, x, x)
    var y = g.op(OP.ADD, x2, x)
    var out = g.op(OP.ADD, y, z)
    g.out(out)
    g.loss(out)
    return g^


def test_fanout_gradient_accumulation() raises:
    comptime g = create_fanout_graph()
    comptime x_sym = g.params.symbols[0]

    var model = Model[g]()
    var z_in = Tensor[dtype](2, 3)
    fill(z_in, 0.0)

    # First forward + backward: d/dx (x * x + x) = 2 * x + 1
    _ = model.forward(z_in)
    model.backward()
    var expected: List[Scalar[dtype]] = [
        Scalar[dtype](3.0),
        Scalar[dtype](5.0),
        Scalar[dtype](7.0),
        Scalar[dtype](-1.0),
        Scalar[dtype](1.0),
        Scalar[dtype](9.0),
    ]
    for i in range(6):
        assert_almost_equal(
            model.parameters.grads.view(x_sym)[i],
            expected[i],
            atol=1e-5,
            rtol=1e-5,
        )

    # Second backward after resetting grads with upper_grad = 2.0 must yield 2 * (2 * x + 1).
    model.parameters.grads.set_zero()
    var ug2 = Tensor[dtype](2, 3)
    fill(ug2, 2.0)
    _ = model.forward(z_in)
    model.backward(ug2)
    for i in range(6):
        assert_almost_equal(
            model.parameters.grads.view(x_sym)[i],
            Scalar[dtype](2.0) * expected[i],
            atol=1e-5,
            rtol=1e-5,
        )

    # Resetting grads and running standard backward restores 2 * x + 1.
    model.parameters.grads.set_zero()
    _ = model.forward(z_in)
    model.backward()
    for i in range(6):
        assert_almost_equal(
            model.parameters.grads.view(x_sym)[i],
            expected[i],
            atol=1e-5,
            rtol=1e-5,
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
