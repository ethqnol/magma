from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import dtype, nelts
from magma.autograd import Graph, OP, Symbol
from magma.nn import CrossEntropyLoss, MSELoss, Model, Tensor, TensorShape
from magma.utils.tensorutils import fill


def test_MSE_perfect() raises:
    comptime y_pred_shape = TensorShape(2, 10)
    comptime y_true_shape = TensorShape(2, 10)

    def create_graph() -> Graph:
        var g = Graph()

        var y_pred = g.input(y_pred_shape)
        var y_true = g.input(y_true_shape)

        var loss = MSELoss()(g, y_pred, y_true)

        g.out(loss)

        return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 3)

    var y_pred = Tensor[dtype](y_pred_shape)
    var y_true = Tensor[dtype](y_true_shape)

    fill(y_pred, 1)
    fill(y_true, 1)

    var model = Model[graph](inference_only=True)

    var loss = model.inference(y_pred, y_true)[0].copy()

    assert_equal(loss.dim(0), 1)
    assert_equal(loss[0], Scalar[dtype](0))


def test_MSE_imperfect() raises:
    comptime y_pred_shape = TensorShape(1, 10)
    comptime y_true_shape = TensorShape(1, 10)

    def create_graph() -> Graph:
        var g = Graph()

        var y_pred = g.input(y_pred_shape)
        var y_true = g.input(y_true_shape)

        var loss = MSELoss()(g, y_pred, y_true)

        g.out(loss)

        return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 3)

    var y_pred = Tensor[dtype](y_pred_shape)
    var y_true = Tensor[dtype](y_true_shape)

    fill(y_pred, 1)

    for i in range(10):
        y_true[i] = Scalar[dtype](i)

    var model = Model[graph](inference_only=True)

    var loss = model.inference(y_pred, y_true)[0].copy()

    var expected_loss: Scalar[dtype] = 0.0

    for i in range(10):
        expected_loss += (y_pred[i] - y_true[i]) ** 2

    expected_loss = expected_loss / Scalar[dtype](y_true_shape[1])

    assert_almost_equal(loss[0], expected_loss)


def test_CrossEntropy_perfect() raises:
    comptime y_pred_shape = TensorShape(2, 3)
    comptime y_true_shape = TensorShape(2, 3)

    def create_graph() -> Graph:
        var g = Graph()

        var y_pred = g.input(y_pred_shape)
        var y_true = g.input(y_true_shape)

        var loss = CrossEntropyLoss()(g, y_pred, y_true)

        g.out(loss)

        return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 9)

    var y_pred = Tensor[dtype](y_pred_shape)
    var y_true = Tensor[dtype](y_true_shape)

    y_pred[0 * y_pred.dim(1) + 0] = 0.1
    y_pred[0 * y_pred.dim(1) + 1] = 0.2
    y_pred[0 * y_pred.dim(1) + 2] = 0.7
    y_true[0 * y_true.dim(1) + 0] = 0
    y_true[0 * y_true.dim(1) + 1] = 0
    y_true[0 * y_true.dim(1) + 2] = 1

    y_pred[1 * y_pred.dim(1) + 0] = 0.7
    y_pred[1 * y_pred.dim(1) + 1] = 0.2
    y_pred[1 * y_pred.dim(1) + 2] = 0.1
    y_true[1 * y_true.dim(1) + 0] = 1
    y_true[1 * y_true.dim(1) + 1] = 0
    y_true[1 * y_true.dim(1) + 2] = 0

    var model = Model[graph](inference_only=True)

    var loss = model.inference(y_pred, y_true)[0].copy()

    assert_equal(loss.shape(), TensorShape(1))
    assert_almost_equal(loss[0], Float32(0.76794958))


def test_CrossEntropy_imperfect() raises:
    comptime y_pred_shape = TensorShape(2, 3)
    comptime y_true_shape = TensorShape(2, 3)

    def create_graph() -> Graph:
        var g = Graph()

        var y_pred = g.input(y_pred_shape)
        var y_true = g.input(y_true_shape)

        var loss = CrossEntropyLoss()(g, y_pred, y_true)

        g.out(loss)

        return g^

    comptime graph = create_graph()

    var y_pred = Tensor[dtype](y_pred_shape)
    var y_true = Tensor[dtype](y_true_shape)

    y_pred[0 * y_pred.dim(1) + 0] = 0.1
    y_pred[0 * y_pred.dim(1) + 1] = 0.2
    y_pred[0 * y_pred.dim(1) + 2] = 0.7
    y_true[0 * y_true.dim(1) + 0] = 0
    y_true[0 * y_true.dim(1) + 1] = 1
    y_true[0 * y_true.dim(1) + 2] = 0

    y_pred[1 * y_pred.dim(1) + 0] = 0.7
    y_pred[1 * y_pred.dim(1) + 1] = 0.2
    y_pred[1 * y_pred.dim(1) + 2] = 0.1
    y_true[1 * y_true.dim(1) + 0] = 0
    y_true[1 * y_true.dim(1) + 1] = 0
    y_true[1 * y_true.dim(1) + 2] = 1

    var model = Model[graph](inference_only=True)

    var loss = model.inference(y_pred, y_true)[0].copy()

    assert_equal(loss.shape(), TensorShape(1))
    assert_almost_equal(loss[0], Float32(1.31794953))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
