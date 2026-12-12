from std.random import rand
from std.python import Python
from std.utils.numerics import max_finite
from std.testing import TestSuite, assert_almost_equal

from magma import dtype
from magma.autograd import Graph, OP
from magma.nn import Tensor, TensorShape, Model, MSELoss, optim
from magma.utils.rand_utils import MersenneTwister
from magma.autograd.params import Param

from tests import to_numpy, to_tensor


def create_linear_regression(
    batch_size: Int,
    n_outputs: Int,
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(batch_size, 13))

    var l1_w = g.param(
        TensorShape(13, n_outputs), init=Param(linear1_weights.copy())
    )
    var l1_b = g.param(TensorShape(n_outputs), init=Param(linear1_bias.copy()))
    var res = g.op(OP.DOT, x, l1_w)
    var out = g.op(OP.ADD, res, l1_b)
    g.out(out)

    var y_true = g.input(TensorShape(batch_size, n_outputs))
    var loss = MSELoss(g, out, y_true)
    g.loss(loss)

    return g^


def run_mojo[
    batch_size: Int,
    n_outputs: Int,
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
](
    epochs: Int,
    learning_rate: Float64,
    inputs: Tensor[dtype],
    labels: Tensor[dtype],
) -> List[Scalar[dtype]]:
    comptime graph = create_linear_regression(
        batch_size,
        n_outputs,
        linear1_weights,
        linear1_bias,
    )

    var model = Model[graph]()
    var optimizer = optim.Adam[graph](
        model.parameters, lr=learning_rate.cast[dtype]()
    )

    var losses = List[Scalar[dtype]]()

    for _ in range(epochs):
        var loss = model.forward(inputs, labels)[0]

        # Backward pass
        optimizer.zero_grad()
        model.backward()
        optimizer.step()

        losses.append(loss)

    return losses^


def run_torch(
    epochs: Int,
    learning_rate: Float64,
    inputs: Tensor[dtype],
    labels: Tensor[dtype],
    linear1_weights: Tensor[dtype],
    linear1_bias: Tensor[dtype],
) raises -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]]()

    var torch = Python.import_module("torch")
    Python.add_to_path("./tests/python")
    var torch_models = Python.import_module("test_models_torch")

    var py_inputs = torch.from_numpy(to_numpy(inputs)).requires_grad_(True)
    var py_labels = torch.from_numpy(to_numpy(labels)).requires_grad_(True)

    var py_l1_w = torch.from_numpy(to_numpy(linear1_weights)).requires_grad_(
        True
    )
    var py_l1_b = torch.from_numpy(to_numpy(linear1_bias)).requires_grad_(True)

    var regression = torch_models.LinearRegression(py_l1_w, py_l1_b)

    var loss_func = torch_models.MSELoss()
    var optimizer = torch.optim.Adam(regression.parameters(), learning_rate)

    for _ in range(epochs):
        var output = regression.forward(py_inputs)
        var loss = loss_func(output, py_labels)

        _ = optimizer.zero_grad()
        _ = loss.backward()
        _ = optimizer.step()

        out.append(to_tensor(loss.detach().numpy())[0].cast[dtype]())

    return out^


def create_weights(num_elements: Int, zero: Bool) -> List[Scalar[dtype]]:
    var prng = MersenneTwister(123456)
    var weights = List[Scalar[dtype]](capacity=num_elements)
    for _ in range(num_elements):
        if zero:
            weights.append(Scalar[dtype](0.0))
        else:
            var rand_float = (
                prng.next().cast[dtype]()
                / max_finite[DType.int32]().cast[dtype]()
            )
            weights.append(Scalar[dtype](rand_float / 10))
    return weights^


def dv_to_tensor(dv: List[Scalar[dtype]], shape: TensorShape) -> Tensor[dtype]:
    var t = Tensor[dtype](shape)
    for i in range(t.num_elements()):
        t[i] = dv[i]
    return t^


def test_linear_regression() raises:
    comptime learning_rate = 1e-3
    comptime epochs = 100
    comptime batch_size = 64
    comptime n_outputs = 10

    var inputs = Tensor[dtype](batch_size, 13)
    rand(inputs.data(), inputs.num_elements())
    var labels = Tensor[dtype](batch_size, n_outputs)
    for i in range(batch_size):
        for j in range(n_outputs):
            labels[i * n_outputs + j] = 1

    comptime l1_w_shape = TensorShape(13, n_outputs)
    comptime linear1_weights = create_weights(
        l1_w_shape.num_elements(), zero=False
    )
    comptime l1_b_shape = TensorShape(n_outputs)
    comptime linear1_bias = create_weights(
        l1_b_shape.num_elements(), zero=False
    )

    var losses_mojo = run_mojo[
        batch_size, n_outputs, linear1_weights, linear1_bias
    ](
        epochs,
        learning_rate,
        inputs,
        labels,
    )

    var losses_torch = run_torch(
        epochs,
        learning_rate,
        inputs,
        labels,
        dv_to_tensor(materialize[linear1_weights](), l1_w_shape),
        dv_to_tensor(materialize[linear1_bias](), l1_b_shape),
    )

    for i in range(epochs):
        assert_almost_equal(losses_mojo[i], losses_torch[i], rtol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
