from std.math import sin
from std.random import rand
from std.python import Python
from std.utils.numerics import max_finite
from std.testing import TestSuite, assert_almost_equal

from magma import dtype
from magma.autograd import Graph, OP
import magma.nn.functional as F
from magma.nn import Tensor, TensorShape, Model, MSELoss, optim
from magma.utils.rand_utils import MersenneTwister
from magma.autograd.params import Param

from tests import to_numpy, to_tensor


def create_simple_nn(
    batch_size: Int,
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
    linear2_weights: List[Scalar[dtype]],
    linear2_bias: List[Scalar[dtype]],
    linear3_weights: List[Scalar[dtype]],
    linear3_bias: List[Scalar[dtype]],
) -> Graph:
    var g = Graph()

    var x = g.input(TensorShape(batch_size, 1))
    var y_true = g.input(TensorShape(batch_size, 1))

    # Linear 1
    var l1_w = g.param(TensorShape(1, 32), init=Param(linear1_weights.copy()))
    var l1_b = g.param(TensorShape(32), init=Param(linear1_bias.copy()))
    var res_1 = g.op(OP.DOT, x, l1_w)
    var x1 = g.op(OP.ADD, res_1, l1_b)

    # ReLU 1
    var x2 = F.relu(g, x1)

    # Linear 2
    var l2_w = g.param(TensorShape(32, 32), init=Param(linear2_weights.copy()))
    var l2_b = g.param(TensorShape(32), init=Param(linear2_bias.copy()))
    var res_2 = g.op(OP.DOT, x2, l2_w)
    var x3 = g.op(OP.ADD, res_2, l2_b)

    # ReLU 2
    var x4 = F.relu(g, x3)

    # Linear 3
    var l3_w = g.param(TensorShape(32, 1), init=Param(linear3_weights.copy()))
    var l3_b = g.param(TensorShape(1), init=Param(linear3_bias.copy()))
    var res_3 = g.op(OP.DOT, x4, l3_w)
    var y_pred = g.op(OP.ADD, res_3, l3_b)
    g.out(y_pred)

    var loss = MSELoss()(g, y_pred, y_true)
    g.loss(loss)

    return g^


def run_mojo[
    batch_size: Int,
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
    linear2_weights: List[Scalar[dtype]],
    linear2_bias: List[Scalar[dtype]],
    linear3_weights: List[Scalar[dtype]],
    linear3_bias: List[Scalar[dtype]],
](
    epochs: Int,
    learning_rate: Float64,
    inputs: Tensor[dtype],
    labels: Tensor[dtype],
) -> List[Scalar[dtype]]:
    comptime graph = create_simple_nn(
        batch_size,
        linear1_weights,
        linear1_bias,
        linear2_weights,
        linear2_bias,
        linear3_weights,
        linear3_bias,
    )

    var model = Model[graph]()
    var optimizer = optim.Adam[graph](model.parameters, lr=learning_rate)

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
    linear2_weights: Tensor[dtype],
    linear2_bias: Tensor[dtype],
    linear3_weights: Tensor[dtype],
    linear3_bias: Tensor[dtype],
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
    var py_l2_w = torch.from_numpy(to_numpy(linear2_weights)).requires_grad_(
        True
    )
    var py_l2_b = torch.from_numpy(to_numpy(linear2_bias)).requires_grad_(True)
    var py_l3_w = torch.from_numpy(to_numpy(linear3_weights)).requires_grad_(
        True
    )
    var py_l3_b = torch.from_numpy(to_numpy(linear3_bias)).requires_grad_(True)

    var regression = torch_models.SimpleNN(
        py_l1_w,
        py_l1_b,
        py_l2_w,
        py_l2_b,
        py_l3_w,
        py_l3_b,
    )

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


def test_sin_estimate() raises:
    comptime learning_rate = 1e-3
    comptime epochs = 100
    comptime batch_size = 64

    var x_data = Tensor[dtype](batch_size, 1)
    rand(x_data.data(), x_data.num_elements())
    var y_data = Tensor[dtype](batch_size, 1)
    for j in range(batch_size):
        x_data[j] = x_data[j] * 2 - 1
        y_data[j] = sin(x_data[j])

    comptime l1_w_shape = TensorShape(1, 32)
    comptime l1_b_shape = TensorShape(32)
    comptime l2_w_shape = TensorShape(32, 32)
    comptime l2_b_shape = TensorShape(32)
    comptime l3_w_shape = TensorShape(32, 1)
    comptime l3_b_shape = TensorShape(1)

    comptime linear1_weights = create_weights(
        l1_w_shape.num_elements(), zero=False
    )
    comptime linear1_bias = create_weights(
        l1_b_shape.num_elements(), zero=False
    )
    comptime linear2_weights = create_weights(
        l2_w_shape.num_elements(), zero=False
    )
    comptime linear2_bias = create_weights(
        l2_b_shape.num_elements(), zero=False
    )
    comptime linear3_weights = create_weights(
        l3_w_shape.num_elements(), zero=False
    )
    comptime linear3_bias = create_weights(
        l3_b_shape.num_elements(), zero=False
    )

    var losses_mojo = run_mojo[
        batch_size,
        linear1_weights,
        linear1_bias,
        linear2_weights,
        linear2_bias,
        linear3_weights,
        linear3_bias,
    ](epochs, learning_rate, x_data, y_data)

    var losses_torch = run_torch(
        epochs,
        learning_rate,
        x_data,
        y_data,
        dv_to_tensor(materialize[linear1_weights](), l1_w_shape),
        dv_to_tensor(materialize[linear1_bias](), l1_b_shape),
        dv_to_tensor(materialize[linear2_weights](), l2_w_shape),
        dv_to_tensor(materialize[linear2_bias](), l2_b_shape),
        dv_to_tensor(materialize[linear3_weights](), l3_w_shape),
        dv_to_tensor(materialize[linear3_bias](), l3_b_shape),
    )

    for i in range(epochs):
        assert_almost_equal(losses_mojo[i], losses_torch[i], rtol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
