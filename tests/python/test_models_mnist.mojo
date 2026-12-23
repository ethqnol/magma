from std.python import Python
from std.testing import TestSuite, assert_almost_equal
from std.utils.index import IndexList
from std.utils.numerics import max_finite

from magma import dtype
from magma.autograd import Graph, OP
from magma.autograd.attributes import AttributeVector, Attribute
import magma.nn.functional as F
from magma.nn import (
    Tensor,
    TensorShape,
    Model,
    MaxPool2d,
    CrossEntropyLoss,
    optim,
)
from magma.autograd.params import Param
from magma.utils.rand_utils import MersenneTwister

from tests import assert_tensors_equal, to_numpy, to_tensor


def create_CNN(
    batch_size: Int,
    conv1_weights: List[Scalar[dtype]],
    conv1_bias: List[Scalar[dtype]],
    conv2_weights: List[Scalar[dtype]],
    conv2_bias: List[Scalar[dtype]],
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(batch_size, 1, 28, 28))

    # conv1
    var c1_w = g.param(
        TensorShape(16, x.shape[1], 5, 5), init=Param(conv1_weights.copy())
    )
    var c1_b = g.param(TensorShape(16), init=Param(conv1_bias.copy()))
    var x1 = g.op(
        OP.CONV2D,
        x,
        c1_w,
        c1_b,
        attributes=AttributeVector(
            Attribute("padding", IndexList[2](2, 2)),
            Attribute("stride", IndexList[2](1, 1)),
            Attribute("dilation", IndexList[2](1, 1)),
        ),
    )

    var pool1 = MaxPool2d(kernel_size=IndexList[2](2, 2))
    var x2 = F.relu(g, x1)
    var x3 = pool1(g, x2)

    # conv2
    var c2_w = g.param(
        TensorShape(32, x3.shape[1], 5, 5), init=Param(conv2_weights.copy())
    )
    var c2_b = g.param(TensorShape(32), init=Param(conv2_bias.copy()))
    var x4 = g.op(
        OP.CONV2D,
        x3,
        c2_w,
        c2_b,
        attributes=AttributeVector(
            Attribute("padding", IndexList[2](2, 2)),
            Attribute("stride", IndexList[2](1, 1)),
            Attribute("dilation", IndexList[2](1, 1)),
        ),
    )

    var pool2 = MaxPool2d(kernel_size=IndexList[2](2, 2))
    var x5 = F.relu(g, x4)
    var x6 = pool2(g, x5)
    var x6_shape = x6.shape
    var x7 = g.op(
        OP.RESHAPE,
        x6,
        attributes=AttributeVector(
            Attribute(
                "shape",
                TensorShape(
                    x6_shape[0], x6_shape[1] * x6_shape[2] * x6_shape[3]
                ),
            )
        ),
    )

    # linear1
    var l1_w = g.param(
        TensorShape(x7.shape[1], 10), init=Param(linear1_weights.copy())
    )
    var l1_b = g.param(TensorShape(10), init=Param(linear1_bias.copy()))
    var res = g.op(OP.DOT, x7, l1_w)
    var out = g.op(OP.ADD, res, l1_b)
    g.out(out)

    var y_true = g.input(TensorShape(batch_size, 10))
    var loss = CrossEntropyLoss()(g, out, y_true)
    g.loss(loss)

    return g^


def run_mojo[
    batch_size: Int,
    conv1_weights: List[Scalar[dtype]],
    conv1_bias: List[Scalar[dtype]],
    conv2_weights: List[Scalar[dtype]],
    conv2_bias: List[Scalar[dtype]],
    linear1_weights: List[Scalar[dtype]],
    linear1_bias: List[Scalar[dtype]],
](
    epochs: Int,
    learning_rate: Float64,
    inputs: Tensor[dtype],
    labels: Tensor[dtype],
) -> List[Scalar[dtype]]:
    comptime graph = create_CNN(
        batch_size,
        conv1_weights,
        conv1_bias,
        conv2_weights,
        conv2_bias,
        linear1_weights,
        linear1_bias,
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
    conv1_weights: Tensor[dtype],
    conv1_bias: Tensor[dtype],
    conv2_weights: Tensor[dtype],
    conv2_bias: Tensor[dtype],
    linear1_weights: Tensor[dtype],
    linear1_bias: Tensor[dtype],
) raises -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]]()

    var torch = Python.import_module("torch")
    Python.add_to_path("./tests/python")
    var torch_models = Python.import_module("test_models_torch")

    var py_inputs = torch.from_numpy(to_numpy(inputs)).requires_grad_(True)
    var py_labels = torch.from_numpy(to_numpy(labels)).requires_grad_(True)

    var py_c1_w = torch.from_numpy(to_numpy(conv1_weights)).requires_grad_(True)
    var py_c1_b = torch.from_numpy(to_numpy(conv1_bias)).requires_grad_(True)
    var py_c2_w = torch.from_numpy(to_numpy(conv2_weights)).requires_grad_(True)
    var py_c2_b = torch.from_numpy(to_numpy(conv2_bias)).requires_grad_(True)
    var py_l1_w = torch.from_numpy(to_numpy(linear1_weights)).requires_grad_(
        True
    )
    var py_l1_b = torch.from_numpy(to_numpy(linear1_bias)).requires_grad_(True)

    var cnn = torch_models.CNN(
        py_c1_w,
        py_c1_b,
        py_c2_w,
        py_c2_b,
        py_l1_w,
        py_l1_b,
    )

    var loss_func = torch_models.CrossEntropyLoss2()
    var optimizer = torch.optim.Adam(cnn.parameters(), learning_rate)

    for _ in range(epochs):
        var output = cnn.forward(py_inputs)
        var loss = loss_func(output, py_labels)

        _ = optimizer.zero_grad()
        _ = loss.backward()
        _ = optimizer.step()

        out.append(to_tensor(loss.detach().numpy())[0])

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
            weights.append(Scalar[dtype]((rand_float - 0.5) / 10))
    return weights^


def dv_to_tensor(dv: List[Scalar[dtype]], shape: TensorShape) -> Tensor[dtype]:
    var t = Tensor[dtype](shape)
    for i in range(t.num_elements()):
        t[i] = dv[i]
    return t^


def test_mnist_cnn() raises:
    comptime learning_rate = 1e-3
    comptime epochs = 100
    comptime batch_size = 4

    var inputs = Tensor[dtype](batch_size, 1, 28, 28)
    var input_prng = MersenneTwister(42)
    for i in range(inputs.num_elements()):
        inputs[i] = (input_prng.next() & 0x7FFFFFFF).cast[dtype]() / max_finite[
            DType.int32
        ]().cast[dtype]()
    var labels = Tensor[dtype](
        batch_size, 10
    )  # one-hot encoded (probabilities)
    for i in range(4):
        labels[i * 10 + i] = 1.0

    comptime cv1_w_shape = TensorShape(16, 1, 5, 5)
    comptime conv1_weights = create_weights(
        cv1_w_shape.num_elements(), zero=False
    )
    comptime cv1_b_shape = TensorShape(16)
    comptime conv1_bias = create_weights(16, zero=True)

    comptime cv2_w_shape = TensorShape(32, 16, 5, 5)
    comptime conv2_weights = create_weights(
        cv2_w_shape.num_elements(), zero=False
    )
    comptime cv2_b_shape = TensorShape(32)
    comptime conv2_bias = create_weights(32, zero=True)

    comptime l1_w_shape = TensorShape(32 * 7 * 7, 10)
    comptime linear1_weights = create_weights(
        l1_w_shape.num_elements(), zero=False
    )
    comptime l1_b_shape = TensorShape(10)
    comptime linear1_bias = create_weights(10, zero=True)

    var losses_mojo = run_mojo[
        batch_size,
        conv1_weights,
        conv1_bias,
        conv2_weights,
        conv2_bias,
        linear1_weights,
        linear1_bias,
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
        dv_to_tensor(materialize[conv1_weights](), cv1_w_shape),
        dv_to_tensor(materialize[conv1_bias](), cv1_b_shape),
        dv_to_tensor(materialize[conv2_weights](), cv2_w_shape),
        dv_to_tensor(materialize[conv2_bias](), cv2_b_shape),
        dv_to_tensor(materialize[linear1_weights](), l1_w_shape),
        dv_to_tensor(materialize[linear1_bias](), l1_b_shape),
    )

    for i in range(epochs):
        var tol = 1e-5 if i == 0 else 1e-3
        assert_almost_equal(losses_mojo[i], losses_torch[i], atol=tol, rtol=tol)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
