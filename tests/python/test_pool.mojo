from std.random import rand
from std.python import Python
from std.testing import TestSuite, assert_equal
from std.utils.index import IndexList

from magma import dtype, nelts
from magma.autograd import Graph, OP
from magma.autograd.ops.pool import MAXPOOL2D
from magma.autograd.ops.conv import get_result_shape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Tensor, TensorShape, Model

from tests import assert_tensors_equal, to_numpy, to_tensor


@fieldwise_init
struct torch_maxpool2d_output(Copyable, Movable):
    var expected: Tensor[dtype]
    var expected_grad: Tensor[dtype]


def torch_maxpool2d(
    inputs: Tensor[dtype],
    kernel_size: IndexList[2],
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
    upper_grad: Tensor[dtype],
) raises -> torch_maxpool2d_output:
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    var py_inputs = torch.from_numpy(to_numpy(inputs)).requires_grad_(True)

    var expected = F.max_pool2d(
        py_inputs,
        Python.tuple(kernel_size[0], kernel_size[1]),
        Python.tuple(stride[0], stride[1]),
        Python.tuple(padding[0], padding[1]),
        Python.tuple(dilation[0], dilation[1]),
    )

    # uppergrad & backwards
    var py_upper_grad = torch.from_numpy(to_numpy(upper_grad))
    _ = expected.backward(py_upper_grad)

    # expected
    return torch_maxpool2d_output(
        to_tensor(expected.detach().numpy()),
        to_tensor(py_inputs.grad.numpy()),
    )


def check_pool_forward[
    input_shape: TensorShape,
    kernel_size: IndexList[2],
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
](inputs: Tensor[dtype]) raises:
    def create_graph() -> Graph:
        var g = Graph()
        var inp = g.input(input_shape)

        var res = g.op(
            OP.MAXPOOL2D,
            inp,
            attributes=AttributeVector(
                Attribute("kernel_size", kernel_size),
                Attribute("padding", padding),
                Attribute("stride", stride),
                Attribute("dilation", dilation),
            ),
        )
        g.out(res)

        return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 1)

    var model = Model[graph](inference_only=True)
    var res = model.inference(inputs)[0].copy()

    var torch_out = torch_maxpool2d(
        inputs,
        kernel_size=kernel_size,
        padding=padding,
        stride=stride,
        dilation=dilation,
        upper_grad=Tensor[dtype](res.shape()),
    )

    assert_tensors_equal(res, torch_out.expected)


def test_forward_1() raises:
    # padding=2, stride=1, dilation=1
    # input shape: (4, 1, 28, 28)  kernel size: (5, 5)
    comptime kernel_size = IndexList[2](5)
    comptime padding = IndexList[2](2)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 28, 28)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    check_pool_forward[input_shape, kernel_size, padding, stride, dilation](
        inputs
    )


def test_forward_2() raises:
    # padding=0, stride=1, dilation=1
    # input shape: (4, 1, 32, 17)  kernel size: (2, 2)
    comptime kernel_size = IndexList[2](2, 2)
    comptime padding = IndexList[2](0)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 32, 17)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    check_pool_forward[input_shape, kernel_size, padding, stride, dilation](
        inputs
    )


def test_forward_3() raises:
    # padding=(3, 1), stride=(2, 3), dilation=(2, 3)
    # input shape: (4, 3, 32, 17)  kernel size: (6, 6)
    comptime kernel_size = IndexList[2](6, 6)
    comptime padding = IndexList[2](3, 1)
    comptime stride = IndexList[2](2, 3)
    comptime dilation = IndexList[2](2, 3)
    comptime input_shape = TensorShape(4, 3, 32, 17)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    check_pool_forward[input_shape, kernel_size, padding, stride, dilation](
        inputs
    )


def check_pool_backward[
    ug_shape: TensorShape,
    input_shape: TensorShape,
    kernel_size: IndexList[2],
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
](ug: Tensor[dtype], inputs: Tensor[dtype]) raises:
    comptime attributes = AttributeVector(
        Attribute("kernel_size", kernel_size),
        Attribute("padding", padding),
        Attribute("stride", stride),
        Attribute("dilation", dilation),
    )

    var grad = Tensor[dtype](input_shape)
    MAXPOOL2D.backward[ug_shape, input_shape, attributes](ug, inputs, grad)

    var torch_out = torch_maxpool2d(
        inputs,
        kernel_size=kernel_size,
        padding=padding,
        stride=stride,
        dilation=dilation,
        upper_grad=ug,
    )

    assert_tensors_equal["almost"](grad, torch_out.expected_grad)


def test_backward_1() raises:
    # padding=2, stride=1, dilation=1
    # input shape: (4, 1, 28, 28)  kernel size: (5, 5)
    comptime kernel_size = IndexList[2](5)
    comptime padding = IndexList[2](2)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 28, 28)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    # uppergrad
    comptime res = get_result_shape(
        input_shape,
        TensorShape(kernel_size[0], kernel_size[1]),
        padding,
        stride,
        dilation,
    )
    comptime ug_shape = TensorShape(
        input_shape[0], input_shape[1], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    check_pool_backward[
        ug_shape, input_shape, kernel_size, padding, stride, dilation
    ](ug, inputs)


def test_backward_2() raises:
    # padding=0, stride=1, dilation=1
    # input shape: (4, 1, 32, 17)  kernel size: (2, 2)
    comptime kernel_size = IndexList[2](2)
    comptime padding = IndexList[2](0)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 32, 17)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    # uppergrad
    comptime res = get_result_shape(
        input_shape,
        TensorShape(kernel_size[0], kernel_size[1]),
        padding,
        stride,
        dilation,
    )
    comptime ug_shape = TensorShape(
        input_shape[0], input_shape[1], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    check_pool_backward[
        ug_shape, input_shape, kernel_size, padding, stride, dilation
    ](ug, inputs)


def test_backward_3() raises:
    # padding=(3, 1), stride=(2, 3), dilation=(2, 3)
    # input shape: (4, 3, 32, 17)  kernel size: (6, 6)
    comptime kernel_size = IndexList[2](6, 6)
    comptime padding = IndexList[2](3, 1)
    comptime stride = IndexList[2](2, 3)
    comptime dilation = IndexList[2](2, 3)
    comptime input_shape = TensorShape(4, 3, 32, 17)
    var inputs = Tensor[dtype](input_shape)
    rand(inputs.data(), inputs.num_elements())

    # uppergrad
    comptime kernel_size_static: IndexList[2] = kernel_size
    comptime res = get_result_shape(
        input_shape,
        TensorShape(kernel_size_static),
        padding,
        stride,
        dilation,
    )
    comptime ug_shape = TensorShape(
        input_shape[0], input_shape[1], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    check_pool_backward[
        ug_shape, input_shape, kernel_size, padding, stride, dilation
    ](ug, inputs)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
