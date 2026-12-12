from std.random import rand
from std.python import Python
from std.testing import TestSuite, assert_equal
from std.utils.index import IndexList

from magma import dtype, nelts
from magma.autograd import Graph, Symbol
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.ops import OP
from magma.autograd.ops.conv import get_result_shape, CONV2D
from magma.nn import Tensor, TensorShape, Model
from magma.utils.tensorutils import fill

from tests import assert_tensors_equal, to_numpy, to_tensor


def test_get_result_shape() raises:
    # padding=2, stride=1, dilation=1
    # input shape: (4, 28, 28)  kernel shape: (1, 16)
    # result:  (32, 17)
    var inputs = Tensor[dtype](4, 28, 28)
    var kernel = Tensor[dtype](1, 16)

    var res = get_result_shape(
        inputs.shape(),
        kernel.shape(),
        IndexList[2](2),
        IndexList[2](1),
        IndexList[2](1),
    )
    assert_equal(res[0], 32)
    assert_equal(res[1], 17)

    # padding=0, stride=1, dilation=1
    # input shape: (4, 32, 17)  kernel shape: (2, 2)
    # result:  (31, 16)
    inputs = Tensor[dtype](4, 32, 17)
    kernel = Tensor[dtype](2, 2)

    res = get_result_shape(
        inputs.shape(),
        kernel.shape(),
        IndexList[2](0),
        IndexList[2](1),
        IndexList[2](1),
    )
    assert_equal(res[0], 31)
    assert_equal(res[1], 16)

    # padding=(3, 1), stride=1, dilation=2
    # input shape: (4, 32, 17)  kernel shape: (2, 2)
    # result:  (36, 17)
    inputs = Tensor[dtype](4, 32, 17)
    kernel = Tensor[dtype](2, 2)

    res = get_result_shape(
        inputs.shape(),
        kernel.shape(),
        IndexList[2](3, 1),
        IndexList[2](1),
        IndexList[2](2),
    )
    assert_equal(res[0], 36)
    assert_equal(res[1], 17)

    # padding=(3, 2), stride=(2, 1), dilation=(2, 3)
    # input shape: (4, 32, 17)  kernel shape: (2, 2)
    # result:  (18, 18)
    inputs = Tensor[dtype](4, 32, 17)
    kernel = Tensor[dtype](3, 2)

    res = get_result_shape(
        inputs.shape(),
        kernel.shape(),
        IndexList[2](3, 2),
        IndexList[2](2, 1),
        IndexList[2](2, 3),
    )
    assert_equal(res[0], 17)
    assert_equal(res[1], 18)


@fieldwise_init
struct torch_conv2d_output(Copyable, Movable):
    var expected: Tensor[dtype]
    var expected_inputs_grad: Tensor[dtype]
    var expected_kernel_grad: Tensor[dtype]
    var expected_bias_grad: Tensor[dtype]


def torch_conv2d(
    inputs: Tensor[dtype],
    kernel: Tensor[dtype],
    bias: Tensor[dtype],
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
    upper_grad: Tensor[dtype],
) raises -> torch_conv2d_output:
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    var py_inputs = torch.from_numpy(to_numpy(inputs)).requires_grad_(True)
    var py_weights = torch.from_numpy(to_numpy(kernel)).requires_grad_(True)
    var py_bias = torch.from_numpy(to_numpy(bias)).requires_grad_(True)

    var expected = F.conv2d(
        py_inputs,
        py_weights,
        py_bias,
        Python.tuple(stride[0], stride[1]),
        Python.tuple(padding[0], padding[1]),
        Python.tuple(dilation[0], dilation[1]),
    )

    # uppergrad & backwards
    var py_upper_grad = torch.from_numpy(to_numpy(upper_grad))
    _ = expected.backward(py_upper_grad)

    # expected output
    return torch_conv2d_output(
        to_tensor(expected.detach().numpy()),
        to_tensor(py_inputs.grad.numpy()),
        to_tensor(py_weights.grad.numpy()),
        to_tensor(py_bias.grad.numpy()),
    )


def check_conv_forward[
    input_shape: TensorShape,
    kernel_shape: TensorShape,
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
](inputs: Tensor[dtype], kernel: Tensor[dtype], bias: Tensor[dtype]) raises:
    def create_graph() -> Graph:
        var g = Graph()
        var inp = g.input(input_shape)

        var weights = g.input(kernel_shape)  # as input
        var bias = g.input(TensorShape(kernel_shape[0]))  # as input

        var res = g.op(
            OP.CONV2D,
            inp,
            weights,
            bias,
            attributes=AttributeVector(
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
    var res = model.inference(inputs, kernel, bias)[0].copy()

    var torch_out = torch_conv2d(
        inputs,
        kernel,
        bias=bias,
        padding=padding,
        stride=stride,
        dilation=dilation,
        upper_grad=Tensor[dtype](res.shape()),
    )

    assert_tensors_equal(res, torch_out.expected)


def test_forward_1() raises:
    # padding=2, stride=1, dilation=1
    # input shape: (4, 1, 28, 28)  kernel shape: (1, 1, 1, 16)
    # result_shape:  (4, 1, 32, 17)
    comptime padding = IndexList[2](2)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 28, 28)
    comptime kernel_shape = TensorShape(1, 1, 1, 16)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    var bias = Tensor[dtype](kernel_shape[0])
    fill(inputs, 1.0)
    fill(kernel, 1.0)

    check_conv_forward[input_shape, kernel_shape, padding, stride, dilation](
        inputs, kernel, bias
    )


def test_forward_2() raises:
    # padding=0, stride=1, dilation=1
    # input shape: (4, 1, 32, 17)  kernel shape: (1, 1, 2, 2)
    # result_shape:  (4, 1, 31, 16)
    comptime padding = IndexList[2](0)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 1, 32, 17)
    comptime kernel_shape = TensorShape(1, 1, 2, 2)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    fill(inputs, 1.0)
    fill(kernel, 1.0)
    var bias = Tensor[dtype](kernel_shape[0])
    fill(bias, 66.99)

    check_conv_forward[input_shape, kernel_shape, padding, stride, dilation](
        inputs, kernel, bias
    )


def test_forward_3() raises:
    # padding=(3, 1), stride=(2, 3), dilation=(2, 3)
    # input shape: (4, 3, 32, 17)  kernel shape: (2, 3, 2, 2)
    # result_shape:  (4, 2, 18, 6)
    comptime padding = IndexList[2](3, 1)
    comptime stride = IndexList[2](2, 3)
    comptime dilation = IndexList[2](2, 3)
    comptime input_shape = TensorShape(4, 3, 32, 17)
    comptime kernel_shape = TensorShape(2, 3, 2, 2)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    fill(inputs, 3.0)
    fill(kernel, 2.0)
    var bias = Tensor[dtype](kernel_shape[0])
    fill(bias, 3)

    check_conv_forward[input_shape, kernel_shape, padding, stride, dilation](
        inputs, kernel, bias
    )


def check_conv_backward[
    ug_shape: TensorShape,
    input_shape: TensorShape,
    kernel_shape: TensorShape,
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
](
    ug: Tensor[dtype],
    inputs: Tensor[dtype],
    kernel: Tensor[dtype],
    bias: Tensor[dtype],
) raises:
    comptime bias_shape = TensorShape(kernel_shape[0])
    comptime attributes = AttributeVector(
        Attribute("padding", padding),
        Attribute("stride", stride),
        Attribute("dilation", dilation),
    )

    var grad1 = Tensor[dtype](input_shape)
    var grad2 = Tensor[dtype](kernel_shape)
    var grad3 = Tensor[dtype](bias_shape)
    CONV2D.backward[
        0, ug_shape, input_shape, kernel_shape, bias_shape, attributes
    ](ug, inputs, kernel, bias, grad1)
    CONV2D.backward[
        1, ug_shape, input_shape, kernel_shape, bias_shape, attributes
    ](ug, inputs, kernel, bias, grad2)
    CONV2D.backward[
        2, ug_shape, input_shape, kernel_shape, bias_shape, attributes
    ](ug, inputs, kernel, bias, grad3)

    var torch_out = torch_conv2d(
        inputs,
        kernel,
        bias=bias,
        padding=padding,
        stride=stride,
        dilation=dilation,
        upper_grad=ug,
    )

    assert_tensors_equal["almost"](grad1, torch_out.expected_inputs_grad)
    assert_tensors_equal["almost"](grad2, torch_out.expected_kernel_grad)
    assert_tensors_equal["almost"](grad3, torch_out.expected_bias_grad)


def test_backward_1() raises:
    # padding=2, stride=1, dilation=1
    comptime padding = IndexList[2](2)
    comptime stride = IndexList[2](1)
    comptime dilation = IndexList[2](1)
    comptime input_shape = TensorShape(4, 2, 28, 28)
    comptime kernel_shape = TensorShape(3, 2, 1, 16)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    fill(inputs, 1.0)
    fill(kernel, 1.0)
    var bias = Tensor[dtype](kernel_shape[0])
    rand(bias.data(), bias.num_elements())

    # uppergrad
    comptime res = get_result_shape(
        input_shape, kernel_shape, padding, stride, dilation
    )
    comptime ug_shape = TensorShape(
        input_shape[0], kernel_shape[0], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)

    check_conv_backward[
        ug_shape, input_shape, kernel_shape, padding, stride, dilation
    ](ug, inputs, kernel, bias)


def test_backward_2() raises:
    # padding=(2, 4), stride=(3, 1), dilation=2
    comptime padding = IndexList[2](2, 4)
    comptime stride = IndexList[2](3, 1)
    comptime dilation = IndexList[2](2)
    comptime input_shape = TensorShape(4, 2, 28, 28)
    comptime kernel_shape = TensorShape(3, 2, 4, 8)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    fill(inputs, 3.0)
    fill(kernel, 1.0)
    var bias = Tensor[dtype](kernel_shape[0])
    rand(bias.data(), bias.num_elements())

    # uppergrad
    comptime res = get_result_shape(
        input_shape, kernel_shape, padding, stride, dilation
    )
    comptime ug_shape = TensorShape(
        input_shape[0], kernel_shape[0], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    check_conv_backward[
        ug_shape, input_shape, kernel_shape, padding, stride, dilation
    ](ug, inputs, kernel, bias)


def test_backward_3() raises:
    # padding=(2, 4), stride=2, dilation=(3, 2)
    comptime padding = IndexList[2](3, 2)
    comptime stride = IndexList[2](2)
    comptime dilation = IndexList[2](3, 2)
    comptime input_shape = TensorShape(4, 2, 28, 28)
    comptime kernel_shape = TensorShape(3, 2, 5, 6)

    var inputs = Tensor[dtype](input_shape)
    var kernel = Tensor[dtype](kernel_shape)
    fill(inputs, 3.0)
    fill(kernel, 4.0)
    var bias = Tensor[dtype](kernel_shape[0])
    rand(bias.data(), bias.num_elements())

    # uppergrad
    comptime res = get_result_shape(
        input_shape, kernel_shape, padding, stride, dilation
    )
    comptime ug_shape = TensorShape(
        input_shape[0], kernel_shape[0], res[0], res[1]
    )
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    check_conv_backward[
        ug_shape, input_shape, kernel_shape, padding, stride, dilation
    ](ug, inputs, kernel, bias)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
