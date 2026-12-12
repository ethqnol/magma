from std.random import rand
from std.utils.numerics import min_finite, max_finite
from std.python import Python, PythonObject
from std.testing import TestSuite

from magma import dtype, nelts
from magma.autograd import OP
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Tensor, TensorShape

from tests import (
    assert_tensors_equal,
    to_numpy,
    to_tensor,
    test_unary_op,
    test_binary_op,
    test_unary_op_backward,
    test_binary_op_backward,
)


# ------ Test Unary Ops ------
@fieldwise_init
struct torch_output_unary_op(Copyable, Movable):
    var expected: Tensor[dtype]
    var grad_1: Tensor[dtype]


def torch_unary_op(
    op: OP,
    input_1: Tensor[dtype],
    upper_grad: Tensor[dtype],
    attrs: Optional[AttributeVector] = None,
    attrs_tuple: Optional[PythonObject] = None,
) raises -> torch_output_unary_op:
    var torch = Python.import_module("torch")
    var py = Python.import_module("builtins")

    var py_input_1 = torch.from_numpy(to_numpy(input_1)).requires_grad_(True)

    var expected: PythonObject

    if op == OP.SIGMOID:
        expected = torch.sigmoid(py_input_1)
    elif op == OP.RELU:
        expected = torch.relu(py_input_1)
    elif op == OP.LEAKYRELU:
        expected = torch.nn.functional.leaky_relu(
            py_input_1,
            attrs.value()["negative_slope"].value().to_scalar[dtype](),
        )
    elif op == OP.TANH:
        expected = torch.tanh(py_input_1)
    elif op == OP.CLIP:
        if attrs:
            var a = attrs.value().copy()
            var min_attr = a["min"]
            var max_attr = a["max"]
            var min_val = min_attr.value().to_scalar[
                dtype
            ]() if min_attr else min_finite[dtype]()
            var max_val = max_attr.value().to_scalar[
                dtype
            ]() if max_attr else max_finite[dtype]()
            expected = torch.clamp(py_input_1, min_val, max_val)
        else:
            expected = torch.clamp(
                py_input_1, min_finite[dtype](), max_finite[dtype]()
            )
    elif op == OP.SQUEEZE:
        if attrs:
            var a = attrs.value().copy()
            var dim = a["dims"]

            if dim:
                expected = torch.squeeze(
                    py_input_1, dim=dim.value().to_shape()[0]
                )
            else:
                expected = torch.squeeze(py_input_1)
        elif attrs_tuple:
            expected = torch.squeeze(py_input_1, dim=attrs_tuple.value())
        else:
            expected = torch.squeeze(py_input_1)
    elif op == OP.UNSQUEEZE:
        if attrs:
            var a = attrs.value().copy()
            var dim = a["dims"]

            if dim:
                expected = torch.unsqueeze(
                    py_input_1, dim=dim.value().to_shape()[0]
                )
            else:
                expected = torch.unsqueeze(py_input_1, 0)
        elif attrs_tuple:
            expected = torch.reshape(py_input_1, attrs_tuple.value())
        else:
            expected = torch.unsqueeze(py_input_1, 0)
    elif op == OP.SLICE:
        var slice_attrs = attrs_tuple.value()

        # create a tuple of all the slices using the dims
        var indices = Python.list()
        for i in range(Int(py=py_input_1.dim())):
            indices.append(py.slice(py_input_1.shape[i]))

        var flip_dims = Python.list()
        for i in range(0, len(slice_attrs), 4):
            var start = slice_attrs[i]
            var end = slice_attrs[i + 1]
            var step = slice_attrs[i + 2]
            var dim = slice_attrs[i + 3]

            if step < 0:
                flip_dims.append(dim)
                step = step * -1
                var new_end = (end + 1) * -1
                var new_start = (start + 1) * -1
                end = new_end
                start = new_start

            indices[dim] = py.slice(start, end, step)

        expected = py_input_1.flip(flip_dims)[py.tuple(indices)]
    else:
        raise Error("Unsupported op in torch_unary_op")

    # uppergrad & backwards
    var py_upper_grad = torch.from_numpy(to_numpy(upper_grad))
    _ = expected.backward(py_upper_grad)

    return torch_output_unary_op(
        to_tensor(expected.detach().numpy()),
        to_tensor(py_input_1.grad.numpy()),
    )


def test_SIGMOID() raises:
    comptime t1_shape = TensorShape(37, 63, 107)
    comptime ug_shape = TensorShape(37, 63, 107)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_unary_op(OP.SIGMOID, t1, ug)
    test_unary_op[OP.SIGMOID, t1_shape](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SIGMOID, t1_shape, ug_shape](
        t1, ug, expected_and_grad.grad_1
    )


def test_RELU() raises:
    comptime t1_shape = TensorShape(37, 63, 107)
    comptime ug_shape = TensorShape(37, 63, 107)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_unary_op(OP.RELU, t1, ug)
    test_unary_op[OP.RELU, t1_shape](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.RELU, t1_shape, ug_shape](
        t1, ug, expected_and_grad.grad_1
    )


def test_LEAKYRELU() raises:
    comptime t1_shape = TensorShape(37, 63, 107)
    comptime ug_shape = TensorShape(37, 63, 107)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_unary_op(
        OP.LEAKYRELU,
        t1,
        ug,
        AttributeVector(Attribute("negative_slope", Scalar[dtype](0.1))),
    )
    test_unary_op[
        OP.LEAKYRELU,
        t1_shape,
        AttributeVector(Attribute("negative_slope", 0.1)),
    ](t1, expected_and_grad.expected)
    test_unary_op_backward[
        OP.LEAKYRELU,
        t1_shape,
        ug_shape,
        AttributeVector(Attribute("negative_slope", 0.1)),
    ](t1, ug, expected_and_grad.grad_1)


def test_TANH() raises:
    comptime t1_shape = TensorShape(37, 63, 107)
    comptime ug_shape = TensorShape(37, 63, 107)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_unary_op(OP.TANH, t1, ug)
    test_unary_op[OP.TANH, t1_shape](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.TANH, t1_shape, ug_shape](
        t1, ug, expected_and_grad.grad_1
    )


def test_CLIP() raises:
    comptime t1_shape = TensorShape(37, 63, 107)
    comptime ug_shape = TensorShape(37, 63, 107)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    # No clipping
    var expected_and_grad = torch_unary_op(OP.CLIP, t1, ug)
    test_unary_op[OP.CLIP, t1_shape](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.CLIP, t1_shape, ug_shape](
        t1, ug, expected_and_grad.grad_1
    )

    # Clip with min
    comptime min_attr = Attribute("min", 0.3333)
    expected_and_grad = torch_unary_op(
        OP.CLIP, t1, ug, AttributeVector(min_attr)
    )
    test_unary_op[OP.CLIP, t1_shape, AttributeVector(min_attr)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.CLIP, t1_shape, ug_shape, AttributeVector(min_attr)
    ](t1, ug, expected_and_grad.grad_1)

    # Clip with max
    comptime max_attr = Attribute("max", 0.6666)
    expected_and_grad = torch_unary_op(
        OP.CLIP, t1, ug, AttributeVector(max_attr)
    )
    test_unary_op[OP.CLIP, t1_shape, AttributeVector(max_attr)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.CLIP, t1_shape, ug_shape, AttributeVector(max_attr)
    ](t1, ug, expected_and_grad.grad_1)

    # Clip with min and max
    expected_and_grad = torch_unary_op(
        OP.CLIP, t1, ug, AttributeVector(min_attr, max_attr)
    )
    test_unary_op[OP.CLIP, t1_shape, AttributeVector(min_attr, max_attr)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.CLIP, t1_shape, ug_shape, AttributeVector(min_attr, max_attr)
    ](t1, ug, expected_and_grad.grad_1)


def test_SQUEEZE() raises:
    comptime t1_shape = TensorShape(20, 1, 28, 1)
    comptime ug_shape = TensorShape(20, 28)
    var t1 = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_unary_op(OP.SQUEEZE, t1, ug)
    test_unary_op[OP.SQUEEZE, t1_shape](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SQUEEZE, t1_shape, ug_shape](
        t1, ug, expected_and_grad.grad_1
    )

    # Squeeze with one dim
    comptime ug_shape_1 = TensorShape(20, 1, 28)
    ug = Tensor[dtype](ug_shape_1)
    rand(ug.data(), ug.num_elements())

    comptime dim = Attribute("dims", TensorShape(3))

    expected_and_grad = torch_unary_op(OP.SQUEEZE, t1, ug, AttributeVector(dim))
    test_unary_op[OP.SQUEEZE, t1_shape, AttributeVector(dim)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.SQUEEZE, t1_shape, ug_shape_1, AttributeVector(dim)
    ](t1, ug, expected_and_grad.grad_1)

    comptime ug_shape_2 = TensorShape(20, 28, 1)
    ug = Tensor[dtype](ug_shape_2)
    rand(ug.data(), ug.num_elements())

    comptime dim_2 = Attribute("dims", TensorShape(1))

    expected_and_grad = torch_unary_op(
        OP.SQUEEZE, t1, ug, AttributeVector(dim_2)
    )
    test_unary_op[OP.SQUEEZE, t1_shape, AttributeVector(dim_2)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.SQUEEZE, t1_shape, ug_shape_2, AttributeVector(dim_2)
    ](t1, ug, expected_and_grad.grad_1)

    # Squeeze with multiple dims
    ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    comptime dims_shape = TensorShape(1, 3)
    var dims_tuple = Python.tuple(dims_shape[0], dims_shape[1])

    comptime dims = Attribute("dims", dims_shape)

    expected_and_grad = torch_unary_op(
        OP.SQUEEZE, t1, ug, attrs_tuple=dims_tuple
    )
    test_unary_op[OP.SQUEEZE, t1_shape, AttributeVector(dims)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.SQUEEZE, t1_shape, ug_shape, AttributeVector(dims)
    ](t1, ug, expected_and_grad.grad_1)


def test_UNSQUEEZE() raises:
    comptime t1_shape = TensorShape(20, 28)
    comptime ug_shape = TensorShape(20, 1, 28)
    var t1 = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    comptime dim = Attribute("dims", TensorShape(1))

    var expected_and_grad = torch_unary_op(
        OP.UNSQUEEZE, t1, ug, AttributeVector(dim)
    )
    test_unary_op[OP.UNSQUEEZE, t1_shape, AttributeVector(dim)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.UNSQUEEZE, t1_shape, ug_shape, AttributeVector(dim)
    ](t1, ug, expected_and_grad.grad_1)

    # Unsqueeze with multiple dims
    comptime ug_shape_2 = TensorShape(20, 1, 28, 1)
    ug = Tensor[dtype](ug_shape_2)

    comptime dims_shape = TensorShape(1, 3)
    var dims_tuple = Python.tuple(20, 1, 28, 1)

    comptime dims = Attribute("dims", dims_shape)

    expected_and_grad = torch_unary_op(
        OP.UNSQUEEZE, t1, ug, attrs_tuple=dims_tuple
    )
    test_unary_op[OP.UNSQUEEZE, t1_shape, AttributeVector(dims)](
        t1, expected_and_grad.expected
    )
    test_unary_op_backward[
        OP.UNSQUEEZE, t1_shape, ug_shape_2, AttributeVector(dims)
    ](t1, ug, expected_and_grad.grad_1)


def test_SLICE() raises:
    comptime t1_shape = TensorShape(430, 322, 317)
    var t1: Tensor[dtype] = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    # dim = 0
    comptime slice_0 = Slice(5, 200, 3)
    comptime attrs_0 = AttributeVector(
        Attribute("starts", TensorShape(slice_0.start.value())),
        Attribute("ends", TensorShape(slice_0.end.value())),
        Attribute("steps", TensorShape(slice_0.step.value())),
        Attribute("axes", TensorShape(0)),
    )

    comptime ug_shape = TensorShape(65, 322, 317)
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var attrs_tuple_0 = Python.tuple(
        slice_0.start.value(), slice_0.end.value(), slice_0.step.value(), 0
    )
    var expected_and_grad = torch_unary_op(
        OP.SLICE, t1, ug, attrs_tuple=attrs_tuple_0
    )
    test_unary_op[OP.SLICE, t1_shape, attrs_0](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SLICE, t1_shape, ug_shape, attrs_0](
        t1, ug, expected_and_grad.grad_1
    )

    # dim = 1
    comptime slice_1 = Slice(10, 311, 5)
    comptime attrs_1 = AttributeVector(
        Attribute("starts", TensorShape(slice_1.start.value())),
        Attribute("ends", TensorShape(slice_1.end.value())),
        Attribute("steps", TensorShape(slice_1.step.value())),
        Attribute("axes", TensorShape(1)),
    )

    comptime ug_shape_1 = TensorShape(430, 61, 317)
    ug = Tensor[dtype](ug_shape_1)
    rand(ug.data(), ug.num_elements())

    var attrs_tuple_1 = Python.tuple(
        slice_1.start.value(), slice_1.end.value(), slice_1.step.value(), 1
    )
    expected_and_grad = torch_unary_op(
        OP.SLICE, t1, ug, attrs_tuple=attrs_tuple_1
    )
    test_unary_op[OP.SLICE, t1_shape, attrs_1](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SLICE, t1_shape, ug_shape_1, attrs_1](
        t1, ug, expected_and_grad.grad_1
    )

    # dim = 2
    comptime slice_2 = Slice(293, 33, -7)
    comptime attrs_2 = AttributeVector(
        Attribute("starts", TensorShape(slice_2.start.value())),
        Attribute("ends", TensorShape(slice_2.end.value())),
        Attribute("steps", TensorShape(slice_2.step.value())),
        Attribute("axes", TensorShape(2)),
    )

    comptime ug_shape_2 = TensorShape(430, 322, 38)
    ug = Tensor[dtype](ug_shape_2)
    rand(ug.data(), ug.num_elements())

    var attrs_tuple_2 = Python.tuple(
        slice_2.start.value(), slice_2.end.value(), slice_2.step.value(), 2
    )
    expected_and_grad = torch_unary_op(
        OP.SLICE, t1, ug, attrs_tuple=attrs_tuple_2
    )
    test_unary_op[OP.SLICE, t1_shape, attrs_2](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SLICE, t1_shape, ug_shape_2, attrs_2](
        t1, ug, expected_and_grad.grad_1
    )

    # Multiple dims

    # dim = 0, 1
    comptime slice_0_1 = Slice(23, 340, 3)
    comptime slice_1_1 = Slice(10, 250, 5)

    comptime attrs_0_1 = AttributeVector(
        Attribute(
            "starts",
            TensorShape(slice_0_1.start.value(), slice_1_1.start.value()),
        ),
        Attribute(
            "ends", TensorShape(slice_0_1.end.value(), slice_1_1.end.value())
        ),
        Attribute(
            "steps", TensorShape(slice_0_1.step.value(), slice_1_1.step.value())
        ),
        Attribute("axes", TensorShape(0, 1)),
    )

    comptime ug_shape_0_1 = TensorShape(106, 48, 317)
    ug = Tensor[dtype](ug_shape_0_1)
    rand(ug.data(), ug.num_elements())

    var attrs_tuple_0_1 = Python.tuple(
        slice_0_1.start.value(),
        slice_0_1.end.value(),
        slice_0_1.step.value(),
        0,
        slice_1_1.start.value(),
        slice_1_1.end.value(),
        slice_1_1.step.value(),
        1,
    )
    expected_and_grad = torch_unary_op(
        OP.SLICE, t1, ug, attrs_tuple=attrs_tuple_0_1
    )
    test_unary_op[OP.SLICE, t1_shape, attrs_0_1](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SLICE, t1_shape, ug_shape_0_1, attrs_0_1](
        t1, ug, expected_and_grad.grad_1
    )

    # dim = 0, 1, 2
    comptime slice_0_2 = Slice(-412, -5, 3)
    comptime slice_1_2 = Slice(-10, -182, -5)
    comptime slice_2_2 = Slice(293, 33, -7)

    comptime attrs_0_2 = AttributeVector(
        Attribute(
            "starts",
            TensorShape(
                slice_0_2.start.value(),
                slice_1_2.start.value(),
                slice_2_2.start.value(),
            ),
        ),
        Attribute(
            "ends",
            TensorShape(
                slice_0_2.end.value(),
                slice_1_2.end.value(),
                slice_2_2.end.value(),
            ),
        ),
        Attribute(
            "steps",
            TensorShape(
                slice_0_2.step.value(),
                slice_1_2.step.value(),
                slice_2_2.step.value(),
            ),
        ),
        Attribute("axes", TensorShape(0, 1, 2)),
    )

    comptime ug_shape_0_2 = TensorShape(136, 35, 38)
    ug = Tensor[dtype](ug_shape_0_2)
    rand(ug.data(), ug.num_elements())

    var attrs_tuple_0_2 = Python.tuple(
        slice_0_2.start.value(),
        slice_0_2.end.value(),
        slice_0_2.step.value(),
        0,
        slice_1_2.start.value(),
        slice_1_2.end.value(),
        slice_1_2.step.value(),
        1,
        slice_2_2.start.value(),
        slice_2_2.end.value(),
        slice_2_2.step.value(),
        2,
    )
    expected_and_grad = torch_unary_op(
        OP.SLICE, t1, ug, attrs_tuple=attrs_tuple_0_2
    )
    test_unary_op[OP.SLICE, t1_shape, attrs_0_2](t1, expected_and_grad.expected)
    test_unary_op_backward[OP.SLICE, t1_shape, ug_shape_0_2, attrs_0_2](
        t1, ug, expected_and_grad.grad_1
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
