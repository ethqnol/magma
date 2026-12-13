from std.random import rand
from std.python import Python, PythonObject
from std.testing import TestSuite

from magma import dtype, nelts
from magma.autograd import Graph, Symbol, OP
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Model, Tensor, TensorShape

from tests import (
    assert_tensors_equal,
    to_numpy,
    to_tensor,
    create_graph_concat,
    create_graph_split,
)


@fieldwise_init
struct torch_output_cat(Copyable, Movable):
    var expected: Tensor[dtype]
    var grad_1: Tensor[dtype]
    var grad_2: Tensor[dtype]
    var grad_3: Tensor[dtype]


def torch_cat(
    input_1: Tensor[dtype],
    input_2: Tensor[dtype],
    input_3: Tensor[dtype],
    upper_grad: Tensor[dtype],
    dim: Int,
) raises -> torch_output_cat:
    var torch = Python.import_module("torch")

    var py_input_1 = torch.from_numpy(to_numpy(input_1)).requires_grad_(True)
    var py_input_2 = torch.from_numpy(to_numpy(input_2)).requires_grad_(True)
    var py_input_3 = torch.from_numpy(to_numpy(input_3)).requires_grad_(True)

    var tensors = Python.list()
    tensors.append(py_input_1)
    tensors.append(py_input_2)
    tensors.append(py_input_3)
    var expected = torch.cat(tensors, dim=dim)

    # uppergrad & backwards
    var py_upper_grad = torch.from_numpy(to_numpy(upper_grad))
    _ = expected.backward(py_upper_grad)

    return torch_output_cat(
        to_tensor(expected.detach().numpy()),
        to_tensor(py_input_1.grad.numpy()),
        to_tensor(py_input_2.grad.numpy()),
        to_tensor(py_input_3.grad.numpy()),
    )


def test_CONCAT() raises:
    comptime t1_shape = TensorShape(11, 3, 17, 19)
    comptime t2_shape = TensorShape(11, 3, 17, 19)
    comptime t3_shape = TensorShape(11, 3, 17, 19)
    var t1 = Tensor[dtype](t1_shape)
    var t2 = Tensor[dtype](t2_shape)
    var t3 = Tensor[dtype](t3_shape)
    rand(t1.data(), t1.num_elements())
    rand(t2.data(), t2.num_elements())
    rand(t3.data(), t3.num_elements())

    # default: dim = 0
    comptime graph = create_graph_concat(t1_shape, t2_shape, t3_shape, dim=0)
    var model = Model[graph]()
    var res = model.forward(t1, t2, t3).to_tensor()

    comptime ug_shape = TensorShape(33, 3, 17, 19)
    var ug = Tensor[dtype](ug_shape)
    rand(ug.data(), ug.num_elements())

    var expected_and_grad = torch_cat(t1, t2, t3, ug, dim=0)
    model.backward(ug)

    assert_tensors_equal["almost"](res, expected_and_grad.expected)
    assert_tensors_equal["almost"](
        model.parameters.grads.view(comptime (graph.nodes[0].inputs[0])),
        expected_and_grad.grad_1,
    )
    assert_tensors_equal["almost"](
        model.parameters.grads.view(comptime (graph.nodes[0].inputs[1])),
        expected_and_grad.grad_2,
    )
    assert_tensors_equal["almost"](
        model.parameters.grads.view(comptime (graph.nodes[0].inputs[2])),
        expected_and_grad.grad_3,
    )

    # dim = 2
    comptime graph_2 = create_graph_concat(t1_shape, t2_shape, t3_shape, dim=2)
    var model_2 = Model[graph_2]()
    var res_2 = model_2.forward(t1, t2, t3).to_tensor()

    comptime ug_shape_2 = TensorShape(11, 3, 51, 19)
    var ug_2 = Tensor[dtype](ug_shape_2)
    rand(ug_2.data(), ug_2.num_elements())

    var expected_and_grad_2 = torch_cat(t1, t2, t3, ug_2, dim=2)
    model_2.backward(ug_2)

    assert_tensors_equal["almost"](res_2, expected_and_grad_2.expected)
    assert_tensors_equal["almost"](
        model_2.parameters.grads.view(comptime (graph_2.nodes[0].inputs[0])),
        expected_and_grad_2.grad_1,
    )
    assert_tensors_equal["almost"](
        model_2.parameters.grads.view(comptime (graph_2.nodes[0].inputs[1])),
        expected_and_grad_2.grad_2,
    )
    assert_tensors_equal["almost"](
        model_2.parameters.grads.view(comptime (graph_2.nodes[0].inputs[2])),
        expected_and_grad_2.grad_3,
    )


@fieldwise_init
struct torch_output_split(Copyable, Movable):
    var expected1: Tensor[dtype]
    var expected2: Tensor[dtype]
    var expected3: Tensor[dtype]
    var grad: Tensor[dtype]


def torch_split(
    input: Tensor[dtype],
    upper_grad_1: Tensor[dtype],
    upper_grad_2: Tensor[dtype],
    upper_grad_3: Tensor[dtype],
    sections: List[Int],
    dim: Int,
) raises -> torch_output_split:
    var torch = Python.import_module("torch")

    var py_input = torch.from_numpy(to_numpy(input)).requires_grad_(True)

    var sizes = Python.list()
    sizes.append(sections[0])
    sizes.append(sections[1])
    sizes.append(sections[2])

    var chunks: PythonObject = py_input.split(sizes, dim=dim)

    # uppergrad & backwards
    var py_upper_grad_1 = torch.from_numpy(to_numpy(upper_grad_1))
    var py_upper_grad_2 = torch.from_numpy(to_numpy(upper_grad_2))
    var py_upper_grad_3 = torch.from_numpy(to_numpy(upper_grad_3))
    _ = chunks[0].backward(py_upper_grad_1)
    _ = chunks[1].backward(py_upper_grad_2)
    _ = chunks[2].backward(py_upper_grad_3)

    return torch_output_split(
        to_tensor(chunks[0].detach().numpy()),
        to_tensor(chunks[1].detach().numpy()),
        to_tensor(chunks[2].detach().numpy()),
        to_tensor(py_input.grad.numpy()),
    )


def test_SPLIT() raises:
    comptime t1_shape = TensorShape(11, 3, 17, 19)
    var t1 = Tensor[dtype](t1_shape)
    rand(t1.data(), t1.num_elements())

    # default: dim = 0
    comptime sections: List[Int] = [3, 6, 2]  # 11
    comptime graph = create_graph_split(t1_shape, sections, dim=0)
    var model = Model[graph]()
    var results = model.inference(t1)

    comptime ug1_shape = TensorShape(3, 3, 17, 19)
    comptime ug2_shape = TensorShape(6, 3, 17, 19)
    comptime ug3_shape = TensorShape(2, 3, 17, 19)
    var ug1 = Tensor[dtype](ug1_shape)
    var ug2 = Tensor[dtype](ug2_shape)
    var ug3 = Tensor[dtype](ug3_shape)
    rand(ug1.data(), ug1.num_elements())
    rand(ug2.data(), ug2.num_elements())
    rand(ug3.data(), ug3.num_elements())

    var expected_and_grad = torch_split(
        t1, ug1, ug2, ug3, materialize[sections](), dim=0
    )
    model.backward(ug1, ug2, ug3)

    assert_tensors_equal["almost"](results[0], expected_and_grad.expected1)
    assert_tensors_equal["almost"](results[1], expected_and_grad.expected2)
    assert_tensors_equal["almost"](results[2], expected_and_grad.expected3)
    assert_tensors_equal["almost"](
        model.parameters.grads.view(comptime (graph.nodes[0].inputs[0])),
        expected_and_grad.grad,
    )

    # dim = 2
    comptime sections_2: List[Int] = [3, 6, 8]  # 17
    comptime graph_2 = create_graph_split(t1_shape, sections_2, dim=2)
    var model_2 = Model[graph_2]()
    var results_2 = model_2.inference(t1)

    comptime ug1_shape_2 = TensorShape(11, 3, 3, 19)
    comptime ug2_shape_2 = TensorShape(11, 3, 6, 19)
    comptime ug3_shape_2 = TensorShape(11, 3, 8, 19)
    var ug1_2 = Tensor[dtype](ug1_shape_2)
    var ug2_2 = Tensor[dtype](ug2_shape_2)
    var ug3_2 = Tensor[dtype](ug3_shape_2)
    rand(ug1_2.data(), ug1_2.num_elements())
    rand(ug2_2.data(), ug2_2.num_elements())
    rand(ug3_2.data(), ug3_2.num_elements())

    var expected_and_grad_2 = torch_split(
        t1, ug1_2, ug2_2, ug3_2, materialize[sections_2](), dim=2
    )
    model_2.backward(ug1_2, ug2_2, ug3_2)

    assert_tensors_equal["almost"](results_2[0], expected_and_grad_2.expected1)
    assert_tensors_equal["almost"](results_2[1], expected_and_grad_2.expected2)
    assert_tensors_equal["almost"](results_2[2], expected_and_grad_2.expected3)
    assert_tensors_equal["almost"](
        model_2.parameters.grads.view(comptime (graph_2.nodes[0].inputs[0])),
        expected_and_grad_2.grad,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
