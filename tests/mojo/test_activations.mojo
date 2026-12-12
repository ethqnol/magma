from std.testing import TestSuite, assert_equal

from magma import dtype
from magma.autograd import Graph, Symbol
from magma.nn import (
    LeakyReLU,
    LogSoftmax,
    Model,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    Tensor,
    TensorShape,
)
from magma.utils.tensorutils import fill

from tests import assert_tensors_equal

comptime Activation = def(mut g: Graph, input: Symbol) thin -> Symbol
comptime AxisActivation = def(
    mut g: Graph, input: Symbol, axis: Int
) thin -> Symbol
comptime LeakyReLUActivation = def(
    mut g: Graph, input: Symbol, negative_slope: Scalar[dtype]
) thin -> Symbol


def create_graph[
    shape: TensorShape,
    func: AxisActivation,
    axis: Int,
]() -> Graph:
    var g = Graph()
    var x = g.input(shape)
    var activation = func(g, x, axis)
    g.out(activation)
    return g^


def create_graph[
    shape: TensorShape,
    func: LeakyReLUActivation,
    negative_slope: Scalar[dtype],
]() -> Graph:
    var g = Graph()
    var x = g.input(shape)
    var activation = func(g, x, negative_slope)
    g.out(activation)
    return g^


def create_graph[shape: TensorShape, func: Activation]() -> Graph:
    var g = Graph()
    var x = g.input(shape)
    var activation = func(g, x)
    g.out(activation)
    return g^


def check_graph[
    shape: TensorShape,
    func: AxisActivation,
    nodes: Int,
    axis: Int,
](input: Tensor[dtype], expected: Tensor[dtype]) raises:
    comptime graph = create_graph[shape, func, axis]()

    var model = Model[graph](inference_only=True)
    var res = model.inference(input)[0].copy()

    assert_tensors_equal["almost"](res, expected)
    assert_equal(comptime (len(graph.nodes)), nodes)


def check_graph[
    shape: TensorShape,
    func: LeakyReLUActivation,
    nodes: Int,
    negative_slope: Scalar[dtype],
](input: Tensor[dtype], expected: Tensor[dtype]) raises:
    comptime graph = create_graph[shape, func, negative_slope]()

    var model = Model[graph](inference_only=True)
    var res = model.inference(input)[0].copy()

    assert_tensors_equal["almost"](res, expected)
    assert_equal(comptime (len(graph.nodes)), nodes)


def check_graph[
    shape: TensorShape,
    func: Activation,
    nodes: Int,
](input: Tensor[dtype], expected: Tensor[dtype]) raises:
    comptime graph = create_graph[shape, func]()

    var model = Model[graph](inference_only=True)
    var res = model.inference(input)[0].copy()

    assert_tensors_equal["almost", "Tensor equality failed"](res, expected)
    assert_equal(comptime (len(graph.nodes)), nodes, "Node count failed")


def test_SOFTMAX() raises:
    comptime shape = TensorShape(2, 3, 2)
    comptime nodes = 5

    var input = Tensor[dtype](shape)
    fill(input, 4)

    var expected = Tensor[dtype](shape)

    fill(expected, 0.5)
    check_graph[shape, Softmax, nodes, 0](input, expected)

    fill(expected, 1.0 / 3.0)
    check_graph[shape, Softmax, nodes, 1](input, expected)

    fill(expected, 0.5)
    check_graph[shape, Softmax, nodes, 2](input, expected)


def test_LOGSOFTMAX() raises:
    comptime shape = TensorShape(2, 3, 2)
    comptime nodes = 6

    var input = Tensor[dtype](shape)
    fill(input, 4)

    var expected = Tensor[dtype](shape)

    fill(expected, -0.69314718)
    check_graph[shape, LogSoftmax, nodes, 0](input, expected)

    fill(expected, -1.09861231)
    check_graph[shape, LogSoftmax, nodes, 1](input, expected)

    fill(expected, -0.69314718)
    check_graph[shape, LogSoftmax, nodes, 2](input, expected)


def test_RELU() raises:
    comptime shape = TensorShape(2, 3)
    comptime nodes = 1

    var input = Tensor[dtype](shape)

    for i in range(6):
        input[i] = Scalar[dtype](3 if i < 3 else -3)

    var expected = Tensor[dtype](shape)

    for i in range(6):
        expected[i] = Scalar[dtype](3 if i < 3 else 0)

    check_graph[shape, ReLU, nodes](input, expected)


def test_LEAKYRELU() raises:
    comptime negative_slope = Float32(0.1)

    comptime shape = TensorShape(2, 3)
    comptime nodes = 1

    var input = Tensor[dtype](shape)

    for i in range(6):
        input[i] = Scalar[dtype](i - 3)

    var expected = Tensor[dtype](shape)

    for i in range(6):
        var v = Scalar[dtype](i - 3)
        expected[i] = v if i - 3 > 0 else negative_slope * v

    check_graph[shape, LeakyReLU, nodes, negative_slope](input, expected)


def test_SIGMOID() raises:
    comptime shape = TensorShape(2, 3)
    comptime nodes = 1

    var input = Tensor[dtype](shape)
    fill(input, 0)

    var expected = Tensor[dtype](shape)

    fill(expected, 0.5)
    check_graph[shape, Sigmoid, nodes](input, expected)


def test_TANH() raises:
    comptime shape = TensorShape(2, 3)
    comptime nodes = 1

    var input = Tensor[dtype](shape)
    fill(input, 0)

    var expected = Tensor[dtype](shape)

    fill(expected, 0.0)
    check_graph[shape, Tanh, nodes](input, expected)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
