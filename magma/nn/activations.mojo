from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector


def ReLU(mut g: Graph, input: Symbol) -> Symbol:
    return g.op(OP.RELU, input)


def LeakyReLU(
    mut g: Graph, input: Symbol, negative_slope: Float64 = 0.01
) -> Symbol:
    return g.op(
        OP.LEAKYRELU,
        input,
        attributes=AttributeVector(Attribute("negative_slope", negative_slope)),
    )


def Sigmoid(mut g: Graph, input: Symbol) -> Symbol:
    return g.op(OP.SIGMOID, input)


def Tanh(mut g: Graph, input: Symbol) -> Symbol:
    return g.op(OP.TANH, input)


def Softmax(mut g: Graph, input: Symbol, axis: Int) -> Symbol:
    var max_values = g.op(
        OP.MAX, input, attributes=AttributeVector(Attribute("axis", axis))
    )
    var input_minus_max = g.op(OP.SUB, input, max_values)
    var exp_values = g.op(OP.EXP, input_minus_max)
    var sum_values = g.op(
        OP.SUM, exp_values, attributes=AttributeVector(Attribute("axis", axis))
    )

    return g.op(OP.DIV, exp_values, sum_values)


def LogSoftmax(mut g: Graph, input: Symbol, axis: Int) -> Symbol:
    var max_values = g.op(
        OP.MAX, input, attributes=AttributeVector(Attribute("axis", axis))
    )
    var input_minus_max = g.op(OP.SUB, input, max_values)
    var exp_values = g.op(OP.EXP, input_minus_max)
    var sum_values = g.op(
        OP.SUM, exp_values, attributes=AttributeVector(Attribute("axis", axis))
    )
    var log_values = g.op(OP.LOG, sum_values)

    return g.op(OP.SUB, input_minus_max, log_values)


def SiLU(mut g: Graph, input: Symbol) -> Symbol:
    """Sigmoid Linear Unit activation: `x * sigmoid(x)`."""
    return g.op(OP.SILU, input)


def GELU(mut g: Graph, input: Symbol, approximate: String = "none") -> Symbol:
    """Gaussian Error Linear Unit activation (`'none'` or `'tanh'`)."""
    return g.op(
        OP.GELU,
        input,
        attributes=AttributeVector(Attribute("approximate", approximate)),
    )
