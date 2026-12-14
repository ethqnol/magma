from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector


def ReLU(mut g: Graph, input: Symbol) -> Symbol:
    """Rectified Linear Unit activation: $\\text{ReLU}(x) = \\max(0, x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.RELU, input)


def LeakyReLU(
    mut g: Graph, input: Symbol, negative_slope: Float64 = 0.01
) -> Symbol:
    """Leaky ReLU activation with slope $\\alpha$ for negative inputs.

    Computes $\\text{LeakyReLU}(x) = x$ for $x \\ge 0$, else $\\alpha x$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.
        negative_slope: Slope $\\alpha$ applied when $x < 0$.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(
        OP.LEAKYRELU,
        input,
        attributes=AttributeVector(Attribute("negative_slope", negative_slope)),
    )


def Sigmoid(mut g: Graph, input: Symbol) -> Symbol:
    """Logistic sigmoid activation: $\\sigma(x) = 1 / (1 + e^{-x})$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.SIGMOID, input)


def Tanh(mut g: Graph, input: Symbol) -> Symbol:
    """Hyperbolic tangent activation: $\\tanh(x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.TANH, input)


def Softmax(mut g: Graph, input: Symbol, axis: Int) -> Symbol:
    """Numerically stable softmax normalization along `axis`.

    Computes $\\text{Softmax}(x_i) = e^{x_i - m} / \\sum_j e^{x_j - m}$ where
    $m = \\max_j x_j$ along `axis`.

    Args:
        g: Computation graph to append the operation to.
        input: Input logit tensor symbol.
        axis: Dimension along which probabilities sum to 1.

    Returns:
        Probability tensor symbol with the same shape and dtype as `input`.
    """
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
    """Numerically stable log-softmax along `axis`.

    Computes $\\log(\\text{Softmax}(x))$ using max-shifted log-sum-exp.

    Args:
        g: Computation graph to append the operation to.
        input: Input logit tensor symbol.
        axis: Dimension along which log-probabilities are normalized.

    Returns:
        Log-probability tensor symbol with the same shape and dtype as `input`.
    """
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
    """Sigmoid Linear Unit (Swish) activation: $\\text{SiLU}(x) = x \\sigma(x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.SILU, input)


def GELU(mut g: Graph, input: Symbol, approximate: String = "none") -> Symbol:
    """Gaussian Error Linear Unit activation (`"none"` or `"tanh"`).

    Computes exact $\\frac{x}{2}(1 + \\text{erf}(x / \\sqrt{2}))$ when
    `approximate="none"`, or the Hendrycks-Gimpel `tanh` approximation when
    `approximate="tanh"`.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.
        approximate: Approximation mode (`"none"` for exact, `"tanh"` for fast).

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(
        OP.GELU,
        input,
        attributes=AttributeVector(Attribute("approximate", approximate)),
    )
