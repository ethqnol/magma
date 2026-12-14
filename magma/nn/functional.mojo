from magma import Graph, OP, Symbol
from magma.autograd.attributes import Attribute, AttributeVector


def relu(mut g: Graph, input: Symbol) -> Symbol:
    """Rectified Linear Unit activation: $\\text{ReLU}(x) = \\max(0, x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.RELU, input)


def leaky_relu(
    mut g: Graph, input: Symbol, negative_slope: Float64 = 0.01
) -> Symbol:
    """Leaky ReLU activation with slope $\\alpha$ for negative inputs.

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


def sigmoid(mut g: Graph, input: Symbol) -> Symbol:
    """Logistic sigmoid activation: $\\sigma(x) = 1 / (1 + e^{-x})$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.SIGMOID, input)


def tanh(mut g: Graph, input: Symbol) -> Symbol:
    """Hyperbolic tangent activation: $\\tanh(x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.TANH, input)


def softmax(mut g: Graph, input: Symbol, axis: Int) -> Symbol:
    """Numerically stable softmax normalization along `axis`.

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


def log_softmax(mut g: Graph, input: Symbol, axis: Int) -> Symbol:
    """Numerically stable log-softmax along `axis`.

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


def silu(mut g: Graph, input: Symbol) -> Symbol:
    """Sigmoid Linear Unit (Swish) activation: $\\text{SiLU}(x) = x \\sigma(x)$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.SILU, input)


def gelu(mut g: Graph, input: Symbol, approximate: String = "none") -> Symbol:
    """Gaussian Error Linear Unit activation (`"none"` or `"tanh"`).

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


def dropout(mut g: Graph, input: Symbol, p: Float64 = 0.5) -> Symbol:
    """Apply inverted dropout with drop probability `p` during training.

    Args:
        g: Computation graph to append the dropout node to.
        input: Input floating-point tensor symbol.
        p: Probability of zeroing each element in `[0.0, 1.0]`.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.dropout(input, p=p)


def mse_loss(mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
    """Mean Squared Error loss between `y_pred` and `y_true`.

    Args:
        g: Computation graph to append the loss nodes to.
        y_pred: Predicted values symbol.
        y_true: Target values symbol with the same shape as `y_pred`.

    Returns:
        Scalar mean squared error loss symbol.
    """
    var diff = g.op(OP.SUB, y_true, y_pred)
    var loss = g.op(OP.POW, diff, 2)
    return g.op(OP.MEAN, loss)


def cross_entropy(mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
    """Cross-entropy loss from unnormalized logits.

    Supports integer class indices (`int32`/`int64`, 2D or 3D logits via
    `OP.CROSS_ENTROPY_IDX`) and floating-point one-hot/soft target distributions.

    Args:
        g: Computation graph to append the loss nodes to.
        y_pred: Unnormalized logit tensor symbol.
        y_true: Integer class indices or floating-point target probabilities.

    Returns:
        Scalar mean cross-entropy loss symbol.
    """
    if y_true.dtype.is_integral():
        return g.op(OP.CROSS_ENTROPY_IDX, y_pred, y_true)

    var lsm = log_softmax(g, y_pred, axis=1)
    var targets_lsm = g.op(OP.MUL, y_true, lsm)
    var ret = g.op(OP.SUM, targets_lsm)
    return g.op(OP.MUL, ret, -1.0 / Float64(y_pred.shape[0]))
