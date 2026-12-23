from std.math import sqrt

from magma import Graph, OP, Symbol, TensorShape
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


def abs(mut g: Graph, input: Symbol) -> Symbol:
    """Elementwise absolute value: $|x|$.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.ABS, input)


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


def elu(mut g: Graph, input: Symbol, alpha: Float64 = 1.0) -> Symbol:
    """Exponential Linear Unit activation.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.
        alpha: Scale factor for negative inputs (default `1.0`).

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(
        OP.ELU,
        input,
        attributes=AttributeVector(Attribute("alpha", alpha)),
    )


def mish(mut g: Graph, input: Symbol) -> Symbol:
    """Mish activation: `x * tanh(softplus(x))`.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.MISH, input)


def hardswish(mut g: Graph, input: Symbol) -> Symbol:
    """Hardswish activation: `x * clamp(x + 3, 0, 6) / 6`.

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol.

    Returns:
        Output symbol with the same shape and dtype as `input`.
    """
    return g.op(OP.HARDSWISH, input)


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


def l1_loss(mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
    """Mean Absolute Error (L1) loss between `y_pred` and `y_true`.

    Args:
        g: Computation graph to append the loss node to.
        y_pred: Predicted values symbol.
        y_true: Target values symbol with the same shape as `y_pred`.

    Returns:
        Scalar mean L1 loss symbol.
    """
    return g.op(OP.L1_LOSS, y_pred, y_true)


def huber_loss(
    mut g: Graph, y_pred: Symbol, y_true: Symbol, delta: Float64 = 1.0
) -> Symbol:
    """Mean Huber loss between `y_pred` and `y_true`.

    Args:
        g: Computation graph to append the loss node to.
        y_pred: Predicted values symbol.
        y_true: Target values symbol with the same shape as `y_pred`.
        delta: Threshold switching from quadratic to linear penalty.

    Returns:
        Scalar mean Huber loss symbol.
    """
    return g.op(
        OP.HUBER_LOSS,
        y_pred,
        y_true,
        attributes=AttributeVector(Attribute("delta", delta)),
    )


def binary_cross_entropy_with_logits(
    mut g: Graph, y_pred: Symbol, y_true: Symbol
) -> Symbol:
    """Numerically stable mean binary cross-entropy loss with logits.

    Args:
        g: Computation graph to append the loss node to.
        y_pred: Unnormalized logit predictions symbol.
        y_true: Target probabilities in `[0, 1]` matching `y_pred` shape.

    Returns:
        Scalar mean binary cross-entropy loss symbol.
    """
    return g.op(OP.BCE_WITH_LOGITS, y_pred, y_true)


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


def rope(
    mut g: Graph,
    input: Symbol,
    base: Float64 = 10000.0,
    offset: Int = 0,
) -> Symbol:
    """Apply Rotary Position Embeddings (half-split / Llama convention).

    Args:
        g: Computation graph to append the operation to.
        input: Input tensor symbol of shape `(..., T, D)` with even `D`.
        base: Rotary frequency base $\\theta$ (default `10000.0`).
        offset: Starting position index offset (default `0`).

    Returns:
        Rotated tensor symbol with the same shape and dtype as `input`.
    """
    return g.op(
        OP.ROPE,
        input,
        attributes=AttributeVector(
            Attribute("base", base),
            Attribute("offset", offset),
        ),
    )


def causal_mask(mut g: Graph, scores: Symbol) -> Symbol:
    """Mask strictly upper-triangular future positions with $-\\infty$.

    Args:
        g: Computation graph to append the operation to.
        scores: Attention score symbol of shape `(..., T_q, T_k)`.

    Returns:
        Causally masked score symbol with the same shape and dtype.
    """
    return g.op(OP.CAUSAL_MASK, scores)


def scaled_dot_product_attention(
    mut g: Graph,
    query: Symbol,
    key: Symbol,
    value: Symbol,
    is_causal: Bool = False,
    dropout_p: Float64 = 0.0,
    scale: Optional[Float64] = None,
) -> Symbol:
    """Compute scaled dot-product attention on 4D `(B, H, T, D)` tensors.

    Computes $\\text{Softmax}\\left(\\frac{Q K^T}{\\sqrt{D}} + M\\right) V$,
    supporting optional causal masking and attention dropout.

    Args:
        g: Computation graph to append the attention subgraph to.
        query: Query tensor symbol of shape `(B, H, T_q, D)`.
        key: Key tensor symbol of shape `(B, H, T_k, D)`.
        value: Value tensor symbol of shape `(B, H, T_k, D_v)`.
        is_causal: Whether to apply an upper-triangular causal mask.
        dropout_p: Dropout probability applied to attention weights (`0.0` disables).
        scale: Optional scale override (defaults to $1 / \\sqrt{D}$).

    Returns:
        Context tensor symbol of shape `(B, H, T_q, D_v)`.
    """
    var d_k = query.shape[query.shape.rank() - 1]
    var scale_val = scale.or_else(1.0 / sqrt(Float64(d_k)))
    var k_t = g.op(
        OP.TRANSPOSE,
        key,
        attributes=AttributeVector(Attribute("axes", TensorShape(0, 1, 3, 2))),
    )
    var scores = g.op(OP.DOT, query, k_t)
    scores = g.op(OP.MUL, scores, scale_val)
    if is_causal:
        scores = causal_mask(g, scores)
    var probs = softmax(g, scores, axis=3)
    if dropout_p > 0.0:
        probs = dropout(g, probs, p=dropout_p)
    return g.op(OP.DOT, probs, value)
