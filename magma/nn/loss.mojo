import magma.nn as nn
from magma import Graph, OP, Symbol, Tensor, TensorShape


def MSELoss(
    mut g: Graph,
    y_pred: Symbol,
    y_true: Symbol,
) -> Symbol:
    """Mean Squared Error loss: $\\frac{1}{N} \\sum (y_{\\text{true}} - y_{\\text{pred}})^2$.

    Args:
        g: Computation graph to append the loss nodes to.
        y_pred: Predicted values symbol.
        y_true: Target values symbol with the same shape as `y_pred`.

    Returns:
        Scalar loss symbol.
    """
    var diff = g.op(OP.SUB, y_true, y_pred)
    var loss = g.op(OP.POW, diff, 2)
    var mean_loss = g.op(OP.MEAN, loss)

    return mean_loss


def CrossEntropyLoss(
    mut g: Graph,
    y_pred: Symbol,
    y_true: Symbol,
) -> Symbol:
    """Cross-entropy loss from unnormalized logits.

    Supports both integer class indices (`int32`/`int64`, 2D `(N, C)` or 3D
    `(B, T, V)` logits via fused `OP.CROSS_ENTROPY_IDX`) and one-hot/soft
    floating-point target distributions.

    Args:
        g: Computation graph to append the loss nodes to.
        y_pred: Unnormalized logit tensor symbol.
        y_true: Integer class indices or floating-point target probabilities.

    Returns:
        Scalar mean cross-entropy loss symbol.
    """
    if y_true.dtype.is_integral():
        return g.op(OP.CROSS_ENTROPY_IDX, y_pred, y_true)

    var log_softmax = nn.LogSoftmax(g, y_pred, axis=1)

    var targets_log_softmax = g.op(OP.MUL, y_true, log_softmax)
    var ret = g.op(OP.SUM, targets_log_softmax)
    var neg_div_n = g.op(OP.MUL, ret, -1.0 / Float64(y_pred.shape[0]))

    return neg_div_n
