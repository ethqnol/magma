from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.params import Param
from magma.utils import q_sqrt


def Linear(
    mut g: Graph,
    inputs: Symbol,
    n_outputs: Int,
    bias: Bool = True,
) -> Symbol:
    """Fully connected linear projection: $y = x W + b$.

    Supports arbitrary leading batch dimensions `(*, in_features)` and
    inherits `inputs.dtype`. When `bias=True`, the bias parameter is created
    with `weight_decay=False`.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(*, in_features)`.
        n_outputs: Number of output features.
        bias: Whether to include an additive bias parameter.

    Returns:
        Output tensor symbol of shape `(*, n_outputs)`.
    """
    var in_features = inputs.shape[inputs.shape.rank() - 1]
    var bound = Float64(q_sqrt(Scalar[dtype](in_features)))
    var weights = g.param(
        TensorShape(in_features, n_outputs),
        init=Param("random_uniform", -bound, bound),
        dtype=inputs.dtype,
    )
    var res = g.op(OP.DOT, inputs, weights)
    if not bias:
        return res

    var b = g.param(
        TensorShape(n_outputs),
        init=Param("random_uniform", -bound, bound),
        weight_decay=False,
        dtype=inputs.dtype,
    )
    return g.op(OP.ADD, res, b)
