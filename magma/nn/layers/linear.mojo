from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.params import Param
from magma.utils import q_sqrt


def Linear(
    mut g: Graph,
    inputs: Symbol,
    n_outputs: Int,
    bias: Bool = True,
) -> Symbol:
    """A fully connected layer."""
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
