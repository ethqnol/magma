from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.params import Param
from magma.utils import q_sqrt


def Linear(
    mut g: Graph,
    inputs: Symbol,
    n_outputs: Int,
) -> Symbol:
    """A fully connected layer."""
    var fan_in = Scalar[dtype](inputs.shape[1])
    var bound = q_sqrt(fan_in)
    var weights = g.param(
        TensorShape(inputs.shape[1], n_outputs),
        init=Param("random_uniform", -bound, bound),
    )
    var b = g.param(
        TensorShape(n_outputs), init=Param("random_uniform", -bound, bound)
    )

    var res = g.op(OP.DOT, inputs, weights)
    return g.op(OP.ADD, res, b)
