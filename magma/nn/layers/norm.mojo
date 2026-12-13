from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param


def LayerNorm(mut g: Graph, inputs: Symbol, eps: Float64 = 1e-5) -> Symbol:
    """Layer normalization over the trailing dimension."""
    var d_dim = inputs.shape[inputs.shape.rank() - 1]
    var weight = g.param(
        TensorShape(d_dim),
        init=Param(List[Float64](length=d_dim, fill=1.0)),
        weight_decay=False,
        dtype=inputs.dtype,
    )
    var bias = g.param(
        TensorShape(d_dim),
        init=Param(List[Float64](length=d_dim, fill=0.0)),
        weight_decay=False,
        dtype=inputs.dtype,
    )
    return g.op(
        OP.LAYERNORM,
        inputs,
        weight,
        bias,
        attributes=AttributeVector(Attribute("eps", eps)),
    )


def RMSNorm(mut g: Graph, inputs: Symbol, eps: Float64 = 1e-6) -> Symbol:
    """Root mean square normalization over the trailing dimension."""
    var d_dim = inputs.shape[inputs.shape.rank() - 1]
    var weight = g.param(
        TensorShape(d_dim),
        init=Param(List[Float64](length=d_dim, fill=1.0)),
        weight_decay=False,
        dtype=inputs.dtype,
    )
    return g.op(
        OP.RMSNORM,
        inputs,
        weight,
        attributes=AttributeVector(Attribute("eps", eps)),
    )
