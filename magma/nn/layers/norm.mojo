from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param


def LayerNorm(mut g: Graph, inputs: Symbol, eps: Float64 = 1e-5) -> Symbol:
    """Layer normalization over the trailing feature dimension.

    Computes $y = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta$
    in `accum_dtype` with `weight_decay=False` on both $\\gamma$ and $\\beta$.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(*, D)`.
        eps: Numerical stability constant $\\epsilon$ added to variance.

    Returns:
        Normalized tensor symbol with the same shape and dtype as `inputs`.
    """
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
    """Root mean square normalization over the trailing feature dimension.

    Computes $y = \\frac{x}{\\sqrt{\\frac{1}{D}\\sum_i x_i^2 + \\epsilon}} \\odot \\gamma$
    in `accum_dtype` with `weight_decay=False` on $\\gamma$.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(*, D)`.
        eps: Numerical stability constant $\\epsilon$ added to mean square.

    Returns:
        Normalized tensor symbol with the same shape and dtype as `inputs`.
    """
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
