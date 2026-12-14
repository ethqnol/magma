from magma import Graph, OP, Symbol

from ..activations import SiLU
from .linear import Linear


def SwiGLU(
    mut g: Graph,
    inputs: Symbol,
    hidden_dim: Int,
    out_dim: Optional[Int] = None,
    bias: Bool = False,
) -> Symbol:
    """SwiGLU gated feed-forward block: `Linear(SiLU(gate(x)) * up(x))`.

    Args:
        g: Computation graph to append the block to.
        inputs: Input tensor symbol of shape `(*, D)`.
        hidden_dim: Intermediate gated projection dimension.
        out_dim: Optional output dimension (defaults to input feature width `D`).
        bias: Whether linear projections include additive bias terms.

    Returns:
        Output tensor symbol of shape `(*, out_dim)`.
    """
    var d_out = out_dim.or_else(inputs.shape[inputs.shape.rank() - 1])
    var gate = SiLU(g, Linear(g, inputs, hidden_dim, bias=bias))
    var up = Linear(g, inputs, hidden_dim, bias=bias)
    return Linear(g, g.op(OP.MUL, gate, up), d_out, bias=bias)
