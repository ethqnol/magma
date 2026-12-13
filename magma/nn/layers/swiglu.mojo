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
    """SwiGLU gated feed-forward block: `Linear(SiLU(gate(x)) * up(x))`."""
    var d_out = out_dim.or_else(inputs.shape[inputs.shape.rank() - 1])
    var gate = SiLU(g, Linear(g, inputs, hidden_dim, bias=bias))
    var up = Linear(g, inputs, hidden_dim, bias=bias)
    return Linear(g, g.op(OP.MUL, gate, up), d_out, bias=bias)
