from magma import Graph, OP, Symbol

from .. import functional as F
from ..module import Module
from .linear import Linear


struct SwiGLU(Copyable, Module, Movable):
    """SwiGLU gated feed-forward block: `down(SiLU(gate(x)) * up(x))`."""

    var gate_proj: Linear
    var up_proj: Linear
    var down_proj: Optional[Linear]
    var hidden_dim: Int
    var out_dim: Optional[Int]
    var bias: Bool

    def __init__(
        out self,
        in_dim: Int,
        hidden_dim: Int,
        out_dim: Optional[Int] = None,
        bias: Bool = False,
    ):
        """Construct a SwiGLU module with explicit input dimension."""
        var d_out = out_dim.or_else(in_dim)
        self.gate_proj = Linear(in_dim, hidden_dim, bias=bias)
        self.up_proj = Linear(in_dim, hidden_dim, bias=bias)
        self.down_proj = Linear(hidden_dim, d_out, bias=bias)
        self.hidden_dim = hidden_dim
        self.out_dim = d_out
        self.bias = bias

    def __init__(
        out self,
        hidden_dim: Int,
        out_dim: Optional[Int] = None,
        bias: Bool = False,
    ):
        """Construct a SwiGLU module inferring `in_dim` on first call."""
        self.gate_proj = Linear(hidden_dim, bias=bias)
        self.up_proj = Linear(hidden_dim, bias=bias)
        if out_dim:
            self.down_proj = Linear(hidden_dim, out_dim.value(), bias=bias)
        else:
            self.down_proj = None
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.bias = bias

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var gate = F.silu(g, self.gate_proj(g, x))
        var up = self.up_proj(g, x)
        if not self.down_proj:
            var d_out = self.out_dim.or_else(x.shape[x.shape.rank() - 1])
            self.down_proj = Linear(self.hidden_dim, d_out, bias=self.bias)
        return self.down_proj.value()(g, g.op(OP.MUL, gate, up))
