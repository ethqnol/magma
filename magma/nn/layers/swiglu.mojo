from magma import Graph, OP, Symbol

from .. import functional as F
from ..module import Module
from .linear import Linear


struct SwiGLU(Copyable, Module, Movable):
    """SwiGLU gated feed-forward network block (Shazeer 2020 / Llama FFN).

    Computes a gated linear unit with SiLU activation:

    $$
    \\text{SwiGLU}(x) = \\bigl(\\text{SiLU}(x W_{\\text{gate}}) \\odot (x W_{\\text{up}})\\bigr) W_{\\text{down}}
    $$
    """

    var gate_proj: Linear
    """Gate projection `Linear(d_in, hidden_dim)` fed into `SiLU`."""
    var up_proj: Linear
    """Value/up projection `Linear(d_in, hidden_dim)`."""
    var down_proj: Optional[Linear]
    """Output projection `Linear(hidden_dim, out_dim)`."""
    var hidden_dim: Int
    """Intermediate gated width."""
    var out_dim: Optional[Int]
    """Output width (defaults to `d_in` when `None`)."""
    var bias: Bool
    """Whether the three linear projections include bias terms."""

    def __init__(
        out self,
        in_dim: Int,
        hidden_dim: Int,
        out_dim: Optional[Int] = None,
        bias: Bool = False,
    ):
        """Construct a SwiGLU module with explicit input dimension.

        Args:
            in_dim: Input feature dimension `d_in`.
            hidden_dim: Intermediate gated projection dimension.
            out_dim: Output dimension (defaults to `in_dim`).
            bias: Whether to include additive bias in the linear projections.
        """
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
        """Construct a SwiGLU module inferring `in_dim` on first call.

        Args:
            hidden_dim: Intermediate gated projection dimension.
            out_dim: Output dimension (defaults to input trailing dimension).
            bias: Whether to include additive bias in the linear projections.
        """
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
