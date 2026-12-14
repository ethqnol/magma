from magma import Graph, Symbol

from .. import functional as F
from ..module import Module


struct Dropout(Copyable, Module, Movable):
    """Inverted dropout module with drop probability `p` during training.

    During evaluation (`model.eval()`), acts as the identity function.
    """

    var p: Float64

    def __init__(out self, p: Float64 = 0.5):
        """Construct a Dropout module."""
        self.p = p

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.dropout(g, x, p=self.p)
