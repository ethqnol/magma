from magma import Graph, Symbol

from .. import functional as F
from ..module import Module


struct Dropout(Copyable, Module, Movable):
    """Inverted dropout regularization module.

    During training (`model.train()`), zeroes each element independently with
    probability $p$ using an explicit saved boolean mask $m_i \\sim \\text{Bernoulli}(1 - p)$
    and rescales kept activations by $\\frac{1}{1 - p}$ so expected values remain
    unchanged:

    $$
    y_i = \\begin{cases} \\dfrac{m_i}{1 - p} x_i & \\text{training} \\\\ x_i & \\text{eval} \\end{cases}
    $$

    During evaluation (`model.eval()`), acts as the exact identity function and
    does not advance `model.rng_state`.
    """

    var p: Float64
    """Probability of zeroing each element during training (`0.0 <= p <= 1.0`)."""

    def __init__(out self, p: Float64 = 0.5):
        """Construct a Dropout module.

        Args:
            p: Drop probability in `[0.0, 1.0]`.
        """
        self.p = p

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.dropout(g, x, p=self.p)
