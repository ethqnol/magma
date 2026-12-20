from magma import Graph, Symbol

from . import functional as F
from .module import Module


struct ReLU(Copyable, Module, Movable):
    """Rectified Linear Unit module: $\\text{ReLU}(x) = \\max(0, x)$."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.relu(g, x)


struct LeakyReLU(Copyable, Module, Movable):
    """Leaky ReLU module with slope $\\alpha$ for negative inputs.

    $$
    \\text{LeakyReLU}(x) = \\begin{cases} x & x \\ge 0 \\\\ \\alpha x & x < 0 \\end{cases}
    $$
    """

    var negative_slope: Float64
    """Slope applied to negative elements (`x < 0`)."""

    def __init__(out self, negative_slope: Float64 = 0.01):
        """Construct a LeakyReLU module.

        Args:
            negative_slope: Negative-side slope `alpha` (default `0.01`).
        """
        self.negative_slope = negative_slope

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.leaky_relu(g, x, negative_slope=self.negative_slope)


struct Sigmoid(Copyable, Module, Movable):
    """Logistic sigmoid module: $\\sigma(x) = 1 / (1 + e^{-x})$."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.sigmoid(g, x)


struct Tanh(Copyable, Module, Movable):
    """Hyperbolic tangent activation module: $\\tanh(x)$."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.tanh(g, x)


struct Softmax(Copyable, Module, Movable):
    """Numerically stable softmax normalization module along `axis`.

    $$
    \\text{Softmax}(x)_i = \\frac{e^{x_i - m}}{\\sum_j e^{x_j - m}}, \\qquad m = \\max_j x_j
    $$
    """

    var axis: Int
    """Dimension along which probabilities are normalized to sum to 1."""

    def __init__(out self, axis: Int):
        """Construct a Softmax module.

        Args:
            axis: Dimension along which Softmax is computed.
        """
        self.axis = axis

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.softmax(g, x, axis=self.axis)


struct LogSoftmax(Copyable, Module, Movable):
    """Numerically stable log-softmax module along `axis`.

    $$
    \\text{LogSoftmax}(x)_i = (x_i - m) - \\log\\sum_j e^{x_j - m}, \\qquad m = \\max_j x_j
    $$
    """

    var axis: Int
    """Dimension along which log-probabilities are normalized."""

    def __init__(out self, axis: Int):
        """Construct a LogSoftmax module.

        Args:
            axis: Dimension along which LogSoftmax is computed.
        """
        self.axis = axis

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.log_softmax(g, x, axis=self.axis)


struct SiLU(Copyable, Module, Movable):
    """Sigmoid Linear Unit (Swish) module: $\\text{SiLU}(x) = x \\sigma(x)$."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.silu(g, x)


struct GELU(Copyable, Module, Movable):
    """Gaussian Error Linear Unit module (`"none"` or `"tanh"`).

    Computes exact GELU when `approximate="none"`:

    $$
    \\text{GELU}(x) = \\frac{x}{2}\\left(1 + \\text{erf}\\!\\left(\\frac{x}{\\sqrt{2}}\\right)\\right)
    $$

    or the Hendrycks-Gimpel approximation when `approximate="tanh"`:

    $$
    \\text{GELU}(x) \\approx \\frac{x}{2}\\left(1 + \\tanh\\!\\left(\\sqrt{\\frac{2}{\\pi}}(x + 0.044715\\, x^3)\\right)\\right)
    $$
    """

    var approximate: String
    """Approximation mode: `"none"` (exact `erf`) or `"tanh"`."""

    def __init__(out self, approximate: String = "none"):
        """Construct a GELU module.

        Args:
            approximate: `"none"` for exact GELU or `"tanh"` for fast tanh approx.
        """
        self.approximate = approximate

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.gelu(g, x, approximate=self.approximate)


struct ELU(Copyable, Module, Movable):
    """Exponential Linear Unit module with negative-side scale `alpha`."""

    var alpha: Float64
    """Scale factor for negative inputs (default `1.0`)."""

    def __init__(out self, alpha: Float64 = 1.0):
        """Construct an ELU module.

        Args:
            alpha: Negative-side exponential scale (default `1.0`).
        """
        self.alpha = alpha

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.elu(g, x, alpha=self.alpha)


struct Mish(Copyable, Module, Movable):
    """Mish activation module: `x * tanh(softplus(x))`."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.mish(g, x)


struct Hardswish(Copyable, Module, Movable):
    """Hardswish activation module: `x * clamp(x + 3, 0, 6) / 6`."""

    def __init__(out self):
        pass

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.hardswish(g, x)
