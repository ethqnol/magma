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
    """Leaky ReLU module with slope $\\alpha$ for negative inputs."""

    var negative_slope: Float64

    def __init__(out self, negative_slope: Float64 = 0.01):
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
    """Numerically stable softmax normalization module along `axis`."""

    var axis: Int

    def __init__(out self, axis: Int):
        self.axis = axis

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.softmax(g, x, axis=self.axis)


struct LogSoftmax(Copyable, Module, Movable):
    """Numerically stable log-softmax module along `axis`."""

    var axis: Int

    def __init__(out self, axis: Int):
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
    """Gaussian Error Linear Unit module (`"none"` or `"tanh"`)."""

    var approximate: String

    def __init__(out self, approximate: String = "none"):
        self.approximate = approximate

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.gelu(g, x, approximate=self.approximate)
