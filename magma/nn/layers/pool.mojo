from std.utils.index import IndexList

from magma import Graph, OP, Symbol
from magma.autograd.attributes import Attribute, AttributeVector

from ..module import Module


def set_static_stride(
    kernel_size: IndexList[2], stride: Optional[Int] = None
) -> IndexList[2]:
    if stride:
        return IndexList[2](stride.value(), stride.value())
    return kernel_size


struct MaxPool2d(Copyable, Module, Movable):
    """2D max pooling module over NCHW tensors.

    Slides a $(k_H, k_W)$ window across an input of shape
    $(N, C, H_{\\text{in}}, W_{\\text{in}})$ and takes the maximum in each window:

    $$
    y_{n, c, h, w} = \\max_{0 \\le u < k_H,\\; 0 \\le v < k_W} x_{n, c,\\, h \\cdot s_H + u \\cdot d_H - p_H,\\, w \\cdot s_W + v \\cdot d_W - p_W}
    $$

    Output spatial dimensions match:

    $$
    H_{\\text{out}} = \\left\\lfloor \\frac{H_{\\text{in}} + 2 p_H - d_H (k_H - 1) - 1}{s_H} + 1 \\right\\rfloor, \\quad
    W_{\\text{out}} = \\left\\lfloor \\frac{W_{\\text{in}} + 2 p_W - d_W (k_W - 1) - 1}{s_W} + 1 \\right\\rfloor
    $$
    """

    var kernel_size: IndexList[2]
    """Pooling window height and width `(kH, kW)`."""
    var stride: IndexList[2]
    """Window stride `(sH, sW)` (defaults to `kernel_size`)."""
    var padding: IndexList[2]
    """Implicit negative-infinity padding `(pH, pW)`."""
    var dilation: IndexList[2]
    """Spacing `(dH, dW)` between elements inside each pooling window."""

    def __init__(
        out self,
        kernel_size: IndexList[2],
        stride: Optional[Int] = None,
        padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a MaxPool2d module with optional scalar stride.

        Args:
            kernel_size: Pooling window size `(kH, kW)`.
            stride: Optional isotropic stride (defaults to `kernel_size`).
            padding: Implicit zero/neg-inf padding `(pH, pW)`.
            dilation: Element spacing inside the pooling window `(dH, dW)`.
        """
        self.kernel_size = kernel_size
        self.stride = set_static_stride(kernel_size, stride)
        self.padding = padding
        self.dilation = dilation

    def __init__(
        out self,
        kernel_size: IndexList[2],
        stride: IndexList[2],
        padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a MaxPool2d module with explicit 2D stride.

        Args:
            kernel_size: Pooling window size `(kH, kW)`.
            stride: Explicit 2D stride `(sH, sW)`.
            padding: Implicit padding `(pH, pW)`.
            dilation: Element spacing inside the pooling window `(dH, dW)`.
        """
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return g.op(
            OP.MAXPOOL2D,
            x,
            attributes=AttributeVector(
                Attribute("kernel_size", self.kernel_size),
                Attribute("padding", self.padding),
                Attribute("stride", self.stride),
                Attribute("dilation", self.dilation),
            ),
        )


struct AvgPool2d(Copyable, Module, Movable):
    """2D average pooling module over NCHW tensors."""

    var kernel_size: IndexList[2]
    """Pooling window height and width `(kH, kW)`."""
    var stride: IndexList[2]
    """Window stride `(sH, sW)` (defaults to `kernel_size`)."""
    var padding: IndexList[2]
    """Implicit zero padding `(pH, pW)`."""
    var count_include_pad: Bool
    """Whether zero-padding entries count in the averaging denominator."""

    def __init__(
        out self,
        kernel_size: IndexList[2],
        stride: Optional[Int] = None,
        padding: IndexList[2] = IndexList[2](0),
        count_include_pad: Bool = True,
    ):
        """Construct an AvgPool2d module with optional scalar stride."""
        self.kernel_size = kernel_size
        self.stride = set_static_stride(kernel_size, stride)
        self.padding = padding
        self.count_include_pad = count_include_pad

    def __init__(
        out self,
        kernel_size: IndexList[2],
        stride: IndexList[2],
        padding: IndexList[2] = IndexList[2](0),
        count_include_pad: Bool = True,
    ):
        """Construct an AvgPool2d module with explicit 2D stride."""
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.count_include_pad = count_include_pad

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var inc = 1 if self.count_include_pad else 0
        return g.op(
            OP.AVGPOOL2D,
            x,
            attributes=AttributeVector(
                Attribute("kernel_size", self.kernel_size),
                Attribute("padding", self.padding),
                Attribute("stride", self.stride),
                Attribute("include_pad", inc),
            ),
        )
