from std.os import abort
from std.utils.index import IndexList

from magma import Graph, OP, Symbol, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.utils import q_sqrt

from ..module import Module


struct Conv2d(Copyable, Module, Movable):
    """2D convolution module over NCHW tensors with cached parameters.

    Applies a 2D cross-correlation over an input of shape $(N, C_{\\text{in}}, H_{\\text{in}}, W_{\\text{in}})$
    to produce $(N, C_{\\text{out}}, H_{\\text{out}}, W_{\\text{out}})$:

    $$
    y_{n, c_{\\text{out}}, h, w} = b_{c_{\\text{out}}} + \\sum_{c=0}^{C_{\\text{in}}-1} \\sum_{u=0}^{k_H-1} \\sum_{v=0}^{k_W-1} W_{c_{\\text{out}}, c, u, v}\\, x_{n, c,\\, h \\cdot s_H + u \\cdot d_H - p_H,\\, w \\cdot s_W + v \\cdot d_W - p_W}
    $$

    Output spatial dimensions are:

    $$
    H_{\\text{out}} = \\left\\lfloor \\frac{H_{\\text{in}} + 2 p_H - d_H (k_H - 1) - 1}{s_H} + 1 \\right\\rfloor, \\quad
    W_{\\text{out}} = \\left\\lfloor \\frac{W_{\\text{in}} + 2 p_W - d_W (k_W - 1) - 1}{s_W} + 1 \\right\\rfloor
    $$

    Weights and biases are initialized from $\\mathcal{U}(-k, k)$ where
    $k = 1 / \\sqrt{C_{\\text{in}} \\cdot k_H \\cdot k_W}$, and `bias_sym` is
    created with `weight_decay=False`.
    """

    var in_channels: Optional[Int]
    """Expected input channels `C_in` (`None` infers from input on first call)."""
    var out_channels: Int
    """Number of output channels `C_out` produced by the convolution."""
    var kernel_size: IndexList[2]
    """Spatial height and width `(kH, kW)` of the convolving kernel."""
    var stride: IndexList[2]
    """Spatial stride `(sH, sW)` of the convolution."""
    var padding: IndexList[2]
    """Zero-padding `(pH, pW)` added to both sides of input height and width."""
    var dilation: IndexList[2]
    """Spacing `(dH, dW)` between kernel elements."""
    var weight: Optional[Symbol]
    """Cached kernel weight symbol of shape `(C_out, C_in, kH, kW)`."""
    var bias_sym: Optional[Symbol]
    """Cached additive bias symbol of shape `(C_out,)` (`weight_decay=False`)."""

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: IndexList[2],
        stride: IndexList[2] = IndexList[2](1),
        padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a Conv2d module with explicit input and output channels.

        Args:
            in_channels: Number of channels in the input image (`C_in`).
            out_channels: Number of channels produced by the convolution (`C_out`).
            kernel_size: Size of the convolving kernel `(kH, kW)`.
            stride: Stride of the convolution `(sH, sW)`.
            padding: Zero-padding added to both sides `(pH, pW)`.
            dilation: Spacing between kernel elements `(dH, dW)`.
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = None
        self.bias_sym = None

    def __init__(
        out self,
        out_channels: Int,
        kernel_size: IndexList[2],
        padding: IndexList[2] = IndexList[2](0),
        stride: IndexList[2] = IndexList[2](1),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a Conv2d module inferring `in_channels` on first call.

        Args:
            out_channels: Number of channels produced by the convolution (`C_out`).
            kernel_size: Size of the convolving kernel `(kH, kW)`.
            padding: Zero-padding added to both sides `(pH, pW)`.
            stride: Stride of the convolution `(sH, sW)`.
            dilation: Spacing between kernel elements `(dH, dW)`.
        """
        self.in_channels = None
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = None
        self.bias_sym = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var actual_in = x.shape[1]
        if self.in_channels and actual_in != self.in_channels.value():
            abort("Conv2d: input channel count does not match in_channels")

        if not self.weight:
            var fan_in = Scalar[dtype](
                actual_in * self.kernel_size[0] * self.kernel_size[1]
            )
            var bound = Float64(q_sqrt(fan_in))
            self.weight = g.param(
                TensorShape(
                    self.out_channels,
                    actual_in,
                    self.kernel_size[0],
                    self.kernel_size[1],
                ),
                init=Param("random_uniform", -bound, bound),
                dtype=x.dtype,
            )
            self.bias_sym = g.param(
                TensorShape(self.out_channels),
                init=Param("random_uniform", -bound, bound),
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if actual_in != w.shape[1] or x.dtype != w.dtype:
                abort("Conv2d: reused module input channels or dtype mismatch")

        return g.op(
            OP.CONV2D,
            x,
            self.weight.value(),
            self.bias_sym.value(),
            attributes=AttributeVector(
                Attribute("padding", self.padding),
                Attribute("stride", self.stride),
                Attribute("dilation", self.dilation),
            ),
        )


struct ConvTranspose2d(Copyable, Module, Movable):
    """2D transposed convolution module over NCHW tensors."""

    var in_channels: Optional[Int]
    """Expected input channels `C_in` (`None` infers on first call)."""
    var out_channels: Int
    """Number of output channels `C_out`."""
    var kernel_size: IndexList[2]
    """Spatial kernel size `(kH, kW)`."""
    var stride: IndexList[2]
    """Spatial stride `(sH, sW)`."""
    var padding: IndexList[2]
    """Padding `(pH, pW)` removed from each side of output."""
    var output_padding: IndexList[2]
    """Additional output size `(opH, opW)` added to one side."""
    var dilation: IndexList[2]
    """Kernel element spacing `(dH, dW)`."""
    var weight: Optional[Symbol]
    """Cached kernel symbol of shape `(C_in, C_out, kH, kW)`."""
    var bias_sym: Optional[Symbol]
    """Cached additive bias symbol of shape `(C_out,)` (`weight_decay=False`)."""

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: IndexList[2],
        stride: IndexList[2] = IndexList[2](1),
        padding: IndexList[2] = IndexList[2](0),
        output_padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a ConvTranspose2d module with explicit channels."""
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.weight = None
        self.bias_sym = None

    def __init__(
        out self,
        out_channels: Int,
        kernel_size: IndexList[2],
        stride: IndexList[2] = IndexList[2](1),
        padding: IndexList[2] = IndexList[2](0),
        output_padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a ConvTranspose2d module inferring `in_channels`."""
        self.in_channels = None
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.weight = None
        self.bias_sym = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var actual_in = x.shape[1]
        if self.in_channels and actual_in != self.in_channels.value():
            abort(
                "ConvTranspose2d: input channel count does not match"
                " in_channels"
            )

        if not self.weight:
            var fan = Scalar[dtype](
                self.out_channels * self.kernel_size[0] * self.kernel_size[1]
            )
            var bound = Float64(q_sqrt(fan))
            self.weight = g.param(
                TensorShape(
                    actual_in,
                    self.out_channels,
                    self.kernel_size[0],
                    self.kernel_size[1],
                ),
                init=Param("random_uniform", -bound, bound),
                dtype=x.dtype,
            )
            self.bias_sym = g.param(
                TensorShape(self.out_channels),
                init=Param("random_uniform", -bound, bound),
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if actual_in != w.shape[0] or x.dtype != w.dtype:
                abort(
                    "ConvTranspose2d: reused module input channels or dtype"
                    " mismatch"
                )

        return g.op(
            OP.CONVTRANSPOSE2D,
            x,
            self.weight.value(),
            self.bias_sym.value(),
            attributes=AttributeVector(
                Attribute("padding", self.padding),
                Attribute("output_padding", self.output_padding),
                Attribute("stride", self.stride),
                Attribute("dilation", self.dilation),
            ),
        )
