from std.os import abort
from std.utils.index import IndexList

from magma import Graph, OP, Symbol, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.utils import q_sqrt

from ..module import Module


struct Conv2d(Copyable, Module, Movable):
    """2D convolution module over NCHW tensors with cached parameters."""

    var in_channels: Optional[Int]
    var out_channels: Int
    var kernel_size: IndexList[2]
    var stride: IndexList[2]
    var padding: IndexList[2]
    var dilation: IndexList[2]
    var weight: Optional[Symbol]
    var bias_sym: Optional[Symbol]

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: IndexList[2],
        stride: IndexList[2] = IndexList[2](1),
        padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a Conv2d module with explicit input and output channels."""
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
        """Construct a Conv2d module inferring `in_channels` on first call."""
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
