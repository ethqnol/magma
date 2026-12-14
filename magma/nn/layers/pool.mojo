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
    """2D max pooling module over NCHW tensors."""

    var kernel_size: IndexList[2]
    var stride: IndexList[2]
    var padding: IndexList[2]
    var dilation: IndexList[2]

    def __init__(
        out self,
        kernel_size: IndexList[2],
        stride: Optional[Int] = None,
        padding: IndexList[2] = IndexList[2](0),
        dilation: IndexList[2] = IndexList[2](1),
    ):
        """Construct a MaxPool2d module with optional scalar stride."""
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
        """Construct a MaxPool2d module with explicit 2D stride."""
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
