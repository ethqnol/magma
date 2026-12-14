from std.utils.index import IndexList

from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector


def set_static_stride(
    kernel_size: IndexList[2], stride: Optional[Int] = None
) -> IndexList[2]:
    if stride:
        return IndexList[2](stride.value(), stride.value())
    return kernel_size


def MaxPool2d(
    mut g: Graph,
    inputs: Symbol,
    kernel_size: IndexList[2],
    stride: Optional[Int] = None,
    padding: IndexList[2] = IndexList[2](0),
    dilation: IndexList[2] = IndexList[2](1),
) -> Symbol:
    """2D max pooling layer with optional scalar stride.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(N, C, H, W)`.
        kernel_size: Pooling window size `(kH, kW)`.
        stride: Optional scalar stride (defaults to `kernel_size`).
        padding: Implicit zero-padding `(pH, pW)`.
        dilation: Element spacing inside the pooling window `(dH, dW)`.

    Returns:
        Pooled tensor symbol of shape `(N, C, H_out, W_out)`.
    """
    var stride_temp = set_static_stride(kernel_size, stride)
    return MaxPool2d(g, inputs, kernel_size, stride_temp, padding, dilation)


def MaxPool2d(
    mut g: Graph,
    inputs: Symbol,
    kernel_size: IndexList[2],
    stride: IndexList[2],
    padding: IndexList[2] = IndexList[2](0),
    dilation: IndexList[2] = IndexList[2](1),
) -> Symbol:
    """2D max pooling layer with explicit 2D stride.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(N, C, H, W)`.
        kernel_size: Pooling window size `(kH, kW)`.
        stride: Pooling stride `(sH, sW)`.
        padding: Implicit zero-padding `(pH, pW)`.
        dilation: Element spacing inside the pooling window `(dH, dW)`.

    Returns:
        Pooled tensor symbol of shape `(N, C, H_out, W_out)`.
    """
    return g.op(
        OP.MAXPOOL2D,
        inputs,
        attributes=AttributeVector(
            Attribute("kernel_size", kernel_size),
            Attribute("padding", padding),
            Attribute("stride", stride),
            Attribute("dilation", dilation),
        ),
    )
