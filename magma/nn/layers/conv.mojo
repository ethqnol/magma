from std.utils.index import IndexList

from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.utils import q_sqrt


def Conv2d(
    mut g: Graph,
    inputs: Symbol,
    out_channels: Int,
    kernel_size: IndexList[2],
    padding: IndexList[2] = IndexList[2](0),
    stride: IndexList[2] = IndexList[2](1),
    dilation: IndexList[2] = IndexList[2](1),
) -> Symbol:
    """2D convolution layer over NCHW tensors.

    Args:
        g: Computation graph to append the layer to.
        inputs: Input tensor symbol of shape `(N, C_in, H, W)`.
        out_channels: Number of output channels `C_out`.
        kernel_size: Spatial kernel height and width `(kH, kW)`.
        padding: Zero-padding added to height and width `(pH, pW)`.
        stride: Convolution stride `(sH, sW)`.
        dilation: Kernel element spacing `(dH, dW)`.

    Returns:
        Output tensor symbol of shape `(N, out_channels, H_out, W_out)`.
    """
    var in_channels: Int = inputs.shape[1]
    var fan_in = Scalar[dtype](in_channels * kernel_size[0] * kernel_size[1])
    var bound = Float64(q_sqrt(fan_in))
    var weights = g.param(
        TensorShape(out_channels, in_channels, kernel_size[0], kernel_size[1]),
        init=Param("random_uniform", -bound, bound),
        dtype=inputs.dtype,
    )
    var bias = g.param(
        TensorShape(out_channels),
        init=Param("random_uniform", -bound, bound),
        dtype=inputs.dtype,
    )

    return g.op(
        OP.CONV2D,
        inputs,
        weights,
        bias,
        attributes=AttributeVector(
            Attribute("padding", padding),
            Attribute("stride", stride),
            Attribute("dilation", dilation),
        ),
    )
