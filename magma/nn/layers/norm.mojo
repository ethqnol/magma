from std.os import abort

from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param

from ..module import Module


struct LayerNorm(Copyable, Module, Movable):
    """Layer normalization module over the trailing feature dimension.

    Computes $y = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta$
    in `accum_dtype` with `weight_decay=False` on both $\\gamma$ and $\\beta$.
    """

    var normalized_shape: Optional[Int]
    var eps: Float64
    var weight: Optional[Symbol]
    var bias_sym: Optional[Symbol]

    def __init__(
        out self,
        normalized_shape: Optional[Int] = None,
        eps: Float64 = 1e-5,
    ):
        """Construct a LayerNorm module."""
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = None
        self.bias_sym = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var d_dim = x.shape[x.shape.rank() - 1]
        if self.normalized_shape and d_dim != self.normalized_shape.value():
            abort(
                "LayerNorm: input trailing dimension does not match"
                " normalized_shape"
            )

        if not self.weight:
            self.weight = g.param(
                TensorShape(d_dim),
                init=Param(List[Float64](length=d_dim, fill=1.0)),
                weight_decay=False,
                dtype=x.dtype,
            )
            self.bias_sym = g.param(
                TensorShape(d_dim),
                init=Param(List[Float64](length=d_dim, fill=0.0)),
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if d_dim != w.shape[0] or x.dtype != w.dtype:
                abort("LayerNorm: reused module input shape or dtype mismatch")

        return g.op(
            OP.LAYERNORM,
            x,
            self.weight.value(),
            self.bias_sym.value(),
            attributes=AttributeVector(Attribute("eps", self.eps)),
        )


struct RMSNorm(Copyable, Module, Movable):
    """Root mean square normalization module over the trailing dimension.

    Computes $y = \\frac{x}{\\sqrt{\\frac{1}{D}\\sum_i x_i^2 + \\epsilon}} \\odot \\gamma$
    in `accum_dtype` with `weight_decay=False` on $\\gamma$.
    """

    var normalized_shape: Optional[Int]
    var eps: Float64
    var weight: Optional[Symbol]

    def __init__(
        out self,
        normalized_shape: Optional[Int] = None,
        eps: Float64 = 1e-6,
    ):
        """Construct an RMSNorm module."""
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var d_dim = x.shape[x.shape.rank() - 1]
        if self.normalized_shape and d_dim != self.normalized_shape.value():
            abort(
                "RMSNorm: input trailing dimension does not match"
                " normalized_shape"
            )

        if not self.weight:
            self.weight = g.param(
                TensorShape(d_dim),
                init=Param(List[Float64](length=d_dim, fill=1.0)),
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if d_dim != w.shape[0] or x.dtype != w.dtype:
                abort("RMSNorm: reused module input shape or dtype mismatch")

        return g.op(
            OP.RMSNORM,
            x,
            self.weight.value(),
            attributes=AttributeVector(Attribute("eps", self.eps)),
        )
