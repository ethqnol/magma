from std.os import abort

from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param

from ..module import Module


struct LayerNorm(Copyable, Module, Movable):
    """Layer normalization module over the trailing feature dimension.

    Normalizes each row $x \\in \\mathbb{R}^D$ using two-pass centered variance
    in `accum_dtype` and applies learnable affine parameters $\\gamma, \\beta$:

    $$
    \\mu = \\frac{1}{D}\\sum_{i=1}^{D} x_i, \\qquad
    \\sigma^2 = \\frac{1}{D}\\sum_{i=1}^{D} (x_i - \\mu)^2
    $$

    $$
    y = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta
    $$

    Both `weight` ($\\gamma$, initialized to $1$) and `bias_sym` ($\\beta$,
    initialized to $0$) are created with `weight_decay=False`.
    """

    var normalized_shape: Optional[Int]
    """Expected trailing dimension `D` (`None` infers on first call)."""
    var eps: Float64
    """Stability constant added to variance inside the square root."""
    var weight: Optional[Symbol]
    """Cached learnable scale parameter symbol `gamma` (`weight_decay=False`)."""
    var bias_sym: Optional[Symbol]
    """Cached learnable shift parameter symbol `beta` (`weight_decay=False`)."""

    def __init__(
        out self,
        normalized_shape: Optional[Int] = None,
        eps: Float64 = 1e-5,
    ):
        """Construct a LayerNorm module.

        Args:
            normalized_shape: Expected trailing feature width `D` (or `None`).
            eps: Numerical stability constant added to the denominator variance.
        """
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

    Normalizes each row $x \\in \\mathbb{R}^D$ by its root mean square in
    `accum_dtype` without mean-centering or bias:

    $$
    \\text{RMS}(x) = \\sqrt{\\frac{1}{D}\\sum_{i=1}^{D} x_i^2 + \\epsilon}, \\qquad
    y = \\frac{x}{\\text{RMS}(x)} \\odot \\gamma
    $$

    `weight` ($\\gamma$, initialized to $1$) is created with `weight_decay=False`.
    """

    var normalized_shape: Optional[Int]
    """Expected trailing dimension `D` (`None` infers on first call)."""
    var eps: Float64
    """Stability constant added to mean square inside the square root."""
    var weight: Optional[Symbol]
    """Cached learnable scale parameter symbol `gamma` (`weight_decay=False`)."""

    def __init__(
        out self,
        normalized_shape: Optional[Int] = None,
        eps: Float64 = 1e-6,
    ):
        """Construct an RMSNorm module.

        Args:
            normalized_shape: Expected trailing feature width `D` (or `None`).
            eps: Numerical stability constant added to the mean square.
        """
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


struct GroupNorm(Copyable, Module, Movable):
    """Group normalization module over channel groups of `(N, C, ...)`."""

    var num_groups: Int
    """Number of groups `G` to divide channels `C` into."""
    var num_channels: Int
    """Expected number of channels `C`."""
    var eps: Float64
    """Stability constant added to variance inside the square root."""
    var weight: Optional[Symbol]
    """Cached learnable scale parameter symbol `gamma` (`weight_decay=False`)."""
    var bias_sym: Optional[Symbol]
    """Cached learnable shift parameter symbol `beta` (`weight_decay=False`)."""

    def __init__(
        out self,
        num_groups: Int,
        num_channels: Int,
        eps: Float64 = 1e-5,
    ):
        """Construct a GroupNorm module."""
        if num_groups <= 0 or num_channels <= 0:
            abort("GroupNorm: num_groups and num_channels must be > 0")
        if num_channels % num_groups != 0:
            abort("GroupNorm: num_channels must be divisible by num_groups")
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = None
        self.bias_sym = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        if x.shape.rank() < 2 or x.shape[1] != self.num_channels:
            abort("GroupNorm: input must have rank >= 2 and shape[1] == C")

        if not self.weight:
            self.weight = g.param(
                TensorShape(self.num_channels),
                init=Param(List[Float64](length=self.num_channels, fill=1.0)),
                weight_decay=False,
                dtype=x.dtype,
            )
            self.bias_sym = g.param(
                TensorShape(self.num_channels),
                init=Param(List[Float64](length=self.num_channels, fill=0.0)),
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if x.dtype != w.dtype:
                abort("GroupNorm: reused module input dtype mismatch")

        return g.op(
            OP.GROUPNORM,
            x,
            self.weight.value(),
            self.bias_sym.value(),
            attributes=AttributeVector(
                Attribute("num_groups", self.num_groups),
                Attribute("eps", self.eps),
            ),
        )


struct BatchNorm2d(Copyable, Module, Movable):
    """Stateful 2D Batch Normalization over `(N, C, H, W)` tensors."""

    var num_features: Optional[Int]
    """Expected channel count `C` (`None` infers on first call)."""
    var eps: Float64
    """Stability constant added to variance inside the square root."""
    var momentum: Float64
    """Exponential moving average factor for running stats."""
    var affine: Bool
    """Whether learnable affine parameters `gamma`, `beta` are trainable."""
    var weight: Optional[Symbol]
    """Cached scale symbol `gamma` (`weight_decay=False`)."""
    var bias_sym: Optional[Symbol]
    """Cached shift symbol `beta` (`weight_decay=False`)."""
    var running_mean: Optional[Symbol]
    """Non-trainable running mean buffer of shape `(C,)`."""
    var running_var: Optional[Symbol]
    """Non-trainable running variance buffer of shape `(C,)`."""

    def __init__(
        out self,
        num_features: Optional[Int] = None,
        eps: Float64 = 1e-5,
        momentum: Float64 = 0.1,
        affine: Bool = True,
    ):
        """Construct a BatchNorm2d module."""
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = None
        self.bias_sym = None
        self.running_mean = None
        self.running_var = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        if x.shape.rank() != 4:
            abort("BatchNorm2d: input must be 4D (N, C, H, W)")
        var C = x.shape[1]
        if self.num_features and C != self.num_features.value():
            abort("BatchNorm2d: input channels do not match num_features")

        if not self.weight:
            self.weight = g.param(
                TensorShape(C),
                init=Param(List[Float64](length=C, fill=1.0)),
                trainable=self.affine,
                weight_decay=False,
                dtype=x.dtype,
            )
            self.bias_sym = g.param(
                TensorShape(C),
                init=Param(List[Float64](length=C, fill=0.0)),
                trainable=self.affine,
                weight_decay=False,
                dtype=x.dtype,
            )
            self.running_mean = g.param(
                TensorShape(C),
                init=Param(List[Float64](length=C, fill=0.0)),
                trainable=False,
                weight_decay=False,
                dtype=x.dtype,
            )
            self.running_var = g.param(
                TensorShape(C),
                init=Param(List[Float64](length=C, fill=1.0)),
                trainable=False,
                weight_decay=False,
                dtype=x.dtype,
            )
        else:
            var w = self.weight.value()
            if C != w.shape[0] or x.dtype != w.dtype:
                abort("BatchNorm2d: reused module channels or dtype mismatch")

        return g.batch_norm2d(
            x,
            self.weight.value(),
            self.bias_sym.value(),
            self.running_mean.value(),
            self.running_var.value(),
            momentum=self.momentum,
            eps=self.eps,
        )
