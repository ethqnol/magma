from magma import Graph, Symbol

from . import functional as F


struct MSELoss(Copyable, Movable):
    """Mean Squared Error loss module.

    $$
    \\mathcal{L}(y_{\\text{pred}}, y_{\\text{true}}) = \\frac{1}{N} \\sum_{i=1}^{N} (y_{\\text{true}, i} - y_{\\text{pred}, i})^2
    $$
    """

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean squared error between `y_pred` and `y_true`."""
        return F.mse_loss(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)


struct CrossEntropyLoss(Copyable, Movable):
    """Cross-entropy loss module for integer class indices or soft targets.

    For integer targets $y_n \\in \\{0, \\dots, C-1\\}$ and logits $z_n \\in \\mathbb{R}^C$:

    $$
    \\mathcal{L}(z, y) = -\\frac{1}{N} \\sum_{n=1}^{N} \\log \\frac{e^{z_{n, y_n}}}{\\sum_{c=0}^{C-1} e^{z_{n, c}}}
    $$

    Supports 2D `(N, C)` and 3D `(B, T, V)` logits with `int32`/`int64`
    targets via fused `OP.CROSS_ENTROPY_IDX`, as well as floating-point
    one-hot/soft probability targets.
    """

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean cross-entropy loss from unnormalized logits."""
        return F.cross_entropy(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)


struct L1Loss(Copyable, Movable):
    """Mean Absolute Error (L1) loss module."""

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean L1 loss between `y_pred` and `y_true`."""
        return F.l1_loss(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)


struct HuberLoss(Copyable, Movable):
    """Mean Huber loss module with quadratic-to-linear threshold `delta`."""

    var delta: Float64
    """Threshold switching from quadratic to linear penalty."""

    def __init__(out self, delta: Float64 = 1.0):
        """Construct a HuberLoss module.

        Args:
            delta: Threshold switching from quadratic to linear penalty.
        """
        self.delta = delta

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean Huber loss between `y_pred` and `y_true`."""
        return F.huber_loss(g, y_pred, y_true, delta=self.delta)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)


struct BCEWithLogitsLoss(Copyable, Movable):
    """Numerically stable mean binary cross-entropy loss with logits."""

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean binary cross-entropy loss from unnormalized logits."""
        return F.binary_cross_entropy_with_logits(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)
