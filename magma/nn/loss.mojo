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
