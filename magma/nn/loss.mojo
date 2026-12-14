from magma import Graph, Symbol

from . import functional as F


struct MSELoss(Copyable, Movable):
    """Mean Squared Error loss module."""

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean squared error between `y_pred` and `y_true`."""
        return F.mse_loss(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)


struct CrossEntropyLoss(Copyable, Movable):
    """Cross-entropy loss module for integer indices or soft targets."""

    def __init__(out self):
        pass

    def forward(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Compute mean cross-entropy loss from unnormalized logits."""
        return F.cross_entropy(g, y_pred, y_true)

    def __call__(self, mut g: Graph, y_pred: Symbol, y_true: Symbol) -> Symbol:
        """Invoke `self.forward(g, y_pred, y_true)`."""
        return self.forward(g, y_pred, y_true)
