from std.os import abort

from magma import Graph, OP, Symbol, TensorShape, dtype
from magma.autograd.params import Param
from magma.utils import q_sqrt

from ..module import Module


struct Linear(Copyable, Module, Movable):
    """Fully connected linear projection module over the trailing dimension.

    Applies an affine transformation to any tensor of shape $(*, d_{\\text{in}})$:

    $$
    y = x W + b, \\qquad W \\in \\mathbb{R}^{d_{\\text{in}} \\times d_{\\text{out}}}, \\quad b \\in \\mathbb{R}^{d_{\\text{out}}}
    $$

    Weights and biases are initialized from $\\mathcal{U}(-k, k)$ where
    $k = 1 / \\sqrt{d_{\\text{in}}}$. When `bias=True`, `bias_sym` is marked
    `weight_decay=False`. Repeated calls to the same instance reuse `weight`
    and `bias_sym` (enabling weight sharing).
    """

    var in_features: Optional[Int]
    """Expected input feature width `d_in` (`None` infers on first call)."""
    var out_features: Int
    """Output feature width `d_out`."""
    var bias: Bool
    """Whether to include a learnable additive bias vector."""
    var weight: Optional[Symbol]
    """Cached weight parameter symbol of shape `(d_in, d_out)`."""
    var bias_sym: Optional[Symbol]
    """Cached bias parameter symbol of shape `(d_out,)` when `bias=True`."""

    def __init__(
        out self,
        in_features: Int,
        out_features: Int,
        bias: Bool = True,
    ):
        """Construct a Linear module with explicit input and output widths.

        Args:
            in_features: Size of each input sample (`d_in`).
            out_features: Size of each output sample (`d_out`).
            bias: If `False`, omits the additive bias parameter.
        """
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = None
        self.bias_sym = None

    def __init__(
        out self,
        out_features: Int,
        bias: Bool = True,
    ):
        """Construct a Linear module inferring `in_features` on first call.

        Args:
            out_features: Size of each output sample (`d_out`).
            bias: If `False`, omits the additive bias parameter.
        """
        self.in_features = None
        self.out_features = out_features
        self.bias = bias
        self.weight = None
        self.bias_sym = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var actual_in = x.shape[x.shape.rank() - 1]
        if self.in_features and actual_in != self.in_features.value():
            abort("Linear: input trailing dimension does not match in_features")

        if not self.weight:
            var bound = Float64(q_sqrt(Scalar[dtype](actual_in)))
            self.weight = g.param(
                TensorShape(actual_in, self.out_features),
                init=Param("random_uniform", -bound, bound),
                dtype=x.dtype,
            )
            if self.bias:
                self.bias_sym = g.param(
                    TensorShape(self.out_features),
                    init=Param("random_uniform", -bound, bound),
                    weight_decay=False,
                    dtype=x.dtype,
                )
        else:
            var w = self.weight.value()
            if actual_in != w.shape[0] or x.dtype != w.dtype:
                abort(
                    "Linear: reused module input shape or dtype does not match"
                    " cached weight"
                )

        var res = g.op(OP.DOT, x, self.weight.value())
        if self.bias_sym:
            return g.op(OP.ADD, res, self.bias_sym.value())
        return res
