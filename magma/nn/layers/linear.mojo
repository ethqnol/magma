from std.os import abort

from magma import Graph, OP, Symbol, TensorShape, dtype
from magma.autograd.params import Param
from magma.utils import q_sqrt

from ..module import Module


struct Linear(Copyable, Module, Movable):
    """Fully connected linear projection module: $y = x W + b$.

    Supports arbitrary leading batch dimensions `(*, in_features)`, inherits
    `x.dtype`, and caches its parameter symbols so repeated calls share weights.
    """

    var in_features: Optional[Int]
    var out_features: Int
    var bias: Bool
    var weight: Optional[Symbol]
    var bias_sym: Optional[Symbol]

    def __init__(
        out self,
        in_features: Int,
        out_features: Int,
        bias: Bool = True,
    ):
        """Construct a Linear module with explicit input and output widths."""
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
        """Construct a Linear module inferring `in_features` on first call."""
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
