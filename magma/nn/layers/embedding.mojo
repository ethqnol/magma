from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.params import Param

from ..module import Module


struct Embedding(Copyable, Module, Movable):
    """Lookup table module mapping integer indices to dense embedding vectors.

    Given an integral index tensor $I$ (`int32` or `int64`) of shape $(*)$ and
    table $W \\in \\mathbb{R}^{V \\times D}$:

    $$
    y_{\\dots, d} = W_{I_{\\dots},\\, d}
    $$

    Backward scatters and accumulates upstream gradients into the indexed rows:

    $$
    \\frac{\\partial L}{\\partial W_k} \\mathrel{+}= \\sum_{\\{p : I_p = k\\}} \\frac{\\partial L}{\\partial y_p}
    $$

    Caches `weight` on first call so repeated calls or tied output projections
    share the exact same embedding table.
    """

    var num_embeddings: Int
    """Vocabulary / table size `V` (number of rows)."""
    var embedding_dim: Int
    """Width `D` of each embedding vector."""
    var weight_dtype: Optional[DType]
    """Optional element dtype for the table (defaults to `g.default_dtype`)."""
    var weight: Optional[Symbol]
    """Cached embedding table symbol of shape `(V, D)`."""

    def __init__(
        out self,
        num_embeddings: Int,
        embedding_dim: Int,
        weight_dtype: Optional[DType] = None,
    ):
        """Construct an Embedding module.

        Args:
            num_embeddings: Size of the dictionary of embeddings (`V`).
            embedding_dim: Size of each embedding vector (`D`).
            weight_dtype: Optional dtype override for the weight table.
        """
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight_dtype = weight_dtype
        self.weight = None

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        if not self.weight:
            self.weight = g.param(
                TensorShape(self.num_embeddings, self.embedding_dim),
                init=Param("random_normal", 0.0, 1.0),
                dtype=self.weight_dtype.or_else(g.default_dtype),
            )
        return g.op(OP.EMBEDDING, self.weight.value(), x)
