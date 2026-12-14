from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.params import Param

from ..module import Module


struct Embedding(Copyable, Module, Movable):
    """Lookup table module mapping integer indices to dense vectors.

    Caches its `weight` symbol so repeated calls or tied LM heads share
    the same embedding table.
    """

    var num_embeddings: Int
    var embedding_dim: Int
    var weight_dtype: Optional[DType]
    var weight: Optional[Symbol]

    def __init__(
        out self,
        num_embeddings: Int,
        embedding_dim: Int,
        weight_dtype: Optional[DType] = None,
    ):
        """Construct an Embedding module."""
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
