from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.params import Param


def Embedding(
    mut g: Graph,
    indices: Symbol,
    num_embeddings: Int,
    embedding_dim: Int,
    weight_dtype: Optional[DType] = None,
) -> Symbol:
    """Lookup table layer mapping integer indices to dense vectors."""
    var weight = g.param(
        TensorShape(num_embeddings, embedding_dim),
        init=Param("random_normal", 0.0, 1.0),
        dtype=weight_dtype.or_else(g.default_dtype),
    )
    return g.op(OP.EMBEDDING, weight, indices)
