from std.os import abort

from magma import Graph, OP, Symbol, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector

from .. import functional as F
from ..module import Module
from .linear import Linear


struct RoPE(Copyable, Module, Movable):
    """Rotary Position Embedding module (half-split / Llama convention)."""

    var base: Float64
    var offset: Int

    def __init__(out self, base: Float64 = 10000.0, offset: Int = 0):
        """Construct a RoPE module."""
        self.base = base
        self.offset = offset

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return F.rope(g, x, base=self.base, offset=self.offset)


def _repeat_kv(mut g: Graph, x: Symbol, n_rep: Int) -> Symbol:
    """Repeat KV heads along dim 1 for Grouped Query Attention (GQA)."""
    if n_rep == 1:
        return x
    var b = x.shape[0]
    var h_kv = x.shape[1]
    var t = x.shape[2]
    var d = x.shape[3]
    var expanded = g.op(
        OP.RESHAPE,
        x,
        attributes=AttributeVector(
            Attribute("shape", TensorShape(b, h_kv, 1, t, d))
        ),
    )
    var acc = expanded
    for _ in range(1, n_rep):
        acc = g.concat(acc, expanded, dim=2)
    return g.op(
        OP.RESHAPE,
        acc,
        attributes=AttributeVector(
            Attribute("shape", TensorShape(b, h_kv * n_rep, t, d))
        ),
    )


struct MultiHeadAttention(Copyable, Module, Movable):
    """Multi-head self-attention with optional GQA, RoPE, and causal mask."""

    var embed_dim: Int
    var num_heads: Int
    var num_kv_heads: Int
    var head_dim: Int
    var is_causal: Bool
    var use_rope: Bool
    var dropout_p: Float64

    var q_proj: Linear
    var k_proj: Linear
    var v_proj: Linear
    var out_proj: Linear
    var rope: RoPE

    def __init__(
        out self,
        embed_dim: Int,
        num_heads: Int,
        num_kv_heads: Optional[Int] = None,
        bias: Bool = False,
        is_causal: Bool = True,
        use_rope: Bool = False,
        rope_base: Float64 = 10000.0,
        dropout_p: Float64 = 0.0,
    ):
        """Construct a MultiHeadAttention (or GQA) module."""
        if num_heads <= 0 or embed_dim <= 0 or embed_dim % num_heads != 0:
            abort(
                "MultiHeadAttention: embed_dim must be positive and divisible"
                " by num_heads"
            )
        var kv_heads = num_kv_heads.or_else(num_heads)
        if kv_heads <= 0 or num_heads % kv_heads != 0:
            abort(
                "MultiHeadAttention: num_heads must be divisible by"
                " num_kv_heads"
            )
        var head_dim = embed_dim // num_heads
        if use_rope and head_dim % 2 != 0:
            abort("MultiHeadAttention: RoPE requires even head_dim")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = kv_heads
        self.head_dim = head_dim
        self.is_causal = is_causal
        self.use_rope = use_rope
        self.dropout_p = dropout_p

        self.q_proj = Linear(embed_dim, num_heads * head_dim, bias=bias)
        self.k_proj = Linear(embed_dim, kv_heads * head_dim, bias=bias)
        self.v_proj = Linear(embed_dim, kv_heads * head_dim, bias=bias)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.rope = RoPE(base=rope_base)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        if x.shape.rank() != 3:
            abort("MultiHeadAttention: expected 3D input of shape (B, T, D)")
        var b = x.shape[0]
        var t = x.shape[1]

        var q = self.q_proj(g, x)
        var k = self.k_proj(g, x)
        var v = self.v_proj(g, x)

        # Reshape (B, T, H * Dh) -> (B, T, H, Dh) -> (B, H, T, Dh).
        var perm = AttributeVector(Attribute("axes", TensorShape(0, 2, 1, 3)))
        q = g.op(
            OP.TRANSPOSE,
            g.op(
                OP.RESHAPE,
                q,
                attributes=AttributeVector(
                    Attribute(
                        "shape",
                        TensorShape(b, t, self.num_heads, self.head_dim),
                    )
                ),
            ),
            attributes=perm,
        )
        k = g.op(
            OP.TRANSPOSE,
            g.op(
                OP.RESHAPE,
                k,
                attributes=AttributeVector(
                    Attribute(
                        "shape",
                        TensorShape(b, t, self.num_kv_heads, self.head_dim),
                    )
                ),
            ),
            attributes=perm,
        )
        v = g.op(
            OP.TRANSPOSE,
            g.op(
                OP.RESHAPE,
                v,
                attributes=AttributeVector(
                    Attribute(
                        "shape",
                        TensorShape(b, t, self.num_kv_heads, self.head_dim),
                    )
                ),
            ),
            attributes=perm,
        )

        if self.use_rope:
            q = self.rope(g, q)
            k = self.rope(g, k)

        var n_rep = self.num_heads // self.num_kv_heads
        k = _repeat_kv(g, k, n_rep)
        v = _repeat_kv(g, v, n_rep)

        var ctx = F.scaled_dot_product_attention(
            g,
            q,
            k,
            v,
            is_causal=self.is_causal,
            dropout_p=self.dropout_p,
        )

        # Merge heads: (B, H, T, Dh) -> (B, T, H, Dh) -> (B, T, D).
        var merged = g.op(
            OP.RESHAPE,
            g.op(OP.TRANSPOSE, ctx, attributes=perm),
            attributes=AttributeVector(
                Attribute("shape", TensorShape(b, t, self.embed_dim))
            ),
        )
        return self.out_proj(g, merged)
