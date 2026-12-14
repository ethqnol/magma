---
sidebar_position: 5
title: Pure-Mojo Transformer Tutorial
---

# Building a Pure-Mojo Transformer

This guide walks through a modern Pre-Norm causal Transformer (Llama/GPT architecture) built entirely in pure Mojo using Magma's `Module` API.

## 1. Pre-Norm Transformer Block

Combine `RMSNorm`, causal Grouped Query Attention (`MultiHeadAttention` with `RoPE` and `Dropout`), and `SwiGLU`:

```mojo
import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol
from magma.nn import Module


struct TransformerBlock(Copyable, Module, Movable):
    var norm1: nn.RMSNorm
    var attn: nn.MultiHeadAttention
    var norm2: nn.RMSNorm
    var ffn: nn.SwiGLU

    def __init__(
        out self,
        d_model: Int,
        n_heads: Int,
        n_kv_heads: Int,
        hidden_dim: Int,
        dropout_p: Float64 = 0.05,
    ):
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            num_kv_heads=n_kv_heads,
            bias=False,
            is_causal=True,
            use_rope=True,
            dropout_p=dropout_p,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.SwiGLU(d_model, hidden_dim=hidden_dim, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.norm1(g, x)))
        return g.op(OP.ADD, h, self.ffn(g, self.norm2(g, h)))
```

## 2. Stacking Blocks into `TinyGPT`

```mojo
struct TinyGPT(Copyable, Module, Movable):
    var tok_emb: nn.Embedding
    var block0: TransformerBlock
    var block1: TransformerBlock
    var final_norm: nn.RMSNorm
    var lm_head: nn.Linear

    def __init__(
        out self,
        vocab_size: Int,
        d_model: Int,
        n_heads: Int,
        n_kv_heads: Int,
        hidden_dim: Int,
    ):
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.block0 = TransformerBlock(d_model, n_heads, n_kv_heads, hidden_dim)
        self.block1 = TransformerBlock(d_model, n_heads, n_kv_heads, hidden_dim)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = self.tok_emb(g, x)
        h = self.block0(g, h)
        h = self.block1(g, h)
        h = self.final_norm(g, h)
        return self.lm_head(g, h)
```

## 3. Graph Compilation & Training

Pass `DType.int32` token indices and targets directly into `TinyGPT` and 3D `F.cross_entropy`:

```mojo
def build_lm_graph() -> Graph:
    var g = Graph()
    var tokens = g.input(TensorShape(4, 16), dtype=DType.int32)
    var targets = g.input(TensorShape(4, 16), dtype=DType.int32)

    var gpt = TinyGPT(
        vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2, hidden_dim=64
    )
    var logits = gpt(g, tokens)
    g.out(logits)
    g.loss(F.cross_entropy(g, logits, targets))
    return g^
```

Run the complete self-contained training and autoregressive generation example with:

```bash
pixi run example-transformer
```
