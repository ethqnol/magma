---
sidebar_position: 3
title: Multi-DType & Mixed Precision
---

# Multi-DType & Mixed Precision

Magma supports heterogeneous element types within the same computation graph:

- **Floating-point**: `DType.float32` (default), `DType.float64`, `DType.bfloat16`, `DType.float16`
- **Integral & boolean**: `DType.int32`, `DType.int64`, `DType.bool`

## High-Precision Accumulation (`accum_dtype`)

Low-precision floating-point types (`float16`, `bfloat16`) automatically accumulate reductions, normalizations (`LayerNorm`, `RMSNorm`), activations (`SiLU`, `GELU`), `RoPE`, cross-entropy, and optimizer moments (`Adam`, `AdamW`, `SGD`) in `accum_dtype[dt]()` (`float32` for `< 32-bit` floats, `dt` otherwise) before casting back to `dt`.

## Mixed-Precision Graphs with `g.cast`

Pass `default_dtype` to `Graph(default_dtype=...)` or specify per-symbol `dtype=...`, and insert explicit casts with `g.cast(sym, target_dtype)`:

```mojo
def create_mixed_graph() -> Graph:
    var g = Graph(default_dtype=DType.bfloat16)
    var tokens = g.input(TensorShape(4, 16), dtype=DType.int32)
    var targets = g.input(TensorShape(4, 16), dtype=DType.int32)

    var emb = nn.Embedding(num_embeddings=1024, embedding_dim=64)
    var head = nn.Linear(64, 1024, bias=False)

    var h = emb(g, tokens)                       # bfloat16
    var logits_f32 = g.cast(head(g, h), DType.float32)
    g.out(logits_f32)
    g.loss(F.cross_entropy(g, logits_f32, targets))
    return g^
```

Because `logits_f32` and the loss are `float32`, instantiate `nn.Model[graph]()` (or `nn.Model[graph, DType.float64]()` when the loss dtype is `float64`) and pass heterogeneous inputs directly to `model.forward(tokens_i32, targets_i32)`.

## Zero-Copy Views (`TensorView` & `TensorInput`)

- `tensor.view()` / `tensor.mut_view()` create origin-tracked `ImmTensorView` / `MutTensorView` handles without copying data.
- `model.tensor[dt](sym)` and `model.grad[dt](sym)` return zero-copy `ImmTensorView` borrows into `model.parameters`.
- Call `.to_tensor()` on a view whenever you need an owned `Tensor[dt]` copy, or `.cast[target_dt]()` to convert elementwise.
