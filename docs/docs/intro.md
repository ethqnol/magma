---
sidebar_position: 1
slug: /
title: Introduction
---

# Magma

**Magma** is a standalone deep learning framework written in pure **Mojo 1.x**, featuring static compile-time computation graphs (`Model[graph]`), zero-copy `TensorView` / `TensorInput` views, multi-dtype kernels (`float16`, `bfloat16`, `float32`, `float64`, `int32`, `int64`, `bool`), and SIMD-vectorized forward and backward passes.

## Highlights

- **Static Compile-Time Graphs**: Define models with `Graph` and unroll forward/backward execution at compile time in `Model[graph]`.
- **Compile-Time Graph Optimizations (`g.compile()`)**: Dead-node elimination (DNE), operator fusion (`DOT_ADD`, `FUSED_SOFTMAX`, `ADD_RMSNORM`, `ADD_LAYERNORM`), and static activation buffer reuse.
- **Zero-Allocation In-Place Autograd**: Gradients accumulate directly into pre-allocated `Collection` buffers with $O(1)$ symbol lookup.
- **Modern Neural Network Blocks**: `Module` trait + `magma.nn.functional` (`F`), `Linear`, `Conv2d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm2d`, `GELU`, `SiLU`, `ELU`, `Mish`, `Hardswish`, `SwiGLU`, `Dropout`, `RoPE`, causal GQA `MultiHeadAttention`, `MSELoss`, `L1Loss`, `HuberLoss`, `BCEWithLogitsLoss`, and 2D/3D integer-target `CrossEntropyLoss`.
- **Optimizers & Schedulers**: `Adam`, `AdamW` (decoupled weight decay honoring `Symbol.weight_decay`), `SGD` (momentum, dampening, Nesterov), `clip_grad_norm`, `LinearLR`, `CosineAnnealingLR`, and `WarmupCosineLR`.
- **Native `safetensors` & Pretrained GPT-2**: Pure-Mojo `.safetensors` checkpoint serialization/loading and pretrained HuggingFace GPT-2 inference.
- **Benchmarks & Opt-In CBLAS**: Reproducible Mojo vs. PyTorch CPU microbenchmarks (`pixi run bench`, `pixi run bench-blas`) with an optional compile-time `-D MAGMA_BLAS=1` CBLAS backend (pure Mojo by default).
- **PyTorch / NumPy Parity**: Verified across pure-Mojo unit tests and automated PyTorch numerical parity suites.

## Explore

- [Getting Started](./getting-started.md) — Install with Pixi and train your first Magma model.
- [Architecture & Static Graphs](./guides/architecture.md) — How compile-time `Graph` and `Model[graph]` work.
- [Building Models with `Module`](./guides/modules.md) — Composable modules, weight sharing, and `train()`/`eval()`.
- [Multi-DType & Mixed Precision](./guides/multi-dtype.md) — `bfloat16`/`float16`/`float64`, `g.cast`, and integer tensors.
- [Optimizers, Clipping & Schedulers](./guides/training.md) — `AdamW`, `SGD`, `clip_grad_norm`, and LR schedules.
- [Pure-Mojo Transformer Tutorial](./guides/transformer.md) — End-to-end Pre-Norm `RMSNorm` + `RoPE` + GQA + `SwiGLU` LM.
- [API Reference](./api/magma/index.md) — Auto-generated directly from Mojo source docstrings via `mojo doc`.
