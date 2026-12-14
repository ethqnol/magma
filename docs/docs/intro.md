---
sidebar_position: 1
slug: /
title: Introduction
---

# Magma

**Magma** is a standalone deep learning framework written in pure **Mojo 1.x**, featuring static compile-time computation graphs (`Model[graph]`), zero-copy `TensorView` / `TensorInput` views, multi-dtype kernels (`float16`, `bfloat16`, `float32`, `float64`, `int32`, `int64`, `bool`), and SIMD-vectorized forward and backward passes.

## Highlights

- **Static Compile-Time Graphs**: Define models with `Graph` and unroll forward/backward execution at compile time in `Model[graph]`.
- **Zero-Allocation In-Place Autograd**: Gradients accumulate directly into pre-allocated `Collection` buffers with $O(1)$ symbol lookup.
- **Modern Neural Network Blocks**: `Linear` (optional bias), `Conv2d`, `MaxPool2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `GELU`, `SiLU`, `SwiGLU`, `Dropout`, `MSELoss`, and 2D/3D integer-target `CrossEntropyLoss`.
- **Optimizers & Schedulers**: `Adam`, `AdamW` (decoupled weight decay honoring `Symbol.weight_decay`), `SGD` (momentum, dampening, Nesterov), `clip_grad_norm`, `LinearLR`, `CosineAnnealingLR`, and `WarmupCosineLR`.
- **PyTorch / NumPy Parity**: Verified across pure-Mojo unit tests and automated PyTorch numerical parity suites.

## Explore

- [Getting Started](./getting-started.md) — Install with Pixi and train your first Magma model.
- [API Reference](./api/magma/index.md) — Auto-generated directly from Mojo source docstrings via `mojo doc`.
