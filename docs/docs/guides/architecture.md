---
sidebar_position: 1
title: Architecture & Static Graphs
---

# Architecture & Static Graphs

Magma separates **graph construction** (at `comptime`) from **numerical execution** (at runtime inside `Model[graph]`).

## Two-Stage Execution Model

1. **Compile-time graph construction (`Graph`)**
   You build a `Graph` inside a pure function evaluated at `comptime`. Every `g.input(...)`, `g.param(...)`, `Module` call, and `magma.nn.functional` op records typed `Symbol` metadata (static `TensorShape`, `DType`, `trainable`, and `weight_decay`) and appends a `Node` to `g.nodes`.
2. **Compile-time unrolling (`Model[graph]`)**
   When you instantiate `var model = nn.Model[graph]()`, Mojo specializes `Model` on the compile-time `Graph`:
   - All tensor and gradient buffers are **pre-allocated once** in 64-byte-aligned `Collection` storage with $O(1)$ symbol index lookup (`index_map`).
   - Forward (`_execute_nodes`) and reverse-mode backward (`backward`) loops are unrolled via `comptime for`, dispatching directly to SIMD-vectorized, multi-threaded pure-Mojo kernels with **zero dynamic dispatch** and **zero per-step heap allocations**.

## Compile-Time Graph Optimization (`g.compile()`)

Calling `g.compile()` (or `g.compile(CompileOptions(...))`) runs static optimization passes at `comptime` before `Model[graph]` is instantiated:

1. **Dead-Node Elimination (DNE):** Prunes unreachable nodes and unused intermediates from `g.outputs` and `g.loss_out`.
2. **Operator Fusion:** Fuses `DOT + ADD` (`DOT_ADD`), scaled-masked `SOFTMAX` (`FUSED_SOFTMAX`), and residual + norm (`ADD_RMSNORM`, `ADD_LAYERNORM`).
3. **Static Activation Buffer Reuse:** Computes liveness intervals across forward and backward passes and aliases non-overlapping same-shape, same-dtype intermediates in `Collection` to reduce peak memory.

## Execution Entrypoints

| Method | Runs up to | Return value | Use case |
| :--- | :--- | :--- | :--- |
| `model.forward(*inputs)` | Full graph (including `g.loss`) | `ImmTensorView` of loss | Training step |
| `model.forward_as[dt](*inputs)` | Full graph | `ImmTensorView[dt]` of loss | Mixed-precision loss dtype |
| `model.inference(*inputs)` | `n_inference_nodes` (stops at `g.out`) | `List[Tensor[default_dt]]` | Evaluation / prediction |
| `model.run(*inputs)` | `n_inference_nodes` (or full graph) | `None` (read via `model.tensor[dt](sym)`) | Heterogeneous multi-dtype outputs |
| `model.backward(*upper_grads)` | Reverse pass over all nodes | `None` (read via `model.grad[dt](sym)`) | Gradient accumulation (`+=`) |

## Pure Mojo Core vs. Python Interop

- **`magma/autograd/` and `magma/nn/`** are 100% pure Mojo (stdlib + `max.algorithm.parallelize`) with zero Python runtime dependency.
- **Python interop** (`numpy`, `torch`, `onnx`, `matplotlib`) is isolated to `magma/utils/tensor_creation_utils.mojo`, `magma/utils/onnx_utils.mojo`, `magma/utils/graph_render.py`, and `tests/python/`.
- **Optional CBLAS backend:** Default builds have zero external BLAS dependency; see [Getting Started](../getting-started.md#optional-cblas-backend--d-magma_blas1) for the opt-in `-D MAGMA_BLAS=1` flag and platform setup notes.
