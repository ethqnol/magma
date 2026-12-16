# Magma Roadmap

This document outlines the technical direction, upcoming milestones, and
concrete contribution tracks for **Magma**. Every item lists expected scope,
key files, dependencies, and acceptance criteria so contributors can pick up
self-contained PRs with minimal ambiguity.

---

## Design North Star

1. **Pure Mojo core:** `magma/autograd/` and `magma/nn/` depend only on the
   Mojo standard library and `max.algorithm.parallelize` — zero Python runtime
   dependency.
2. **Compile-time static computation graphs:** Shapes, parameter bindings,
   memory plans, and graph optimizations resolve at `comptime` and unroll
   inside `Model[graph]`.
3. **PyTorch-level numerical rigor:** Every operator, layer, optimizer, and
   serialization path is verified against closed-form expectations
   (`tests/mojo/`) and PyTorch/NumPy reference outputs (`tests/python/`).
4. **Explicit Python interop boundary:** Python utilities (`numpy`, `torch`,
   `onnx`, `matplotlib`) remain isolated in `magma/utils/` helpers and
   `tests/python/`.

---

## Shipped — `v0.1.0`

- Full Mojo 1.2.0 migration, ownership/lifetime safety, and `O(1)` `Collection`
  symbol lookup with zero-allocation in-place backward accumulation.
- Multi-dtype execution (`float32`, `float64`, `float16`, `bfloat16`) and
  integral/boolean tensors (`int32`, `int64`, `bool`) with `accum_dtype`
  precision promotion.
- PyTorch-style `Module` trait & `magma.nn.functional`: `Linear`, `Conv2d`,
  `MaxPool2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `RoPE`, causal
  GQA `MultiHeadAttention`, `Dropout` (`train()`/`eval()`), activations
  (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax`, `GELU`,
  `SiLU`), and losses (`MSELoss`, 2D/3D `CrossEntropyLoss`).
- Optimizers & schedulers: `Adam`, `AdamW` (per-symbol `weight_decay`), `SGD`,
  `clip_grad_norm`, `LinearLR`, `CosineAnnealingLR`, `WarmupCosineLR`.
- Runnable examples (`housing`, `sin_estimate`, `mnist`, `mnist_load_model`,
  `tiny_gpt`), parallel test runner (`scripts/run_tests.mojo`), GitHub Actions
  CI, and Docusaurus API docs (`https://magma.strata-ml.dev`).

---

## `v0.2.0` — Checkpointing, Real Models, Graph Optimizations, & Benchmarks

### Track 1: Native `safetensors` Checkpointing (Pure Mojo)
- **Scope:** `Medium` | **Dependencies:** None
- **Goal:** Save and load model weights in the standard `.safetensors` binary
  format without any Python dependency, enabling pure-Mojo training checkpoints
  and loading pretrained HuggingFace weights.
- **Concrete deliverables:**
  - `magma/utils/safetensors.mojo` (pure Mojo):
    - Little-endian 8-byte header length + minimal JSON header parser/serializer
      supporting `F32`, `F64`, `F16`, `BF16`, `I32`, `I64`, `BOOL`.
    - Bounds & offset validation (monotonic non-overlapping slices, exact file
      size check, shape/dtype verification).
    - `save_safetensors(path, tensors_by_name)` and
      `load_safetensors(path) -> Dict[String, ...]` (or typed loader API).
  - Named parameter export/import helpers on `Graph` / `Model[g]` (e.g.,
    `Model.save_weights(path)` / `Model.load_weights(path)`).
  - Pure-Mojo round-trip tests (`tests/mojo/test_safetensors.mojo`) covering
    multi-dtype tensors, malformed header rejection, and shape mismatch errors.
  - Python parity test (`tests/python/test_safetensors_torch.mojo`) verifying
    bi-directional compatibility with HuggingFace `safetensors` / PyTorch.

### Track 2: Pretrained GPT-2 Inference Demo
- **Scope:** `Medium` | **Dependencies:** Track 1 (`safetensors`)
- **Goal:** Load official pretrained HuggingFace `gpt2` weights directly from
  `model.safetensors` and generate text in pure Mojo.
- **Concrete deliverables:**
  - `examples/gpt2.mojo`: GPT-2 `Module` (`Embedding` + `LayerNorm` + causal
    `MultiHeadAttention` + `GELU` MLP + tied LM head), weight mapping from
    HuggingFace key names, and greedy / temperature + top-k sampling.
  - Minimal pure-Mojo BPE tokenizer utility (or `examples/` helper reading
    `vocab.json` + `merges.txt`).
  - Numerical parity test verifying next-token logits match PyTorch
    `transformers` `GPT2LMHeadModel` within `float32` tolerance.

### Track 3: Compile-Time Graph Optimization Passes (`Graph.compile()`)
- **Scope:** `Large / RFC` | **Dependencies:** None (split into 3 PRs)
- **Goal:** Turn `Graph.compile()` into a real compile-time optimization
  pipeline that reduces memory footprint and runtime overhead without changing
  numerical results.
- **Sub-tracks (recommended 1 PR each):**
  1. **Dead-Node Elimination (DNE)** (`Medium`):
     - Backward reachability pass from `g.outputs` and `g.loss_out` at
       `comptime`, pruning unreachable nodes and unused intermediates.
     - Verify identical outputs/gradients and reduced `len(g.nodes)` in
       `tests/mojo/test_graph_passes.mojo`.
  2. **Static Activation Buffer Liveness & Reuse** (`Large`):
     - Compute `(birth_node, last_use_node)` intervals for every intermediate
       symbol across both forward and backward passes (preserving tensors
       needed by backward kernels).
     - Assign non-overlapping intermediates with matching `(shape, dtype)` to
       shared slots in `Model[g]`, cutting peak activation memory.
  3. **Operator Fusion Passes** (`Large`):
     - Pattern-match and fuse common subgraphs at `comptime`:
       - `DOT + ADD` (fused `Linear` GEMM + bias epilogue)
       - `ADD + RMSNORM` / `ADD + LAYERNORM` (fused residual + norm)
       - `MUL(scale) + ADD(mask) + SOFTMAX` (fused scaled-masked softmax)
     - Each fused op must pass PyTorch forward + backward parity tests and
       demonstrate a measurable speedup in Track 4 benchmarks.

### Track 4: Reproducible Microbenchmark Suite
- **Scope:** `Good First Issue` → `Medium` | **Dependencies:** None
- **Goal:** Establish objective, reproducible CPU performance baselines against
  PyTorch for kernels and end-to-end training loops.
- **Concrete deliverables:**
  - `benchmarks/` directory with matching Mojo and PyTorch scripts for:
    - GEMM (`DOT` across small/medium/transformer shapes)
    - `Conv2d` forward + backward
    - `RMSNorm` + `MultiHeadAttention` forward + backward
    - End-to-end training throughput (`housing`, `mnist`, `tiny_gpt`)
  - `pixi run bench` task outputting a clean Markdown table with warmup,
    median/p95 timings, and hardware/version metadata.

---

## `v0.3.0` — Layers, Inference Ergonomics, & Tooling

### Spatial & Loss Layers
- **`BatchNorm2d`** (`Medium`): Running mean/variance buffers, momentum,
  `train()`/`eval()` behavior, affine `gamma`/`beta` (`weight_decay=False`),
  and PyTorch parity tests.
- **Additional Vision & Utility Layers** (`Good First Issue` each):
  - `AvgPool2d`, `GroupNorm`, `ConvTranspose2d`
  - Loss functions: `HuberLoss`, `BCEWithLogitsLoss`, `L1Loss`
  - Activations: `Mish`, `Hardswish`, `ELU`

### Autoregressive Decoding (KV-Cache)
- **Scope:** `Large / RFC`
- Static KV-cache buffer support in `MultiHeadAttention` + `RoPE(offset=...)`
  for fast single-token decode steps in `TinyGPT` and `GPT-2`.

### Documentation & Interop
- **Docstring Coverage** (`Good First Issue`): Complete Google-style docstrings
  (`Parameters`, `Args`, `Returns`, `Raises`, and LaTeX math) across remaining
  `magma/autograd/` and `magma/utils/` modules so `pixi run docs-build` renders
  100% rich API pages.
- **Expanded ONNX Import/Export** (`Medium`): Add `LayerNorm`, `RMSNorm`,
  `GELU`, `SiLU`, `Embedding`, and `MultiHeadAttention` support to
  `magma/utils/onnx_utils.mojo`.
- **Ecosystem Guides** (`Good First Issue`): End-to-end tutorials combining
  **Molars** (`polars-mojo`) → **Magma**, plus cross-links with **Strata**.

---

## `v0.4.0+` — GPU Backend & Mixed-Precision Training

### GPU Kernel Backend
- **Scope:** `Large / RFC` (multi-PR milestone)
- **Deliverables:**
  - `Device` abstraction (`CPU`, `GPU`) and device-allocated `Tensor` storage
    with explicit host ↔ device transfer helpers.
  - First GPU vertical slice using Mojo GPU primitives:
    1. Elementwise unary/binary ops & reductions (`SUM`, `MAX`, `MEAN`)
    2. Tiled GEMM (`DOT`)
    3. `RMSNorm`, `LayerNorm`, `Softmax`, `CrossEntropyLoss`
    4. Fused FlashAttention-style `scaled_dot_product_attention`
  - CPU ↔ GPU numerical parity test suite.

### Mixed-Precision Training (AMP) & Autotuning
- `bf16` / `fp16` forward/backward graphs with `float32` master weights and
  dynamic loss scaling (`GradScaler`).
- Compile-time autotuning hooks for GEMM / `Conv2d` tile sizes per target CPU
  and GPU architecture.

---

## How to Pick Up a Roadmap Item

1. Check open [GitHub Issues](https://github.com/ethqnol/magma/issues) and PRs
   to make sure nobody is already working on the item.
2. For `Good First Issue` / `Medium` tasks, comment on the issue (or open a
   short issue) describing your plan. For `Large / RFC` items, open a design
   issue first so we can align on APIs and compile-time constraints.
3. Follow [`CONTRIBUTING.md`](./CONTRIBUTING.md) and [`AGENTS.md`](./AGENTS.md)
   for coding standards, formatting (`pixi run format`), testing (`pixi run
   check`), and Conventional Commits.
