<div align="center">
  <h1>Magma</h1>
  <p>
    <strong>A deep learning framework from scratch in pure Mojo 🔥</strong>
  </p>
</div>

## About The Project

Magma is a standalone deep learning framework built in modern Mojo (`>=1.0,<2`), evolved from the [Basalt](https://github.com/Basalt-Org/Basalt) project.

Built on top of MLIR technology, Mojo combines Python-like ergonomics with systems-level performance. Magma constructs neural networks as static computation graphs (`Graph`) evaluated at compile time (`comptime`) and unrolled inside `Model[graph]`, allowing forward and backward passes to run as SIMD-vectorized, multi-threaded pure Mojo kernels with zero Python runtime overhead.

**Design principles:**

- **Pure Mojo core**: `magma/autograd/` and `magma/nn/` depend only on the Mojo standard library and `max.algorithm.parallelize`.
- **Compile-time static graphs**: Layer shapes, parameter bindings, and execution order are resolved at compile time and unrolled during execution.
- **Explicit Python interop boundary**: Optional utilities for NumPy/PyTorch tensor conversion, ONNX import/export, and Graphviz visualization live strictly in isolated helper modules (`magma/utils/`) and parity tests (`tests/python/`).

---

## Current Capabilities

- **Autograd & Operators**:
  - Element-wise & linear algebra: `ADD`, `SUB`, `MUL`, `DIV`, `EXP`, `LOG`, `POW`, `FMA`, `CLIP`, `DOT` (generalized N-D batched matmul with broadcasting and tiled SIMD GEMM), `CAST`
  - Reductions: `SUM`, `MEAN`, `MAX` (full-tensor and axis reductions)
  - Shape & dynamic tensor ops: `RESHAPE`, `FLATTEN`, `TRANSPOSE`, `SQUEEZE`, `UNSQUEEZE`, `SLICE`, `CONCAT`, `SPLIT`
  - Spatial, sequence, & normalization ops: `CONV2D`, `CONVTRANSPOSE2D`, `MAXPOOL2D`, `AVGPOOL2D` (stride, padding, and dilation), `EMBEDDING`, `CROSS_ENTROPY_IDX`, `L1_LOSS`, `HUBER_LOSS`, `BCE_WITH_LOGITS`, `LAYERNORM`, `RMSNORM`, `GROUPNORM`, `BATCHNORM2D`, `ELU`, `MISH`, `HARDSWISH`
- **Multi-DType & Integer Index Support**:
  - Floating-point compute across `float32`, `float64`, `float16`, and `bfloat16` with higher-precision accumulation where needed (`accum_dtype`) and mixed-precision graphs via `g.cast(...)` / `OP.CAST`
  - Integer & boolean index/input tensors (`int32`, `int64`, `bool`) backed by `TensorInput`, origin-tracked `TensorView` (`ImmTensorView`, `MutTensorView`), heterogeneous 64-byte aligned `Collection` storage, and heterogeneous variadic `Model.forward` / `Model.inference` / `Model.run`
- **Neural Network API (`magma.nn`)**:
  - Layers: `Linear` (2D and N-D sequence support, optional bias), `Conv2d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm2d`, `SwiGLU`
  - Activations: `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU` (exact & `tanh`), `ELU`, `Mish`, `Hardswish`, `Softmax`, `LogSoftmax`
  - Losses: `MSELoss`, `L1Loss`, `HuberLoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss` (one-hot and 2D/3D integer-target logits)
  - Optimizers: `Adam` (`magma.nn.optim`) with mixed-precision moment accumulation
  - Tensor container (`Tensor[dtype]`, `TensorView`, `TensorShape`), weight initializers (`rand_uniform`, `rand_normal`), `Dataset` / `DataLoader`
- **Interop & Tooling (`magma.utils`)**:
  - ONNX model weight loading and export (`onnx_utils.mojo`)
  - Computation graph rendering (`graph_render.py`)
  - NumPy / PyTorch tensor creation utilities (`tensor_creation_utils.mojo`)

---

## Example

```mojo
from std.math import sin
from std.random import rand

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Symbol, Tensor, TensorShape, dtype
from magma.nn import Module, optim


struct SimpleNN(Copyable, Module, Movable):
    var fc1: nn.Linear
    var fc2: nn.Linear
    var fc3: nn.Linear

    def __init__(out self, n_inputs: Int, n_outputs: Int):
        self.fc1 = nn.Linear(n_inputs, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, n_outputs)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = F.relu(g, self.fc1(g, x))
        h = F.relu(g, self.fc2(g, h))
        return self.fc3(g, h)


def create_simple_nn(batch_size: Int, n_inputs: Int, n_outputs: Int) -> Graph:
    var g = Graph()

    var x = g.input(TensorShape(batch_size, n_inputs))
    var y_true = g.input(TensorShape(batch_size, n_outputs))

    var net = SimpleNN(n_inputs, n_outputs)
    var y_pred = net(g, x)
    g.out(y_pred)

    var loss = F.mse_loss(g, y_pred, y_true)
    g.loss(loss)

    g.compile()
    return g^


def main() raises:
    comptime batch_size = 32
    comptime graph = create_simple_nn(batch_size, n_inputs=1, n_outputs=1)

    var model = nn.Model[graph]()
    var optimizer = optim.Adam[graph](model.parameters, lr=0.01)

    var x_data = Tensor[dtype](batch_size, 1)
    var y_data = Tensor[dtype](batch_size, 1)

    for _ in range(2000):
        rand(x_data.data(), x_data.num_elements())
        for j in range(batch_size):
            x_data[j] = x_data[j] * 2 - 1
            y_data[j] = sin(x_data[j])

        var loss = model.forward(x_data, y_data)[0]
        optimizer.zero_grad()
        model.backward()
        optimizer.step()
```

---

## Quick Start

Install dependencies with [Pixi](https://pixi.sh) (supports `linux-64` and Apple Silicon `osx-arm64`):

```bash
pixi install
```

Run the examples:

```bash
pixi run example-housing     # Linear regression on Boston Housing
pixi run example-sin         # MLP sine function approximation
pixi run example-mnist       # CNN training on MNIST subset
pixi run example-mnist-load  # ONNX weight load, inference, and export
pixi run example-transformer # Pure-Mojo TinyGPT (RMSNorm + RoPE + GQA + SwiGLU)
```

Compare with the PyTorch reference scripts:

```bash
pixi run python examples/housing.py
pixi run python examples/sin_estimate.py
pixi run python examples/mnist.py
```

Format and run the test suite (runs suites in parallel via `scripts/run_tests.mojo`):

```bash
pixi run format              # Auto-format Mojo and Python files (80-char line length)
pixi run format-check        # Verify Mojo & Python formatting with diffs (CI check)
pixi run install-hooks       # Enable local Git pre-commit formatting hook
pixi run test                # Run full test suite in parallel (Mojo + Python parity)
pixi run test-mojo           # Pure-Mojo unit tests
pixi run test-python         # PyTorch / NumPy parity tests
pixi run check               # Run format-check + full test suite
pixi run bench               # Run Mojo vs. PyTorch CPU microbenchmarks
pixi run bench-blas          # Run microbenchmarks with opt-in CBLAS (-D MAGMA_BLAS=1)

# Optional worker concurrency flags:
mojo run scripts/run_tests.mojo -j 4
mojo run scripts/run_tests.mojo --single-threaded
```

---

## Project Layout

```text
magma/
├── __init__.mojo            # Package entry point (dtype, nelts, core exports)
├── autograd/
│   ├── graph.mojo           # Static Graph builder, inputs, params, compile()
│   ├── node.mojo            # Computation graph Node representation
│   ├── symbol.mojo          # Typed tensor Symbol metadata
│   ├── attributes.mojo      # Compile-time operator attributes
│   ├── params.mojo          # Parameter initializer specs (Param)
│   └── ops/                 # Forward/backward kernels (basics, matmul, conv, pool, mlops, dynamics, embedding, loss_ops, norm, dropout, attention_ops)
├── nn/
│   ├── tensor.mojo          # N-dimensional Tensor[dtype], TensorView, TensorInput, and TensorShape
│   ├── model.mojo           # Compile-time Model[graph] execution & backprop engine
│   ├── optim.mojo           # Optimizers (Adam, AdamW, SGD) and clip_grad_norm
│   ├── schedulers.mojo      # Learning rate schedulers (LinearLR, CosineAnnealingLR, WarmupCosineLR)
│   ├── activations.mojo     # Activation modules
│   ├── loss.mojo            # Loss modules (MSELoss, CrossEntropyLoss)
│   ├── initializers.mojo    # Weight initialization helpers
│   └── layers/              # High-level layers (Linear, Conv2d, MaxPool2d, Embedding, LayerNorm, RMSNorm, SwiGLU, Dropout, RoPE, MultiHeadAttention)
└── utils/                   # Collection, tensorutils, datasets, dataloader, ONNX, Python interop
examples/                    # Runnable Mojo training/inference demos & PyTorch equivalents
scripts/
├── gen_docs.py              # Auto-generate Docusaurus API reference from mojo doc
└── run_tests.mojo           # Parallel test runner (--suite, -j, --single-threaded)
docs/                        # Docusaurus documentation site (with KaTeX math)
tests/
├── mojo/                    # Pure-Mojo operator, autograd, and utility test suites
└── python/                  # Numerical parity tests against PyTorch & NumPy
```

---

## Roadmap

For detailed milestones (`v0.2.0`–`v0.4.0+`), file-level deliverables, scope tags, and acceptance criteria for contributors, see **[`ROADMAP.md`](./ROADMAP.md)**.

### Core Engine & Performance
- [x] Full Mojo 1.x syntax, ownership, and standard library migration
- [x] $O(1)$ `Collection` symbol index lookup (`index_map`)
- [x] Zero-allocation in-place gradient accumulation across unary, binary, ternary, dynamic, conv, pool, and matmul backward passes
- [x] Generalized N-dimensional batched `DOT` with batch-prefix broadcasting
- [x] Multi-dtype support (`float16`, `bfloat16`, `float64`) and integer index tensors (`int32`, `int64`, `bool`)
- [x] Compile-time graph optimization passes (dead-node elimination, op fusion, and static buffer liveness reuse)
- [x] Opt-in compile-time CBLAS GEMM backend (`-D MAGMA_BLAS=1`) with pure-Mojo default
- [ ] GPU kernel backend alongside CPU SIMD kernels

### Layers & Architectures
- [x] `Linear`, `Conv2d`, and `MaxPool2d`
- [x] `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax`
- [x] `Embedding` layer and 2D/3D integer-target `CrossEntropyLoss`
- [x] Normalization layers: `LayerNorm`, `RMSNorm`
- [x] Spatial normalization: `BatchNorm2d`
- [x] Modern activations & gated MLPs: `GELU`, `SiLU`, `SwiGLU`
- [x] Regularization & mode control: `Dropout` and `Model.train()` / `Model.eval()`
- [x] Sequence & attention building blocks: causal `MultiHeadAttention` (with GQA), rotary embeddings (`RoPE`), `F.scaled_dot_product_attention`
- [x] End-to-end pure-Mojo Transformer language model training and inference example (`examples/tiny_gpt.mojo`)

### Optimization & Training
- [x] `Optimizer` trait and SIMD-vectorized `Adam` with hoisted `Float64` bias correction
- [x] Per-parameter `weight_decay` flag on `Symbol` and `Graph.param`
- [x] `AdamW` (decoupled weight decay using `Symbol.weight_decay`) and `SGD` with momentum
- [x] Learning rate schedulers (cosine annealing, linear warmup) and global gradient norm clipping
- [x] Native checkpoint serialization (`safetensors` / binary weight snapshots) without Python dependencies

### Ecosystem & Tooling
- [x] Cross-platform Pixi workspace (`linux-64`, `osx-arm64`) and GitHub Actions CI
- [x] Pure-Mojo unit test suite and automated PyTorch/NumPy numerical parity tests
- [x] Parallel test runner (`scripts/run_tests.mojo`) with configurable worker concurrency (`-j` / `--single-threaded`) and aggregated suite summaries
- [ ] Comprehensive Google-style docstrings across all public structs, traits, functions, and methods (`Parameters`, `Args`, `Returns`, `Raises`, `Examples`, and LaTeX math)
- [x] Auto-generated API reference documentation site built from source docstrings (Docusaurus + `mojo doc` + KaTeX)
- [ ] Expanded ONNX import/export operator coverage for normalization and attention graphs
- [x] Reproducible microbenchmark suite for GEMM, Conv2D, and end-to-end training throughput

---

## Contributing

See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for contributor setup, formatting rules (`pixi run format`, `.githooks/pre-commit`), and PR checklists, [`ROADMAP.md`](./ROADMAP.md) for open milestones, and [`AGENTS.md`](./AGENTS.md) for Mojo 1.x coding standards and architecture conventions.

---

## License

Distributed under the Apache 2.0 License with LLVM Exceptions. See [LICENSE](./LICENSE) and the LLVM [License](https://llvm.org/LICENSE.txt) for more information.

## Acknowledgements

* Built with [Mojo](https://github.com/modular/modular) created by [Modular](https://github.com/modular)
* Originally forked/evolved from [Basalt](https://github.com/Basalt-Org/Basalt)
