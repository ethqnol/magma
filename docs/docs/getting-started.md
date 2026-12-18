---
sidebar_position: 2
title: Getting Started
---

# Getting Started

## Installation

Install `magma-mojo` from the [Modular Community](https://prefix.dev/channels/modular-community/packages/magma-mojo) channel via [Pixi](https://pixi.sh) (`linux-64`, `linux-aarch64`, `osx-arm64`):

```bash
pixi workspace channel add --prepend https://prefix.dev/modular-community
pixi add magma-mojo
```

### Developing from Source

To run the examples, benchmarks, or test suite from a local checkout:

```bash
git clone https://github.com/ethqnol/magma.git
cd magma
pixi install
```

## Run Tests & Examples

```bash
pixi run test                # Full parallel test suite (Mojo + PyTorch parity)
pixi run test-mojo           # Pure-Mojo unit tests only
pixi run example-housing     # Linear regression demo
pixi run example-mnist       # MNIST CNN training demo
pixi run example-transformer # Pure-Mojo TinyGPT demo
pixi run example-gpt2        # Pretrained GPT-2 inference demo
pixi run bench               # Pure-Mojo vs. PyTorch CPU microbenchmarks
pixi run bench-blas          # Microbenchmarks with opt-in CBLAS (-D MAGMA_BLAS=1)
```

## Defining and Training a Model

```mojo
import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Symbol, Tensor, TensorShape
from magma.nn import Module, WarmupCosineLR, optim


struct MLP(Copyable, Module, Movable):
    var fc1: nn.Linear
    var norm: nn.RMSNorm
    var fc2: nn.Linear

    def __init__(out self):
        self.fc1 = nn.Linear(16, 32)
        self.norm = nn.RMSNorm(32)
        self.fc2 = nn.Linear(32, 4)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = F.gelu(g, self.norm(g, self.fc1(g, x)))
        return self.fc2(g, h)


def build_graph() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(32, 16))
    var target = g.input(TensorShape(32, 4))

    var net = MLP()
    var pred = net(g, x)
    g.out(pred)
    g.loss(F.mse_loss(g, pred, target))
    return g^


def main():
    comptime g = build_graph()
    var model = nn.Model[g]()
    var opt = optim.AdamW[g](model.parameters, lr=1e-3, weight_decay=0.01)
    var sched = WarmupCosineLR(base_lr=1e-3, warmup_steps=10, total_steps=100)

    model.train()
    var x = Tensor[DType.float32](32, 16)
    var y = Tensor[DType.float32](32, 4)
    var loss = model.forward(x, y)
    opt.zero_grad()
    model.backward()
    _ = optim.clip_grad_norm[g](model.parameters, max_norm=1.0)
    opt.step()
    _ = sched.step(opt)
    print("Loss:", loss[0])
```

## Optional CBLAS Backend (`-D MAGMA_BLAS=1`)

Magma runs **100% pure Mojo by default** with zero required external libraries or `-Xlinker` flags. If you want vendor-tuned GEMM throughput on larger `float32`/`float64` workloads (such as GPT-2 inference or CNN training), you can opt into CBLAS at compile time with `-D MAGMA_BLAS=1`.

When enabled, `dot_2d`, `dot_2d_transpose_t1`, and `dot_2d_transpose_t2` dispatch `float32`/`float64` matrix multiplications with at least `1_000_000` FLOPs (`BLAS_GEMM_FLOPS`) to `cblas_sgemm` / `cblas_dgemm`. Smaller GEMMs and `float16`/`bfloat16` stay on pure-Mojo kernels.

### Actions Required When Using CBLAS

1. **Prevent OpenBLAS thread-pool contention (`OPENBLAS_NUM_THREADS=1`):**
   OpenBLAS spawns its own worker thread pool, which competes with MAX's `parallelize` runtime and can slow down mixed workloads (including non-GEMM layers like `LayerNorm` and `RMSNorm`). Always run with `OPENBLAS_NUM_THREADS=1` (`pixi run bench-blas` sets this automatically).
2. **Linux / Arch Linux — link the Pixi/conda `libcblas.so` directly:**
   Passing `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -lcblas` can cause `ld` to pick up a system ILP64 `/usr/lib/libcblas.so`, resulting in undefined `_64_` symbol errors on distros such as Arch Linux. Pass the full path to `$CONDA_PREFIX/lib/libcblas.so` together with `-rpath`:

   ```bash
   OPENBLAS_NUM_THREADS=1 mojo build -I . -D MAGMA_BLAS=1 \
     -Xlinker "$CONDA_PREFIX/lib/libcblas.so" \
     -Xlinker -rpath -Xlinker "$CONDA_PREFIX/lib" \
     your_model.mojo -o your_model
   ```

3. **macOS (Apple Silicon) — link Apple Accelerate:**

   ```bash
   mojo build -I . -D MAGMA_BLAS=1 \
     -Xlinker -framework -Xlinker Accelerate \
     your_model.mojo -o your_model
   ```

## Regenerating & Building Docs

```bash
pixi run docs-gen     # Regenerate docs/docs/api/ from Mojo docstrings
pixi run docs-build   # Build static Docusaurus site into docs/build/
pixi run docs-serve   # Start local dev server
```
