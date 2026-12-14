---
sidebar_position: 2
title: Getting Started
---

# Getting Started

## Installation

Magma uses [Pixi](https://pixi.sh) to manage Mojo 1.x, MAX, and optional Python parity test dependencies across `linux-64` and `osx-arm64`.

```bash
git clone https://github.com/ethqnol/magma.git
cd magma
pixi install
```

## Run Tests & Examples

```bash
pixi run test            # Full parallel test suite (Mojo + PyTorch parity)
pixi run test-mojo       # Pure-Mojo unit tests only
pixi run example-housing # Linear regression demo
pixi run example-mnist   # MNIST CNN training demo
```

## Defining and Training a Model

```mojo
from magma import Graph, Tensor, TensorShape
from magma.nn import (
    GELU,
    Linear,
    MSELoss,
    Model,
    RMSNorm,
    WarmupCosineLR,
    optim,
)


def build_graph() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(32, 16))
    var target = g.input(TensorShape(32, 4))

    var h = GELU(g, RMSNorm(g, Linear(g, x, 32)))
    var pred = Linear(g, h, 4)
    g.out(pred)
    g.loss(MSELoss(g, pred, target))
    return g^


def main():
    comptime g = build_graph()
    var model = Model[g]()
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

## Regenerating & Building Docs

```bash
pixi run docs-gen     # Regenerate docs/docs/api/ from Mojo docstrings
pixi run docs-build   # Build static Docusaurus site into docs/build/
pixi run docs-serve   # Start local dev server
```
