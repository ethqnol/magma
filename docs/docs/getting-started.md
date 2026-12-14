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

## Regenerating & Building Docs

```bash
pixi run docs-gen     # Regenerate docs/docs/api/ from Mojo docstrings
pixi run docs-build   # Build static Docusaurus site into docs/build/
pixi run docs-serve   # Start local dev server
```
