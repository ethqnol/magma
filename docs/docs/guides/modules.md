---
sidebar_position: 2
title: Building Models with Module
---

# Building Models with `Module` & `nn.functional`

Magma follows PyTorch's split between stateful **`Module` structs** in `magma.nn` and stateless **functional ops** in `magma.nn.functional` (`import magma.nn.functional as F`).

## Implementing `Module`

Implement `forward(mut self, mut g: Graph, x: Symbol) -> Symbol` on any struct conforming to `(Copyable, Module, Movable)`. The `Module` trait automatically provides `__call__` delegating to `forward`.

```mojo
import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Symbol, TensorShape
from magma.nn import Module


struct ResidualMLP(Copyable, Module, Movable):
    var norm: nn.RMSNorm
    var fc1: nn.Linear
    var drop: nn.Dropout
    var fc2: nn.Linear

    def __init__(out self, d_model: Int, hidden_dim: Int):
        self.norm = nn.RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.drop = nn.Dropout(p=0.1)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = F.gelu(g, self.fc1(g, self.norm(g, x)))
        h = self.fc2(g, self.drop(g, h))
        return g.op(OP.ADD, x, h)
```

## Parameter Caching & Weight Sharing

Every parameterized `Module` (`Linear`, `Conv2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `SwiGLU`) creates its `g.param(...)` symbols on its first `forward` call and caches them (`Optional[Symbol]`).

Calling the **same** module instance twice automatically reuses the exact same weight parameters and accumulates gradients from both paths:

```mojo
var shared = nn.Linear(64, 64)
var y1 = shared(g, x1)
var y2 = shared(g, x2)  # Reuses shared.weight and shared.bias_sym
```

## Train & Eval Modes (`Dropout`)

`Model` tracks a runtime `training: Bool` flag (default `True`) and a deterministic 64-bit SplitMix64 RNG state:

- `model.train()` enables stochastic layers (`Dropout` applies inverted scaling $1 / (1 - p)$ and saves an explicit boolean mask for exact backward).
- `model.eval()` disables `Dropout` (exact identity, RNG state untouched).
- `model.set_seed(seed)` resets the RNG state for reproducible runs.
