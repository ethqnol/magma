---
sidebar_position: 6
title: Data Loading & Span Interop
---

# Data Loading & Span Interop

Magma uses Mojo's standard-library `Span[Scalar[dt], origin]` as a zero-dependency interchange protocol for CPU and columnar libraries such as **`polars-mojo`** and **`strata`**. Paired with the heterogeneous `DataLoader`, you can move tabular features and class indices directly into compiled `Model[g]` training loops in pure Mojo with zero Python overhead.

## Zero-Copy `Span` Views

Both `Tensor` and `TensorView` expose contiguous, origin-tracked `Span` borrows without copying:

```mojo
from magma import Tensor

var t = Tensor[DType.float32](2, 3)
var ro = t.as_span()        # Read-only Span[Float32, ...]
var rw = t.as_mut_span()    # Mutable Span[Float32, ...]
rw[0] = 42.0                # Mutates `t` in place
print(ro[0])                # 42.0
```

Model outputs borrowed via `model.tensor(out_sym)` are `TensorView`s and support `.as_span()` directly for zero-copy handoff back to callers:

```mojo
model.run(x)
var preds_span = model.tensor(out_sym).as_span()
```

## Building Tensors from `Span`s & Columns

### Contiguous Buffers (`Tensor.from_span`)

Construct a 1D tensor or pass an explicit `TensorShape` (raises an `Error` if the element count does not match `len(src)`):

```mojo
from magma import Tensor, TensorShape

var buf: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
var vec = Tensor[DType.float32].from_span(Span(buf))
var mat = Tensor[DType.float32].from_span(Span(buf), TensorShape(2, 3))
```

### Columnar Buffers (`Tensor.from_columns` & `Tensor.column`)

`Tensor.from_columns` packs equal-length column `Span`s into a row-major `(N, F)` tensor using a cache-tiled transpose (`TILE_N = 64`), with a direct `unsafe_memcpy` fast path for a single column. `Tensor.column(col)` extracts a 2D column back into a contiguous 1D tensor:

```mojo
from magma import Tensor

var col0: List[Float32] = [1.0, 2.0, 3.0, 4.0]
var col1: List[Float32] = [10.0, 20.0, 30.0, 40.0]

# Collect equal-length column Spans sharing a common origin
var cols = List[Span[Float32, origin_of(col0)]]()
cols.append(Span(unsafe_ptr=col0.unsafe_ptr(), length=len(col0)))
cols.append(
    Span(
        unsafe_ptr=col1.unsafe_ptr().unsafe_origin_cast[origin_of(col0)](),
        length=len(col1),
    )
)

var features = Tensor[DType.float32].from_columns(cols)  # shape (4, 2)
var second_col = features.column(1)                      # shape (4,)
```

:::note
When passing spans from distinct `List` or `Series` variables into a single `List[Span[...]]`, cast their pointers to a shared origin covering the backing buffers (or construct the `List` from a single backing collection whose origin outlives `from_columns`). `from_columns` copies eagerly, so the returned `Tensor` owns its storage.
:::

## Heterogeneous `DataLoader` with Shuffling

`DataLoader[data_dtype=dtype, label_dtype=data_dtype]` pairs feature and label tensors of **independent dtypes** (for example, `float32` features with `int32` class indices for `F.cross_entropy`), supports deterministic SplitMix64 + Fisher-Yates shuffling (`set_epoch`), and supports partial tail batches via `drop_last=False`.

Homogeneous callers (`DataLoader(x, y, batch_size)` with `batch[0]` / `batch[1]`) continue to work unchanged.

```mojo
import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Tensor, TensorShape
from magma.nn import optim
from magma.utils import DataLoader

comptime N = 16
comptime BS = 4
comptime D_IN = 2
comptime N_CLS = 2


def build_classifier() -> Graph:
    var g = Graph()
    var inp = g.input(TensorShape(BS, D_IN))
    var tgt = g.input(TensorShape(BS), dtype=DType.int32)
    var fc = nn.Linear(D_IN, N_CLS, bias=True)
    var logits = fc(g, inp)
    g.out(logits)
    g.loss(F.cross_entropy(g, logits, tgt))
    g.compile()
    return g^


def main() raises:
    var x = Tensor[DType.float32](N, D_IN)
    var y = Tensor[DType.int32](N)
    # ... populate x (float32) and y (int32) from Span / columns ...

    comptime g = build_classifier()
    var model = nn.Model[g]()
    var opt = optim.SGD[g](model.parameters, lr=0.1)

    var loader = DataLoader[DType.float32, DType.int32](
        x,
        y,
        batch_size=BS,
        shuffle=True,
        drop_last=True,
        seed=42,
    )

    for epoch in range(10):
        loader.set_epoch(epoch)  # Deterministic, distinct shuffle per epoch
        for batch in loader:
            var loss = model.forward(batch.data, batch.labels)[0]
            opt.zero_grad()
            model.backward()
            opt.step()
```

### Key Options & Validation

- **`shuffle=False`**: Contiguous `unsafe_memcpy` slice per batch when `False`; indexed per-row gather when `True`.
- **`drop_last=True`**: Drops the final incomplete batch (keeping batch shape fixed for static `Model[g]` graphs). Set `drop_last=False` during evaluation/inference to include the partial tail batch.
- **`seed=42`** & **`set_epoch(epoch)`**: Produces reproducible permutations for a given `(seed, epoch)` pair.
- **Validation**: Raises an `Error` if `batch_size <= 0`, either tensor has rank `< 1`, or `data.dim(0) != labels.dim(0)`.

## `polars-mojo` Integration Pattern

Because `Span` is part of the Mojo standard library, `polars-mojo` and `magma` interoperate without either package depending on the other:

```mojo
# 1. Load & prepare tabular data in polars-mojo, then borrow column Spans
var x = Tensor[DType.float32].from_columns(feature_spans)
var y = Tensor[DType.int32].from_span(target_span)

# 2. Train with DataLoader + compiled Model[g]
var loader = DataLoader[DType.float32, DType.int32](
    x, y, batch_size=32, shuffle=True
)
# ... training loop ...

# 3. Run inference and expose predictions back as a zero-copy Span
model.eval()
model.run(x_eval)
var pred_span = model.tensor(out_sym).as_span()
```
