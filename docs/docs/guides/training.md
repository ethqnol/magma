---
sidebar_position: 4
title: Optimizers, Clipping & Schedulers
---

# Optimizers, Gradient Clipping & LR Schedulers

## Optimizers (`magma.nn.optim`)

All optimizers conform to the `Optimizer` trait (`zero_grad`, `step`, `get_lr`, `set_lr`, `get_lr_f64`, `set_lr_f64`):

- **`optim.Adam[g]`**: SIMD-vectorized Adam with hoisted `Float64` bias correction and `accum_dtype` moment buffers.
- **`optim.AdamW[g]`**: Decoupled weight decay applied directly to parameters ($\theta \leftarrow \theta - \gamma \lambda \theta$) **without** contaminating moment estimates, honoring `Symbol.weight_decay` at compile time (`Linear` bias, `Conv2d` bias, `LayerNorm`, and `RMSNorm` weights automatically set `weight_decay=False`).
- **`optim.SGD[g]`**: Supports L2 `weight_decay` (honoring `Symbol.weight_decay`), `momentum`, `dampening`, and `nesterov=True` matching PyTorch's exact step-1 velocity semantics.

## Global Gradient Norm Clipping

Clip gradients across all trainable floating-point parameters in-place before `optimizer.step()`:

```mojo
var total_norm = optim.clip_grad_norm[graph](
    model.parameters,
    max_norm=1.0,
    norm_type=2.0,  # 2.0 (L2), 1.0 (L1), or inf (L-infinity)
)
```

Returns the unclipped global norm in `Float64`.

## Learning Rate Schedulers (`magma.nn.schedulers`)

All schedulers conform to `LRScheduler` and update any `Optimizer` in `Float64` precision via `scheduler.step(optimizer)`:

- **`LinearLR(base_lr, start_factor, end_factor, total_iters)`**: Linear interpolation matching `torch.optim.lr_scheduler.LinearLR`.
- **`CosineAnnealingLR(base_lr, t_max, eta_min)`**: Periodic cosine annealing matching `torch.optim.lr_scheduler.CosineAnnealingLR`.
- **`WarmupCosineLR(base_lr, warmup_steps, total_steps, min_lr)`**: Linear warmup from `0` to `base_lr`, then cosine decay clamped at `min_lr` for `step >= total_steps`.

## Complete Training Step

```mojo
model.train()
var loss = model.forward(x_batch, y_batch)[0]
optimizer.zero_grad()
model.backward()
_ = optim.clip_grad_norm[graph](model.parameters, max_norm=1.0)
optimizer.step()
_ = scheduler.step(optimizer)
```
