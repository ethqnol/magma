from std.math import cos, pi
from std.os import abort

from .optim import Optimizer


trait LRScheduler:
    """Common interface for learning rate schedulers."""

    def lr_at(self, step: Int) -> Float64:
        """Compute the learning rate at a given step index."""
        ...

    def get_last_lr(self) -> Float64:
        """Return the most recently computed learning rate."""
        ...

    def step[O: Optimizer](mut self, mut optimizer: O) -> Float64:
        """Advance one step, update the optimizer LR, and return it."""
        ...


struct LinearLR(Copyable, LRScheduler, Movable):
    """Linearly interpolate LR between start and end factors.

    For step $t \\in [0, T]$:

    $$
    \\eta_t = \\eta_0 \\cdot \\left(f_{\\text{start}} + (f_{\\text{end}} - f_{\\text{start}}) \\frac{\\min(t, T)}{T}\\right)
    $$
    """

    var base_lr: Float64
    """Base learning rate `eta_0`."""
    var start_factor: Float64
    """Multiplicative factor at step `0` (`f_start`)."""
    var end_factor: Float64
    """Multiplicative factor at and after `total_iters` (`f_end`)."""
    var total_iters: Int
    """Number of steps over which interpolation occurs (`T`)."""
    var last_step: Int
    """Most recent step index."""
    var last_lr: Float64
    """Most recently computed learning rate."""

    def __init__(
        out self,
        base_lr: Float64,
        start_factor: Float64 = 1.0 / 3.0,
        end_factor: Float64 = 1.0,
        total_iters: Int = 5,
    ):
        if base_lr < 0.0:
            abort("LinearLR: base_lr must be non-negative")
        if start_factor < 0.0 or end_factor < 0.0:
            abort("LinearLR: start_factor and end_factor must be non-negative")
        if total_iters < 0:
            abort("LinearLR: total_iters must be non-negative")

        self.base_lr = base_lr
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.total_iters = total_iters
        self.last_step = 0
        self.last_lr = base_lr * (
            end_factor if total_iters == 0 else start_factor
        )

    def lr_at(self, step: Int) -> Float64:
        """Return the scheduled learning rate at `step`."""
        if self.total_iters == 0 or step >= self.total_iters:
            return self.base_lr * self.end_factor
        if step <= 0:
            return self.base_lr * self.start_factor
        var progress = Float64(step) / Float64(self.total_iters)
        var factor = (
            self.start_factor + (self.end_factor - self.start_factor) * progress
        )
        return self.base_lr * factor

    def get_last_lr(self) -> Float64:
        """Return the most recently computed learning rate."""
        return self.last_lr

    def apply[O: Optimizer](self, mut optimizer: O) -> Float64:
        """Apply `last_lr` to `optimizer` without advancing the step counter."""
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr

    def step[O: Optimizer](mut self, mut optimizer: O) -> Float64:
        """Advance step counter, update optimizer LR, and return the new LR."""
        self.last_step += 1
        self.last_lr = self.lr_at(self.last_step)
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr


struct CosineAnnealingLR(Copyable, LRScheduler, Movable):
    """Cosine annealing learning rate schedule matching PyTorch.

    $$
    \\eta_t = \\eta_{\\min} + \\frac{1}{2}(\\eta_0 - \\eta_{\\min})\\left(1 + \\cos\\!\\left(\\pi \\frac{t}{T_{\\max}}\\right)\\right)
    $$
    """

    var base_lr: Float64
    """Initial / peak learning rate `eta_0`."""
    var t_max: Int
    """Half-period length in steps (`T_max`)."""
    var eta_min: Float64
    """Minimum learning rate floor (`eta_min`)."""
    var last_step: Int
    """Most recent step index."""
    var last_lr: Float64
    """Most recently computed learning rate."""

    def __init__(
        out self,
        base_lr: Float64,
        t_max: Int,
        eta_min: Float64 = 0.0,
    ):
        if base_lr < 0.0:
            abort("CosineAnnealingLR: base_lr must be non-negative")
        if eta_min < 0.0:
            abort("CosineAnnealingLR: eta_min must be non-negative")
        if t_max <= 0:
            abort("CosineAnnealingLR: t_max must be positive")

        self.base_lr = base_lr
        self.t_max = t_max
        self.eta_min = eta_min
        self.last_step = 0
        self.last_lr = base_lr

    def lr_at(self, step: Int) -> Float64:
        """Return the scheduled learning rate at `step`."""
        if step <= 0:
            return self.base_lr
        var progress = Float64(step) / Float64(self.t_max)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + cos(pi * progress)
        )

    def get_last_lr(self) -> Float64:
        """Return the most recently computed learning rate."""
        return self.last_lr

    def apply[O: Optimizer](self, mut optimizer: O) -> Float64:
        """Apply `last_lr` to `optimizer` without advancing the step counter."""
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr

    def step[O: Optimizer](mut self, mut optimizer: O) -> Float64:
        """Advance step counter, update optimizer LR, and return the new LR."""
        self.last_step += 1
        self.last_lr = self.lr_at(self.last_step)
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr


struct WarmupCosineLR(Copyable, LRScheduler, Movable):
    """Linear warmup followed by cosine decay clamped at `min_lr`.

    $$
    \\eta_t = \\begin{cases}
    \\eta_0 \\cdot \\dfrac{t}{T_w} & 0 \\le t < T_w \\\\[6pt]
    \\eta_{\\min} + \\dfrac{1}{2}(\\eta_0 - \\eta_{\\min})\\left(1 + \\cos\\!\\left(\\pi \\dfrac{t - T_w}{T - T_w}\\right)\\right) & T_w \\le t < T \\\\[6pt]
    \\eta_{\\min} & t \\ge T
    \\end{cases}
    $$
    """

    var base_lr: Float64
    """Peak learning rate reached at `warmup_steps` (`eta_0`)."""
    var warmup_steps: Int
    """Number of linear warmup steps (`T_w`)."""
    var total_steps: Int
    """Total schedule length in steps (`T`)."""
    var min_lr: Float64
    """Final learning rate floor clamped for `t >= total_steps` (`eta_min`)."""
    var last_step: Int
    """Most recent step index."""
    var last_lr: Float64
    """Most recently computed learning rate."""

    def __init__(
        out self,
        base_lr: Float64,
        warmup_steps: Int,
        total_steps: Int,
        min_lr: Float64 = 0.0,
    ):
        if base_lr < 0.0:
            abort("WarmupCosineLR: base_lr must be non-negative")
        if min_lr < 0.0 or min_lr > base_lr:
            abort("WarmupCosineLR: min_lr must be in [0, base_lr]")
        if total_steps <= 0:
            abort("WarmupCosineLR: total_steps must be positive")
        if warmup_steps < 0 or warmup_steps > total_steps:
            abort("WarmupCosineLR: warmup_steps must be in [0, total_steps]")

        self.base_lr = base_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.last_step = 0
        self.last_lr = 0.0 if warmup_steps > 0 else base_lr

    def lr_at(self, step: Int) -> Float64:
        """Return the scheduled learning rate at `step`."""
        if step <= 0:
            return 0.0 if self.warmup_steps > 0 else self.base_lr
        if step < self.warmup_steps:
            return self.base_lr * (Float64(step) / Float64(self.warmup_steps))
        if step >= self.total_steps:
            return self.min_lr
        var decay_steps = self.total_steps - self.warmup_steps
        var progress = Float64(step - self.warmup_steps) / Float64(decay_steps)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + cos(pi * progress)
        )

    def get_last_lr(self) -> Float64:
        """Return the most recently computed learning rate."""
        return self.last_lr

    def apply[O: Optimizer](self, mut optimizer: O) -> Float64:
        """Apply `last_lr` to `optimizer` without advancing the step counter."""
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr

    def step[O: Optimizer](mut self, mut optimizer: O) -> Float64:
        """Advance step counter, update optimizer LR, and return the new LR."""
        self.last_step += 1
        self.last_lr = self.lr_at(self.last_step)
        optimizer.set_lr_f64(self.last_lr)
        return self.last_lr
