from std.algorithm.functional import vectorize
from std.math import isinf, sqrt
from std.os import abort

from magma import (
    Graph,
    ImmPointer,
    MutPointer,
    Symbol,
    Tensor,
    TensorShape,
    accum_dtype,
    dtype,
    nelts_of,
)
from magma.utils.collection import Collection

from .model import Parameters


trait Optimizer:
    """Common interface for parameter optimizers."""

    def zero_grad(mut self):
        """Reset parameter gradients to zero."""
        ...

    def step(mut self):
        """Apply one optimization step to trainable parameters."""
        ...

    def get_lr(self) -> Scalar[dtype]:
        """Return the current learning rate."""
        ...

    def set_lr(mut self, lr: Scalar[dtype]):
        """Update the current learning rate."""
        ...

    def get_lr_f64(self) -> Float64:
        """Return the current learning rate in float64 precision."""
        ...

    def set_lr_f64(mut self, lr: Float64):
        """Update the current learning rate in float64 precision."""
        ...


def get_trainable_parameters(g: Graph) -> List[Symbol]:
    """Get all symbols of trainable parameters."""
    var trainable_parameters = List[Symbol]()

    for i in range(len(g.params)):
        var sym = g.params.symbols[i]
        if sym.trainable and sym.dtype.is_floating_point():
            trainable_parameters.append(sym)

    return trainable_parameters^


def _adam_step_param[
    p_dt: DType,
    acc_dt: DType,
    n: Int,
](
    m_data: MutPointer[Scalar[acc_dt], _],
    r_data: MutPointer[Scalar[acc_dt], _],
    g_data: ImmPointer[Scalar[p_dt], _],
    p_data: MutPointer[Scalar[p_dt], _],
    lr_f64: Float64,
    beta1_f64: Float64,
    beta2_f64: Float64,
    epsilon_f64: Float64,
    iter: Int,
):
    comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
        var lr_a = Scalar[acc_dt](lr_f64)
        var beta1_a = Scalar[acc_dt](beta1_f64)
        var beta2_a = Scalar[acc_dt](beta2_f64)
        var eps_a = Scalar[acc_dt](epsilon_f64)
        var one_minus_b1 = Scalar[acc_dt](1.0 - beta1_f64)
        var one_minus_b2 = Scalar[acc_dt](1.0 - beta2_f64)
        var inv_bc1 = Scalar[acc_dt](1.0 / (1.0 - beta1_f64**iter))
        var inv_bc2 = Scalar[acc_dt](1.0 / (1.0 - beta2_f64**iter))

        def v_step[
            w: Int
        ](j: Int) {
            imm m_data,
            imm r_data,
            imm g_data,
            imm p_data,
            imm lr_a,
            imm beta1_a,
            imm beta2_a,
            imm eps_a,
            imm one_minus_b1,
            imm one_minus_b2,
            imm inv_bc1,
            imm inv_bc2,
        }:
            var momentum_grads = m_data.unsafe_load[width=w](j)
            var rms_grads = r_data.unsafe_load[width=w](j)
            var grads = g_data.unsafe_load[width=w](j).cast[acc_dt]()
            var params = p_data.unsafe_load[width=w](j).cast[acc_dt]()

            momentum_grads = beta1_a * momentum_grads + one_minus_b1 * grads
            m_data.unsafe_store(j, momentum_grads)

            rms_grads = beta2_a * rms_grads + one_minus_b2 * grads * grads
            r_data.unsafe_store(j, rms_grads)

            var m_hat = momentum_grads * inv_bc1
            var r_hat = rms_grads * inv_bc2

            params = params - lr_a * (m_hat / (sqrt(r_hat) + eps_a))
            p_data.unsafe_store(j, params.cast[p_dt]())

        vectorize[nelts_of[acc_dt]()](n, v_step)


struct Adam[
    origin: MutOrigin,
    //,
    g: Graph,
    trainable_parameters: List[Symbol] = get_trainable_parameters(g),
](Copyable, Movable, Optimizer):
    """Adaptive Moment Estimation (Adam) optimizer with hoisted bias correction.

    At step $t = 1, 2, \\dots$, updates each trainable parameter $\\theta$ with
    gradient $g_t$ in `accum_dtype`:

    $$
    m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t, \\qquad
    v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2
    $$

    $$
    \\hat{m}_t = \\frac{m_t}{1 - \\beta_1^t}, \\qquad
    \\hat{v}_t = \\frac{v_t}{1 - \\beta_2^t}, \\qquad
    \\theta_t = \\theta_{t-1} - \\gamma \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\epsilon}
    $$
    """

    var parameters: MutPointer[Parameters, Self.origin]
    """Pointer to the model's `Parameters` (tensors and gradients)."""

    var lr_f64: Float64
    """Current learning rate `gamma` in `Float64` precision."""
    var beta1_f64: Float64
    """Exponential decay rate for the first moment estimate (`beta1`)."""
    var beta2_f64: Float64
    """Exponential decay rate for the second moment estimate (`beta2`)."""
    var epsilon_f64: Float64
    """Term added to denominator for numerical stability (`eps`)."""
    var iter: Int
    """Number of completed optimization steps (`t`)."""

    var rms_grads: Collection
    """Second-moment buffers (`v_t`) stored in `accum_dtype`."""
    var momentum_grads: Collection
    """First-moment buffers (`m_t`) stored in `accum_dtype`."""

    def __init__(
        out self,
        ref[Self.origin] parameters: Parameters,
        lr: Float64 = 0.001,
        beta1: Float64 = 0.9,
        beta2: Float64 = 0.999,
        epsilon: Float64 = 1e-8,
    ):
        """Construct an Adam optimizer bound to `model.parameters`.

        Args:
            parameters: Model parameters to optimize.
            lr: Learning rate `gamma` (default `0.001`).
            beta1: First moment decay coefficient (default `0.9`).
            beta2: Second moment decay coefficient (default `0.999`).
            epsilon: Numerical stability constant (default `1e-8`).
        """
        self.parameters = Pointer(to=parameters)

        self.lr_f64 = lr
        self.beta1_f64 = beta1
        self.beta2_f64 = beta2
        self.epsilon_f64 = epsilon
        self.iter = 0

        self.rms_grads = Collection(
            capacity=comptime (len(Self.trainable_parameters))
        )
        self.momentum_grads = Collection(
            capacity=comptime (len(Self.trainable_parameters))
        )

        self.allocate_rms_and_momentum()

    def get_lr(self) -> Scalar[dtype]:
        """Return the current learning rate."""
        return Scalar[dtype](self.lr_f64)

    def set_lr(mut self, lr: Scalar[dtype]):
        """Update the current learning rate."""
        self.lr_f64 = Float64(lr)

    def get_lr_f64(self) -> Float64:
        """Return the current learning rate in float64 precision."""
        return self.lr_f64

    def set_lr_f64(mut self, lr: Float64):
        """Update the current learning rate in float64 precision."""
        self.lr_f64 = lr

    def zero_grad(mut self):
        """Set all gradients to zero."""
        self.parameters[].grads.set_zero()

    def step(mut self):
        """Update model parameters."""
        self.iter += 1

        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime acc_dt = accum_dtype[p_dt]()

            comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
                # SAFETY: Each collection (`momentum_grads`, `rms_grads`, `grads`, `tensors`) is accessed for one disjoint symbol at a time.
                _adam_step_param[p_dt, acc_dt, param.shape.num_elements()](
                    self.momentum_grads.unsafe_disjoint_mut_view[acc_dt](
                        param
                    ).data(),
                    self.rms_grads.unsafe_disjoint_mut_view[acc_dt](
                        param
                    ).data(),
                    self.parameters[]
                    .grads.unsafe_disjoint_imm_view[p_dt](param)
                    .data(),
                    self.parameters[]
                    .tensors.unsafe_disjoint_mut_view[p_dt](param)
                    .data(),
                    self.lr_f64,
                    self.beta1_f64,
                    self.beta2_f64,
                    self.epsilon_f64,
                    self.iter,
                )

    def allocate_rms_and_momentum(mut self):
        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime acc_dt = accum_dtype[param.dtype]()
            self.rms_grads.append_zero(param.shape, acc_dt, param)
            self.momentum_grads.append_zero(param.shape, acc_dt, param)


def _adamw_step_param[
    p_dt: DType,
    acc_dt: DType,
    n: Int,
    apply_wd: Bool,
](
    m_data: MutPointer[Scalar[acc_dt], _],
    r_data: MutPointer[Scalar[acc_dt], _],
    g_data: ImmPointer[Scalar[p_dt], _],
    p_data: MutPointer[Scalar[p_dt], _],
    lr_f64: Float64,
    beta1_f64: Float64,
    beta2_f64: Float64,
    epsilon_f64: Float64,
    weight_decay_f64: Float64,
    iter: Int,
):
    comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
        var lr_a = Scalar[acc_dt](lr_f64)
        var beta1_a = Scalar[acc_dt](beta1_f64)
        var beta2_a = Scalar[acc_dt](beta2_f64)
        var eps_a = Scalar[acc_dt](epsilon_f64)
        var one_minus_b1 = Scalar[acc_dt](1.0 - beta1_f64)
        var one_minus_b2 = Scalar[acc_dt](1.0 - beta2_f64)
        var inv_bc1 = Scalar[acc_dt](1.0 / (1.0 - beta1_f64**iter))
        var inv_bc2 = Scalar[acc_dt](1.0 / (1.0 - beta2_f64**iter))
        var lr_wd_a = Scalar[acc_dt](lr_f64 * weight_decay_f64)

        def v_step[
            w: Int
        ](j: Int) {
            imm m_data,
            imm r_data,
            imm g_data,
            imm p_data,
            imm lr_a,
            imm beta1_a,
            imm beta2_a,
            imm eps_a,
            imm one_minus_b1,
            imm one_minus_b2,
            imm inv_bc1,
            imm inv_bc2,
            imm lr_wd_a,
        }:
            var momentum_grads = m_data.unsafe_load[width=w](j)
            var rms_grads = r_data.unsafe_load[width=w](j)
            var grads = g_data.unsafe_load[width=w](j).cast[acc_dt]()
            var params = p_data.unsafe_load[width=w](j).cast[acc_dt]()

            # Decoupled weight decay applied directly to parameters.
            comptime if apply_wd:
                params = params - lr_wd_a * params

            momentum_grads = beta1_a * momentum_grads + one_minus_b1 * grads
            m_data.unsafe_store(j, momentum_grads)

            rms_grads = beta2_a * rms_grads + one_minus_b2 * grads * grads
            r_data.unsafe_store(j, rms_grads)

            var m_hat = momentum_grads * inv_bc1
            var r_hat = rms_grads * inv_bc2

            params = params - lr_a * (m_hat / (sqrt(r_hat) + eps_a))
            p_data.unsafe_store(j, params.cast[p_dt]())

        vectorize[nelts_of[acc_dt]()](n, v_step)


struct AdamW[
    origin: MutOrigin,
    //,
    g: Graph,
    trainable_parameters: List[Symbol] = get_trainable_parameters(g),
](Copyable, Movable, Optimizer):
    """AdamW optimizer with decoupled weight decay (Loshchilov & Hutter 2019).

    Applies weight decay directly to parameters with `Symbol.weight_decay == True`
    without contaminating adaptive moments $m_t$ and $v_t$:

    $$
    \\theta_t \\leftarrow \\theta_{t-1} - \\gamma \\lambda \\theta_{t-1}
    \\quad (\\text{if } \\texttt{param.weight\\_decay})
    $$

    $$
    m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t, \\qquad
    v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2
    $$

    $$
    \\theta_t \\leftarrow \\theta_t - \\gamma \\frac{m_t / (1 - \\beta_1^t)}{\\sqrt{v_t / (1 - \\beta_2^t)} + \\epsilon}
    $$
    """

    var parameters: MutPointer[Parameters, Self.origin]
    """Pointer to the model's `Parameters` (tensors and gradients)."""

    var lr_f64: Float64
    """Current learning rate `gamma` in `Float64` precision."""
    var beta1_f64: Float64
    """Exponential decay rate for the first moment estimate (`beta1`)."""
    var beta2_f64: Float64
    """Exponential decay rate for the second moment estimate (`beta2`)."""
    var epsilon_f64: Float64
    """Term added to denominator for numerical stability (`eps`)."""
    var weight_decay_f64: Float64
    """Decoupled weight decay coefficient `lambda` (default `0.01`)."""
    var iter: Int
    """Number of completed optimization steps (`t`)."""

    var rms_grads: Collection
    """Second-moment buffers (`v_t`) stored in `accum_dtype`."""
    var momentum_grads: Collection
    """First-moment buffers (`m_t`) stored in `accum_dtype`."""

    def __init__(
        out self,
        ref[Self.origin] parameters: Parameters,
        lr: Float64 = 0.001,
        beta1: Float64 = 0.9,
        beta2: Float64 = 0.999,
        epsilon: Float64 = 1e-8,
        weight_decay: Float64 = 0.01,
    ):
        """Construct an AdamW optimizer bound to `model.parameters`.

        Args:
            parameters: Model parameters to optimize.
            lr: Learning rate `gamma` (default `0.001`).
            beta1: First moment decay coefficient (default `0.9`).
            beta2: Second moment decay coefficient (default `0.999`).
            epsilon: Numerical stability constant (default `1e-8`).
            weight_decay: Decoupled weight decay `lambda` (default `0.01`).
        """
        if lr < 0.0:
            abort("AdamW: learning rate must be non-negative")
        if beta1 < 0.0 or beta1 >= 1.0 or beta2 < 0.0 or beta2 >= 1.0:
            abort("AdamW: beta1 and beta2 must be in [0, 1)")
        if epsilon < 0.0:
            abort("AdamW: epsilon must be non-negative")
        if weight_decay < 0.0:
            abort("AdamW: weight_decay must be non-negative")

        self.parameters = Pointer(to=parameters)

        self.lr_f64 = lr
        self.beta1_f64 = beta1
        self.beta2_f64 = beta2
        self.epsilon_f64 = epsilon
        self.weight_decay_f64 = weight_decay
        self.iter = 0

        self.rms_grads = Collection(
            capacity=comptime (len(Self.trainable_parameters))
        )
        self.momentum_grads = Collection(
            capacity=comptime (len(Self.trainable_parameters))
        )

        self.allocate_rms_and_momentum()

    def get_lr(self) -> Scalar[dtype]:
        """Return the current learning rate."""
        return Scalar[dtype](self.lr_f64)

    def set_lr(mut self, lr: Scalar[dtype]):
        """Update the current learning rate."""
        self.lr_f64 = Float64(lr)

    def get_lr_f64(self) -> Float64:
        """Return the current learning rate in float64 precision."""
        return self.lr_f64

    def set_lr_f64(mut self, lr: Float64):
        """Update the current learning rate in float64 precision."""
        self.lr_f64 = lr

    def zero_grad(mut self):
        """Set all gradients to zero."""
        self.parameters[].grads.set_zero()

    def step(mut self):
        """Update model parameters with decoupled weight decay."""
        self.iter += 1

        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime acc_dt = accum_dtype[p_dt]()

            comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
                # SAFETY: Each collection is accessed for one disjoint symbol at a time.
                if self.weight_decay_f64 != 0.0:
                    _adamw_step_param[
                        p_dt,
                        acc_dt,
                        param.shape.num_elements(),
                        param.weight_decay,
                    ](
                        self.momentum_grads.unsafe_disjoint_mut_view[acc_dt](
                            param
                        ).data(),
                        self.rms_grads.unsafe_disjoint_mut_view[acc_dt](
                            param
                        ).data(),
                        self.parameters[]
                        .grads.unsafe_disjoint_imm_view[p_dt](param)
                        .data(),
                        self.parameters[]
                        .tensors.unsafe_disjoint_mut_view[p_dt](param)
                        .data(),
                        self.lr_f64,
                        self.beta1_f64,
                        self.beta2_f64,
                        self.epsilon_f64,
                        self.weight_decay_f64,
                        self.iter,
                    )
                else:
                    _adamw_step_param[
                        p_dt,
                        acc_dt,
                        param.shape.num_elements(),
                        False,
                    ](
                        self.momentum_grads.unsafe_disjoint_mut_view[acc_dt](
                            param
                        ).data(),
                        self.rms_grads.unsafe_disjoint_mut_view[acc_dt](
                            param
                        ).data(),
                        self.parameters[]
                        .grads.unsafe_disjoint_imm_view[p_dt](param)
                        .data(),
                        self.parameters[]
                        .tensors.unsafe_disjoint_mut_view[p_dt](param)
                        .data(),
                        self.lr_f64,
                        self.beta1_f64,
                        self.beta2_f64,
                        self.epsilon_f64,
                        0.0,
                        self.iter,
                    )

    def allocate_rms_and_momentum(mut self):
        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime acc_dt = accum_dtype[param.dtype]()
            self.rms_grads.append_zero(param.shape, acc_dt, param)
            self.momentum_grads.append_zero(param.shape, acc_dt, param)


def _sgd_step_plain[
    p_dt: DType,
    acc_dt: DType,
    n: Int,
    apply_wd: Bool,
](
    g_data: ImmPointer[Scalar[p_dt], _],
    p_data: MutPointer[Scalar[p_dt], _],
    lr_f64: Float64,
    weight_decay_f64: Float64,
):
    comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
        var lr_a = Scalar[acc_dt](lr_f64)
        var wd_a = Scalar[acc_dt](weight_decay_f64)

        def v_step[w: Int](j: Int) {imm g_data, imm p_data, imm lr_a, imm wd_a}:
            var grads = g_data.unsafe_load[width=w](j).cast[acc_dt]()
            var params = p_data.unsafe_load[width=w](j).cast[acc_dt]()
            comptime if apply_wd:
                grads = grads + wd_a * params
            params = params - lr_a * grads
            p_data.unsafe_store(j, params.cast[p_dt]())

        vectorize[nelts_of[acc_dt]()](n, v_step)


def _sgd_step_momentum[
    p_dt: DType,
    acc_dt: DType,
    n: Int,
    apply_wd: Bool,
](
    v_data: MutPointer[Scalar[acc_dt], _],
    g_data: ImmPointer[Scalar[p_dt], _],
    p_data: MutPointer[Scalar[p_dt], _],
    lr_f64: Float64,
    momentum_f64: Float64,
    dampening_f64: Float64,
    weight_decay_f64: Float64,
    nesterov: Bool,
    is_first_step: Bool,
):
    comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
        var lr_a = Scalar[acc_dt](lr_f64)
        var mom_a = Scalar[acc_dt](momentum_f64)
        var one_minus_damp_a = Scalar[acc_dt](1.0 - dampening_f64)
        var wd_a = Scalar[acc_dt](weight_decay_f64)

        def v_step[
            w: Int
        ](j: Int) {
            imm v_data,
            imm g_data,
            imm p_data,
            imm lr_a,
            imm mom_a,
            imm one_minus_damp_a,
            imm wd_a,
            imm nesterov,
            imm is_first_step,
        }:
            var grads = g_data.unsafe_load[width=w](j).cast[acc_dt]()
            var params = p_data.unsafe_load[width=w](j).cast[acc_dt]()
            comptime if apply_wd:
                grads = grads + wd_a * params

            var buf: SIMD[acc_dt, w]
            if is_first_step:
                buf = grads
            else:
                buf = (
                    mom_a * v_data.unsafe_load[width=w](j)
                    + one_minus_damp_a * grads
                )
            v_data.unsafe_store(j, buf)

            var update = grads + mom_a * buf if nesterov else buf
            params = params - lr_a * update
            p_data.unsafe_store(j, params.cast[p_dt]())

        vectorize[nelts_of[acc_dt]()](n, v_step)


struct SGD[
    origin: MutOrigin,
    //,
    g: Graph,
    trainable_parameters: List[Symbol] = get_trainable_parameters(g),
](Copyable, Movable, Optimizer):
    """SGD optimizer with optional momentum, Nesterov, and weight decay.

    Matches PyTorch `torch.optim.SGD` exact update order at step $t \\ge 1$:

    $$
    g_t \\leftarrow g_t + \\lambda \\theta_{t-1}
    \\quad (\\text{if } \\lambda \\ne 0 \\text{ and } \\texttt{param.weight\\_decay})
    $$

    $$
    b_t = \\begin{cases} g_1 & t = 1 \\\\ \\mu b_{t-1} + (1 - \\tau) g_t & t > 1 \\end{cases}, \\qquad
    d_t = \\begin{cases} g_t + \\mu b_t & \\text{Nesterov} \\\\ b_t & \\text{standard} \\end{cases}
    $$

    $$
    \\theta_t = \\theta_{t-1} - \\gamma d_t
    $$
    """

    var parameters: MutPointer[Parameters, Self.origin]
    """Pointer to the model's `Parameters` (tensors and gradients)."""

    var lr_f64: Float64
    """Current learning rate `gamma` in `Float64` precision."""
    var momentum_f64: Float64
    """Momentum factor `mu` (`0.0` skips velocity buffer allocation)."""
    var dampening_f64: Float64
    """Dampening factor `tau` applied to momentum for steps `t > 1`."""
    var weight_decay_f64: Float64
    """L2 weight decay penalty `lambda`."""
    var nesterov: Bool
    """Whether to enable Nesterov accelerated momentum."""
    var iter: Int
    """Number of completed optimization steps (`t`)."""

    var velocity: Collection
    """Momentum velocity buffers (`b_t`) stored in `accum_dtype`."""

    def __init__(
        out self,
        ref[Self.origin] parameters: Parameters,
        lr: Float64 = 0.01,
        momentum: Float64 = 0.0,
        dampening: Float64 = 0.0,
        weight_decay: Float64 = 0.0,
        nesterov: Bool = False,
    ):
        """Construct an SGD optimizer bound to `model.parameters`.

        Args:
            parameters: Model parameters to optimize.
            lr: Learning rate `gamma` (default `0.01`).
            momentum: Momentum factor `mu` (default `0.0`).
            dampening: Dampening for momentum `tau` (default `0.0`).
            weight_decay: L2 weight decay `lambda` (default `0.0`).
            nesterov: Enables Nesterov momentum (requires `momentum > 0, dampening == 0`).
        """
        if lr < 0.0:
            abort("SGD: learning rate must be non-negative")
        if momentum < 0.0:
            abort("SGD: momentum must be non-negative")
        if weight_decay < 0.0:
            abort("SGD: weight_decay must be non-negative")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            abort(
                "SGD: Nesterov momentum requires momentum > 0 and dampening"
                " == 0"
            )

        self.parameters = Pointer(to=parameters)
        self.lr_f64 = lr
        self.momentum_f64 = momentum
        self.dampening_f64 = dampening
        self.weight_decay_f64 = weight_decay
        self.nesterov = nesterov
        self.iter = 0

        if self.momentum_f64 != 0.0:
            self.velocity = Collection(
                capacity=comptime (len(Self.trainable_parameters))
            )
            self.allocate_velocity()
        else:
            self.velocity = Collection()

    def get_lr(self) -> Scalar[dtype]:
        """Return the current learning rate."""
        return Scalar[dtype](self.lr_f64)

    def set_lr(mut self, lr: Scalar[dtype]):
        """Update the current learning rate."""
        self.lr_f64 = Float64(lr)

    def get_lr_f64(self) -> Float64:
        """Return the current learning rate in float64 precision."""
        return self.lr_f64

    def set_lr_f64(mut self, lr: Float64):
        """Update the current learning rate in float64 precision."""
        self.lr_f64 = lr

    def zero_grad(mut self):
        """Set all gradients to zero."""
        self.parameters[].grads.set_zero()

    def step(mut self):
        """Update model parameters."""
        self.iter += 1
        var is_first = self.iter == 1

        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime acc_dt = accum_dtype[p_dt]()

            comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
                # SAFETY: Each collection is accessed for one disjoint symbol at a time.
                if self.momentum_f64 != 0.0:
                    if self.weight_decay_f64 != 0.0:
                        _sgd_step_momentum[
                            p_dt,
                            acc_dt,
                            param.shape.num_elements(),
                            param.weight_decay,
                        ](
                            self.velocity.unsafe_disjoint_mut_view[acc_dt](
                                param
                            ).data(),
                            self.parameters[]
                            .grads.unsafe_disjoint_imm_view[p_dt](param)
                            .data(),
                            self.parameters[]
                            .tensors.unsafe_disjoint_mut_view[p_dt](param)
                            .data(),
                            self.lr_f64,
                            self.momentum_f64,
                            self.dampening_f64,
                            self.weight_decay_f64,
                            self.nesterov,
                            is_first,
                        )
                    else:
                        _sgd_step_momentum[
                            p_dt,
                            acc_dt,
                            param.shape.num_elements(),
                            False,
                        ](
                            self.velocity.unsafe_disjoint_mut_view[acc_dt](
                                param
                            ).data(),
                            self.parameters[]
                            .grads.unsafe_disjoint_imm_view[p_dt](param)
                            .data(),
                            self.parameters[]
                            .tensors.unsafe_disjoint_mut_view[p_dt](param)
                            .data(),
                            self.lr_f64,
                            self.momentum_f64,
                            self.dampening_f64,
                            0.0,
                            self.nesterov,
                            is_first,
                        )
                else:
                    if self.weight_decay_f64 != 0.0:
                        _sgd_step_plain[
                            p_dt,
                            acc_dt,
                            param.shape.num_elements(),
                            param.weight_decay,
                        ](
                            self.parameters[]
                            .grads.unsafe_disjoint_imm_view[p_dt](param)
                            .data(),
                            self.parameters[]
                            .tensors.unsafe_disjoint_mut_view[p_dt](param)
                            .data(),
                            self.lr_f64,
                            self.weight_decay_f64,
                        )
                    else:
                        _sgd_step_plain[
                            p_dt,
                            acc_dt,
                            param.shape.num_elements(),
                            False,
                        ](
                            self.parameters[]
                            .grads.unsafe_disjoint_imm_view[p_dt](param)
                            .data(),
                            self.parameters[]
                            .tensors.unsafe_disjoint_mut_view[p_dt](param)
                            .data(),
                            self.lr_f64,
                            0.0,
                        )

    def allocate_velocity(mut self):
        comptime for i in range(len(Self.trainable_parameters)):
            comptime param = Self.trainable_parameters[i]
            comptime acc_dt = accum_dtype[param.dtype]()
            self.velocity.append_zero(param.shape, acc_dt, param)


def _scale_grad[
    p_dt: DType,
    acc_dt: DType,
    n: Int,
](g_data: MutPointer[Scalar[p_dt], _], scale_f64: Float64):
    comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
        var scale_a = Scalar[acc_dt](scale_f64)

        def v_scale[w: Int](j: Int) {imm g_data, imm scale_a}:
            var g = g_data.unsafe_load[width=w](j).cast[acc_dt]() * scale_a
            g_data.unsafe_store(j, g.cast[p_dt]())

        vectorize[nelts_of[acc_dt]()](n, v_scale)


def clip_grad_norm[
    g: Graph,
    trainable_parameters: List[Symbol] = get_trainable_parameters(g),
](
    mut parameters: Parameters,
    max_norm: Float64,
    norm_type: Float64 = 2.0,
) -> Float64:
    """Clip global gradient norm of trainable parameters in-place.

    Args:
        parameters: Model parameters whose gradients are clipped.
        max_norm: Maximum allowed norm of the gradients.
        norm_type: Order of the p-norm (`2.0` for L2, `inf` for L-infinity).

    Returns:
        Total unclipped norm of the trainable parameter gradients.
    """
    if max_norm < 0.0:
        abort("clip_grad_norm: max_norm must be non-negative")
    if norm_type <= 0.0:
        abort("clip_grad_norm: norm_type must be positive")

    var total_norm: Float64

    if isinf(norm_type):
        var max_val: Float64 = 0.0
        comptime for i in range(len(trainable_parameters)):
            comptime param = trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime n = param.shape.num_elements()
            comptime if p_dt.is_floating_point():
                var g_data = parameters.grads.unsafe_disjoint_imm_view[p_dt](
                    param
                ).data()
                for j in range(n):
                    var v = abs(Float64(g_data.unsafe_load(j)))
                    if v > max_val or v != v:
                        max_val = v
        total_norm = max_val
    elif norm_type == 2.0:
        var sum_sq: Float64 = 0.0
        comptime for i in range(len(trainable_parameters)):
            comptime param = trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime n = param.shape.num_elements()
            comptime if p_dt.is_floating_point():
                var g_data = parameters.grads.unsafe_disjoint_imm_view[p_dt](
                    param
                ).data()
                for j in range(n):
                    var v = Float64(g_data.unsafe_load(j))
                    sum_sq += v * v
        total_norm = sqrt(sum_sq)
    else:
        var sum_p: Float64 = 0.0
        comptime for i in range(len(trainable_parameters)):
            comptime param = trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime n = param.shape.num_elements()
            comptime if p_dt.is_floating_point():
                var g_data = parameters.grads.unsafe_disjoint_imm_view[p_dt](
                    param
                ).data()
                for j in range(n):
                    var v = abs(Float64(g_data.unsafe_load(j)))
                    sum_p += v**norm_type
        total_norm = sum_p ** (1.0 / norm_type)

    var clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        comptime for i in range(len(trainable_parameters)):
            comptime param = trainable_parameters[i]
            comptime p_dt = param.dtype
            comptime acc_dt = accum_dtype[p_dt]()
            comptime if p_dt.is_floating_point() and acc_dt.is_floating_point():
                # SAFETY: Each symbol is distinct and scaled sequentially.
                _scale_grad[p_dt, acc_dt, param.shape.num_elements()](
                    parameters.grads.unsafe_disjoint_mut_view[p_dt](
                        param
                    ).data(),
                    clip_coef,
                )

    return total_norm
