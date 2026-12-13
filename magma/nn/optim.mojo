from std.algorithm.functional import vectorize
from std.math import sqrt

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
    var parameters: MutPointer[Parameters, Self.origin]

    var lr_f64: Float64
    var beta1_f64: Float64
    var beta2_f64: Float64
    var epsilon_f64: Float64
    var iter: Int

    var rms_grads: Collection
    var momentum_grads: Collection

    def __init__(
        out self,
        ref[Self.origin] parameters: Parameters,
        lr: Float64 = 0.001,
        beta1: Float64 = 0.9,
        beta2: Float64 = 0.999,
        epsilon: Float64 = 1e-8,
    ):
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
