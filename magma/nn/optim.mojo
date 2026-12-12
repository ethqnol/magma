from std.algorithm.functional import vectorize
from std.math import sqrt
from max.algorithm import parallelize

from magma import Graph, Symbol, Tensor, TensorShape, dtype, nelts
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
        if g.params.symbols[i].trainable:
            trainable_parameters.append(g.params.symbols[i])

    return trainable_parameters^


struct Adam[
    origin: MutOrigin,
    //,
    g: Graph,
    trainable_parameters: List[Symbol] = get_trainable_parameters(g),
](Copyable, Movable, Optimizer):
    var parameters: MutPointer[Parameters, Self.origin]

    var lr: Scalar[dtype]
    var beta1: Scalar[dtype]
    var beta2: Scalar[dtype]
    var beta1_f64: Float64
    var beta2_f64: Float64
    var epsilon: Scalar[dtype]
    var iter: Int

    var rms_grads: Collection
    var momentum_grads: Collection

    def __init__(
        out self,
        ref[Self.origin] parameters: Parameters,
        lr: Scalar[dtype] = 0.001,
        beta1: Float64 = 0.9,
        beta2: Float64 = 0.999,
        epsilon: Scalar[dtype] = 1e-8,
    ):
        self.parameters = Pointer(to=parameters)

        self.lr = lr
        self.beta1_f64 = beta1
        self.beta2_f64 = beta2
        self.beta1 = Scalar[dtype](beta1)
        self.beta2 = Scalar[dtype](beta2)
        self.epsilon = epsilon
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
        return self.lr

    def set_lr(mut self, lr: Scalar[dtype]):
        """Update the current learning rate."""
        self.lr = lr

    def zero_grad(mut self):
        """Set all gradients to zero."""
        self.parameters[].grads.set_zero()

    def step(mut self):
        """Update model parameters."""
        self.iter += 1

        var lr = self.lr
        var beta1 = self.beta1
        var beta2 = self.beta2
        var eps = self.epsilon
        var one_minus_b1 = Scalar[dtype](1.0 - self.beta1_f64)
        var one_minus_b2 = Scalar[dtype](1.0 - self.beta2_f64)
        var inv_bc1 = Scalar[dtype](1.0 / (1.0 - self.beta1_f64**self.iter))
        var inv_bc2 = Scalar[dtype](1.0 / (1.0 - self.beta2_f64**self.iter))

        var trainable_params = materialize[Self.trainable_parameters]()
        var tp_ptr = trainable_params.unsafe_ptr()

        var mom_col_ptr = self.momentum_grads.data.unsafe_ptr()
        var rms_col_ptr = self.rms_grads.data.unsafe_ptr()
        var grad_col_ptr = self.parameters[].grads.data.unsafe_ptr()
        var param_col_ptr = self.parameters[].tensors.data.unsafe_ptr()

        var mom_ptr_ref = Pointer(to=self.momentum_grads)
        var rms_ptr_ref = Pointer(to=self.rms_grads)
        var grad_ptr_ref = Pointer(to=self.parameters[].grads)
        var param_ptr_ref = Pointer(to=self.parameters[].tensors)

        def p_step(
            i: Int,
        ) {
            imm tp_ptr,
            imm mom_col_ptr,
            imm rms_col_ptr,
            imm grad_col_ptr,
            imm param_col_ptr,
            imm mom_ptr_ref,
            imm rms_ptr_ref,
            imm grad_ptr_ref,
            imm param_ptr_ref,
            imm lr,
            imm beta1,
            imm beta2,
            imm eps,
            imm one_minus_b1,
            imm one_minus_b2,
            imm inv_bc1,
            imm inv_bc2,
        }:
            var param = tp_ptr[unsafe_offset=i]
            var mom_idx = mom_ptr_ref[].get_index(param.name)
            var rms_idx = rms_ptr_ref[].get_index(param.name)
            var grad_idx = grad_ptr_ref[].get_index(param.name)
            var param_idx = param_ptr_ref[].get_index(param.name)

            var m_data = mom_col_ptr.unsafe_offset(mom_idx)[].data()
            var r_data = rms_col_ptr.unsafe_offset(rms_idx)[].data()
            var g_data = grad_col_ptr.unsafe_offset(grad_idx)[].data()
            var p_data = param_col_ptr.unsafe_offset(param_idx)[].data()

            def v_step[
                w: Int
            ](
                j: Int,
            ) {
                imm m_data,
                imm r_data,
                imm g_data,
                imm p_data,
                imm lr,
                imm beta1,
                imm beta2,
                imm eps,
                imm one_minus_b1,
                imm one_minus_b2,
                imm inv_bc1,
                imm inv_bc2,
            }:
                var momentum_grads = m_data.unsafe_load[width=w](j)
                var rms_grads = r_data.unsafe_load[width=w](j)
                var grads = g_data.unsafe_load[width=w](j)
                var params = p_data.unsafe_load[width=w](j)

                momentum_grads = beta1 * momentum_grads + one_minus_b1 * grads
                m_data.unsafe_store(j, momentum_grads)

                rms_grads = beta2 * rms_grads + one_minus_b2 * grads * grads
                r_data.unsafe_store(j, rms_grads)

                var m_hat = momentum_grads * inv_bc1
                var r_hat = rms_grads * inv_bc2

                params = params - lr * (m_hat / (sqrt(r_hat) + eps))
                p_data.unsafe_store(j, params)

            vectorize[nelts](param.shape.num_elements(), v_step)

        parallelize(p_step, len(trainable_params))
        _ = trainable_params^

    def allocate_rms_and_momentum(mut self):
        var trainable_params = materialize[Self.trainable_parameters]()
        for i in range(len(trainable_params)):
            var param = trainable_params[i]
            self.rms_grads.append(Tensor[dtype](param.shape), param)
            self.momentum_grads.append(Tensor[dtype](param.shape), param)
