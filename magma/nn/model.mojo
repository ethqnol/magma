from std.os import abort
from std.pathlib import Path
from std.sys.defines import get_defined_int

from magma import (
    Graph,
    ImmTensorView,
    OP,
    PARALLEL_ELEM_THRESHOLD,
    Symbol,
    Tensor,
    TensorInput,
    TensorShape,
    dtype,
)
from magma.autograd.ops import (
    ADD_LAYERNORM,
    ADD_RMSNORM,
    BATCHNORM2D,
    CAST,
    CROSS_ENTROPY_IDX,
    DROPOUT,
    EMBEDDING,
    FUSED_SOFTMAX,
    backward_op,
    forward_op,
)
from magma.utils.collection import Collection
from magma.utils.onnx_utils import export_onnx_model, load_onnx_model
from magma.utils.perf_utils import PerfMetrics
from magma.utils.safetensors import SafeTensorsFile, SafeTensorsWriter
from magma.utils.tensorutils import fill

from .initializers import initialize_tensor

comptime DEBUG = get_defined_int["DEBUG", 0]()


def dv_contains(dv: List[Symbol], symbol: Symbol) -> Bool:
    for i in range(len(dv)):
        if dv[i] == symbol:
            return True
    return False


def n_inference_nodes(g: Graph) -> Optional[Int]:
    """Return the last node index needed for forward inference."""
    for i in range(len(g.nodes) - 1, -1, -1):
        for j in range(len(g.nodes[i].outputs)):
            if dv_contains(g.outputs, g.nodes[i].outputs[j]):
                return i + 1
    return None


struct Parameters(Copyable, Movable):
    """Pre-allocated tensor and gradient `Collection` buffers for a `Model`."""

    var tensors: Collection
    var grads: Collection

    def __init__(out self):
        self.tensors = Collection()
        self.grads = Collection()


struct Model[
    g: Graph,
    default_dt: DType = dtype,
    n_inference_nodes: Optional[Int] = n_inference_nodes(g),
](Copyable, Movable):
    """Compiled execution and reverse-mode autograd engine for a static `Graph`.

    Unrolls forward and backward node dispatch at compile time, pre-allocates
    all tensor and gradient buffers once at construction, and tracks
    `training` mode and stochastic RNG state for layers such as `Dropout`.
    """

    var parameters: Parameters
    var perf_metrics: PerfMetrics
    var training: Bool
    var _last_forward_training: Bool
    var rng_state: UInt64

    def __init__(
        out self,
        inference_only: Bool = False,
        seed: UInt64 = 42,
        allocate_grads: Bool = True,
    ):
        self.parameters = Parameters()
        self.training = True
        self._last_forward_training = True
        self.rng_state = seed

        comptime if DEBUG == 1:
            self.perf_metrics = PerfMetrics(materialize[Self.g]())
        else:
            self.perf_metrics = PerfMetrics()

        self.allocate_tensor_memory()
        comptime if not Self.g.compile_stats.inference_only:
            if allocate_grads:
                self.allocate_grad_memory()

        if not inference_only and not Self.g.loss_out:
            print(
                "\n\n[WARNING]: No loss defined, model.forward()"
                " unavailable!\n\n"
            )
        if not Self.n_inference_nodes:
            print(
                "\n\n[WARNING]: No graph out defined, model.inference()"
                " unavailable!\n\n"
            )

    def train(mut self, mode: Bool = True):
        """Set the model to training mode (or eval mode when `mode=False`)."""
        self.training = mode

    def eval(mut self):
        """Set the model to evaluation mode."""
        self.training = False

    def is_training(self) -> Bool:
        """Return whether the model is currently in training mode."""
        return self.training

    def set_seed(mut self, seed: UInt64):
        """Reset the model's stochastic RNG seed (used by Dropout)."""
        self.rng_state = seed

    def forward[
        *Ts: TensorInput
    ](mut self, *t_inputs: *Ts) -> ImmTensorView[
        Self.default_dt, origin_of(self.parameters.tensors)
    ]:
        """Run the full forward graph including loss and return a loss view."""
        comptime assert Self.g.loss_dtype == Self.default_dt, (
            "Model.forward() DType mismatch: pass Model[g, <loss_dtype>]() or"
            " use forward_as[dt]()"
        )
        comptime assert t_inputs.__len__() == len(
            Self.g.inputs
        ), "Input count to Model.forward() does not match graph inputs"
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            comptime assert (
                Ts[i].ElementDType == in_sym.dtype
            ), "Input tensor DType does not match graph input symbol DType"
            self.parameters.tensors.copy_in(in_sym, t_inputs[i])

        self._execute_nodes[len(Self.g.nodes)]()

        if not Self.g.loss_out:
            abort("Model.forward() called without loss symbol defined")
        return self.parameters.tensors.view[Self.default_dt](
            Self.g.loss_out.value()
        )

    def forward_as[
        dt: DType, *Ts: TensorInput
    ](mut self, *t_inputs: *Ts) -> ImmTensorView[
        dt, origin_of(self.parameters.tensors)
    ]:
        """Run the full forward graph and return a loss view typed as `dt`."""
        comptime assert (
            Self.g.loss_dtype == dt
        ), "Model.forward_as[dt]() DType does not match graph loss DType"
        comptime assert t_inputs.__len__() == len(
            Self.g.inputs
        ), "Input count to Model.forward_as() does not match graph inputs"
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            comptime assert (
                Ts[i].ElementDType == in_sym.dtype
            ), "Input tensor DType does not match graph input symbol DType"
            self.parameters.tensors.copy_in(in_sym, t_inputs[i])

        self._execute_nodes[len(Self.g.nodes)]()

        if not Self.g.loss_out:
            abort("Model.forward_as() called without loss symbol defined")
        return self.parameters.tensors.view[dt](Self.g.loss_out.value())

    def inference[
        *Ts: TensorInput
    ](mut self, *t_inputs: *Ts) -> List[Tensor[Self.default_dt]]:
        comptime if not Self.n_inference_nodes:
            abort("Model.inference() called without graph outputs defined")
        comptime assert t_inputs.__len__() == len(
            Self.g.inputs
        ), "Input count to Model.inference() does not match graph inputs"
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            comptime assert (
                Ts[i].ElementDType == in_sym.dtype
            ), "Input tensor DType does not match graph input symbol DType"
            self.parameters.tensors.copy_in(in_sym, t_inputs[i])

        self._execute_nodes[Self.n_inference_nodes.value()]()

        var outputs = List[Tensor[Self.default_dt]]()
        comptime for i in range(len(Self.g.outputs)):
            comptime out_sym = Self.g.outputs[i]
            comptime assert out_sym.dtype == Self.default_dt, (
                "Model.inference() DType mismatch: pass Model[g,"
                " <out_dtype>()], inference_as[dt](), or run() +"
                " tensor[dt](sym)"
            )
            outputs.append(
                self.parameters.tensors.to_tensor[Self.default_dt](out_sym)
            )
        return outputs^

    def inference_as[
        dt: DType, *Ts: TensorInput
    ](mut self, *t_inputs: *Ts) -> List[Tensor[dt]]:
        comptime if not Self.n_inference_nodes:
            abort("Model.inference_as() called without graph outputs defined")
        comptime assert t_inputs.__len__() == len(
            Self.g.inputs
        ), "Input count to Model.inference_as() does not match graph inputs"
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            comptime assert (
                Ts[i].ElementDType == in_sym.dtype
            ), "Input tensor DType does not match graph input symbol DType"
            self.parameters.tensors.copy_in(in_sym, t_inputs[i])

        self._execute_nodes[Self.n_inference_nodes.value()]()

        var outputs = List[Tensor[dt]]()
        comptime for i in range(len(Self.g.outputs)):
            comptime out_sym = Self.g.outputs[i]
            comptime assert out_sym.dtype == dt, (
                "Model.inference_as[dt]() DType does not match output symbol"
                " DType"
            )
            outputs.append(self.parameters.tensors.to_tensor[dt](out_sym))
        return outputs^

    def run[*Ts: TensorInput](mut self, *t_inputs: *Ts):
        """Execute graph forward pass for arbitrary-dtype outputs."""
        comptime assert t_inputs.__len__() == len(
            Self.g.inputs
        ), "Input count to Model.run() does not match graph inputs"
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            comptime assert (
                Ts[i].ElementDType == in_sym.dtype
            ), "Input tensor DType does not match graph input symbol DType"
            self.parameters.tensors.copy_in(in_sym, t_inputs[i])

        comptime num_nodes = (
            Self.n_inference_nodes.value() if Self.n_inference_nodes else len(
                Self.g.nodes
            )
        )
        self._execute_nodes[num_nodes]()

    def tensor[
        dt: DType = Self.default_dt
    ](self, sym: Symbol) -> ImmTensorView[
        dt, origin_of(self.parameters.tensors)
    ]:
        """Return an immutable view of a symbol's stored tensor."""
        return self.parameters.tensors.view[dt](sym)

    def grad[
        dt: DType = Self.default_dt
    ](self, sym: Symbol) -> ImmTensorView[dt, origin_of(self.parameters.grads)]:
        """Return an immutable view of a symbol's stored gradient."""
        return self.parameters.grads.view[dt](sym)

    def _execute_nodes[num_nodes: Int](mut self):
        self._last_forward_training = self.training
        comptime for i in range(num_nodes):
            comptime op = Self.g.nodes[i].operator
            comptime attrs = Self.g.nodes[i].attributes

            comptime if DEBUG == 1:
                self.perf_metrics.start_forward_pass()

            comptime if op.dynamic:
                comptime dyn_dt = Self.g.nodes[i].inputs[0].dtype
                forward_op[dyn_dt, op, attrs](
                    materialize[Self.g.nodes[i].inputs](),
                    materialize[Self.g.nodes[i].outputs](),
                    self.parameters,
                )
            elif op == OP.CAST:
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime out = Self.g.nodes[i].outputs[0]
                # SAFETY: `out` and `t1` are distinct symbols in `tensors`.
                CAST.forward[t1.shape](
                    self.parameters.tensors.unsafe_disjoint_mut_view[out.dtype](
                        out
                    ),
                    self.parameters.tensors.unsafe_disjoint_imm_view[t1.dtype](
                        t1
                    ),
                )
            elif op == OP.EMBEDDING:
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime t2 = Self.g.nodes[i].inputs[1]
                comptime out = Self.g.nodes[i].outputs[0]
                comptime F = t1.dtype
                comptime I = t2.dtype
                comptime if (
                    F.is_floating_point() and I.is_integral() and out.dtype == F
                ):
                    # SAFETY: `out`, `t1`, and `t2` are distinct symbols.
                    EMBEDDING.forward[t1.shape, t2.shape](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](t1),
                        self.parameters.tensors.unsafe_disjoint_imm_view[I](t2),
                    )
                else:
                    comptime assert False, (
                        "OP.EMBEDDING requires floating weight and integral"
                        " indices"
                    )
            elif op == OP.CROSS_ENTROPY_IDX:
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime t2 = Self.g.nodes[i].inputs[1]
                comptime out = Self.g.nodes[i].outputs[0]
                comptime F = t1.dtype
                comptime I = t2.dtype
                comptime if (
                    F.is_floating_point() and I.is_integral() and out.dtype == F
                ):
                    # SAFETY: `out`, `t1`, and `t2` are distinct symbols.
                    CROSS_ENTROPY_IDX.forward[t1.shape, t2.shape](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](t1),
                        self.parameters.tensors.unsafe_disjoint_imm_view[I](t2),
                    )
                else:
                    comptime assert False, (
                        "OP.CROSS_ENTROPY_IDX requires floating logits and"
                        " integral targets"
                    )
            elif op == OP.DROPOUT:
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime out = Self.g.nodes[i].outputs[0]
                comptime mask = Self.g.nodes[i].outputs[1]
                comptime F = t1.dtype
                comptime if F.is_floating_point() and out.dtype == F:
                    # SAFETY: `out`, `mask`, and `t1` are distinct symbols.
                    DROPOUT.forward[t1.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_mut_view[
                            DType.bool
                        ](mask),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](t1),
                        self.training,
                        self.rng_state,
                    )
                else:
                    comptime assert (
                        False
                    ), "OP.DROPOUT requires a floating-point input tensor"
            elif op == OP.BATCHNORM2D:
                comptime x = Self.g.nodes[i].inputs[0]
                comptime w = Self.g.nodes[i].inputs[1]
                comptime b = Self.g.nodes[i].inputs[2]
                comptime rm = Self.g.nodes[i].inputs[3]
                comptime rv = Self.g.nodes[i].inputs[4]
                comptime y = Self.g.nodes[i].outputs[0]
                comptime sm = Self.g.nodes[i].outputs[1]
                comptime si = Self.g.nodes[i].outputs[2]
                comptime F = x.dtype
                comptime S_DT = sm.dtype
                comptime if F.is_floating_point() and S_DT.is_floating_point():
                    # SAFETY: all input/output symbols are distinct.
                    BATCHNORM2D.forward[x.shape, w.shape, b.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](y),
                        self.parameters.tensors.unsafe_disjoint_mut_view[S_DT](
                            sm
                        ),
                        self.parameters.tensors.unsafe_disjoint_mut_view[S_DT](
                            si
                        ),
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](rm),
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](rv),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](x),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](w),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](b),
                        self.training,
                    )
                else:
                    comptime assert (
                        False
                    ), "OP.BATCHNORM2D requires floating-point tensors"
            elif op == OP.ADD_RMSNORM:
                comptime a = Self.g.nodes[i].inputs[0]
                comptime b = Self.g.nodes[i].inputs[1]
                comptime w = Self.g.nodes[i].inputs[2]
                comptime y = Self.g.nodes[i].outputs[0]
                comptime s = Self.g.nodes[i].outputs[1]
                comptime F = a.dtype
                comptime if F.is_floating_point():
                    # SAFETY: outputs `y`, `s` and inputs `a`, `b`, `w` are distinct.
                    ADD_RMSNORM.forward[a.shape, w.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](y),
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](s),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](a),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](b),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](w),
                    )
                else:
                    comptime assert (
                        False
                    ), "OP.ADD_RMSNORM requires a floating-point input tensor"
            elif op == OP.ADD_LAYERNORM:
                comptime a = Self.g.nodes[i].inputs[0]
                comptime b = Self.g.nodes[i].inputs[1]
                comptime w = Self.g.nodes[i].inputs[2]
                comptime bias = Self.g.nodes[i].inputs[3]
                comptime y = Self.g.nodes[i].outputs[0]
                comptime s = Self.g.nodes[i].outputs[1]
                comptime F = a.dtype
                comptime if F.is_floating_point():
                    # SAFETY: outputs `y`, `s` and inputs are distinct.
                    ADD_LAYERNORM.forward[a.shape, w.shape, bias.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](y),
                        self.parameters.tensors.unsafe_disjoint_mut_view[F](s),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](a),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](b),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](w),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](
                            bias
                        ),
                    )
                else:
                    comptime assert (
                        False
                    ), "OP.ADD_LAYERNORM requires a floating-point input tensor"
            else:
                comptime num_operands = len(Self.g.nodes[i].inputs)
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime out = Self.g.nodes[i].outputs[0]
                comptime op_dt = t1.dtype
                comptime assert (
                    out.dtype == op_dt
                ), "Operator output DType mismatch"

                comptime if num_operands == 1:
                    comptime is_view_alias = (
                        (op == OP.RESHAPE or op == OP.FLATTEN)
                        and Int(out.name) < len(Self.g.buffer_aliases)
                        and Self.g.buffer_aliases[Int(out.name)] >= 0
                        and Self.g.buffer_aliases[Int(out.name)]
                        == (
                            Self.g.buffer_aliases[Int(t1.name)] if (
                                Int(t1.name) < len(Self.g.buffer_aliases)
                                and Self.g.buffer_aliases[Int(t1.name)] >= 0
                            ) else Int(t1.name)
                        )
                    )
                    comptime if not is_view_alias:
                        # SAFETY: `out` and `t1` are distinct symbols in `tensors`.
                        forward_op[op, t1.shape, attrs](
                            self.parameters.tensors.unsafe_disjoint_mut_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                        )
                elif num_operands == 2:
                    comptime t2 = Self.g.nodes[i].inputs[1]
                    comptime assert (
                        t2.dtype == op_dt
                    ), "Binary operator operand DType mismatch"
                    # SAFETY: `out` is distinct from `t1` and `t2`.
                    forward_op[op, t1.shape, t2.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[op_dt](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[op_dt](
                            t1
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[op_dt](
                            t2
                        ),
                    )
                elif num_operands == 3:
                    comptime t2 = Self.g.nodes[i].inputs[1]
                    comptime t3 = Self.g.nodes[i].inputs[2]
                    comptime assert (
                        t2.dtype == op_dt and t3.dtype == op_dt
                    ), "Ternary operator operand DType mismatch"
                    # SAFETY: `out` is distinct from `t1`, `t2`, `t3`.
                    forward_op[op, t1.shape, t2.shape, t3.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[op_dt](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[op_dt](
                            t1
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[op_dt](
                            t2
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[op_dt](
                            t3
                        ),
                    )

            comptime if DEBUG == 1:
                self.perf_metrics.end_forward_pass(i)

    def backward[*Ts: TensorInput](mut self, *upper_grads: *Ts):
        """Main entrypoint of backward pass."""
        comptime assert not Self.g.compile_stats.inference_only, (
            "Model.backward() cannot be called on a Graph compiled with"
            " CompileOptions(inference_only=True)"
        )
        comptime if upper_grads.__len__() == 0:
            if Self.g.loss_out:
                comptime loss_dt = Self.g.loss_dtype
                fill(
                    self.parameters.grads.mut_view[loss_dt](
                        Self.g.loss_out.value()
                    ),
                    Scalar[loss_dt](1.0),
                )
        else:
            comptime last_node = Self.g.nodes[len(Self.g.nodes) - 1]
            comptime if (
                last_node.operator == OP.DROPOUT
                or last_node.operator == OP.BATCHNORM2D
            ):
                comptime assert (
                    upper_grads.__len__() == 1
                ), "Expected 1 upper grad for OP.DROPOUT/OP.BATCHNORM2D output!"
                comptime out_sym = last_node.outputs[0]
                comptime assert (
                    Ts[0].ElementDType == out_sym.dtype
                ), "Upper grad DType does not match output symbol DType"
                self.parameters.grads.copy_in(out_sym, upper_grads[0])
            elif (
                last_node.operator == OP.ADD_RMSNORM
                or last_node.operator == OP.ADD_LAYERNORM
            ):
                comptime assert (
                    upper_grads.__len__() == 1 or upper_grads.__len__() == 2
                ), "Expected 1 or 2 upper grads for fused ADD+NORM node!"
                comptime for i in range(upper_grads.__len__()):
                    comptime out_sym = last_node.outputs[i]
                    comptime assert (
                        Ts[i].ElementDType == out_sym.dtype
                    ), "Upper grad DType does not match output symbol DType"
                    self.parameters.grads.copy_in(out_sym, upper_grads[i])
            else:
                comptime node_outputs = last_node.outputs
                comptime n_node_outputs = len(node_outputs)
                comptime assert upper_grads.__len__() == n_node_outputs, (
                    "Number of upper grads does not match number of node"
                    " outputs!"
                )
                comptime for i in range(n_node_outputs):
                    comptime out_sym = node_outputs[i]
                    comptime assert (
                        Ts[i].ElementDType == out_sym.dtype
                    ), "Upper grad DType does not match output symbol DType"
                    self.parameters.grads.copy_in(out_sym, upper_grads[i])

        comptime for i in range(len(Self.g.nodes)):
            comptime reverse_i = len(Self.g.nodes) - i - 1
            comptime op = Self.g.nodes[reverse_i].operator
            comptime attrs = Self.g.nodes[reverse_i].attributes
            comptime num_operands = len(Self.g.nodes[reverse_i].inputs)

            comptime if DEBUG == 1:
                self.perf_metrics.start_backward_pass()

            comptime if op.dynamic:
                comptime for j in range(num_operands):
                    comptime in_sym = Self.g.nodes[reverse_i].inputs[j]
                    comptime if (
                        in_sym.trainable and in_sym.dtype.is_floating_point()
                    ):
                        # SAFETY: `in_sym` is distinct from `outputs` in `grads`.
                        backward_op[j, op, attrs](
                            materialize[Self.g.nodes[reverse_i].inputs](),
                            materialize[Self.g.nodes[reverse_i].outputs](),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                in_sym.dtype
                            ](in_sym),
                            self.parameters,
                        )
            elif op == OP.CAST:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime if (
                    t1.trainable
                    and t1.dtype.is_floating_point()
                    and out.dtype.is_floating_point()
                ):
                    # SAFETY: `out` and `t1` are distinct symbols in `grads`.
                    CAST.backward[out.shape, t1.shape](
                        self.parameters.grads.unsafe_disjoint_imm_view[
                            out.dtype
                        ](out),
                        self.parameters.grads.unsafe_disjoint_mut_view[
                            t1.dtype
                        ](t1),
                    )
            elif op == OP.DROPOUT:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime mask = Self.g.nodes[reverse_i].outputs[1]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime F = t1.dtype
                comptime if (
                    t1.trainable and F.is_floating_point() and out.dtype == F
                ):
                    # SAFETY: `out`, `mask`, and `t1` are distinct symbols.
                    DROPOUT.backward[out.shape, t1.shape, attrs](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](out),
                        self.parameters.tensors.unsafe_disjoint_imm_view[
                            DType.bool
                        ](mask),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](t1),
                        self._last_forward_training,
                    )
            elif op == OP.BATCHNORM2D:
                comptime x = Self.g.nodes[reverse_i].inputs[0]
                comptime w = Self.g.nodes[reverse_i].inputs[1]
                comptime b = Self.g.nodes[reverse_i].inputs[2]
                comptime y = Self.g.nodes[reverse_i].outputs[0]
                comptime sm = Self.g.nodes[reverse_i].outputs[1]
                comptime si = Self.g.nodes[reverse_i].outputs[2]
                comptime F = x.dtype
                comptime S_DT = sm.dtype
                comptime req_x = x.trainable and F.is_floating_point()
                comptime req_w = w.trainable and F.is_floating_point()
                comptime req_b = b.trainable and F.is_floating_point()

                comptime if (
                    req_x and F.is_floating_point() and S_DT.is_floating_point()
                ):
                    # SAFETY: `y`, `x`, `w`, `sm`, `si` are distinct symbols.
                    BATCHNORM2D.backward_dx[x.shape, w.shape, attrs](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](y),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](x),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](w),
                        self.parameters.tensors.unsafe_disjoint_imm_view[S_DT](
                            sm
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[S_DT](
                            si
                        ),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](x),
                        self._last_forward_training,
                    )
                comptime if (
                    (req_w or req_b)
                    and F.is_floating_point()
                    and S_DT.is_floating_point()
                ):
                    comptime dw_sym = w if req_w else y
                    comptime db_sym = b if (req_b and b != dw_sym) else y
                    # SAFETY: `y`, `x`, `sm`, `si`, `w`, `b` are distinct.
                    BATCHNORM2D.backward_params[req_w, req_b, x.shape](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](y),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](x),
                        self.parameters.tensors.unsafe_disjoint_imm_view[S_DT](
                            sm
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[S_DT](
                            si
                        ),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](
                            dw_sym
                        ),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](
                            db_sym
                        ),
                    )
            elif op == OP.EMBEDDING:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime t2 = Self.g.nodes[reverse_i].inputs[1]
                comptime F = t1.dtype
                comptime I = t2.dtype
                comptime if (
                    t1.trainable
                    and F.is_floating_point()
                    and I.is_integral()
                    and out.dtype == F
                ):
                    # SAFETY: `out`, `t2`, `t1` are distinct symbols.
                    EMBEDDING.backward[out.shape, t1.shape, t2.shape](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](out),
                        self.parameters.tensors.unsafe_disjoint_imm_view[I](t2),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](t1),
                    )
            elif op == OP.CROSS_ENTROPY_IDX:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime t2 = Self.g.nodes[reverse_i].inputs[1]
                comptime F = t1.dtype
                comptime I = t2.dtype
                comptime if (
                    t1.trainable
                    and F.is_floating_point()
                    and I.is_integral()
                    and out.dtype == F
                ):
                    # SAFETY: `out`, `t1`, `t2` are distinct symbols.
                    CROSS_ENTROPY_IDX.backward[out.shape, t1.shape, t2.shape](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](out),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](t1),
                        self.parameters.tensors.unsafe_disjoint_imm_view[I](t2),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](t1),
                    )
            elif op == OP.FUSED_SOFTMAX:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime F = t1.dtype
                comptime if t1.trainable and F.is_floating_point():
                    # SAFETY: `out` (`probs`) and `t1` are distinct symbols.
                    FUSED_SOFTMAX.backward[out.shape, t1.shape, attrs](
                        self.parameters.grads.unsafe_disjoint_imm_view[F](out),
                        self.parameters.tensors.unsafe_disjoint_imm_view[F](
                            out
                        ),
                        self.parameters.grads.unsafe_disjoint_mut_view[F](t1),
                    )
            elif op == OP.ADD_RMSNORM:
                comptime y = Self.g.nodes[reverse_i].outputs[0]
                comptime s = Self.g.nodes[reverse_i].outputs[1]
                comptime a = Self.g.nodes[reverse_i].inputs[0]
                comptime b = Self.g.nodes[reverse_i].inputs[1]
                comptime w = Self.g.nodes[reverse_i].inputs[2]
                comptime F = a.dtype
                comptime req_a = a.trainable and F.is_floating_point()
                comptime req_b = b.trainable and F.is_floating_point()
                comptime req_w = w.trainable and F.is_floating_point()
                comptime same_ab = a == b
                comptime D = a.shape[a.shape.rank() - 1]
                comptime N = a.shape.num_elements() // D
                comptime use_serial_fused = (
                    a.shape.num_elements() < PARALLEL_ELEM_THRESHOLD or N < 2
                )

                comptime if use_serial_fused:
                    comptime if (
                        req_a or req_b or req_w
                    ) and F.is_floating_point():
                        comptime ds_sym = s if (req_a or req_b) else y
                        comptime da_sym = a if req_a else ds_sym
                        comptime db_sym = b if (
                            req_b and not same_ab
                        ) else ds_sym
                        comptime dw_sym = w if req_w else y
                        # SAFETY: `y`, `s`, `a`, `b`, `w` are distinct
                        # (dummies only used when corresponding req_* is False).
                        ADD_RMSNORM.backward_all[
                            req_a,
                            req_b,
                            req_w,
                            same_ab,
                            a.shape,
                            w.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                ds_sym
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                w
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                da_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                db_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                dw_sym
                            ),
                        )
                else:
                    comptime if (req_a or req_b) and F.is_floating_point():
                        comptime da_sym = a if req_a else s
                        comptime db_sym = s if (same_ab or not req_b) else b
                        # SAFETY: `y`, `s`, `a`, `b` are distinct (same_ab -> s dummy).
                        ADD_RMSNORM.backward_dx[
                            req_a, req_b, same_ab, a.shape, w.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                w
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                da_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                db_sym
                            ),
                        )
                    comptime if req_w and F.is_floating_point():
                        # SAFETY: `y`, `s`, `w` are distinct symbols.
                        ADD_RMSNORM.backward_dw[a.shape, w.shape, attrs](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                w
                            ),
                        )
            elif op == OP.ADD_LAYERNORM:
                comptime y = Self.g.nodes[reverse_i].outputs[0]
                comptime s = Self.g.nodes[reverse_i].outputs[1]
                comptime a = Self.g.nodes[reverse_i].inputs[0]
                comptime b = Self.g.nodes[reverse_i].inputs[1]
                comptime w = Self.g.nodes[reverse_i].inputs[2]
                comptime bias = Self.g.nodes[reverse_i].inputs[3]
                comptime F = a.dtype
                comptime req_a = a.trainable and F.is_floating_point()
                comptime req_b = b.trainable and F.is_floating_point()
                comptime req_w = w.trainable and F.is_floating_point()
                comptime req_bias = bias.trainable and F.is_floating_point()
                comptime same_ab = a == b
                comptime D = a.shape[a.shape.rank() - 1]
                comptime N = a.shape.num_elements() // D
                comptime use_serial_fused = (
                    a.shape.num_elements() < PARALLEL_ELEM_THRESHOLD or N < 2
                )

                comptime if use_serial_fused:
                    comptime if (
                        req_a or req_b or req_w or req_bias
                    ) and F.is_floating_point():
                        comptime ds_sym = s if (req_a or req_b) else y
                        comptime da_sym = a if req_a else ds_sym
                        comptime db_sym = b if (
                            req_b and not same_ab
                        ) else ds_sym
                        comptime dw_sym = w if req_w else y
                        comptime dbias_sym = bias if (
                            req_bias and bias != dw_sym
                        ) else y
                        # SAFETY: `y`, `s`, `a`, `b`, `w`, `bias` are distinct
                        # (dummies only used when corresponding req_* is False).
                        ADD_LAYERNORM.backward_all[
                            req_a,
                            req_b,
                            req_w,
                            req_bias,
                            same_ab,
                            a.shape,
                            w.shape,
                            bias.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                ds_sym
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                w
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                da_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                db_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                dw_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                dbias_sym
                            ),
                        )
                else:
                    comptime if (req_a or req_b) and F.is_floating_point():
                        comptime da_sym = a if req_a else s
                        comptime db_sym = s if (same_ab or not req_b) else b
                        # SAFETY: `y`, `s`, `a`, `b` are distinct (same_ab -> s dummy).
                        ADD_LAYERNORM.backward_dx[
                            req_a, req_b, same_ab, a.shape, w.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                w
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                da_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                db_sym
                            ),
                        )
                    comptime if (req_w or req_bias) and F.is_floating_point():
                        comptime dw_sym = w if req_w else y
                        comptime dbias_sym = bias if (
                            req_bias and bias != dw_sym
                        ) else y
                        # SAFETY: `y`, `s`, `w`, `bias` are distinct symbols.
                        ADD_LAYERNORM.backward_params[
                            req_w,
                            req_bias,
                            a.shape,
                            w.shape,
                            bias.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[F](
                                y
                            ),
                            self.parameters.tensors.unsafe_disjoint_imm_view[F](
                                s
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                dw_sym
                            ),
                            self.parameters.grads.unsafe_disjoint_mut_view[F](
                                dbias_sym
                            ),
                        )
            else:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]
                comptime op_dt = t1.dtype

                comptime if num_operands == 1:
                    comptime if t1.trainable and t1.dtype.is_floating_point():
                        # SAFETY: `out` and `t1` are distinct symbols.
                        backward_op[0, op, out.shape, t1.shape, attrs](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t1),
                        )

                elif num_operands == 2:
                    comptime t2 = Self.g.nodes[reverse_i].inputs[1]

                    comptime if t1.trainable and t1.dtype.is_floating_point():
                        # SAFETY: `out`, `t1`, `t2` grads/tensors are disjoint.
                        backward_op[
                            0, op, out.shape, t1.shape, t2.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t2),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t1),
                        )

                    comptime if t2.trainable and t2.dtype.is_floating_point():
                        # SAFETY: `out`, `t1`, `t2` grads/tensors are disjoint.
                        backward_op[
                            1, op, out.shape, t1.shape, t2.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t2),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t2),
                        )

                elif num_operands == 3:
                    comptime t2 = Self.g.nodes[reverse_i].inputs[1]
                    comptime t3 = Self.g.nodes[reverse_i].inputs[2]

                    comptime if t1.trainable and t1.dtype.is_floating_point():
                        # SAFETY: `out` and `t1`..`t3` symbols are distinct.
                        backward_op[
                            0,
                            op,
                            out.shape,
                            t1.shape,
                            t2.shape,
                            t3.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t1),
                        )

                    comptime if t2.trainable and t2.dtype.is_floating_point():
                        # SAFETY: `out` and `t1`..`t3` symbols are distinct.
                        backward_op[
                            1,
                            op,
                            out.shape,
                            t1.shape,
                            t2.shape,
                            t3.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t2),
                        )

                    comptime if t3.trainable and t3.dtype.is_floating_point():
                        # SAFETY: `out` and `t1`..`t3` symbols are distinct.
                        backward_op[
                            2,
                            op,
                            out.shape,
                            t1.shape,
                            t2.shape,
                            t3.shape,
                            attrs,
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                op_dt
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                op_dt
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                op_dt
                            ](t3),
                        )

            comptime if DEBUG == 1:
                self.perf_metrics.end_backward_pass(i)

    def allocate_tensor_memory(mut self):
        var g_rt = materialize[Self.g]()

        for i in range(len(g_rt.inputs)):
            var sym = g_rt.inputs[i]
            self.parameters.tensors.append_zero(sym.shape, sym.dtype, sym)

        comptime for i in range(len(Self.g.params)):
            comptime p = Self.g.params.symbols[i]
            comptime p_dt = p.dtype
            ref p_init = g_rt.params.values[i]

            if p_init.initializer:
                var par = initialize_tensor[p_dt](
                    shape=p.shape,
                    type=p_init.initializer.value().to_string(),
                    data=p_init.float_data.copy().or_else(List[Float64]()),
                )
                self.parameters.tensors.append(par, p)
            elif p_init.has_data():
                var par = g_rt.params.get_tensor[p_dt](i)
                self.parameters.tensors.append(par, p)
            else:
                self.parameters.tensors.append_zero(p.shape, p_dt, p)

        var n_aliases = len(g_rt.buffer_aliases)
        for i in range(len(g_rt.nodes)):
            for j in range(len(g_rt.nodes[i].outputs)):
                var out = g_rt.nodes[i].outputs[j]
                var oid = Int(out.name)
                if oid < n_aliases and g_rt.buffer_aliases[oid] >= 0:
                    self.parameters.tensors.alias_symbol_by_id(
                        out, UInt32(g_rt.buffer_aliases[oid])
                    )
                else:
                    self.parameters.tensors.append_zero(
                        out.shape, out.dtype, out
                    )

    def allocate_grad_memory(mut self):
        var g_rt = materialize[Self.g]()

        for i in range(len(g_rt.inputs)):
            var sym = g_rt.inputs[i]
            if sym.trainable and sym.dtype.is_floating_point():
                self.parameters.grads.append_zero(sym.shape, sym.dtype, sym)

        for i in range(len(g_rt.params)):
            var grad = g_rt.params.symbols[i]
            if grad.trainable and grad.dtype.is_floating_point():
                self.parameters.grads.append_zero(grad.shape, grad.dtype, grad)

        for i in range(len(g_rt.nodes)):
            for j in range(len(g_rt.nodes[i].outputs)):
                var out = g_rt.nodes[i].outputs[j]
                if out.trainable and out.dtype.is_floating_point():
                    self.parameters.grads.append_zero(out.shape, out.dtype, out)

    def print_perf_metrics(
        self, time_format: String = "ns", print_shape: Bool = False
    ):
        self.perf_metrics.print_forward_perf_metrics(time_format, print_shape)
        self.perf_metrics.print_backward_perf_metrics(time_format, print_shape)

    def save_safetensors(
        self,
        path: String,
        names: Optional[Dict[UInt32, String]] = None,
        metadata: Optional[Dict[String, String]] = None,
    ) raises:
        """Save model parameters to a `.safetensors` checkpoint file."""
        var g_rt = materialize[Self.g]()
        var writer: SafeTensorsWriter
        if metadata:
            writer = SafeTensorsWriter(metadata.value().copy())
        else:
            writer = SafeTensorsWriter()
        for i in range(len(g_rt.params)):
            var sym = g_rt.params.symbols[i]
            var key: String
            if names:
                var name_opt = names.value().get(sym.name)
                if not name_opt:
                    continue
                key = name_opt.value()
            else:
                if not sym.trainable:
                    continue
                key = "param_" + String(sym.name)
            writer.add_raw(
                key,
                sym.dtype,
                sym.shape,
                self.parameters.tensors.raw_bytes_ptr(sym),
                self.parameters.tensors.slot_nbytes(sym),
            )
        writer.save(path)

    def load_safetensors(
        mut self,
        path: String,
        names: Optional[Dict[UInt32, String]] = None,
        strict: Bool = True,
    ) raises:
        """Load model parameters from a `.safetensors` checkpoint file."""
        var g_rt = materialize[Self.g]()
        var sf = SafeTensorsFile.load(path)
        for i in range(len(g_rt.params)):
            var sym = g_rt.params.symbols[i]
            var key: String
            if names:
                var name_opt = names.value().get(sym.name)
                if not name_opt:
                    continue
                key = name_opt.value()
            else:
                if not sym.trainable:
                    continue
                key = "param_" + String(sym.name)
            if not sf.contains(key):
                if strict:
                    raise Error("Missing tensor in safetensors file: " + key)
                continue
            var meta = sf.meta(key)
            self.parameters.tensors.copy_raw_bytes_in(
                sym,
                sf.raw_ptr(key),
                meta.nbytes(),
                meta.dtype,
                meta.tensor_shape(),
            )

    def load_model_data(mut self, model_path: String):
        var path = Path(model_path)
        print("Loading model data from:", path)

        try:
            if path.suffix() == ".onnx":
                load_onnx_model(
                    model_path, self.parameters, materialize[Self.g]()
                )
            elif path.suffix() == ".safetensors":
                self.load_safetensors(model_path)
            else:
                print("Model file format not supported:", path.suffix())
        except e:
            print("Error loading model data:", e)

    def export_model(mut self, model_path: String):
        var path = Path(model_path)
        print("Exporting model to:", path)

        try:
            if path.suffix() == ".onnx":
                export_onnx_model(
                    model_path, self.parameters, materialize[Self.g]()
                )
            elif path.suffix() == ".safetensors":
                self.save_safetensors(model_path)
            else:
                print("Model file format not supported:", path.suffix())
        except e:
            print("Error exporting model:", e)
