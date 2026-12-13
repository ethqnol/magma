from std.os import abort
from std.pathlib import Path
from std.sys.defines import get_defined_int

from magma import Graph, ImmTensorView, Symbol, Tensor, TensorShape, dtype
from magma.autograd.ops import backward_op, forward_op
from magma.utils.collection import Collection
from magma.utils.onnx_utils import export_onnx_model, load_onnx_model
from magma.utils.perf_utils import PerfMetrics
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
    var tensors: Collection
    var grads: Collection

    def __init__(out self):
        self.tensors = Collection()
        self.grads = Collection()


struct Model[
    g: Graph,
    n_inference_nodes: Optional[Int] = n_inference_nodes(g),
](Copyable, Movable):
    var parameters: Parameters
    var perf_metrics: PerfMetrics

    def __init__(out self, inference_only: Bool = False):
        self.parameters = Parameters()

        comptime if DEBUG == 1:
            self.perf_metrics = PerfMetrics(materialize[Self.g]())
        else:
            self.perf_metrics = PerfMetrics()

        self.allocate_tensor_memory()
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

    def forward(
        mut self, *t_inputs: Tensor[dtype]
    ) -> ImmTensorView[dtype, origin_of(self.parameters.tensors)]:
        self.execute[len(Self.g.nodes)](t_inputs)

        if not Self.g.loss_out:
            abort("Model.forward() called without loss symbol defined")
        return self.parameters.tensors.view[dtype](Self.g.loss_out.value())

    def inference(mut self, *t_inputs: Tensor[dtype]) -> List[Tensor[dtype]]:
        comptime if not Self.n_inference_nodes:
            abort("Model.inference() called without graph outputs defined")

        self.execute[Self.n_inference_nodes.value()](t_inputs)

        var outputs = List[Tensor[dtype]]()
        comptime for i in range(len(Self.g.outputs)):
            comptime out_sym = Self.g.outputs[i]
            outputs.append(self.parameters.tensors.to_tensor[dtype](out_sym))
        return outputs^

    def execute[
        num_nodes: Int
    ](mut self, t_input: VariadicList[Tensor[dtype], ...]):
        comptime for i in range(len(Self.g.inputs)):
            comptime in_sym = Self.g.inputs[i]
            self.parameters.tensors.copy_in(in_sym, t_input[i])

        comptime for i in range(num_nodes):
            comptime op = Self.g.nodes[i].operator
            comptime attrs = Self.g.nodes[i].attributes

            comptime if DEBUG == 1:
                self.perf_metrics.start_forward_pass()

            comptime if op.dynamic:
                forward_op[op, attrs](
                    materialize[Self.g.nodes[i].inputs](),
                    materialize[Self.g.nodes[i].outputs](),
                    self.parameters,
                )
            else:
                comptime num_operands = len(Self.g.nodes[i].inputs)
                comptime t1 = Self.g.nodes[i].inputs[0]
                comptime out = Self.g.nodes[i].outputs[0]

                comptime if num_operands == 1:
                    # SAFETY: `out` and `t1` are distinct symbols in `tensors`.
                    forward_op[op, t1.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[dtype](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t1
                        ),
                    )
                elif num_operands == 2:
                    comptime t2 = Self.g.nodes[i].inputs[1]
                    # SAFETY: `out` is distinct from `t1` and `t2`.
                    forward_op[op, t1.shape, t2.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[dtype](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t1
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t2
                        ),
                    )
                elif num_operands == 3:
                    comptime t2 = Self.g.nodes[i].inputs[1]
                    comptime t3 = Self.g.nodes[i].inputs[2]
                    # SAFETY: `out` is distinct from `t1`, `t2`, `t3`.
                    forward_op[op, t1.shape, t2.shape, t3.shape, attrs](
                        self.parameters.tensors.unsafe_disjoint_mut_view[dtype](
                            out
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t1
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t2
                        ),
                        self.parameters.tensors.unsafe_disjoint_imm_view[dtype](
                            t3
                        ),
                    )

            comptime if DEBUG == 1:
                self.perf_metrics.end_forward_pass(i)

    def backward(mut self, *upper_grads: Tensor[dtype]):
        """Main entrypoint of backward pass."""
        if len(upper_grads) == 0:
            if Self.g.loss_out:
                fill(
                    self.parameters.grads.mut_view[dtype](
                        Self.g.loss_out.value()
                    ),
                    1.0,
                )
        else:
            comptime node_outputs = Self.g.nodes[len(Self.g.nodes) - 1].outputs
            comptime n_node_outputs = len(node_outputs)
            if len(upper_grads) != n_node_outputs:
                print(
                    "[WARNING] Number of upper grads does not match number of"
                    " node outputs!"
                )
            comptime for i in range(n_node_outputs):
                comptime out_sym = node_outputs[i]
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
                    comptime if Self.g.nodes[reverse_i].inputs[j].trainable:
                        comptime in_sym = Self.g.nodes[reverse_i].inputs[j]
                        # SAFETY: `in_sym` is distinct from `outputs` in `grads`.
                        backward_op[j, op, attrs](
                            materialize[Self.g.nodes[reverse_i].inputs](),
                            materialize[Self.g.nodes[reverse_i].outputs](),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](in_sym),
                            self.parameters,
                        )
            else:
                comptime out = Self.g.nodes[reverse_i].outputs[0]
                comptime t1 = Self.g.nodes[reverse_i].inputs[0]

                comptime if num_operands == 1:
                    comptime if t1.trainable:
                        # SAFETY: `out` and `t1` are distinct symbols.
                        backward_op[0, op, out.shape, t1.shape, attrs](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t1),
                        )

                elif num_operands == 2:
                    comptime t2 = Self.g.nodes[reverse_i].inputs[1]

                    comptime if t1.trainable:
                        # SAFETY: `out`, `t1`, `t2` grads/tensors are disjoint.
                        backward_op[
                            0, op, out.shape, t1.shape, t2.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t2),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t1),
                        )

                    comptime if t2.trainable:
                        # SAFETY: `out`, `t1`, `t2` grads/tensors are disjoint.
                        backward_op[
                            1, op, out.shape, t1.shape, t2.shape, attrs
                        ](
                            self.parameters.grads.unsafe_disjoint_imm_view[
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t2),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t2),
                        )

                elif num_operands == 3:
                    comptime t2 = Self.g.nodes[reverse_i].inputs[1]
                    comptime t3 = Self.g.nodes[reverse_i].inputs[2]

                    comptime if t1.trainable:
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
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t1),
                        )

                    comptime if t2.trainable:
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
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t2),
                        )

                    comptime if t3.trainable:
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
                                dtype
                            ](out),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t1),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t2),
                            self.parameters.tensors.unsafe_disjoint_imm_view[
                                dtype
                            ](t3),
                            self.parameters.grads.unsafe_disjoint_mut_view[
                                dtype
                            ](t3),
                        )

            comptime if DEBUG == 1:
                self.perf_metrics.end_backward_pass(i)

    def allocate_tensor_memory(mut self):
        var g_rt = materialize[Self.g]()

        for i in range(len(g_rt.inputs)):
            self.parameters.tensors.append(
                Tensor[dtype](g_rt.inputs[i].shape), g_rt.inputs[i]
            )

        for i in range(len(g_rt.params)):
            var p = g_rt.params.symbols[i]
            ref p_init = g_rt.params.values[i]

            var par: Tensor[dtype]
            if p_init.initializer:
                par = initialize_tensor(
                    shape=p.shape,
                    type=p_init.initializer.value().to_string(),
                    data=p_init.data.copy().or_else(List[Scalar[dtype]]()),
                )
            elif p_init.data:
                par = g_rt.params.get_tensor(i)
            else:
                par = Tensor[dtype](p.shape)

            self.parameters.tensors.append(par, p)

        for i in range(len(g_rt.nodes)):
            for j in range(len(g_rt.nodes[i].outputs)):
                self.parameters.tensors.append(
                    Tensor[dtype](g_rt.nodes[i].outputs[j].shape),
                    g_rt.nodes[i].outputs[j],
                )

    def allocate_grad_memory(mut self):
        var g_rt = materialize[Self.g]()

        for i in range(len(g_rt.inputs)):
            if g_rt.inputs[i].trainable:
                self.parameters.grads.append(
                    Tensor[dtype](g_rt.inputs[i].shape), g_rt.inputs[i]
                )

        for i in range(len(g_rt.params)):
            var grad = g_rt.params.symbols[i]
            if grad.trainable:
                self.parameters.grads.append(Tensor[dtype](grad.shape), grad)

        for i in range(len(g_rt.nodes)):
            for j in range(len(g_rt.nodes[i].outputs)):
                var out = g_rt.nodes[i].outputs[j]
                if out.trainable:
                    self.parameters.grads.append(Tensor[dtype](out.shape), out)

    def print_perf_metrics(
        self, time_format: String = "ns", print_shape: Bool = False
    ):
        self.perf_metrics.print_forward_perf_metrics(time_format, print_shape)
        self.perf_metrics.print_backward_perf_metrics(time_format, print_shape)

    def load_model_data(mut self, model_path: String):
        var path = Path(model_path)
        print("Loading model data from:", path)

        try:
            if path.suffix() == ".onnx":
                load_onnx_model(
                    model_path, self.parameters, materialize[Self.g]()
                )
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
            else:
                print("Model file format not supported:", path.suffix())
        except e:
            print("Error exporting model:", e)
