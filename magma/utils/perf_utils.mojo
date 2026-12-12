from std.time import monotonic as now

from magma.autograd.graph import Graph
from magma.autograd.node import Node


@inline(.nodebug)
def fit_string[num: Int](s: String) -> String:
    var s_len = s.byte_length()
    if s_len >= num:
        var out = String()
        var s_bytes = s.as_bytes()
        for i in range(num):
            out += String(chr(Int(s_bytes[i])))
        return out^
    return s + (" " * (num - s_len))


@inline(.nodebug)
def truncate_decimals[num: Int](s: String) -> String:
    var parts = s.split(".")
    var truncated = String(parts[0])

    if len(parts) > 1:
        var decimal_parts = String(parts[1]).split("e")
        truncated += "." + fit_string[num](String(decimal_parts[0]))

        if len(decimal_parts) > 1:
            truncated += "e" + String(decimal_parts[1])

    return truncated^


@fieldwise_init
struct PerfMetricsValues(Copyable, Movable):
    var node: Node
    var ns: Float64


struct PerfMetrics(Copyable, Movable):
    var forward_perf_metrics: List[PerfMetricsValues]
    var backward_perf_metrics: List[PerfMetricsValues]
    var epochs_forward: Int
    var epochs_backward: Int
    var start: Int

    def __init__(out self):
        self.forward_perf_metrics = List[PerfMetricsValues]()
        self.backward_perf_metrics = List[PerfMetricsValues]()
        self.epochs_forward = 0
        self.epochs_backward = 0
        self.start = 0

    def __init__(out self, graph: Graph):
        self.forward_perf_metrics = List[PerfMetricsValues](
            capacity=len(graph.nodes)
        )
        self.backward_perf_metrics = List[PerfMetricsValues](
            capacity=len(graph.nodes)
        )

        for i in range(len(graph.nodes)):
            self.forward_perf_metrics.append(
                PerfMetricsValues(graph.nodes[i].copy(), 0.0)
            )
            self.backward_perf_metrics.append(
                PerfMetricsValues(graph.nodes[i].copy(), 0.0)
            )

        self.epochs_forward = 0
        self.epochs_backward = 0
        self.start = 0

    def start_forward_pass(mut self):
        self.start = Int(now())

    def end_forward_pass(mut self, pos: Int):
        self.forward_perf_metrics[pos].ns += Float64(Int(now()) - self.start)
        self.epochs_forward += 1

    def start_backward_pass(mut self):
        self.start = Int(now())

    def end_backward_pass(mut self, pos: Int):
        self.backward_perf_metrics[pos].ns += Float64(Int(now()) - self.start)
        self.epochs_backward += 1

    def print_perf_metrics[
        type_part: String
    ](self, time_format: String = "ns", print_shape: Bool = False):
        comptime assert (
            type_part == "Forward" or type_part == "Backward"
        ), "Only 'Forward' or 'Backward' are accepted types."

        comptime is_forward = type_part == "Forward"

        ref metrics = (
            self.forward_perf_metrics if is_forward else self.backward_perf_metrics
        )
        var epochs = self.epochs_forward if is_forward else self.epochs_backward
        var size = len(metrics)
        var total_time: Float64 = 0

        if size == 0:
            return

        if is_forward:
            print("\n\nForward pass performance metrics:")
        else:
            print("\n\nBackward pass performance metrics:")

        for i in range(size):
            total_time += metrics[i].ns

        var header = (
            fit_string[5]("Node")
            + "| "
            + fit_string[15]("Operator")
            + "| "
            + fit_string[20]("Time [" + time_format + "]")
            + "| "
            + fit_string[20]("Percentage [%]")
        )

        if print_shape:
            header += "| " + fit_string[70](
                "Shape\t <out> = OP( <in1>, <in2>, <in3> )"
            )

        print(header)
        print("-" * header.byte_length())

        for i in range(size):
            ref value = metrics[i]
            var time = value.ns / Float64(epochs)

            if time_format == "ms":
                time /= 1e6
            elif time_format == "s":
                time /= 1e9

            var percentage = (value.ns / total_time) * 100.0

            var print_value = (
                fit_string[5](String(i))
                + "| "
                + fit_string[15](String(value.node.operator))
                + "| "
                + fit_string[20](truncate_decimals[4](String(time)))
                + "| "
                + fit_string[20](
                    truncate_decimals[3](String(percentage)) + " %"
                )
                + "| "
            )

            if print_shape:
                var shape_str = fit_string[15](
                    String(t"<{value.node.outputs[0].shape}>")
                )

                for j in range(1, len(value.node.outputs)):
                    shape_str += ", " + fit_string[15](
                        String(t"<{value.node.outputs[j].shape}>")
                    )

                shape_str += fit_string[7](" = OP(") + fit_string[15](
                    String(t"<{value.node.inputs[0].shape}>")
                )

                for j in range(1, len(value.node.inputs)):
                    shape_str += ", " + fit_string[15](
                        String(t"<{value.node.inputs[j].shape}>")
                    )

                shape_str += ")"

                print(print_value, end="")
                print(shape_str)
            else:
                print(print_value)

        if time_format == "ms":
            total_time /= 1e6
        elif time_format == "s":
            total_time /= 1e9

        print(t"\nTotal average {type_part} time: {total_time} {time_format}")

    def print_forward_perf_metrics(
        self, time_format: String = "ns", print_shape: Bool = False
    ):
        self.print_perf_metrics["Forward"](time_format, print_shape)

    def print_backward_perf_metrics(
        self, time_format: String = "ns", print_shape: Bool = False
    ):
        self.print_perf_metrics["Backward"](time_format, print_shape)
