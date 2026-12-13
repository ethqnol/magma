from std.collections import Set
from std.pathlib import Path
from std.python import Python, PythonObject

from magma import dtype
from magma.autograd.attributes import Attribute, AttributeType
from magma.autograd.graph import Graph, Node
from magma.autograd.ops import OP
from magma.nn.model import Parameters
from magma.nn.tensor import Tensor, TensorShape

from .tensor_creation_utils import copy_np_data, to_numpy


def make_onnx_attribute(op: OP, attr: Attribute) raises -> PythonObject:
    var onnx_helper = Python.import_module("onnx.helper")

    var attr_name = String(attr.name)
    var attr_value: PythonObject

    if attr.type == AttributeType.FLOAT:
        attr_value = attr.to_scalar[DType.float64]()
    elif attr.type == AttributeType.INT:
        attr_value = attr.to_int()
    elif attr.type == AttributeType.STRING:
        attr_value = attr.to_string()
    elif attr.type == AttributeType.INTS:
        var temp = attr.to_shape()
        var shape = Python.list()
        for i in range(temp.rank()):
            shape.append(temp[i])
        attr_value = shape
    else:
        raise Error("Unsupported attribute type")

    if op == OP.CONV2D or op == OP.MAXPOOL2D:
        if attr_name == "dilation":
            attr_name = "dilations"
        elif attr_name == "kernel_size":
            attr_name = "kernel_shape"
        elif attr_name == "stride":
            attr_name = "strides"
        elif attr_name == "padding":
            attr_name = "pads"
        else:
            raise Error(t"Unsupported attribute name for operator {op}")

    if (op == OP.CONV2D or op == OP.MAXPOOL2D) and attr_name == "pads":
        attr_value.append(attr_value[0])
        attr_value.append(attr_value[1])

    return onnx_helper.make_attribute(attr_name, attr_value)


def make_onnx_operator_type(op_type: OP) raises -> String:
    if op_type == OP.ADD:
        return "Add"
    elif op_type == OP.SUB:
        return "Sub"
    elif op_type == OP.MUL:
        return "Mul"
    elif op_type == OP.DOT:
        return "MatMul"
    elif op_type == OP.DIV:
        return "Div"
    elif op_type == OP.EXP:
        return "Exp"
    elif op_type == OP.LOG:
        return "Log"
    elif op_type == OP.SUM:
        raise Error(
            t"{op_type} is not supported right now for conversion to onnx"
        )
    elif op_type == OP.MEAN:
        raise Error(
            t"{op_type} is not supported right now for conversion to onnx"
        )
    elif op_type == OP.MAX:
        raise Error(
            t"{op_type} is not supported right now for conversion to onnx"
        )
    elif op_type == OP.CONV2D:
        return "Conv"
    elif op_type == OP.MAXPOOL2D:
        return "MaxPool"
    elif op_type == OP.RELU:
        return "Relu"
    elif op_type == OP.TANH:
        return "Tanh"
    elif op_type == OP.SIGMOID:
        return "Sigmoid"
    elif op_type == OP.RESHAPE:
        return "Reshape"
    elif op_type == OP.TRANSPOSE:
        return "Transpose"
    elif op_type == OP.FLATTEN:
        return "Flatten"
    elif op_type == OP.SQUEEZE:
        return "Squeeze"
    elif op_type == OP.UNSQUEEZE:
        return "Unsqueeze"
    elif op_type == OP.CONCAT:
        return "Concat"
    elif op_type == OP.SPLIT:
        return "Split"
    elif op_type == OP.CLIP:
        return "Clip"
    elif op_type == OP.FMA:
        raise Error(t"{op_type} operator is not supported in onnx")
    else:
        raise Error(t"Unsupported operator type {op_type}")


# --- Loader and exporter ---
def load_onnx_model(
    model_path: Path, mut model_parameters: Parameters, g: Graph
) raises:
    var onnx = Python.import_module("onnx")
    var onnx_model = onnx.load(String(model_path))

    for i in range(len(onnx_model.graph.initializer)):
        var tensor = onnx_model.graph.initializer[i]

        if (
            tensor.data_type == onnx.TensorProto.FLOAT
            or tensor.data_type == onnx.TensorProto.INT32
            or tensor.data_type == onnx.TensorProto.INT64
        ):
            var data_np = onnx.numpy_helper.to_array(tensor)

            var temp = List[Int]()
            for j in range(len(data_np.shape)):
                temp.append(Int(py=data_np.shape[j]))
            var data_shape = TensorShape(temp)

            var model_tensor_shape = g.params.symbols[i].shape

            if data_shape != model_tensor_shape:
                var raise_error_flag = True
                if data_shape.rank() == model_tensor_shape.rank():
                    var count = 0
                    for j in range(model_tensor_shape.rank()):
                        if (
                            data_shape[data_shape.rank() - j - 1]
                            != model_tensor_shape[j]
                        ):
                            break
                        count += 1

                    if count == model_tensor_shape.rank():
                        print(t"Transposing tensor before copying {i}")
                        raise_error_flag = False
                        data_np = data_np.transpose()

                if raise_error_flag:
                    raise Error(
                        t"Shape mismatch for tensor {i}. Expected shape:"
                        t" {model_tensor_shape}, got shape: {data_shape}"
                    )

            copy_np_data(
                model_parameters.tensors.mut_view[dtype](g.params.symbols[i]),
                data_np,
            )
        else:
            raise Error("Unsupported data type")


def create_attributes_and_constant_inputs(
    node: Node, node_number: Int
) raises -> Tuple[List[PythonObject], List[PythonObject]]:
    var onnx = Python.import_module("onnx")
    var np = Python.import_module("numpy")

    var attributes = List[PythonObject]()
    var inputs = List[PythonObject]()

    def to_np_array(
        attr: Attribute, np: PythonObject, onnx: PythonObject
    ) raises -> PythonObject:
        if attr.type != AttributeType.INTS:
            raise Error("Attribute is not a shape")

        var shape = attr.to_shape()
        var values_np = Python.list()
        for j in range(shape.rank()):
            values_np.append(shape[j])

        var np_array = np.array(values_np, dtype=np.int64)
        return onnx.numpy_helper.from_array(np_array)

    for i in range(len(node.attributes)):
        var attr = node.attributes[i]

        if node.operator == OP.RESHAPE:
            if String(attr.name) == "shape":
                var outputs = Python.list(
                    String(t"{node.operator}_{attr.name}_{node_number}")
                )
                var temp_node = onnx.helper.make_node(
                    op_type="Constant",
                    inputs=Python.list(),
                    outputs=outputs,
                    value=to_np_array(attr, np, onnx),
                )
                inputs.append(temp_node)
        elif node.operator == OP.CLIP:
            if String(attr.name) == "min" or String(attr.name) == "max":
                var outputs = Python.list(
                    String(t"{node.operator}_{attr.name}_{node_number}")
                )
                var temp_node = onnx.helper.make_node(
                    op_type="Constant",
                    inputs=Python.list(),
                    outputs=outputs,
                    value=to_np_array(attr, np, onnx),
                )
                inputs.append(temp_node)
        elif node.operator == OP.SQUEEZE or node.operator == OP.UNSQUEEZE:
            if String(attr.name) == "dims":
                var outputs = Python.list(
                    String(t"{node.operator}_{attr.name}_{node_number}")
                )
                var temp_node = onnx.helper.make_node(
                    op_type="Constant",
                    inputs=Python.list(),
                    outputs=outputs,
                    value=to_np_array(attr, np, onnx),
                )
                inputs.append(temp_node)
        else:
            var attr_value = make_onnx_attribute(node.operator, attr)
            attributes.append(attr_value)

    return (attributes^, inputs^)


def export_onnx_model(
    model_path: Path, mut model_parameters: Parameters, g: Graph
) raises:
    var onnx = Python.import_module("onnx")
    var onnx_helper = Python.import_module("onnx.helper")

    var graph = onnx_helper.make_graph(
        nodes=Python.list(),
        name="magma_model",
        inputs=Python.list(),
        outputs=Python.list(),
        initializer=Python.list(),
        value_info=Python.list(),
    )

    var visited = Set[String]()

    for i in range(len(g.params.symbols)):
        var tensor = g.params.symbols[i]
        var tensor_np = to_numpy(model_parameters.tensors.view[dtype](tensor))

        var onnx_tensor_data = onnx_helper.make_tensor(
            name=String(tensor.name),
            data_type=onnx.TensorProto.FLOAT,
            dims=tensor_np.shape,
            vals=tensor_np,
        )

        graph.initializer.append(onnx_tensor_data)

    for i in range(len(g.nodes)):
        ref node = g.nodes[i]

        var op_type = make_onnx_operator_type(node.operator)
        var inputs = Python.list()
        var outputs = Python.list()
        var name = String(t"{node.operator}_node{i}")

        for j in range(len(node.inputs)):
            inputs.append(String(node.inputs[j].name))
        for j in range(len(node.outputs)):
            var out_name = String(node.outputs[j].name)
            outputs.append(out_name)

            if out_name not in visited:
                visited.add(out_name)
                var intermediate_tensor = node.outputs[j]
                var intermediate_shape = intermediate_tensor.shape

                var dtype_proto = onnx.TensorProto.FLOAT
                var shape = Python.list()
                for k in range(intermediate_shape.rank()):
                    shape.append(intermediate_shape[k])

                var onnx_output = onnx_helper.make_tensor_value_info(
                    out_name, dtype_proto, shape
                )
                graph.value_info.append(onnx_output)

        var attr_res = create_attributes_and_constant_inputs(node, i)
        ref attributes = attr_res[0]
        ref inputs_constant = attr_res[1]
        for j in range(len(inputs_constant)):
            inputs.append(inputs_constant[j].output[0])
            graph.node.append(inputs_constant[j])

        var onnx_node = onnx_helper.make_node(
            op_type,
            inputs,
            outputs,
            name,
        )
        for attribute in attributes:
            onnx_node.attribute.append(attribute)

        graph.node.append(onnx_node)

    for i in range(len(g.inputs)):
        var input_tensor = g.inputs[i]
        var input_shape = input_tensor.shape

        var name = String(input_tensor.name)
        var dtype_proto = onnx.TensorProto.FLOAT
        var shape = Python.list()
        for j in range(input_shape.rank()):
            shape.append(input_shape[j])

        var onnx_input = onnx_helper.make_tensor_value_info(
            name, dtype_proto, shape
        )
        graph.input.append(onnx_input)

    for i in range(len(g.outputs)):
        var output_tensor = g.outputs[i]
        var output_shape = output_tensor.shape

        var name = String(output_tensor.name)
        var dtype_proto = onnx.TensorProto.FLOAT
        var shape = Python.list()
        for j in range(output_shape.rank()):
            shape.append(output_shape[j])

        var onnx_output = onnx_helper.make_tensor_value_info(
            name, dtype_proto, shape
        )
        graph.output.append(onnx_output)

    var onnx_model = onnx_helper.make_model(graph, producer_name="magma")

    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, String(model_path))
