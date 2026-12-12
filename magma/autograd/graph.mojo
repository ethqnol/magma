from std.python import Python

from magma import Tensor, TensorShape, dtype, seed

from .attributes import Attribute, AttributeVector
from .node import Node
from .ops import OP, dynamic_result_shape, static_result_shape
from .params import Param, ParamDict
from .symbol import Symbol


struct Graph(Copyable, Movable):
    var inputs: List[Symbol]
    var params: ParamDict
    var nodes: List[Node]
    var outputs: List[Symbol]
    var loss_out: Optional[Symbol]
    var symbol_count: UInt32

    def __init__(out self):
        self.inputs = List[Symbol]()
        self.params = ParamDict()
        self.nodes = List[Node]()
        self.outputs = List[Symbol]()
        self.loss_out = None
        self.symbol_count = 0

    def __init__(out self, *, deinit move: Self):
        self.inputs = move.inputs^
        self.params = move.params^
        self.nodes = move.nodes^
        self.outputs = move.outputs^
        self.loss_out = move.loss_out
        self.symbol_count = move.symbol_count

    def create_symbol(
        mut self,
        shape: TensorShape,
        var data: Optional[Param] = None,
        trainable: Bool = False,
        is_input: Bool = False,
        weight_decay: Bool = True,
    ) -> Symbol:
        var symbol = Symbol(
            self.symbol_count, dtype, shape, trainable, weight_decay
        )
        self.symbol_count += 1

        if is_input:
            self.inputs.append(symbol)
        else:
            if data:
                self.params.put(symbol, data.unsafe_take())
            else:
                self.params.put(symbol)

        return symbol

    def input(mut self, shape: TensorShape, trainable: Bool = False) -> Symbol:
        return self.create_symbol(
            shape, trainable=trainable, is_input=True, weight_decay=False
        )

    def param(
        mut self,
        shape: TensorShape,
        var init: Param,
        trainable: Bool = True,
        weight_decay: Bool = True,
    ) -> Symbol:
        return self.create_symbol(
            shape, init^, trainable, weight_decay=weight_decay
        )

    def param(
        mut self,
        shape: TensorShape,
        trainable: Bool = True,
        weight_decay: Bool = True,
    ) -> Symbol:
        return self.create_symbol(
            shape, trainable=trainable, weight_decay=weight_decay
        )

    def scalar(mut self, value: Scalar[dtype]) -> Symbol:
        return self.create_symbol(
            TensorShape(1), Param(value), trainable=False, weight_decay=False
        )

    def constant(
        mut self, shape: TensorShape, var data: List[Scalar[dtype]]
    ) -> Symbol:
        return self.create_symbol(
            shape, Param(data^), trainable=False, weight_decay=False
        )

    def out(mut self, symbol: Symbol):
        self.outputs.append(symbol)

    def loss(mut self, symbol: Symbol):
        self.loss_out = symbol

    def op(
        mut self,
        op: OP,
        *operands: Symbol,
        attributes: AttributeVector = AttributeVector(),
    ) -> Symbol:
        var res_shape = static_result_shape(op, operands, attributes)
        var res = Symbol(
            self.symbol_count,
            dtype,
            res_shape,
            self.result_trainable(operands),
        )
        self.symbol_count += 1

        var inputs = List[Symbol](capacity=len(operands))
        for operand in operands:
            inputs.append(operand)

        var outputs: List[Symbol] = [res]
        self.nodes.append(Node(op, inputs^, outputs^, attributes))
        return res

    def op(
        mut self,
        op: OP,
        operand_1: Symbol,
        operand_2: Float64,
        attributes: AttributeVector = AttributeVector(),
    ) -> Symbol:
        return self.op(
            op,
            operand_1,
            self.scalar(operand_2.cast[dtype]()),
            attributes=attributes,
        )

    def op(
        mut self,
        op: OP,
        operand_1: Float64,
        operand_2: Symbol,
        attributes: AttributeVector = AttributeVector(),
    ) -> Symbol:
        return self.op(
            op,
            self.scalar(operand_1.cast[dtype]()),
            operand_2,
            attributes=attributes,
        )

    def create_symbols(
        mut self, shapes: List[TensorShape], trainable: Bool = False
    ) -> List[Symbol]:
        var symbols = List[Symbol](capacity=len(shapes))

        for shape in shapes:
            symbols.append(Symbol(self.symbol_count, dtype, shape, trainable))
            self.symbol_count += 1

        return symbols^

    def add_node(
        mut self,
        op: OP,
        var inputs: List[Symbol],
        var outputs: List[Symbol],
        attributes: AttributeVector,
    ):
        self.nodes.append(Node(op, inputs^, outputs^, attributes))

    def concat(mut self, *operands: Symbol, dim: Int = 0) -> Symbol:
        var attributes = AttributeVector(Attribute("dim", dim))
        var res_shape = dynamic_result_shape(OP.CONCAT, operands, attributes)[0]
        var res_shapes: List[TensorShape] = [res_shape]
        var res_symbols = self.create_symbols(
            res_shapes, self.result_trainable(operands)
        )

        var operand_list = List[Symbol](capacity=len(operands))
        for operand in operands:
            operand_list.append(operand)

        var out_sym = res_symbols[0]
        self.add_node(OP.CONCAT, operand_list^, res_symbols^, attributes)
        return out_sym

    def split(
        mut self, operand: Symbol, sections: List[Int], dim: Int = 0
    ) -> List[Symbol]:
        var attributes = AttributeVector(
            Attribute("sections", TensorShape(sections)), Attribute("dim", dim)
        )
        var res_shapes = dynamic_result_shape(OP.SPLIT, operand, attributes)
        var trainable = operand.trainable
        var result_symbols = self.create_symbols(res_shapes, trainable)
        var op_inputs: List[Symbol] = [operand]
        self.add_node(OP.SPLIT, op_inputs^, result_symbols.copy(), attributes)
        return result_symbols^

    @staticmethod
    def result_trainable(operands: VariadicList[Symbol, ...]) -> Bool:
        for operand in operands:
            if operand.trainable:
                return True
        return False

    def json(self) -> String:
        var result: String = '{"graph_name": "magma", "nodes": ['
        for i in range(len(self.nodes)):
            result += self.nodes[i].json()
            if i < len(self.nodes) - 1:
                result += ", "
        result += '], "inputs": ['
        for i in range(len(self.inputs)):
            result += self.inputs[i].json()
            if i < len(self.inputs) - 1:
                result += ", "
        result += '], "outputs": ['
        for i in range(len(self.outputs)):
            result += self.outputs[i].json()
            if i < len(self.outputs) - 1:
                result += ", "
        if self.loss_out:
            result += '], "loss": ['
            result += self.loss_out.value().json()
        result += '], "params": ['
        for i in range(len(self.params)):
            result += self.params.symbols[i].json()
            if i < len(self.params) - 1:
                result += ", "
        result += "]}"
        return result

    def render(self, render_type: String = "node") raises:
        Python.add_to_path("./magma/utils")
        var renderer = Python.import_module("graph_render")
        var json = Python.import_module("json")
        _ = renderer.netron_render(json.loads(self.json()), render_type)

    def compile(mut self):
        pass
