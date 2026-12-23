from std.os import abort
from std.python import Python

from magma import Tensor, TensorShape, dtype, seed

from .attributes import Attribute, AttributeVector
from .node import Node
from .ops import (
    OP,
    dynamic_result_shape,
    static_result_dtype,
    static_result_shape,
)
from .params import Param, ParamDict
from .passes.dce import run_compile_passes_parts
from .passes.types import CompileOptions, CompileStats
from .symbol import Symbol


struct Graph(Copyable, Movable):
    """Compile-time static computation graph builder.

    Build a `Graph` inside a `comptime` function using `input`, `param`,
    `Module` layers, and `magma.nn.functional` ops, then pass it to
    `Model[graph]()` to unroll execution and pre-allocate all buffers.
    """

    var inputs: List[Symbol]
    var params: ParamDict
    var nodes: List[Node]
    var outputs: List[Symbol]
    var loss_out: Optional[Symbol]
    var symbol_count: UInt32
    var default_dtype: DType
    var out_dtype: DType
    var loss_dtype: DType
    var compile_stats: CompileStats
    var buffer_aliases: List[Int]

    def __init__(out self, default_dtype: DType = dtype):
        self.inputs = List[Symbol]()
        self.params = ParamDict()
        self.nodes = List[Node]()
        self.outputs = List[Symbol]()
        self.loss_out = None
        self.symbol_count = 0
        self.default_dtype = default_dtype
        self.out_dtype = default_dtype
        self.loss_dtype = default_dtype
        self.compile_stats = CompileStats()
        self.buffer_aliases = List[Int]()

    def __init__(out self, *, deinit move: Self):
        self.inputs = move.inputs^
        self.params = move.params^
        self.nodes = move.nodes^
        self.outputs = move.outputs^
        self.loss_out = move.loss_out
        self.symbol_count = move.symbol_count
        self.default_dtype = move.default_dtype
        self.out_dtype = move.out_dtype
        self.loss_dtype = move.loss_dtype
        self.compile_stats = move.compile_stats
        self.buffer_aliases = move.buffer_aliases^

    def create_symbol(
        mut self,
        shape: TensorShape,
        var data: Optional[Param] = None,
        trainable: Bool = False,
        is_input: Bool = False,
        weight_decay: Bool = True,
        dt: Optional[DType] = None,
    ) -> Symbol:
        var sym_dt = dt.or_else(self.default_dtype)
        var sym_trainable = trainable and sym_dt.is_floating_point()
        var symbol = Symbol(
            self.symbol_count, sym_dt, shape, sym_trainable, weight_decay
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

    def input(
        mut self,
        shape: TensorShape,
        trainable: Bool = False,
        dtype: Optional[DType] = None,
    ) -> Symbol:
        """Declare a graph input placeholder symbol.

        Args:
            shape: Static tensor shape of the input.
            trainable: Whether gradients should be accumulated into this input.
            dtype: Optional element dtype (defaults to `self.default_dtype`).

        Returns:
            Input `Symbol` registered in `self.inputs`.
        """
        return self.create_symbol(
            shape,
            trainable=trainable,
            is_input=True,
            weight_decay=False,
            dt=dtype,
        )

    def param(
        mut self,
        shape: TensorShape,
        var init: Param,
        trainable: Bool = True,
        weight_decay: Bool = True,
        dtype: Optional[DType] = None,
    ) -> Symbol:
        """Declare a graph parameter symbol with an initializer specification.

        Args:
            shape: Static tensor shape of the parameter.
            init: Initializer (`Param`) populated when `Model[graph]` allocates.
            trainable: Whether the parameter receives gradients and updates.
            weight_decay: Whether `AdamW`/`SGD` apply weight decay to it.
            dtype: Optional element dtype (defaults to `self.default_dtype`).

        Returns:
            Parameter `Symbol` registered in `self.params`.
        """
        return self.create_symbol(
            shape, init^, trainable, weight_decay=weight_decay, dt=dtype
        )

    def param(
        mut self,
        shape: TensorShape,
        trainable: Bool = True,
        weight_decay: Bool = True,
        dtype: Optional[DType] = None,
    ) -> Symbol:
        return self.create_symbol(
            shape, trainable=trainable, weight_decay=weight_decay, dt=dtype
        )

    def scalar[dt: DType](mut self, value: Scalar[dt]) -> Symbol:
        return self.create_symbol(
            TensorShape(1),
            Param.scalar(value),
            trainable=False,
            weight_decay=False,
            dt=dt,
        )

    def scalar(
        mut self, value: Float64, dtype: Optional[DType] = None
    ) -> Symbol:
        return self.create_symbol(
            TensorShape(1),
            Param.scalar(value),
            trainable=False,
            weight_decay=False,
            dt=dtype,
        )

    def constant[
        dt: DType
    ](mut self, shape: TensorShape, data: List[Scalar[dt]]) -> Symbol:
        return self.create_symbol(
            shape, Param(data), trainable=False, weight_decay=False, dt=dt
        )

    def cast(mut self, operand: Symbol, target_dtype: DType) -> Symbol:
        return self.op(
            OP.CAST,
            operand,
            attributes=AttributeVector(Attribute("dtype", target_dtype)),
        )

    def out(mut self, symbol: Symbol):
        if len(self.outputs) == 0:
            self.out_dtype = symbol.dtype
        self.outputs.append(symbol)

    def loss(mut self, symbol: Symbol):
        self.loss_dtype = symbol.dtype
        self.loss_out = symbol

    def op(
        mut self,
        op: OP,
        *operands: Symbol,
        attributes: AttributeVector = AttributeVector(),
    ) -> Symbol:
        var res_shape = static_result_shape(op, operands, attributes)
        var res_dt = static_result_dtype(op, operands, attributes)
        var res_trainable = (
            self.result_trainable(operands) and res_dt.is_floating_point()
        )
        var res = Symbol(
            self.symbol_count,
            res_dt,
            res_shape,
            res_trainable,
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
            self.scalar(operand_2, dtype=operand_1.dtype),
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
            self.scalar(operand_1, dtype=operand_2.dtype),
            operand_2,
            attributes=attributes,
        )

    def add(mut self, a: Symbol, b: Symbol) -> Symbol:
        """Append elementwise addition `a + b`."""
        return self.op(OP.ADD, a, b)

    def add(mut self, a: Symbol, b: Float64) -> Symbol:
        """Append elementwise addition `a + b` with scalar `b`."""
        return self.op(OP.ADD, a, b)

    def add(mut self, a: Float64, b: Symbol) -> Symbol:
        """Append elementwise addition `a + b` with scalar `a`."""
        return self.op(OP.ADD, a, b)

    def sub(mut self, a: Symbol, b: Symbol) -> Symbol:
        """Append elementwise subtraction `a - b`."""
        return self.op(OP.SUB, a, b)

    def sub(mut self, a: Symbol, b: Float64) -> Symbol:
        """Append elementwise subtraction `a - b` with scalar `b`."""
        return self.op(OP.SUB, a, b)

    def sub(mut self, a: Float64, b: Symbol) -> Symbol:
        """Append elementwise subtraction `a - b` with scalar `a`."""
        return self.op(OP.SUB, a, b)

    def mul(mut self, a: Symbol, b: Symbol) -> Symbol:
        """Append elementwise multiplication `a * b`."""
        return self.op(OP.MUL, a, b)

    def mul(mut self, a: Symbol, b: Float64) -> Symbol:
        """Append elementwise multiplication `a * b` with scalar `b`."""
        return self.op(OP.MUL, a, b)

    def mul(mut self, a: Float64, b: Symbol) -> Symbol:
        """Append elementwise multiplication `a * b` with scalar `a`."""
        return self.op(OP.MUL, a, b)

    def div(mut self, a: Symbol, b: Symbol) -> Symbol:
        """Append elementwise division `a / b`."""
        return self.op(OP.DIV, a, b)

    def div(mut self, a: Symbol, b: Float64) -> Symbol:
        """Append elementwise division `a / b` with scalar `b`."""
        return self.op(OP.DIV, a, b)

    def div(mut self, a: Float64, b: Symbol) -> Symbol:
        """Append elementwise division `a / b` with scalar `a`."""
        return self.op(OP.DIV, a, b)

    def neg(mut self, x: Symbol) -> Symbol:
        """Append elementwise negation `-x`."""
        return self.op(OP.MUL, x, -1.0)

    def abs(mut self, x: Symbol) -> Symbol:
        """Append elementwise absolute value `|x|`."""
        return self.op(OP.ABS, x)

    def create_symbols(
        mut self,
        shapes: List[TensorShape],
        trainable: Bool = False,
        dt: Optional[DType] = None,
    ) -> List[Symbol]:
        var sym_dt = dt.or_else(self.default_dtype)
        var sym_trainable = trainable and sym_dt.is_floating_point()
        var symbols = List[Symbol](capacity=len(shapes))

        for shape in shapes:
            symbols.append(
                Symbol(self.symbol_count, sym_dt, shape, sym_trainable)
            )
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

    def dropout(mut self, x: Symbol, p: Float64 = 0.5) -> Symbol:
        """Append an inverted dropout node with a saved boolean mask output."""
        if p < 0.0 or p > 1.0:
            abort("Graph.dropout: drop probability p must be in [0, 1]")
        var y = Symbol(
            self.symbol_count,
            x.dtype,
            x.shape,
            x.trainable and x.dtype.is_floating_point(),
        )
        self.symbol_count += 1
        var mask = Symbol(self.symbol_count, DType.bool, x.shape, False)
        self.symbol_count += 1
        var inputs: List[Symbol] = [x]
        var outputs: List[Symbol] = [y, mask]
        self.nodes.append(
            Node(
                OP.DROPOUT,
                inputs^,
                outputs^,
                AttributeVector(Attribute("p", p)),
            )
        )
        return y

    def batch_norm2d(
        mut self,
        x: Symbol,
        weight: Symbol,
        bias: Symbol,
        running_mean: Symbol,
        running_var: Symbol,
        momentum: Float64 = 0.1,
        eps: Float64 = 1e-5,
    ) -> Symbol:
        """Append a stateful BatchNorm2d node with saved stats outputs."""
        if x.shape.rank() != 4:
            abort("Graph.batch_norm2d: input must be 4D (N, C, H, W)")
        var C = x.shape[1]
        var ch_shape = TensorShape(C)
        if (
            weight.shape != ch_shape
            or bias.shape != ch_shape
            or running_mean.shape != ch_shape
            or running_var.shape != ch_shape
        ):
            abort("Graph.batch_norm2d: channel buffers must have shape (C,)")
        if (
            weight.dtype != x.dtype
            or bias.dtype != x.dtype
            or running_mean.dtype != x.dtype
            or running_var.dtype != x.dtype
        ):
            abort(
                "Graph.batch_norm2d: all tensor dtypes must match input dtype"
            )
        var req_y = (
            x.trainable or weight.trainable or bias.trainable
        ) and x.dtype.is_floating_point()
        var y = Symbol(self.symbol_count, x.dtype, x.shape, req_y)
        self.symbol_count += 1
        var save_dt = DType.float32 if (
            x.dtype == DType.float16 or x.dtype == DType.bfloat16
        ) else x.dtype
        var save_mean = Symbol(self.symbol_count, save_dt, ch_shape, False)
        self.symbol_count += 1
        var save_invstd = Symbol(self.symbol_count, save_dt, ch_shape, False)
        self.symbol_count += 1
        var inputs: List[Symbol] = [x, weight, bias, running_mean, running_var]
        var outputs: List[Symbol] = [y, save_mean, save_invstd]
        self.nodes.append(
            Node(
                OP.BATCHNORM2D,
                inputs^,
                outputs^,
                AttributeVector(
                    Attribute("momentum", momentum),
                    Attribute("eps", eps),
                ),
            )
        )
        return y

    def concat(mut self, *operands: Symbol, dim: Int = 0) -> Symbol:
        var attributes = AttributeVector(Attribute("dim", dim))
        var res_shape = dynamic_result_shape(OP.CONCAT, operands, attributes)[0]
        var res_shapes: List[TensorShape] = [res_shape]
        var res_dt = operands[0].dtype
        var res_symbols = self.create_symbols(
            res_shapes,
            self.result_trainable(operands) and res_dt.is_floating_point(),
            dt=res_dt,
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
        var trainable = operand.trainable and operand.dtype.is_floating_point()
        var result_symbols = self.create_symbols(
            res_shapes, trainable, dt=operand.dtype
        )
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

    def compile(mut self, options: CompileOptions = CompileOptions()):
        """Validate and optimize this graph in-place at compile time."""
        self.compile_stats = run_compile_passes_parts(
            self.nodes,
            self.params,
            self.inputs,
            self.outputs,
            self.loss_out,
            self.symbol_count,
            self.buffer_aliases,
            options,
        )
