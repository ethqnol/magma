from magma import Tensor, TensorShape, dtype

from .attributes import Attribute
from .symbol import Symbol


struct Param(Copyable, Movable, Writable):
    var float_data: Optional[List[Float64]]
    var int_data: Optional[List[Int64]]
    var initializer: Optional[Attribute]

    def __init__(out self):
        self.float_data = None
        self.int_data = None
        self.initializer = None

    def __init__[dt: DType](out self, data: List[Scalar[dt]]):
        self.initializer = None
        comptime if dt.is_floating_point():
            var buf = List[Float64](capacity=len(data))
            for i in range(len(data)):
                buf.append(Float64(data[i]))
            self.float_data = buf^
            self.int_data = None
        else:
            var buf = List[Int64](capacity=len(data))
            for i in range(len(data)):
                comptime if dt == DType.bool:
                    buf.append(Int64(1) if data[i] else Int64(0))
                else:
                    buf.append(Int64(data[i]))
            self.float_data = None
            self.int_data = buf^

    @staticmethod
    def scalar[dt: DType](data: Scalar[dt]) -> Self:
        var p = Self()
        comptime if dt.is_floating_point():
            var buf: List[Float64] = [Float64(data)]
            p.float_data = buf^
        else:
            var val: Int64
            comptime if dt == DType.bool:
                val = Int64(1) if data else Int64(0)
            else:
                val = Int64(data)
            var buf: List[Int64] = [val]
            p.int_data = buf^
        return p^

    def __init__(out self, initializer: String, *args: Float64):
        self.initializer = Attribute("initializer", initializer)
        var data = List[Float64](capacity=len(args))
        for arg in args:
            data.append(arg)
        self.float_data = data^
        self.int_data = None

    def __init__[
        dt: DType
    ](out self, initializer: String, *args: Scalar[dt]) where (
        dt != DType.float64
    ):
        self.initializer = Attribute("initializer", initializer)
        var data = List[Float64](capacity=len(args))
        for arg in args:
            data.append(Float64(arg))
        self.float_data = data^
        self.int_data = None

    def has_data(self) -> Bool:
        return Bool(self.float_data) or Bool(self.int_data)

    def __getitem__(self, i: Int) -> Optional[Scalar[dtype]]:
        if self.float_data:
            return Scalar[dtype](self.float_data.value()[i])
        if self.int_data:
            return Scalar[dtype](self.int_data.value()[i])
        return None

    def write_to(self, mut writer: Some[Writer]):
        if self.float_data:
            ref data = self.float_data.value()
            writer.write("[")
            for i in range(len(data)):
                writer.write(data[i])
                if i < len(data) - 1:
                    writer.write(", ")
            writer.write("]")
        elif self.int_data:
            ref data = self.int_data.value()
            writer.write("[")
            for i in range(len(data)):
                writer.write(data[i])
                if i < len(data) - 1:
                    writer.write(", ")
            writer.write("]")


struct ParamDict(Copyable, Movable, Sized):
    var symbols: List[Symbol]
    var values: List[Param]

    def __init__(out self):
        self.symbols = List[Symbol]()
        self.values = List[Param]()

    def put(mut self, param_id: Symbol, var value: Param = Param()):
        self.symbols.append(param_id)
        self.values.append(value^)

    def get_tensor[dt: DType = dtype](self, idx: Int) -> Tensor[dt]:
        # May only be called at runtime
        var t = Tensor[dt](self.symbols[idx].shape)
        var num = t.num_elements()
        ref p = self.values[idx]
        if p.float_data:
            ref fdata = p.float_data.value()
            for i in range(min(num, len(fdata))):
                comptime if dt == DType.bool:
                    t[i] = Scalar[dt](fdata[i] != 0.0)
                else:
                    t[i] = Scalar[dt](fdata[i])
        elif p.int_data:
            ref idata = p.int_data.value()
            for i in range(min(num, len(idata))):
                comptime if dt == DType.bool:
                    t[i] = Scalar[dt](idata[i] != 0)
                else:
                    t[i] = Scalar[dt](idata[i])
        return t^

    def __len__(self) -> Int:
        return len(self.symbols)
