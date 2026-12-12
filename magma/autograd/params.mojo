from magma import Tensor, TensorShape, dtype

from .attributes import Attribute
from .symbol import Symbol


struct Param(Copyable, Movable, Writable):
    var data: Optional[List[Scalar[dtype]]]
    var initializer: Optional[Attribute]

    def __init__(out self):
        self.data = None
        self.initializer = None

    def __init__(out self, var data: List[Scalar[dtype]]):
        self.data = data^
        self.initializer = None

    def __init__(out self, data: Scalar[dtype]):
        var buf: List[Scalar[dtype]] = [data]
        self.data = buf^
        self.initializer = None

    def __init__(out self, initializer: String, *args: Scalar[dtype]):
        self.initializer = Attribute("initializer", initializer)
        var data = List[Scalar[dtype]]()
        for arg in args:
            data.append(arg)
        self.data = data^

    def __getitem__(self, i: Int) -> Optional[Scalar[dtype]]:
        if self.data:
            return self.data.value()[i]
        return None

    def write_to(self, mut writer: Some[Writer]):
        if self.data:
            ref data = self.data.value()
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

    def get_tensor(self, idx: Int) -> Tensor[dtype]:
        # May only be called at runtime
        var t = Tensor[dtype](self.symbols[idx].shape)
        var num = t.num_elements()
        for i in range(num):
            var val = self.values[idx][i]
            if val:
                t[i] = val.value()
        return t^

    def __len__(self) -> Int:
        return len(self.symbols)
