from std.utils.index import IndexList
from std.utils.static_tuple import StaticTuple

from magma.nn.tensor import MAX_RANK, Tensor, TensorShape
from magma.utils.bytes import Bytes, bytes_to_scalar, scalar_to_bytes

comptime MAX_ATTRS = 10
comptime MAX_NAME_CHARS = 16
comptime MAX_DATA_BYTES = 32


struct AttributeType(Equatable, TrivialRegisterPassable, Writable):
    comptime BOOL = AttributeType(0, "BOOL")
    comptime INT = AttributeType(1, "INT")
    comptime FLOAT = AttributeType(2, "FLOAT")
    comptime STRING = AttributeType(3, "STRING")
    comptime INTS = AttributeType(4, "INTS")
    comptime FLOATS = AttributeType(5, "FLOATS")

    var id: UInt8
    var name: Bytes[MAX_NAME_CHARS]

    def __init__(out self, id: UInt8, name: String):
        self.id = id
        self.name = Bytes[MAX_NAME_CHARS](name)

    def __init__(out self, type: DType):
        if type.is_floating_point():
            self = AttributeType.FLOAT
        elif type == DType.bool:
            self = AttributeType.BOOL
        else:
            self = AttributeType.INT

    def __eq__(self, other: Self) -> Bool:
        return self.id == other.id

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.name)


struct AttributeVector(Sized, TrivialRegisterPassable, Writable):
    var attributes: StaticTuple[Attribute, MAX_ATTRS]
    var size: Int

    def __init__(out self, *attributes: Attribute):
        self.attributes = StaticTuple[Attribute, MAX_ATTRS](Attribute("", ""))
        self.size = len(attributes)
        for i in range(self.size):
            self.attributes[i] = attributes[i]

    @inline(.nodebug)
    def __len__(self) -> Int:
        return self.size

    @inline(.nodebug)
    def __getitem__(self, index: Int) -> Attribute:
        return self.attributes[index]

    @inline(.nodebug)
    def __getitem__(self, index: StringLiteral) -> Optional[Attribute]:
        for i in range(self.size):
            if self.attributes[i].name == Bytes[MAX_NAME_CHARS](index):
                return self.attributes[i]
        return None

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")
        for i in range(self.size):
            writer.write(self.attributes[i])
            if i < self.size - 1:
                writer.write(", ")
        writer.write("]")


struct Attribute(TrivialRegisterPassable, Writable):
    var data_shape: IndexList[MAX_RANK]
    var name: Bytes[MAX_NAME_CHARS]
    var data: Bytes[MAX_DATA_BYTES]
    var type: AttributeType
    var size: Int

    def __init__(out self, name: String, value: String):
        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = Bytes[MAX_DATA_BYTES](value)
        self.type = AttributeType.STRING
        self.size = value.byte_length()

    def __init__(out self, name: String, value: TensorShape):
        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = Bytes[MAX_DATA_BYTES]()
        self.type = AttributeType.INTS
        self.size = value.rank()

        for i in range(self.size):
            self.data_shape[i] = value._shape[i]

    def __init__[N: Int](out self, name: String, value: IndexList[N]):
        comptime assert (
            N < MAX_RANK
        ), "Attribute rank must be less than MAX_RANK."

        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = Bytes[MAX_DATA_BYTES]()
        self.type = AttributeType.INTS
        self.size = N

        for i in range(self.size):
            self.data_shape[i] = value[i]

    def __init__(out self, name: String, value: List[Int]):
        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = Bytes[MAX_DATA_BYTES]()
        self.type = AttributeType.INTS
        self.size = len(value)

        for i in range(self.size):
            self.data_shape[i] = value[i]

    def __init__[N: Int](out self, name: String, value: StaticTuple[Int, N]):
        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = Bytes[MAX_DATA_BYTES]()
        self.type = AttributeType.INTS
        self.size = N

        for i in range(self.size):
            self.data_shape[i] = value[i]

    def __init__[dtype: DType](out self, name: String, value: Scalar[dtype]):
        comptime assert dtype.is_numeric(), "Attribute value must be numeric."

        self.data_shape = IndexList[MAX_RANK](0)
        self.name = Bytes[MAX_NAME_CHARS](name)
        self.data = scalar_to_bytes[dtype, MAX_DATA_BYTES](value)
        self.type = AttributeType(dtype)
        self.size = 1

    def __init__(out self, name: String, value: Int):
        self = Self(name, Int64(value))
        self.data_shape[0] = 1

    def __init__(out self, name: String, value: FloatLiteral):
        self = Self(name, Float64(value))
        self.data_shape[0] = 1

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Attribute(", self.name, ", ...)")

    @inline(.nodebug)
    def to_string(self) -> String:
        return String(self.data)

    @inline(.nodebug)
    def to_list(self) -> List[Int]:
        var result = List[Int]()

        for i in range(self.size):
            result.append(self.data_shape[i])

        return result^

    @inline(.nodebug)
    def to_shape(self) -> TensorShape:
        return TensorShape(rank=self.size, shape=self.data_shape)

    @inline(.nodebug)
    def to_static[N: Int](self) -> IndexList[N]:
        comptime assert (
            N < MAX_RANK
        ), "Attribute rank must be less than MAX_RANK."

        var result = IndexList[N](0)

        for i in range(N):
            result[i] = Int(self.data_shape[i])

        return result

    @inline(.nodebug)
    def to_scalar[dtype: DType](self) -> Scalar[dtype]:
        comptime assert dtype.is_numeric(), "Attribute value must be numeric."

        return bytes_to_scalar[dtype](self.data)

    @inline(.nodebug)
    def to_int(self) -> Int:
        return Int(self.to_scalar[DType.int64]())

    def json(self) -> String:
        var result = '{"name": "' + String(self.name) + '", '

        var type_str: String
        var value_str: String

        if self.type == AttributeType.STRING:
            type_str = "STRING"
            value_str = '"' + self.to_string() + '"'
        elif self.type == AttributeType.INTS:
            type_str = "INTS"

            var value_temp = self.to_shape()
            value_str = "["
            for i in range(value_temp.rank()):
                value_str += String(value_temp._shape[i])
                if i < value_temp.rank() - 1:
                    value_str += ", "
            value_str += "]"
        elif self.type == AttributeType.FLOAT:
            type_str = "FLOAT"
            value_str = String(self.to_scalar[DType.float64]())
        elif self.type == AttributeType.INT:
            type_str = "INT"
            value_str = String(self.to_int())
        else:
            type_str = "UNKNOWN"
            value_str = "UNKNOWN"

        result += '"type": "' + type_str + '", ' + '"value": ' + value_str

        return result + "}"
