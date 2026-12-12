from std.memory import bitcast
from std.sys.info import size_of
from std.utils.static_tuple import StaticTuple

comptime ScalarBytes = size_of[UInt64]()


struct Bytes[capacity: Int](Equatable, TrivialRegisterPassable, Writable):
    """Static sequence of bytes."""

    var data: StaticTuple[UInt8, Self.capacity]

    def __init__(out self):
        self.data = StaticTuple[UInt8, Self.capacity](0)

    def __init__(out self, s: String):
        var data = StaticTuple[UInt8, Self.capacity](0)
        var s_bytes = s.as_bytes()
        var copy_len = min(Self.capacity, len(s_bytes))
        for i in range(copy_len):
            data[i] = s_bytes[i]
        self.data = data

    @inline(.nodebug)
    def __len__(self) -> Int:
        return Self.capacity

    @inline(.nodebug)
    def __setitem__(mut self, index: Int, value: UInt8):
        self.data[index] = value

    @inline(.nodebug)
    def __getitem__(self, index: Int) -> UInt8:
        return self.data[index]

    @inline(.nodebug)
    def __eq__(self, other: Self) -> Bool:
        for i in range(Self.capacity):
            if self[i] != other[i]:
                return False
        return True

    @inline(.nodebug)
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def write_to(self, mut writer: Some[Writer]):
        var buf = List[UInt8]()
        for i in range(Self.capacity):
            var val = self[i]
            if val == 0:
                break
            buf.append(val)
        writer.write(String(unsafe_from_utf8=buf))


def scalar_to_bytes[
    dtype: DType, Size: Int = ScalarBytes
](value: Scalar[dtype]) -> Bytes[Size]:
    comptime assert Size >= ScalarBytes, "Size must be at least ScalarBytes"

    var bits = bitcast[DType.uint64](value.cast[expand_type[dtype]()]())
    var data = Bytes[Size]()

    for i in range(ScalarBytes):
        data[i] = UInt8((bits >> UInt64(i << 3)) & 0xFF)

    return data


def bytes_to_scalar[dtype: DType](data: Bytes) -> Scalar[dtype]:
    comptime assert (
        data.capacity >= ScalarBytes
    ), "Size must be at least ScalarBytes"

    var bits: UInt64 = 0

    for i in range(ScalarBytes):
        bits |= UInt64(data[i]) << UInt64(i << 3)

    return bitcast[expand_type[dtype]()](bits).cast[dtype]()


def expand_type[dtype: DType]() -> DType:
    comptime if dtype.is_floating_point():
        return DType.float64
    elif dtype.is_signed():
        return DType.int64
    elif dtype.is_integral():
        return DType.uint64
    else:
        comptime assert False, "Type must be numeric"
