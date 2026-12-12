from std.memory import unsafe_memset_zero
from std.testing import assert_true
from std.utils.index import IndexList

comptime MAX_RANK = 8


struct TensorShape(Equatable, TrivialRegisterPassable, Writable):
    var _rank: Int
    var _shape: IndexList[MAX_RANK]

    def __init__(out self, *shape: Int):
        self._rank = len(shape)
        self._shape = IndexList[MAX_RANK](0)
        for i in range(min(self._rank, MAX_RANK)):
            self._shape[i] = shape[i]

    def __init__(out self, shapes: VariadicList[Int, ...]):
        self._rank = len(shapes)
        self._shape = IndexList[MAX_RANK](0)
        for i in range(min(self._rank, MAX_RANK)):
            self._shape[i] = shapes[i]

    def __init__(out self, shape: List[Int]):
        self._rank = len(shape)
        self._shape = IndexList[MAX_RANK](0)
        for i in range(min(self._rank, MAX_RANK)):
            self._shape[i] = shape[i]

    def __init__[num: Int](out self, shape: IndexList[num]):
        self._rank = num
        self._shape = IndexList[MAX_RANK](0)
        for i in range(min(self._rank, MAX_RANK)):
            self._shape[i] = shape[i]

    def __init__(out self, rank: Int, shape: IndexList[MAX_RANK]):
        self._rank = rank
        self._shape = shape

    @inline(.nodebug)
    def __getitem__(self, index: Int) -> Int:
        return self._shape[index if index >= 0 else self._rank + index]

    @inline(.nodebug)
    def __setitem__(mut self, index: Int, value: Int):
        self._shape[index if index >= 0 else self._rank + index] = value

    @inline(.nodebug)
    def rank(self) -> Int:
        return self._rank

    def num_elements(self) -> Int:
        var result = 1
        for i in range(self._rank):
            result *= self._shape[i]
        return result

    def strides(self) -> IndexList[MAX_RANK]:
        var result = IndexList[MAX_RANK](0)
        if self._rank == 0:
            return result
        result[self._rank - 1] = 1
        for i in range(self._rank - 2, -1, -1):
            result[i] = result[i + 1] * self._shape[i + 1]
        return result

    def write_to(self, mut writer: Some[Writer]):
        writer.write("(")
        for i in range(self._rank):
            writer.write(self._shape[i])
            if i < self._rank - 1:
                writer.write(", ")
        writer.write(")")

    @inline(.nodebug)
    def __eq__(self, other: Self) -> Bool:
        if self.rank() != other.rank():
            return False
        for i in range(self.rank()):
            if self[i] != other[i]:
                return False
        return True

    @inline(.nodebug)
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def __contains__(self, value: Int) -> Bool:
        for i in range(self.rank()):
            if self[i] == value:
                return True
        return False

    def to_list(self) -> List[Int]:
        var result = List[Int]()
        for i in range(self.rank()):
            result.append(self[i])
        return result^


struct Tensor[dtype: DType](Copyable, Movable, Writable):
    var _data: List[Scalar[Self.dtype]]
    var _shape: TensorShape

    def __init__(out self, *dims: Int):
        self._shape = TensorShape(dims)
        self._data = List[Scalar[Self.dtype]](
            length=self._shape.num_elements(), fill=Scalar[Self.dtype](0)
        )

    def __init__(out self, shape: TensorShape):
        self._shape = shape
        self._data = List[Scalar[Self.dtype]](
            length=self._shape.num_elements(), fill=Scalar[Self.dtype](0)
        )

    def __init__(out self, shapes: VariadicList[Int, ...]):
        self._shape = TensorShape(shapes)
        self._data = List[Scalar[Self.dtype]](
            length=self._shape.num_elements(), fill=Scalar[Self.dtype](0)
        )

    def __init__(out self, *, copy: Self):
        self._data = copy._data.copy()
        self._shape = copy._shape

    def __init__(out self, *, deinit move: Self):
        self._data = move._data^
        self._shape = move._shape

    @inline(.nodebug)
    def __getitem__(self, index: Int) -> Scalar[Self.dtype]:
        return self._data[index]

    @inline(.nodebug)
    def __setitem__(mut self, index: Int, value: Scalar[Self.dtype]):
        self._data[index] = value

    @inline(.nodebug)
    def data(ref self) -> Pointer[Scalar[Self.dtype], origin_of(self._data)]:
        return self._data.unsafe_ptr()

    @inline(.nodebug)
    def shape(self) -> TensorShape:
        return self._shape

    @inline(.nodebug)
    def load[simd_width: Int](self, index: Int) -> SIMD[Self.dtype, simd_width]:
        return self._data.unsafe_ptr().unsafe_load[width=simd_width](index)

    @inline(.nodebug)
    def store[
        simd_width: Int
    ](mut self, index: Int, value: SIMD[Self.dtype, simd_width]):
        self._data.unsafe_ptr().unsafe_store(index, value)

    @inline(.nodebug)
    def strides(self) -> IndexList[MAX_RANK]:
        return self._shape.strides()

    @inline(.nodebug)
    def rank(self) -> Int:
        return self._shape.rank()

    @inline(.nodebug)
    def num_elements(self) -> Int:
        return self._shape.num_elements()

    @inline(.nodebug)
    def dim(self, index: Int) -> Int:
        return self._shape[index]

    @inline(.nodebug)
    def zero(mut self):
        unsafe_memset_zero(self._data.unsafe_ptr(), self.num_elements())

    @inline(.nodebug)
    def ireshape(mut self, new_shape: TensorShape) raises:
        assert_true(self.num_elements() == new_shape.num_elements())
        self._shape = new_shape

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")
        var n = self.num_elements()
        for i in range(n):
            writer.write(self[i])
            if i < n - 1:
                writer.write(", ")
        writer.write("]")
