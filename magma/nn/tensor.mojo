from std.algorithm.functional import vectorize
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.os import abort
from std.sys import size_of
from std.sys.info import simd_width_of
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


trait TensorInput:
    """Interface for tensor-like inputs accepted by Model forward/backward."""

    comptime ElementDType: DType

    def shape(self) -> TensorShape:
        ...

    def num_elements(self) -> Int:
        ...

    def copy_bytes_to(self, dst: MutPointer[UInt8, _]):
        ...


struct TensorView[mut: Bool, //, dtype: DType, origin: Origin[mut=mut]](
    ImplicitlyCopyable, TensorInput, Writable
):
    """Non-owning, origin-tracked typed view over contiguous tensor memory."""

    comptime ElementDType = Self.dtype

    var _ptr: Pointer[Scalar[Self.dtype], Self.origin]
    var _shape: TensorShape

    def __init__(
        out self,
        ptr: Pointer[Scalar[Self.dtype], Self.origin],
        shape: TensorShape,
    ):
        self._ptr = ptr
        self._shape = shape

    @implicit
    def __init__(out self, ref[Self.origin] t: Tensor[Self.dtype]):
        self._ptr = t._data.unsafe_ptr().unsafe_origin_cast[Self.origin]()
        self._shape = t._shape

    @implicit
    def __init__[
        mut_origin: MutOrigin, //
    ](
        out self: TensorView[Self.dtype, ImmOrigin(mut_origin)],
        other: TensorView[Self.dtype, mut_origin],
    ):
        self._ptr = other._ptr.as_imm()
        self._shape = other._shape

    @inline(.nodebug)
    def __getitem__(self, index: Int) -> Scalar[Self.dtype]:
        return self._ptr[unsafe_offset=index]

    @inline(.nodebug)
    def __setitem__(self, index: Int, value: Scalar[Self.dtype]) where Self.mut:
        self._ptr.unsafe_mut_cast[True]().unsafe_store(index, value)

    @inline(.nodebug)
    def data(self) -> Pointer[Scalar[Self.dtype], Self.origin]:
        return self._ptr

    @inline(.nodebug)
    def shape(self) -> TensorShape:
        return self._shape

    @inline(.nodebug)
    def load[simd_width: Int](self, index: Int) -> SIMD[Self.dtype, simd_width]:
        return self._ptr.unsafe_load[width=simd_width](index)

    @inline(.nodebug)
    def store[
        simd_width: Int
    ](self, index: Int, value: SIMD[Self.dtype, simd_width]) where Self.mut:
        self._ptr.unsafe_mut_cast[True]().unsafe_store(index, value)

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
    def as_span(self) -> Span[Scalar[Self.dtype], Self.origin]:
        """Return a zero-copy Span over this view's contiguous elements."""
        return Span(unsafe_ptr=self._ptr, length=self.num_elements())

    @inline(.nodebug)
    def copy_bytes_to(self, dst: MutPointer[UInt8, _]):
        unsafe_memcpy(
            dest=dst,
            src=self._ptr.as_imm().unsafe_bitcast[UInt8](),
            count=self.num_elements() * size_of[Scalar[Self.dtype]](),
        )

    def to_tensor(self) -> Tensor[Self.dtype]:
        var res = Tensor[Self.dtype](self._shape)
        unsafe_memcpy(
            dest=res.data(),
            src=self._ptr.as_imm(),
            count=self.num_elements(),
        )
        return res^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")
        var n = self.num_elements()
        for i in range(n):
            writer.write(self[i])
            if i < n - 1:
                writer.write(", ")
        writer.write("]")


comptime ImmTensorView[dtype: DType, origin: ImmOrigin] = TensorView[
    dtype, origin
]
comptime MutTensorView[dtype: DType, origin: MutOrigin] = TensorView[
    dtype, origin
]


struct Tensor[dtype: DType](Copyable, Movable, TensorInput, Writable):
    """Owning N-dimensional contiguous tensor parameterized by `dtype`.

    Supports floating-point (`float16`, `bfloat16`, `float32`, `float64`),
    integral (`int32`, `int64`), and `bool` elements, zero-copy `view()` /
    `mut_view()` borrows, and elementwise `.cast[target_dt]()`.
    """

    comptime ElementDType = Self.dtype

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
        return self._data.unsafe_ptr().unsafe_origin_cast[
            origin_of(self._data)
        ]()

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

    @inline(.nodebug)
    def copy_bytes_to(self, dst: MutPointer[UInt8, _]):
        unsafe_memcpy(
            dest=dst,
            src=self._data.unsafe_ptr().as_imm().unsafe_bitcast[UInt8](),
            count=self.num_elements() * size_of[Scalar[Self.dtype]](),
        )

    @inline(.nodebug)
    def view(self) -> ImmTensorView[Self.dtype, origin_of(self._data)]:
        return ImmTensorView[Self.dtype, origin_of(self._data)](
            self._data.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[origin_of(self._data)](),
            self._shape,
        )

    @inline(.nodebug)
    def mut_view(mut self) -> MutTensorView[Self.dtype, origin_of(self._data)]:
        return MutTensorView[Self.dtype, origin_of(self._data)](
            self._data.unsafe_ptr().unsafe_origin_cast[origin_of(self._data)](),
            self._shape,
        )

    @inline(.nodebug)
    def as_span(self) -> Span[Scalar[Self.dtype], origin_of(self._data)]:
        """Return a zero-copy read-only Span over contiguous elements."""
        return Span(
            unsafe_ptr=self._data.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[origin_of(self._data)](),
            length=self.num_elements(),
        )

    @inline(.nodebug)
    def as_mut_span(
        mut self,
    ) -> Span[Scalar[Self.dtype], origin_of(self._data)]:
        """Return a zero-copy mutable Span over contiguous elements."""
        return Span(
            unsafe_ptr=self._data.unsafe_ptr().unsafe_origin_cast[
                origin_of(self._data)
            ](),
            length=self.num_elements(),
        )

    @staticmethod
    def from_span(src: Span[Scalar[Self.dtype], _]) -> Tensor[Self.dtype]:
        """Create a 1D tensor by copying from a contiguous Span."""
        var n = len(src)
        var res = Tensor[Self.dtype](n)
        if n > 0:
            unsafe_memcpy(
                dest=res.data(),
                src=src.unsafe_ptr().as_imm(),
                count=n,
            )
        return res^

    @staticmethod
    def from_span(
        src: Span[Scalar[Self.dtype], _], shape: TensorShape
    ) raises -> Tensor[Self.dtype]:
        """Create a shaped tensor by copying from a contiguous Span."""
        var n = len(src)
        if shape.num_elements() != n:
            raise Error(
                "Tensor.from_span shape element count does not match Span"
                " length"
            )
        var res = Tensor[Self.dtype](shape)
        if n > 0:
            unsafe_memcpy(
                dest=res.data(),
                src=src.unsafe_ptr().as_imm(),
                count=n,
            )
        return res^

    @staticmethod
    def from_columns[
        origin: Origin
    ](columns: List[Span[Scalar[Self.dtype], origin]]) raises -> Tensor[
        Self.dtype
    ]:
        """Pack equal-length column Spans into a row-major `(N, F)` tensor."""
        var n_cols = len(columns)
        if n_cols == 0:
            raise Error("Tensor.from_columns requires at least one column")
        var n_rows = len(columns[0])
        for c in range(1, n_cols):
            if len(columns[c]) != n_rows:
                raise Error(
                    "Tensor.from_columns requires all columns to have equal"
                    " length"
                )
        var res = Tensor[Self.dtype](n_rows, n_cols)
        if n_rows == 0:
            return res^
        var dst_ptr = res.data()
        if n_cols == 1:
            unsafe_memcpy(
                dest=dst_ptr,
                src=columns[0].unsafe_ptr().as_imm(),
                count=n_rows,
            )
            return res^

        comptime TILE_N = 64
        for r0 in range(0, n_rows, TILE_N):
            var r1 = min(r0 + TILE_N, n_rows)
            for c in range(n_cols):
                var col_ptr = columns[c].unsafe_ptr().as_imm()
                for r in range(r0, r1):
                    dst_ptr.unsafe_store(
                        r * n_cols + c, col_ptr[unsafe_offset=r]
                    )
        return res^

    def column(self, col: Int) raises -> Tensor[Self.dtype]:
        """Extract column `col` of a 2D tensor as a contiguous 1D tensor."""
        if self.rank() != 2:
            raise Error("Tensor.column requires a 2D tensor")
        var n_rows = self.dim(0)
        var n_cols = self.dim(1)
        if col < 0 or col >= n_cols:
            raise Error("Tensor.column index out of bounds")
        var res = Tensor[Self.dtype](n_rows)
        var src_ptr = self._data.unsafe_ptr().as_imm()
        var dst_ptr = res.data()
        for r in range(n_rows):
            dst_ptr.unsafe_store(r, src_ptr[unsafe_offset=r * n_cols + col])
        return res^

    def cast[target_dt: DType](self) -> Tensor[target_dt]:
        """Return a copy of this tensor cast elementwise to `target_dt`."""
        var res = Tensor[target_dt](self._shape)
        var src_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_cast[w: Int](i: Int) {imm src_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(
                i, src_ptr.unsafe_load[width=w](i).cast[target_dt]()
            )

        vectorize[simd_width_of[Self.dtype]()](self.num_elements(), vec_cast)
        return res^

    def __neg__(
        self,
    ) -> Self where Self.dtype.is_signed() or Self.dtype.is_floating_point():
        """Return elementwise negated tensor."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var src_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_neg[w: Int](i: Int) {imm src_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(i, -src_ptr.unsafe_load[width=w](i))

        vectorize[simd_width_of[Self.dtype]()](n, vec_neg)
        return res^

    def __add__(self, other: Self) -> Self where Self.dtype.is_numeric():
        """Return elementwise sum of two same-shape tensors."""
        if self._shape != other._shape:
            abort("Tensor.__add__ shape mismatch")
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) + b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __sub__(self, other: Self) -> Self where Self.dtype.is_numeric():
        """Return elementwise difference of two same-shape tensors."""
        if self._shape != other._shape:
            abort("Tensor.__sub__ shape mismatch")
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) - b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __mul__(self, other: Self) -> Self where Self.dtype.is_numeric():
        """Return elementwise product of two same-shape tensors."""
        if self._shape != other._shape:
            abort("Tensor.__mul__ shape mismatch")
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) * b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __truediv__(self, other: Self) -> Self where Self.dtype.is_numeric():
        """Return elementwise quotient of two same-shape tensors."""
        if self._shape != other._shape:
            abort("Tensor.__truediv__ shape mismatch")
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr, imm dst_ptr}:
            dst_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) / b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __iadd__(mut self, other: Self) where Self.dtype.is_numeric():
        """Add another same-shape tensor elementwise in-place."""
        if self._shape != other._shape:
            abort("Tensor.__iadd__ shape mismatch")
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr}:
            a_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) + b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __isub__(mut self, other: Self) where Self.dtype.is_numeric():
        """Subtract another same-shape tensor elementwise in-place."""
        if self._shape != other._shape:
            abort("Tensor.__isub__ shape mismatch")
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr}:
            a_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) - b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __imul__(mut self, other: Self) where Self.dtype.is_numeric():
        """Multiply by another same-shape tensor elementwise in-place."""
        if self._shape != other._shape:
            abort("Tensor.__imul__ shape mismatch")
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr}:
            a_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) * b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __itruediv__(mut self, other: Self) where Self.dtype.is_numeric():
        """Divide by another same-shape tensor elementwise in-place."""
        if self._shape != other._shape:
            abort("Tensor.__itruediv__ shape mismatch")
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var b_ptr = other._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm b_ptr}:
            a_ptr.unsafe_store(
                i, a_ptr.unsafe_load[width=w](i) / b_ptr.unsafe_load[width=w](i)
            )

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __add__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return tensor with scalar added to every element."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) + other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __sub__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return tensor with scalar subtracted from every element."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) - other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __mul__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return tensor scaled elementwise by a scalar."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) * other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __truediv__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return tensor divided elementwise by a scalar."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) / other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __iadd__(
        mut self, other: Scalar[Self.dtype]
    ) where Self.dtype.is_numeric():
        """Add scalar to every element in-place."""
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm other}:
            a_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) + other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __isub__(
        mut self, other: Scalar[Self.dtype]
    ) where Self.dtype.is_numeric():
        """Subtract scalar from every element in-place."""
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm other}:
            a_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) - other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __imul__(
        mut self, other: Scalar[Self.dtype]
    ) where Self.dtype.is_numeric():
        """Multiply every element by scalar in-place."""
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm other}:
            a_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) * other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __itruediv__(
        mut self, other: Scalar[Self.dtype]
    ) where Self.dtype.is_numeric():
        """Divide every element by scalar in-place."""
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm other}:
            a_ptr.unsafe_store(i, a_ptr.unsafe_load[width=w](i) / other)

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)

    def __radd__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return scalar plus tensor elementwise."""
        return self + other

    def __rsub__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return scalar minus tensor elementwise."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, other - a_ptr.unsafe_load[width=w](i))

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def __rmul__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return scalar times tensor elementwise."""
        return self * other

    def __rtruediv__(
        self, other: Scalar[Self.dtype]
    ) -> Self where Self.dtype.is_numeric():
        """Return scalar divided by tensor elementwise."""
        var res = Self(self._shape)
        var n = self.num_elements()
        var a_ptr = self._data.unsafe_ptr()
        var dst_ptr = res.data()

        def vec_op[w: Int](i: Int) {imm a_ptr, imm dst_ptr, imm other}:
            dst_ptr.unsafe_store(i, other / a_ptr.unsafe_load[width=w](i))

        vectorize[simd_width_of[Self.dtype]()](n, vec_op)
        return res^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")
        var n = self.num_elements()
        for i in range(n):
            writer.write(self[i])
            if i < n - 1:
                writer.write(", ")
        writer.write("]")
