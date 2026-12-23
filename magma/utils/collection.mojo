from std.memory import (
    Alignment,
    Allocation,
    Layout,
    alloc,
    dealloc,
    unsafe_memcpy,
    unsafe_memset_zero,
)
from std.os import abort

from magma import dtype, dtype_byte_width
from magma.autograd import Symbol
from magma.nn.tensor import (
    ImmTensorView,
    MutTensorView,
    Tensor,
    TensorInput,
    TensorShape,
)


comptime SLOT_ALIGN = Alignment.of_bytes[64]()


struct TensorSlot(Copyable, Movable):
    """A 64-byte aligned raw-byte buffer storing one typed tensor."""

    var _alloc: Allocation[UInt8, alignment=SLOT_ALIGN]
    var nbytes: Int
    var shape: TensorShape
    var dtype: DType

    def __init__(out self, shape: TensorShape, dt: DType):
        """Allocate a zero-initialized raw buffer for a tensor."""
        self.shape = shape
        self.dtype = dt
        var nb = shape.num_elements() * dtype_byte_width(dt)
        self.nbytes = nb
        var alloc_bytes = max(64, nb)
        self._alloc = alloc(
            Layout[UInt8, alignment=SLOT_ALIGN](length=alloc_bytes)
        )
        unsafe_memset_zero(self._alloc.unsafe_ptr(), alloc_bytes)

    def __init__(out self, *, copy: Self):
        """Deep-copy a tensor slot and its raw bytes."""
        self.shape = copy.shape
        self.dtype = copy.dtype
        self.nbytes = copy.nbytes
        var alloc_bytes = max(64, copy.nbytes)
        self._alloc = alloc(
            Layout[UInt8, alignment=SLOT_ALIGN](length=alloc_bytes)
        )
        if copy.nbytes > 0:
            unsafe_memcpy(
                dest=self._alloc.unsafe_ptr(),
                src=copy._alloc.unsafe_ptr(),
                count=copy.nbytes,
            )
        else:
            unsafe_memset_zero(self._alloc.unsafe_ptr(), alloc_bytes)

    def __init__(out self, *, deinit move: Self):
        """Move-construct a tensor slot."""
        self._alloc = move._alloc^
        self.nbytes = move.nbytes
        self.shape = move.shape
        self.dtype = move.dtype

    def __deinit__(deinit self):
        """Free the aligned raw-byte allocation."""
        dealloc(self._alloc^)

    def zero(mut self):
        """Zero out the byte payload of this slot."""
        if self.nbytes > 0:
            unsafe_memset_zero(self._alloc.unsafe_ptr(), self.nbytes)


struct Collection(Copyable, Movable, Sized):
    """A heterogeneous collection of tensors indexed by symbol."""

    var size: Int
    var capacity: Int
    var _slots: List[TensorSlot]
    var symbols: List[UInt32]
    var index_map: List[Int]

    def __init__(out self, capacity: Int = 8):
        """Initialize an empty Collection with the given initial capacity."""
        var cap = max(1, capacity)
        self.size = 0
        self._slots = List[TensorSlot](capacity=cap)
        self.symbols = List[UInt32](capacity=cap)
        self.index_map = List[Int](capacity=cap)
        self.capacity = self._slots.capacity()

    def __init__(out self, *, copy: Self):
        """Deep-copy the Collection and all stored tensor slots."""
        self.size = copy.size
        self._slots = copy._slots.copy()
        self.symbols = copy.symbols.copy()
        self.index_map = copy.index_map.copy()
        self.capacity = self._slots.capacity()

    def __init__(out self, *, deinit move: Self):
        """Move-construct a Collection."""
        self.size = move.size
        self.capacity = move.capacity
        self._slots = move._slots^
        self.symbols = move.symbols^
        self.index_map = move.index_map^

    def __len__(self) -> Int:
        """Return the number of tensors in the Collection."""
        return self.size

    def _register_symbol(mut self, symbol_name: UInt32, slot_idx: Int):
        var sym_idx = Int(symbol_name)
        if sym_idx >= len(self.index_map):
            for _ in range(sym_idx - len(self.index_map) + 1):
                self.index_map.append(-1)
        self.index_map[sym_idx] = slot_idx

    def append[dt: DType](mut self, value: Tensor[dt], symbol: Symbol):
        """Append a tensor associated with the given Symbol."""
        self.append(value, symbol.name)

    def append[dt: DType](mut self, value: Tensor[dt], symbol_name: UInt32):
        """Append a tensor associated with the given symbol name."""
        var slot = TensorSlot(value.shape(), dt)
        if slot.nbytes > 0:
            value.copy_bytes_to(slot._alloc.unsafe_ptr())
        var idx = self.size
        self._slots.append(slot^)
        self.symbols.append(symbol_name)
        self._register_symbol(symbol_name, idx)
        self.size = len(self._slots)
        self.capacity = self._slots.capacity()

    def append_zero(mut self, shape: TensorShape, dt: DType, symbol: Symbol):
        """Append a zero-initialized tensor slot for the given Symbol."""
        self.append_zero(shape, dt, symbol.name)

    def append_zero(
        mut self, shape: TensorShape, dt: DType, symbol_name: UInt32
    ):
        """Append a zero-initialized tensor slot for the given symbol name."""
        var slot = TensorSlot(shape, dt)
        var idx = self.size
        self._slots.append(slot^)
        self.symbols.append(symbol_name)
        self._register_symbol(symbol_name, idx)
        self.size = len(self._slots)
        self.capacity = self._slots.capacity()

    def alias_symbol(mut self, symbol: Symbol, target: Symbol):
        """Alias `symbol` onto `target`'s existing `TensorSlot`."""
        self.alias_symbol_by_id(symbol, target.name)

    def alias_symbol_by_id(
        mut self, symbol: Symbol, target_symbol_name: UInt32
    ):
        """Alias `symbol` onto the existing slot for `target_symbol_name`."""
        var target_idx = self.get_index(target_symbol_name)
        if target_idx < 0 or target_idx >= self.size:
            abort("Alias target symbol not found in Collection.")
        if self._slots[target_idx].dtype != symbol.dtype:
            abort("Alias target dtype does not match symbol dtype.")
        if self._slots[target_idx].shape != symbol.shape:
            abort("Alias target shape does not match symbol shape.")
        self._register_symbol(symbol.name, target_idx)

    def get_index(self, symbol: Symbol) -> Int:
        """Return the slot index for the given Symbol, or -1 if absent."""
        return self.get_index(symbol.name)

    def get_index(self, symbol_name: UInt32) -> Int:
        """Return the slot index for the given symbol ID, or -1 if absent."""
        var sym_idx = Int(symbol_name)
        if sym_idx >= len(self.index_map):
            return -1
        return self.index_map[sym_idx]

    def _validated_index[dt: DType](self, symbol: Symbol) -> Int:
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            abort("Symbol not found in Collection.")
        if self._slots[idx].dtype != dt:
            abort("Collection slot dtype does not match requested DType.")
        return idx

    def view[
        dt: DType = dtype
    ](self, symbol: Symbol) -> ImmTensorView[dt, origin_of(self)]:
        """Return an immutable TensorView borrowing this Collection's slot."""
        var idx = self._validated_index[dt](symbol)
        var ptr = (
            self._slots[idx]
            ._alloc.unsafe_ptr()
            .as_imm()
            .unsafe_bitcast[Scalar[dt]]()
            .unsafe_origin_cast[origin_of(self)]()
        )
        return ImmTensorView[dt, origin_of(self)](ptr, self._slots[idx].shape)

    def mut_view[
        dt: DType = dtype
    ](mut self, symbol: Symbol) -> MutTensorView[dt, origin_of(self)]:
        """Return a mutable TensorView borrowing this Collection's slot."""
        var idx = self._validated_index[dt](symbol)
        var ptr = (
            self._slots[idx]
            ._alloc.unsafe_ptr()
            .unsafe_bitcast[Scalar[dt]]()
            .unsafe_origin_cast[origin_of(self)]()
        )
        return MutTensorView[dt, origin_of(self)](ptr, self._slots[idx].shape)

    def unsafe_disjoint_imm_view[
        dt: DType = dtype
    ](self, symbol: Symbol) -> ImmTensorView[dt, ImmUntrackedOrigin]:
        """Return an untracked immutable view for provably disjoint access."""
        var idx = self._validated_index[dt](symbol)
        var ptr = (
            self._slots[idx]
            ._alloc.unsafe_ptr()
            .as_imm()
            .unsafe_bitcast[Scalar[dt]]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        return ImmTensorView[dt, ImmUntrackedOrigin](
            ptr, self._slots[idx].shape
        )

    def unsafe_disjoint_mut_view[
        dt: DType = dtype
    ](mut self, symbol: Symbol) -> MutTensorView[dt, MutUntrackedOrigin]:
        """Return an untracked mutable view for provably disjoint access."""
        var idx = self._validated_index[dt](symbol)
        var ptr = (
            self._slots[idx]
            ._alloc.unsafe_ptr()
            .unsafe_bitcast[Scalar[dt]]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        return MutTensorView[dt, MutUntrackedOrigin](
            ptr, self._slots[idx].shape
        )

    def copy_in[T: TensorInput](mut self, symbol: Symbol, value: T):
        """Copy bytes from any TensorInput into an existing slot."""
        var idx = self._validated_index[T.ElementDType](symbol)
        var expected_bytes = value.num_elements() * dtype_byte_width(
            T.ElementDType
        )
        if expected_bytes != self._slots[idx].nbytes:
            abort("Input tensor size does not match Collection slot size.")
        if expected_bytes > 0:
            value.copy_bytes_to(self._slots[idx]._alloc.unsafe_ptr())

    def to_tensor[dt: DType = dtype](self, symbol: Symbol) -> Tensor[dt]:
        """Return an owned Tensor copy of the given symbol's slot."""
        return self.view[dt](symbol).to_tensor()

    def dtype_of(self, symbol: Symbol) -> DType:
        """Return the DType stored for the given symbol."""
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            abort("Symbol not found in Collection.")
        return self._slots[idx].dtype

    def shape_of(self, symbol: Symbol) -> TensorShape:
        """Return the TensorShape stored for the given symbol."""
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            abort("Symbol not found in Collection.")
        return self._slots[idx].shape

    def total_bytes(self) -> Int:
        """Return total byte size allocated across unique `TensorSlot`s."""
        var total = 0
        for i in range(self.size):
            total += self._slots[i].nbytes
        return total

    def slot_nbytes(self, symbol: Symbol) -> Int:
        """Return the raw byte length stored for the given symbol."""
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            abort("Symbol not found in Collection.")
        return self._slots[idx].nbytes

    def raw_bytes_ptr(
        self, symbol: Symbol
    ) -> ImmPointer[UInt8, origin_of(self)]:
        """Return an immutable raw byte pointer to the given symbol's slot."""
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            abort("Symbol not found in Collection.")
        return (
            self._slots[idx]
            ._alloc.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[origin_of(self)]()
        )

    def copy_raw_bytes_in(
        mut self,
        symbol: Symbol,
        src: ImmPointer[UInt8, _],
        nbytes: Int,
        expected_dt: DType,
        expected_shape: TensorShape,
    ) raises:
        """Validate metadata and copy raw bytes into an existing slot."""
        var idx = self.get_index(symbol)
        if idx < 0 or idx >= self.size:
            raise Error("Symbol not found in Collection.")
        if self._slots[idx].dtype != expected_dt:
            raise Error(
                "Tensor DType mismatch for symbol "
                + String(symbol.name)
                + ": expected "
                + String(self._slots[idx].dtype)
                + ", got "
                + String(expected_dt)
            )
        if self._slots[idx].shape != expected_shape:
            raise Error(
                "Tensor shape mismatch for symbol "
                + String(symbol.name)
                + ": expected "
                + String(self._slots[idx].shape)
                + ", got "
                + String(expected_shape)
            )
        if nbytes != self._slots[idx].nbytes:
            raise Error(
                "Tensor byte size mismatch for symbol "
                + String(symbol.name)
                + ": expected "
                + String(self._slots[idx].nbytes)
                + ", got "
                + String(nbytes)
            )
        if nbytes > 0:
            unsafe_memcpy(
                dest=self._slots[idx]._alloc.unsafe_ptr(),
                src=src,
                count=nbytes,
            )

    def clear(mut self):
        """Clear the Collection, removing all tensors and symbols."""
        self._slots.clear()
        self.symbols.clear()
        self.index_map.clear()
        self.size = 0

    @inline(.nodebug)
    def set_zero(mut self):
        """Zero out all tensors in the Collection."""
        for i in range(self.size):
            self._slots[i].zero()
