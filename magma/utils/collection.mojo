from std.memory import (
    Allocation,
    Layout,
    alloc,
    dealloc,
    unsafe_memcpy,
    unsafe_memset_zero,
)
from std.os import abort

from magma import Symbol, Tensor, dtype


struct Collection(Copyable, Movable, Sized):
    """A collection of tensors with associated symbols."""

    var size: Int
    var capacity: Int
    var data: Allocation[Tensor[dtype]]
    var symbols: Allocation[UInt32]
    var index_map: List[Int]

    @inline(.nodebug)
    def __init__(out self, *, capacity: Int = 1):
        """Initializes a new Collection with the given capacity."""
        var cap = max(1, capacity)
        self.size = 0
        self.capacity = cap
        self.data = alloc(Layout[Tensor[dtype]](count=cap))
        self.symbols = alloc(Layout[UInt32](count=cap))
        self.index_map = List[Int](capacity=cap)

    @inline(.nodebug)
    def __init__(out self, *, deinit move: Self):
        """Move initializes a Collection from an existing one."""
        self.size = move.size
        self.capacity = move.capacity
        self.data = move.data^
        self.symbols = move.symbols^
        self.index_map = move.index_map^

    @inline(.nodebug)
    def __init__(out self, *, copy: Self):
        """Copy initializes a Collection from an existing one."""
        self.capacity = copy.capacity
        self.size = copy.size
        self.data = alloc(Layout[Tensor[dtype]](count=copy.capacity))
        self.symbols = alloc(Layout[UInt32](count=copy.capacity))
        self.index_map = copy.index_map.copy()
        unsafe_memcpy(
            dest=self.symbols.unsafe_ptr(),
            src=copy.symbols.unsafe_ptr(),
            count=copy.size,
        )

        var dst_ptr = self.data.unsafe_ptr()
        var src_ptr = copy.data.unsafe_ptr()
        for i in range(copy.size):
            dst_ptr.unsafe_offset(i).unsafe_write(
                src_ptr.unsafe_offset(i)[].copy()
            )

    @inline(.nodebug)
    def __deinit__(deinit self):
        """Destructor for the Collection."""
        var ptr = self.data.unsafe_ptr()
        for i in range(self.size):
            _ = ptr.unsafe_offset(i).unsafe_take_pointee()
        dealloc(self.data^)
        dealloc(self.symbols^)

    @inline(.nodebug)
    def __len__(self) -> Int:
        """Returns the number of elements in the Collection."""
        return self.size

    @inline(.nodebug)
    def _realloc(mut self, new_capacity: Int):
        """Reallocates the Collection to the new capacity."""
        var new_data = alloc(Layout[Tensor[dtype]](count=new_capacity))
        var new_symbols = alloc(Layout[UInt32](count=new_capacity))

        var old_ptr = self.data.unsafe_ptr()
        var new_ptr = new_data.unsafe_ptr()
        var old_sym = self.symbols.unsafe_ptr()
        var new_sym = new_symbols.unsafe_ptr()

        for i in range(self.size):
            new_ptr.unsafe_offset(i).unsafe_write(
                old_ptr.unsafe_offset(i).unsafe_take_pointee()
            )
            new_sym[unsafe_offset=i] = old_sym[unsafe_offset=i]

        dealloc(self.data^)
        dealloc(self.symbols^)

        self.data = new_data^
        self.symbols = new_symbols^
        self.capacity = new_capacity

    @inline(.nodebug)
    def append(mut self, var value: Tensor[dtype], symbol: Symbol):
        """Appends a tensor and its associated symbol to the Collection."""
        self.append(value^, symbol.name)

    @inline(.nodebug)
    def append(mut self, var value: Tensor[dtype], symbol_name: UInt32):
        """Appends a tensor and its associated symbol name to the Collection."""
        var sym_idx = Int(symbol_name)
        if sym_idx < len(self.index_map) and self.index_map[sym_idx] >= 0:
            var existing = self.index_map[sym_idx]
            self.data.unsafe_ptr().unsafe_offset(existing)[] = value^
            return

        while len(self.index_map) <= sym_idx:
            self.index_map.append(-1)

        if self.size >= self.capacity:
            self._realloc(max(1, self.capacity * 2))
        self.data.unsafe_ptr().unsafe_offset(self.size).unsafe_write(value^)
        self.symbols.unsafe_ptr()[unsafe_offset=self.size] = symbol_name
        self.index_map[sym_idx] = self.size
        self.size += 1

    @inline(.nodebug)
    def get_index(self, symbol_name: UInt32) -> Int:
        """Returns the index of the tensor with the given symbol name."""
        var sym_idx = Int(symbol_name)
        if sym_idx < len(self.index_map):
            return self.index_map[sym_idx]
        return -1

    def __getitem__(ref self, symbol: Symbol) -> ref[self] Tensor[dtype]:
        """Returns a reference to the tensor with the given symbol."""
        var index = self.get_index(symbol.name)
        if index < 0:
            abort(t"Symbol {symbol.name} not found in Collection")
        return (
            self.data.unsafe_ptr()
            .unsafe_offset(index)
            .unsafe_origin_cast[origin_of(self)]()[]
        )

    def mut_ptr(
        mut self, symbol: Symbol
    ) -> MutPointer[Tensor[dtype], MutUntrackedOrigin]:
        """Returns a mutable pointer to a disjoint slot in the Collection."""
        var index = self.get_index(symbol.name)
        if index < 0:
            abort(t"Symbol {symbol.name} not found in Collection")
        # SAFETY: Callers pass distinct symbols so returned slots do not alias.
        return (
            self.data.unsafe_ptr()
            .unsafe_offset(index)
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def imm_ptr(
        self, symbol: Symbol
    ) -> ImmPointer[Tensor[dtype], ImmUntrackedOrigin]:
        """Returns an immutable pointer to a disjoint slot in the Collection."""
        var index = self.get_index(symbol.name)
        if index < 0:
            abort(t"Symbol {symbol.name} not found in Collection")
        # SAFETY: Callers pass distinct symbols so returned slots do not alias.
        return (
            self.data.unsafe_ptr()
            .unsafe_offset(index)
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )

    @inline(.nodebug)
    def clear(mut self):
        """Clears the Collection, removing all tensors and symbols."""
        var ptr = self.data.unsafe_ptr()
        for i in range(self.size):
            _ = ptr.unsafe_offset(i).unsafe_take_pointee()
        unsafe_memset_zero(self.symbols.unsafe_ptr(), self.capacity)
        self.index_map.clear()
        self.size = 0

    @inline(.nodebug)
    def set_zero(mut self):
        """Zeroes out all the tensors in the collection."""
        var ptr = self.data.unsafe_ptr()
        for i in range(self.size):
            ptr.unsafe_offset(i)[].zero()
