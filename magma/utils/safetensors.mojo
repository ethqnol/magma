from std.memory import unsafe_memcpy
from std.pathlib import Path

from magma import Tensor, TensorShape, dtype_byte_width
from magma.nn.tensor import MAX_RANK

comptime MAX_HEADER_BYTES = 100_000_000


def dtype_to_safetensors(dt: DType) raises -> String:
    """Map a Mojo `DType` to its canonical safetensors dtype string."""
    if dt == DType.float32:
        return "F32"
    elif dt == DType.float64:
        return "F64"
    elif dt == DType.float16:
        return "F16"
    elif dt == DType.bfloat16:
        return "BF16"
    elif dt == DType.int64:
        return "I64"
    elif dt == DType.int32:
        return "I32"
    elif dt == DType.int16:
        return "I16"
    elif dt == DType.int8:
        return "I8"
    elif dt == DType.uint64:
        return "U64"
    elif dt == DType.uint32:
        return "U32"
    elif dt == DType.uint16:
        return "U16"
    elif dt == DType.uint8:
        return "U8"
    elif dt == DType.bool:
        return "BOOL"
    raise Error("Unsupported DType for safetensors: " + String(dt))


def safetensors_to_dtype(name: String) raises -> DType:
    """Map a safetensors dtype string to a Mojo `DType`."""
    if name == "F32":
        return DType.float32
    elif name == "F64":
        return DType.float64
    elif name == "F16":
        return DType.float16
    elif name == "BF16":
        return DType.bfloat16
    elif name == "I64":
        return DType.int64
    elif name == "I32":
        return DType.int32
    elif name == "I16":
        return DType.int16
    elif name == "I8":
        return DType.int8
    elif name == "U64":
        return DType.uint64
    elif name == "U32":
        return DType.uint32
    elif name == "U16":
        return DType.uint16
    elif name == "U8":
        return DType.uint8
    elif name == "BOOL":
        return DType.bool
    raise Error("Unsupported safetensors dtype: " + name)


def _hex_digit(val: Int) -> UInt8:
    if val < 10:
        return UInt8(ord("0") + val)
    return UInt8(ord("a") + (val - 10))


def _parse_hex_nibble(b: UInt8) raises -> Int:
    if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
        return Int(b - UInt8(ord("0")))
    if b >= UInt8(ord("a")) and b <= UInt8(ord("f")):
        return 10 + Int(b - UInt8(ord("a")))
    if b >= UInt8(ord("A")) and b <= UInt8(ord("F")):
        return 10 + Int(b - UInt8(ord("A")))
    raise Error("Invalid hex escape in safetensors JSON header")


def _escape_json_string(s: String) -> String:
    var raw = s.as_bytes()
    var out = List[UInt8](capacity=len(raw) + 2)
    out.append(UInt8(ord('"')))
    for i in range(len(raw)):
        var b = raw[i]
        if b == UInt8(ord('"')):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord('"')))
        elif b == UInt8(ord("\\")):
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("\\")))
        elif b == 0x08:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("b")))
        elif b == 0x0C:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("f")))
        elif b == 0x0A:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("n")))
        elif b == 0x0D:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("r")))
        elif b == 0x09:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("t")))
        elif b < 0x20:
            out.append(UInt8(ord("\\")))
            out.append(UInt8(ord("u")))
            out.append(UInt8(ord("0")))
            out.append(UInt8(ord("0")))
            out.append(_hex_digit(Int(b >> 4)))
            out.append(_hex_digit(Int(b & 0x0F)))
        else:
            out.append(b)
    out.append(UInt8(ord('"')))
    return String(unsafe_from_utf8=Span(out))


struct _ByteRange(Comparable, TrivialRegisterPassable):
    var start: Int
    var end: Int

    def __init__(out self, start: Int, end: Int):
        self.start = start
        self.end = end

    def __lt__(self, other: Self) -> Bool:
        if self.start != other.start:
            return self.start < other.start
        return self.end < other.end

    def __eq__(self, other: Self) -> Bool:
        return self.start == other.start and self.end == other.end


struct SafeTensorMeta(Copyable, Movable, Writable):
    """Metadata describing a single tensor entry inside a safetensors file."""

    var dtype: DType
    """Element data type of the tensor."""
    var shape: List[Int]
    """Dimension sizes of the tensor."""
    var data_start: Int
    """Inclusive byte offset into the safetensors data payload."""
    var data_end: Int
    """Exclusive byte offset into the safetensors data payload."""

    def __init__(
        out self,
        dtype: DType,
        var shape: List[Int],
        data_start: Int,
        data_end: Int,
    ):
        """Construct metadata for one safetensors entry."""
        self.dtype = dtype
        self.shape = shape^
        self.data_start = data_start
        self.data_end = data_end

    def num_elements(self) -> Int:
        """Return total number of elements implied by `self.shape`."""
        var total = 1
        for i in range(len(self.shape)):
            total *= self.shape[i]
        return total

    def nbytes(self) -> Int:
        """Return byte length of the tensor slice (`data_end - data_start`)."""
        return self.data_end - self.data_start

    def tensor_shape(self) raises -> TensorShape:
        """Convert `self.shape` into a `TensorShape`, validating `MAX_RANK`."""
        if len(self.shape) > MAX_RANK:
            raise Error(
                "Tensor rank "
                + String(len(self.shape))
                + " exceeds Magma MAX_RANK ("
                + String(MAX_RANK)
                + ")"
            )
        return TensorShape(self.shape)

    def write_to(self, mut writer: Some[Writer]):
        """Write a human-readable summary of this tensor entry."""
        writer.write("SafeTensorMeta(dtype=", self.dtype, ", shape=[")
        for i in range(len(self.shape)):
            if i > 0:
                writer.write(", ")
            writer.write(self.shape[i])
        writer.write("], offsets=[", self.data_start, ", ", self.data_end, "])")


struct _JsonParser[origin: ImmOrigin]:
    var data: ImmPointer[UInt8, Self.origin]
    var length: Int
    var pos: Int

    def __init__(out self, data: ImmPointer[UInt8, Self.origin], length: Int):
        self.data = data
        self.length = length
        self.pos = 0

    def skip_ws(mut self):
        while self.pos < self.length:
            var b = self.data[unsafe_offset=self.pos]
            if b == 0x20 or b == 0x09 or b == 0x0A or b == 0x0D:
                self.pos += 1
            else:
                break

    def peek_byte(mut self) -> Int:
        self.skip_ws()
        if self.pos >= self.length:
            return -1
        return Int(self.data[unsafe_offset=self.pos])

    def expect_byte(mut self, expected: UInt8) raises:
        self.skip_ws()
        if self.pos >= self.length:
            raise Error("Unexpected end of safetensors JSON header")
        var actual = self.data[unsafe_offset=self.pos]
        if actual != expected:
            raise Error(
                "Unexpected character in safetensors JSON header at byte "
                + String(self.pos)
            )
        self.pos += 1

    def _parse_u16_hex(mut self) raises -> UInt32:
        if self.pos + 4 > self.length:
            raise Error("Truncated \\u escape in safetensors JSON header")
        var code: UInt32 = 0
        for _ in range(4):
            var nib = _parse_hex_nibble(self.data[unsafe_offset=self.pos])
            code = (code << 4) | UInt32(nib)
            self.pos += 1
        return code

    def parse_string(mut self) raises -> String:
        self.expect_byte(UInt8(ord('"')))
        var buf = List[UInt8]()
        while self.pos < self.length:
            var b = self.data[unsafe_offset=self.pos]
            self.pos += 1
            if b == UInt8(ord('"')):
                return String(from_utf8=Span(buf))
            if b < 0x20:
                raise Error(
                    "Unescaped control character in safetensors JSON string"
                )
            if b == UInt8(ord("\\")):
                if self.pos >= self.length:
                    raise Error("Truncated escape sequence in JSON string")
                var esc = self.data[unsafe_offset=self.pos]
                self.pos += 1
                if (
                    esc == UInt8(ord('"'))
                    or esc == UInt8(ord("\\"))
                    or esc == UInt8(ord("/"))
                ):
                    buf.append(esc)
                elif esc == UInt8(ord("b")):
                    buf.append(0x08)
                elif esc == UInt8(ord("f")):
                    buf.append(0x0C)
                elif esc == UInt8(ord("n")):
                    buf.append(0x0A)
                elif esc == UInt8(ord("r")):
                    buf.append(0x0D)
                elif esc == UInt8(ord("t")):
                    buf.append(0x09)
                elif esc == UInt8(ord("u")):
                    var u1 = self._parse_u16_hex()
                    var codepoint = u1
                    if u1 >= 0xD800 and u1 <= 0xDBFF:
                        if (
                            self.pos + 2 > self.length
                            or self.data[unsafe_offset=self.pos]
                            != UInt8(ord("\\"))
                            or self.data[unsafe_offset=self.pos + 1]
                            != UInt8(ord("u"))
                        ):
                            raise Error(
                                "Lone high surrogate in safetensors JSON string"
                            )
                        self.pos += 2
                        var u2 = self._parse_u16_hex()
                        if u2 < 0xDC00 or u2 > 0xDFFF:
                            raise Error(
                                "Invalid low surrogate in safetensors JSON"
                                " string"
                            )
                        codepoint = (
                            0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00)
                        )
                    var cp_opt = Codepoint.from_u32(codepoint)
                    if not cp_opt:
                        raise Error("Invalid Unicode codepoint in JSON string")
                    var cp_str = String(cp_opt.value())
                    var cp_bytes = cp_str.as_bytes()
                    for k in range(len(cp_bytes)):
                        buf.append(cp_bytes[k])
                else:
                    raise Error("Invalid escape sequence in JSON string")
            else:
                buf.append(b)
        raise Error("Unterminated string in safetensors JSON header")

    def parse_non_neg_int(mut self) raises -> Int:
        self.skip_ws()
        if self.pos >= self.length:
            raise Error("Expected integer in safetensors JSON header")
        var first = self.data[unsafe_offset=self.pos]
        if first < UInt8(ord("0")) or first > UInt8(ord("9")):
            raise Error(
                "Expected non-negative integer in safetensors JSON header"
            )
        if first == UInt8(ord("0")):
            self.pos += 1
            if self.pos < self.length:
                var nxt = self.data[unsafe_offset=self.pos]
                if (
                    (nxt >= UInt8(ord("0")) and nxt <= UInt8(ord("9")))
                    or nxt == UInt8(ord("."))
                    or nxt == UInt8(ord("e"))
                    or nxt == UInt8(ord("E"))
                ):
                    raise Error("Invalid integer format in safetensors header")
            return 0
        var val = 0
        var max_div10 = Int.max // 10
        var max_mod10 = Int.max % 10
        while self.pos < self.length:
            var b = self.data[unsafe_offset=self.pos]
            if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                var digit = Int(b - UInt8(ord("0")))
                if val > max_div10 or (val == max_div10 and digit > max_mod10):
                    raise Error("Integer overflow in safetensors JSON header")
                val = val * 10 + digit
                self.pos += 1
            elif (
                b == UInt8(ord("."))
                or b == UInt8(ord("e"))
                or b == UInt8(ord("E"))
            ):
                raise Error(
                    "Expected integer, found floating-point literal in header"
                )
            else:
                break
        return val

    def parse_int_list(mut self) raises -> List[Int]:
        self.expect_byte(UInt8(ord("[")))
        var items = List[Int]()
        if self.peek_byte() == Int(ord("]")):
            self.pos += 1
            return items^
        while True:
            items.append(self.parse_non_neg_int())
            var next_b = self.peek_byte()
            if next_b == Int(ord(",")):
                self.pos += 1
            elif next_b == Int(ord("]")):
                self.pos += 1
                return items^
            else:
                raise Error("Expected ',' or ']' in safetensors integer array")

    def _expect_literal(mut self, lit: StaticString) raises:
        var bytes = lit.as_bytes()
        if self.pos + len(bytes) > self.length:
            raise Error("Unexpected end of safetensors JSON header")
        for i in range(len(bytes)):
            if self.data[unsafe_offset=self.pos + i] != bytes[i]:
                raise Error("Invalid literal in safetensors JSON header")
        self.pos += len(bytes)

    def _skip_number(mut self) raises:
        if self.pos < self.length and self.data[
            unsafe_offset=self.pos
        ] == UInt8(ord("-")):
            self.pos += 1
        if self.pos >= self.length:
            raise Error("Invalid JSON number")
        var b0 = self.data[unsafe_offset=self.pos]
        if b0 < UInt8(ord("0")) or b0 > UInt8(ord("9")):
            raise Error("Invalid JSON number")
        if b0 == UInt8(ord("0")):
            self.pos += 1
        else:
            while self.pos < self.length:
                var b = self.data[unsafe_offset=self.pos]
                if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                    self.pos += 1
                else:
                    break
        if self.pos < self.length and self.data[
            unsafe_offset=self.pos
        ] == UInt8(ord(".")):
            self.pos += 1
            if self.pos >= self.length:
                raise Error("Invalid JSON fraction")
            var d = self.data[unsafe_offset=self.pos]
            if d < UInt8(ord("0")) or d > UInt8(ord("9")):
                raise Error("Invalid JSON fraction")
            while self.pos < self.length:
                var b = self.data[unsafe_offset=self.pos]
                if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                    self.pos += 1
                else:
                    break
        if self.pos < self.length and (
            self.data[unsafe_offset=self.pos] == UInt8(ord("e"))
            or self.data[unsafe_offset=self.pos] == UInt8(ord("E"))
        ):
            self.pos += 1
            if self.pos < self.length and (
                self.data[unsafe_offset=self.pos] == UInt8(ord("+"))
                or self.data[unsafe_offset=self.pos] == UInt8(ord("-"))
            ):
                self.pos += 1
            if self.pos >= self.length:
                raise Error("Invalid JSON exponent")
            var e0 = self.data[unsafe_offset=self.pos]
            if e0 < UInt8(ord("0")) or e0 > UInt8(ord("9")):
                raise Error("Invalid JSON exponent")
            while self.pos < self.length:
                var b = self.data[unsafe_offset=self.pos]
                if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                    self.pos += 1
                else:
                    break

    def skip_value(mut self) raises:
        var b = self.peek_byte()
        if b < 0:
            raise Error("Unexpected end of safetensors JSON header")
        if b == Int(ord('"')):
            _ = self.parse_string()
        elif b == Int(ord("{")):
            self.pos += 1
            if self.peek_byte() == Int(ord("}")):
                self.pos += 1
                return
            while True:
                _ = self.parse_string()
                self.expect_byte(UInt8(ord(":")))
                self.skip_value()
                var nxt = self.peek_byte()
                if nxt == Int(ord(",")):
                    self.pos += 1
                elif nxt == Int(ord("}")):
                    self.pos += 1
                    return
                else:
                    raise Error("Invalid object while skipping JSON value")
        elif b == Int(ord("[")):
            self.pos += 1
            if self.peek_byte() == Int(ord("]")):
                self.pos += 1
                return
            while True:
                self.skip_value()
                var nxt = self.peek_byte()
                if nxt == Int(ord(",")):
                    self.pos += 1
                elif nxt == Int(ord("]")):
                    self.pos += 1
                    return
                else:
                    raise Error("Invalid array while skipping JSON value")
        elif b == Int(ord("t")):
            self._expect_literal("true")
        elif b == Int(ord("f")):
            self._expect_literal("false")
        elif b == Int(ord("n")):
            self._expect_literal("null")
        else:
            self._skip_number()

    def parse_metadata(mut self, mut metadata: Dict[String, String]) raises:
        self.expect_byte(UInt8(ord("{")))
        if self.peek_byte() == Int(ord("}")):
            self.pos += 1
            return
        while True:
            var k = self.parse_string()
            if k in metadata:
                raise Error("Duplicate key in __metadata__: " + k)
            self.expect_byte(UInt8(ord(":")))
            var v = self.parse_string()
            metadata[k] = v
            var nxt = self.peek_byte()
            if nxt == Int(ord(",")):
                self.pos += 1
            elif nxt == Int(ord("}")):
                self.pos += 1
                return
            else:
                raise Error("Expected ',' or '}' in __metadata__ object")

    def parse_tensor_meta(mut self, name: String) raises -> SafeTensorMeta:
        self.expect_byte(UInt8(ord("{")))
        var dt_opt: Optional[DType] = None
        var shape_opt: Optional[List[Int]] = None
        var offsets_opt: Optional[List[Int]] = None

        if self.peek_byte() == Int(ord("}")):
            raise Error("Empty tensor metadata for '" + name + "'")

        while True:
            var field = self.parse_string()
            self.expect_byte(UInt8(ord(":")))
            if field == "dtype":
                if dt_opt:
                    raise Error("Duplicate 'dtype' field for '" + name + "'")
                var dt_str = self.parse_string()
                dt_opt = safetensors_to_dtype(dt_str)
            elif field == "shape":
                if shape_opt:
                    raise Error("Duplicate 'shape' field for '" + name + "'")
                shape_opt = self.parse_int_list()
            elif field == "data_offsets":
                if offsets_opt:
                    raise Error(
                        "Duplicate 'data_offsets' field for '" + name + "'"
                    )
                offsets_opt = self.parse_int_list()
            else:
                self.skip_value()

            var nxt = self.peek_byte()
            if nxt == Int(ord(",")):
                self.pos += 1
            elif nxt == Int(ord("}")):
                self.pos += 1
                break
            else:
                raise Error(
                    "Expected ',' or '}' in tensor entry '" + name + "'"
                )

        if not dt_opt:
            raise Error("Missing 'dtype' field for tensor '" + name + "'")
        if not shape_opt:
            raise Error("Missing 'shape' field for tensor '" + name + "'")
        if not offsets_opt:
            raise Error(
                "Missing 'data_offsets' field for tensor '" + name + "'"
            )

        ref off_ref = offsets_opt.value()
        if len(off_ref) != 2:
            raise Error(
                "'data_offsets' must have 2 elements for tensor '" + name + "'"
            )
        return SafeTensorMeta(
            dt_opt.value(),
            shape_opt.value().copy(),
            off_ref[0],
            off_ref[1],
        )

    def parse_header(
        mut self,
        mut metadata: Dict[String, String],
        mut tensors: Dict[String, SafeTensorMeta],
    ) raises:
        self.expect_byte(UInt8(ord("{")))
        if self.peek_byte() == Int(ord("}")):
            self.pos += 1
            self.skip_ws()
            if self.pos != self.length:
                raise Error("Trailing characters in safetensors JSON header")
            return

        var seen_metadata = False
        while True:
            var key = self.parse_string()
            self.expect_byte(UInt8(ord(":")))
            if key == "__metadata__":
                if seen_metadata:
                    raise Error("Duplicate '__metadata__' key in header")
                seen_metadata = True
                self.parse_metadata(metadata)
            else:
                if key in tensors:
                    raise Error("Duplicate tensor key in header: " + key)
                tensors[key] = self.parse_tensor_meta(key)

            var nxt = self.peek_byte()
            if nxt == Int(ord(",")):
                self.pos += 1
            elif nxt == Int(ord("}")):
                self.pos += 1
                break
            else:
                raise Error("Expected ',' or '}' in safetensors JSON header")

        self.skip_ws()
        if self.pos != self.length:
            raise Error("Trailing characters in safetensors JSON header")


struct SafeTensorsFile(Copyable, Movable):
    """Pure-Mojo reader for HuggingFace `.safetensors` files."""

    var metadata: Dict[String, String]
    """Optional `__metadata__` string dictionary from the file header."""
    var tensors: Dict[String, SafeTensorMeta]
    """Parsed metadata entries keyed by tensor name."""
    var _data: List[UInt8]
    """Contiguous raw tensor payload bytes following the JSON header."""

    def __init__(
        out self,
        var metadata: Dict[String, String],
        var tensors: Dict[String, SafeTensorMeta],
        var data: List[UInt8],
    ):
        """Construct a validated `SafeTensorsFile` from parsed components."""
        self.metadata = metadata^
        self.tensors = tensors^
        self._data = data^

    @staticmethod
    def load(path: String) raises -> SafeTensorsFile:
        """Read and validate a `.safetensors` file from disk."""
        var raw = Path(path).read_bytes()
        return SafeTensorsFile.from_bytes(Span(raw))

    @staticmethod
    def from_bytes(raw: Span[UInt8, _]) raises -> SafeTensorsFile:
        """Parse and validate a `.safetensors` archive from bytes."""
        if len(raw) < 8:
            raise Error(
                "Invalid safetensors data: expected at least 8 header bytes"
            )

        var header_len_u64: UInt64 = 0
        for i in range(8):
            header_len_u64 |= UInt64(raw[i]) << UInt64(8 * i)

        if header_len_u64 == 0:
            raise Error("Invalid safetensors header: header length is zero")
        if header_len_u64 > UInt64(MAX_HEADER_BYTES):
            raise Error(
                "Invalid safetensors header: length exceeds 100 MB limit"
            )
        var header_len = Int(header_len_u64)
        if header_len > len(raw) - 8:
            raise Error(
                "Invalid safetensors header: declared length exceeds file size"
            )

        var header_ptr = raw.unsafe_ptr().unsafe_offset(8).as_imm()
        var parser = _JsonParser(header_ptr, header_len)
        var metadata = Dict[String, String]()
        var tensors = Dict[String, SafeTensorMeta]()
        parser.parse_header(metadata, tensors)

        var data_offset = 8 + header_len
        var data_len = len(raw) - data_offset
        var ranges = List[_ByteRange](capacity=len(tensors))

        for entry in tensors.items():
            ref name = entry.key
            ref m = entry.value
            if (
                m.data_start < 0
                or m.data_end < m.data_start
                or m.data_end > data_len
            ):
                raise Error(
                    "Invalid data_offsets for tensor '"
                    + name
                    + "': out of bounds"
                )
            var nelems = 1
            for d_idx in range(len(m.shape)):
                var dim = m.shape[d_idx]
                if dim == 0:
                    nelems = 0
                    break
                if nelems > Int.max // dim:
                    raise Error(
                        "Shape element product overflows Int for tensor '"
                        + name
                        + "'"
                    )
                nelems *= dim
            var elem_bytes = dtype_byte_width(m.dtype)
            if nelems > Int.max // elem_bytes:
                raise Error("Byte size overflows Int for tensor '" + name + "'")
            var expected_bytes = nelems * elem_bytes
            if m.nbytes() != expected_bytes:
                raise Error(
                    "Byte length mismatch for tensor '"
                    + name
                    + "': header slice is "
                    + String(m.nbytes())
                    + " bytes, expected "
                    + String(expected_bytes)
                )
            ranges.append(_ByteRange(m.data_start, m.data_end))

        sort(ranges)
        for i in range(1, len(ranges)):
            if ranges[i - 1].end > ranges[i].start:
                raise Error(
                    "Overlapping tensor data_offsets in safetensors header"
                )

        var payload = List[UInt8](capacity=max(1, data_len))
        if data_len > 0:
            payload.extend(
                Span(
                    unsafe_ptr=raw.unsafe_ptr()
                    .unsafe_offset(data_offset)
                    .as_imm(),
                    length=data_len,
                )
            )
        return SafeTensorsFile(metadata^, tensors^, payload^)

    def contains(self, name: String) -> Bool:
        """Return whether a tensor named `name` exists in the archive."""
        return name in self.tensors

    def keys(self) -> List[String]:
        """Return all tensor names stored in the archive."""
        var out = List[String](capacity=len(self.tensors))
        for k in self.tensors.keys():
            out.append(k)
        return out^

    def meta(self, name: String) raises -> SafeTensorMeta:
        """Return a copy of the `SafeTensorMeta` for `name`."""
        var opt = self.tensors.get(name)
        if not opt:
            raise Error("Tensor not found in safetensors file: " + name)
        return opt.value().copy()

    def raw_ptr(
        self, name: String
    ) raises -> ImmPointer[UInt8, origin_of(self._data)]:
        """Return an immutable pointer to the raw bytes for `name`."""
        var opt = self.tensors.get(name)
        if not opt:
            raise Error("Tensor not found in safetensors file: " + name)
        ref m = opt.value()
        if m.nbytes() == 0:
            return (
                self._data.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[origin_of(self._data)]()
            )
        return (
            self._data.unsafe_ptr()
            .unsafe_offset(m.data_start)
            .as_imm()
            .unsafe_origin_cast[origin_of(self._data)]()
        )

    def get_tensor[dt: DType](self, name: String) raises -> Tensor[dt]:
        """Materialize tensor `name` as an owned `Tensor[dt]`."""
        var m = self.meta(name)
        if m.dtype != dt:
            raise Error(
                "Tensor '"
                + name
                + "' has dtype "
                + String(m.dtype)
                + ", expected "
                + String(dt)
            )
        var t_shape = m.tensor_shape()
        var out = Tensor[dt](t_shape)
        var nb = m.nbytes()
        if nb > 0:
            unsafe_memcpy(
                dest=out.data().unsafe_bitcast[UInt8](),
                src=self._data.unsafe_ptr()
                .unsafe_offset(m.data_start)
                .as_imm(),
                count=nb,
            )
        return out^


struct SafeTensorsWriter(Copyable, Movable):
    """Pure-Mojo serializer for HuggingFace `.safetensors` archives."""

    var metadata: Dict[String, String]
    """Optional `__metadata__` string dictionary written to the header."""
    var _names: List[String]
    var _dtypes: List[DType]
    var _shapes: List[List[Int]]
    var _starts: List[Int]
    var _ends: List[Int]
    var _payload: List[UInt8]

    def __init__(out self, var metadata: Optional[Dict[String, String]] = None):
        """Construct an empty `SafeTensorsWriter` with optional metadata."""
        if metadata:
            self.metadata = metadata.unsafe_take()
        else:
            self.metadata = Dict[String, String]()
        self._names = List[String]()
        self._dtypes = List[DType]()
        self._shapes = List[List[Int]]()
        self._starts = List[Int]()
        self._ends = List[Int]()
        self._payload = List[UInt8]()

    def _check_name(self, name: String) raises:
        if name == "__metadata__":
            raise Error("Tensor name '__metadata__' is reserved")
        for i in range(len(self._names)):
            if self._names[i] == name:
                raise Error("Duplicate tensor name: " + name)

    def add_tensor[
        dt: DType
    ](mut self, name: String, tensor: Tensor[dt]) raises:
        """Append a `Tensor[dt]` under `name` to the archive."""
        var nb = tensor.num_elements() * dtype_byte_width(dt)
        self.add_raw(
            name,
            dt,
            tensor.shape(),
            tensor.data().unsafe_bitcast[UInt8]().as_imm(),
            nb,
        )

    def add_raw(
        mut self,
        name: String,
        dt: DType,
        shape: TensorShape,
        ptr: ImmPointer[UInt8, _],
        nbytes: Int,
    ) raises:
        """Append a tensor from its dtype, shape, and contiguous bytes."""
        self._check_name(name)
        _ = dtype_to_safetensors(dt)
        var expected_bytes = shape.num_elements() * dtype_byte_width(dt)
        if nbytes != expected_bytes:
            raise Error(
                "Byte size mismatch for '"
                + name
                + "': expected "
                + String(expected_bytes)
                + ", got "
                + String(nbytes)
            )
        var start = len(self._payload)
        var end = start + nbytes
        if nbytes > 0:
            self._payload.extend(Span(unsafe_ptr=ptr, length=nbytes))
        self._names.append(name)
        self._dtypes.append(dt)
        self._shapes.append(shape.to_list())
        self._starts.append(start)
        self._ends.append(end)

    def to_bytes(self) raises -> List[UInt8]:
        """Serialize the header and tensor payload into `.safetensors` bytes."""
        var hdr = String("{")
        var wrote_any = False

        if len(self.metadata) > 0:
            hdr += '"__metadata__":{'
            var meta_first = True
            for entry in self.metadata.items():
                if not meta_first:
                    hdr += ","
                meta_first = False
                hdr += (
                    _escape_json_string(entry.key)
                    + ":"
                    + _escape_json_string(entry.value)
                )
            hdr += "}"
            wrote_any = True

        for i in range(len(self._names)):
            if wrote_any:
                hdr += ","
            wrote_any = True
            hdr += _escape_json_string(self._names[i]) + ':{"dtype":"'
            hdr += dtype_to_safetensors(self._dtypes[i])
            hdr += '","shape":['
            ref shp = self._shapes[i]
            for d in range(len(shp)):
                if d > 0:
                    hdr += ","
                hdr += String(shp[d])
            hdr += '],"data_offsets":['
            hdr += String(self._starts[i]) + "," + String(self._ends[i]) + "]}"

        hdr += "}"

        var hdr_bytes = hdr.as_bytes()
        var hdr_len_u64 = UInt64(len(hdr_bytes))
        var out = List[UInt8](capacity=8 + len(hdr_bytes) + len(self._payload))
        for i in range(8):
            out.append(UInt8((hdr_len_u64 >> UInt64(8 * i)) & 0xFF))
        out.extend(hdr_bytes)
        if len(self._payload) > 0:
            out.extend(Span(self._payload))
        return out^

    def save(self, path: String) raises:
        """Write the serialized `.safetensors` archive to disk at `path`."""
        var data = self.to_bytes()
        Path(path).write_bytes(Span(data))
