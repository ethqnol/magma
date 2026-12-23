from std.pathlib import Path


def _parse_hex_nibble(b: UInt8) raises -> Int:
    if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
        return Int(b - UInt8(ord("0")))
    if b >= UInt8(ord("a")) and b <= UInt8(ord("f")):
        return 10 + Int(b - UInt8(ord("a")))
    if b >= UInt8(ord("A")) and b <= UInt8(ord("F")):
        return 10 + Int(b - UInt8(ord("A")))
    raise Error("Invalid hex escape in vocab.json")


struct _VocabJsonParser[origin: ImmOrigin]:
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
            raise Error("Unexpected end of vocab.json")
        if self.data[unsafe_offset=self.pos] != expected:
            raise Error(
                "Unexpected character in vocab.json at byte " + String(self.pos)
            )
        self.pos += 1

    def _parse_u16_hex(mut self) raises -> UInt32:
        if self.pos + 4 > self.length:
            raise Error("Truncated \\u escape in vocab.json")
        var code: UInt32 = 0
        for _ in range(4):
            var nib = _parse_hex_nibble(self.data[unsafe_offset=self.pos])
            code = (code << 4) | UInt32(nib)
            self.pos += 1
        return code

    def parse_string(mut self) raises -> String:
        self.expect_byte(UInt8(ord('"')))
        var buf = List[UInt8](capacity=16)
        while self.pos < self.length:
            var b = self.data[unsafe_offset=self.pos]
            self.pos += 1
            if b == UInt8(ord('"')):
                return String(from_utf8=Span(buf))
            if b == UInt8(ord("\\")):
                if self.pos >= self.length:
                    raise Error("Truncated escape in vocab.json")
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
                            raise Error("Lone high surrogate in vocab.json")
                        self.pos += 2
                        var u2 = self._parse_u16_hex()
                        if u2 < 0xDC00 or u2 > 0xDFFF:
                            raise Error("Invalid low surrogate in vocab.json")
                        codepoint = (
                            0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00)
                        )
                    var cp_opt = Codepoint.from_u32(codepoint)
                    if not cp_opt:
                        raise Error("Invalid Unicode codepoint in vocab.json")
                    var cp_str = String(cp_opt.value())
                    var cp_bytes = cp_str.as_bytes()
                    for k in range(len(cp_bytes)):
                        buf.append(cp_bytes[k])
                else:
                    raise Error("Invalid escape sequence in vocab.json")
            else:
                buf.append(b)
        raise Error("Unterminated string in vocab.json")

    def parse_int(mut self) raises -> Int32:
        self.skip_ws()
        if self.pos >= self.length:
            raise Error("Expected integer ID in vocab.json")
        var b0 = self.data[unsafe_offset=self.pos]
        if b0 < UInt8(ord("0")) or b0 > UInt8(ord("9")):
            raise Error("Expected non-negative integer ID in vocab.json")
        var val: Int = 0
        while self.pos < self.length:
            var b = self.data[unsafe_offset=self.pos]
            if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                val = val * 10 + Int(b - UInt8(ord("0")))
                self.pos += 1
            else:
                break
        return Int32(val)

    def parse_vocab(mut self, mut encoder: Dict[String, Int32]) raises -> Int:
        self.expect_byte(UInt8(ord("{")))
        var max_id = -1
        if self.peek_byte() == Int(ord("}")):
            self.pos += 1
            return max_id
        while True:
            var tok = self.parse_string()
            self.expect_byte(UInt8(ord(":")))
            var tid = self.parse_int()
            encoder[tok] = tid
            if Int(tid) > max_id:
                max_id = Int(tid)
            var nxt = self.peek_byte()
            if nxt == Int(ord(",")):
                self.pos += 1
            elif nxt == Int(ord("}")):
                self.pos += 1
                return max_id
            else:
                raise Error("Expected ',' or '}' in vocab.json")


def _build_byte_encoder() -> List[String]:
    var bs = List[Int](capacity=256)
    var cs = List[Int](capacity=256)
    for b in range(33, 127):
        bs.append(b)
        cs.append(b)
    for b in range(161, 173):
        bs.append(b)
        cs.append(b)
    for b in range(174, 256):
        bs.append(b)
        cs.append(b)

    var present = List[Bool](length=256, fill=False)
    for i in range(len(bs)):
        present[bs[i]] = True

    var n = 0
    for b in range(256):
        if not present[b]:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    var table = List[String](length=256, fill="")
    for i in range(256):
        var cp_opt = Codepoint.from_u32(UInt32(cs[i]))
        if cp_opt:
            table[bs[i]] = String(cp_opt.value())
    return table^


def _build_byte_decoder(byte_encoder: List[String]) -> Dict[UInt32, UInt8]:
    var dec = Dict[UInt32, UInt8]()
    for b in range(256):
        for cp in byte_encoder[b].codepoints():
            dec[UInt32(cp)] = UInt8(b)
    return dec^


@always_inline
def _is_space(cp: UInt32) -> Bool:
    return (
        cp == 0x20
        or (cp >= 0x09 and cp <= 0x0D)
        or cp == 0xA0
        or (cp >= 0x2000 and cp <= 0x200A)
        or cp == 0x3000
    )


@always_inline
def _is_digit(cp: UInt32) -> Bool:
    return (cp >= 0x30 and cp <= 0x39) or (cp >= 0xFF10 and cp <= 0xFF19)


@always_inline
def _is_letter(cp: UInt32) -> Bool:
    if (cp >= 0x41 and cp <= 0x5A) or (cp >= 0x61 and cp <= 0x7A):
        return True
    if cp < 0x80:
        return False
    if (
        (cp >= 0xC0 and cp <= 0x02AF and cp != 0xD7 and cp != 0xF7)
        or (cp >= 0x0370 and cp <= 0x1FFF)
        or (cp >= 0x3040 and cp <= 0xA4CF)
        or (cp >= 0xAC00 and cp <= 0xD7AF)
    ):
        return True
    return False


def _slice_join(slices: List[String], start: Int, end: Int) -> String:
    var total_bytes = 0
    for i in range(start, end):
        total_bytes += slices[i].byte_length()
    var buf = List[UInt8](capacity=total_bytes)
    for i in range(start, end):
        var sp = slices[i].as_bytes()
        buf.extend(sp)
    return String(unsafe_from_utf8=Span(buf))


def _split_gpt2_chunks(text: String) -> List[String]:
    var slices = List[String]()
    var cps = List[UInt32]()
    for cp_slice in text.codepoint_slices():
        slices.append(String(cp_slice))
    for cp in text.codepoints():
        cps.append(UInt32(cp))

    var n = len(cps)
    var chunks = List[String]()
    var i = 0

    while i < n:
        var cp = cps[i]

        # 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd
        if cp == 0x27 and i + 1 < n:
            var c1 = cps[i + 1]
            if (
                c1 == UInt32(ord("s"))
                or c1 == UInt32(ord("t"))
                or c1 == UInt32(ord("m"))
                or c1 == UInt32(ord("d"))
            ):
                chunks.append(_slice_join(slices, i, i + 2))
                i += 2
                continue
            if i + 2 < n:
                var c2 = cps[i + 2]
                if (
                    (c1 == UInt32(ord("r")) and c2 == UInt32(ord("e")))
                    or (c1 == UInt32(ord("v")) and c2 == UInt32(ord("e")))
                    or (c1 == UInt32(ord("l")) and c2 == UInt32(ord("l")))
                ):
                    chunks.append(_slice_join(slices, i, i + 3))
                    i += 3
                    continue

        # 2. Optional single ASCII space followed by letters/digits/punct
        if cp == 0x20 and i + 1 < n and not _is_space(cps[i + 1]):
            var j = i + 1
            var nxt = cps[j]
            if _is_letter(nxt):
                while j < n and _is_letter(cps[j]):
                    j += 1
            elif _is_digit(nxt):
                while j < n and _is_digit(cps[j]):
                    j += 1
            else:
                while (
                    j < n
                    and not _is_space(cps[j])
                    and not _is_letter(cps[j])
                    and not _is_digit(cps[j])
                ):
                    j += 1
            chunks.append(_slice_join(slices, i, j))
            i = j
            continue

        # 3. Non-space token without leading space
        if not _is_space(cp):
            var j = i
            if _is_letter(cp):
                while j < n and _is_letter(cps[j]):
                    j += 1
            elif _is_digit(cp):
                while j < n and _is_digit(cps[j]):
                    j += 1
            else:
                while (
                    j < n
                    and not _is_space(cps[j])
                    and not _is_letter(cps[j])
                    and not _is_digit(cps[j])
                ):
                    j += 1
            chunks.append(_slice_join(slices, i, j))
            i = j
            continue

        # 4. Whitespace run (\s+(?!\S)|\s+)
        var j = i
        while j < n and _is_space(cps[j]):
            j += 1
        if j < n and (j - i) > 1:
            j -= 1
        chunks.append(_slice_join(slices, i, j))
        i = j

    return chunks^


struct GPT2Tokenizer(Copyable, Movable):
    """Pure-Mojo byte-level BPE tokenizer compatible with HuggingFace GPT-2."""

    var encoder: Dict[String, Int32]
    """Mapping from byte-encoded BPE token strings to integer IDs."""
    var decoder: List[String]
    """Inverse lookup table mapping integer token IDs to BPE strings."""
    var bpe_ranks: Dict[String, Int]
    """Merge priority table keyed by `"<left> <right>"`."""
    var byte_encoder: List[String]
    """256-entry GPT-2 byte-to-Unicode lookup table."""
    var byte_decoder: Dict[UInt32, UInt8]
    """Inverse Unicode-codepoint-to-byte lookup table."""
    var eos_token_id: Int32
    """End-of-text token ID (`50256` in standard GPT-2, or `-1` if absent)."""

    def __init__(
        out self,
        var encoder: Dict[String, Int32],
        var decoder: List[String],
        var bpe_ranks: Dict[String, Int],
        var byte_encoder: List[String],
        var byte_decoder: Dict[UInt32, UInt8],
        eos_token_id: Int32,
    ):
        """Construct a `GPT2Tokenizer` from pre-built vocabulary tables."""
        self.encoder = encoder^
        self.decoder = decoder^
        self.bpe_ranks = bpe_ranks^
        self.byte_encoder = byte_encoder^
        self.byte_decoder = byte_decoder^
        self.eos_token_id = eos_token_id

    @staticmethod
    def load(vocab_path: String, merges_path: String) raises -> GPT2Tokenizer:
        """Load a GPT-2 tokenizer from `vocab.json` and `merges.txt`."""
        var vocab_bytes = Path(vocab_path).read_bytes()
        var merges_text = Path(merges_path).read_text()
        return GPT2Tokenizer._from_raw(Span(vocab_bytes), merges_text)

    @staticmethod
    def from_strings(
        vocab_json: String, merges_txt: String
    ) raises -> GPT2Tokenizer:
        """Construct a GPT-2 tokenizer from in-memory JSON and merges text."""
        return GPT2Tokenizer._from_raw(vocab_json.as_bytes(), merges_txt)

    @staticmethod
    def _from_raw(
        vocab_bytes: Span[UInt8, _], merges_txt: String
    ) raises -> GPT2Tokenizer:
        var encoder = Dict[String, Int32]()
        var parser = _VocabJsonParser(
            vocab_bytes.unsafe_ptr().as_imm(), len(vocab_bytes)
        )
        var max_id = parser.parse_vocab(encoder)
        var decoder = List[String](length=max(0, max_id + 1), fill="")
        for entry in encoder.items():
            var tid = Int(entry.value)
            if tid >= 0 and tid < len(decoder):
                decoder[tid] = entry.key

        var bpe_ranks = Dict[String, Int]()
        var rank = 0
        for raw_line in merges_txt.split("\n"):
            var line = String(raw_line.removesuffix("\r"))
            if line.byte_length() == 0 or line.startswith("#"):
                continue
            bpe_ranks[line] = rank
            rank += 1

        var byte_encoder = _build_byte_encoder()
        var byte_decoder = _build_byte_decoder(byte_encoder)
        var eos_id = encoder.get("<|endoftext|>").or_else(Int32(-1))
        return GPT2Tokenizer(
            encoder^,
            decoder^,
            bpe_ranks^,
            byte_encoder^,
            byte_decoder^,
            eos_id,
        )

    def _bpe_chunk(self, chunk: String) -> List[String]:
        var raw = chunk.as_bytes()
        var word = List[String](capacity=len(raw))
        for i in range(len(raw)):
            word.append(self.byte_encoder[Int(raw[i])])

        while len(word) > 1:
            var best_rank = Int.max
            var best_first = String("")
            var best_second = String("")
            for i in range(len(word) - 1):
                var pair_key = word[i] + " " + word[i + 1]
                var r_opt = self.bpe_ranks.get(pair_key)
                if r_opt:
                    var r = r_opt.value()
                    if r < best_rank:
                        best_rank = r
                        best_first = word[i]
                        best_second = word[i + 1]
            if best_rank == Int.max:
                break

            var next_word = List[String](capacity=len(word))
            var i = 0
            while i < len(word):
                if (
                    i + 1 < len(word)
                    and word[i] == best_first
                    and word[i + 1] == best_second
                ):
                    next_word.append(best_first + best_second)
                    i += 2
                else:
                    next_word.append(word[i])
                    i += 1
            word = next_word^
        return word^

    def encode(self, text: String) -> List[Int32]:
        """Encode UTF-8 text into a list of GPT-2 token IDs."""
        var ids = List[Int32]()
        var chunks = _split_gpt2_chunks(text)
        for c in range(len(chunks)):
            var tokens = self._bpe_chunk(chunks[c])
            for t in range(len(tokens)):
                var id_opt = self.encoder.get(tokens[t])
                if id_opt:
                    ids.append(id_opt.value())
        return ids^

    def decode_token_bytes(self, token_id: Int32) -> List[UInt8]:
        """Decode a single token ID into its raw UTF-8 byte sequence."""
        var out = List[UInt8]()
        var idx = Int(token_id)
        if idx < 0 or idx >= len(self.decoder):
            return out^
        for cp in self.decoder[idx].codepoints():
            var b_opt = self.byte_decoder.get(UInt32(cp))
            if b_opt:
                out.append(b_opt.value())
        return out^

    def decode_bytes(self, ids: List[Int32]) -> List[UInt8]:
        """Decode a sequence of token IDs into raw UTF-8 bytes."""
        var out = List[UInt8]()
        for i in range(len(ids)):
            var tok_bytes = self.decode_token_bytes(ids[i])
            if len(tok_bytes) > 0:
                out.extend(Span(tok_bytes))
        return out^

    def decode(self, ids: List[Int32]) -> String:
        """Decode a sequence of token IDs into a UTF-8 `String`."""
        var bytes = self.decode_bytes(ids)
        try:
            return String(from_utf8=Span(bytes))
        except:
            return String(unsafe_from_utf8=Span(bytes))
