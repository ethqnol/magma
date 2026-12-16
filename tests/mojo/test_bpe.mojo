from std.testing import TestSuite, assert_equal, assert_true

from examples.gpt2_bpe import (
    GPT2Tokenizer,
    _build_byte_decoder,
    _build_byte_encoder,
)


def test_byte_encoder_bijection() raises:
    var enc = _build_byte_encoder()
    var dec = _build_byte_decoder(enc)
    assert_equal(len(enc), 256)
    assert_equal(len(dec), 256)

    for b in range(256):
        var s = enc[b]
        assert_true(s.byte_length() > 0)
        var cp_count = 0
        for cp in s.codepoints():
            cp_count += 1
            assert_equal(Int(dec[UInt32(cp)]), b)
        assert_equal(cp_count, 1)


def test_bpe_encode_decode_and_merges() raises:
    var enc = _build_byte_encoder()

    # Build a small vocab containing all 256 single-byte tokens + merged tokens.
    var vocab_json = String("{")
    var next_id = 0
    for b in range(256):
        if next_id > 0:
            vocab_json += ","
        var tok = enc[b]
        if tok == '"':
            vocab_json += '"\\"":' + String(next_id)
        elif tok == "\\":
            vocab_json += '"\\\\":' + String(next_id)
        else:
            vocab_json += '"' + tok + '":' + String(next_id)
        next_id += 1

    # Add merged BPE tokens and <|endoftext|>.
    var extra_tokens: List[String] = [
        "he",
        "ll",
        "llo",
        "hello",
        enc[32] + "w",
        enc[32] + "wo",
        enc[32] + "wor",
        enc[32] + "worl",
        enc[32] + "world",
        "'m",
        "n't",
        "12",
        "123",
        "!!",
        "<|endoftext|>",
    ]
    for i in range(len(extra_tokens)):
        vocab_json += ',"' + extra_tokens[i] + '":' + String(next_id)
        next_id += 1
    vocab_json += "}"

    var sp = enc[32]
    var merges_txt = String(
        "#version: 0.2\n"
        + "h e\n"
        + "l l\n"
        + "ll o\n"
        + "he llo\n"
        + sp
        + " w\n"
        + sp
        + "w o\n"
        + sp
        + "wo r\n"
        + sp
        + "wor l\n"
        + sp
        + "worl d\n"
        + "' m\n"
        + "n 't\n"
        + "1 2\n"
        + "12 3\n"
        + "! !\n"
    )

    var tok = GPT2Tokenizer.from_strings(vocab_json, merges_txt)
    assert_equal(tok.eos_token_id, Int32(next_id - 1))

    # Contraction + space-word + digits + punctuation.
    var s1 = String("hello world!! I'm 123")
    var ids1 = tok.encode(s1)
    assert_equal(tok.decode(ids1), s1)
    assert_equal(ids1[0], tok.encoder["hello"])
    assert_equal(ids1[1], tok.encoder[sp + "world"])
    assert_equal(ids1[2], tok.encoder["!!"])
    assert_equal(ids1[3], tok.encoder[sp])
    assert_equal(ids1[4], tok.encoder["I"])
    assert_equal(ids1[5], tok.encoder["'m"])
    assert_equal(ids1[6], tok.encoder[sp])
    assert_equal(ids1[7], tok.encoder["123"])

    # Multi-byte UTF-8 round-trip (café + emoji split into single-byte tokens).
    var s2 = String("café 🔥")
    var ids2 = tok.encode(s2)
    assert_equal(tok.decode(ids2), s2)

    # Incremental byte streaming reconstructs multi-byte UTF-8 cleanly.
    var streamed = List[UInt8]()
    for i in range(len(ids2)):
        var b = tok.decode_token_bytes(ids2[i])
        streamed.extend(Span(b))
    assert_equal(String(from_utf8=Span(streamed)), s2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
