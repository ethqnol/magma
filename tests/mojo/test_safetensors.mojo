from std.os import remove
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Symbol, Tensor, TensorShape
from magma.nn import Module, optim
from magma.utils.safetensors import (
    SafeTensorMeta,
    SafeTensorsFile,
    SafeTensorsWriter,
)


def _make_archive_with_raw_header(
    header_json: String, payload: List[UInt8]
) -> List[UInt8]:
    var hdr_bytes = header_json.as_bytes()
    var hdr_len = UInt64(len(hdr_bytes))
    var out = List[UInt8](capacity=8 + len(hdr_bytes) + len(payload))
    for i in range(8):
        out.append(UInt8((hdr_len >> UInt64(8 * i)) & 0xFF))
    out.extend(hdr_bytes)
    if len(payload) > 0:
        out.extend(Span(payload))
    return out^


def test_roundtrip_multi_dtype_and_metadata() raises:
    var meta = Dict[String, String]()
    meta["format"] = "pt"
    meta["escaped"] = 'quote "here" \\ slash\nnewline\tcafe\u00e9'

    var writer = SafeTensorsWriter(meta^)

    var t_f32 = Tensor[DType.float32](2, 3)
    t_f32[0] = -1.5
    t_f32[1] = 0.0
    t_f32[2] = 2.25
    t_f32[3] = 3.5
    t_f32[4] = -4.125
    t_f32[5] = 100.75
    writer.add_tensor("w.f32", t_f32)

    var t_f64 = Tensor[DType.float64](2)
    t_f64[0] = 1.23456789012345
    t_f64[1] = -9.87654321098765
    writer.add_tensor("w.f64", t_f64)

    var t_f16 = Tensor[DType.float16](3)
    t_f16[0] = Float16(0.5)
    t_f16[1] = Float16(-2.0)
    t_f16[2] = Float16(7.5)
    writer.add_tensor("w.f16", t_f16)

    var t_bf16 = Tensor[DType.bfloat16](2, 2)
    t_bf16[0] = BFloat16(1.0)
    t_bf16[1] = BFloat16(-3.5)
    t_bf16[2] = BFloat16(0.25)
    t_bf16[3] = BFloat16(12.0)
    writer.add_tensor("w.bf16", t_bf16)

    var t_i32 = Tensor[DType.int32](3)
    t_i32[0] = -42
    t_i32[1] = 0
    t_i32[2] = 123456
    writer.add_tensor("w.i32", t_i32)

    var t_i64 = Tensor[DType.int64](2)
    t_i64[0] = -9_000_000_000
    t_i64[1] = 9_000_000_000
    writer.add_tensor("w.i64", t_i64)

    var t_bool = Tensor[DType.bool](4)
    t_bool[0] = True
    t_bool[1] = False
    t_bool[2] = False
    t_bool[3] = True
    writer.add_tensor("w.bool", t_bool)

    var t_scalar = Tensor[DType.float32](TensorShape())
    t_scalar[0] = 42.5
    writer.add_tensor("w.scalar", t_scalar)

    var t_empty = Tensor[DType.float32](0, 4)
    writer.add_tensor("w.empty", t_empty)

    var tmp_path = "/tmp/magma_test_roundtrip.safetensors"
    writer.save(tmp_path)

    var sf = SafeTensorsFile.load(tmp_path)
    remove(tmp_path)

    assert_equal(len(sf.metadata), 2)
    assert_equal(sf.metadata["format"], "pt")
    assert_equal(
        sf.metadata["escaped"], 'quote "here" \\ slash\nnewline\tcafe\u00e9'
    )
    assert_equal(len(sf.keys()), 9)
    assert_true(sf.contains("w.f32"))
    assert_false(sf.contains("missing"))

    var out_f32 = sf.get_tensor[DType.float32]("w.f32")
    assert_equal(out_f32.shape(), TensorShape(2, 3))
    for i in range(6):
        assert_equal(out_f32[i], t_f32[i])

    var out_f64 = sf.get_tensor[DType.float64]("w.f64")
    for i in range(2):
        assert_equal(out_f64[i], t_f64[i])

    var out_f16 = sf.get_tensor[DType.float16]("w.f16")
    for i in range(3):
        assert_equal(out_f16[i], t_f16[i])

    var out_bf16 = sf.get_tensor[DType.bfloat16]("w.bf16")
    for i in range(4):
        assert_equal(out_bf16[i], t_bf16[i])

    var out_i32 = sf.get_tensor[DType.int32]("w.i32")
    for i in range(3):
        assert_equal(out_i32[i], t_i32[i])

    var out_i64 = sf.get_tensor[DType.int64]("w.i64")
    for i in range(2):
        assert_equal(out_i64[i], t_i64[i])

    var out_bool = sf.get_tensor[DType.bool]("w.bool")
    for i in range(4):
        assert_equal(out_bool[i], t_bool[i])

    var out_scalar = sf.get_tensor[DType.float32]("w.scalar")
    assert_equal(out_scalar.shape(), TensorShape())
    assert_equal(out_scalar[0], Float32(42.5))

    var out_empty = sf.get_tensor[DType.float32]("w.empty")
    assert_equal(out_empty.shape(), TensorShape(0, 4))
    assert_equal(out_empty.num_elements(), 0)


def test_unicode_escape_and_header_padding() raises:
    # Header with \\uXXXX escapes (including surrogate pair) and trailing spaces.
    var payload: List[UInt8] = [0x00, 0x00, 0x80, 0x3F]  # 1.0f32
    var hdr = (
        '{"__metadata__":{"u":"\\u0041\\u00e9\\uD83D\\uDD25"},'
        '"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}   '
    )
    var raw = _make_archive_with_raw_header(hdr, payload)
    var sf = SafeTensorsFile.from_bytes(Span(raw))
    assert_equal(sf.metadata["u"], "A\u00e9🔥")
    var t = sf.get_tensor[DType.float32]("t")
    assert_equal(t[0], Float32(1.0))


def test_validation_errors() raises:
    # 1. Truncated < 8 bytes
    with assert_raises():
        var short: List[UInt8] = [1, 2, 3]
        _ = SafeTensorsFile.from_bytes(Span(short))

    # 2. Zero header length
    with assert_raises():
        var zero_hdr: List[UInt8] = [0, 0, 0, 0, 0, 0, 0, 0]
        _ = SafeTensorsFile.from_bytes(Span(zero_hdr))

    # 3. Header length exceeds total file size
    with assert_raises():
        var big_hdr: List[UInt8] = [200, 0, 0, 0, 0, 0, 0, 0, 123, 125]
        _ = SafeTensorsFile.from_bytes(Span(big_hdr))

    # 4. Malformed JSON / trailing garbage
    with assert_raises():
        var bad = _make_archive_with_raw_header("{bad", List[UInt8]())
        _ = SafeTensorsFile.from_bytes(Span(bad))

    with assert_raises():
        var trailing = _make_archive_with_raw_header(
            "{} garbage", List[UInt8]()
        )
        _ = SafeTensorsFile.from_bytes(Span(trailing))

    # 5. Missing required fields
    with assert_raises():
        var missing_off = _make_archive_with_raw_header(
            '{"a":{"dtype":"F32","shape":[1]}}', List[UInt8](length=4, fill=0)
        )
        _ = SafeTensorsFile.from_bytes(Span(missing_off))

    # 6. Unknown dtype
    with assert_raises():
        var bad_dt = _make_archive_with_raw_header(
            '{"a":{"dtype":"C64","shape":[1],"data_offsets":[0,8]}}',
            List[UInt8](length=8, fill=0),
        )
        _ = SafeTensorsFile.from_bytes(Span(bad_dt))

    # 7. Out-of-bounds data_offsets
    with assert_raises():
        var oob = _make_archive_with_raw_header(
            '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}',
            List[UInt8](length=4, fill=0),
        )
        _ = SafeTensorsFile.from_bytes(Span(oob))

    # 8. Byte size mismatch vs shape * dtype
    with assert_raises():
        var mismatch = _make_archive_with_raw_header(
            '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}',
            List[UInt8](length=4, fill=0),
        )
        _ = SafeTensorsFile.from_bytes(Span(mismatch))

    # 9. Overlapping data_offsets
    with assert_raises():
        var overlap = _make_archive_with_raw_header(
            (
                '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                '"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}'
            ),
            List[UInt8](length=12, fill=0),
        )
        _ = SafeTensorsFile.from_bytes(Span(overlap))

    # 10. Wrong dtype requested on get_tensor
    var valid = _make_archive_with_raw_header(
        '{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
        List[UInt8](length=4, fill=0),
    )
    var sf = SafeTensorsFile.from_bytes(Span(valid))
    with assert_raises():
        _ = sf.get_tensor[DType.float64]("a")

    # 11. Duplicate name or reserved __metadata__ in writer
    var w = SafeTensorsWriter()
    var t = Tensor[DType.float32](2)
    with assert_raises():
        w.add_tensor("__metadata__", t)
    w.add_tensor("x", t)
    with assert_raises():
        w.add_tensor("x", t)


struct CheckpointNet(Copyable, Module, Movable):
    var fc1: nn.Linear
    var norm: nn.RMSNorm
    var fc2: nn.Linear

    def __init__(out self):
        self.fc1 = nn.Linear(4, 6)
        self.norm = nn.RMSNorm(6)
        self.fc2 = nn.Linear(6, 2)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = F.silu(g, self.norm(g, self.fc1(g, x)))
        return self.fc2(g, h)


def test_model_checkpoint_save_and_load() raises:
    def build_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(3, 4))
        var tgt = g.input(TensorShape(3, 2))
        var net = CheckpointNet()
        var pred = net(g, x)
        g.out(pred)
        var loss_fn = nn.MSELoss()
        g.loss(loss_fn(g, pred, tgt))
        return g^

    comptime g = build_graph()
    var m1 = nn.Model[g](seed=101)
    var opt = optim.AdamW[g](m1.parameters, lr=0.05, weight_decay=0.01)

    var x = Tensor[DType.float32](3, 4)
    var tgt = Tensor[DType.float32](3, 2)
    for i in range(12):
        x[i] = Float32((i % 5) - 2) * 0.3
    for i in range(6):
        tgt[i] = Float32(i % 2) * 0.8 - 0.2

    for _ in range(8):
        _ = m1.forward(x, tgt)
        opt.zero_grad()
        m1.backward()
        opt.step()

    m1.eval()
    var pred1 = m1.inference(x, tgt)[0].copy()

    var ckpt_path = "/tmp/magma_test_ckpt.safetensors"
    var meta = Dict[String, String]()
    meta["step"] = "8"
    m1.save_safetensors(ckpt_path, metadata=meta^)

    var m2 = nn.Model[g](seed=999)
    # Re-randomize fc2 weights to guarantee m2 differs before loading.
    comptime last_param = g.params.symbols[len(g.params) - 1]
    var diff_w = m2.parameters.tensors.to_tensor[DType.float32](last_param)
    diff_w[0] = diff_w[0] + 5.0
    m2.parameters.tensors.copy_in(last_param, diff_w)

    m2.eval()
    var pred_before = m2.inference(x, tgt)[0].copy()
    assert_true(abs(pred_before[0] - pred1[0]) > 1e-3)

    m2.load_safetensors(ckpt_path)
    var pred2 = m2.inference(x, tgt)[0].copy()
    for i in range(pred1.num_elements()):
        assert_equal(pred2[i], pred1[i])

    # Custom symbol->name mapping + strict=True / strict=False behavior.
    comptime p0_name = g.params.symbols[0].name
    comptime p1_name = g.params.symbols[1].name
    var names = Dict[UInt32, String]()
    names[p0_name] = "fc1.weight"
    var named_path = "/tmp/magma_test_named_ckpt.safetensors"
    m1.save_safetensors(named_path, names=names^)

    var partial_names = Dict[UInt32, String]()
    partial_names[p0_name] = "fc1.weight"
    partial_names[p1_name] = "missing.bias"

    with assert_raises():
        m2.load_safetensors(named_path, names=partial_names.copy(), strict=True)

    m2.load_safetensors(named_path, names=partial_names^, strict=False)

    # Shape mismatch against wrong graph rejects cleanly.
    def build_wrong_graph() -> Graph:
        var wg = Graph()
        var wx = wg.input(TensorShape(3, 5))
        var wt = wg.input(TensorShape(3, 2))
        var fc = nn.Linear(5, 2)
        var wp = fc(wg, wx)
        wg.out(wp)
        wg.loss(F.mse_loss(wg, wp, wt))
        return wg^

    comptime wg = build_wrong_graph()
    comptime wp0_name = wg.params.symbols[0].name
    var m_wrong = nn.Model[wg]()
    var wrong_names = Dict[UInt32, String]()
    wrong_names[wp0_name] = "fc1.weight"
    with assert_raises():
        m_wrong.load_safetensors(named_path, names=wrong_names^, strict=True)

    remove(ckpt_path)
    remove(named_path)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
