from std.os import remove
from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal, assert_equal

from magma import Tensor, TensorShape
from magma.utils.safetensors import SafeTensorsFile, SafeTensorsWriter

from tests import to_numpy, to_tensor


def test_python_written_safetensors_to_magma() raises:
    var torch = Python.import_module("torch")
    var json = Python.import_module("json")
    var struct_mod = Python.import_module("struct")
    var builtins = Python.import_module("builtins")

    var t_f32 = torch.tensor(
        [[1.25, -2.5, 3.75], [0.0, 4.5, -0.125]], dtype=torch.float32
    )
    var t_f64 = torch.tensor([1e-9, -3.141592653589793], dtype=torch.float64)
    var t_bf16 = torch.tensor([1.0, -2.5, 0.5, 8.0], dtype=torch.bfloat16)
    var t_i64 = torch.tensor([-100, 0, 9999999999], dtype=torch.int64)

    var b_f32 = t_f32.contiguous().numpy().tobytes()
    var b_f64 = t_f64.contiguous().numpy().tobytes()
    var b_bf16 = t_bf16.contiguous().view(torch.uint16).numpy().tobytes()
    var b_i64 = t_i64.contiguous().numpy().tobytes()

    var o0 = 0
    var o1 = Int(py=builtins.len(b_f32))
    var o2 = o1 + Int(py=builtins.len(b_f64))
    var o3 = o2 + Int(py=builtins.len(b_bf16))
    var o4 = o3 + Int(py=builtins.len(b_i64))

    var hdr_obj = Python.dict()
    var meta = Python.dict()
    meta["source"] = "pytorch"
    hdr_obj["__metadata__"] = meta

    var e_f32 = Python.dict()
    e_f32["dtype"] = "F32"
    e_f32["shape"] = Python.list(2, 3)
    e_f32["data_offsets"] = Python.list(o0, o1)
    hdr_obj["t_f32"] = e_f32

    var e_f64 = Python.dict()
    e_f64["dtype"] = "F64"
    e_f64["shape"] = Python.list(2)
    e_f64["data_offsets"] = Python.list(o1, o2)
    hdr_obj["t_f64"] = e_f64

    var e_bf16 = Python.dict()
    e_bf16["dtype"] = "BF16"
    e_bf16["shape"] = Python.list(4)
    e_bf16["data_offsets"] = Python.list(o2, o3)
    hdr_obj["t_bf16"] = e_bf16

    var e_i64 = Python.dict()
    e_i64["dtype"] = "I64"
    e_i64["shape"] = Python.list(3)
    e_i64["data_offsets"] = Python.list(o3, o4)
    hdr_obj["t_i64"] = e_i64

    var hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    # Pad header with spaces to 8-byte alignment like HuggingFace writer.
    var pad = (8 - (Int(py=builtins.len(hdr_bytes)) % 8)) % 8
    var padded_hdr = hdr_bytes + (PythonObject(" ").encode("utf-8") * pad)
    var prefix = struct_mod.pack("<Q", builtins.len(padded_hdr))

    var path = "/tmp/magma_py_to_mojo.safetensors"
    var fh = builtins.open(path, "wb")
    fh.write(prefix + padded_hdr + b_f32 + b_f64 + b_bf16 + b_i64)
    fh.close()

    var sf = SafeTensorsFile.load(path)
    remove(path)

    assert_equal(sf.metadata["source"], "pytorch")

    var m_f32 = sf.get_tensor[DType.float32]("t_f32")
    var exp_f32 = to_tensor[DType.float32](t_f32.numpy())
    assert_equal(m_f32.shape(), exp_f32.shape())
    for i in range(m_f32.num_elements()):
        assert_equal(m_f32[i], exp_f32[i])

    var m_f64 = sf.get_tensor[DType.float64]("t_f64")
    var exp_f64 = to_tensor[DType.float64](t_f64.numpy())
    for i in range(m_f64.num_elements()):
        assert_equal(m_f64[i], exp_f64[i])

    var m_bf16 = sf.get_tensor[DType.bfloat16]("t_bf16")
    var py_bf16 = t_bf16.to(torch.float32).numpy()
    for i in range(m_bf16.num_elements()):
        assert_almost_equal(
            Float32(m_bf16[i]), Float32(py=py_bf16[i]), atol=1e-6
        )

    var m_i64 = sf.get_tensor[DType.int64]("t_i64")
    var py_i64 = t_i64.numpy()
    for i in range(m_i64.num_elements()):
        assert_equal(m_i64[i], Int64(py=py_i64[i]))


def test_magma_written_safetensors_to_python() raises:
    var torch = Python.import_module("torch")
    var np = Python.import_module("numpy")
    var json = Python.import_module("json")
    var struct_mod = Python.import_module("struct")
    var builtins = Python.import_module("builtins")

    var meta = Dict[String, String]()
    meta["framework"] = "magma"
    var w = SafeTensorsWriter(meta^)

    var a = Tensor[DType.float32](2, 2)
    a[0] = 0.5
    a[1] = -1.25
    a[2] = 3.0
    a[3] = 7.5
    w.add_tensor("layer.weight", a)

    var b = Tensor[DType.bfloat16](3)
    b[0] = BFloat16(2.0)
    b[1] = BFloat16(-0.5)
    b[2] = BFloat16(4.25)
    w.add_tensor("layer.bf16", b)

    var path = "/tmp/magma_mojo_to_py.safetensors"
    w.save(path)

    var fh = builtins.open(path, "rb")
    var raw = fh.read()
    fh.close()
    remove(path)

    var hdr_len = Int(py=struct_mod.unpack("<Q", raw[:8])[0])
    var hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    var payload = raw[8 + hdr_len :]

    assert_equal(String(py=hdr["__metadata__"]["framework"]), "magma")

    var w_off = hdr["layer.weight"]["data_offsets"]
    var w_arr = np.frombuffer(
        payload[Int(py=w_off[0]) : Int(py=w_off[1])], dtype=np.float32
    ).reshape(2, 2)
    var w_torch = torch.from_numpy(w_arr.copy())
    var expected_a = to_numpy(a)
    for r in range(2):
        for c in range(2):
            assert_equal(
                Float32(py=w_torch[r][c].item()),
                Float32(py=expected_a[r][c]),
            )

    var b_off = hdr["layer.bf16"]["data_offsets"]
    var b_u16 = np.frombuffer(
        payload[Int(py=b_off[0]) : Int(py=b_off[1])], dtype=np.uint16
    )
    var b_torch = torch.from_numpy(b_u16.copy()).view(torch.bfloat16)
    var b_f32 = b_torch.to(torch.float32)
    for i in range(3):
        assert_equal(Float32(py=b_f32[i].item()), Float32(b[i]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
