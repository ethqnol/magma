from std.math import sqrt
from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal
from std.utils.numerics import max_finite

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
from magma.nn import optim
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def make_f64_data(n: Int, seed_val: Int, scale: Float64 = 0.5) -> List[Float64]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float64](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(v * scale)
    return out^


def _torch_dtype[dt: DType](torch: PythonObject) raises -> PythonObject:
    comptime if dt == DType.bfloat16:
        return torch.bfloat16
    elif dt == DType.float64:
        return torch.float64
    return torch.float32


def _from_torch(py_t: PythonObject) raises -> Tensor[DType.float64]:
    var np_arr = py_t.detach().cpu().double().numpy()
    return to_tensor[DType.float64](np_arr)


def _py_rope(
    torch: PythonObject,
    x: PythonObject,
    base: Float64,
    offset: Int,
) raises -> PythonObject:
    var seq_len = Int(py=x.shape[-2])
    var head_dim = Int(py=x.shape[-1])
    var half_d = head_dim // 2
    var i = torch.arange(0, half_d, dtype=torch.float64)
    var inv_freq = 1.0 / (base ** (2.0 * i / Float64(head_dim)))
    var pos = torch.arange(offset, offset + seq_len, dtype=torch.float64)
    var freqs = torch.outer(pos, inv_freq)
    var cos_t = torch.cos(freqs).to(x.dtype)
    var sin_t = torch.sin(freqs).to(x.dtype)
    var chunks = x.chunk(2, dim=-1)
    var x1 = chunks[0]
    var x2 = chunks[1]
    var y1 = x1 * cos_t - x2 * sin_t
    var y2 = x1 * sin_t + x2 * cos_t
    var pair = Python.list()
    pair.append(y1)
    pair.append(y2)
    return torch.cat(pair, dim=-1)


def check_rope_torch_parity[
    dt: DType, base: Float64, offset: Int
](atol: Float64) raises:
    comptime shape = TensorShape(2, 3, 5, 8)
    comptime n_elem = shape.num_elements()

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var xr = make_f64_data(n_elem, 42, 0.8)
        var xv = List[Scalar[dt]](capacity=n_elem)
        for i in range(n_elem):
            xv.append(Scalar[dt](xr[i]))
        var x = g.param(shape, init=Param(xv), dtype=dt)
        var y = F.rope(g, x, base=base, offset=offset)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime x_sym = g.params.symbols[0]
    comptime y_sym = g.outputs[0]
    var model = nn.Model[g, dt](inference_only=True)

    var ug = Tensor[dt](shape)
    var ugr = make_f64_data(n_elem, 99, 1.0)
    for i in range(n_elem):
        ug[i] = Scalar[dt](ugr[i])

    model.run()
    model.backward(ug)

    var torch = Python.import_module("torch")
    var py_dt = _torch_dtype[dt](torch)
    var mx = model.tensor[dt](x_sym).to_tensor()
    var t_x = (
        torch.from_numpy(to_numpy(mx)).to(py_dt).detach().requires_grad_(True)
    )
    var t_ug = torch.from_numpy(to_numpy(ug)).to(py_dt)

    var py_y = _py_rope(torch, t_x, base, offset)
    _ = py_y.backward(t_ug)

    var ref_y = _from_torch(py_y)
    var ref_dx = _from_torch(t_x.grad)
    var mojo_y = model.tensor[dt](y_sym)
    var mojo_dx = model.grad[dt](x_sym)

    for i in range(n_elem):
        assert_almost_equal(Float64(mojo_y[i]), ref_y[i], atol=atol, rtol=atol)
        assert_almost_equal(
            Float64(mojo_dx[i]), ref_dx[i], atol=atol, rtol=atol
        )


def test_rope_torch_parity() raises:
    check_rope_torch_parity[DType.float32, 10000.0, 0](1e-5)
    check_rope_torch_parity[DType.float64, 10000.0, 0](1e-11)
    check_rope_torch_parity[DType.bfloat16, 10000.0, 0](5e-2)
    check_rope_torch_parity[DType.float64, 500000.0, 5](1e-11)


def check_sdpa_torch_parity[dt: DType, is_causal: Bool](atol: Float64) raises:
    comptime shape = TensorShape(2, 3, 5, 6)
    comptime n_elem = shape.num_elements()

    def create_graph() -> Graph:
        var g = Graph(default_dtype=dt)
        var qr = make_f64_data(n_elem, 101, 0.5)
        var kr = make_f64_data(n_elem, 102, 0.5)
        var vr = make_f64_data(n_elem, 103, 0.5)
        var qv = List[Scalar[dt]](capacity=n_elem)
        var kv = List[Scalar[dt]](capacity=n_elem)
        var vv = List[Scalar[dt]](capacity=n_elem)
        for i in range(n_elem):
            qv.append(Scalar[dt](qr[i]))
            kv.append(Scalar[dt](kr[i]))
            vv.append(Scalar[dt](vr[i]))
        var q = g.param(shape, init=Param(qv), dtype=dt)
        var k = g.param(shape, init=Param(kv), dtype=dt)
        var v = g.param(shape, init=Param(vv), dtype=dt)
        var y = F.scaled_dot_product_attention(g, q, k, v, is_causal=is_causal)
        g.out(y)
        return g^

    comptime g = create_graph()
    comptime q_sym = g.params.symbols[0]
    comptime k_sym = g.params.symbols[1]
    comptime v_sym = g.params.symbols[2]
    comptime y_sym = g.outputs[0]

    var model = nn.Model[g, dt](inference_only=True)
    var ug = Tensor[dt](shape)
    var ugr = make_f64_data(n_elem, 104, 1.0)
    for i in range(n_elem):
        ug[i] = Scalar[dt](ugr[i])

    model.run()
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = _torch_dtype[dt](torch)

    var t_q = (
        torch.from_numpy(to_numpy(model.tensor[dt](q_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var t_k = (
        torch.from_numpy(to_numpy(model.tensor[dt](k_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var t_v = (
        torch.from_numpy(to_numpy(model.tensor[dt](v_sym).to_tensor()))
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var t_ug = torch.from_numpy(to_numpy(ug)).to(py_dt)

    var py_y = F_torch.scaled_dot_product_attention(
        t_q, t_k, t_v, is_causal=is_causal
    )
    _ = py_y.backward(t_ug)

    var ref_y = _from_torch(py_y)
    var ref_dq = _from_torch(t_q.grad)
    var ref_dk = _from_torch(t_k.grad)
    var ref_dv = _from_torch(t_v.grad)

    var mojo_y = model.tensor[dt](y_sym)
    var mojo_dq = model.grad[dt](q_sym)
    var mojo_dk = model.grad[dt](k_sym)
    var mojo_dv = model.grad[dt](v_sym)

    for i in range(n_elem):
        assert_almost_equal(Float64(mojo_y[i]), ref_y[i], atol=atol, rtol=atol)
        assert_almost_equal(
            Float64(mojo_dq[i]), ref_dq[i], atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_dk[i]), ref_dk[i], atol=atol, rtol=atol
        )
        assert_almost_equal(
            Float64(mojo_dv[i]), ref_dv[i], atol=atol, rtol=atol
        )


def test_sdpa_causal_and_non_causal_torch_parity() raises:
    check_sdpa_torch_parity[DType.float32, True](1e-5)
    check_sdpa_torch_parity[DType.float64, True](1e-11)
    check_sdpa_torch_parity[DType.bfloat16, True](5e-2)
    check_sdpa_torch_parity[DType.float32, False](1e-5)
    check_sdpa_torch_parity[DType.float64, False](1e-11)


def test_gqa_rope_attention_adamw_torch_parity() raises:
    comptime B = 2
    comptime T = 4
    comptime D = 8
    comptime H = 4
    comptime H_KV = 2
    comptime Dh = D // H

    def create_graph() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var x = g.input(TensorShape(B, T, D), dtype=DType.float64)
        var tgt = g.input(TensorShape(B, T, D), dtype=DType.float64)
        var mha = nn.MultiHeadAttention(
            embed_dim=D,
            num_heads=H,
            num_kv_heads=H_KV,
            bias=False,
            is_causal=True,
            use_rope=True,
        )
        var y = mha(g, x)
        g.out(y)
        g.loss(F.mse_loss(g, y, tgt))
        return g^

    comptime g = create_graph()
    comptime train_params = optim.get_trainable_parameters(g)
    comptime wq_sym = train_params[0]
    comptime wk_sym = train_params[1]
    comptime wv_sym = train_params[2]
    comptime wo_sym = train_params[3]

    var model = nn.Model[g, DType.float64]()
    var opt = optim.AdamW[g](model.parameters, lr=1e-2, weight_decay=0.05)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")

    var twq = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](wq_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )
    var twk = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](wk_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )
    var twv = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](wv_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )
    var two = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float64](wo_sym).to_tensor())
        )
        .detach()
        .requires_grad_(True)
    )
    var params = Python.list()
    params.append(twq)
    params.append(twk)
    params.append(twv)
    params.append(two)
    var py_opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.05)

    for step_idx in range(4):
        var xr = make_f64_data(B * T * D, 500 + step_idx, 0.5)
        var tr = make_f64_data(B * T * D, 600 + step_idx, 0.5)
        var x_t = Tensor[DType.float64](B, T, D)
        var tgt_t = Tensor[DType.float64](B, T, D)
        for i in range(B * T * D):
            x_t[i] = xr[i]
            tgt_t[i] = tr[i]

        var mojo_loss = model.forward(x_t, tgt_t)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        var tx = torch.from_numpy(to_numpy(x_t))
        var ttgt = torch.from_numpy(to_numpy(tgt_t))
        var q = torch.matmul(tx, twq).reshape(B, T, H, Dh).transpose(1, 2)
        var k = torch.matmul(tx, twk).reshape(B, T, H_KV, Dh).transpose(1, 2)
        var v = torch.matmul(tx, twv).reshape(B, T, H_KV, Dh).transpose(1, 2)
        q = _py_rope(torch, q, 10000.0, 0)
        k = _py_rope(torch, k, 10000.0, 0)
        k = k.repeat_interleave(H // H_KV, dim=1)
        v = v.repeat_interleave(H // H_KV, dim=1)
        var ctx = F_torch.scaled_dot_product_attention(q, k, v, is_causal=True)
        var merged = ctx.transpose(1, 2).reshape(B, T, D)
        var py_out = torch.matmul(merged, two)
        var py_loss = F_torch.mse_loss(py_out, ttgt)
        py_opt.zero_grad()
        _ = py_loss.backward()
        py_opt.step()

        assert_almost_equal(
            mojo_loss, Float64(py=py_loss.item()), atol=1e-10, rtol=1e-10
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
