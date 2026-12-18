from std.math import sqrt
from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal, assert_true
from std.utils.numerics import max_finite

import magma.nn as nn
import magma.nn.functional as F
from magma import CompileOptions, Graph, OP, Tensor, TensorShape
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


def _from_torch(py_t: PythonObject) raises -> Tensor[DType.float64]:
    var np_arr = py_t.detach().cpu().double().numpy()
    return to_tensor[DType.float64](np_arr)


def test_fused_dot_add_torch_parity() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 5, 11), trainable=True)
        var w_vals = make_f64_data(11 * 17, 101, 0.3)
        var b_vals = make_f64_data(17, 102, 0.2)
        var wf = List[Float32](capacity=11 * 17)
        var bf = List[Float32](capacity=17)
        for i in range(11 * 17):
            wf.append(Float32(w_vals[i]))
        for i in range(17):
            bf.append(Float32(b_vals[i]))
        var w = g.param(TensorShape(11, 17), init=Param(wf))
        var b = g.param(TensorShape(17), init=Param(bf), weight_decay=False)
        var y = g.op(OP.ADD, g.op(OP.DOT, x, w), b)
        g.out(y)
        g.compile()
        return g^

    comptime g = create_graph()
    assert_true(g.compile_stats.fused_ops == 1)
    comptime x_sym = g.inputs[0]
    comptime w_sym = g.params.symbols[0]
    comptime b_sym = g.params.symbols[1]
    comptime y_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    var x = Tensor[DType.float32](2, 5, 11)
    var x_vals = make_f64_data(110, 103, 0.4)
    for i in range(110):
        x[i] = Float32(x_vals[i])

    var ug = Tensor[DType.float32](2, 5, 17)
    var ug_vals = make_f64_data(170, 104, 0.5)
    for i in range(170):
        ug[i] = Float32(ug_vals[i])

    model.run(x)
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_x = torch.from_numpy(to_numpy(x)).detach().requires_grad_(True)
    var w_t = model.tensor(w_sym).to_tensor()
    var b_t = model.tensor(b_sym).to_tensor()
    var t_w = torch.from_numpy(to_numpy(w_t)).detach().requires_grad_(True)
    var t_b = torch.from_numpy(to_numpy(b_t)).detach().requires_grad_(True)
    var t_ug = torch.from_numpy(to_numpy(ug))

    var py_y = F_torch.linear(t_x, t_w.t(), t_b)
    py_y.backward(t_ug)

    var y_out = model.tensor(y_sym)
    var py_y_arr = _from_torch(py_y)
    for i in range(170):
        assert_almost_equal(Float64(y_out[i]), py_y_arr[i], atol=1e-5)

    var py_dx = _from_torch(t_x.grad)
    for i in range(110):
        assert_almost_equal(Float64(model.grad(x_sym)[i]), py_dx[i], atol=1e-4)

    var py_dw = _from_torch(t_w.grad)
    for i in range(11 * 17):
        assert_almost_equal(Float64(model.grad(w_sym)[i]), py_dw[i], atol=1e-4)

    var py_db = _from_torch(t_b.grad)
    for i in range(17):
        assert_almost_equal(Float64(model.grad(b_sym)[i]), py_db[i], atol=1e-5)


def test_fused_causal_scaled_softmax_torch_parity() raises:
    comptime scale = 1.0 / sqrt(11.0)

    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 3, 5, 11), trainable=True)
        var scaled = g.op(OP.MUL, x, scale)
        var masked = F.causal_mask(g, scaled)
        var probs = F.softmax(g, masked, axis=3)
        g.out(probs)
        g.compile()
        return g^

    comptime g = create_graph()
    assert_true(g.compile_stats.fused_ops == 1)
    assert_true(comptime (len(g.nodes)) == 1)
    comptime x_sym = g.inputs[0]
    comptime p_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    comptime N = 2 * 3 * 5 * 11
    var x = Tensor[DType.float32](2, 3, 5, 11)
    var ug = Tensor[DType.float32](2, 3, 5, 11)
    var xr = make_f64_data(N, 201, 2.0)
    var ugr = make_f64_data(N, 202, 1.0)
    for i in range(N):
        x[i] = Float32(xr[i])
        ug[i] = Float32(ugr[i])

    model.run(x)
    model.backward(ug)

    var torch = Python.import_module("torch")
    var t_x = torch.from_numpy(to_numpy(x)).detach().requires_grad_(True)
    var t_ug = torch.from_numpy(to_numpy(ug))
    var tri = torch.triu(
        torch.full(Python.tuple(5, 11), Float64(-1e30)), diagonal=1
    ).to(torch.float32)
    var py_p = torch.softmax(t_x * scale + tri, dim=-1)
    py_p.backward(t_ug)

    var p_out = model.tensor(p_sym)
    var py_p_arr = _from_torch(py_p)
    var py_dx = _from_torch(t_x.grad)
    for i in range(N):
        assert_almost_equal(Float64(p_out[i]), py_p_arr[i], atol=1e-5)
        assert_almost_equal(Float64(model.grad(x_sym)[i]), py_dx[i], atol=1e-5)


def test_fused_add_norm_prenorm_torch_parity() raises:
    def create_graph() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(2, 4, 13), trainable=True)
        var r = g.input(TensorShape(2, 4, 13), trainable=True)
        var rms_w_vals = make_f64_data(13, 301, 0.8)
        var ln_w_vals = make_f64_data(13, 302, 0.7)
        var ln_b_vals = make_f64_data(13, 303, 0.3)
        var rw = List[Float32](capacity=13)
        var lw = List[Float32](capacity=13)
        var lb = List[Float32](capacity=13)
        for i in range(13):
            rw.append(Float32(rms_w_vals[i]))
            lw.append(Float32(ln_w_vals[i]))
            lb.append(Float32(ln_b_vals[i]))

        var w_rms = g.param(TensorShape(13), init=Param(rw), weight_decay=False)
        var w_ln = g.param(TensorShape(13), init=Param(lw), weight_decay=False)
        var b_ln = g.param(TensorShape(13), init=Param(lb), weight_decay=False)

        var h1 = g.op(OP.ADD, x, r)
        var n1 = g.op(OP.RMSNORM, h1, w_rms)
        var h2 = g.op(OP.ADD, h1, n1)
        var n2 = g.op(OP.LAYERNORM, h2, w_ln, b_ln)
        g.out(g.op(OP.ADD, h2, n2))
        g.compile()
        return g^

    comptime g = create_graph()
    assert_true(g.compile_stats.fused_ops == 2)
    comptime x_sym = g.inputs[0]
    comptime r_sym = g.inputs[1]
    comptime wr_sym = g.params.symbols[0]
    comptime wl_sym = g.params.symbols[1]
    comptime bl_sym = g.params.symbols[2]
    comptime y_sym = g.outputs[0]

    var model = nn.Model[g](inference_only=True)
    comptime N = 2 * 4 * 13
    var x = Tensor[DType.float32](2, 4, 13)
    var r = Tensor[DType.float32](2, 4, 13)
    var ug = Tensor[DType.float32](2, 4, 13)
    var xr = make_f64_data(N, 304, 0.7)
    var rr = make_f64_data(N, 305, 0.6)
    var ugr = make_f64_data(N, 306, 0.5)
    for i in range(N):
        x[i] = Float32(xr[i])
        r[i] = Float32(rr[i])
        ug[i] = Float32(ugr[i])

    model.run(x, r)
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var t_x = torch.from_numpy(to_numpy(x)).detach().requires_grad_(True)
    var t_r = torch.from_numpy(to_numpy(r)).detach().requires_grad_(True)
    var wr_t = model.tensor(wr_sym).to_tensor()
    var wl_t = model.tensor(wl_sym).to_tensor()
    var bl_t = model.tensor(bl_sym).to_tensor()
    var t_wr = torch.from_numpy(to_numpy(wr_t)).detach().requires_grad_(True)
    var t_wl = torch.from_numpy(to_numpy(wl_t)).detach().requires_grad_(True)
    var t_bl = torch.from_numpy(to_numpy(bl_t)).detach().requires_grad_(True)
    var t_ug = torch.from_numpy(to_numpy(ug))

    var h1 = t_x + t_r
    var rms = (
        h1 * torch.rsqrt(h1.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * t_wr
    )
    var h2 = h1 + rms
    var ln = F_torch.layer_norm(h2, Python.tuple(13), t_wl, t_bl, 1e-5)
    var py_y = h2 + ln
    py_y.backward(t_ug)

    var y_out = model.tensor(y_sym)
    var py_y_arr = _from_torch(py_y)
    var py_dx = _from_torch(t_x.grad)
    var py_dr = _from_torch(t_r.grad)
    var py_dwr = _from_torch(t_wr.grad)
    var py_dwl = _from_torch(t_wl.grad)
    var py_dbl = _from_torch(t_bl.grad)

    for i in range(N):
        assert_almost_equal(Float64(y_out[i]), py_y_arr[i], atol=1e-5)
        assert_almost_equal(Float64(model.grad(x_sym)[i]), py_dx[i], atol=1e-4)
        assert_almost_equal(Float64(model.grad(r_sym)[i]), py_dr[i], atol=1e-4)

    for d in range(13):
        assert_almost_equal(
            Float64(model.grad(wr_sym)[d]), py_dwr[d], atol=1e-4
        )
        assert_almost_equal(
            Float64(model.grad(wl_sym)[d]), py_dwl[d], atol=1e-4
        )
        assert_almost_equal(
            Float64(model.grad(bl_sym)[d]), py_dbl[d], atol=1e-4
        )


def test_compiled_transformer_adamw_torch_parity() raises:
    comptime B = 2
    comptime T = 4
    comptime D = 8

    def build_block() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(B, T, D))
        var r = g.input(TensorShape(B, T, D))
        var tgt = g.input(TensorShape(B, T, D))

        var ln = nn.LayerNorm(D)
        var qkv = nn.Linear(D, 3 * D, bias=True)
        var proj = nn.Linear(D, D, bias=True)
        var fc1 = nn.Linear(D, 2 * D, bias=True)
        var fc2 = nn.Linear(2 * D, D, bias=True)

        # Residual ADD -> LayerNorm fused to ADD_LAYERNORM.
        var h0 = g.op(OP.ADD, x, r)
        var n0 = ln(g, h0)
        var parts = g.split(qkv(g, n0), [D, D, D], dim=2)
        var perm = AttributeVector(Attribute("axes", TensorShape(0, 2, 1, 3)))
        var hd = AttributeVector(
            Attribute("shape", TensorShape(B, T, 2, D // 2))
        )
        var q = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[0], attributes=hd),
            attributes=perm,
        )
        var k = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[1], attributes=hd),
            attributes=perm,
        )
        var v = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[2], attributes=hd),
            attributes=perm,
        )
        var ctx = F.scaled_dot_product_attention(g, q, k, v, is_causal=True)
        ctx = g.op(
            OP.RESHAPE,
            g.op(OP.TRANSPOSE, ctx, attributes=perm),
            attributes=AttributeVector(
                Attribute("shape", TensorShape(B, T, D))
            ),
        )
        var h1 = g.op(OP.ADD, h0, proj(g, ctx))
        var out = g.op(
            OP.ADD, h1, fc2(g, F.gelu(g, fc1(g, h1), approximate="tanh"))
        )
        g.out(out)
        g.loss(F.mse_loss(g, out, tgt))
        g.compile()
        return g^

    comptime g = build_block()
    assert_true(g.compile_stats.fused_ops >= 6)
    assert_true(g.compile_stats.reused_buffers > 0)

    var model = nn.Model[g]()
    var optimizer = optim.AdamW[g](model.parameters, lr=0.01, weight_decay=0.01)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")

    def to_param(
        torch_mod: PythonObject, py_np: PythonObject
    ) raises -> PythonObject:
        return torch_mod.nn.Parameter(torch_mod.from_numpy(py_np).clone())

    # Map trainable parameters in order: ln.w, ln.b, qkv.w, qkv.b, proj.w, proj.b, fc1.w, fc1.b, fc2.w, fc2.b
    var param_syms = materialize[g.params.symbols]()
    var p_syms = List[Int]()
    for i in range(len(param_syms)):
        if param_syms[i].trainable:
            p_syms.append(i)

    var t_ln_w = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[0]]).to_tensor())
    )
    var t_ln_b = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[1]]).to_tensor())
    )
    var t_qkv_w = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[2]]).to_tensor())
    )
    var t_qkv_b = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[3]]).to_tensor())
    )
    var t_proj_w = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[4]]).to_tensor())
    )
    var t_proj_b = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[5]]).to_tensor())
    )
    var t_fc1_w = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[6]]).to_tensor())
    )
    var t_fc1_b = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[7]]).to_tensor())
    )
    var t_fc2_w = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[8]]).to_tensor())
    )
    var t_fc2_b = to_param(
        torch, to_numpy(model.tensor(param_syms[p_syms[9]]).to_tensor())
    )

    var no_decay = Python.list()
    no_decay.append(t_ln_w)
    no_decay.append(t_ln_b)
    no_decay.append(t_qkv_b)
    no_decay.append(t_proj_b)
    no_decay.append(t_fc1_b)
    no_decay.append(t_fc2_b)

    var decay = Python.list()
    decay.append(t_qkv_w)
    decay.append(t_proj_w)
    decay.append(t_fc1_w)
    decay.append(t_fc2_w)

    var grp_decay = Python.dict()
    grp_decay["params"] = decay
    grp_decay["weight_decay"] = 0.01
    var grp_no_decay = Python.dict()
    grp_no_decay["params"] = no_decay
    grp_no_decay["weight_decay"] = 0.0
    var groups = Python.list()
    groups.append(grp_decay)
    groups.append(grp_no_decay)
    var py_opt = torch.optim.AdamW(groups, lr=0.01)

    comptime N = B * T * D
    var x = Tensor[DType.float32](B, T, D)
    var r = Tensor[DType.float32](B, T, D)
    var tgt = Tensor[DType.float32](B, T, D)
    var xr = make_f64_data(N, 401, 0.4)
    var rr = make_f64_data(N, 402, 0.4)
    var tr = make_f64_data(N, 403, 0.3)
    for i in range(N):
        x[i] = Float32(xr[i])
        r[i] = Float32(rr[i])
        tgt[i] = Float32(tr[i])

    var t_x = torch.from_numpy(to_numpy(x))
    var t_r = torch.from_numpy(to_numpy(r))
    var t_tgt = torch.from_numpy(to_numpy(tgt))
    var py_mask = torch.triu(
        torch.full(Python.tuple(T, T), Float64(-1e30)), diagonal=1
    ).to(torch.float32)

    for _ in range(3):
        var l_m = model.forward(x, r, tgt)[0]
        optimizer.zero_grad()
        model.backward()
        optimizer.step()

        py_opt.zero_grad()
        var h0 = t_x + t_r
        var n0 = F_torch.layer_norm(h0, Python.tuple(D), t_ln_w, t_ln_b, 1e-5)
        var qkv_out = torch.matmul(n0, t_qkv_w) + t_qkv_b
        var qkv_chunks = qkv_out.chunk(3, dim=-1)
        var q = qkv_chunks[0].view(B, T, 2, D // 2).transpose(1, 2)
        var k = qkv_chunks[1].view(B, T, 2, D // 2).transpose(1, 2)
        var v = qkv_chunks[2].view(B, T, 2, D // 2).transpose(1, 2)
        var att = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * (1.0 / sqrt(Float64(D // 2)))
            + py_mask,
            dim=-1,
        )
        var ctx = (
            torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        )
        var h1 = h0 + (torch.matmul(ctx, t_proj_w) + t_proj_b)
        var mlp = (
            torch.matmul(
                F_torch.gelu(
                    torch.matmul(h1, t_fc1_w) + t_fc1_b, approximate="tanh"
                ),
                t_fc2_w,
            )
            + t_fc2_b
        )
        var py_out = h1 + mlp
        var py_loss = F_torch.mse_loss(py_out, t_tgt)
        py_loss.backward()
        py_opt.step()

        assert_almost_equal(Float64(l_m), Float64(py=py_loss.item()), atol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
