from std.time import monotonic as now
from std.utils.index import IndexList

import magma.nn as nn
import magma.nn.functional as F
from examples.gpt2 import GPT2
from magma import CompileOptions, Graph, OP, Symbol, Tensor, TensorShape
from magma.nn import Module, optim


def _sort_f64(mut xs: List[Float64]):
    for i in range(1, len(xs)):
        var key = xs[i]
        var j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key


def _percentile(sorted_xs: List[Float64], p: Float64) -> Float64:
    var n = len(sorted_xs)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_xs[0]
    var pos = p * Float64(n - 1)
    var lo = Int(pos)
    var hi = lo + 1 if lo + 1 < n else lo
    var frac = pos - Float64(lo)
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _emit_bench[
    g: Graph
](name: String, variant: String, times_ms: List[Float64], ref m: nn.Model[g],):
    var sorted_t = times_ms.copy()
    _sort_f64(sorted_t)
    var med = _percentile(sorted_t, 0.50)
    var p95 = _percentile(sorted_t, 0.95)
    comptime stats = g.compile_stats
    comptime n_nodes = len(g.nodes)
    print(
        "BENCH|"
        + name
        + "|"
        + variant
        + "|"
        + String(med)
        + "|"
        + String(p95)
        + "|"
        + String(m.parameters.tensors.total_bytes())
        + "|"
        + String(m.parameters.grads.total_bytes())
        + "|"
        + String(n_nodes)
        + "|"
        + String(stats.fused_ops)
        + "|"
        + String(stats.reused_buffers)
    )


def _fill_f32(n: Int, scale: Float32 = 0.25) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(Float32((i % 13) - 6) * scale * 0.1)
    return out^


def bench_gemm[
    M: Int, K: Int, N: Int, compile_it: Bool
](name: String, variant: String, warmup: Int, iters: Int):
    def build() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(M, K))
        var fc = nn.Linear(K, N, bias=True)
        g.out(fc(g, x))
        comptime if compile_it:
            g.compile(CompileOptions(inference_only=True))
        return g^

    comptime g = build()
    var m = nn.Model[g](inference_only=True, allocate_grads=False)
    m.eval()

    var x = Tensor[DType.float32](M, K)
    var vals = _fill_f32(M * K)
    for i in range(M * K):
        x[i] = vals[i]

    for _ in range(warmup):
        m.run(x)

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        m.run(x)
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g](name, variant, times, m)


def bench_conv2d[compile_it: Bool](variant: String, warmup: Int, iters: Int):
    comptime B = 4
    comptime C_IN = 16
    comptime C_OUT = 32
    comptime H = 28
    comptime W = 28

    def build() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(B, C_IN, H, W), trainable=True)
        var conv = nn.Conv2d(
            C_IN,
            C_OUT,
            kernel_size=IndexList[2](3, 3),
            padding=IndexList[2](1, 1),
        )
        g.out(conv(g, x))
        comptime if compile_it:
            g.compile()
        return g^

    comptime g = build()
    var m = nn.Model[g](inference_only=True)
    m.train()

    var x = Tensor[DType.float32](B, C_IN, H, W)
    var ug = Tensor[DType.float32](B, C_OUT, H, W)
    var xv = _fill_f32(B * C_IN * H * W)
    var ugv = _fill_f32(B * C_OUT * H * W, 0.1)
    for i in range(B * C_IN * H * W):
        x[i] = xv[i]
    for i in range(B * C_OUT * H * W):
        ug[i] = ugv[i]

    for _ in range(warmup):
        m.parameters.grads.set_zero()
        m.run(x)
        m.backward(ug)

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        m.parameters.grads.set_zero()
        m.run(x)
        m.backward(ug)
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g]("conv2d_4x16x28x28_fwdbwd", variant, times, m)


def bench_res_norm[
    use_layernorm: Bool, compile_it: Bool
](name: String, variant: String, warmup: Int, iters: Int):
    comptime B = 4
    comptime T = 64
    comptime D = 256

    def build() -> Graph:
        var g = Graph()
        var a = g.input(TensorShape(B, T, D), trainable=True)
        var b = g.input(TensorShape(B, T, D), trainable=True)
        var h = g.op(OP.ADD, a, b)
        var y: Symbol
        comptime if use_layernorm:
            var ln = nn.LayerNorm(D)
            y = g.op(OP.ADD, h, ln(g, h))
        else:
            var rms = nn.RMSNorm(D)
            y = g.op(OP.ADD, h, rms(g, h))
        g.out(y)
        comptime if compile_it:
            g.compile()
        return g^

    comptime g = build()
    var m = nn.Model[g](inference_only=True)
    m.train()

    comptime N = B * T * D
    var a = Tensor[DType.float32](B, T, D)
    var b = Tensor[DType.float32](B, T, D)
    var ug = Tensor[DType.float32](B, T, D)
    var av = _fill_f32(N)
    var bv = _fill_f32(N, 0.2)
    var uv = _fill_f32(N, 0.1)
    for i in range(N):
        a[i] = av[i]
        b[i] = bv[i]
        ug[i] = uv[i]

    for _ in range(warmup):
        m.parameters.grads.set_zero()
        m.run(a, b)
        m.backward(ug)

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        m.parameters.grads.set_zero()
        m.run(a, b)
        m.backward(ug)
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g](name, variant, times, m)


def bench_causal_mha[
    compile_it: Bool
](variant: String, warmup: Int, iters: Int):
    comptime B = 2
    comptime H = 4
    comptime T = 32
    comptime D = 128

    def build() -> Graph:
        var g = Graph()
        var x = g.input(TensorShape(B, T, D), trainable=True)
        var attn = nn.MultiHeadAttention(
            embed_dim=D,
            num_heads=H,
            bias=True,
            is_causal=True,
            use_rope=False,
            dropout_p=0.0,
        )
        g.out(attn(g, x))
        comptime if compile_it:
            g.compile()
        return g^

    comptime g = build()
    var m = nn.Model[g](inference_only=True)
    m.train()

    comptime N = B * T * D
    var x = Tensor[DType.float32](B, T, D)
    var ug = Tensor[DType.float32](B, T, D)
    var xv = _fill_f32(N)
    var uv = _fill_f32(N, 0.1)
    for i in range(N):
        x[i] = xv[i]
        ug[i] = uv[i]

    for _ in range(warmup):
        m.parameters.grads.set_zero()
        m.run(x)
        m.backward(ug)

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        m.parameters.grads.set_zero()
        m.run(x)
        m.backward(ug)
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g]("causal_mha_2x4x32x128_fwdbwd", variant, times, m)


def bench_tiny_gpt_train[
    compile_it: Bool
](variant: String, warmup: Int, iters: Int):
    comptime B = 4
    comptime T = 32
    comptime V = 128
    comptime MAX_POS = 64
    comptime N_LAYER = 2
    comptime N_HEAD = 4
    comptime D = 64

    def build() -> Graph:
        var g = Graph()
        var tok = g.input(TensorShape(B, T), dtype=DType.int32)
        var pos = g.input(TensorShape(B, T), dtype=DType.int32)
        var tgt = g.input(TensorShape(B, T), dtype=DType.int32)
        var gpt = GPT2(V, MAX_POS, N_LAYER, N_HEAD, D)
        var logits = gpt.forward(g, tok, pos)
        g.out(logits)
        g.loss(F.cross_entropy(g, logits, tgt))
        comptime if compile_it:
            g.compile()
        return g^

    comptime g = build()
    var m = nn.Model[g]()
    var opt = optim.AdamW[g](m.parameters, lr=1e-3, weight_decay=0.01)
    m.train()

    var tok = Tensor[DType.int32](B, T)
    var pos = Tensor[DType.int32](B, T)
    var tgt = Tensor[DType.int32](B, T)
    for b in range(B):
        for t in range(T):
            tok[b * T + t] = Int32((b * 17 + t * 3) % V)
            pos[b * T + t] = Int32(t)
            tgt[b * T + t] = Int32((b * 17 + t * 3 + 1) % V)

    for _ in range(warmup):
        _ = m.forward(tok, pos, tgt)[0]
        opt.zero_grad()
        m.backward()
        opt.step()

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        _ = m.forward(tok, pos, tgt)[0]
        opt.zero_grad()
        m.backward()
        opt.step()
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g]("tiny_gpt_train_step", variant, times, m)


def bench_gpt2_infer[
    compile_it: Bool
](variant: String, warmup: Int, iters: Int):
    comptime B = 1
    comptime T = 32
    comptime V = 1024
    comptime MAX_POS = 64
    comptime N_LAYER = 4
    comptime N_HEAD = 4
    comptime D = 128

    def build() -> Graph:
        var g = Graph()
        var tok = g.input(TensorShape(B, T), dtype=DType.int32)
        var pos = g.input(TensorShape(B, T), dtype=DType.int32)
        var gpt = GPT2(V, MAX_POS, N_LAYER, N_HEAD, D)
        var logits = gpt.forward(g, tok, pos)
        g.out(logits)
        comptime if compile_it:
            g.compile(CompileOptions(inference_only=True))
        return g^

    comptime g = build()
    var m = nn.Model[g](inference_only=True, allocate_grads=False)
    m.eval()

    var tok = Tensor[DType.int32](B, T)
    var pos = Tensor[DType.int32](B, T)
    for t in range(T):
        tok[t] = Int32((t * 11 + 5) % V)
        pos[t] = Int32(t)

    for _ in range(warmup):
        m.run(tok, pos)

    var times = List[Float64](capacity=iters)
    for _ in range(iters):
        var t0 = now()
        m.run(tok, pos)
        times.append(Float64(now() - t0) / 1e6)

    _emit_bench[g]("gpt2_infer_step", variant, times, m)


def main():
    bench_gemm[32, 256, 256, False]("gemm_32x256x256_fwd", "uncompiled", 5, 15)
    bench_gemm[32, 256, 256, True]("gemm_32x256x256_fwd", "compiled", 5, 15)

    bench_gemm[64, 768, 768, False]("gemm_64x768x768_fwd", "uncompiled", 5, 11)
    bench_gemm[64, 768, 768, True]("gemm_64x768x768_fwd", "compiled", 5, 11)

    bench_gemm[128, 768, 3072, False](
        "gemm_128x768x3072_fwd", "uncompiled", 5, 9
    )
    bench_gemm[128, 768, 3072, True]("gemm_128x768x3072_fwd", "compiled", 5, 9)

    bench_conv2d[False]("uncompiled", 5, 9)
    bench_conv2d[True]("compiled", 5, 9)

    bench_res_norm[False, False](
        "res_rmsnorm_4x64x256_fwdbwd", "uncompiled", 5, 11
    )
    bench_res_norm[False, True](
        "res_rmsnorm_4x64x256_fwdbwd", "compiled", 5, 11
    )

    bench_res_norm[True, False](
        "res_layernorm_4x64x256_fwdbwd", "uncompiled", 5, 11
    )
    bench_res_norm[True, True](
        "res_layernorm_4x64x256_fwdbwd", "compiled", 5, 11
    )

    bench_causal_mha[False]("uncompiled", 5, 9)
    bench_causal_mha[True]("compiled", 5, 9)

    bench_tiny_gpt_train[False]("uncompiled", 5, 9)
    bench_tiny_gpt_train[True]("compiled", 5, 9)

    bench_gpt2_infer[False]("uncompiled", 5, 9)
    bench_gpt2_infer[True]("compiled", 5, 9)
