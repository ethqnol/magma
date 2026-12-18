import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bench(name: str, warmup: int, iters: int, fn):
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)

    arr = sorted(times)
    med = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    print(f"BENCH|{name}|pytorch|{med}|{p95}|0|0|0|0|0", flush=True)


def bench_gemm(name: str, m: int, k: int, n: int, warmup: int, iters: int):
    x = torch.randn(m, k, dtype=torch.float32)
    w = torch.randn(k, n, dtype=torch.float32)
    b = torch.randn(n, dtype=torch.float32)

    def run():
        with torch.no_grad():
            _ = torch.matmul(x, w) + b

    _bench(name, warmup, iters, run)


def bench_conv2d(warmup: int, iters: int):
    x = torch.randn(4, 16, 28, 28, dtype=torch.float32, requires_grad=True)
    conv = nn.Conv2d(16, 32, kernel_size=3, padding=1)
    ug = torch.randn(4, 32, 28, 28, dtype=torch.float32)

    def run():
        if x.grad is not None:
            x.grad.zero_()
        conv.zero_grad(set_to_none=False)
        y = conv(x)
        y.backward(ug)

    _bench("conv2d_4x16x28x28_fwdbwd", warmup, iters, run)


def bench_res_norm(name: str, use_layernorm: bool, warmup: int, iters: int):
    b, t, d = 4, 64, 256
    xa = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    xb = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    ug = torch.randn(b, t, d, dtype=torch.float32)
    if use_layernorm:
        norm = nn.LayerNorm(d, eps=1e-5)
    else:
        w = nn.Parameter(torch.ones(d, dtype=torch.float32))

    def run():
        if xa.grad is not None:
            xa.grad.zero_()
        if xb.grad is not None:
            xb.grad.zero_()
        h = xa + xb
        if use_layernorm:
            norm.zero_grad(set_to_none=False)
            y = h + norm(h)
        else:
            if w.grad is not None:
                w.grad.zero_()
            rrms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            y = h + h * rrms * w
        y.backward(ug)

    _bench(name, warmup, iters, run)


class _TorchGPT2Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.d = d
        self.n_head = n_head
        self.d_h = d // n_head
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.c_attn = nn.Linear(d, 3 * d, bias=True)
        self.c_proj = nn.Linear(d, d, bias=True)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.c_fc = nn.Linear(d, 4 * d, bias=True)
        self.mlp_proj = nn.Linear(4 * d, d, bias=True)

    def attn_forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.n_head, self.d_h).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.d_h).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.d_h).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_h)
        att = torch.softmax(scores + mask, dim=-1)
        ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.c_proj(ctx)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x + self.attn_forward(self.ln_1(x), mask)
        return h + self.mlp_proj(
            F.gelu(self.c_fc(self.ln_2(h)), approximate="tanh")
        )


class _TorchGPT2(nn.Module):
    def __init__(
        self, vocab: int, max_pos: int, n_layer: int, n_head: int, d: int
    ):
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(max_pos, d)
        self.blocks = nn.ModuleList(
            [_TorchGPT2Block(d, n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d, eps=1e-5)

    def forward(self, tok: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        t = tok.shape[1]
        mask = torch.triu(torch.full((t, t), float("-1e30")), diagonal=1)
        h = self.wte(tok) + self.wpe(pos)
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.ln_f(h)
        return torch.matmul(h, self.wte.weight.t())


def bench_causal_mha(warmup: int, iters: int):
    b, h, t, d = 2, 4, 32, 128
    d_h = d // h
    x = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    ug = torch.randn(b, t, d, dtype=torch.float32)
    q_proj = nn.Linear(d, d, bias=True)
    k_proj = nn.Linear(d, d, bias=True)
    v_proj = nn.Linear(d, d, bias=True)
    o_proj = nn.Linear(d, d, bias=True)
    mask = torch.triu(torch.full((t, t), float("-1e30")), diagonal=1)

    def run():
        if x.grad is not None:
            x.grad.zero_()
        for mod in (q_proj, k_proj, v_proj, o_proj):
            mod.zero_grad(set_to_none=False)
        q = q_proj(x).view(b, t, h, d_h).transpose(1, 2)
        k = k_proj(x).view(b, t, h, d_h).transpose(1, 2)
        v = v_proj(x).view(b, t, h, d_h).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
        att = torch.softmax(scores + mask, dim=-1)
        ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, t, d)
        y = o_proj(ctx)
        y.backward(ug)

    _bench("causal_mha_2x4x32x128_fwdbwd", warmup, iters, run)


def bench_tiny_gpt_train(warmup: int, iters: int):
    b, t, v, max_pos, n_layer, n_head, d = 4, 32, 128, 64, 2, 4, 64
    model = _TorchGPT2(v, max_pos, n_layer, n_head, d)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    tok = torch.randint(0, v, (b, t), dtype=torch.long)
    pos = torch.arange(t, dtype=torch.long).unsqueeze(0).expand(b, t)
    tgt = torch.randint(0, v, (b, t), dtype=torch.long)

    def run():
        opt.zero_grad(set_to_none=False)
        logits = model(tok, pos)
        loss = F.cross_entropy(logits.view(-1, v), tgt.view(-1))
        loss.backward()
        opt.step()

    _bench("tiny_gpt_train_step", warmup, iters, run)


def bench_gpt2_infer(warmup: int, iters: int):
    b, t, v, max_pos, n_layer, n_head, d = 1, 32, 1024, 64, 4, 4, 128
    model = _TorchGPT2(v, max_pos, n_layer, n_head, d)
    model.eval()
    tok = torch.randint(0, v, (b, t), dtype=torch.long)
    pos = torch.arange(t, dtype=torch.long).unsqueeze(0).expand(b, t)

    def run():
        with torch.no_grad():
            _ = model(tok, pos)

    _bench("gpt2_infer_step", warmup, iters, run)


def main():
    bench_gemm("gemm_32x256x256_fwd", 32, 256, 256, 5, 15)
    bench_gemm("gemm_64x768x768_fwd", 64, 768, 768, 5, 11)
    bench_gemm("gemm_128x768x3072_fwd", 128, 768, 3072, 5, 9)
    bench_conv2d(5, 9)
    bench_res_norm("res_rmsnorm_4x64x256_fwdbwd", False, 5, 11)
    bench_res_norm("res_layernorm_4x64x256_fwdbwd", True, 5, 11)
    bench_causal_mha(5, 9)
    bench_tiny_gpt_train(5, 9)
    bench_gpt2_infer(5, 9)


if __name__ == "__main__":
    main()
