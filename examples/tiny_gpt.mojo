from std.time import monotonic as now

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.nn import Module, WarmupCosineLR, optim


struct TransformerBlock(Copyable, Module, Movable):
    """Pre-Norm Transformer block with RMSNorm, GQA + RoPE, and SwiGLU."""

    var norm1: nn.RMSNorm
    var attn: nn.MultiHeadAttention
    var norm2: nn.RMSNorm
    var ffn: nn.SwiGLU

    def __init__(
        out self,
        d_model: Int,
        n_heads: Int,
        n_kv_heads: Int,
        hidden_dim: Int,
        dropout_p: Float64 = 0.05,
    ):
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            num_kv_heads=n_kv_heads,
            bias=False,
            is_causal=True,
            use_rope=True,
            dropout_p=dropout_p,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.SwiGLU(d_model, hidden_dim=hidden_dim, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.norm1(g, x)))
        return g.op(OP.ADD, h, self.ffn(g, self.norm2(g, h)))


struct TinyGPT(Copyable, Module, Movable):
    """Two-layer pure-Mojo causal Transformer language model."""

    var tok_emb: nn.Embedding
    var block0: TransformerBlock
    var block1: TransformerBlock
    var final_norm: nn.RMSNorm
    var lm_head: nn.Linear

    def __init__(
        out self,
        vocab_size: Int,
        d_model: Int,
        n_heads: Int,
        n_kv_heads: Int,
        hidden_dim: Int,
    ):
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.block0 = TransformerBlock(d_model, n_heads, n_kv_heads, hidden_dim)
        self.block1 = TransformerBlock(d_model, n_heads, n_kv_heads, hidden_dim)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = self.tok_emb(g, x)
        h = self.block0(g, h)
        h = self.block1(g, h)
        h = self.final_norm(g, h)
        return self.lm_head(g, h)


def build_lm_graph[
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    d_model: Int,
    n_heads: Int,
    n_kv_heads: Int,
    hidden_dim: Int,
]() -> Graph:
    var g = Graph()
    var tokens = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)
    var targets = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)

    var gpt = TinyGPT(vocab_size, d_model, n_heads, n_kv_heads, hidden_dim)
    var logits = gpt(g, tokens)
    g.out(logits)
    g.loss(F.cross_entropy(g, logits, targets))
    return g^


def main() raises:
    var corpus = String(
        "magma is a pure mojo deep learning framework with compile time"
        " computation graphs and fast simd kernels. "
    )

    # Build character vocabulary from corpus.
    var vocab = List[UInt8]()
    var corpus_bytes = corpus.as_bytes()
    for i in range(len(corpus_bytes)):
        var b = corpus_bytes[i]
        var seen = False
        for j in range(len(vocab)):
            if vocab[j] == b:
                seen = True
                break
        if not seen:
            vocab.append(b)

    # Encode corpus into token IDs.
    var encoded = List[Int32](capacity=len(corpus_bytes))
    for i in range(len(corpus_bytes)):
        var b = corpus_bytes[i]
        for j in range(len(vocab)):
            if vocab[j] == b:
                encoded.append(Int32(j))
                break

    comptime BATCH_SIZE = 4
    comptime SEQ_LEN = 16
    comptime VOCAB_SIZE = 32  # >= unique chars in corpus (24)
    comptime D_MODEL = 32
    comptime N_HEADS = 4
    comptime N_KV_HEADS = 2
    comptime HIDDEN_DIM = 64
    comptime STEPS = 200

    comptime graph = build_lm_graph[
        BATCH_SIZE,
        SEQ_LEN,
        VOCAB_SIZE,
        D_MODEL,
        N_HEADS,
        N_KV_HEADS,
        HIDDEN_DIM,
    ]()
    comptime logits_sym = graph.outputs[0]

    var model = nn.Model[graph](seed=42)
    var optimizer = optim.AdamW[graph](
        model.parameters, lr=1.5e-2, weight_decay=0.01
    )
    var scheduler = WarmupCosineLR(
        base_lr=1.5e-2, warmup_steps=20, total_steps=STEPS, min_lr=1e-3
    )

    var x_batch = Tensor[DType.int32](BATCH_SIZE, SEQ_LEN)
    var y_batch = Tensor[DType.int32](BATCH_SIZE, SEQ_LEN)
    var n_tokens = len(encoded)

    print("Training TinyGPT (pure Mojo, RMSNorm + RoPE + GQA + SwiGLU)...")
    var start = now()
    model.train()

    for step in range(STEPS):
        for b in range(BATCH_SIZE):
            var offset = (step * 7 + b * 19) % (n_tokens - SEQ_LEN - 1)
            for t in range(SEQ_LEN):
                x_batch[b * SEQ_LEN + t] = encoded[offset + t]
                y_batch[b * SEQ_LEN + t] = encoded[offset + t + 1]

        var loss = model.forward(x_batch, y_batch)[0]
        optimizer.zero_grad()
        model.backward()
        _ = optim.clip_grad_norm[graph](model.parameters, max_norm=1.0)
        optimizer.step()
        _ = scheduler.step(optimizer)

        if step == 0 or (step + 1) % 40 == 0:
            print(
                "Step [",
                step + 1,
                "/",
                STEPS,
                "]\tLoss:",
                loss,
                "\tLR:",
                scheduler.get_last_lr(),
            )

    print("Training finished in", Float64(now() - start) / 1e9, "seconds")

    # Autoregressive greedy generation in eval mode from prompt "magma is ".
    model.eval()
    var prompt = String("magma is ")
    var prompt_bytes = prompt.as_bytes()
    var gen = List[Int32]()
    for i in range(len(prompt_bytes)):
        for j in range(len(vocab)):
            if vocab[j] == prompt_bytes[i]:
                gen.append(Int32(j))
                break

    for _ in range(48):
        var ctx_len = len(gen) if len(gen) < SEQ_LEN else SEQ_LEN
        var start_pos = len(gen) - ctx_len
        for b in range(BATCH_SIZE):
            for t in range(SEQ_LEN):
                if t < ctx_len:
                    x_batch[b * SEQ_LEN + t] = gen[start_pos + t]
                else:
                    x_batch[b * SEQ_LEN + t] = 0

        model.run(x_batch, y_batch)
        var logits = model.tensor[DType.float32](logits_sym)
        var pos = ctx_len - 1
        var best_id = 0
        var best_val = logits[pos * VOCAB_SIZE]
        for v in range(1, len(vocab)):
            var val = logits[pos * VOCAB_SIZE + v]
            if val > best_val:
                best_val = val
                best_id = v
        gen.append(Int32(best_id))

    var out_str = String("")
    for i in range(len(gen)):
        out_str += chr(Int(vocab[Int(gen[i])]))
    print('Prompt:   "', prompt, '"', sep="")
    print('Generated: "', out_str, '"', sep="")
