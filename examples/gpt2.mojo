from std.math import exp
from std.os import remove
from std.pathlib import Path
from std.sys import argv
from std.sys.defines import get_defined_int
from std.time import monotonic as now

import magma.nn as nn
import magma.nn.functional as F
from magma import CompileOptions, Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Module, WarmupCosineLR, optim
from examples.gpt2_bpe import GPT2Tokenizer


struct GPT2Attention(Copyable, Module, Movable):
    """Causal multi-head self-attention matching HuggingFace GPT-2."""

    var embed_dim: Int
    """Total model embedding dimension `D`."""
    var num_heads: Int
    """Number of attention heads `H`."""
    var head_dim: Int
    """Per-head width `D // H`."""
    var c_attn: nn.Linear
    """Packed QKV projection `Linear(D, 3 * D, bias=True)`."""
    var c_proj: nn.Linear
    """Output projection `Linear(D, D, bias=True)`."""

    def __init__(out self, embed_dim: Int, num_heads: Int):
        """Construct a GPT-2 causal self-attention layer."""
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        """Compute causal GPT-2 self-attention over `(B, T, D)` inputs."""
        var b = x.shape[0]
        var t = x.shape[1]
        var d = self.embed_dim
        var h = self.num_heads
        var d_h = self.head_dim

        var qkv = self.c_attn(g, x)
        var sections: List[Int] = [d, d, d]
        var parts = g.split(qkv, sections, dim=2)

        var perm = AttributeVector(Attribute("axes", TensorShape(0, 2, 1, 3)))
        var head_shape = AttributeVector(
            Attribute("shape", TensorShape(b, t, h, d_h))
        )
        var q = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[0], attributes=head_shape),
            attributes=perm,
        )
        var k = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[1], attributes=head_shape),
            attributes=perm,
        )
        var v = g.op(
            OP.TRANSPOSE,
            g.op(OP.RESHAPE, parts[2], attributes=head_shape),
            attributes=perm,
        )

        var ctx = F.scaled_dot_product_attention(g, q, k, v, is_causal=True)
        ctx = g.op(OP.TRANSPOSE, ctx, attributes=perm)
        ctx = g.op(
            OP.RESHAPE,
            ctx,
            attributes=AttributeVector(
                Attribute("shape", TensorShape(b, t, d))
            ),
        )
        return self.c_proj(g, ctx)


struct GPT2MLP(Copyable, Module, Movable):
    """Feed-forward MLP matching HuggingFace GPT-2 (`tanh`-approx GELU)."""

    var c_fc: nn.Linear
    """Expansion linear layer `Linear(D, 4 * D, bias=True)`."""
    var c_proj: nn.Linear
    """Projection linear layer `Linear(4 * D, D, bias=True)`."""

    def __init__(out self, embed_dim: Int):
        """Construct a GPT-2 MLP block."""
        self.c_fc = nn.Linear(embed_dim, 4 * embed_dim, bias=True)
        self.c_proj = nn.Linear(4 * embed_dim, embed_dim, bias=True)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        """Apply `c_proj(gelu_tanh(c_fc(x)))`."""
        return self.c_proj(g, F.gelu(g, self.c_fc(g, x), approximate="tanh"))


struct GPT2Block(Copyable, Module, Movable):
    """Pre-norm GPT-2 Transformer block with LayerNorm, attention, and MLP."""

    var ln_1: nn.LayerNorm
    """Pre-attention layer normalization."""
    var attn: GPT2Attention
    """Causal multi-head self-attention layer."""
    var ln_2: nn.LayerNorm
    """Pre-MLP layer normalization."""
    var mlp: GPT2MLP
    """Two-layer GELU feed-forward network."""

    def __init__(out self, embed_dim: Int, num_heads: Int):
        """Construct one GPT-2 Transformer block."""
        self.ln_1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.attn = GPT2Attention(embed_dim, num_heads)
        self.ln_2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.mlp = GPT2MLP(embed_dim)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        """Apply residual self-attention and residual MLP."""
        var h = g.op(OP.ADD, x, self.attn(g, self.ln_1(g, x)))
        return g.op(OP.ADD, h, self.mlp(g, self.ln_2(g, h)))


struct GPT2(Copyable, Movable):
    """GPT-2 causal language model with tied embeddings and HF naming."""

    var wte: nn.Embedding
    """Token embedding table `(vocab_size, embed_dim)`."""
    var wpe: nn.Embedding
    """Learned positional embedding table `(max_seq_len, embed_dim)`."""
    var blocks: List[GPT2Block]
    """Stack of `n_layer` GPT-2 Transformer blocks."""
    var ln_f: nn.LayerNorm
    """Final layer normalization before the tied LM head."""

    def __init__(
        out self,
        vocab_size: Int,
        max_seq_len: Int,
        n_layer: Int,
        n_head: Int,
        n_embd: Int,
    ):
        """Construct a GPT-2 model."""
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(max_seq_len, n_embd)
        self.blocks = List[GPT2Block](capacity=n_layer)
        for _ in range(n_layer):
            self.blocks.append(GPT2Block(n_embd, n_head))
        self.ln_f = nn.LayerNorm(n_embd, eps=1e-5)

    def forward(
        mut self, mut g: Graph, tokens: Symbol, positions: Symbol
    ) -> Symbol:
        """Trace GPT-2 forward graph from `(tokens, positions)` to logits."""
        var h = g.op(OP.ADD, self.wte(g, tokens), self.wpe(g, positions))
        for i in range(len(self.blocks)):
            h = self.blocks[i](g, h)
        h = self.ln_f(g, h)
        var wte_t = g.op(
            OP.TRANSPOSE,
            self.wte.weight.value(),
            attributes=AttributeVector(Attribute("axes", TensorShape(1, 0))),
        )
        return g.op(OP.DOT, h, wte_t)


def gpt2_hf_name_map(g: Graph, n_layer: Int) raises -> Dict[UInt32, String]:
    """Map GPT-2 graph parameter IDs to HuggingFace `safetensors` keys."""
    var trainable = List[Symbol]()
    for i in range(len(g.params)):
        var sym = g.params.symbols[i]
        if sym.trainable:
            trainable.append(sym)

    var expected = 4 + 12 * n_layer
    if len(trainable) != expected:
        raise Error(
            "Expected "
            + String(expected)
            + " trainable GPT-2 parameters, got "
            + String(len(trainable))
        )

    var names = Dict[UInt32, String]()
    names[trainable[0].name] = "wte.weight"
    names[trainable[1].name] = "wpe.weight"
    var idx = 2
    for layer in range(n_layer):
        var prefix = "h." + String(layer) + "."
        names[trainable[idx].name] = prefix + "ln_1.weight"
        names[trainable[idx + 1].name] = prefix + "ln_1.bias"
        names[trainable[idx + 2].name] = prefix + "attn.c_attn.weight"
        names[trainable[idx + 3].name] = prefix + "attn.c_attn.bias"
        names[trainable[idx + 4].name] = prefix + "attn.c_proj.weight"
        names[trainable[idx + 5].name] = prefix + "attn.c_proj.bias"
        names[trainable[idx + 6].name] = prefix + "ln_2.weight"
        names[trainable[idx + 7].name] = prefix + "ln_2.bias"
        names[trainable[idx + 8].name] = prefix + "mlp.c_fc.weight"
        names[trainable[idx + 9].name] = prefix + "mlp.c_fc.bias"
        names[trainable[idx + 10].name] = prefix + "mlp.c_proj.weight"
        names[trainable[idx + 11].name] = prefix + "mlp.c_proj.bias"
        idx += 12
    names[trainable[idx].name] = "ln_f.weight"
    names[trainable[idx + 1].name] = "ln_f.bias"
    return names^


def argmax_next_token(
    logits: Tensor[DType.float32], pos: Int, vocab_size: Int
) -> Int32:
    """Return greedy argmax token ID at sequence position `pos`."""
    var base = pos * vocab_size
    var best_id = 0
    var best_val = logits[base]
    for v in range(1, vocab_size):
        if logits[base + v] > best_val:
            best_val = logits[base + v]
            best_id = v
    return Int32(best_id)


def sample_top_k(
    logits: Tensor[DType.float32],
    pos: Int,
    vocab_size: Int,
    temperature: Float64,
    top_k: Int,
    mut rng_state: UInt64,
) -> Int32:
    """Sample next token ID with temperature scaling and top-k filtering."""
    if temperature <= 0.0:
        return argmax_next_token(logits, pos, vocab_size)

    var base = pos * vocab_size
    var k = min(top_k, vocab_size)
    var top_vals = List[Float64](capacity=k)
    var top_ids = List[Int](capacity=k)

    for v in range(vocab_size):
        var val = Float64(logits[base + v]) / temperature
        if len(top_vals) < k:
            top_vals.append(val)
            top_ids.append(v)
        else:
            var min_i = 0
            for i in range(1, k):
                if top_vals[i] < top_vals[min_i]:
                    min_i = i
            if val > top_vals[min_i]:
                top_vals[min_i] = val
                top_ids[min_i] = v

    var max_v = top_vals[0]
    for i in range(1, k):
        if top_vals[i] > max_v:
            max_v = top_vals[i]

    var probs = List[Float64](capacity=k)
    var total = 0.0
    for i in range(k):
        var p = exp(top_vals[i] - max_v)
        probs.append(p)
        total += p

    rng_state = rng_state * 6364136223846793005 + 1442695040888963407
    var u = Float64((rng_state >> 11) & 0x1FFFFF) / Float64(0x200000)
    var target = u * total
    var cdf = 0.0
    for i in range(k):
        cdf += probs[i]
        if cdf >= target:
            return Int32(top_ids[i])
    return Int32(top_ids[k - 1])


def build_gpt2_graph[
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    max_seq_len: Int,
    n_layer: Int,
    n_head: Int,
    n_embd: Int,
    with_loss: Bool,
    compile_graph: Bool = False,
]() -> Graph:
    var g = Graph()
    var tokens = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)
    var positions = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)
    var gpt2 = GPT2(vocab_size, max_seq_len, n_layer, n_head, n_embd)
    var logits = gpt2.forward(g, tokens, positions)
    g.out(logits)
    comptime if with_loss:
        var targets = g.input(
            TensorShape(batch_size, seq_len), dtype=DType.int32
        )
        g.loss(F.cross_entropy(g, logits, targets))
    comptime if compile_graph:
        g.compile(CompileOptions(inference_only=not with_loss))
    return g^


comptime GPT2_124M = get_defined_int["GPT2_124M", 0]()
comptime GPT2_SIZE = get_defined_int["GPT2_SIZE", 0]()
comptime GPT2_SEQ_LEN = get_defined_int["GPT2_SEQ_LEN", 64]()


def run_demo() raises:
    var corpus = String(
        "magma runs gpt2 in pure mojo with safetensors checkpoints. "
    )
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

    var encoded = List[Int32](capacity=len(corpus_bytes))
    for i in range(len(corpus_bytes)):
        var b = corpus_bytes[i]
        for j in range(len(vocab)):
            if vocab[j] == b:
                encoded.append(Int32(j))
                break

    comptime BATCH_SIZE = 4
    comptime SEQ_LEN = 16
    comptime VOCAB_SIZE = 32
    comptime MAX_POS = 32
    comptime N_LAYER = 2
    comptime N_HEAD = 4
    comptime N_EMBD = 32
    comptime STEPS = 300

    comptime train_g = build_gpt2_graph[
        BATCH_SIZE,
        SEQ_LEN,
        VOCAB_SIZE,
        MAX_POS,
        N_LAYER,
        N_HEAD,
        N_EMBD,
        True,
    ]()
    comptime infer_g = build_gpt2_graph[
        1,
        SEQ_LEN,
        VOCAB_SIZE,
        MAX_POS,
        N_LAYER,
        N_HEAD,
        N_EMBD,
        False,
        compile_graph=True,
    ]()

    var model = nn.Model[train_g](seed=42)
    var optimizer = optim.AdamW[train_g](
        model.parameters, lr=1.5e-2, weight_decay=0.01
    )
    var scheduler = WarmupCosineLR(
        base_lr=1.5e-2, warmup_steps=20, total_steps=STEPS, min_lr=1e-3
    )

    var x_tok = Tensor[DType.int32](BATCH_SIZE, SEQ_LEN)
    var x_pos = Tensor[DType.int32](BATCH_SIZE, SEQ_LEN)
    var y_tok = Tensor[DType.int32](BATCH_SIZE, SEQ_LEN)
    for b in range(BATCH_SIZE):
        for t in range(SEQ_LEN):
            x_pos[b * SEQ_LEN + t] = Int32(t)

    var n_tokens = len(encoded)
    print(
        "Training mini-GPT-2 (pure Mojo, LayerNorm + causal SDPA +"
        " GELU-tanh)..."
    )
    var start = now()
    model.train()

    for step in range(STEPS):
        for b in range(BATCH_SIZE):
            var offset = (step * 7 + b * 13) % (n_tokens - SEQ_LEN - 1)
            for t in range(SEQ_LEN):
                x_tok[b * SEQ_LEN + t] = encoded[offset + t]
                y_tok[b * SEQ_LEN + t] = encoded[offset + t + 1]

        var loss = model.forward(x_tok, x_pos, y_tok)[0]
        optimizer.zero_grad()
        model.backward()
        _ = optim.clip_grad_norm[train_g](model.parameters, max_norm=1.0)
        optimizer.step()
        _ = scheduler.step(optimizer)

        if step == 0 or (step + 1) % 50 == 0:
            print(
                "Step [",
                step + 1,
                "/",
                STEPS,
                "]\tLoss:",
                loss,
                "\tlr:",
                scheduler.get_last_lr(),
            )

    var elapsed = Float64(now() - start) / 1e9
    print("Training finished in", elapsed, "seconds")

    # Save weights using HuggingFace GPT-2 safetensors key names.
    var ckpt_path = "/tmp/magma_gpt2_demo.safetensors"
    var train_names = gpt2_hf_name_map(materialize[train_g](), N_LAYER)
    model.save_safetensors(ckpt_path, names=train_names^)

    # Reload into a standalone inference-only Model via safetensors.
    var infer_model = nn.Model[infer_g](
        inference_only=True, allocate_grads=False
    )
    var infer_names = gpt2_hf_name_map(materialize[infer_g](), N_LAYER)
    infer_model.load_safetensors(ckpt_path, names=infer_names^, strict=True)
    infer_model.eval()
    remove(ckpt_path)

    var prompt_str = String("magma runs ")
    var prompt_bytes = prompt_str.as_bytes()
    var ctx_tok = Tensor[DType.int32](1, SEQ_LEN)
    var ctx_pos = Tensor[DType.int32](1, SEQ_LEN)
    for t in range(SEQ_LEN):
        ctx_pos[t] = Int32(t)

    var gen_ids = List[Int32]()
    for i in range(len(prompt_bytes)):
        var b = prompt_bytes[i]
        for j in range(len(vocab)):
            if vocab[j] == b:
                gen_ids.append(Int32(j))
                break

    for _ in range(32):
        var start_pos = max(0, len(gen_ids) - SEQ_LEN)
        var active_len = len(gen_ids) - start_pos
        for t in range(SEQ_LEN):
            if t < active_len:
                ctx_tok[t] = gen_ids[start_pos + t]
            else:
                ctx_tok[t] = 0
        var logits = infer_model.inference(ctx_tok, ctx_pos)[0].copy()
        gen_ids.append(argmax_next_token(logits, active_len - 1, VOCAB_SIZE))

    var out_bytes = List[UInt8](capacity=len(gen_ids))
    for i in range(len(gen_ids)):
        var tid = Int(gen_ids[i])
        if tid < len(vocab):
            out_bytes.append(vocab[tid])
        else:
            out_bytes.append(UInt8(ord("?")))
    print("Generated:", String(unsafe_from_utf8=Span(out_bytes)))


def _generate_streaming[
    g: Graph, seq_len: Int, vocab_size: Int
](
    mut model: nn.Model[g],
    tokenizer: GPT2Tokenizer,
    prompt: String,
    max_tokens: Int,
    temperature: Float64,
    top_k: Int,
    mut rng_state: UInt64,
):
    var gen_ids = tokenizer.encode(prompt)
    if len(gen_ids) == 0 and tokenizer.eos_token_id >= 0:
        gen_ids.append(tokenizer.eos_token_id)

    var ctx_tok = Tensor[DType.int32](1, seq_len)
    var ctx_pos = Tensor[DType.int32](1, seq_len)
    for t in range(seq_len):
        ctx_pos[t] = Int32(t)

    var pending = List[UInt8]()
    var produced = 0
    var t0 = now()

    for _ in range(max_tokens):
        var start_pos = max(0, len(gen_ids) - seq_len)
        var active_len = len(gen_ids) - start_pos
        for t in range(seq_len):
            ctx_tok[t] = gen_ids[start_pos + t] if t < active_len else 0

        var logits = model.inference(ctx_tok, ctx_pos)[0].copy()
        var next_id: Int32
        if temperature <= 0.0:
            next_id = argmax_next_token(logits, active_len - 1, vocab_size)
        else:
            next_id = sample_top_k(
                logits,
                active_len - 1,
                vocab_size,
                temperature,
                top_k,
                rng_state,
            )

        if next_id == tokenizer.eos_token_id:
            break
        gen_ids.append(next_id)
        produced += 1

        var tok_bytes = tokenizer.decode_token_bytes(next_id)
        if len(tok_bytes) > 0:
            pending.extend(Span(tok_bytes))
            try:
                var piece = String(from_utf8=Span(pending))
                print(piece, end="", flush=True)
                pending.clear()
            except:
                pass

    if len(pending) > 0:
        print(String(unsafe_from_utf8=Span(pending)), end="", flush=True)

    var elapsed = Float64(now() - t0) / 1e9
    var tok_per_s = Float64(produced) / elapsed if elapsed > 0.0 else 0.0
    print(
        "\n["
        + String(produced)
        + " tokens in "
        + String(elapsed)
        + "s, "
        + String(tok_per_s)
        + " tok/s]"
    )


def run_pretrained[
    n_layer: Int, n_head: Int, n_embd: Int, label: StaticString
](default_dir: String) raises:
    var args = argv()
    var model_dir = default_dir
    var prompt_opt: Optional[String] = None
    var max_tokens = 32
    var temperature = 0.7
    var top_k = 40

    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == "--prompt" and i + 1 < len(args):
            prompt_opt = String(args[i + 1])
            i += 2
        elif arg == "--max-tokens" and i + 1 < len(args):
            max_tokens = Int(String(args[i + 1]))
            i += 2
        elif arg == "--temperature" and i + 1 < len(args):
            temperature = Float64(String(args[i + 1]))
            i += 2
        elif arg == "--top-k" and i + 1 < len(args):
            top_k = Int(String(args[i + 1]))
            i += 2
        elif not arg.startswith("-"):
            model_dir = arg
            i += 1
        else:
            raise Error(
                "Unknown or incomplete flag: "
                + arg
                + "\nUsage: mojo run -D GPT2_SIZE=124|355|774|1558 -I ."
                " examples/gpt2.mojo [model_dir] [--prompt TEXT]"
                " [--max-tokens N] [--temperature F] [--top-k K]"
            )

    var weights_path = String(Path(model_dir) / "model.safetensors")
    var vocab_path = String(Path(model_dir) / "vocab.json")
    var merges_path = String(Path(model_dir) / "merges.txt")

    comptime SEQ_LEN = GPT2_SEQ_LEN
    comptime VOCAB_SIZE = 50257
    comptime MAX_POS = 1024

    print("Loading GPT-2", label, "tokenizer from", model_dir, "...")
    var tokenizer = GPT2Tokenizer.load(vocab_path, merges_path)

    print(
        "Compiling & loading GPT-2",
        label,
        "weights from",
        weights_path,
        "...",
    )
    comptime infer_g = build_gpt2_graph[
        1,
        SEQ_LEN,
        VOCAB_SIZE,
        MAX_POS,
        n_layer,
        n_head,
        n_embd,
        False,
        compile_graph=True,
    ]()
    comptime stats = infer_g.compile_stats
    print(
        "Compiled graph:",
        stats.nodes_before,
        "->",
        stats.nodes_after,
        "nodes |",
        stats.fused_ops,
        "fused ops | activations:",
        Float64(stats.activation_bytes_before) / (1024.0 * 1024.0),
        "->",
        Float64(stats.activation_bytes_after) / (1024.0 * 1024.0),
        "MB",
    )
    var model = nn.Model[infer_g](inference_only=True, allocate_grads=False)
    var hf_names = gpt2_hf_name_map(materialize[infer_g](), n_layer)
    model.load_safetensors(weights_path, names=hf_names^, strict=True)
    model.eval()

    var rng_state: UInt64 = 1337
    if prompt_opt:
        _generate_streaming[infer_g, SEQ_LEN, VOCAB_SIZE](
            model,
            tokenizer,
            prompt_opt.value(),
            max_tokens,
            temperature,
            top_k,
            rng_state,
        )
    else:
        print(
            "GPT-2",
            label,
            "ready! Type a prompt (empty line or 'quit' to exit).",
        )
        while True:
            var line: String
            try:
                line = input("\nPrompt> ")
            except:
                break
            if line.byte_length() == 0 or line == "quit" or line == "exit":
                break
            _generate_streaming[infer_g, SEQ_LEN, VOCAB_SIZE](
                model,
                tokenizer,
                line,
                max_tokens,
                temperature,
                top_k,
                rng_state,
            )


def main() raises:
    comptime effective_size = 124 if (
        GPT2_124M == 1 and GPT2_SIZE == 0
    ) else GPT2_SIZE
    comptime if effective_size == 124:
        run_pretrained[12, 12, 768, "124M"]("examples/data/gpt2")
    elif effective_size == 355:
        run_pretrained[24, 16, 1024, "355M"]("examples/data/gpt2-medium")
    elif effective_size == 774:
        run_pretrained[36, 20, 1280, "774M"]("examples/data/gpt2-large")
    elif effective_size == 1558:
        run_pretrained[48, 25, 1600, "1.5B"]("examples/data/gpt2-xl")
    else:
        run_demo()
