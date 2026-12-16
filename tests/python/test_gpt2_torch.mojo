from std.os import remove
from std.python import Python, PythonObject
from std.testing import TestSuite, assert_almost_equal, assert_equal

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Module


struct GPT2Attention(Copyable, Module, Movable):
    var embed_dim: Int
    var num_heads: Int
    var head_dim: Int
    var c_attn: nn.Linear
    var c_proj: nn.Linear

    def __init__(out self, embed_dim: Int, num_heads: Int):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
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
    var c_fc: nn.Linear
    var c_proj: nn.Linear

    def __init__(out self, embed_dim: Int):
        self.c_fc = nn.Linear(embed_dim, 4 * embed_dim, bias=True)
        self.c_proj = nn.Linear(4 * embed_dim, embed_dim, bias=True)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return self.c_proj(g, F.gelu(g, self.c_fc(g, x), approximate="tanh"))


struct GPT2Block(Copyable, Module, Movable):
    var ln_1: nn.LayerNorm
    var attn: GPT2Attention
    var ln_2: nn.LayerNorm
    var mlp: GPT2MLP

    def __init__(out self, embed_dim: Int, num_heads: Int):
        self.ln_1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.attn = GPT2Attention(embed_dim, num_heads)
        self.ln_2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.mlp = GPT2MLP(embed_dim)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.ln_1(g, x)))
        return g.op(OP.ADD, h, self.mlp(g, self.ln_2(g, h)))


struct GPT2(Copyable, Movable):
    var wte: nn.Embedding
    var wpe: nn.Embedding
    var blocks: List[GPT2Block]
    var ln_f: nn.LayerNorm

    def __init__(
        out self,
        vocab_size: Int,
        max_seq_len: Int,
        n_layer: Int,
        n_head: Int,
        n_embd: Int,
    ):
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(max_seq_len, n_embd)
        self.blocks = List[GPT2Block](capacity=n_layer)
        for _ in range(n_layer):
            self.blocks.append(GPT2Block(n_embd, n_head))
        self.ln_f = nn.LayerNorm(n_embd, eps=1e-5)

    def forward(
        mut self, mut g: Graph, tokens: Symbol, positions: Symbol
    ) -> Symbol:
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
    var trainable = List[Symbol]()
    for i in range(len(g.params)):
        var sym = g.params.symbols[i]
        if sym.trainable:
            trainable.append(sym)
    var expected = 4 + 12 * n_layer
    if len(trainable) != expected:
        raise Error("Unexpected trainable parameter count for GPT2")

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


def build_gpt2_infer_graph[
    batch_size: Int,
    seq_len: Int,
    vocab_size: Int,
    max_seq_len: Int,
    n_layer: Int,
    n_head: Int,
    n_embd: Int,
]() -> Graph:
    var g = Graph()
    var tokens = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)
    var positions = g.input(TensorShape(batch_size, seq_len), dtype=DType.int32)
    var gpt2 = GPT2(vocab_size, max_seq_len, n_layer, n_head, n_embd)
    var logits = gpt2.forward(g, tokens, positions)
    g.out(logits)
    return g^


def test_gpt2_hf_safetensors_torch_parity() raises:
    var torch = Python.import_module("torch")
    var torch_f = Python.import_module("torch.nn.functional")
    var json = Python.import_module("json")
    var struct_mod = Python.import_module("struct")
    var builtins = Python.import_module("builtins")

    comptime B = 2
    comptime T = 6
    comptime V = 24
    comptime MAX_POS = 16
    comptime N_LAYER = 2
    comptime N_HEAD = 4
    comptime D = 16
    comptime D_H = D // N_HEAD

    _ = torch.manual_seed(1234)
    var weights = Python.dict()
    weights["wte.weight"] = torch.randn(V, D, dtype=torch.float32) * 0.1
    weights["wpe.weight"] = torch.randn(MAX_POS, D, dtype=torch.float32) * 0.1
    for l in range(N_LAYER):
        var p = "h." + String(l) + "."
        weights[p + "ln_1.weight"] = (
            torch.ones(D, dtype=torch.float32)
            + torch.randn(D, dtype=torch.float32) * 0.05
        )
        weights[p + "ln_1.bias"] = torch.randn(D, dtype=torch.float32) * 0.05
        weights[p + "attn.c_attn.weight"] = (
            torch.randn(D, 3 * D, dtype=torch.float32) * 0.1
        )
        weights[p + "attn.c_attn.bias"] = (
            torch.randn(3 * D, dtype=torch.float32) * 0.02
        )
        weights[p + "attn.c_proj.weight"] = (
            torch.randn(D, D, dtype=torch.float32) * 0.1
        )
        weights[p + "attn.c_proj.bias"] = (
            torch.randn(D, dtype=torch.float32) * 0.02
        )
        weights[p + "ln_2.weight"] = (
            torch.ones(D, dtype=torch.float32)
            + torch.randn(D, dtype=torch.float32) * 0.05
        )
        weights[p + "ln_2.bias"] = torch.randn(D, dtype=torch.float32) * 0.05
        weights[p + "mlp.c_fc.weight"] = (
            torch.randn(D, 4 * D, dtype=torch.float32) * 0.1
        )
        weights[p + "mlp.c_fc.bias"] = (
            torch.randn(4 * D, dtype=torch.float32) * 0.02
        )
        weights[p + "mlp.c_proj.weight"] = (
            torch.randn(4 * D, D, dtype=torch.float32) * 0.1
        )
        weights[p + "mlp.c_proj.bias"] = (
            torch.randn(D, dtype=torch.float32) * 0.02
        )
    weights["ln_f.weight"] = (
        torch.ones(D, dtype=torch.float32)
        + torch.randn(D, dtype=torch.float32) * 0.05
    )
    weights["ln_f.bias"] = torch.randn(D, dtype=torch.float32) * 0.05

    # Serialize weights in HuggingFace safetensors format.
    var path = "/tmp/magma_gpt2_hf_parity.safetensors"
    var hdr = Python.dict()
    var chunks = Python.list()
    var offset = 0
    for item in weights.items():
        var key = item[0]
        var ten = item[1].contiguous()
        var raw = ten.numpy().tobytes()
        var nbytes = Int(py=builtins.len(raw))
        var shape_py = Python.list()
        for dim in ten.shape:
            shape_py.append(dim)
        var entry = Python.dict()
        entry["dtype"] = "F32"
        entry["shape"] = shape_py
        entry["data_offsets"] = Python.list(offset, offset + nbytes)
        hdr[key] = entry
        chunks.append(raw)
        offset += nbytes

    var hdr_bytes = json.dumps(hdr).encode("utf-8")
    var prefix = struct_mod.pack("<Q", builtins.len(hdr_bytes))
    var fh = builtins.open(path, "wb")
    fh.write(prefix)
    fh.write(hdr_bytes)
    for chunk in chunks:
        fh.write(chunk)
    fh.close()

    # Compute PyTorch reference logits.
    var tok_py = torch.tensor(
        [[1, 5, 12, 3, 20, 7], [19, 0, 8, 15, 2, 11]], dtype=torch.int64
    )
    var pos_py = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], dtype=torch.int64
    )

    var h_py = torch_f.embedding(
        tok_py, weights["wte.weight"]
    ) + torch_f.embedding(pos_py, weights["wpe.weight"])
    var norm_shape = Python.tuple(D)
    for l in range(N_LAYER):
        var p = "h." + String(l) + "."
        var u = torch_f.layer_norm(
            h_py,
            norm_shape,
            weights[p + "ln_1.weight"],
            weights[p + "ln_1.bias"],
            1e-5,
        )
        var qkv = (
            torch.matmul(u, weights[p + "attn.c_attn.weight"])
            + weights[p + "attn.c_attn.bias"]
        )
        var qkv_parts = qkv.split(D, dim=2)
        var q_py = qkv_parts[0].view(B, T, N_HEAD, D_H).transpose(1, 2)
        var k_py = qkv_parts[1].view(B, T, N_HEAD, D_H).transpose(1, 2)
        var v_py = qkv_parts[2].view(B, T, N_HEAD, D_H).transpose(1, 2)
        var ctx_py = torch_f.scaled_dot_product_attention(
            q_py, k_py, v_py, is_causal=True
        )
        var attn_out = (
            torch.matmul(
                ctx_py.transpose(1, 2).contiguous().view(B, T, D),
                weights[p + "attn.c_proj.weight"],
            )
            + weights[p + "attn.c_proj.bias"]
        )
        h_py = h_py + attn_out

        var m = torch_f.layer_norm(
            h_py,
            norm_shape,
            weights[p + "ln_2.weight"],
            weights[p + "ln_2.bias"],
            1e-5,
        )
        var mlp_hidden = torch_f.gelu(
            torch.matmul(m, weights[p + "mlp.c_fc.weight"])
            + weights[p + "mlp.c_fc.bias"],
            approximate="tanh",
        )
        var mlp_out = (
            torch.matmul(mlp_hidden, weights[p + "mlp.c_proj.weight"])
            + weights[p + "mlp.c_proj.bias"]
        )
        h_py = h_py + mlp_out

    var final_h = torch_f.layer_norm(
        h_py, norm_shape, weights["ln_f.weight"], weights["ln_f.bias"], 1e-5
    )
    var ref_logits = torch.matmul(final_h, weights["wte.weight"].t()).reshape(
        -1
    )
    var ref_np = ref_logits.numpy()

    # Load into Magma GPT2 and run inference.
    comptime g = build_gpt2_infer_graph[B, T, V, MAX_POS, N_LAYER, N_HEAD, D]()
    var model = nn.Model[g](inference_only=True)
    var hf_names = gpt2_hf_name_map(materialize[g](), N_LAYER)
    model.load_safetensors(path, names=hf_names^, strict=True)
    remove(path)
    model.eval()

    var tokens = Tensor[DType.int32](B, T)
    var positions = Tensor[DType.int32](B, T)
    var tok_flat = tok_py.reshape(-1)
    var pos_flat = pos_py.reshape(-1)
    for i in range(B * T):
        tokens[i] = Int32(Int(py=tok_flat[i].item()))
        positions[i] = Int32(Int(py=pos_flat[i].item()))

    var logits = model.inference(tokens, positions)[0].copy()
    assert_equal(logits.shape(), TensorShape(B, T, V))

    for i in range(B * T * V):
        assert_almost_equal(logits[i], Float32(py=ref_np[i]), atol=1e-4)

    # Verify exact greedy next-token agreement at every position.
    for row in range(B * T):
        var best_magma = 0
        var best_torch = 0
        for v in range(1, V):
            var off = row * V + v
            if logits[off] > logits[row * V + best_magma]:
                best_magma = v
            if Float32(py=ref_np[off]) > Float32(
                py=ref_np[row * V + best_torch]
            ):
                best_torch = v
        assert_equal(best_magma, best_torch)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
