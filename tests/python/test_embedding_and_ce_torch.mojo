from std.python import Python
from std.testing import TestSuite, assert_almost_equal
from std.utils.numerics import max_finite

from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.params import Param
from magma.nn import CrossEntropyLoss, Embedding, Linear, Model, optim
from magma.utils.rand_utils import MersenneTwister

from tests import to_numpy, to_tensor


def make_f32_weights(n: Int, seed_val: Int) -> List[Float32]:
    var prng = MersenneTwister(seed_val)
    var out = List[Float32](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(Float32(v * 0.4))
    return out^


def make_bf16_weights(n: Int, seed_val: Int) -> List[BFloat16]:
    var prng = MersenneTwister(seed_val)
    var out = List[BFloat16](capacity=n)
    for _ in range(n):
        var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
        out.append(BFloat16(v * 0.4))
    return out^


def check_embedding_torch_parity[F: DType, I: DType](atol: Float64) raises:
    comptime V = 6
    comptime D = 5

    def make_table() -> List[Scalar[F]]:
        var prng = MersenneTwister(314)
        var out = List[Scalar[F]](capacity=V * D)
        for _ in range(V * D):
            var v = Float64(prng.next()) / Float64(max_finite[DType.int32]())
            out.append(Scalar[F](v * 0.5))
        return out^

    comptime init_table = make_table()

    def create_graph() -> Graph:
        var g = Graph(default_dtype=F)
        var idx = g.input(TensorShape(2, 4), dtype=I)
        var w = g.param(
            TensorShape(V, D),
            init=Param(materialize[init_table]()),
            dtype=F,
        )
        var out = g.op(OP.EMBEDDING, w, idx)
        g.out(out)
        return g^

    comptime graph = create_graph()
    comptime w_sym = graph.params.symbols[0]
    comptime out_sym = graph.outputs[0]
    var model = Model[graph, F](inference_only=True)

    var idx = Tensor[I](2, 4)
    idx[0] = 2
    idx[1] = 0
    idx[2] = 2
    idx[3] = 5
    idx[4] = 1
    idx[5] = 2
    idx[6] = 5
    idx[7] = 3

    model.run(idx)
    var ug = Tensor[F](2, 4, D)
    for i in range(ug.num_elements()):
        ug[i] = Scalar[F](Float64((i % 7) - 3) * 0.2)
    model.backward(ug)

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_dt = torch.bfloat16 if F == DType.bfloat16 else torch.float32
    var w_t = (
        torch.from_numpy(
            to_numpy(model.tensor[F](w_sym).to_tensor().cast[DType.float32]())
        )
        .to(py_dt)
        .detach()
        .requires_grad_(True)
    )
    var idx_t = torch.from_numpy(to_numpy(idx)).to(torch.int64)
    var out_t = F_torch.embedding(idx_t, w_t)
    var ug_t = torch.from_numpy(to_numpy(ug.cast[DType.float32]())).to(py_dt)
    _ = out_t.backward(ug_t)

    var mojo_out = model.tensor[F](out_sym)
    var py_out = to_tensor[DType.float32](out_t.float().detach().cpu().numpy())
    for i in range(py_out.num_elements()):
        assert_almost_equal(
            Float64(mojo_out[i]), Float64(py_out[i]), atol=atol, rtol=atol
        )

    var mojo_dw = model.grad[F](w_sym)
    var py_dw = to_tensor[DType.float32](
        w_t.grad.float().detach().cpu().numpy()
    )
    for i in range(py_dw.num_elements()):
        assert_almost_equal(
            Float64(mojo_dw[i]), Float64(py_dw[i]), atol=atol, rtol=atol
        )


def test_embedding_torch_parity() raises:
    check_embedding_torch_parity[DType.float32, DType.int32](1e-5)
    check_embedding_torch_parity[DType.float32, DType.int64](1e-5)
    check_embedding_torch_parity[DType.bfloat16, DType.int32](5e-2)


def test_cross_entropy_idx_2d_3d_torch_parity() raises:
    # 2D [3, 5] float32 + int32
    comptime init_2d = make_f32_weights(15, 51)

    def create_2d() -> Graph:
        var g = Graph()
        var tgt = g.input(TensorShape(3), dtype=DType.int32)
        var logits = g.param(
            TensorShape(3, 5), init=Param(materialize[init_2d]())
        )
        var loss = CrossEntropyLoss()(g, logits, tgt)
        g.out(loss)
        g.loss(loss)
        return g^

    comptime g2 = create_2d()
    comptime l2_sym = g2.params.symbols[0]
    var m2 = Model[g2]()
    var tgt2 = Tensor[DType.int32](3)
    tgt2[0] = 4
    tgt2[1] = 1
    tgt2[2] = 0
    var loss2 = m2.forward(tgt2)[0]
    m2.backward()

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")
    var py_l2 = (
        torch.from_numpy(to_numpy(m2.tensor[DType.float32](l2_sym).to_tensor()))
        .clone()
        .requires_grad_(True)
    )
    var py_t2 = torch.from_numpy(to_numpy(tgt2)).to(torch.int64)
    var py_loss2 = F_torch.cross_entropy(py_l2, py_t2)
    _ = py_loss2.backward()

    assert_almost_equal(
        Float64(loss2), Float64(py=py_loss2.item()), atol=1e-5, rtol=1e-5
    )
    var py_dl2 = to_tensor[DType.float32](py_l2.grad.detach().cpu().numpy())
    var mojo_dl2 = m2.grad[DType.float32](l2_sym)
    for i in range(15):
        assert_almost_equal(
            Float64(mojo_dl2[i]), Float64(py_dl2[i]), atol=1e-5, rtol=1e-5
        )

    # 3D [2, 3, 4] float64 + int64
    def create_3d() -> Graph:
        var g = Graph(default_dtype=DType.float64)
        var tgt = g.input(TensorShape(2, 3), dtype=DType.int64)
        var init_w = List[Float64](capacity=24)
        for i in range(24):
            init_w.append(Float64((i % 9) - 4) * 0.35)
        var logits = g.param(
            TensorShape(2, 3, 4), init=Param(init_w), dtype=DType.float64
        )
        var loss = CrossEntropyLoss()(g, logits, tgt)
        g.out(loss)
        g.loss(loss)
        return g^

    comptime g3 = create_3d()
    comptime l3_sym = g3.params.symbols[0]
    var m3 = Model[g3, DType.float64]()
    var tgt3 = Tensor[DType.int64](2, 3)
    tgt3[0] = 3
    tgt3[1] = 0
    tgt3[2] = 2
    tgt3[3] = 1
    tgt3[4] = 2
    tgt3[5] = 0
    var loss3 = m3.forward(tgt3)[0]
    m3.backward()

    var py_l3 = (
        torch.from_numpy(to_numpy(m3.tensor[DType.float64](l3_sym).to_tensor()))
        .clone()
        .requires_grad_(True)
    )
    var py_t3 = torch.from_numpy(to_numpy(tgt3)).to(torch.int64)
    var py_loss3 = F_torch.cross_entropy(py_l3.view(-1, 4), py_t3.view(-1))
    _ = py_loss3.backward()

    assert_almost_equal(
        loss3, Float64(py=py_loss3.item()), atol=1e-12, rtol=1e-12
    )
    var py_dl3 = to_tensor[DType.float64](py_l3.grad.detach().cpu().numpy())
    var mojo_dl3 = m3.grad[DType.float64](l3_sym)
    for i in range(24):
        assert_almost_equal(mojo_dl3[i], py_dl3[i], atol=1e-12, rtol=1e-12)


def test_end_to_end_embedding_linear_ce_adam_torch_parity() raises:
    comptime V = 8
    comptime D = 4
    comptime C = 5
    comptime emb_init = make_f32_weights(V * D, 101)
    comptime lin_w_init = make_f32_weights(D * C, 202)
    comptime lin_b_init = make_f32_weights(C, 303)

    def create_e2e() -> Graph:
        var g = Graph(default_dtype=DType.float32)
        var tokens = g.input(TensorShape(2, 3), dtype=DType.int32)
        var targets = g.input(TensorShape(2, 3), dtype=DType.int64)
        var emb_w = g.param(
            TensorShape(V, D), init=Param(materialize[emb_init]())
        )
        var lin_w = g.param(
            TensorShape(D, C), init=Param(materialize[lin_w_init]())
        )
        var lin_b = g.param(
            TensorShape(C), init=Param(materialize[lin_b_init]())
        )
        var x = g.op(OP.EMBEDDING, emb_w, tokens)
        var logits = g.op(OP.ADD, g.op(OP.DOT, x, lin_w), lin_b)
        var loss = CrossEntropyLoss()(g, logits, targets)
        g.out(logits)
        g.loss(loss)
        return g^

    comptime graph = create_e2e()
    comptime emb_sym = graph.params.symbols[0]
    comptime lw_sym = graph.params.symbols[1]
    comptime lb_sym = graph.params.symbols[2]

    var model = Model[graph]()
    comptime lr: Float64 = 0.02
    var opt = optim.Adam[graph](model.parameters, lr=lr)

    var tokens = Tensor[DType.int32](2, 3)
    tokens[0] = 1
    tokens[1] = 4
    tokens[2] = 1
    tokens[3] = 7
    tokens[4] = 0
    tokens[5] = 4

    var targets = Tensor[DType.int64](2, 3)
    targets[0] = 2
    targets[1] = 0
    targets[2] = 4
    targets[3] = 1
    targets[4] = 3
    targets[5] = 2

    var torch = Python.import_module("torch")
    var F_torch = Python.import_module("torch.nn.functional")

    var t_tok = torch.from_numpy(to_numpy(tokens)).to(torch.int64)
    var t_tgt = torch.from_numpy(to_numpy(targets)).to(torch.int64)
    var t_emb = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](emb_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_lw = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](lw_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var t_lb = (
        torch.from_numpy(
            to_numpy(model.tensor[DType.float32](lb_sym).to_tensor())
        )
        .clone()
        .requires_grad_(True)
    )
    var py_opt = torch.optim.Adam([t_emb, t_lw, t_lb], lr=lr)

    for _ in range(5):
        var mojo_loss = model.forward(tokens, targets)[0]
        opt.zero_grad()
        model.backward()
        opt.step()

        var py_x = F_torch.embedding(t_tok, t_emb)
        var py_logits = torch.matmul(py_x, t_lw) + t_lb
        var py_loss = F_torch.cross_entropy(
            py_logits.view(-1, C), t_tgt.view(-1)
        )
        _ = py_opt.zero_grad()
        _ = py_loss.backward()
        _ = py_opt.step()

        assert_almost_equal(
            Float64(mojo_loss), Float64(py=py_loss.item()), atol=1e-5, rtol=1e-5
        )

    var py_emb = to_tensor[DType.float32](t_emb.detach().cpu().numpy())
    var py_lw = to_tensor[DType.float32](t_lw.detach().cpu().numpy())
    var mojo_emb = model.tensor[DType.float32](emb_sym)
    var mojo_lw = model.tensor[DType.float32](lw_sym)
    for i in range(V * D):
        assert_almost_equal(mojo_emb[i], py_emb[i], atol=1e-5, rtol=1e-5)
    for i in range(D * C):
        assert_almost_equal(mojo_lw[i], py_lw[i], atol=1e-5, rtol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
