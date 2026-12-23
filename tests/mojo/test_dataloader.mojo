from std.math import isfinite
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Tensor, TensorShape
from magma.nn import optim
from magma.utils import DataLoader


def test_dataloader_homogeneous_and_drop_last() raises:
    comptime N = 10
    comptime F = 2
    var data = Tensor[DType.float32](N, F)
    var labels = Tensor[DType.float32](N, 1)
    for i in range(N):
        data[i * F + 0] = Float32(i)
        data[i * F + 1] = Float32(i * 10)
        labels[i] = Float32(i + 100)

    var drop_loader = DataLoader(data, labels, batch_size=4)
    assert_equal(len(drop_loader), 2)
    var drop_batches = 0
    for batch in drop_loader:
        assert_equal(batch[0].dim(0), 4)
        assert_equal(batch[1].dim(0), 4)
        for j in range(4):
            var expected = Float64(drop_batches * 4 + j)
            assert_almost_equal(Float64(batch[0][j * F]), expected, atol=1e-6)
            assert_almost_equal(
                Float64(batch[1][j]), expected + 100.0, atol=1e-6
            )
        drop_batches += 1
    assert_equal(drop_batches, 2)

    var keep_loader = DataLoader(data, labels, batch_size=4, drop_last=False)
    assert_equal(len(keep_loader), 3)
    var seen = 0
    var idx = 0
    for batch in keep_loader:
        var expected_bs = 4 if idx < 2 else 2
        assert_equal(batch.data.dim(0), expected_bs)
        assert_equal(batch.labels.dim(0), expected_bs)
        for j in range(expected_bs):
            assert_almost_equal(
                Float64(batch.data[j * F]), Float64(seen), atol=1e-6
            )
            assert_almost_equal(
                Float64(batch.labels[j]), Float64(seen + 100), atol=1e-6
            )
            seen += 1
        idx += 1
    assert_equal(seen, N)


def test_dataloader_heterogeneous_dtypes_and_model_training() raises:
    comptime N = 16
    comptime BS = 4
    comptime D_IN = 2
    comptime N_CLS = 2

    var c0 = List[Float32](capacity=N)
    var c1 = List[Float32](capacity=N)
    var tgt_buf = List[Int32](capacity=N)
    for i in range(N):
        if i < N // 2:
            c0.append(-1.0 - Float32(i) * 0.1)
            c1.append(-0.5)
            tgt_buf.append(0)
        else:
            c0.append(1.0 + Float32(i - N // 2) * 0.1)
            c1.append(0.5)
            tgt_buf.append(1)

    var cols = List[Span[Float32, origin_of(c0)]]()
    cols.append(
        Span(
            unsafe_ptr=c0.unsafe_ptr().unsafe_origin_cast[origin_of(c0)](),
            length=N,
        )
    )
    cols.append(
        Span(
            unsafe_ptr=c1.unsafe_ptr().unsafe_origin_cast[origin_of(c0)](),
            length=N,
        )
    )
    var x = Tensor[DType.float32].from_columns(cols)
    var y = Tensor[DType.int32].from_span(Span(tgt_buf))

    def build_model() -> Graph:
        var g = Graph()
        var inp = g.input(TensorShape(BS, D_IN))
        var tgt = g.input(TensorShape(BS), dtype=DType.int32)
        var fc = nn.Linear(D_IN, N_CLS, bias=True)
        var logits = fc(g, inp)
        g.out(logits)
        g.loss(F.cross_entropy(g, logits, tgt))
        g.compile()
        return g^

    comptime g = build_model()
    var model = nn.Model[g]()
    var opt = optim.SGD[g](model.parameters, lr=0.1)
    var loader = DataLoader[DType.float32, DType.int32](
        x, y, batch_size=BS, shuffle=True, drop_last=True, seed=7
    )

    var first_loss = Float64(0.0)
    var last_loss = Float64(0.0)
    for epoch in range(25):
        loader.set_epoch(epoch)
        var epoch_loss = Float64(0.0)
        for batch in loader:
            var l = Float64(model.forward(batch.data, batch.labels)[0])
            assert_true(isfinite(l))
            epoch_loss += l
            opt.zero_grad()
            model.backward()
            opt.step()
        epoch_loss /= Float64(len(loader))
        if epoch == 0:
            first_loss = epoch_loss
        last_loss = epoch_loss
    assert_true(last_loss < first_loss)


def test_dataloader_shuffle_bijection_determinism_and_epochs() raises:
    comptime N = 13
    var data = Tensor[DType.float32](N, 2)
    var labels = Tensor[DType.int32](N)
    for i in range(N):
        data[i * 2 + 0] = Float32(i)
        data[i * 2 + 1] = Float32(i * 3 + 1)
        labels[i] = Int32(i)

    var loader = DataLoader[DType.float32, DType.int32](
        data, labels, batch_size=4, shuffle=True, drop_last=False, seed=123
    )

    var order0 = List[Int]()
    var counts = List[Int](length=N, fill=0)
    for batch in loader:
        for j in range(batch.labels.dim(0)):
            var lbl = Int(batch.labels[j])
            assert_almost_equal(
                Float64(batch.data[j * 2 + 0]), Float64(lbl), atol=1e-6
            )
            assert_almost_equal(
                Float64(batch.data[j * 2 + 1]),
                Float64(lbl * 3 + 1),
                atol=1e-6,
            )
            counts[lbl] += 1
            order0.append(lbl)
    for i in range(N):
        assert_equal(counts[i], 1)

    # Reproducible with same seed & epoch
    var order0_again = List[Int]()
    for batch in loader:
        for j in range(batch.labels.dim(0)):
            order0_again.append(Int(batch.labels[j]))
    var same = True
    for i in range(N):
        if order0[i] != order0_again[i]:
            same = False
    assert_true(same)

    # Distinct order after set_epoch(1)
    loader.set_epoch(1)
    var order1 = List[Int]()
    for batch in loader:
        for j in range(batch.labels.dim(0)):
            order1.append(Int(batch.labels[j]))
    var changed = False
    for i in range(N):
        if order0[i] != order1[i]:
            changed = True
    assert_true(changed)


def test_dataloader_validation_errors() raises:
    var x = Tensor[DType.float32](6, 2)
    var y = Tensor[DType.float32](6, 1)
    var y_bad = Tensor[DType.float32](5, 1)
    var x0 = Tensor[DType.float32](TensorShape())

    var err_bs = False
    try:
        _ = DataLoader(x, y, batch_size=0)
    except:
        err_bs = True
    assert_true(err_bs)

    var err_dim = False
    try:
        _ = DataLoader(x, y_bad, batch_size=2)
    except:
        err_dim = True
    assert_true(err_dim)

    var err_rank = False
    try:
        _ = DataLoader(x0, y, batch_size=1)
    except:
        err_rank = True
    assert_true(err_rank)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
