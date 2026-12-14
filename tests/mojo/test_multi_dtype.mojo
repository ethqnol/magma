from std.math import isnan
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)
from std.utils.index import IndexList

from magma import Graph, OP, Tensor, TensorShape
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.params import Param
import magma.nn.functional as F
from magma.nn import Linear, MSELoss, Model, optim
from magma.utils.tensorutils import fill

from tests import assert_tensors_equal


def check_mlp_training[dt: DType]() raises:
    def create_mlp() -> Graph:
        var g = Graph(default_dtype=dt)
        var x = g.input(TensorShape(4, 3))
        var y = g.input(TensorShape(4, 2))
        var fc1 = Linear(8)
        var fc2 = Linear(2)
        var h = F.relu(g, fc1(g, x))
        var pred = fc2(g, h)
        var loss = MSELoss()(g, pred, y)
        g.out(pred)
        g.loss(loss)
        return g^

    comptime graph = create_mlp()
    comptime w0_sym = graph.params.symbols[0]
    var model = Model[graph, dt]()
    var optimizer = optim.Adam[graph](model.parameters, lr=0.05)

    var x = Tensor[dt](4, 3)
    var y = Tensor[dt](4, 2)
    for i in range(4):
        for j in range(3):
            x[i * 3 + j] = Scalar[dt](Float64((i + 1) * (j + 1)) * 0.25)
    for i in range(4):
        y[i * 2] = Scalar[dt](1.0 + Float64(i) * 0.5)
        y[i * 2 + 1] = Scalar[dt](-0.5 + Float64(i) * 0.25)

    var w_before = model.tensor[dt](w0_sym).to_tensor()

    var first_loss: Float64 = 0.0
    var last_loss: Float64 = 0.0
    for step_idx in range(8):
        var loss = Float64(model.forward(x, y)[0])
        assert_true(not isnan(loss))
        if step_idx == 0:
            first_loss = loss
        last_loss = loss
        optimizer.zero_grad()
        model.backward()
        optimizer.step()

    assert_true(last_loss < first_loss)
    var w_after = model.tensor[dt](w0_sym).to_tensor()
    var max_delta: Float64 = 0.0
    for i in range(w_after.num_elements()):
        var diff = abs(Float64(w_after[i]) - Float64(w_before[i]))
        if diff > max_delta:
            max_delta = diff
    assert_true(max_delta > 0.0)


def test_float64_mlp_training() raises:
    check_mlp_training[DType.float64]()


def test_bfloat16_mlp_training() raises:
    check_mlp_training[DType.bfloat16]()


def test_float16_mlp_training() raises:
    check_mlp_training[DType.float16]()


def test_cast_mixed_precision_forward_and_backward() raises:
    def create_cast_graph() -> Graph:
        var g = Graph(default_dtype=DType.bfloat16)
        var x = g.input(TensorShape(2, 3), dtype=DType.bfloat16)
        var w = g.param(
            TensorShape(3, 2),
            init=Param(
                [
                    BFloat16(0.5),
                    BFloat16(-1.0),
                    BFloat16(1.5),
                    BFloat16(0.25),
                    BFloat16(-0.5),
                    BFloat16(2.0),
                ]
            ),
            dtype=DType.bfloat16,
        )
        var y_bf16 = g.op(OP.DOT, x, w)
        var y_f32 = g.cast(y_bf16, DType.float32)
        var target = g.input(TensorShape(2, 2), dtype=DType.float32)
        var loss = F.mse_loss(g, y_f32, target)
        g.out(y_f32)
        g.loss(loss)
        return g^

    comptime graph = create_cast_graph()
    comptime w_sym = graph.params.symbols[0]
    var model = Model[graph]()

    var x = Tensor[DType.bfloat16](2, 3)
    x[0] = 1.0
    x[1] = 2.0
    x[2] = -1.0
    x[3] = 0.5
    x[4] = -1.5
    x[5] = 2.0
    var target = Tensor[DType.float32](2, 2)
    fill(target, 0.0)

    var loss = model.forward(x, target)[0]
    # y_bf16[0] = [1*0.5 + 2*1.5 + (-1)*(-0.5), 1*(-1) + 2*0.25 + (-1)*2]
    #           = [4.0, -2.5]
    # y_bf16[1] = [0.5*0.5 + (-1.5)*1.5 + 2*(-0.5), 0.5*(-1) + (-1.5)*0.25 + 2*2]
    #           = [-3.0, 3.125]
    var exp_loss = Float32((16.0 + 6.25 + 9.0 + 3.125 * 3.125) / 4.0)
    assert_almost_equal(loss, exp_loss, atol=1e-2, rtol=1e-2)

    model.backward()
    # dL/dy_f32 = 2 * (y_f32 - 0) / 4 = 0.5 * y_f32 -> flows back into grad[w] (bfloat16).
    var w_grad = model.grad[DType.bfloat16](w_sym)
    # w[0, 0] grad = x[0,0]*0.5*y[0,0] + x[1,0]*0.5*y[1,0] = 1.0*2.0 + 0.5*(-1.5) = 1.25
    assert_almost_equal(Float32(w_grad[0]), Float32(1.25), atol=5e-2, rtol=5e-2)

    # Also check int32 -> float32 and bool -> float32 non-differentiable OP.CAST.
    def create_int_bool_cast_graph() -> Graph:
        var g = Graph()
        var xi = g.input(TensorShape(4), dtype=DType.int32)
        var xb = g.input(TensorShape(4), dtype=DType.bool)
        var xf_from_i = g.cast(xi, DType.float32)
        var xf_from_b = g.cast(xb, DType.float32)
        var sum_out = g.op(OP.ADD, xf_from_i, xf_from_b)
        g.out(sum_out)
        return g^

    comptime g2 = create_int_bool_cast_graph()
    var m2 = Model[g2](inference_only=True)
    var ti = Tensor[DType.int32](4)
    var tb = Tensor[DType.bool](4)
    ti[0] = -3
    ti[1] = 0
    ti[2] = 7
    ti[3] = 10
    tb[0] = True
    tb[1] = False
    tb[2] = True
    tb[3] = False
    var res = m2.inference(ti, tb)[0].copy()
    assert_almost_equal(res[0], Float32(-2.0))
    assert_almost_equal(res[1], Float32(0.0))
    assert_almost_equal(res[2], Float32(8.0))
    assert_almost_equal(res[3], Float32(10.0))


def test_integer_ops_and_mixed_outputs() raises:
    # Exercise RESHAPE, TRANSPOSE, SLICE, CONCAT, SPLIT on integer tensors.
    def create_int32_pipeline() -> Graph:
        var g = Graph(default_dtype=DType.int32)
        var a = g.input(TensorShape(2, 2), dtype=DType.int32)
        var b = g.input(TensorShape(2, 2), dtype=DType.int32)
        var cat = g.concat(a, b, dim=0)  # (4, 2)
        var tr = g.op(
            OP.TRANSPOSE,
            cat,
            attributes=AttributeVector(Attribute("axes", IndexList[2](1, 0))),
        )  # (2, 4)
        var parts = g.split(tr, [1, 3], dim=1)  # (2, 1), (2, 3)
        var sliced = g.op(
            OP.SLICE,
            parts[1],
            attributes=AttributeVector(
                Attribute("starts", IndexList[2](0, 1)),
                Attribute("ends", IndexList[2](2, 3)),
                Attribute("steps", IndexList[2](1, 1)),
            ),
        )  # (2, 2)
        var flat = g.op(OP.FLATTEN, sliced)  # (4,)
        g.out(flat)
        return g^

    comptime int_g = create_int32_pipeline()
    comptime flat_sym = int_g.outputs[0]
    var int_model = Model[int_g](inference_only=True)

    var a = Tensor[DType.int32](2, 2)
    var b = Tensor[DType.int32](2, 2)
    for i in range(4):
        a[i] = Int32(i + 1)
        b[i] = Int32((i + 1) * 10)
    int_model.run(a, b)
    var out_i32 = int_model.tensor[DType.int32](flat_sym)
    # cat = [[1,2],[3,4],[10,20],[30,40]], tr = [[1,3,10,30],[2,4,20,40]]
    # parts[1] = [[3,10,30],[4,20,40]], sliced[:, 1:3] = [[10,30],[20,40]]
    assert_equal(out_i32[0], Int32(10))
    assert_equal(out_i32[1], Int32(30))
    assert_equal(out_i32[2], Int32(20))
    assert_equal(out_i32[3], Int32(40))

    # Also test int64 RESHAPE + mixed (int32, float32) graph via Model.run.
    def create_mixed_graph() -> Graph:
        var g = Graph()
        var xi = g.input(TensorShape(2, 3), dtype=DType.int64)
        var xf = g.input(TensorShape(2, 3), dtype=DType.float32)
        var ri = g.op(
            OP.RESHAPE,
            xi,
            attributes=AttributeVector(Attribute("shape", TensorShape(3, 2))),
        )
        var rf = F.relu(g, xf)
        g.out(ri)
        g.out(rf)
        return g^

    comptime mix_g = create_mixed_graph()
    comptime ri_sym = mix_g.outputs[0]
    comptime rf_sym = mix_g.outputs[1]
    var mix_model = Model[mix_g](inference_only=True)

    var xi = Tensor[DType.int64](2, 3)
    var xf = Tensor[DType.float32](2, 3)
    for i in range(6):
        xi[i] = Int64(i * 100)
        xf[i] = Float32(i - 2)

    mix_model.run(xi, xf)
    var got_i = mix_model.tensor[DType.int64](ri_sym)
    var got_f = mix_model.tensor[DType.float32](rf_sym)
    assert_equal(got_i.shape(), TensorShape(3, 2))
    assert_equal(got_i[5], Int64(500))
    assert_almost_equal(got_f[0], Float32(0.0))
    assert_almost_equal(got_f[5], Float32(3.0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
