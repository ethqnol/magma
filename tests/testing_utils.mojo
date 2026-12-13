from std.testing import assert_almost_equal, assert_equal

from magma import dtype
from magma.autograd import Graph, OP
from magma.autograd.attributes import AttributeVector
from magma.autograd.ops.ops import backward_op
from magma.nn import ImmTensorView, Model, Tensor, TensorShape


def assert_tensors_equal[
    dt1: DType, dt2: DType, //, mode: String = "exact", msg: String = "Error"
](t1: ImmTensorView[dt1, _], t2: ImmTensorView[dt2, _]) raises:
    comptime assert (
        mode == "exact" or mode == "almost"
    ), "Mode must be either 'exact' or 'almost'"
    comptime assert dt1 == dt2, "Tensor DType mismatch"

    assert_equal(t1.shape(), t2.shape(), "Tensor shape mismatch")

    for i in range(t1.num_elements()):
        comptime if mode == "almost":
            assert_almost_equal(
                Float64(t1[i]), Float64(t2[i]), rtol=1e-5, atol=1e-5, msg=msg
            )
        else:
            assert_equal(t1[i], t2[i].cast[dt1](), msg=msg)


def test_unary_op[
    op: OP, t1_shape: TensorShape, attrs: Optional[AttributeVector] = None
](t1: Tensor[dtype], expected: Tensor[dtype]) raises:
    def create_graph() -> Graph:
        var g = Graph()
        var s1 = g.input(t1_shape)

        if attrs:
            var res = g.op(op, s1, attributes=attrs.value())
            g.out(res)
            return g^
        else:
            var res = g.op(op, s1)
            g.out(res)
            return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 1)

    var model = Model[graph](inference_only=True)
    var res = model.inference(t1)[0].copy()

    assert_tensors_equal["almost"](res, expected)


def test_binary_op[
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    attrs: Optional[AttributeVector] = None,
](t1: Tensor[dtype], t2: Tensor[dtype], expected: Tensor[dtype]) raises:
    def create_graph() -> Graph:
        var g = Graph()
        var s1 = g.input(t1_shape)
        var s2 = g.input(t2_shape)

        if attrs:
            var res = g.op(op, s1, s2, attributes=attrs.value())
            g.out(res)
            return g^
        else:
            var res = g.op(op, s1, s2)
            g.out(res)
            return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 1)

    var model = Model[graph](inference_only=True)
    var res = model.inference(t1, t2)[0].copy()

    assert_tensors_equal["almost"](res, expected)


def test_ternary_op[
    op: OP, t1_shape: TensorShape, t2_shape: TensorShape, t3_shape: TensorShape
](
    t1: Tensor[dtype],
    t2: Tensor[dtype],
    t3: Tensor[dtype],
    expected: Tensor[dtype],
) raises:
    def create_graph() -> Graph:
        var g = Graph()
        var s1 = g.input(t1_shape)
        var s2 = g.input(t2_shape)
        var s3 = g.input(t3_shape)

        var res = g.op(op, s1, s2, s3)
        g.out(res)

        return g^

    comptime graph = create_graph()
    assert_equal(comptime (len(graph.nodes)), 1)

    var model = Model[graph](inference_only=True)
    var res = model.inference(t1, t2, t3)[0].copy()

    assert_tensors_equal["almost"](res, expected)


def test_unary_op_backward[
    op: OP,
    t1_shape: TensorShape,
    ug_shape: TensorShape,
    attrs: AttributeVector = AttributeVector(),
](t1: Tensor[dtype], ug: Tensor[dtype], grad_1_expected: Tensor[dtype],) raises:
    var grad_1 = Tensor[dtype](t1_shape)
    backward_op[0, op, ug_shape, t1_shape, attrs](ug, t1, grad_1)
    assert_tensors_equal["almost"](grad_1, grad_1_expected)


def test_binary_op_backward[
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    ug_shape: TensorShape,
    attrs: AttributeVector = AttributeVector(),
](
    t1: Tensor[dtype],
    t2: Tensor[dtype],
    ug: Tensor[dtype],
    grad_1_expected: Tensor[dtype],
    grad_2_expected: Tensor[dtype],
) raises:
    var grad_1 = Tensor[dtype](t1_shape)
    backward_op[0, op, ug_shape, t1_shape, t2_shape, attrs](ug, t1, t2, grad_1)
    assert_tensors_equal["almost"](grad_1, grad_1_expected)

    var grad_2 = Tensor[dtype](t2_shape)
    backward_op[1, op, ug_shape, t1_shape, t2_shape, attrs](ug, t1, t2, grad_2)
    assert_tensors_equal["almost"](grad_2, grad_2_expected)


def test_ternary_op_backward[
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    t3_shape: TensorShape,
    ug_shape: TensorShape,
    attrs: AttributeVector = AttributeVector(),
](
    t1: Tensor[dtype],
    t2: Tensor[dtype],
    t3: Tensor[dtype],
    ug: Tensor[dtype],
    grad_1_expected: Tensor[dtype],
    grad_2_expected: Tensor[dtype],
    grad_3_expected: Tensor[dtype],
) raises:
    var grad_1 = Tensor[dtype](t1_shape)
    backward_op[0, op, ug_shape, t1_shape, t2_shape, t3_shape, attrs](
        ug, t1, t2, t3, grad_1
    )
    assert_tensors_equal["almost"](grad_1, grad_1_expected)

    var grad_2 = Tensor[dtype](t2_shape)
    backward_op[1, op, ug_shape, t1_shape, t2_shape, t3_shape, attrs](
        ug, t1, t2, t3, grad_2
    )
    assert_tensors_equal["almost"](grad_2, grad_2_expected)

    var grad_3 = Tensor[dtype](t3_shape)
    backward_op[2, op, ug_shape, t1_shape, t2_shape, t3_shape, attrs](
        ug, t1, t2, t3, grad_3
    )
    assert_tensors_equal["almost"](grad_3, grad_3_expected)


def create_graph_concat(
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    t3_shape: TensorShape,
    dim: Int,
) -> Graph:
    var g = Graph()
    var t1 = g.input(t1_shape, trainable=True)
    var t2 = g.input(t2_shape, trainable=True)
    var t3 = g.input(t3_shape, trainable=True)
    var res = g.concat(t1, t2, t3, dim=dim)
    g.out(res)
    g.loss(res)
    return g^


def create_graph_split(
    t_shape: TensorShape, sections: List[Int], dim: Int
) -> Graph:
    var g = Graph()
    var t = g.input(t_shape, trainable=True)
    var results = g.split(t, sections=sections, dim=dim)
    for i in range(len(sections)):
        g.out(results[i])
    g.loss(results[0])
    return g^
