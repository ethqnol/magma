from std.testing import TestSuite, assert_equal

from magma import dtype
from magma.autograd import Symbol
from magma.nn import Tensor, TensorShape
from magma.utils.collection import Collection
from magma.utils.tensorutils import fill

from tests import assert_tensors_equal


def test_append_tensors() raises:
    comptime t1_shape = TensorShape(1, 10)
    comptime t2_shape = TensorShape(2, 20)
    var s1 = Symbol(0, dtype, t1_shape, True)
    var s2 = Symbol(1, dtype, t2_shape, True)

    var c = Collection(capacity=2)
    assert_equal(c.capacity, 2)
    assert_equal(c.size, 0)

    c.append(Tensor[dtype](s1.shape), s1)
    assert_equal(c.size, 1)

    c.append(Tensor[dtype](s2.shape), s2)
    assert_equal(c.size, 2)


def test_get_tensor_reference() raises:
    comptime t1_shape = TensorShape(1, 10)
    comptime t2_shape = TensorShape(2, 20)
    var s1 = Symbol(0, dtype, t1_shape, True)
    var s2 = Symbol(1, dtype, t2_shape, True)

    var t1 = Tensor[dtype](s1.shape)
    var t2 = Tensor[dtype](s2.shape)
    fill(t1, 1)
    fill(t2, 2)

    var c = Collection(capacity=2)
    c.append(t1^, s1)
    c.append(t2^, s2)

    var t1_expected = Tensor[dtype](s1.shape)
    var t2_expected = Tensor[dtype](s2.shape)
    fill(t1_expected, 1)
    fill(t2_expected, 2)

    assert_tensors_equal(c[s1], t1_expected)
    assert_tensors_equal(c[s2], t2_expected)


def test_resize_collection() raises:
    comptime t1_shape = TensorShape(1, 10)
    comptime t2_shape = TensorShape(2, 20)
    comptime t3_shape = TensorShape(3, 30)
    var s1 = Symbol(0, dtype, t1_shape, True)
    var s2 = Symbol(1, dtype, t2_shape, True)
    var s3 = Symbol(2, dtype, t3_shape, True)

    var t1 = Tensor[dtype](s1.shape)
    var t2 = Tensor[dtype](s2.shape)
    var t3 = Tensor[dtype](s3.shape)
    fill(t1, 1)
    fill(t2, 2)
    fill(t3, 3)

    var c = Collection(capacity=1)
    assert_equal(c.size, 0)
    assert_equal(c.capacity, 1)

    c.append(t1^, s1)
    assert_equal(c.size, 1)
    assert_equal(c.capacity, 1)

    c.append(t2^, s2)
    assert_equal(c.size, 2)
    assert_equal(c.capacity, 2)

    c.append(t3^, s3)
    assert_equal(c.size, 3)
    assert_equal(c.capacity, 4)

    var t1_expected = Tensor[dtype](s1.shape)
    var t2_expected = Tensor[dtype](s2.shape)
    var t3_expected = Tensor[dtype](s3.shape)
    fill(t1_expected, 1)
    fill(t2_expected, 2)
    fill(t3_expected, 3)

    assert_tensors_equal(c[s1], t1_expected)
    assert_tensors_equal(c[s2], t2_expected)
    assert_tensors_equal(c[s3], t3_expected)


def test_set_zero() raises:
    comptime t1_shape = TensorShape(1, 10)
    comptime t2_shape = TensorShape(2, 20)
    var s1 = Symbol(0, dtype, t1_shape, True)
    var s2 = Symbol(1, dtype, t2_shape, True)
    var t1 = Tensor[dtype](s1.shape)
    var t2 = Tensor[dtype](s2.shape)
    fill(t1, 1)
    fill(t2, 2)

    var c = Collection(capacity=2)
    c.append(t1^, s1)
    c.append(t2^, s2)

    var t1_expected = Tensor[dtype](s1.shape)
    var t2_expected = Tensor[dtype](s2.shape)
    fill(t1_expected, 1)
    fill(t2_expected, 2)
    assert_tensors_equal(c[s1], t1_expected)
    assert_tensors_equal(c[s2], t2_expected)

    c.set_zero()

    assert_tensors_equal(c[s1], Tensor[dtype](t1_shape))
    assert_tensors_equal(c[s2], Tensor[dtype](t2_shape))


def test_operate_on_reference() raises:
    comptime res_shape = TensorShape(1, 10)
    comptime t1_shape = TensorShape(1, 10)
    var sr = Symbol(0, dtype, t1_shape, True)
    var s1 = Symbol(1, dtype, t1_shape, True)
    var res = Tensor[dtype](res_shape)
    var t1 = Tensor[dtype](s1.shape)

    var c = Collection(capacity=2)
    c.append(res^, sr)
    c.append(t1^, s1)

    def some_operation[
        res_shape: TensorShape, t_shape: TensorShape
    ](mut res: Tensor[dtype], t1: Tensor[dtype]):
        for i in range(res.num_elements()):
            res[i] = t1[i]

    for i in range(1, 10):
        some_operation[res_shape, t1_shape](c.mut_ptr(sr)[], c.imm_ptr(s1)[])
        fill(c[s1], Scalar[dtype](i))

        var res_expected = Tensor[dtype](res_shape)
        var t1_expected = Tensor[dtype](t1_shape)
        fill(res_expected, Scalar[dtype](i - 1))
        fill(t1_expected, Scalar[dtype](i))

        assert_tensors_equal(c[sr], res_expected)
        assert_tensors_equal(c[s1], t1_expected)


def test_sparse_lookup_clear_and_copy() raises:
    comptime shape = TensorShape(1, 4)
    var s0 = Symbol(0, dtype, shape, True)
    var s5 = Symbol(5, dtype, shape, True)
    var s42 = Symbol(42, dtype, shape, True)

    var t0 = Tensor[dtype](shape)
    var t5 = Tensor[dtype](shape)
    var t42 = Tensor[dtype](shape)
    fill(t0, 1.0)
    fill(t5, 5.0)
    fill(t42, 42.0)

    var c = Collection(capacity=2)
    c.append(t0^, s0)
    c.append(t5^, s5)
    c.append(t42^, s42)

    assert_equal(c.get_index(0), 0)
    assert_equal(c.get_index(5), 1)
    assert_equal(c.get_index(42), 2)
    assert_equal(c.get_index(1), -1)
    assert_equal(c.get_index(99), -1)

    var exp42 = Tensor[dtype](shape)
    fill(exp42, 42.0)
    assert_tensors_equal(c[s42], exp42)

    # Copy isolation: mutating a copy leaves original untouched.
    var copy_c = c.copy()
    fill(copy_c[s5], 99.0)
    var exp5 = Tensor[dtype](shape)
    fill(exp5, 5.0)
    assert_tensors_equal(c[s5], exp5)

    copy_c.clear()
    assert_equal(len(copy_c), 0)
    assert_equal(copy_c.get_index(5), -1)
    assert_tensors_equal(c[s5], exp5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
