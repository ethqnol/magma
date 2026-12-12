from std.algorithm.functional import vectorize
from std.memory import unsafe_memset_zero, unsafe_stack_allocation
from std.sys.info import simd_width_of
from max.algorithm import parallelize

from magma import Tensor, TensorShape, dtype
from magma.utils.tensorutils import transpose_2D


@always_inline
def calculate_block[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    accumulate: Bool = False,
](
    res: MutPointer[Scalar[dtype], _],
    t1: ImmPointer[Scalar[dtype], _],
    t2: ImmPointer[Scalar[dtype], _],
    bm: Int,
    bn: Int,
):
    var acc = unsafe_stack_allocation[BLOCK_M * BLOCK_N, Scalar[dtype]]()
    unsafe_memset_zero(acc, BLOCK_M * BLOCK_N)

    for k in range(K):
        comptime for m in range(BLOCK_M):

            def inner_n[
                w: Int
            ](n: Int) {imm acc, imm t1, imm t2, imm bm, imm bn, imm k}:
                acc.unsafe_store(
                    m * BLOCK_N + n,
                    SIMD[dtype, w](t1[unsafe_offset=(bm + m) * K + k]).fma(
                        t2.unsafe_load[width=w](k * N + (bn + n)),
                        acc.unsafe_load[width=w](m * BLOCK_N + n),
                    ),
                )

            vectorize[nelts](BLOCK_N, inner_n)

    for m in range(BLOCK_M):

        def vec_store[w: Int](n: Int) {imm res, imm acc, imm bm, imm bn, imm m}:
            comptime if accumulate:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    res.unsafe_load[width=w]((bm + m) * N + (bn + n))
                    + acc.unsafe_load[width=w](m * BLOCK_N + n),
                )
            else:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    acc.unsafe_load[width=w](m * BLOCK_N + n),
                )

        vectorize[nelts](BLOCK_N, vec_store)


@always_inline
def dot[
    t1_shape: TensorShape, t2_shape: TensorShape, accumulate: Bool = False
](mut res: Tensor[dtype], t1: Tensor[dtype], t2: Tensor[dtype]):
    dot[t1_shape, t2_shape, accumulate](res.data(), t1.data(), t2.data())


@always_inline
def dot[
    t1_shape: TensorShape, t2_shape: TensorShape, accumulate: Bool = False
](
    res: MutPointer[Scalar[dtype], _],
    t1: ImmPointer[Scalar[dtype], _],
    t2: ImmPointer[Scalar[dtype], _],
):
    comptime M = t1_shape[0]
    comptime K = t1_shape[1]
    comptime N = t2_shape[1]

    comptime nelts = simd_width_of[dtype]()
    comptime BLOCK_N = 8 * 2
    comptime BLOCK_M = 6

    comptime BLOCK_N_REMAINDER = N % BLOCK_N
    comptime BLOCK_M_REMAINDER = M % BLOCK_M

    comptime if M // BLOCK_M > 0:

        def bm_par(m_outer: Int) {imm res, imm t1, imm t2}:
            var bm = m_outer * BLOCK_M

            for n_outer in range(0, N // BLOCK_N):
                var bn = n_outer * BLOCK_N
                calculate_block[M, N, K, BLOCK_M, BLOCK_N, nelts, accumulate](
                    res, t1, t2, bm, bn
                )

            comptime if BLOCK_N_REMAINDER > 0:
                var bn = N - BLOCK_N_REMAINDER
                calculate_block[
                    M, N, K, BLOCK_M, BLOCK_N_REMAINDER, nelts, accumulate
                ](res, t1, t2, bm, bn)

        parallelize(bm_par, M // BLOCK_M, M // BLOCK_M)

    comptime if BLOCK_M_REMAINDER > 0:
        var bm = M - BLOCK_M_REMAINDER

        for n_outer in range(0, N // BLOCK_N):
            var bn = n_outer * BLOCK_N
            calculate_block[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N, nelts, accumulate
            ](res, t1, t2, bm, bn)

        comptime if BLOCK_N_REMAINDER > 0:
            var bn = N - BLOCK_N_REMAINDER
            calculate_block[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N_REMAINDER, nelts, accumulate
            ](res, t1, t2, bm, bn)


def dot_transpose_t2[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
):
    var b_t = transpose_2D[B_shape](B)
    dot[A_shape, TensorShape(B_shape[1], B_shape[0]), accumulate](
        C, A, b_t.unsafe_ptr()
    )


def dot_transpose_t2[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    var b_t = transpose_2D[B_shape](B)
    dot[A_shape, TensorShape(B_shape[1], B_shape[0]), accumulate](C, A, b_t)


def dot_transpose_t1[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    var a_t = transpose_2D[A_shape](A)
    dot[TensorShape(A_shape[1], A_shape[0]), B_shape, accumulate](C, a_t, B)
