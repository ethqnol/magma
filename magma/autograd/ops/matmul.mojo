from std.algorithm.functional import vectorize
from std.memory import unsafe_memset_zero, unsafe_stack_allocation
from std.sys.info import simd_width_of
from max.algorithm import parallelize

from magma import Tensor, TensorShape, dtype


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
def _transpose_2d_ptr[
    rows: Int, cols: Int, parallel: Bool = True
](src: ImmPointer[Scalar[dtype], _]) -> List[Scalar[dtype]]:
    var res = List[Scalar[dtype]](length=rows * cols, fill=Scalar[dtype](0))
    comptime nelts = simd_width_of[dtype]()
    var res_ptr = res.unsafe_ptr()

    def proc_row(i: Int) {imm res_ptr, imm src}:
        def proc_col[w: Int](j: Int) {imm res_ptr, imm src, imm i}:
            res_ptr.unsafe_offset(j * rows + i).unsafe_strided_store[width=w](
                src.unsafe_load[width=w](i * cols + j), rows
            )

        vectorize[nelts](cols, proc_col)

    comptime if parallel:
        parallelize(proc_row, rows)
    else:
        for i in range(rows):
            proc_row(i)

    return res^


@always_inline
def dot_2d[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
](
    res: MutPointer[Scalar[dtype], _],
    t1: ImmPointer[Scalar[dtype], _],
    t2: ImmPointer[Scalar[dtype], _],
):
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

        comptime if parallel:
            parallelize(bm_par, M // BLOCK_M)
        else:
            for m_outer in range(0, M // BLOCK_M):
                bm_par(m_outer)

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


@always_inline
def dot_2d_transpose_t2[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
):
    """Compute C = A @ B^T where A is (M, K), B is (N, K), and C is (M, N)."""
    var b_t = _transpose_2d_ptr[N, K, parallel](B)
    dot_2d[M, N, K, accumulate, parallel](C, A, b_t.unsafe_ptr())


@always_inline
def dot_2d_transpose_t1[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
):
    """Compute C = A^T @ B where A is (K, M), B is (K, N), and C is (M, N)."""
    var a_t = _transpose_2d_ptr[K, M, parallel](A)
    dot_2d[M, N, K, accumulate, parallel](C, a_t.unsafe_ptr(), B)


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
    dot_2d[
        t1_shape[0],
        t2_shape[1],
        t1_shape[1],
        accumulate=accumulate,
        parallel=True,
    ](res, t1, t2)


def dot_transpose_t2[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](
    C: MutPointer[Scalar[dtype], _],
    A: ImmPointer[Scalar[dtype], _],
    B: ImmPointer[Scalar[dtype], _],
):
    dot_2d_transpose_t2[
        A_shape[0],
        B_shape[0],
        A_shape[1],
        accumulate=accumulate,
        parallel=True,
    ](C, A, B)


def dot_transpose_t2[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    dot_transpose_t2[A_shape, B_shape, accumulate](C.data(), A.data(), B.data())


def dot_transpose_t1[
    A_shape: TensorShape, B_shape: TensorShape, accumulate: Bool = False
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    dot_2d_transpose_t1[
        A_shape[1],
        B_shape[1],
        A_shape[0],
        accumulate=accumulate,
        parallel=True,
    ](C.data(), A.data(), B.data())
