from std.algorithm.functional import vectorize
from std.ffi import c_double, c_float, c_int, external_call
from std.math import max
from std.memory import unsafe_memset_zero, unsafe_stack_allocation
from std.sys.defines import get_defined_int
from std.sys.info import simd_width_of
from std.utils.index import IndexList
from max.algorithm import parallelize

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    PARALLEL_GEMM_FLOPS,
    TensorShape,
    accum_dtype,
    dtype,
)
from magma.nn.tensor import MAX_RANK
from magma.utils.tensorutils import (
    broadcast_calculate_strides,
    broadcast_shapes,
    get_real_index,
)


@always_inline
def calculate_block[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    accumulate: Bool = False,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    t1: ImmPointer[Scalar[dt], _],
    t2: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    comptime acc_dt = accum_dtype[dt]()
    var acc = unsafe_stack_allocation[BLOCK_M * BLOCK_N, Scalar[acc_dt]]()
    unsafe_memset_zero(acc, BLOCK_M * BLOCK_N)

    for k in range(K):
        comptime for m in range(BLOCK_M):

            def inner_n[
                w: Int
            ](n: Int) {imm acc, imm t1, imm t2, imm bm, imm bn, imm k}:
                acc.unsafe_store(
                    m * BLOCK_N + n,
                    SIMD[acc_dt, w](
                        t1[unsafe_offset=(bm + m) * K + k].cast[acc_dt]()
                    ).fma(
                        t2.unsafe_load[width=w](k * N + (bn + n)).cast[
                            acc_dt
                        ](),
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
                    + acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )
            else:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )

        vectorize[nelts](BLOCK_N, vec_store)


@always_inline
def calculate_block_t1[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    accumulate: Bool = False,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Compute a tile of `A(K, M)^T @ B(K, N)` without transposing `A`."""
    comptime acc_dt = accum_dtype[dt]()
    var acc = unsafe_stack_allocation[BLOCK_M * BLOCK_N, Scalar[acc_dt]]()
    unsafe_memset_zero(acc, BLOCK_M * BLOCK_N)

    for k in range(K):
        comptime for m in range(BLOCK_M):

            def inner_n[
                w: Int
            ](n: Int) {imm acc, imm A, imm B, imm bm, imm bn, imm k}:
                acc.unsafe_store(
                    m * BLOCK_N + n,
                    SIMD[acc_dt, w](
                        A[unsafe_offset=k * M + (bm + m)].cast[acc_dt]()
                    ).fma(
                        B.unsafe_load[width=w](k * N + (bn + n)).cast[acc_dt](),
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
                    + acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )
            else:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )

        vectorize[nelts](BLOCK_N, vec_store)


@always_inline
def _accum_panel_t2[
    M: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    K_STEP: Int,
    nelts: Int,
    dt: DType,
    acc_dt: DType,
](
    acc: MutPointer[Scalar[acc_dt], _],
    b_panel: MutPointer[Scalar[acc_dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
    bk: Int,
):
    for n in range(BLOCK_N):
        var b_row = B.unsafe_offset((bn + n) * K + bk)
        for kk in range(K_STEP):
            b_panel.unsafe_store(
                kk * BLOCK_N + n, b_row[unsafe_offset=kk].cast[acc_dt]()
            )

    for kk in range(K_STEP):
        comptime for m in range(BLOCK_M):

            def inner_n[
                w: Int
            ](n: Int) {imm acc, imm A, imm b_panel, imm bm, imm bk, imm kk}:
                acc.unsafe_store(
                    m * BLOCK_N + n,
                    SIMD[acc_dt, w](
                        A[unsafe_offset=(bm + m) * K + (bk + kk)].cast[acc_dt]()
                    ).fma(
                        b_panel.unsafe_load[width=w](kk * BLOCK_N + n),
                        acc.unsafe_load[width=w](m * BLOCK_N + n),
                    ),
                )

            vectorize[nelts](BLOCK_N, inner_n)


@always_inline
def calculate_block_t2[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    accumulate: Bool = False,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Compute a tile of `A(M, K) @ B(N, K)^T` with stack-packed `B`."""
    comptime acc_dt = accum_dtype[dt]()
    comptime BLOCK_K = 32
    comptime K_REM = K % BLOCK_K
    var acc = unsafe_stack_allocation[BLOCK_M * BLOCK_N, Scalar[acc_dt]]()
    unsafe_memset_zero(acc, BLOCK_M * BLOCK_N)
    var b_panel = unsafe_stack_allocation[BLOCK_K * BLOCK_N, Scalar[acc_dt]]()

    for bk_outer in range(0, K // BLOCK_K):
        _accum_panel_t2[M, K, BLOCK_M, BLOCK_N, BLOCK_K, nelts, dt, acc_dt](
            acc, b_panel, A, B, bm, bn, bk_outer * BLOCK_K
        )

    comptime if K_REM > 0:
        _accum_panel_t2[M, K, BLOCK_M, BLOCK_N, K_REM, nelts, dt, acc_dt](
            acc, b_panel, A, B, bm, bn, K - K_REM
        )

    for m in range(BLOCK_M):

        def vec_store[w: Int](n: Int) {imm res, imm acc, imm bm, imm bn, imm m}:
            comptime if accumulate:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    res.unsafe_load[width=w]((bm + m) * N + (bn + n))
                    + acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )
            else:
                res.unsafe_store(
                    (bm + m) * N + (bn + n),
                    acc.unsafe_load[width=w](m * BLOCK_N + n).cast[dt](),
                )

        vectorize[nelts](BLOCK_N, vec_store)


comptime BLAS_GEMM_FLOPS = 1_000_000
comptime USE_MAGMA_BLAS = get_defined_int["MAGMA_BLAS", 0]() != 0


@always_inline
def _cblas_gemm[
    M: Int,
    N: Int,
    K: Int,
    trans_a: Bool,
    trans_b: Bool,
    accumulate: Bool,
    dt: DType,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
):
    """Dispatch `float32`/`float64` row-major GEMM to CBLAS."""
    comptime layout: c_int = 101  # CblasRowMajor
    comptime ta: c_int = 112 if trans_a else 111
    comptime tb: c_int = 112 if trans_b else 111
    comptime lda: c_int = c_int(M) if trans_a else c_int(K)
    comptime ldb: c_int = c_int(K) if trans_b else c_int(N)
    comptime ldc: c_int = c_int(N)

    comptime if dt == DType.float32:
        comptime beta = c_float(1.0) if accumulate else c_float(0.0)
        external_call["cblas_sgemm", NoneType](
            layout,
            ta,
            tb,
            c_int(M),
            c_int(N),
            c_int(K),
            c_float(1.0),
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
        )
    elif dt == DType.float64:
        comptime beta = c_double(1.0) if accumulate else c_double(0.0)
        external_call["cblas_dgemm", NoneType](
            layout,
            ta,
            tb,
            c_int(M),
            c_int(N),
            c_int(K),
            c_double(1.0),
            A,
            lda,
            B,
            ldb,
            beta,
            C,
            ldc,
        )


@always_inline
def dot_2d[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    t1: ImmPointer[Scalar[dt], _],
    t2: ImmPointer[Scalar[dt], _],
):
    comptime if (
        USE_MAGMA_BLAS
        and parallel
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, False, False, accumulate, dt](res, t1, t2)
        return

    comptime nelts = simd_width_of[dt]()
    comptime BLOCK_N = 8 * 2
    comptime BLOCK_M = 6

    comptime BLOCK_N_REMAINDER = N % BLOCK_N
    comptime BLOCK_M_REMAINDER = M % BLOCK_M

    comptime if M // BLOCK_M > 0:

        def bm_par(m_outer: Int) {imm res, imm t1, imm t2}:
            var bm = m_outer * BLOCK_M

            for n_outer in range(0, N // BLOCK_N):
                var bn = n_outer * BLOCK_N
                calculate_block[
                    M, N, K, BLOCK_M, BLOCK_N, nelts, accumulate, dt
                ](res, t1, t2, bm, bn)

            comptime if BLOCK_N_REMAINDER > 0:
                var bn = N - BLOCK_N_REMAINDER
                calculate_block[
                    M, N, K, BLOCK_M, BLOCK_N_REMAINDER, nelts, accumulate, dt
                ](res, t1, t2, bm, bn)

        comptime if (
            parallel
            and M * N * K >= PARALLEL_GEMM_FLOPS
            and (M // BLOCK_M) >= 2
        ):
            parallelize(bm_par, M // BLOCK_M)
        else:
            for m_outer in range(0, M // BLOCK_M):
                bm_par(m_outer)

    comptime if BLOCK_M_REMAINDER > 0:
        var bm = M - BLOCK_M_REMAINDER

        for n_outer in range(0, N // BLOCK_N):
            var bn = n_outer * BLOCK_N
            calculate_block[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N, nelts, accumulate, dt
            ](res, t1, t2, bm, bn)

        comptime if BLOCK_N_REMAINDER > 0:
            var bn = N - BLOCK_N_REMAINDER
            calculate_block[
                M,
                N,
                K,
                BLOCK_M_REMAINDER,
                BLOCK_N_REMAINDER,
                nelts,
                accumulate,
                dt,
            ](res, t1, t2, bm, bn)


@always_inline
def dot_2d_transpose_t2[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
    dt: DType = dtype,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
):
    """Compute C = A @ B^T where A is (M, K), B is (N, K), and C is (M, N)."""
    comptime if (
        USE_MAGMA_BLAS
        and parallel
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, False, True, accumulate, dt](C, A, B)
        return

    comptime nelts = simd_width_of[dt]()
    comptime BLOCK_N = 8 * 2
    comptime BLOCK_M = 6
    comptime BLOCK_N_REMAINDER = N % BLOCK_N
    comptime BLOCK_M_REMAINDER = M % BLOCK_M

    comptime if M // BLOCK_M > 0:

        def bm_par(m_outer: Int) {imm C, imm A, imm B}:
            var bm = m_outer * BLOCK_M
            for n_outer in range(0, N // BLOCK_N):
                calculate_block_t2[
                    M, N, K, BLOCK_M, BLOCK_N, nelts, accumulate, dt
                ](C, A, B, bm, n_outer * BLOCK_N)
            comptime if BLOCK_N_REMAINDER > 0:
                calculate_block_t2[
                    M, N, K, BLOCK_M, BLOCK_N_REMAINDER, nelts, accumulate, dt
                ](C, A, B, bm, N - BLOCK_N_REMAINDER)

        comptime if (
            parallel
            and M * N * K >= PARALLEL_GEMM_FLOPS
            and (M // BLOCK_M) >= 2
        ):
            parallelize(bm_par, M // BLOCK_M)
        else:
            for m_outer in range(0, M // BLOCK_M):
                bm_par(m_outer)

    comptime if BLOCK_M_REMAINDER > 0:
        var bm = M - BLOCK_M_REMAINDER
        for n_outer in range(0, N // BLOCK_N):
            calculate_block_t2[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N, nelts, accumulate, dt
            ](C, A, B, bm, n_outer * BLOCK_N)
        comptime if BLOCK_N_REMAINDER > 0:
            calculate_block_t2[
                M,
                N,
                K,
                BLOCK_M_REMAINDER,
                BLOCK_N_REMAINDER,
                nelts,
                accumulate,
                dt,
            ](C, A, B, bm, N - BLOCK_N_REMAINDER)


@always_inline
def dot_2d_transpose_t1[
    M: Int,
    N: Int,
    K: Int,
    accumulate: Bool = False,
    parallel: Bool = True,
    dt: DType = dtype,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
):
    """Compute C = A^T @ B where A is (K, M), B is (K, N), and C is (M, N)."""
    comptime if (
        USE_MAGMA_BLAS
        and parallel
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, True, False, accumulate, dt](C, A, B)
        return

    comptime nelts = simd_width_of[dt]()
    comptime BLOCK_N = 8 * 2
    comptime BLOCK_M = 6
    comptime BLOCK_N_REMAINDER = N % BLOCK_N
    comptime BLOCK_M_REMAINDER = M % BLOCK_M

    comptime if M // BLOCK_M > 0:

        def bm_par(m_outer: Int) {imm C, imm A, imm B}:
            var bm = m_outer * BLOCK_M
            for n_outer in range(0, N // BLOCK_N):
                calculate_block_t1[
                    M, N, K, BLOCK_M, BLOCK_N, nelts, accumulate, dt
                ](C, A, B, bm, n_outer * BLOCK_N)
            comptime if BLOCK_N_REMAINDER > 0:
                calculate_block_t1[
                    M, N, K, BLOCK_M, BLOCK_N_REMAINDER, nelts, accumulate, dt
                ](C, A, B, bm, N - BLOCK_N_REMAINDER)

        comptime if (
            parallel
            and M * N * K >= PARALLEL_GEMM_FLOPS
            and (M // BLOCK_M) >= 2
        ):
            parallelize(bm_par, M // BLOCK_M)
        else:
            for m_outer in range(0, M // BLOCK_M):
                bm_par(m_outer)

    comptime if BLOCK_M_REMAINDER > 0:
        var bm = M - BLOCK_M_REMAINDER
        for n_outer in range(0, N // BLOCK_N):
            calculate_block_t1[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N, nelts, accumulate, dt
            ](C, A, B, bm, n_outer * BLOCK_N)
        comptime if BLOCK_N_REMAINDER > 0:
            calculate_block_t1[
                M,
                N,
                K,
                BLOCK_M_REMAINDER,
                BLOCK_N_REMAINDER,
                nelts,
                accumulate,
                dt,
            ](C, A, B, bm, N - BLOCK_N_REMAINDER)


@always_inline
def dot[
    dt: DType,
    //,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    accumulate: Bool = False,
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
    dot[t1_shape, t2_shape, accumulate, dt](res.data(), t1.data(), t2.data())


@always_inline
def dot[
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    accumulate: Bool = False,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    t1: ImmPointer[Scalar[dt], _],
    t2: ImmPointer[Scalar[dt], _],
):
    dot_2d[
        t1_shape[0],
        t2_shape[1],
        t1_shape[1],
        accumulate=accumulate,
        parallel=True,
        dt=dt,
    ](res, t1, t2)


def dot_transpose_t2[
    A_shape: TensorShape,
    B_shape: TensorShape,
    accumulate: Bool = False,
    dt: DType = dtype,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
):
    dot_2d_transpose_t2[
        A_shape[0],
        B_shape[0],
        A_shape[1],
        accumulate=accumulate,
        parallel=True,
        dt=dt,
    ](C, A, B)


def dot_transpose_t2[
    dt: DType,
    //,
    A_shape: TensorShape,
    B_shape: TensorShape,
    accumulate: Bool = False,
](C: MutTensorView[dt, _], A: ImmTensorView[dt, _], B: ImmTensorView[dt, _]):
    dot_transpose_t2[A_shape, B_shape, accumulate, dt](
        C.data(), A.data(), B.data()
    )


def dot_transpose_t1[
    dt: DType,
    //,
    A_shape: TensorShape,
    B_shape: TensorShape,
    accumulate: Bool = False,
](C: MutTensorView[dt, _], A: ImmTensorView[dt, _], B: ImmTensorView[dt, _]):
    dot_2d_transpose_t1[
        A_shape[1],
        B_shape[1],
        A_shape[0],
        accumulate=accumulate,
        parallel=True,
        dt=dt,
    ](C.data(), A.data(), B.data())


@always_inline
def batch_prefix(shape: TensorShape) -> TensorShape:
    """Return the leading batch dimensions of shape (rank 0 if rank <= 2)."""
    var b_rank = max(0, shape.rank() - 2)
    if b_rank == 0:
        return TensorShape()
    var dims = IndexList[MAX_RANK](-1)
    for i in range(b_rank):
        dims[i] = shape[i]
    return TensorShape(rank=b_rank, shape=dims)


@always_inline
def matmul_result_shape(
    t1_shape: TensorShape, t2_shape: TensorShape
) -> TensorShape:
    """Compute output shape for 2D or N-D batched matmul with broadcast."""
    if t1_shape.rank() == 2 and t2_shape.rank() == 2:
        return TensorShape(t1_shape[0], t2_shape[1])
    var b_out = broadcast_shapes(batch_prefix(t1_shape), batch_prefix(t2_shape))
    var res_rank = b_out.rank() + 2
    var dims = IndexList[MAX_RANK](-1)
    for i in range(b_out.rank()):
        dims[i] = b_out[i]
    dims[b_out.rank()] = t1_shape[t1_shape.rank() - 2]
    dims[b_out.rank() + 1] = t2_shape[t2_shape.rank() - 1]
    return TensorShape(rank=res_rank, shape=dims)


@always_inline
def _batch_index[
    b_rank: Int,
    b_shape: TensorShape,
    b_out: TensorShape,
    strides: IndexList[b_rank],
](b: Int) -> Int:
    comptime if b_shape.rank() == 0:
        return 0
    elif b_shape == b_out:
        return b
    else:
        return get_real_index[b_rank, strides, b_out](b)


@always_inline
def batched_dot[
    dt: DType, //, t1_shape: TensorShape, t2_shape: TensorShape
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
    """Compute 2D or N-D batched matrix multiplication with batch broadcast."""
    comptime if t2_shape.rank() == 2:
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime M_total = t1_shape.num_elements() // K
        comptime N = t2_shape[1]
        dot_2d[M_total, N, K, accumulate=False, parallel=True, dt=dt](
            res.data(), t1.data(), t2.data()
        )
    else:
        comptime b1 = batch_prefix(t1_shape)
        comptime b2 = batch_prefix(t2_shape)
        comptime b_out = broadcast_shapes(b1, b2)
        comptime b_rank = b_out.rank()
        comptime total_batches = b_out.num_elements()
        comptime M = t1_shape[t1_shape.rank() - 2]
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime N = t2_shape[t2_shape.rank() - 1]
        comptime s1 = broadcast_calculate_strides[b_rank, b1, b_out]()
        comptime s2 = broadcast_calculate_strides[b_rank, b2, b_out]()

        var res_ptr = res.data()
        var t1_ptr = t1.data()
        var t2_ptr = t2.data()

        comptime if (
            total_batches > 1
            and total_batches * M * N * K >= PARALLEL_GEMM_FLOPS
        ):

            def batch_fwd(b: Int) {imm res_ptr, imm t1_ptr, imm t2_ptr}:
                var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                dot_2d[M, N, K, accumulate=False, parallel=False, dt=dt](
                    res_ptr.unsafe_offset(b * M * N),
                    t1_ptr.unsafe_offset(b1_idx * M * K),
                    t2_ptr.unsafe_offset(b2_idx * K * N),
                )

            parallelize(batch_fwd, total_batches)
        else:
            for b in range(total_batches):
                var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                dot_2d[M, N, K, accumulate=False, parallel=True, dt=dt](
                    res_ptr.unsafe_offset(b * M * N),
                    t1_ptr.unsafe_offset(b1_idx * M * K),
                    t2_ptr.unsafe_offset(b2_idx * K * N),
                )


@always_inline
def batched_dot_backward[
    dt: DType,
    //,
    tensor_id: Int,
    ug_shape: TensorShape,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
](
    ug: ImmTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    grad: MutTensorView[dt, _],
):
    """Accumulate backward gradients for 2D or N-D batched matmul."""
    comptime if t2_shape.rank() == 2:
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime M_total = t1_shape.num_elements() // K
        comptime N = t2_shape[1]
        comptime if tensor_id == 0:
            dot_2d_transpose_t2[
                M_total, K, N, accumulate=True, parallel=True, dt=dt
            ](grad.data(), ug.data(), t2.data())
        else:
            dot_2d_transpose_t1[
                K, N, M_total, accumulate=True, parallel=True, dt=dt
            ](grad.data(), t1.data(), ug.data())
    else:
        comptime b_out = batch_prefix(ug_shape)
        comptime b1 = batch_prefix(t1_shape)
        comptime b2 = batch_prefix(t2_shape)
        comptime b_rank = b_out.rank()
        comptime total_batches = b_out.num_elements()
        comptime M = t1_shape[t1_shape.rank() - 2]
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime N = t2_shape[t2_shape.rank() - 1]
        comptime s1 = broadcast_calculate_strides[b_rank, b1, b_out]()
        comptime s2 = broadcast_calculate_strides[b_rank, b2, b_out]()

        var grad_ptr = grad.data()
        var ug_ptr = ug.data()

        comptime if tensor_id == 0:
            var t2_ptr = t2.data()
            # Parallelize batch loop only when destination grad slices are disjoint.
            comptime if (
                b1 == b_out
                and total_batches > 1
                and total_batches * M * K * N >= PARALLEL_GEMM_FLOPS
            ):

                def batch_bw_lhs(
                    b: Int,
                ) {imm grad_ptr, imm ug_ptr, imm t2_ptr}:
                    var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                    dot_2d_transpose_t2[
                        M, K, N, accumulate=True, parallel=False, dt=dt
                    ](
                        grad_ptr.unsafe_offset(b * M * K),
                        ug_ptr.unsafe_offset(b * M * N),
                        t2_ptr.unsafe_offset(b2_idx * K * N),
                    )

                parallelize(batch_bw_lhs, total_batches)
            else:
                for b in range(total_batches):
                    var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                    var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                    dot_2d_transpose_t2[
                        M, K, N, accumulate=True, parallel=True, dt=dt
                    ](
                        grad_ptr.unsafe_offset(b1_idx * M * K),
                        ug_ptr.unsafe_offset(b * M * N),
                        t2_ptr.unsafe_offset(b2_idx * K * N),
                    )
        else:
            var t1_ptr = t1.data()
            comptime if (
                b2 == b_out
                and total_batches > 1
                and total_batches * M * K * N >= PARALLEL_GEMM_FLOPS
            ):

                def batch_bw_rhs(
                    b: Int,
                ) {imm grad_ptr, imm t1_ptr, imm ug_ptr}:
                    var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                    dot_2d_transpose_t1[
                        K, N, M, accumulate=True, parallel=False, dt=dt
                    ](
                        grad_ptr.unsafe_offset(b * K * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        ug_ptr.unsafe_offset(b * M * N),
                    )

                parallelize(batch_bw_rhs, total_batches)
            else:
                for b in range(total_batches):
                    var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                    var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                    dot_2d_transpose_t1[
                        K, N, M, accumulate=True, parallel=True, dt=dt
                    ](
                        grad_ptr.unsafe_offset(b2_idx * K * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        ug_ptr.unsafe_offset(b * M * N),
                    )


@always_inline
def calculate_block_bias[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    t1: ImmPointer[Scalar[dt], _],
    t2: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Compute a `BLOCK_M x BLOCK_N` matmul tile with 1D bias epilogue."""
    comptime acc_dt = accum_dtype[dt]()
    var acc = unsafe_stack_allocation[BLOCK_M * BLOCK_N, Scalar[acc_dt]]()
    unsafe_memset_zero(acc, BLOCK_M * BLOCK_N)

    for k in range(K):
        comptime for m in range(BLOCK_M):

            def inner_n[
                w: Int
            ](n: Int) {imm acc, imm t1, imm t2, imm bm, imm bn, imm k}:
                acc.unsafe_store(
                    m * BLOCK_N + n,
                    SIMD[acc_dt, w](
                        t1[unsafe_offset=(bm + m) * K + k].cast[acc_dt]()
                    ).fma(
                        t2.unsafe_load[width=w](k * N + (bn + n)).cast[
                            acc_dt
                        ](),
                        acc.unsafe_load[width=w](m * BLOCK_N + n),
                    ),
                )

            vectorize[nelts](BLOCK_N, inner_n)

    for m in range(BLOCK_M):

        def vec_store[
            w: Int
        ](n: Int) {imm res, imm acc, imm bias, imm bm, imm bn, imm m}:
            var sum_v = (
                acc.unsafe_load[width=w](m * BLOCK_N + n)
                + bias.unsafe_load[width=w](bn + n).cast[acc_dt]()
            )
            res.unsafe_store((bm + m) * N + (bn + n), sum_v.cast[dt]())

        vectorize[nelts](BLOCK_N, vec_store)


@always_inline
def dot_2d_bias[
    M: Int,
    N: Int,
    K: Int,
    parallel: Bool = True,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    t1: ImmPointer[Scalar[dt], _],
    t2: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
):
    """Compute `res = t1 @ t2 + bias` for 2D inputs and 1D bias."""
    comptime nelts = simd_width_of[dt]()
    comptime BLOCK_N = 8 * 2
    comptime BLOCK_M = 6

    comptime BLOCK_N_REMAINDER = N % BLOCK_N
    comptime BLOCK_M_REMAINDER = M % BLOCK_M

    comptime if M // BLOCK_M > 0:

        def bm_par(m_outer: Int) {imm res, imm t1, imm t2, imm bias}:
            var bm = m_outer * BLOCK_M

            for n_outer in range(0, N // BLOCK_N):
                var bn = n_outer * BLOCK_N
                calculate_block_bias[M, N, K, BLOCK_M, BLOCK_N, nelts, dt](
                    res, t1, t2, bias, bm, bn
                )

            comptime if BLOCK_N_REMAINDER > 0:
                var bn = N - BLOCK_N_REMAINDER
                calculate_block_bias[
                    M, N, K, BLOCK_M, BLOCK_N_REMAINDER, nelts, dt
                ](res, t1, t2, bias, bm, bn)

        comptime if (
            parallel
            and M * N * K >= PARALLEL_GEMM_FLOPS
            and (M // BLOCK_M) >= 2
        ):
            parallelize(bm_par, M // BLOCK_M)
        else:
            for m_outer in range(0, M // BLOCK_M):
                bm_par(m_outer)

    comptime if BLOCK_M_REMAINDER > 0:
        var bm = M - BLOCK_M_REMAINDER

        for n_outer in range(0, N // BLOCK_N):
            var bn = n_outer * BLOCK_N
            calculate_block_bias[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N, nelts, dt
            ](res, t1, t2, bias, bm, bn)

        comptime if BLOCK_N_REMAINDER > 0:
            var bn = N - BLOCK_N_REMAINDER
            calculate_block_bias[
                M, N, K, BLOCK_M_REMAINDER, BLOCK_N_REMAINDER, nelts, dt
            ](res, t1, t2, bias, bm, bn)


@always_inline
def batched_dot_bias[
    dt: DType, //, t1_shape: TensorShape, t2_shape: TensorShape
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    bias: ImmTensorView[dt, _],
):
    """Compute 2D or batched `t1 @ t2 + bias` with fused bias epilogue."""
    comptime if t2_shape.rank() == 2:
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime M_total = t1_shape.num_elements() // K
        comptime N = t2_shape[1]
        dot_2d_bias[M_total, N, K, parallel=True, dt=dt](
            res.data(), t1.data(), t2.data(), bias.data()
        )
    else:
        comptime b1 = batch_prefix(t1_shape)
        comptime b2 = batch_prefix(t2_shape)
        comptime b_out = broadcast_shapes(b1, b2)
        comptime b_rank = b_out.rank()
        comptime total_batches = b_out.num_elements()
        comptime M = t1_shape[t1_shape.rank() - 2]
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime N = t2_shape[t2_shape.rank() - 1]
        comptime s1 = broadcast_calculate_strides[b_rank, b1, b_out]()
        comptime s2 = broadcast_calculate_strides[b_rank, b2, b_out]()

        var res_ptr = res.data()
        var t1_ptr = t1.data()
        var t2_ptr = t2.data()
        var bias_ptr = bias.data()

        comptime if (
            total_batches > 1
            and total_batches * M * N * K >= PARALLEL_GEMM_FLOPS
        ):

            def batch_fwd(
                b: Int,
            ) {imm res_ptr, imm t1_ptr, imm t2_ptr, imm bias_ptr}:
                var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                dot_2d_bias[M, N, K, parallel=False, dt=dt](
                    res_ptr.unsafe_offset(b * M * N),
                    t1_ptr.unsafe_offset(b1_idx * M * K),
                    t2_ptr.unsafe_offset(b2_idx * K * N),
                    bias_ptr,
                )

            parallelize(batch_fwd, total_batches)
        else:
            for b in range(total_batches):
                var b1_idx = _batch_index[b_rank, b1, b_out, s1](b)
                var b2_idx = _batch_index[b_rank, b2, b_out, s2](b)
                dot_2d_bias[M, N, K, parallel=True, dt=dt](
                    res_ptr.unsafe_offset(b * M * N),
                    t1_ptr.unsafe_offset(b1_idx * M * K),
                    t2_ptr.unsafe_offset(b2_idx * K * N),
                    bias_ptr,
                )
