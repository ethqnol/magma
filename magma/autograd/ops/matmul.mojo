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


@always_inline
def calculate_block_t2_bias[
    M: Int,
    N: Int,
    K: Int,
    BLOCK_M: Int,
    BLOCK_N: Int,
    nelts: Int,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Compute a tile of `A(M, K) @ B(N, K)^T + bias` with packed `B`."""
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

        def vec_store[
            w: Int
        ](n: Int) {imm res, imm acc, imm bias, imm bm, imm bn, imm m}:
            var sum_v = (
                acc.unsafe_load[width=w](m * BLOCK_N + n)
                + bias.unsafe_load[width=w](bn + n).cast[acc_dt]()
            )
            res.unsafe_store((bm + m) * N + (bn + n), sum_v.cast[dt]())

        vectorize[nelts](BLOCK_N, vec_store)


comptime BLAS_GEMM_FLOPS = 1_000_000
comptime USE_MAGMA_BLAS = get_defined_int["MAGMA_BLAS", 0]() != 0
comptime GEMM_BLOCK_M = 6
comptime GEMM_BLOCK_K = 64


@always_inline
def _pack_b_panel[
    N: Int,
    K: Int,
    K_STEP: Int,
    trans_b: Bool,
    nelts: Int,
    dt: DType,
    acc_dt: DType,
](
    b_panel: MutPointer[Scalar[acc_dt], _],
    B: ImmPointer[Scalar[dt], _],
    bn: Int,
    bk: Int,
):
    """Pack a `K_STEP x (2 * nelts)` panel of `B` into `acc_dt`."""
    comptime BLOCK_N = 2 * nelts
    comptime if trans_b:
        for n in range(BLOCK_N):
            var b_row = B.unsafe_offset((bn + n) * K + bk)
            for kk in range(K_STEP):
                b_panel.unsafe_store(
                    kk * BLOCK_N + n, b_row[unsafe_offset=kk].cast[acc_dt]()
                )
    else:
        for kk in range(K_STEP):
            var b_off = (bk + kk) * N + bn
            var p_off = kk * BLOCK_N
            var b0 = B.unsafe_load[width=nelts](b_off).cast[acc_dt]()
            var b1 = B.unsafe_load[width=nelts](b_off + nelts).cast[acc_dt]()
            b_panel.unsafe_store(p_off, b0)
            b_panel.unsafe_store(p_off + nelts, b1)


@always_inline
def _microkernel_6x2[
    M: Int,
    K: Int,
    K_STEP: Int,
    trans_a: Bool,
    nelts: Int,
    load_c: Bool,
    dt: DType,
    acc_dt: DType,
](
    c_tile: MutPointer[Scalar[acc_dt], _],
    A: ImmPointer[Scalar[dt], _],
    b_panel: ImmPointer[Scalar[acc_dt], _],
    bm: Int,
    bk: Int,
):
    """Accumulate `6 x (2 * nelts)` tile using 12 SIMD registers."""
    comptime BLOCK_N = 2 * nelts
    var c00 = SIMD[acc_dt, nelts](0.0)
    var c01 = SIMD[acc_dt, nelts](0.0)
    var c10 = SIMD[acc_dt, nelts](0.0)
    var c11 = SIMD[acc_dt, nelts](0.0)
    var c20 = SIMD[acc_dt, nelts](0.0)
    var c21 = SIMD[acc_dt, nelts](0.0)
    var c30 = SIMD[acc_dt, nelts](0.0)
    var c31 = SIMD[acc_dt, nelts](0.0)
    var c40 = SIMD[acc_dt, nelts](0.0)
    var c41 = SIMD[acc_dt, nelts](0.0)
    var c50 = SIMD[acc_dt, nelts](0.0)
    var c51 = SIMD[acc_dt, nelts](0.0)

    comptime if load_c:
        c00 = c_tile.unsafe_load[width=nelts](0 * BLOCK_N)
        c01 = c_tile.unsafe_load[width=nelts](0 * BLOCK_N + nelts)
        c10 = c_tile.unsafe_load[width=nelts](1 * BLOCK_N)
        c11 = c_tile.unsafe_load[width=nelts](1 * BLOCK_N + nelts)
        c20 = c_tile.unsafe_load[width=nelts](2 * BLOCK_N)
        c21 = c_tile.unsafe_load[width=nelts](2 * BLOCK_N + nelts)
        c30 = c_tile.unsafe_load[width=nelts](3 * BLOCK_N)
        c31 = c_tile.unsafe_load[width=nelts](3 * BLOCK_N + nelts)
        c40 = c_tile.unsafe_load[width=nelts](4 * BLOCK_N)
        c41 = c_tile.unsafe_load[width=nelts](4 * BLOCK_N + nelts)
        c50 = c_tile.unsafe_load[width=nelts](5 * BLOCK_N)
        c51 = c_tile.unsafe_load[width=nelts](5 * BLOCK_N + nelts)

    comptime if trans_a:
        for kk in range(K_STEP):
            var p_off = kk * BLOCK_N
            var b0 = b_panel.unsafe_load[width=nelts](p_off)
            var b1 = b_panel.unsafe_load[width=nelts](p_off + nelts)
            var a_base = (bk + kk) * M + bm
            var a0 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 0].cast[acc_dt]()
            )
            var a1 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 1].cast[acc_dt]()
            )
            var a2 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 2].cast[acc_dt]()
            )
            var a3 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 3].cast[acc_dt]()
            )
            var a4 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 4].cast[acc_dt]()
            )
            var a5 = SIMD[acc_dt, nelts](
                A[unsafe_offset=a_base + 5].cast[acc_dt]()
            )
            c00 = a0.fma(b0, c00)
            c01 = a0.fma(b1, c01)
            c10 = a1.fma(b0, c10)
            c11 = a1.fma(b1, c11)
            c20 = a2.fma(b0, c20)
            c21 = a2.fma(b1, c21)
            c30 = a3.fma(b0, c30)
            c31 = a3.fma(b1, c31)
            c40 = a4.fma(b0, c40)
            c41 = a4.fma(b1, c41)
            c50 = a5.fma(b0, c50)
            c51 = a5.fma(b1, c51)
    else:
        var a_p0 = A.unsafe_offset((bm + 0) * K + bk)
        var a_p1 = A.unsafe_offset((bm + 1) * K + bk)
        var a_p2 = A.unsafe_offset((bm + 2) * K + bk)
        var a_p3 = A.unsafe_offset((bm + 3) * K + bk)
        var a_p4 = A.unsafe_offset((bm + 4) * K + bk)
        var a_p5 = A.unsafe_offset((bm + 5) * K + bk)
        for kk in range(K_STEP):
            var p_off = kk * BLOCK_N
            var b0 = b_panel.unsafe_load[width=nelts](p_off)
            var b1 = b_panel.unsafe_load[width=nelts](p_off + nelts)
            var a0 = SIMD[acc_dt, nelts](a_p0[unsafe_offset=kk].cast[acc_dt]())
            var a1 = SIMD[acc_dt, nelts](a_p1[unsafe_offset=kk].cast[acc_dt]())
            var a2 = SIMD[acc_dt, nelts](a_p2[unsafe_offset=kk].cast[acc_dt]())
            var a3 = SIMD[acc_dt, nelts](a_p3[unsafe_offset=kk].cast[acc_dt]())
            var a4 = SIMD[acc_dt, nelts](a_p4[unsafe_offset=kk].cast[acc_dt]())
            var a5 = SIMD[acc_dt, nelts](a_p5[unsafe_offset=kk].cast[acc_dt]())
            c00 = a0.fma(b0, c00)
            c01 = a0.fma(b1, c01)
            c10 = a1.fma(b0, c10)
            c11 = a1.fma(b1, c11)
            c20 = a2.fma(b0, c20)
            c21 = a2.fma(b1, c21)
            c30 = a3.fma(b0, c30)
            c31 = a3.fma(b1, c31)
            c40 = a4.fma(b0, c40)
            c41 = a4.fma(b1, c41)
            c50 = a5.fma(b0, c50)
            c51 = a5.fma(b1, c51)

    c_tile.unsafe_store(0 * BLOCK_N, c00)
    c_tile.unsafe_store(0 * BLOCK_N + nelts, c01)
    c_tile.unsafe_store(1 * BLOCK_N, c10)
    c_tile.unsafe_store(1 * BLOCK_N + nelts, c11)
    c_tile.unsafe_store(2 * BLOCK_N, c20)
    c_tile.unsafe_store(2 * BLOCK_N + nelts, c21)
    c_tile.unsafe_store(3 * BLOCK_N, c30)
    c_tile.unsafe_store(3 * BLOCK_N + nelts, c31)
    c_tile.unsafe_store(4 * BLOCK_N, c40)
    c_tile.unsafe_store(4 * BLOCK_N + nelts, c41)
    c_tile.unsafe_store(5 * BLOCK_N, c50)
    c_tile.unsafe_store(5 * BLOCK_N + nelts, c51)


@always_inline
def _store_tile_6x2[
    N: Int,
    nelts: Int,
    accumulate: Bool,
    has_bias: Bool,
    dt: DType,
    acc_dt: DType,
](
    C: MutPointer[Scalar[dt], _],
    c_tile: ImmPointer[Scalar[acc_dt], _],
    bias: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Store a `6 x (2 * nelts)` accumulator tile into `C`."""
    comptime BLOCK_N = 2 * nelts
    comptime if has_bias:
        var bv0 = bias.unsafe_load[width=nelts](bn).cast[acc_dt]()
        var bv1 = bias.unsafe_load[width=nelts](bn + nelts).cast[acc_dt]()
        comptime for m in range(GEMM_BLOCK_M):
            var c_off = (bm + m) * N + bn
            var t_off = m * BLOCK_N
            C.unsafe_store(
                c_off, (c_tile.unsafe_load[width=nelts](t_off) + bv0).cast[dt]()
            )
            C.unsafe_store(
                c_off + nelts,
                (c_tile.unsafe_load[width=nelts](t_off + nelts) + bv1).cast[
                    dt
                ](),
            )
    elif accumulate:
        comptime for m in range(GEMM_BLOCK_M):
            var c_off = (bm + m) * N + bn
            var t_off = m * BLOCK_N
            var v0 = C.unsafe_load[width=nelts](c_off).cast[
                acc_dt
            ]() + c_tile.unsafe_load[width=nelts](t_off)
            var v1 = C.unsafe_load[width=nelts](c_off + nelts).cast[
                acc_dt
            ]() + c_tile.unsafe_load[width=nelts](t_off + nelts)
            C.unsafe_store(c_off, v0.cast[dt]())
            C.unsafe_store(c_off + nelts, v1.cast[dt]())
    else:
        comptime for m in range(GEMM_BLOCK_M):
            var c_off = (bm + m) * N + bn
            var t_off = m * BLOCK_N
            C.unsafe_store(
                c_off, c_tile.unsafe_load[width=nelts](t_off).cast[dt]()
            )
            C.unsafe_store(
                c_off + nelts,
                c_tile.unsafe_load[width=nelts](t_off + nelts).cast[dt](),
            )


@always_inline
def _gemm_packed_strip[
    M: Int,
    N: Int,
    K: Int,
    S_M_CUR: Int,
    trans_a: Bool,
    trans_b: Bool,
    accumulate: Bool,
    has_bias: Bool,
    nelts: Int,
    dt: DType,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
    bm: Int,
    bn: Int,
):
    """Compute `S_M_CUR` 6-row micro-tiles sharing one packed B-panel."""
    comptime acc_dt = accum_dtype[dt]()
    comptime BLOCK_N = 2 * nelts
    comptime TILE_ELEMS = GEMM_BLOCK_M * BLOCK_N
    comptime K_FULL = K // GEMM_BLOCK_K
    comptime K_REM = K % GEMM_BLOCK_K

    comptime if S_M_CUR == 1 and not trans_b:
        var c00 = SIMD[acc_dt, nelts](0.0)
        var c01 = SIMD[acc_dt, nelts](0.0)
        var c10 = SIMD[acc_dt, nelts](0.0)
        var c11 = SIMD[acc_dt, nelts](0.0)
        var c20 = SIMD[acc_dt, nelts](0.0)
        var c21 = SIMD[acc_dt, nelts](0.0)
        var c30 = SIMD[acc_dt, nelts](0.0)
        var c31 = SIMD[acc_dt, nelts](0.0)
        var c40 = SIMD[acc_dt, nelts](0.0)
        var c41 = SIMD[acc_dt, nelts](0.0)
        var c50 = SIMD[acc_dt, nelts](0.0)
        var c51 = SIMD[acc_dt, nelts](0.0)

        comptime if trans_a:
            for k in range(K):
                var b_off = k * N + bn
                var b0 = B.unsafe_load[width=nelts](b_off).cast[acc_dt]()
                var b1 = B.unsafe_load[width=nelts](b_off + nelts).cast[
                    acc_dt
                ]()
                var a_base = k * M + bm
                var a0 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 0].cast[acc_dt]()
                )
                var a1 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 1].cast[acc_dt]()
                )
                var a2 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 2].cast[acc_dt]()
                )
                var a3 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 3].cast[acc_dt]()
                )
                var a4 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 4].cast[acc_dt]()
                )
                var a5 = SIMD[acc_dt, nelts](
                    A[unsafe_offset=a_base + 5].cast[acc_dt]()
                )
                c00 = a0.fma(b0, c00)
                c01 = a0.fma(b1, c01)
                c10 = a1.fma(b0, c10)
                c11 = a1.fma(b1, c11)
                c20 = a2.fma(b0, c20)
                c21 = a2.fma(b1, c21)
                c30 = a3.fma(b0, c30)
                c31 = a3.fma(b1, c31)
                c40 = a4.fma(b0, c40)
                c41 = a4.fma(b1, c41)
                c50 = a5.fma(b0, c50)
                c51 = a5.fma(b1, c51)
        else:
            var a_p0 = A.unsafe_offset((bm + 0) * K)
            var a_p1 = A.unsafe_offset((bm + 1) * K)
            var a_p2 = A.unsafe_offset((bm + 2) * K)
            var a_p3 = A.unsafe_offset((bm + 3) * K)
            var a_p4 = A.unsafe_offset((bm + 4) * K)
            var a_p5 = A.unsafe_offset((bm + 5) * K)
            for k in range(K):
                var b_off = k * N + bn
                var b0 = B.unsafe_load[width=nelts](b_off).cast[acc_dt]()
                var b1 = B.unsafe_load[width=nelts](b_off + nelts).cast[
                    acc_dt
                ]()
                var a0 = SIMD[acc_dt, nelts](
                    a_p0[unsafe_offset=k].cast[acc_dt]()
                )
                var a1 = SIMD[acc_dt, nelts](
                    a_p1[unsafe_offset=k].cast[acc_dt]()
                )
                var a2 = SIMD[acc_dt, nelts](
                    a_p2[unsafe_offset=k].cast[acc_dt]()
                )
                var a3 = SIMD[acc_dt, nelts](
                    a_p3[unsafe_offset=k].cast[acc_dt]()
                )
                var a4 = SIMD[acc_dt, nelts](
                    a_p4[unsafe_offset=k].cast[acc_dt]()
                )
                var a5 = SIMD[acc_dt, nelts](
                    a_p5[unsafe_offset=k].cast[acc_dt]()
                )
                c00 = a0.fma(b0, c00)
                c01 = a0.fma(b1, c01)
                c10 = a1.fma(b0, c10)
                c11 = a1.fma(b1, c11)
                c20 = a2.fma(b0, c20)
                c21 = a2.fma(b1, c21)
                c30 = a3.fma(b0, c30)
                c31 = a3.fma(b1, c31)
                c40 = a4.fma(b0, c40)
                c41 = a4.fma(b1, c41)
                c50 = a5.fma(b0, c50)
                c51 = a5.fma(b1, c51)

        comptime if has_bias:
            var bv0 = bias.unsafe_load[width=nelts](bn).cast[acc_dt]()
            var bv1 = bias.unsafe_load[width=nelts](bn + nelts).cast[acc_dt]()
            C.unsafe_store((bm + 0) * N + bn, (c00 + bv0).cast[dt]())
            C.unsafe_store((bm + 0) * N + bn + nelts, (c01 + bv1).cast[dt]())
            C.unsafe_store((bm + 1) * N + bn, (c10 + bv0).cast[dt]())
            C.unsafe_store((bm + 1) * N + bn + nelts, (c11 + bv1).cast[dt]())
            C.unsafe_store((bm + 2) * N + bn, (c20 + bv0).cast[dt]())
            C.unsafe_store((bm + 2) * N + bn + nelts, (c21 + bv1).cast[dt]())
            C.unsafe_store((bm + 3) * N + bn, (c30 + bv0).cast[dt]())
            C.unsafe_store((bm + 3) * N + bn + nelts, (c31 + bv1).cast[dt]())
            C.unsafe_store((bm + 4) * N + bn, (c40 + bv0).cast[dt]())
            C.unsafe_store((bm + 4) * N + bn + nelts, (c41 + bv1).cast[dt]())
            C.unsafe_store((bm + 5) * N + bn, (c50 + bv0).cast[dt]())
            C.unsafe_store((bm + 5) * N + bn + nelts, (c51 + bv1).cast[dt]())
        elif accumulate:
            C.unsafe_store(
                (bm + 0) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 0) * N + bn).cast[acc_dt]()
                    + c00
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 0) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 0) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c01
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 1) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 1) * N + bn).cast[acc_dt]()
                    + c10
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 1) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 1) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c11
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 2) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 2) * N + bn).cast[acc_dt]()
                    + c20
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 2) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 2) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c21
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 3) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 3) * N + bn).cast[acc_dt]()
                    + c30
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 3) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 3) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c31
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 4) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 4) * N + bn).cast[acc_dt]()
                    + c40
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 4) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 4) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c41
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 5) * N + bn,
                (
                    C.unsafe_load[width=nelts]((bm + 5) * N + bn).cast[acc_dt]()
                    + c50
                ).cast[dt](),
            )
            C.unsafe_store(
                (bm + 5) * N + bn + nelts,
                (
                    C.unsafe_load[width=nelts]((bm + 5) * N + bn + nelts).cast[
                        acc_dt
                    ]()
                    + c51
                ).cast[dt](),
            )
        else:
            C.unsafe_store((bm + 0) * N + bn, c00.cast[dt]())
            C.unsafe_store((bm + 0) * N + bn + nelts, c01.cast[dt]())
            C.unsafe_store((bm + 1) * N + bn, c10.cast[dt]())
            C.unsafe_store((bm + 1) * N + bn + nelts, c11.cast[dt]())
            C.unsafe_store((bm + 2) * N + bn, c20.cast[dt]())
            C.unsafe_store((bm + 2) * N + bn + nelts, c21.cast[dt]())
            C.unsafe_store((bm + 3) * N + bn, c30.cast[dt]())
            C.unsafe_store((bm + 3) * N + bn + nelts, c31.cast[dt]())
            C.unsafe_store((bm + 4) * N + bn, c40.cast[dt]())
            C.unsafe_store((bm + 4) * N + bn + nelts, c41.cast[dt]())
            C.unsafe_store((bm + 5) * N + bn, c50.cast[dt]())
            C.unsafe_store((bm + 5) * N + bn + nelts, c51.cast[dt]())
        return

    var c_strip = unsafe_stack_allocation[
        S_M_CUR * TILE_ELEMS, Scalar[acc_dt]
    ]()
    var b_panel = unsafe_stack_allocation[
        GEMM_BLOCK_K * BLOCK_N, Scalar[acc_dt]
    ]()

    comptime if K == 0:
        unsafe_memset_zero(c_strip, S_M_CUR * TILE_ELEMS)
    else:
        for bk_idx in range(K_FULL):
            var bk = bk_idx * GEMM_BLOCK_K
            _pack_b_panel[N, K, GEMM_BLOCK_K, trans_b, nelts, dt, acc_dt](
                b_panel, B, bn, bk
            )
            if bk_idx == 0:
                comptime for mi in range(S_M_CUR):
                    _microkernel_6x2[
                        M,
                        K,
                        GEMM_BLOCK_K,
                        trans_a,
                        nelts,
                        False,
                        dt,
                        acc_dt,
                    ](
                        c_strip.unsafe_offset(mi * TILE_ELEMS),
                        A,
                        b_panel,
                        bm + mi * GEMM_BLOCK_M,
                        bk,
                    )
            else:
                comptime for mi in range(S_M_CUR):
                    _microkernel_6x2[
                        M,
                        K,
                        GEMM_BLOCK_K,
                        trans_a,
                        nelts,
                        True,
                        dt,
                        acc_dt,
                    ](
                        c_strip.unsafe_offset(mi * TILE_ELEMS),
                        A,
                        b_panel,
                        bm + mi * GEMM_BLOCK_M,
                        bk,
                    )

        comptime if K_REM > 0:
            var bk = K - K_REM
            _pack_b_panel[N, K, K_REM, trans_b, nelts, dt, acc_dt](
                b_panel, B, bn, bk
            )
            comptime for mi in range(S_M_CUR):
                _microkernel_6x2[
                    M,
                    K,
                    K_REM,
                    trans_a,
                    nelts,
                    K_FULL > 0,
                    dt,
                    acc_dt,
                ](
                    c_strip.unsafe_offset(mi * TILE_ELEMS),
                    A,
                    b_panel,
                    bm + mi * GEMM_BLOCK_M,
                    bk,
                )

    comptime for mi in range(S_M_CUR):
        _store_tile_6x2[N, nelts, accumulate, has_bias, dt, acc_dt](
            C,
            c_strip.unsafe_offset(mi * TILE_ELEMS),
            bias,
            bm + mi * GEMM_BLOCK_M,
            bn,
        )


@always_inline
def _gemm_packed_2d[
    M: Int,
    N: Int,
    K: Int,
    trans_a: Bool,
    trans_b: Bool,
    accumulate: Bool,
    has_bias: Bool,
    parallel: Bool,
    dt: DType,
](
    C: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
):
    """Run K-blocked B-packed `6 x (2 * nelts)` GEMM with tail fallback."""
    comptime nelts = simd_width_of[dt]()
    comptime BLOCK_N = 2 * nelts
    comptime BLOCK_M = GEMM_BLOCK_M
    comptime num_m_tiles = M // BLOCK_M
    comptime num_n_tiles = N // BLOCK_N
    comptime N_REM = N % BLOCK_N
    comptime M_REM = M % BLOCK_M
    comptime S_M = 1 if num_m_tiles < 12 else (2 if num_m_tiles < 32 else 4)
    comptime num_full_strips = num_m_tiles // S_M
    comptime S_M_REM = num_m_tiles % S_M
    comptime num_strips = num_full_strips + (1 if S_M_REM > 0 else 0)

    comptime if num_m_tiles > 0:

        def run_strip(s_idx: Int) {imm C, imm A, imm B, imm bias}:
            var bm = s_idx * (S_M * BLOCK_M)
            if s_idx < num_full_strips:
                for n_outer in range(num_n_tiles):
                    _gemm_packed_strip[
                        M,
                        N,
                        K,
                        S_M,
                        trans_a,
                        trans_b,
                        accumulate,
                        has_bias,
                        nelts,
                        dt,
                    ](C, A, B, bias, bm, n_outer * BLOCK_N)
            else:
                comptime if S_M_REM > 0:
                    for n_outer in range(num_n_tiles):
                        _gemm_packed_strip[
                            M,
                            N,
                            K,
                            S_M_REM,
                            trans_a,
                            trans_b,
                            accumulate,
                            has_bias,
                            nelts,
                            dt,
                        ](C, A, B, bias, bm, n_outer * BLOCK_N)

            comptime if N_REM > 0:
                var bn = N - N_REM
                var n_tiles_m = S_M if s_idx < num_full_strips else S_M_REM
                for mi in range(n_tiles_m):
                    var row = bm + mi * BLOCK_M
                    comptime if has_bias and trans_b:
                        calculate_block_t2_bias[
                            M, N, K, BLOCK_M, N_REM, nelts, dt
                        ](C, A, B, bias, row, bn)
                    elif has_bias:
                        calculate_block_bias[
                            M, N, K, BLOCK_M, N_REM, nelts, dt
                        ](C, A, B, bias, row, bn)
                    elif trans_a:
                        calculate_block_t1[
                            M, N, K, BLOCK_M, N_REM, nelts, accumulate, dt
                        ](C, A, B, row, bn)
                    elif trans_b:
                        calculate_block_t2[
                            M, N, K, BLOCK_M, N_REM, nelts, accumulate, dt
                        ](C, A, B, row, bn)
                    else:
                        calculate_block[
                            M, N, K, BLOCK_M, N_REM, nelts, accumulate, dt
                        ](C, A, B, row, bn)

        comptime if (
            parallel and M * N * K >= PARALLEL_GEMM_FLOPS and num_strips >= 2
        ):
            parallelize(run_strip, num_strips)
        else:
            for s_idx in range(num_strips):
                run_strip(s_idx)

    comptime if M_REM > 0:
        var bm = M - M_REM
        for n_outer in range(num_n_tiles):
            var bn = n_outer * BLOCK_N
            comptime if has_bias and trans_b:
                calculate_block_t2_bias[M, N, K, M_REM, BLOCK_N, nelts, dt](
                    C, A, B, bias, bm, bn
                )
            elif has_bias:
                calculate_block_bias[M, N, K, M_REM, BLOCK_N, nelts, dt](
                    C, A, B, bias, bm, bn
                )
            elif trans_a:
                calculate_block_t1[
                    M, N, K, M_REM, BLOCK_N, nelts, accumulate, dt
                ](C, A, B, bm, bn)
            elif trans_b:
                calculate_block_t2[
                    M, N, K, M_REM, BLOCK_N, nelts, accumulate, dt
                ](C, A, B, bm, bn)
            else:
                calculate_block[M, N, K, M_REM, BLOCK_N, nelts, accumulate, dt](
                    C, A, B, bm, bn
                )

        comptime if N_REM > 0:
            var bn = N - N_REM
            comptime if has_bias and trans_b:
                calculate_block_t2_bias[M, N, K, M_REM, N_REM, nelts, dt](
                    C, A, B, bias, bm, bn
                )
            elif has_bias:
                calculate_block_bias[M, N, K, M_REM, N_REM, nelts, dt](
                    C, A, B, bias, bm, bn
                )
            elif trans_a:
                calculate_block_t1[
                    M, N, K, M_REM, N_REM, nelts, accumulate, dt
                ](C, A, B, bm, bn)
            elif trans_b:
                calculate_block_t2[
                    M, N, K, M_REM, N_REM, nelts, accumulate, dt
                ](C, A, B, bm, bn)
            else:
                calculate_block[M, N, K, M_REM, N_REM, nelts, accumulate, dt](
                    C, A, B, bm, bn
                )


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
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, False, False, accumulate, dt](res, t1, t2)
        return

    _gemm_packed_2d[M, N, K, False, False, accumulate, False, parallel, dt](
        res, t1, t2, t2
    )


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
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, False, True, accumulate, dt](C, A, B)
        return

    _gemm_packed_2d[M, N, K, False, True, accumulate, False, parallel, dt](
        C, A, B, B
    )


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
        and (dt == DType.float32 or dt == DType.float64)
        and M > 0
        and N > 0
        and K > 0
        and M * N * K >= BLAS_GEMM_FLOPS
    ):
        _cblas_gemm[M, N, K, True, False, accumulate, dt](C, A, B)
        return

    _gemm_packed_2d[M, N, K, True, False, accumulate, False, parallel, dt](
        C, A, B, B
    )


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
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    transpose_b: Bool = False,
) -> TensorShape:
    """Compute output shape for 2D or N-D batched matmul with broadcast."""
    if t1_shape.rank() == 2 and t2_shape.rank() == 2:
        var n_dim = t2_shape[0] if transpose_b else t2_shape[1]
        return TensorShape(t1_shape[0], n_dim)
    var b_out = broadcast_shapes(batch_prefix(t1_shape), batch_prefix(t2_shape))
    var res_rank = b_out.rank() + 2
    var dims = IndexList[MAX_RANK](-1)
    for i in range(b_out.rank()):
        dims[i] = b_out[i]
    dims[b_out.rank()] = t1_shape[t1_shape.rank() - 2]
    var n_dim = t2_shape[t2_shape.rank() - 2] if transpose_b else t2_shape[
        t2_shape.rank() - 1
    ]
    dims[b_out.rank() + 1] = n_dim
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
    dt: DType,
    //,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    transpose_b: Bool = False,
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
    """Compute 2D or N-D batched matmul with optional `transpose_b`."""
    comptime if t2_shape.rank() == 2:
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime M_total = t1_shape.num_elements() // K
        comptime N = t2_shape[0] if transpose_b else t2_shape[1]
        comptime if transpose_b:
            dot_2d_transpose_t2[
                M_total, N, K, accumulate=False, parallel=True, dt=dt
            ](res.data(), t1.data(), t2.data())
        else:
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
        comptime N = (
            t2_shape[t2_shape.rank() - 2] if transpose_b else t2_shape[
                t2_shape.rank() - 1
            ]
        )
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
                comptime if transpose_b:
                    dot_2d_transpose_t2[
                        M, N, K, accumulate=False, parallel=False, dt=dt
                    ](
                        res_ptr.unsafe_offset(b * M * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        t2_ptr.unsafe_offset(b2_idx * N * K),
                    )
                else:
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
                comptime if transpose_b:
                    dot_2d_transpose_t2[
                        M, N, K, accumulate=False, parallel=True, dt=dt
                    ](
                        res_ptr.unsafe_offset(b * M * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        t2_ptr.unsafe_offset(b2_idx * N * K),
                    )
                else:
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
    transpose_b: Bool = False,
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
        comptime N = t2_shape[0] if transpose_b else t2_shape[1]
        comptime if transpose_b:
            comptime if tensor_id == 0:
                dot_2d[M_total, K, N, accumulate=True, parallel=True, dt=dt](
                    grad.data(), ug.data(), t2.data()
                )
            else:
                dot_2d_transpose_t1[
                    N, K, M_total, accumulate=True, parallel=True, dt=dt
                ](grad.data(), ug.data(), t1.data())
        else:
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
        comptime N = (
            t2_shape[t2_shape.rank() - 2] if transpose_b else t2_shape[
                t2_shape.rank() - 1
            ]
        )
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
                    comptime if transpose_b:
                        dot_2d[M, K, N, accumulate=True, parallel=False, dt=dt](
                            grad_ptr.unsafe_offset(b * M * K),
                            ug_ptr.unsafe_offset(b * M * N),
                            t2_ptr.unsafe_offset(b2_idx * N * K),
                        )
                    else:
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
                    comptime if transpose_b:
                        dot_2d[M, K, N, accumulate=True, parallel=True, dt=dt](
                            grad_ptr.unsafe_offset(b1_idx * M * K),
                            ug_ptr.unsafe_offset(b * M * N),
                            t2_ptr.unsafe_offset(b2_idx * N * K),
                        )
                    else:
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
                    comptime if transpose_b:
                        dot_2d_transpose_t1[
                            N, K, M, accumulate=True, parallel=False, dt=dt
                        ](
                            grad_ptr.unsafe_offset(b * N * K),
                            ug_ptr.unsafe_offset(b * M * N),
                            t1_ptr.unsafe_offset(b1_idx * M * K),
                        )
                    else:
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
                    comptime if transpose_b:
                        dot_2d_transpose_t1[
                            N, K, M, accumulate=True, parallel=True, dt=dt
                        ](
                            grad_ptr.unsafe_offset(b2_idx * N * K),
                            ug_ptr.unsafe_offset(b * M * N),
                            t1_ptr.unsafe_offset(b1_idx * M * K),
                        )
                    else:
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
    _gemm_packed_2d[M, N, K, False, False, False, True, parallel, dt](
        res, t1, t2, bias
    )


@always_inline
def dot_2d_bias_transpose_t2[
    M: Int,
    N: Int,
    K: Int,
    parallel: Bool = True,
    dt: DType = dtype,
](
    res: MutPointer[Scalar[dt], _],
    A: ImmPointer[Scalar[dt], _],
    B: ImmPointer[Scalar[dt], _],
    bias: ImmPointer[Scalar[dt], _],
):
    """Compute `res = A @ B^T + bias` for 2D inputs and 1D bias."""
    _gemm_packed_2d[M, N, K, False, True, False, True, parallel, dt](
        res, A, B, bias
    )


@always_inline
def batched_dot_bias[
    dt: DType,
    //,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    transpose_b: Bool = False,
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    bias: ImmTensorView[dt, _],
):
    """Compute 2D or batched `t1 @ t2 + bias` with optional `transpose_b`."""
    comptime if t2_shape.rank() == 2:
        comptime K = t1_shape[t1_shape.rank() - 1]
        comptime M_total = t1_shape.num_elements() // K
        comptime N = t2_shape[0] if transpose_b else t2_shape[1]
        comptime if transpose_b:
            dot_2d_bias_transpose_t2[M_total, N, K, parallel=True, dt=dt](
                res.data(), t1.data(), t2.data(), bias.data()
            )
        else:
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
        comptime N = (
            t2_shape[t2_shape.rank() - 2] if transpose_b else t2_shape[
                t2_shape.rank() - 1
            ]
        )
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
                comptime if transpose_b:
                    dot_2d_bias_transpose_t2[M, N, K, parallel=False, dt=dt](
                        res_ptr.unsafe_offset(b * M * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        t2_ptr.unsafe_offset(b2_idx * N * K),
                        bias_ptr,
                    )
                else:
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
                comptime if transpose_b:
                    dot_2d_bias_transpose_t2[M, N, K, parallel=True, dt=dt](
                        res_ptr.unsafe_offset(b * M * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        t2_ptr.unsafe_offset(b2_idx * N * K),
                        bias_ptr,
                    )
                else:
                    dot_2d_bias[M, N, K, parallel=True, dt=dt](
                        res_ptr.unsafe_offset(b * M * N),
                        t1_ptr.unsafe_offset(b1_idx * M * K),
                        t2_ptr.unsafe_offset(b2_idx * K * N),
                        bias_ptr,
                    )
