from std.sys import size_of
from std.sys.info import simd_width_of

from .autograd import OP, CompileOptions, CompileStats, Graph, Symbol
from .nn import (
    ImmTensorView,
    MutTensorView,
    Tensor,
    TensorInput,
    TensorShape,
    TensorView,
)
from magma.utils.collection import Collection

comptime dtype = DType.float32


@always_inline
def nelts_of[dt: DType]() -> Int:
    """Return the default SIMD unroll width for element dtype `dt`."""
    return 2 * simd_width_of[dt]()


@always_inline
def accum_dtype[dt: DType]() -> DType:
    """Return `float32` accumulation dtype for <32-bit floats, else `dt`."""
    comptime if dt.is_floating_point() and size_of[Scalar[dt]]() < 4:
        return DType.float32
    else:
        return dt


@always_inline
def dtype_byte_width(dt: DType) -> Int:
    """Return byte size per scalar element for `dt` (at least 1 byte)."""
    if dt == DType.float64 or dt == DType.int64 or dt == DType.uint64:
        return 8
    elif dt == DType.float32 or dt == DType.int32 or dt == DType.uint32:
        return 4
    elif (
        dt == DType.float16
        or dt == DType.bfloat16
        or dt == DType.int16
        or dt == DType.uint16
    ):
        return 2
    else:
        return 1


comptime nelts = nelts_of[dtype]()
comptime PARALLEL_ELEM_THRESHOLD = 262_144
comptime PARALLEL_GEMM_FLOPS = 4_000_000
comptime seed = 42
comptime epsilon = 1e-12
