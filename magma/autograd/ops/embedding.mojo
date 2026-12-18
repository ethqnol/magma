from max.algorithm import parallelize
from std.algorithm.functional import vectorize
from std.memory import unsafe_memcpy
from std.os import abort
from std.utils.index import IndexList

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.nn.tensor import MAX_RANK


struct EMBEDDING:
    """Embedding table lookup operator for integer indices."""

    @staticmethod
    def result_shape(
        weight_shape: TensorShape, idx_shape: TensorShape
    ) -> TensorShape:
        """Compute output shape as `(*idx_shape, weight_shape[1])`."""
        if weight_shape.rank() != 2:
            abort("EMBEDDING requires 2D weight tensor")
        if idx_shape.rank() >= MAX_RANK:
            abort("EMBEDDING index rank exceeds MAX_RANK")
        var dims = IndexList[MAX_RANK](0)
        var r = idx_shape.rank()
        for i in range(r):
            dims[i] = idx_shape._shape[i]
        dims[r] = weight_shape[1]
        return TensorShape(rank=r + 1, shape=dims)

    @staticmethod
    def forward[
        F: DType,
        I: DType,
        //,
        weight_shape: TensorShape,
        idx_shape: TensorShape,
    ](
        res: MutTensorView[F, _],
        weight: ImmTensorView[F, _],
        indices: ImmTensorView[I, _],
    ) where (F.is_floating_point() and I.is_integral()):
        """Gather embedding rows corresponding to integer `indices`."""
        comptime V = weight_shape[0]
        comptime D = weight_shape[1]
        comptime N = idx_shape.num_elements()

        var res_ptr = res.data()
        var w_ptr = weight.data()
        var idx_ptr = indices.data()

        def gather_row(i: Int) {imm res_ptr, imm w_ptr, imm idx_ptr}:
            var row = Int(idx_ptr[unsafe_offset=i])
            if row < 0 or row >= V:
                abort("Embedding index out of bounds")
            unsafe_memcpy(
                dest=res_ptr.unsafe_offset(i * D),
                src=w_ptr.unsafe_offset(row * D),
                count=D,
            )

        comptime if N * D >= PARALLEL_ELEM_THRESHOLD and N >= 2:
            parallelize(gather_row, N)
        else:
            for i in range(N):
                gather_row(i)

    @staticmethod
    def backward[
        F: DType,
        I: DType,
        //,
        ug_shape: TensorShape,
        weight_shape: TensorShape,
        idx_shape: TensorShape,
    ](
        ug: ImmTensorView[F, _],
        indices: ImmTensorView[I, _],
        grad_weight: MutTensorView[F, _],
    ) where (F.is_floating_point() and I.is_integral()):
        """Scatter-add upstream gradients into `grad_weight` sequentially."""
        comptime V = weight_shape[0]
        comptime D = weight_shape[1]
        comptime N = idx_shape.num_elements()
        comptime acc_dt = accum_dtype[F]()

        var ug_ptr = ug.data()
        var idx_ptr = indices.data()
        var gw_ptr = grad_weight.data()

        for i in range(N):
            var row = Int(idx_ptr[unsafe_offset=i])
            if row < 0 or row >= V:
                abort("Embedding index out of bounds")
            var dst = gw_ptr.unsafe_offset(row * D)
            var src = ug_ptr.unsafe_offset(i * D)

            def vec_add[w: Int](d: Int) {imm dst, imm src}:
                var acc = (
                    dst.unsafe_load[width=w](d).cast[acc_dt]()
                    + src.unsafe_load[width=w](d).cast[acc_dt]()
                )
                dst.unsafe_store(d, acc.cast[F]())

            vectorize[nelts_of[acc_dt]()](D, vec_add)
