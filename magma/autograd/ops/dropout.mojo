from magma import ImmTensorView, MutTensorView, TensorShape, accum_dtype
from magma.autograd.attributes import AttributeVector


@always_inline
def _splitmix64(mut state: UInt64) -> UInt64:
    """Advance SplitMix64 PRNG state and return a 64-bit random word."""
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


@always_inline
def _uniform_f64(mut state: UInt64) -> Float64:
    """Sample a uniform Float64 in [0.0, 1.0) from SplitMix64 state."""
    comptime inv_2_53: Float64 = 1.0 / Float64(UInt64(1) << 53)
    return Float64(_splitmix64(state) >> 11) * inv_2_53


struct DROPOUT:
    """Inverted dropout forward and backward kernels with saved bool mask."""

    @staticmethod
    def result_shape(t1_shape: TensorShape) -> TensorShape:
        return t1_shape

    @staticmethod
    def forward[
        dt: DType,
        //,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        res: MutTensorView[dt, _],
        mask: MutTensorView[DType.bool, _],
        t1: ImmTensorView[dt, _],
        training: Bool,
        mut rng_state: UInt64,
    ):
        comptime if dt.is_floating_point():
            comptime p_attr = attributes["p"]
            comptime p: Float64 = (
                p_attr.value().to_scalar[DType.float64]() if p_attr else 0.5
            )
            comptime assert (
                p >= 0.0 and p <= 1.0
            ), "OP.DROPOUT: drop probability p must be in [0, 1]"
            comptime n = t1_shape.num_elements()
            comptime acc_dt = accum_dtype[dt]()

            var res_ptr = res.data()
            var mask_ptr = mask.data()
            var t1_ptr = t1.data()

            if not training or p == 0.0:
                for i in range(n):
                    res_ptr.unsafe_store(i, t1_ptr.unsafe_load(i))
                    mask_ptr.unsafe_store(i, True)
                return

            if p == 1.0:
                var zero = Scalar[dt](0)
                for i in range(n):
                    res_ptr.unsafe_store(i, zero)
                    mask_ptr.unsafe_store(i, False)
                return

            var scale = Scalar[acc_dt](1.0 / (1.0 - p))
            var zero = Scalar[dt](0)
            for i in range(n):
                if _uniform_f64(rng_state) >= p:
                    mask_ptr.unsafe_store(i, True)
                    var v = t1_ptr.unsafe_load(i).cast[acc_dt]() * scale
                    res_ptr.unsafe_store(i, v.cast[dt]())
                else:
                    mask_ptr.unsafe_store(i, False)
                    res_ptr.unsafe_store(i, zero)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        t1_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        mask: ImmTensorView[DType.bool, _],
        t1_grad: MutTensorView[dt, _],
        training: Bool,
    ):
        comptime if dt.is_floating_point():
            comptime p_attr = attributes["p"]
            comptime p: Float64 = (
                p_attr.value().to_scalar[DType.float64]() if p_attr else 0.5
            )
            comptime n = t1_shape.num_elements()
            comptime acc_dt = accum_dtype[dt]()

            var ug_ptr = ug.data()
            var mask_ptr = mask.data()
            var grad_ptr = t1_grad.data()

            if not training or p == 0.0:
                for i in range(n):
                    var acc = (
                        grad_ptr.unsafe_load(i).cast[acc_dt]()
                        + ug_ptr.unsafe_load(i).cast[acc_dt]()
                    )
                    grad_ptr.unsafe_store(i, acc.cast[dt]())
                return

            if p == 1.0:
                return

            var scale = Scalar[acc_dt](1.0 / (1.0 - p))
            for i in range(n):
                if mask_ptr.unsafe_load(i):
                    var acc = (
                        grad_ptr.unsafe_load(i).cast[acc_dt]()
                        + ug_ptr.unsafe_load(i).cast[acc_dt]() * scale
                    )
                    grad_ptr.unsafe_store(i, acc.cast[dt]())
