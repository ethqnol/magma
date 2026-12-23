from std.algorithm.functional import vectorize
from std.memory import bitcast
from std.random import rand, randn
from std.utils.static_tuple import StaticTuple

from magma import MutTensorView, nelts_of


@always_inline
def rand_uniform[
    dt: DType, //
](
    res: MutTensorView[dt, _], low: Scalar[dt], high: Scalar[dt]
) where dt.is_floating_point():
    var scale = high - low

    rand[dt](res.data(), res.num_elements())

    var res_ptr = res.data()

    def vecscale[w: Int](idx: Int) {imm res_ptr, imm scale, imm low}:
        res_ptr.unsafe_store(
            idx, res_ptr.unsafe_load[width=w](idx).fma(scale, low)
        )

    vectorize[nelts_of[dt]()](res.num_elements(), vecscale)


@always_inline
def rand_normal[
    dt: DType, //
](
    res: MutTensorView[dt, _], mean: Float64, std: Float64
) where dt.is_floating_point():
    randn[dt](res.data(), res.num_elements(), mean, std**2)


struct MersenneTwister(TrivialRegisterPassable):
    """Pseudo-random generator Mersenne Twister (MT19937-32bit)."""

    comptime N: Int = 624
    comptime M: Int = 397
    comptime MATRIX_A: UInt32 = 0x9908B0DF
    comptime UPPER_MASK: UInt32 = 0x80000000
    comptime LOWER_MASK: UInt32 = 0x7FFFFFFF
    comptime TEMPERING_MASK_B: UInt32 = 0x9D2C5680
    comptime TEMPERING_MASK_C: UInt32 = 0xEFC60000

    var state: StaticTuple[UInt32, Self.N]
    var index: Int

    def __init__(out self, seed: Int):
        comptime F: UInt32 = 1812433253

        self.index = Self.N
        self.state = StaticTuple[UInt32, Self.N](0)
        self.state[0] = UInt32(seed)

        for i in range(1, Self.N):
            var prev = self.state[i - 1]
            self.state[i] = F * (prev ^ (prev >> 30)) + UInt32(i)

    def next(mut self) -> Int32:
        if self.index >= Self.N:
            for i in range(Self.N):
                var x = (self.state[i] & Self.UPPER_MASK) | (
                    self.state[(i + 1) % Self.N] & Self.LOWER_MASK
                )
                var xA = x >> 1
                if (x & 1) != 0:
                    xA ^= Self.MATRIX_A
                self.state[i] = self.state[(i + Self.M) % Self.N] ^ xA
            self.index = 0

        var y = self.state[self.index]
        y ^= y >> 11
        y ^= (y << 7) & Self.TEMPERING_MASK_B
        y ^= (y << 15) & Self.TEMPERING_MASK_C
        y ^= y >> 18
        self.index += 1

        return bitcast[DType.int32](y)

    def next_ui8(mut self) -> UInt8:
        return UInt8(bitcast[DType.uint32](self.next()) & 0xFF)
