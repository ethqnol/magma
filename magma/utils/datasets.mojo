from std.algorithm.functional import vectorize
from std.pathlib import Path
from std.sys.info import simd_width_of

from magma import Tensor, TensorShape, dtype
from magma.utils.tensorutils import elwise_op, tmean, tstd


@always_inline
def div[
    dtype: DType, simd_width: Int
](a: SIMD[dtype, simd_width], b: Scalar[dtype]) -> SIMD[dtype, simd_width]:
    return a / b


struct BostonHousing(Copyable, Movable):
    comptime n_inputs = 13

    var data: Tensor[dtype]
    var labels: Tensor[dtype]

    def __init__(out self, file_path: String) raises:
        var s = read_file(file_path)
        var raw_lines = s.split("\n")
        # Skip header (first line) and trailing empty line if present
        var end_idx = len(raw_lines)
        if end_idx > 0 and raw_lines[end_idx - 1].byte_length() == 0:
            end_idx -= 1
        var N = end_idx - 1

        self.data = Tensor[dtype](N, Self.n_inputs)
        self.labels = Tensor[dtype](N, 1)

        for item in range(N):
            var line = raw_lines[item + 1].split(",")
            self.labels[item] = cast_string[dtype](String(line[len(line) - 1]))

            for n in range(Self.n_inputs):
                self.data[item * Self.n_inputs + n] = cast_string[dtype](
                    String(line[n])
                )

        # Normalize data
        var col = Tensor[dtype](N)
        for j in range(Self.n_inputs):
            for k in range(N):
                col[k] = self.data[k * Self.n_inputs + j]
            var mu = tmean(col)
            var sigma = tstd(col)
            for i in range(N):
                self.data[i * Self.n_inputs + j] = (
                    self.data[i * Self.n_inputs + j] - mu
                ) / sigma


struct MNIST(Copyable, Movable):
    var data: Tensor[dtype]
    var labels: Tensor[dtype]

    def __init__(out self, file_path: String) raises:
        var s = read_file(file_path)
        var raw_lines = s.split("\n")
        var end_idx = len(raw_lines)
        if end_idx > 0 and raw_lines[end_idx - 1].byte_length() == 0:
            end_idx -= 1
        var N = end_idx - 1

        self.data = Tensor[dtype](N, 1, 28, 28)
        self.labels = Tensor[dtype](N)

        for item in range(N):
            var line = raw_lines[item + 1].split(",")
            self.labels[item] = Scalar[dtype](atol(line[0]))
            for i in range(self.data.shape()[2]):
                for j in range(self.data.shape()[3]):
                    self.data[item * 28 * 28 + i * 28 + j] = Scalar[dtype](
                        atol(line[i * 28 + j + 1])
                    )

        comptime nelts = simd_width_of[dtype]()
        var data_ptr = self.data.data()

        def vecdiv[w: Int](idx: Int) {imm data_ptr}:
            data_ptr.unsafe_store(
                idx,
                div(data_ptr.unsafe_load[width=w](idx), Scalar[dtype](255.0)),
            )

        vectorize[nelts](self.data.num_elements(), vecdiv)


def read_file(file_path: String) raises -> String:
    return Path(file_path).read_text()


def find_first(s: String, delimiter: String) -> Int:
    return s.find(delimiter).or_else(-1)


def cast_string[dtype: DType](s: String) raises -> Scalar[dtype]:
    """Cast a string with decimal to a Scalar of dtype."""
    return Scalar[dtype](atof(s))
