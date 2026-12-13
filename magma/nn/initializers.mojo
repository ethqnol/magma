from std.math import sqrt

from magma import Tensor, TensorShape
from magma.utils.rand_utils import rand_normal, rand_uniform


def initialize_tensor[
    dt: DType = DType.float32
](shape: TensorShape, type: String, data: List[Scalar[dt]]) -> Tensor[dt]:
    """Initialize a tensor of dtype `dt` from typed scalar arguments."""
    var f64_data = List[Float64](capacity=len(data))
    for i in range(len(data)):
        f64_data.append(Float64(data[i]))
    return initialize_tensor[dt](shape, type, f64_data)


def initialize_tensor[
    dt: DType = DType.float32
](shape: TensorShape, type: String, data: List[Float64]) -> Tensor[dt]:
    """Initialize a tensor of dtype `dt` from Float64 initializer specs."""
    comptime if dt.is_floating_point():
        if type == "random_uniform":
            var low = Scalar[dt](data[0])
            var high = Scalar[dt](data[1])
            var t = Tensor[dt](shape)
            rand_uniform(t, low=low, high=high)
            return t^
        elif type == "random_normal":
            var mean = data[0]
            var std = data[1]
            var t = Tensor[dt](shape)
            rand_normal(t, mean=mean, std=std)
            return t^
        else:
            print("[ERROR] Unsupported initialization type: " + type)
            return Tensor[dt]()
    else:
        print(t"[ERROR] Cannot initialize non-floating dtype {dt} with {type}")
        return Tensor[dt]()


def calculate_fan[
    dt: DType = DType.float32
](shape: TensorShape, mode: String) -> Scalar[dt]:
    """Calculate the fan-in and fan-out of any tensor."""
    if shape.rank() < 2:
        print(
            "[ERROR] Fan in and fan out can not be calculated for tensor with"
            " less than 2 dimensions"
        )

    var num_input_fmaps = shape[1]
    var num_output_fmaps = shape[0]
    var receptive_field_size = 1
    if shape.rank() > 2:
        for i in range(2, shape.rank()):
            receptive_field_size *= shape[i]

    var fan_in = num_input_fmaps * receptive_field_size
    var fan_out = num_output_fmaps * receptive_field_size

    if mode == "fan_in":
        return Scalar[dt](fan_in)
    else:
        return Scalar[dt](fan_out)
