from std.math import sqrt

from magma import Tensor, TensorShape, dtype
from magma.utils.rand_utils import rand_normal, rand_uniform


def initialize_tensor(
    shape: TensorShape, type: String, data: List[Scalar[dtype]]
) -> Tensor[dtype]:
    if type == "random_uniform":
        var low = data[0]
        var high = data[1]
        var t = Tensor[dtype](shape)
        rand_uniform(t, low=low, high=high)
        return t^
    elif type == "random_normal":
        var mean = data[0].cast[DType.float64]()
        var std = data[1].cast[DType.float64]()
        var t = Tensor[dtype](shape)
        rand_normal(t, mean=mean, std=std)
        return t^
    else:
        print("[ERROR] Unsupported initialization type: " + type)
        return Tensor[dtype]()


def calculate_fan(shape: TensorShape, mode: String) -> Scalar[dtype]:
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
        return Scalar[dtype](fan_in)
    else:
        return Scalar[dtype](fan_out)
