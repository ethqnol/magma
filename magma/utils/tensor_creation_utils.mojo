from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from magma import ImmTensorView, MutTensorView, Tensor, TensorShape, dtype


def _numpy_dtype[dt: DType](np: PythonObject) raises -> PythonObject:
    comptime match dt:
        case DType.float32:
            return np.float32
        case DType.float64:
            return np.float64
        case DType.float16:
            return np.float16
        case DType.int32:
            return np.int32
        case DType.int64:
            return np.int64
        case DType.int16:
            return np.int16
        case DType.int8:
            return np.int8
        case DType.uint32:
            return np.uint32
        case DType.uint64:
            return np.uint64
        case DType.uint16:
            return np.uint16
        case DType.uint8:
            return np.uint8
        case DType.bool:
            return np.bool_
        case _:
            raise Error(t"Unsupported NumPy dtype mapping for {dt}")


def to_numpy[
    dt: DType, //
](tensor: ImmTensorView[dt, _]) raises -> PythonObject:
    """Convert a Tensor or TensorView of dtype `dt` into a NumPy ndarray."""
    comptime if dt == DType.bfloat16:
        var f32 = tensor.to_tensor().cast[DType.float32]()
        return to_numpy(f32.view())

    var np = Python.import_module("numpy")
    np.set_printoptions(4)

    var rank = tensor.rank()
    var dims = Python.list()
    for i in range(rank):
        dims.append(tensor.dim(i))
    var pyarray: PythonObject = np.empty(dims, dtype=_numpy_dtype[dt](np))

    var pointer_d = pyarray.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[dt]()
    unsafe_memcpy(
        dest=pointer_d,
        src=tensor.data().as_imm(),
        count=tensor.num_elements(),
    )

    return pyarray^


def to_tensor[dt: DType = dtype](np_array: PythonObject) raises -> Tensor[dt]:
    """Convert a NumPy ndarray into a Mojo Tensor of dtype `dt`."""
    comptime if dt == DType.bfloat16:
        var f32 = to_tensor[DType.float32](np_array)
        return f32.cast[dt]()

    var shape = List[Int]()
    for i in range(Int(py=np_array.ndim)):
        shape.append(Int(py=np_array.shape[i]))
    if Int(py=np_array.ndim) == 0:
        var tensor = Tensor[dt](TensorShape(1))
        comptime if dt.is_floating_point():
            tensor[0] = Scalar[dt](Float64(py=np_array))
        elif dt == DType.bool:
            tensor[0] = Scalar[dt](Bool(py=np_array))
        else:
            tensor[0] = Scalar[dt](Int(py=np_array))
        return tensor^

    var tensor = Tensor[dt](TensorShape(shape))

    var np = Python.import_module("numpy")
    var np_array_2 = np.ascontiguousarray(np_array, dtype=_numpy_dtype[dt](np))

    var pointer_d = np_array_2.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[dt]()
    unsafe_memcpy(
        dest=tensor.data(), src=pointer_d, count=tensor.num_elements()
    )

    _ = np_array_2

    return tensor^


def copy_np_data[
    dt: DType, //
](tensor: MutTensorView[dt, _], np_array: PythonObject) raises:
    """Copy data from a NumPy ndarray into a tensor or mutable view."""
    comptime if dt == DType.bfloat16:
        var f32 = to_tensor[DType.float32](np_array).cast[DType.bfloat16]()
        unsafe_memcpy(
            dest=tensor.data(),
            src=f32.data().as_imm().unsafe_bitcast[Scalar[dt]](),
            count=tensor.num_elements(),
        )
        return

    var np = Python.import_module("numpy")
    var np_array_2 = np.ascontiguousarray(np_array, dtype=_numpy_dtype[dt](np))

    var pointer_d = np_array_2.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[dt]()
    unsafe_memcpy(
        dest=tensor.data(), src=pointer_d, count=tensor.num_elements()
    )

    _ = np_array_2
