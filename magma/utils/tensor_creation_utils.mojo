from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from magma import Tensor, TensorShape, dtype


def to_numpy(tensor: Tensor[dtype]) raises -> PythonObject:
    var np = Python.import_module("numpy")

    np.set_printoptions(4)

    var rank = tensor.rank()
    var dims = Python.list()
    for i in range(rank):
        dims.append(tensor.dim(i))
    var pyarray: PythonObject = np.empty(dims, dtype=np.float32)

    var pointer_d = pyarray.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[DType.float32]()
    var d = tensor.data().unsafe_bitcast[Float32]()
    unsafe_memcpy(dest=pointer_d, src=d, count=tensor.num_elements())

    return pyarray^


def to_tensor(np_array: PythonObject) raises -> Tensor[dtype]:
    var shape = List[Int]()
    for i in range(Int(py=np_array.ndim)):
        shape.append(Int(py=np_array.shape[i]))
    if Int(py=np_array.ndim) == 0:
        var tensor = Tensor[dtype](TensorShape(1))
        tensor[0] = Scalar[dtype](Float64(py=np_array))
        return tensor^

    var tensor = Tensor[dtype](TensorShape(shape))

    var np = Python.import_module("numpy")
    var np_array_2 = np.ascontiguousarray(np_array, dtype=np.float32)

    var pointer_d = np_array_2.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[dtype]()
    unsafe_memcpy(
        dest=tensor.data(), src=pointer_d, count=tensor.num_elements()
    )

    _ = np_array_2

    return tensor^


def copy_np_data(mut tensor: Tensor[dtype], np_array: PythonObject) raises:
    var np = Python.import_module("numpy")
    var np_array_2 = np.ascontiguousarray(np_array, dtype=np.float32)

    var pointer_d = np_array_2.__array_interface__["data"][
        0
    ].unsafe_get_as_pointer[dtype]()
    var d = tensor.data().unsafe_bitcast[Scalar[dtype]]()
    unsafe_memcpy(dest=d, src=pointer_d, count=tensor.num_elements())

    _ = np_array_2
