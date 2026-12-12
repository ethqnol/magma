from std.memory import unsafe_memcpy

from magma import Tensor, TensorShape, dtype


struct Batch[dtype: DType](Copyable, Movable):
    var data: Tensor[Self.dtype]
    var labels: Tensor[Self.dtype]

    def __init__(
        out self,
        var batch_data: Tensor[Self.dtype],
        var batch_labels: Tensor[Self.dtype],
    ):
        self.data = batch_data^
        self.labels = batch_labels^

    def __init__(
        out self,
        df_data: Tensor[Self.dtype],
        df_labels: Tensor[Self.dtype],
        start: Int,
        batch_data_shape: TensorShape,
        batch_labels_shape: TensorShape,
    ):
        self.data = Tensor[Self.dtype](batch_data_shape)
        self.labels = Tensor[Self.dtype](batch_labels_shape)
        unsafe_memcpy(
            dest=self.data.data(),
            src=df_data.data().unsafe_offset(
                start * batch_data_shape.strides()[0]
            ),
            count=batch_data_shape.num_elements(),
        )
        unsafe_memcpy(
            dest=self.labels.data(),
            src=df_labels.data().unsafe_offset(
                start * batch_labels_shape.strides()[0]
            ),
            count=batch_labels_shape.num_elements(),
        )

    def __getitem__(self, index: Int) -> Tensor[Self.dtype]:
        if index == 0:
            return self.data.copy()
        elif index == 1:
            return self.labels.copy()
        else:
            print("[ERROR] Batch.__getitem__(): Index out of bounds")
            return Tensor[Self.dtype]()


struct _DataLoaderIter[origin: ImmOrigin](Iterator):
    comptime Element = Batch[dtype]

    var loader: ImmPointer[DataLoader, Self.origin]
    var current_index: Int
    var remaining_batches: Int

    def __init__(
        out self,
        loader: ImmPointer[DataLoader, Self.origin],
        num_batches: Int,
    ):
        self.loader = loader
        self.current_index = 0
        self.remaining_batches = num_batches

    def __next__(mut self) raises StopIteration -> Self.Element:
        if self.remaining_batches <= 0:
            raise StopIteration()

        var batch_start = self.current_index
        self.current_index += self.loader[].batch_size
        self.remaining_batches -= 1

        return Batch[dtype](
            self.loader[].data,
            self.loader[].labels,
            batch_start,
            self.loader[]._data_batch_shape,
            self.loader[]._label_batch_shape,
        )


struct DataLoader(Copyable, Iterable, Movable, Sized):
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _DataLoaderIter[iterable_origin]

    var data: Tensor[dtype]
    var labels: Tensor[dtype]
    var batch_size: Int
    var _num_batches: Int
    var _data_batch_shape: TensorShape
    var _label_batch_shape: TensorShape

    def __init__(
        out self,
        data: Tensor[dtype],
        labels: Tensor[dtype],
        batch_size: Int,
    ):
        self.data = data.copy()
        self.labels = labels.copy()
        self.batch_size = batch_size

        self._num_batches = self.data.dim(0) // self.batch_size

        self._data_batch_shape = self.data.shape()
        self._label_batch_shape = self.labels.shape()
        self._data_batch_shape[0] = self.batch_size
        self._label_batch_shape[0] = self.batch_size

    @always_inline
    def __len__(self) -> Int:
        """Returns the number of batches in the dataset."""
        return self._num_batches

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)]:
        return _DataLoaderIter(Pointer(to=self), self._num_batches)
