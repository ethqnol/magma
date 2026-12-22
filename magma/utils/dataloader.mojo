from std.memory import unsafe_memcpy

from magma import Tensor, TensorShape, dtype


@always_inline
def _splitmix64(mut state: UInt64) -> UInt64:
    """Advance SplitMix64 state and return a 64-bit pseudorandom value."""
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _make_permutation(n: Int, seed: UInt64, epoch: Int) -> List[Int]:
    """Return a deterministic Fisher-Yates permutation of `0..n-1`."""
    var perm = List[Int](capacity=n)
    for i in range(n):
        perm.append(i)
    var state = seed ^ (UInt64(epoch) * 0x9E3779B97F4A7C15)
    for i in range(n - 1, 0, -1):
        var j = Int(_splitmix64(state) % UInt64(i + 1))
        var tmp = perm[i]
        perm[i] = perm[j]
        perm[j] = tmp
    return perm^


struct Batch[data_dtype: DType = dtype, label_dtype: DType = data_dtype](
    Copyable, Movable
):
    """Mini-batch pairing feature and label tensors of independent dtypes."""

    var data: Tensor[Self.data_dtype]
    var labels: Tensor[Self.label_dtype]

    def __init__(
        out self,
        var batch_data: Tensor[Self.data_dtype],
        var batch_labels: Tensor[Self.label_dtype],
    ):
        self.data = batch_data^
        self.labels = batch_labels^

    def __init__(
        out self,
        df_data: Tensor[Self.data_dtype],
        df_labels: Tensor[Self.label_dtype],
        start: Int,
        batch_data_shape: TensorShape,
        batch_labels_shape: TensorShape,
    ):
        self.data = Tensor[Self.data_dtype](batch_data_shape)
        self.labels = Tensor[Self.label_dtype](batch_labels_shape)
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

    def __init__(
        out self,
        df_data: Tensor[Self.data_dtype],
        df_labels: Tensor[Self.label_dtype],
        indices: List[Int],
        start: Int,
        batch_data_shape: TensorShape,
        batch_labels_shape: TensorShape,
    ):
        var count = batch_data_shape[0]
        var data_row = batch_data_shape.strides()[0]
        var label_row = batch_labels_shape.strides()[0]
        self.data = Tensor[Self.data_dtype](batch_data_shape)
        self.labels = Tensor[Self.label_dtype](batch_labels_shape)
        var d_src = df_data.data()
        var l_src = df_labels.data()
        var d_dst = self.data.data()
        var l_dst = self.labels.data()
        for k in range(count):
            var idx = indices[start + k]
            unsafe_memcpy(
                dest=d_dst.unsafe_offset(k * data_row),
                src=d_src.unsafe_offset(idx * data_row),
                count=data_row,
            )
            unsafe_memcpy(
                dest=l_dst.unsafe_offset(k * label_row),
                src=l_src.unsafe_offset(idx * label_row),
                count=label_row,
            )

    def __getitem__(
        self, index: Int
    ) -> Tensor[Self.data_dtype] where Self.data_dtype == Self.label_dtype:
        if index == 0:
            return self.data.copy()
        elif index == 1:
            return rebind[Tensor[Self.data_dtype]](self.labels).copy()
        else:
            print("[ERROR] Batch.__getitem__(): Index out of bounds")
            return Tensor[Self.data_dtype]()


struct _DataLoaderIter[
    data_dtype: DType,
    label_dtype: DType,
    origin: ImmOrigin,
](Iterator):
    comptime Element = Batch[Self.data_dtype, Self.label_dtype]

    var loader: ImmPointer[
        DataLoader[Self.data_dtype, Self.label_dtype], Self.origin
    ]
    var current_index: Int
    var remaining_batches: Int
    var total_samples: Int
    var indices: List[Int]

    def __init__(
        out self,
        loader: ImmPointer[
            DataLoader[Self.data_dtype, Self.label_dtype], Self.origin
        ],
        num_batches: Int,
    ):
        self.loader = loader
        self.current_index = 0
        self.remaining_batches = num_batches
        self.total_samples = loader[].data.dim(0)
        if loader[].shuffle:
            self.indices = _make_permutation(
                self.total_samples, loader[].seed, loader[].epoch
            )
        else:
            self.indices = List[Int]()

    def __next__(mut self) raises StopIteration -> Self.Element:
        if self.remaining_batches <= 0:
            raise StopIteration()

        var batch_start = self.current_index
        var cur_bs = min(
            self.loader[].batch_size, self.total_samples - batch_start
        )
        self.current_index += cur_bs
        self.remaining_batches -= 1

        var d_shape = self.loader[]._data_batch_shape
        var l_shape = self.loader[]._label_batch_shape
        d_shape[0] = cur_bs
        l_shape[0] = cur_bs

        if self.loader[].shuffle:
            return Batch[Self.data_dtype, Self.label_dtype](
                self.loader[].data,
                self.loader[].labels,
                self.indices,
                batch_start,
                d_shape,
                l_shape,
            )
        return Batch[Self.data_dtype, Self.label_dtype](
            self.loader[].data,
            self.loader[].labels,
            batch_start,
            d_shape,
            l_shape,
        )


struct DataLoader[data_dtype: DType = dtype, label_dtype: DType = data_dtype](
    Copyable, Iterable, Movable, Sized
):
    """Mini-batch iterator supporting heterogeneous dtypes and shuffling."""

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = _DataLoaderIter[
        Self.data_dtype, Self.label_dtype, iterable_origin
    ]

    var data: Tensor[Self.data_dtype]
    var labels: Tensor[Self.label_dtype]
    var batch_size: Int
    var shuffle: Bool
    var drop_last: Bool
    var seed: UInt64
    var epoch: Int
    var _num_batches: Int
    var _data_batch_shape: TensorShape
    var _label_batch_shape: TensorShape

    def __init__(
        out self,
        data: Tensor[Self.data_dtype],
        labels: Tensor[Self.label_dtype],
        batch_size: Int,
        shuffle: Bool = False,
        drop_last: Bool = True,
        seed: UInt64 = 42,
    ) raises:
        if batch_size <= 0:
            raise Error("DataLoader batch_size must be > 0")
        if data.rank() < 1 or labels.rank() < 1:
            raise Error("DataLoader tensors must have rank >= 1")
        if data.dim(0) != labels.dim(0):
            raise Error("DataLoader data and labels must have matching dim(0)")
        self.data = data.copy()
        self.labels = labels.copy()
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        var n = self.data.dim(0)
        if drop_last:
            self._num_batches = n // self.batch_size
        else:
            self._num_batches = (n + self.batch_size - 1) // self.batch_size

        self._data_batch_shape = self.data.shape()
        self._label_batch_shape = self.labels.shape()
        self._data_batch_shape[0] = self.batch_size
        self._label_batch_shape[0] = self.batch_size

    def set_epoch(mut self, epoch: Int):
        """Set the epoch index used to seed deterministic shuffling."""
        self.epoch = epoch

    @always_inline
    def __len__(self) -> Int:
        """Returns the number of batches in the dataset."""
        return self._num_batches

    def __iter__(
        ref self,
    ) -> Self.IteratorType[origin_of(self)]:
        return _DataLoaderIter(Pointer(to=self), self._num_batches)
