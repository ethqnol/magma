from magma import Tensor, TensorShape


struct Symbol(Equatable, TrivialRegisterPassable, Writable):
    """Typed compile-time tensor handle inside a Magma `Graph`.

    Tracks a unique numeric ID (`name`), element `dtype`, static `shape`,
    `trainable` flag, and per-parameter `weight_decay` eligibility for
    optimizers such as `AdamW` and `SGD`.
    """

    var name: UInt32
    var dtype: DType
    var shape: TensorShape
    var trainable: Bool
    var weight_decay: Bool

    def __init__(
        out self,
        name: UInt32,
        dtype: DType,
        shape: TensorShape,
        trainable: Bool,
        weight_decay: Bool = True,
    ):
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.trainable = trainable
        self.weight_decay = weight_decay

    def __eq__(self, other: Self) -> Bool:
        return self.name == other.name

    def __ne__(self, other: Self) -> Bool:
        return self.name != other.name

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.json())

    def json(self) -> String:
        return (
            '{"name": "'
            + String(self.name)
            + '", "dtype": "'
            + String(self.dtype)
            + '", "shape": "'
            + String(self.shape)
            + '", "trainable": "'
            + String(self.trainable)
            + '"}'
        )
