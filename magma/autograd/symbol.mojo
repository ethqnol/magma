from magma import Tensor, TensorShape


@fieldwise_init
struct Symbol(Equatable, TrivialRegisterPassable, Writable):
    var name: UInt32
    var dtype: DType
    var shape: TensorShape
    var trainable: Bool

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
