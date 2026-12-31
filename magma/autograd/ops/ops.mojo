from magma import ImmTensorView, MutTensorView, Tensor, TensorShape, dtype
from magma.nn.model import Parameters
from magma.utils.bytes import Bytes
from magma.utils.tensorutils import broadcast_shapes

from ..attributes import AttributeVector
from ..symbol import Symbol
from .attention_ops import CAUSAL_MASK, ROPE
from .basics import (
    ABS,
    ADD,
    CAST,
    DIV,
    DOT,
    EXP,
    FLATTEN,
    FMA,
    LOG,
    MAX,
    MEAN,
    MUL,
    POW,
    RESHAPE,
    SUB,
    SUM,
    TRANSPOSE,
)
from .conv import CONV2D, CONVTRANSPOSE2D
from .dropout import DROPOUT
from .dynamics import CONCAT, SPLIT
from .embedding import EMBEDDING
from .fused import ADD_LAYERNORM, ADD_RMSNORM, DOT_ADD, FUSED_SOFTMAX
from .loss_ops import (
    BCE_WITH_LOGITS,
    CROSS_ENTROPY_IDX,
    HUBER_LOSS,
    L1_LOSS,
)
from .mlops import (
    CLIP,
    ELU,
    GELU,
    HARDSWISH,
    LEAKYRELU,
    MISH,
    RELU,
    SIGMOID,
    SILU,
    SLICE,
    SQUEEZE,
    TANH,
    UNSQUEEZE,
)
from .norm import BATCHNORM2D, GROUPNORM, LAYERNORM, RMSNORM
from .pool import AVGPOOL2D, MAXPOOL2D


struct OP(Equatable, TrivialRegisterPassable, Writable):
    """Compile time Operators list."""

    comptime ADD = OP(0, "ADD")
    comptime SUB = OP(1, "SUB")
    comptime MUL = OP(2, "MUL")
    comptime DIV = OP(3, "DIV")
    comptime EXP = OP(4, "EXP")
    comptime LOG = OP(5, "LOG")
    comptime POW = OP(6, "POW")
    comptime DOT = OP(7, "DOT")
    comptime SUM = OP(8, "SUM")
    comptime MEAN = OP(9, "MEAN")
    comptime MAX = OP(10, "MAX")
    comptime FLATTEN = OP(11, "FLATTEN")
    comptime RESHAPE = OP(12, "RESHAPE")
    comptime SIGMOID = OP(13, "SIGMOID")
    comptime RELU = OP(14, "RELU")
    comptime TANH = OP(15, "TANH")
    comptime CONV2D = OP(16, "CONV2D")
    comptime TRANSPOSE = OP(17, "TRANSPOSE")
    comptime MAXPOOL2D = OP(18, "MAXPOOL2D")
    comptime FMA = OP(19, "FMA")
    comptime CLIP = OP(20, "CLIP")
    comptime SQUEEZE = OP(21, "SQUEEZE")
    comptime UNSQUEEZE = OP(22, "UNSQUEEZE")
    comptime CONCAT = OP(23, "CONCAT", dynamic=True)
    comptime SPLIT = OP(24, "SPLIT", dynamic=True)
    comptime SLICE = OP(25, "SLICE")
    comptime LEAKYRELU = OP(28, "LEAKYRELU")
    comptime CAST = OP(29, "CAST")
    comptime EMBEDDING = OP(30, "EMBEDDING")
    comptime CROSS_ENTROPY_IDX = OP(31, "CROSS_ENTROPY_IDX")
    comptime SILU = OP(32, "SILU")
    comptime GELU = OP(33, "GELU")
    comptime LAYERNORM = OP(34, "LAYERNORM")
    comptime RMSNORM = OP(35, "RMSNORM")
    comptime DROPOUT = OP(36, "DROPOUT")
    comptime ROPE = OP(37, "ROPE")
    comptime CAUSAL_MASK = OP(38, "CAUSAL_MASK")
    comptime DOT_ADD = OP(39, "DOT_ADD")
    comptime FUSED_SOFTMAX = OP(40, "FUSED_SOFTMAX")
    comptime ADD_RMSNORM = OP(41, "ADD_RMSNORM")
    comptime ADD_LAYERNORM = OP(42, "ADD_LAYERNORM")
    comptime ELU = OP(43, "ELU")
    comptime MISH = OP(44, "MISH")
    comptime HARDSWISH = OP(45, "HARDSWISH")
    comptime L1_LOSS = OP(46, "L1_LOSS")
    comptime HUBER_LOSS = OP(47, "HUBER_LOSS")
    comptime BCE_WITH_LOGITS = OP(48, "BCE_WITH_LOGITS")
    comptime AVGPOOL2D = OP(49, "AVGPOOL2D")
    comptime GROUPNORM = OP(50, "GROUPNORM")
    comptime CONVTRANSPOSE2D = OP(51, "CONVTRANSPOSE2D")
    comptime BATCHNORM2D = OP(52, "BATCHNORM2D")
    comptime ABS = OP(53, "ABS")

    var id: UInt8
    var name: Bytes[16]
    var dynamic: Bool

    def __init__(out self, id: UInt8, name: String, dynamic: Bool = False):
        self.id = id
        self.name = Bytes[16](name)
        self.dynamic = dynamic

    def __eq__(self, other: Self) -> Bool:
        return self.id == other.id

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.name)


def static_result_shape(
    op: OP, operands: VariadicList[Symbol, ...], attributes: AttributeVector
) -> TensorShape:
    """Static result shape for operators."""
    if len(operands) == 1:
        return static_result_shape(op, operands[0].shape, attributes)
    elif len(operands) == 2:
        return static_result_shape(
            op, operands[0].shape, operands[1].shape, attributes
        )
    elif len(operands) == 3:
        return static_result_shape(
            op,
            operands[0].shape,
            operands[1].shape,
            operands[2].shape,
            attributes,
        )
    else:
        print("Error: Invalid number of operands")
        return TensorShape()


def static_result_shape(
    op: OP, t1_shape: TensorShape, attributes: AttributeVector
) -> TensorShape:
    """Static result shape for unary operators."""
    if op == OP.EXP:
        return EXP.result_shape(t1_shape)
    elif op == OP.ABS:
        return ABS.result_shape(t1_shape)
    elif op == OP.LOG:
        return LOG.result_shape(t1_shape)
    elif op == OP.SUM:
        return SUM.result_shape(t1_shape, attributes)
    elif op == OP.MEAN:
        return MEAN.result_shape(t1_shape, attributes)
    elif op == OP.MAX:
        return MAX.result_shape(t1_shape, attributes)
    elif op == OP.FLATTEN:
        return FLATTEN.result_shape(t1_shape)
    elif op == OP.RESHAPE:
        return RESHAPE.result_shape(t1_shape, attributes)
    elif op == OP.SIGMOID:
        return SIGMOID.result_shape(t1_shape)
    elif op == OP.RELU:
        return RELU.result_shape(t1_shape)
    elif op == OP.LEAKYRELU:
        return LEAKYRELU.result_shape(t1_shape)
    elif op == OP.TANH:
        return TANH.result_shape(t1_shape)
    elif op == OP.TRANSPOSE:
        return TRANSPOSE.result_shape(t1_shape, attributes)
    elif op == OP.MAXPOOL2D:
        return MAXPOOL2D.result_shape(t1_shape, attributes)
    elif op == OP.AVGPOOL2D:
        return AVGPOOL2D.result_shape(t1_shape, attributes)
    elif op == OP.CLIP:
        return CLIP.result_shape(t1_shape)
    elif op == OP.SQUEEZE:
        return SQUEEZE.result_shape(t1_shape, attributes)
    elif op == OP.UNSQUEEZE:
        return UNSQUEEZE.result_shape(t1_shape, attributes)
    elif op == OP.SLICE:
        return SLICE.result_shape(t1_shape, attributes)
    elif op == OP.CAST:
        return CAST.result_shape(t1_shape)
    elif op == OP.SILU:
        return SILU.result_shape(t1_shape)
    elif op == OP.GELU:
        return GELU.result_shape(t1_shape)
    elif op == OP.ELU:
        return ELU.result_shape(t1_shape)
    elif op == OP.MISH:
        return MISH.result_shape(t1_shape)
    elif op == OP.HARDSWISH:
        return HARDSWISH.result_shape(t1_shape)
    elif op == OP.DROPOUT:
        return DROPOUT.result_shape(t1_shape)
    elif op == OP.ROPE:
        return ROPE.result_shape(t1_shape)
    elif op == OP.CAUSAL_MASK:
        return CAUSAL_MASK.result_shape(t1_shape)
    elif op == OP.FUSED_SOFTMAX:
        return FUSED_SOFTMAX.result_shape(t1_shape)
    else:
        print("[ERROR] Operator not found.")
        return TensorShape(-1)


def static_result_dtype(
    op: OP, operands: VariadicList[Symbol, ...], attributes: AttributeVector
) -> DType:
    """Resolve output DType for an operator node."""
    if op == OP.CAST:
        return attributes["dtype"].value().to_dtype()
    return operands[0].dtype


def static_result_shape(
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    attributes: AttributeVector,
) -> TensorShape:
    """Static result shape for binary operators."""
    if op == OP.ADD:
        return ADD.result_shape(t1_shape, t2_shape)
    elif op == OP.SUB:
        return SUB.result_shape(t1_shape, t2_shape)
    elif op == OP.MUL:
        return MUL.result_shape(t1_shape, t2_shape)
    elif op == OP.DIV:
        return DIV.result_shape(t1_shape, t2_shape)
    elif op == OP.POW:
        return POW.result_shape(t1_shape, t2_shape)
    elif op == OP.DOT:
        return DOT.result_shape(t1_shape, t2_shape, attributes)
    elif op == OP.EMBEDDING:
        return EMBEDDING.result_shape(t1_shape, t2_shape)
    elif op == OP.CROSS_ENTROPY_IDX:
        return CROSS_ENTROPY_IDX.result_shape(t1_shape, t2_shape)
    elif op == OP.L1_LOSS:
        return L1_LOSS.result_shape(t1_shape, t2_shape)
    elif op == OP.HUBER_LOSS:
        return HUBER_LOSS.result_shape(t1_shape, t2_shape)
    elif op == OP.BCE_WITH_LOGITS:
        return BCE_WITH_LOGITS.result_shape(t1_shape, t2_shape)
    elif op == OP.RMSNORM:
        return RMSNORM.result_shape(t1_shape, t2_shape)
    else:
        print("[ERROR] Operator not found.")
        return TensorShape(-1, -1)


def static_result_shape(
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    t3_shape: TensorShape,
    attributes: AttributeVector,
) -> TensorShape:
    """Static result shape for ternary operators."""
    if op == OP.CONV2D:
        return CONV2D.result_shape(t1_shape, t2_shape, t3_shape, attributes)
    elif op == OP.FMA:
        return FMA.result_shape(t1_shape, t2_shape, t3_shape)
    elif op == OP.LAYERNORM:
        return LAYERNORM.result_shape(t1_shape, t2_shape, t3_shape)
    elif op == OP.GROUPNORM:
        return GROUPNORM.result_shape(t1_shape, t2_shape, t3_shape, attributes)
    elif op == OP.CONVTRANSPOSE2D:
        return CONVTRANSPOSE2D.result_shape(
            t1_shape, t2_shape, t3_shape, attributes
        )
    elif op == OP.DOT_ADD:
        return DOT_ADD.result_shape(t1_shape, t2_shape, t3_shape, attributes)
    elif op == OP.ADD_RMSNORM:
        return ADD_RMSNORM.result_shape(t1_shape, t2_shape, t3_shape)
    else:
        print("[ERROR] Operator not found.")
        return TensorShape(-1, -1)


def dynamic_result_shape(
    op: OP,
    operand: Symbol,
    attributes: AttributeVector,
) -> List[TensorShape]:
    """Static result shape for single-operand dynamic operators."""
    var input_shapes: List[TensorShape] = [operand.shape]

    if op == OP.CONCAT:
        return CONCAT.result_shape(input_shapes, attributes)
    elif op == OP.SPLIT:
        return SPLIT.result_shape(input_shapes, attributes)
    else:
        print("[ERROR] Operator not found.")
        var res: List[TensorShape] = [TensorShape(-1)]
        return res^


def dynamic_result_shape(
    op: OP,
    operands: VariadicList[Symbol, ...],
    attributes: AttributeVector,
) -> List[TensorShape]:
    """Static result shape for dynamic operators."""
    var input_shapes = List[TensorShape]()
    for operand in operands:
        input_shapes.append(operand.shape)

    if op == OP.CONCAT:
        return CONCAT.result_shape(input_shapes, attributes)
    elif op == OP.SPLIT:
        return SPLIT.result_shape(input_shapes, attributes)
    else:
        print("[ERROR] Operator not found.")
        var res: List[TensorShape] = [TensorShape(-1)]
        return res^


def forward_op[
    dt: DType, //, op: OP, t1_shape: TensorShape, attributes: AttributeVector
](res: MutTensorView[dt, _], t1: ImmTensorView[dt, _]):
    """Forward pass for unary operators."""
    comptime if op == OP.EXP:
        comptime if dt.is_floating_point():
            EXP.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.EXP requires floating-point dtype, got {dt}"
    elif op == OP.ABS:
        comptime if dt.is_numeric():
            ABS.forward[t1_shape](res, t1)
        else:
            comptime assert False, t"OP.ABS requires numeric dtype, got {dt}"
    elif op == OP.LOG:
        comptime if dt.is_floating_point():
            LOG.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.LOG requires floating-point dtype, got {dt}"
    elif op == OP.SUM:
        SUM.forward[t1_shape, attributes](res, t1)
    elif op == OP.MEAN:
        comptime if dt.is_floating_point():
            MEAN.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.MEAN requires floating-point dtype, got {dt}"
    elif op == OP.MAX:
        MAX.forward[t1_shape, attributes](res, t1)
    elif op == OP.FLATTEN:
        FLATTEN.forward[t1_shape](res, t1)
    elif op == OP.RESHAPE:
        RESHAPE.forward[t1_shape](res, t1)
    elif op == OP.SIGMOID:
        comptime if dt.is_floating_point():
            SIGMOID.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.SIGMOID requires floating-point dtype, got {dt}"
    elif op == OP.RELU:
        RELU.forward[t1_shape](res, t1)
    elif op == OP.LEAKYRELU:
        comptime if dt.is_floating_point():
            LEAKYRELU.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.LEAKYRELU requires floating-point dtype, got {dt}"
    elif op == OP.TANH:
        comptime if dt.is_floating_point():
            TANH.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.TANH requires floating-point dtype, got {dt}"
    elif op == OP.TRANSPOSE:
        TRANSPOSE.forward[t1_shape, attributes](res, t1)
    elif op == OP.MAXPOOL2D:
        MAXPOOL2D.forward[t1_shape, attributes](res, t1)
    elif op == OP.AVGPOOL2D:
        comptime if dt.is_floating_point():
            AVGPOOL2D.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.AVGPOOL2D requires floating-point dtype, got {dt}"
    elif op == OP.CLIP:
        CLIP.forward[t1_shape, attributes](res, t1)
    elif op == OP.SQUEEZE:
        SQUEEZE.forward[t1_shape, attributes](res, t1)
    elif op == OP.UNSQUEEZE:
        UNSQUEEZE.forward[t1_shape, attributes](res, t1)
    elif op == OP.SLICE:
        SLICE.forward[t1_shape, attributes](res, t1)
    elif op == OP.SILU:
        comptime if dt.is_floating_point():
            SILU.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.SILU requires floating-point dtype, got {dt}"
    elif op == OP.GELU:
        comptime if dt.is_floating_point():
            GELU.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.GELU requires floating-point dtype, got {dt}"
    elif op == OP.ELU:
        comptime if dt.is_floating_point():
            ELU.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.ELU requires floating-point dtype, got {dt}"
    elif op == OP.MISH:
        comptime if dt.is_floating_point():
            MISH.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.MISH requires floating-point dtype, got {dt}"
    elif op == OP.HARDSWISH:
        comptime if dt.is_floating_point():
            HARDSWISH.forward[t1_shape](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.HARDSWISH requires floating-point dtype, got {dt}"
    elif op == OP.ROPE:
        comptime if dt.is_floating_point():
            ROPE.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.ROPE requires floating-point dtype, got {dt}"
    elif op == OP.CAUSAL_MASK:
        comptime if dt.is_floating_point():
            CAUSAL_MASK.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.CAUSAL_MASK requires floating-point dtype, got {dt}"
    elif op == OP.FUSED_SOFTMAX:
        comptime if dt.is_floating_point():
            FUSED_SOFTMAX.forward[t1_shape, attributes](res, t1)
        else:
            comptime assert (
                False
            ), t"OP.FUSED_SOFTMAX requires floating-point dtype, got {dt}"
    else:
        print("[ERROR] Operator not found.")


def forward_op[
    dt: DType,
    //,
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    attributes: AttributeVector,
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
):
    """Forward pass for binary operators."""
    comptime if op == OP.ADD:
        ADD.forward[t1_shape, t2_shape](res, t1, t2)
    elif op == OP.SUB:
        SUB.forward[t1_shape, t2_shape](res, t1, t2)
    elif op == OP.MUL:
        MUL.forward[t1_shape, t2_shape](res, t1, t2)
    elif op == OP.DIV:
        comptime if dt.is_floating_point():
            DIV.forward[t1_shape, t2_shape](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.DIV requires floating-point dtype, got {dt}"
    elif op == OP.POW:
        comptime if dt.is_floating_point():
            POW.forward[t1_shape, t2_shape](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.POW requires floating-point dtype, got {dt}"
    elif op == OP.DOT:
        DOT.forward[t1_shape, t2_shape, attributes](res, t1, t2)
    elif op == OP.RMSNORM:
        comptime if dt.is_floating_point():
            RMSNORM.forward[t1_shape, t2_shape, attributes](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.RMSNORM requires floating-point dtype, got {dt}"
    elif op == OP.L1_LOSS:
        comptime if dt.is_floating_point():
            L1_LOSS.forward[t1_shape, t2_shape](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.L1_LOSS requires floating-point dtype, got {dt}"
    elif op == OP.HUBER_LOSS:
        comptime if dt.is_floating_point():
            HUBER_LOSS.forward[t1_shape, t2_shape, attributes](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.HUBER_LOSS requires floating-point dtype, got {dt}"
    elif op == OP.BCE_WITH_LOGITS:
        comptime if dt.is_floating_point():
            BCE_WITH_LOGITS.forward[t1_shape, t2_shape](res, t1, t2)
        else:
            comptime assert (
                False
            ), t"OP.BCE_WITH_LOGITS requires floating-point dtype, got {dt}"
    else:
        print("[ERROR] Operator not found.")


def forward_op[
    dt: DType,
    //,
    op: OP,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    t3_shape: TensorShape,
    attributes: AttributeVector,
](
    res: MutTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    t3: ImmTensorView[dt, _],
):
    """Forward pass for ternary operators."""
    comptime if op == OP.CONV2D:
        comptime if dt.is_floating_point():
            CONV2D.forward[t1_shape, t2_shape, t3_shape, attributes](
                res, t1, t2, t3
            )
        else:
            comptime assert (
                False
            ), t"OP.CONV2D requires floating-point dtype, got {dt}"
    elif op == OP.FMA:
        FMA.forward[t1_shape, t2_shape, t3_shape](res, t1, t2, t3)
    elif op == OP.LAYERNORM:
        comptime if dt.is_floating_point():
            LAYERNORM.forward[t1_shape, t2_shape, t3_shape, attributes](
                res, t1, t2, t3
            )
        else:
            comptime assert (
                False
            ), t"OP.LAYERNORM requires floating-point dtype, got {dt}"
    elif op == OP.GROUPNORM:
        comptime if dt.is_floating_point():
            GROUPNORM.forward[t1_shape, t2_shape, t3_shape, attributes](
                res, t1, t2, t3
            )
        else:
            comptime assert (
                False
            ), t"OP.GROUPNORM requires floating-point dtype, got {dt}"
    elif op == OP.CONVTRANSPOSE2D:
        comptime if dt.is_floating_point():
            CONVTRANSPOSE2D.forward[t1_shape, t2_shape, t3_shape, attributes](
                res, t1, t2, t3
            )
        else:
            comptime assert (
                False
            ), t"OP.CONVTRANSPOSE2D requires floating-point dtype, got {dt}"
    elif op == OP.DOT_ADD:
        DOT_ADD.forward[t1_shape, t2_shape, t3_shape, attributes](
            res, t1, t2, t3
        )
    else:
        print("[ERROR] Operator not found.")


def forward_op[
    dt: DType,
    op: OP,
    attributes: AttributeVector,
](inputs: List[Symbol], outputs: List[Symbol], mut parameters: Parameters,):
    """Forward pass for dynamic operators."""
    comptime if op == OP.CONCAT:
        CONCAT.forward[dt, attributes](inputs, outputs, parameters)
    elif op == OP.SPLIT:
        SPLIT.forward[dt, attributes](inputs, outputs, parameters)
    else:
        print("[ERROR] Operator not found.")


def backward_op[
    dt: DType,
    //,
    tensor_id: Int,
    op: OP,
    ug_shape: TensorShape,
    t1_shape: TensorShape,
    attributes: AttributeVector,
](
    ug: ImmTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    grad: MutTensorView[dt, _],
):
    """Backward pass for unary operators."""
    comptime if op == OP.EXP:
        comptime if dt.is_floating_point():
            EXP.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.EXP requires floating-point dtype, got {dt}"
    elif op == OP.ABS:
        comptime if dt.is_signed() or dt.is_floating_point():
            ABS.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.ABS backward requires signed or float dtype, got {dt}"
    elif op == OP.LOG:
        comptime if dt.is_floating_point():
            LOG.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.LOG requires floating-point dtype, got {dt}"
    elif op == OP.SUM:
        SUM.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
    elif op == OP.MEAN:
        comptime if dt.is_floating_point():
            MEAN.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.MEAN requires floating-point dtype, got {dt}"
    elif op == OP.MAX:
        comptime if dt.is_floating_point():
            MAX.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.MAX backward requires floating-point dtype, got {dt}"
    elif op == OP.FLATTEN:
        FLATTEN.backward[ug_shape, t1_shape](ug, t1, grad)
    elif op == OP.RESHAPE:
        RESHAPE.backward[ug_shape, t1_shape](ug, t1, grad)
    elif op == OP.SIGMOID:
        comptime if dt.is_floating_point():
            SIGMOID.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.SIGMOID requires floating-point dtype, got {dt}"
    elif op == OP.RELU:
        RELU.backward[ug_shape, t1_shape](ug, t1, grad)
    elif op == OP.LEAKYRELU:
        comptime if dt.is_floating_point():
            LEAKYRELU.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.LEAKYRELU requires floating-point dtype, got {dt}"
    elif op == OP.TANH:
        comptime if dt.is_floating_point():
            TANH.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.TANH requires floating-point dtype, got {dt}"
    elif op == OP.TRANSPOSE:
        TRANSPOSE.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
    elif op == OP.MAXPOOL2D:
        MAXPOOL2D.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
    elif op == OP.AVGPOOL2D:
        comptime if dt.is_floating_point():
            AVGPOOL2D.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.AVGPOOL2D requires floating-point dtype, got {dt}"
    elif op == OP.CLIP:
        CLIP.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
    elif op == OP.SQUEEZE:
        SQUEEZE.backward[ug_shape, t1_shape](ug, t1, grad)
    elif op == OP.UNSQUEEZE:
        UNSQUEEZE.backward[ug_shape, t1_shape](ug, t1, grad)
    elif op == OP.SLICE:
        SLICE.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
    elif op == OP.SILU:
        comptime if dt.is_floating_point():
            SILU.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.SILU requires floating-point dtype, got {dt}"
    elif op == OP.GELU:
        comptime if dt.is_floating_point():
            GELU.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.GELU requires floating-point dtype, got {dt}"
    elif op == OP.ELU:
        comptime if dt.is_floating_point():
            ELU.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.ELU requires floating-point dtype, got {dt}"
    elif op == OP.MISH:
        comptime if dt.is_floating_point():
            MISH.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.MISH requires floating-point dtype, got {dt}"
    elif op == OP.HARDSWISH:
        comptime if dt.is_floating_point():
            HARDSWISH.backward[ug_shape, t1_shape](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.HARDSWISH requires floating-point dtype, got {dt}"
    elif op == OP.ROPE:
        comptime if dt.is_floating_point():
            ROPE.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.ROPE requires floating-point dtype, got {dt}"
    elif op == OP.CAUSAL_MASK:
        comptime if dt.is_floating_point():
            CAUSAL_MASK.backward[ug_shape, t1_shape, attributes](ug, t1, grad)
        else:
            comptime assert (
                False
            ), t"OP.CAUSAL_MASK requires floating-point dtype, got {dt}"
    else:
        print("[ERROR] Operator not found.")


def backward_op[
    dt: DType,
    //,
    tensor_id: Int,
    op: OP,
    ug_shape: TensorShape,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    attributes: AttributeVector,
](
    ug: ImmTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    grad: MutTensorView[dt, _],
):
    """Backward pass for binary operators."""
    comptime if op == OP.ADD:
        ADD.backward[tensor_id, ug_shape, t1_shape, t2_shape](ug, t1, t2, grad)
    elif op == OP.SUB:
        SUB.backward[tensor_id, ug_shape, t1_shape, t2_shape](ug, t1, t2, grad)
    elif op == OP.MUL:
        MUL.backward[tensor_id, ug_shape, t1_shape, t2_shape](ug, t1, t2, grad)
    elif op == OP.DIV:
        comptime if dt.is_floating_point():
            DIV.backward[tensor_id, ug_shape, t1_shape, t2_shape](
                ug, t1, t2, grad
            )
        else:
            comptime assert (
                False
            ), t"OP.DIV requires floating-point dtype, got {dt}"
    elif op == OP.POW:
        comptime if dt.is_floating_point():
            POW.backward[tensor_id, ug_shape, t1_shape, t2_shape](
                ug, t1, t2, grad
            )
        else:
            comptime assert (
                False
            ), t"OP.POW requires floating-point dtype, got {dt}"
    elif op == OP.DOT:
        DOT.backward[tensor_id, ug_shape, t1_shape, t2_shape, attributes](
            ug, t1, t2, grad
        )
    elif op == OP.RMSNORM:
        comptime if dt.is_floating_point():
            RMSNORM.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, attributes
            ](ug, t1, t2, grad)
        else:
            comptime assert (
                False
            ), t"OP.RMSNORM requires floating-point dtype, got {dt}"
    elif op == OP.L1_LOSS:
        comptime if dt.is_floating_point():
            L1_LOSS.backward[tensor_id, ug_shape, t1_shape, t2_shape](
                ug, t1, t2, grad
            )
        else:
            comptime assert (
                False
            ), t"OP.L1_LOSS requires floating-point dtype, got {dt}"
    elif op == OP.HUBER_LOSS:
        comptime if dt.is_floating_point():
            HUBER_LOSS.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, attributes
            ](ug, t1, t2, grad)
        else:
            comptime assert (
                False
            ), t"OP.HUBER_LOSS requires floating-point dtype, got {dt}"
    elif op == OP.BCE_WITH_LOGITS:
        comptime if dt.is_floating_point():
            BCE_WITH_LOGITS.backward[tensor_id, ug_shape, t1_shape, t2_shape](
                ug, t1, t2, grad
            )
        else:
            comptime assert (
                False
            ), t"OP.BCE_WITH_LOGITS requires floating-point dtype, got {dt}"
    else:
        print("[ERROR] Operator not found.")


def backward_op[
    dt: DType,
    //,
    tensor_id: Int,
    op: OP,
    ug_shape: TensorShape,
    t1_shape: TensorShape,
    t2_shape: TensorShape,
    t3_shape: TensorShape,
    attributes: AttributeVector,
](
    ug: ImmTensorView[dt, _],
    t1: ImmTensorView[dt, _],
    t2: ImmTensorView[dt, _],
    t3: ImmTensorView[dt, _],
    grad: MutTensorView[dt, _],
):
    """Backward pass for ternary operators."""
    comptime if op == OP.CONV2D:
        comptime if dt.is_floating_point():
            CONV2D.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, t3_shape, attributes
            ](ug, t1, t2, t3, grad)
        else:
            comptime assert (
                False
            ), t"OP.CONV2D requires floating-point dtype, got {dt}"
    elif op == OP.FMA:
        FMA.backward[tensor_id, ug_shape, t1_shape, t2_shape, t3_shape](
            ug, t1, t2, t3, grad
        )
    elif op == OP.LAYERNORM:
        comptime if dt.is_floating_point():
            LAYERNORM.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, t3_shape, attributes
            ](ug, t1, t2, t3, grad)
        else:
            comptime assert (
                False
            ), t"OP.LAYERNORM requires floating-point dtype, got {dt}"
    elif op == OP.GROUPNORM:
        comptime if dt.is_floating_point():
            GROUPNORM.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, t3_shape, attributes
            ](ug, t1, t2, t3, grad)
        else:
            comptime assert (
                False
            ), t"OP.GROUPNORM requires floating-point dtype, got {dt}"
    elif op == OP.CONVTRANSPOSE2D:
        comptime if dt.is_floating_point():
            CONVTRANSPOSE2D.backward[
                tensor_id, ug_shape, t1_shape, t2_shape, t3_shape, attributes
            ](ug, t1, t2, t3, grad)
        else:
            comptime assert (
                False
            ), t"OP.CONVTRANSPOSE2D requires floating-point dtype, got {dt}"
    elif op == OP.DOT_ADD:
        DOT_ADD.backward[
            tensor_id, ug_shape, t1_shape, t2_shape, t3_shape, attributes
        ](ug, t1, t2, t3, grad)
    else:
        print("[ERROR] Operator not found.")


def backward_op[
    dt: DType = dtype,
    //,
    input_id: Int,
    op: OP,
    attributes: AttributeVector,
](
    inputs: List[Symbol],
    outputs: List[Symbol],
    grad: MutTensorView[dt, _],
    mut parameters: Parameters,
):
    """Backward pass for dynamic operators."""
    comptime if op == OP.CONCAT:
        CONCAT.backward[input_id, attributes](inputs, outputs, grad, parameters)
    elif op == OP.SPLIT:
        SPLIT.backward[input_id, attributes](inputs, outputs, grad, parameters)
    else:
        print("[ERROR] Operator not found.")
