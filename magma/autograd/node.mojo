from magma.autograd import Symbol
from magma.autograd.ops import OP

from .attributes import AttributeVector


struct Node(Copyable, Movable, Writable):
    var operator: OP
    var inputs: List[Symbol]
    var outputs: List[Symbol]
    var attributes: AttributeVector

    def __init__(
        out self,
        operator: OP,
        var inputs: List[Symbol],
        var outputs: List[Symbol],
        attributes: AttributeVector = AttributeVector(),
    ):
        self.operator = operator
        self.inputs = inputs^
        self.outputs = outputs^
        self.attributes = attributes

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.json())

    def json(self) -> String:
        var s: String = (
            '{"operator": "' + String(self.operator.name) + '", "inputs": ['
        )
        for i in range(len(self.inputs)):
            s += self.inputs[i].json()
            if i < len(self.inputs) - 1:
                s += ", "
        s += '], "outputs": ['
        for i in range(len(self.outputs)):
            s += self.outputs[i].json()
            if i < len(self.outputs) - 1:
                s += ", "
        s += '], "attributes": ['
        for i in range(len(self.attributes)):
            s += self.attributes[i].json()
            if i < len(self.attributes) - 1:
                s += ", "
        s += "]}"
        return s
