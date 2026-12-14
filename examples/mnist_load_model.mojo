from std.time import monotonic as now
from std.utils.index import IndexList

import magma.nn as nn
import magma.nn.functional as F
from magma import Tensor, TensorShape
from magma import Graph, Symbol, OP, dtype
from magma.nn import Module
from magma.utils.datasets import MNIST
from magma.utils.dataloader import DataLoader
from magma.autograd.attributes import AttributeVector, Attribute


struct CNN(Copyable, Module, Movable):
    var conv1: nn.Conv2d
    var pool1: nn.MaxPool2d
    var conv2: nn.Conv2d
    var pool2: nn.MaxPool2d
    var out: nn.Linear

    def __init__(out self):
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=IndexList[2](5, 5),
            padding=IndexList[2](2, 2),
        )
        self.pool1 = nn.MaxPool2d(kernel_size=IndexList[2](2, 2))
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=IndexList[2](5, 5),
            padding=IndexList[2](2, 2),
        )
        self.pool2 = nn.MaxPool2d(kernel_size=IndexList[2](2, 2))
        self.out = nn.Linear(32 * 7 * 7, 10)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = self.pool1(g, F.relu(g, self.conv1(g, x)))
        h = self.pool2(g, F.relu(g, self.conv2(g, h)))
        var flat = g.op(
            OP.RESHAPE,
            h,
            attributes=AttributeVector(
                Attribute(
                    "shape",
                    TensorShape(
                        h.shape[0], h.shape[1] * h.shape[2] * h.shape[3]
                    ),
                )
            ),
        )
        return self.out(g, flat)


def create_CNN(batch_size: Int) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(batch_size, 1, 28, 28))

    var net = CNN()
    var out = net(g, x)
    g.out(out)

    return g^


def main() raises:
    comptime batch_size = 4
    comptime graph = create_CNN(batch_size)

    var model = nn.Model[graph]()
    model.load_model_data("./examples/data/mnist_torch.onnx")

    print("Loading data ...")
    var train_data: MNIST
    try:
        train_data = MNIST(file_path="./examples/data/mnist_test_small.csv")
    except e:
        print("Could not load data")
        print(e)
        return

    var training_loader = DataLoader(
        data=train_data.data, labels=train_data.labels, batch_size=batch_size
    )

    # Testing
    print("Testing started")
    var start = now()

    var correct = 0
    for batch in training_loader:
        var output = model.inference(batch.data)[0].copy()

        def argmax(tensor: Tensor[dtype], dim: Int) -> Tensor[dtype]:
            var result = Tensor[dtype](tensor.dim(0))
            for i in range(tensor.dim(0)):
                var max_val = tensor[i * 10]
                var max_idx = 0
                for j in range(1, 10):
                    if tensor[i * 10 + j] > max_val:
                        max_val = tensor[i * 10 + j]
                        max_idx = j
                result[i] = Scalar[dtype](max_idx)

            return result^

        var pred = argmax(output, dim=1)

        for i in range(batch.labels.dim(0)):
            if pred[i] == batch.labels[i]:
                correct += 1

    print(
        "Accuracy: ",
        Float64(correct) / Float64(train_data.data.dim(0)) * 100,
        "%",
    )
    print("Testing finished: ", Float64(now() - start) / 1e9, "seconds")

    model.export_model("./output_model.onnx")
