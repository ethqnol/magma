from std.time import monotonic as now
from std.utils.index import IndexList

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import Module, optim
from magma.utils.dataloader import DataLoader
from magma.utils.datasets import MNIST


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

    var y_true = g.input(TensorShape(batch_size, 10))
    var loss = F.cross_entropy(g, out, y_true)
    g.loss(loss)

    return g^


def main() raises:
    comptime num_epochs = 20
    comptime batch_size = 4
    comptime learning_rate = 1e-3

    comptime graph = create_CNN(batch_size)

    var model = nn.Model[graph]()
    var optimizer = optim.Adam[graph](model.parameters, lr=learning_rate)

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

    print("Training started/")
    var start = now()

    for epoch in range(num_epochs):
        var num_batches: Int = 0
        var epoch_loss: Float32 = 0.0
        var epoch_start = now()
        for batch in training_loader:
            # [ONE HOT ENCODING!]
            var labels_one_hot = Tensor[dtype](batch.labels.dim(0), 10)
            for bb in range(batch.labels.dim(0)):
                labels_one_hot[bb * 10 + Int(batch.labels[bb])] = 1.0

            # Forward pass
            var loss = model.forward(batch.data, labels_one_hot)[0]

            # Backward pass
            optimizer.zero_grad()
            model.backward()
            optimizer.step()

            epoch_loss += loss
            num_batches += 1

            print(
                "Epoch [",
                epoch + 1,
                "/",
                num_epochs,
                "],\t Step [",
                num_batches,
                "/",
                train_data.data.dim(0) // batch_size,
                "],\t Loss:",
                epoch_loss / Float32(num_batches),
            )

        print("Epoch time: ", Float64(now() - epoch_start) / 1e9, "seconds")

    print("Training finished: ", Float64(now() - start) / 1e9, "seconds")

    model.print_perf_metrics("ms", True)
