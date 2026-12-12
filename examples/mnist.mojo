from std.time import monotonic as now
from std.utils.index import IndexList

import magma.nn as nn
from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn import optim
from magma.utils.dataloader import DataLoader
from magma.utils.datasets import MNIST


def create_CNN(batch_size: Int) -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(batch_size, 1, 28, 28))

    var x1 = nn.Conv2d(
        g,
        x,
        out_channels=16,
        kernel_size=IndexList[2](5, 5),
        padding=IndexList[2](2, 2),
    )
    var x2 = nn.ReLU(g, x1)
    var x3 = nn.MaxPool2d(g, x2, kernel_size=IndexList[2](2, 2))
    var x4 = nn.Conv2d(
        g,
        x3,
        out_channels=32,
        kernel_size=IndexList[2](5, 5),
        padding=IndexList[2](2, 2),
    )
    var x5 = nn.ReLU(g, x4)
    var x6 = nn.MaxPool2d(g, x5, kernel_size=IndexList[2](2, 2))
    var x7 = g.op(
        OP.RESHAPE,
        x6,
        attributes=AttributeVector(
            Attribute(
                "shape",
                TensorShape(
                    x6.shape[0], x6.shape[1] * x6.shape[2] * x6.shape[3]
                ),
            )
        ),
    )
    var out = nn.Linear(g, x7, n_outputs=10)
    g.out(out)

    var y_true = g.input(TensorShape(batch_size, 10))
    var loss = nn.CrossEntropyLoss(g, out, y_true)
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
