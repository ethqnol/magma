from std.time import monotonic as now

import magma.nn as nn
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.nn import optim
from magma.utils.dataloader import DataLoader
from magma.utils.datasets import BostonHousing


def linear_regression(batch_size: Int, n_inputs: Int, n_outputs: Int) -> Graph:
    var g = Graph()

    var x = g.input(TensorShape(batch_size, n_inputs))
    var y_true = g.input(TensorShape(batch_size, n_outputs))

    var y_pred = nn.Linear(g, x, n_outputs)
    g.out(y_pred)

    var loss = nn.MSELoss(g, y_pred, y_true)
    g.loss(loss)

    return g^


def main() raises:
    # Train Parameters
    comptime batch_size = 32
    comptime num_epochs = 200
    comptime learning_rate = 0.02

    comptime graph = linear_regression(batch_size, 13, 1)

    var model = nn.Model[graph]()
    var optimizer = optim.Adam[graph](model.parameters, lr=learning_rate)

    # Batchwise data loader
    print("Loading data...")
    var train_data: BostonHousing
    try:
        train_data = BostonHousing(file_path="./examples/data/housing.csv")
    except e:
        print("Could not load data:", e)
        return

    var training_loader = DataLoader(
        data=train_data.data, labels=train_data.labels, batch_size=batch_size
    )

    print("Training started.")
    var start = now()
    for epoch in range(num_epochs):
        var num_batches: Int = 0
        var epoch_loss: Float32 = 0.0
        for batch in training_loader:
            # Forward pass
            var loss = model.forward(batch.data, batch.labels)[0]

            # Backward pass
            optimizer.zero_grad()
            model.backward()
            optimizer.step()

            epoch_loss += loss
            num_batches += 1

        print(
            "Epoch: [",
            epoch + 1,
            "/",
            num_epochs,
            "] \t Avg loss per epoch:",
            epoch_loss / Float32(num_batches),
        )

    print("Training finished: ", Float64(now() - start) / 1e9, "seconds")
