from std.math import sin
from std.random import rand
from std.time import monotonic as now

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape, dtype
from magma.nn import Module, optim
from magma.utils.tensorutils import fill


struct SimpleNN(Copyable, Module, Movable):
    var fc1: nn.Linear
    var fc2: nn.Linear
    var fc3: nn.Linear

    def __init__(out self, n_inputs: Int, n_outputs: Int):
        self.fc1 = nn.Linear(n_inputs, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, n_outputs)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = F.relu(g, self.fc1(g, x))
        h = F.relu(g, self.fc2(g, h))
        return self.fc3(g, h)


def create_simple_nn(batch_size: Int, n_inputs: Int, n_outputs: Int) -> Graph:
    var g = Graph()

    var x = g.input(TensorShape(batch_size, n_inputs))
    var y_true = g.input(TensorShape(batch_size, n_outputs))

    var net = SimpleNN(n_inputs, n_outputs)
    var y_pred = net(g, x)
    g.out(y_pred)

    var loss = F.mse_loss(g, y_pred, y_true)
    g.loss(loss)

    g.compile()

    return g^


def main() raises:
    comptime batch_size = 32
    comptime n_inputs = 1
    comptime n_outputs = 1
    comptime learning_rate = 0.01

    comptime epochs = 20000

    comptime graph = create_simple_nn(batch_size, n_inputs, n_outputs)

    var model = nn.Model[graph]()
    var optimizer = optim.Adam[graph](model.parameters, lr=learning_rate)

    var x_data = Tensor[dtype](batch_size, n_inputs)
    var y_data = Tensor[dtype](batch_size, n_outputs)

    print("Training started")
    var start = now()
    for i in range(epochs):
        rand(x_data.data(), x_data.num_elements())

        for j in range(batch_size):
            x_data[j] = x_data[j] * 2 - 1
            y_data[j] = sin(x_data[j])

        var out = model.forward(x_data, y_data)[0]

        if (i + 1) % 1000 == 0:
            print("[", i + 1, "/", epochs, "] \tLoss: ", out)

        optimizer.zero_grad()
        model.backward()
        optimizer.step()

    print("Training finished: ", Float64(now() - start) / 1e9, "seconds")
