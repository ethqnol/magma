from magma import Graph, Symbol


def Dropout(mut g: Graph, inputs: Symbol, p: Float64 = 0.5) -> Symbol:
    """Apply inverted dropout with drop probability `p` during training.

    During evaluation (`model.eval()`), acts as the identity function.

    Args:
        g: Computation graph to append the dropout node to.
        inputs: Input floating-point tensor symbol.
        p: Probability of zeroing each element in `[0.0, 1.0]`.

    Returns:
        Output symbol with the same shape and dtype as `inputs`.
    """
    return g.dropout(inputs, p=p)
