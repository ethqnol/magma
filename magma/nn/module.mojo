from magma import Graph, Symbol


trait Module(Copyable, Movable):
    """Base trait for composable compile-time graph-building modules.

    Implement `forward(mut self, mut g: Graph, x: Symbol) -> Symbol` on custom
    model or layer structs to trace computation into a static `Graph` while
    preserving parameter state for weight sharing and nested composition.
    """

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        """Trace this module's computation into `g` for input `x`.

        Args:
            g: Computation graph to append nodes and parameters to.
            x: Input tensor symbol.

        Returns:
            Output tensor symbol produced by this module.
        """
        ...

    def __call__(mut self, mut g: Graph, x: Symbol) -> Symbol:
        """Invoke `self.forward(g, x)`."""
        return self.forward(g, x)
