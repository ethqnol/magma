struct CompileOptions(Equatable, TrivialRegisterPassable, Writable):
    """Configuration flags controlling `Graph.compile()` optimization passes."""

    var validate: Bool
    """Validate graph DAG, SSA, and symbol-table invariants before/after."""
    var eliminate_dead_nodes: Bool
    """Prune nodes unreachable from declared `outputs` and `loss_out`."""
    var prune_unused_params: Bool
    """Remove parameter entries that are no longer referenced by live nodes."""
    var schedule_inference_first: Bool
    """Partition inference-reachable nodes ahead of loss-only nodes."""

    def __init__(
        out self,
        validate: Bool = True,
        eliminate_dead_nodes: Bool = True,
        prune_unused_params: Bool = True,
        schedule_inference_first: Bool = True,
    ):
        """Construct compile pass options with all passes enabled by default."""
        self.validate = validate
        self.eliminate_dead_nodes = eliminate_dead_nodes
        self.prune_unused_params = prune_unused_params
        self.schedule_inference_first = schedule_inference_first

    def __eq__(self, other: Self) -> Bool:
        return (
            self.validate == other.validate
            and self.eliminate_dead_nodes == other.eliminate_dead_nodes
            and self.prune_unused_params == other.prune_unused_params
            and self.schedule_inference_first == other.schedule_inference_first
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the compile options."""
        writer.write(
            "CompileOptions(validate=",
            self.validate,
            ", dce=",
            self.eliminate_dead_nodes,
            ", prune_params=",
            self.prune_unused_params,
            ", inference_first=",
            self.schedule_inference_first,
            ")",
        )


struct CompileStats(Equatable, TrivialRegisterPassable, Writable):
    """Summary metrics recorded by `Graph.compile()`."""

    var compiled: Bool
    """Whether `Graph.compile()` has been run on this graph."""
    var nodes_before: Int
    """Node count prior to running optimization passes."""
    var nodes_after: Int
    """Node count remaining after running optimization passes."""
    var removed_nodes: Int
    """Number of dead nodes eliminated (`nodes_before - nodes_after`)."""
    var params_before: Int
    """Parameter entry count prior to compilation."""
    var params_after: Int
    """Parameter entry count remaining after compilation."""
    var removed_params: Int
    """Number of unused parameter entries pruned."""
    var inference_nodes: Int
    """Number of nodes in the forward-inference prefix (`g.outputs`)."""

    def __init__(
        out self,
        compiled: Bool = False,
        nodes_before: Int = 0,
        nodes_after: Int = 0,
        removed_nodes: Int = 0,
        params_before: Int = 0,
        params_after: Int = 0,
        removed_params: Int = 0,
        inference_nodes: Int = 0,
    ):
        """Construct compile statistics (defaults to uncompiled zeros)."""
        self.compiled = compiled
        self.nodes_before = nodes_before
        self.nodes_after = nodes_after
        self.removed_nodes = removed_nodes
        self.params_before = params_before
        self.params_after = params_after
        self.removed_params = removed_params
        self.inference_nodes = inference_nodes

    def __eq__(self, other: Self) -> Bool:
        return (
            self.compiled == other.compiled
            and self.nodes_before == other.nodes_before
            and self.nodes_after == other.nodes_after
            and self.removed_nodes == other.removed_nodes
            and self.params_before == other.params_before
            and self.params_after == other.params_after
            and self.removed_params == other.removed_params
            and self.inference_nodes == other.inference_nodes
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a human-readable summary of compilation statistics."""
        writer.write(
            "CompileStats(compiled=",
            self.compiled,
            ", nodes=",
            self.nodes_before,
            "->",
            self.nodes_after,
            ", removed_nodes=",
            self.removed_nodes,
            ", params=",
            self.params_before,
            "->",
            self.params_after,
            ", inference_nodes=",
            self.inference_nodes,
            ")",
        )
