struct CompileOptions(Equatable, TrivialRegisterPassable, Writable):
    """Configuration flags controlling `Graph.compile()` passes."""

    var validate: Bool
    """Validate graph DAG, SSA, and symbol-table invariants before/after."""
    var eliminate_dead_nodes: Bool
    """Prune nodes unreachable from declared `outputs` and `loss_out`."""
    var prune_unused_params: Bool
    """Remove parameter entries that are no longer referenced by live nodes."""
    var schedule_inference_first: Bool
    """Partition inference-reachable nodes ahead of loss-only nodes."""
    var reuse_buffers: Bool
    """Enable static activation buffer liveness analysis and slot reuse."""
    var inference_only: Bool
    """Skip backward buffer pinning and grad allocation for inference."""
    var fuse_ops: Bool
    """Fuse supported operator patterns (`DOT+ADD`, softmax, `ADD+Norm`)."""

    def __init__(
        out self,
        validate: Bool = True,
        eliminate_dead_nodes: Bool = True,
        prune_unused_params: Bool = True,
        schedule_inference_first: Bool = True,
        reuse_buffers: Bool = True,
        inference_only: Bool = False,
        fuse_ops: Bool = True,
    ):
        """Construct compile pass options with safe defaults enabled."""
        self.validate = validate
        self.eliminate_dead_nodes = eliminate_dead_nodes
        self.prune_unused_params = prune_unused_params
        self.schedule_inference_first = schedule_inference_first
        self.reuse_buffers = reuse_buffers
        self.inference_only = inference_only
        self.fuse_ops = fuse_ops

    def __eq__(self, other: Self) -> Bool:
        return (
            self.validate == other.validate
            and self.eliminate_dead_nodes == other.eliminate_dead_nodes
            and self.prune_unused_params == other.prune_unused_params
            and self.schedule_inference_first == other.schedule_inference_first
            and self.reuse_buffers == other.reuse_buffers
            and self.inference_only == other.inference_only
            and self.fuse_ops == other.fuse_ops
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
            ", reuse_buffers=",
            self.reuse_buffers,
            ", inference_only=",
            self.inference_only,
            ", fuse_ops=",
            self.fuse_ops,
            ")",
        )


struct CompileStats(Equatable, TrivialRegisterPassable, Writable):
    """Summary metrics recorded by `Graph.compile()`."""

    var compiled: Bool
    """Whether `Graph.compile()` has been run on this graph."""
    var inference_only: Bool
    """Whether compiled for inference only (no backward grad buffers)."""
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
    var activation_slots_before: Int
    """Activation slot count prior to liveness-based buffer reuse."""
    var activation_slots_after: Int
    """Activation slot count remaining after buffer reuse."""
    var reused_buffers: Int
    """Number of activation buffers aliased onto reused slots."""
    var activation_bytes_before: Int
    """Total activation buffer bytes prior to buffer reuse."""
    var activation_bytes_after: Int
    """Total activation buffer bytes remaining after buffer reuse."""
    var fused_ops: Int
    """Number of operator fusion rewrites applied during compilation."""

    def __init__(
        out self,
        compiled: Bool = False,
        inference_only: Bool = False,
        nodes_before: Int = 0,
        nodes_after: Int = 0,
        removed_nodes: Int = 0,
        params_before: Int = 0,
        params_after: Int = 0,
        removed_params: Int = 0,
        inference_nodes: Int = 0,
        activation_slots_before: Int = 0,
        activation_slots_after: Int = 0,
        reused_buffers: Int = 0,
        activation_bytes_before: Int = 0,
        activation_bytes_after: Int = 0,
        fused_ops: Int = 0,
    ):
        """Construct compile statistics (defaults to uncompiled zeros)."""
        self.compiled = compiled
        self.inference_only = inference_only
        self.nodes_before = nodes_before
        self.nodes_after = nodes_after
        self.removed_nodes = removed_nodes
        self.params_before = params_before
        self.params_after = params_after
        self.removed_params = removed_params
        self.inference_nodes = inference_nodes
        self.activation_slots_before = activation_slots_before
        self.activation_slots_after = activation_slots_after
        self.reused_buffers = reused_buffers
        self.activation_bytes_before = activation_bytes_before
        self.activation_bytes_after = activation_bytes_after
        self.fused_ops = fused_ops

    def __eq__(self, other: Self) -> Bool:
        return (
            self.compiled == other.compiled
            and self.inference_only == other.inference_only
            and self.nodes_before == other.nodes_before
            and self.nodes_after == other.nodes_after
            and self.removed_nodes == other.removed_nodes
            and self.params_before == other.params_before
            and self.params_after == other.params_after
            and self.removed_params == other.removed_params
            and self.inference_nodes == other.inference_nodes
            and self.activation_slots_before == other.activation_slots_before
            and self.activation_slots_after == other.activation_slots_after
            and self.reused_buffers == other.reused_buffers
            and self.activation_bytes_before == other.activation_bytes_before
            and self.activation_bytes_after == other.activation_bytes_after
            and self.fused_ops == other.fused_ops
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a human-readable summary of compilation statistics."""
        writer.write(
            "CompileStats(compiled=",
            self.compiled,
            ", inference_only=",
            self.inference_only,
            ", nodes=",
            self.nodes_before,
            "->",
            self.nodes_after,
            ", removed_nodes=",
            self.removed_nodes,
            ", fused=",
            self.fused_ops,
            ", params=",
            self.params_before,
            "->",
            self.params_after,
            ", inference_nodes=",
            self.inference_nodes,
            ", act_slots=",
            self.activation_slots_before,
            "->",
            self.activation_slots_after,
            ", act_bytes=",
            self.activation_bytes_before,
            "->",
            self.activation_bytes_after,
            ")",
        )
