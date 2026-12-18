from ..graph import Graph
from .dce import (
    eliminate_dead_nodes_parts,
    run_compile_passes_parts,
    schedule_inference_first_parts,
    validate_graph_parts,
)
from .fusion import fuse_ops_parts
from .liveness import plan_activation_buffers_parts
from .types import CompileOptions, CompileStats


def validate_graph(g: Graph):
    """Validate `g`'s DAG ordering, SSA uniqueness, and symbol references."""
    validate_graph_parts(
        g.nodes,
        g.params,
        g.inputs,
        g.outputs,
        g.loss_out,
        g.symbol_count,
    )


def eliminate_dead_nodes(
    mut g: Graph, prune_unused_params: Bool = True
) -> Tuple[Int, Int]:
    """Prune nodes and unused parameters unreachable from `g`'s roots."""
    return eliminate_dead_nodes_parts(
        g.nodes,
        g.params,
        g.outputs,
        g.loss_out,
        g.symbol_count,
        prune_unused_params=prune_unused_params,
    )


def schedule_inference_first(mut g: Graph) -> Int:
    """Partition `g.outputs`-reachable nodes ahead of loss-only nodes."""
    return schedule_inference_first_parts(
        g.nodes, g.outputs, g.loss_out, g.symbol_count
    )


def fuse_ops(mut g: Graph) -> Int:
    """Apply compile-time operator fusion rewrites on `g`."""
    return fuse_ops_parts(
        g.nodes, g.params, g.outputs, g.loss_out, g.symbol_count
    )


def plan_activation_buffers(
    mut g: Graph, inference_only: Bool = False
) -> Tuple[Int, Int]:
    """Plan static buffer reuse on `g` and return `(reused, saved_bytes)`."""
    var plan = plan_activation_buffers_parts(
        g.nodes,
        g.params,
        g.inputs,
        g.outputs,
        g.loss_out,
        g.symbol_count,
        g.buffer_aliases,
        inference_only=inference_only,
    )
    return (plan[0] - plan[1], plan[2] - plan[3])


def run_compile_passes(
    mut g: Graph, options: CompileOptions = CompileOptions()
) -> CompileStats:
    """Run compilation passes on `g` and return updated `CompileStats`."""
    var stats = run_compile_passes_parts(
        g.nodes,
        g.params,
        g.inputs,
        g.outputs,
        g.loss_out,
        g.symbol_count,
        g.buffer_aliases,
        options,
    )
    g.compile_stats = stats
    return stats
