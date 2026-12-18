from std.os import abort

from ..node import Node
from ..params import ParamDict
from ..symbol import Symbol
from .fusion import fuse_ops_parts
from .liveness import (
    count_activation_slots_and_bytes,
    plan_activation_buffers_parts,
    validate_buffer_aliases_parts,
)
from .types import CompileOptions, CompileStats


def validate_graph_parts(
    nodes: List[Node],
    params: ParamDict,
    inputs: List[Symbol],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
):
    """Validate DAG topological order, SSA uniqueness, and symbol bounds."""
    var n_syms = Int(symbol_count)
    var defined = List[Bool](length=n_syms, fill=False)

    if len(params.symbols) != len(params.values):
        abort(
            "Graph validation failed: ParamDict symbols/values length mismatch"
        )

    for i in range(len(inputs)):
        var sid = Int(inputs[i].name)
        if sid < 0 or sid >= n_syms:
            abort("Graph validation failed: input symbol ID out of range")
        if defined[sid]:
            abort("Graph validation failed: duplicate input symbol ID")
        defined[sid] = True

    for i in range(len(params.symbols)):
        var sid = Int(params.symbols[i].name)
        if sid < 0 or sid >= n_syms:
            abort("Graph validation failed: param symbol ID out of range")
        if defined[sid]:
            abort("Graph validation failed: duplicate param symbol ID")
        defined[sid] = True

    for i in range(len(nodes)):
        ref node = nodes[i]
        for j in range(len(node.inputs)):
            var iid = Int(node.inputs[j].name)
            if iid < 0 or iid >= n_syms or not defined[iid]:
                abort(
                    "Graph validation failed: node "
                    + String(i)
                    + " ("
                    + String(node.operator.name)
                    + ") references undefined input symbol "
                    + String(iid)
                )
        for j in range(len(node.outputs)):
            var oid = Int(node.outputs[j].name)
            if oid < 0 or oid >= n_syms:
                abort(
                    "Graph validation failed: node "
                    + String(i)
                    + " output symbol ID out of range"
                )
            if defined[oid]:
                abort(
                    "Graph validation failed: duplicate definition of symbol "
                    + String(oid)
                )
            defined[oid] = True

    for i in range(len(outputs)):
        var sid = Int(outputs[i].name)
        if sid < 0 or sid >= n_syms or not defined[sid]:
            abort("Graph validation failed: graph output symbol is undefined")

    if loss_out:
        var lid = Int(loss_out.value().name)
        if lid < 0 or lid >= n_syms or not defined[lid]:
            abort("Graph validation failed: graph loss symbol is undefined")


def eliminate_dead_nodes_parts(
    mut nodes: List[Node],
    mut params: ParamDict,
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
    prune_unused_params: Bool = True,
) -> Tuple[Int, Int]:
    """Prune nodes and optional params unreachable from `outputs`/`loss_out`."""
    if len(outputs) == 0 and not loss_out:
        return (0, 0)

    var n_syms = Int(symbol_count)
    var live_sym = List[Bool](length=n_syms, fill=False)

    for i in range(len(outputs)):
        var sid = Int(outputs[i].name)
        if sid >= 0 and sid < n_syms:
            live_sym[sid] = True

    if loss_out:
        var lid = Int(loss_out.value().name)
        if lid >= 0 and lid < n_syms:
            live_sym[lid] = True

    var n_nodes = len(nodes)
    var live_node = List[Bool](length=n_nodes, fill=False)
    var kept_nodes = 0

    for i in range(n_nodes - 1, -1, -1):
        var is_live = False
        for j in range(len(nodes[i].outputs)):
            var oid = Int(nodes[i].outputs[j].name)
            if oid >= 0 and oid < n_syms and live_sym[oid]:
                is_live = True
                break
        if is_live:
            live_node[i] = True
            kept_nodes += 1
            for j in range(len(nodes[i].inputs)):
                var iid = Int(nodes[i].inputs[j].name)
                if iid >= 0 and iid < n_syms:
                    live_sym[iid] = True

    var removed_nodes = n_nodes - kept_nodes
    if removed_nodes > 0:
        var new_nodes = List[Node](capacity=kept_nodes)
        for i in range(n_nodes):
            if live_node[i]:
                new_nodes.append(nodes[i].copy())
        nodes = new_nodes^

    var removed_params = 0
    if prune_unused_params:
        var n_params = len(params)
        var kept_params = 0
        for i in range(n_params):
            var pid = Int(params.symbols[i].name)
            if pid >= 0 and pid < n_syms and live_sym[pid]:
                kept_params += 1
        removed_params = n_params - kept_params
        if removed_params > 0:
            var new_params = ParamDict()
            for i in range(n_params):
                var pid = Int(params.symbols[i].name)
                if pid >= 0 and pid < n_syms and live_sym[pid]:
                    new_params.put(params.symbols[i], params.values[i].copy())
            params = new_params^

    return (removed_nodes, removed_params)


def count_inference_nodes_parts(
    nodes: List[Node],
    outputs: List[Symbol],
    symbol_count: UInt32,
) -> Int:
    """Count nodes reachable backward from `outputs`."""
    if len(outputs) == 0 or len(nodes) == 0:
        return 0

    var n_syms = Int(symbol_count)
    var out_live_sym = List[Bool](length=n_syms, fill=False)
    for i in range(len(outputs)):
        var sid = Int(outputs[i].name)
        if sid >= 0 and sid < n_syms:
            out_live_sym[sid] = True

    var inf_count = 0
    for i in range(len(nodes) - 1, -1, -1):
        var needed = False
        for j in range(len(nodes[i].outputs)):
            var oid = Int(nodes[i].outputs[j].name)
            if oid >= 0 and oid < n_syms and out_live_sym[oid]:
                needed = True
                break
        if needed:
            inf_count += 1
            for j in range(len(nodes[i].inputs)):
                var iid = Int(nodes[i].inputs[j].name)
                if iid >= 0 and iid < n_syms:
                    out_live_sym[iid] = True
    return inf_count


def schedule_inference_first_parts(
    mut nodes: List[Node],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
) -> Int:
    """Stably partition `outputs`-reachable nodes ahead of loss-only nodes."""
    if len(outputs) == 0 or len(nodes) == 0:
        return 0

    var n_syms = Int(symbol_count)
    var out_live_sym = List[Bool](length=n_syms, fill=False)
    for i in range(len(outputs)):
        var sid = Int(outputs[i].name)
        if sid >= 0 and sid < n_syms:
            out_live_sym[sid] = True

    var n_nodes = len(nodes)
    var out_live_node = List[Bool](length=n_nodes, fill=False)
    var inf_count = 0

    for i in range(n_nodes - 1, -1, -1):
        var needed = False
        for j in range(len(nodes[i].outputs)):
            var oid = Int(nodes[i].outputs[j].name)
            if oid >= 0 and oid < n_syms and out_live_sym[oid]:
                needed = True
                break
        if needed:
            out_live_node[i] = True
            inf_count += 1
            for j in range(len(nodes[i].inputs)):
                var iid = Int(nodes[i].inputs[j].name)
                if iid >= 0 and iid < n_syms:
                    out_live_sym[iid] = True

    if loss_out and inf_count < n_nodes:
        var reordered = List[Node](capacity=n_nodes)
        for i in range(n_nodes):
            if out_live_node[i]:
                reordered.append(nodes[i].copy())
        for i in range(n_nodes):
            if not out_live_node[i]:
                reordered.append(nodes[i].copy())
        nodes = reordered^

    return inf_count


def run_compile_passes_parts(
    mut nodes: List[Node],
    mut params: ParamDict,
    inputs: List[Symbol],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
    mut buffer_aliases: List[Int],
    options: CompileOptions = CompileOptions(),
) -> CompileStats:
    """Execute the configured graph optimization passes and return stats."""
    var nodes_before = len(nodes)
    var params_before = len(params)

    if options.validate:
        validate_graph_parts(
            nodes, params, inputs, outputs, loss_out, symbol_count
        )

    var removed_nodes = 0
    var removed_params = 0
    if options.eliminate_dead_nodes:
        var counts = eliminate_dead_nodes_parts(
            nodes,
            params,
            outputs,
            loss_out,
            symbol_count,
            prune_unused_params=options.prune_unused_params,
        )
        removed_nodes = counts[0]
        removed_params = counts[1]

    var fused_ops = 0
    if options.fuse_ops:
        fused_ops = fuse_ops_parts(
            nodes, params, outputs, loss_out, symbol_count
        )
        if fused_ops > 0 and options.eliminate_dead_nodes:
            var cleanup = eliminate_dead_nodes_parts(
                nodes,
                params,
                outputs,
                loss_out,
                symbol_count,
                prune_unused_params=options.prune_unused_params,
            )
            removed_nodes += cleanup[0]
            removed_params += cleanup[1]

    var inf_nodes: Int
    if options.schedule_inference_first:
        inf_nodes = schedule_inference_first_parts(
            nodes, outputs, loss_out, symbol_count
        )
    else:
        inf_nodes = count_inference_nodes_parts(nodes, outputs, symbol_count)

    var slots_before: Int
    var slots_after: Int
    var bytes_before: Int
    var bytes_after: Int
    if options.reuse_buffers:
        var plan = plan_activation_buffers_parts(
            nodes,
            params,
            inputs,
            outputs,
            loss_out,
            symbol_count,
            buffer_aliases,
            inference_only=options.inference_only,
        )
        slots_before = plan[0]
        slots_after = plan[1]
        bytes_before = plan[2]
        bytes_after = plan[3]
    else:
        buffer_aliases = List[Int]()
        var counts = count_activation_slots_and_bytes(nodes)
        slots_before = counts[0]
        slots_after = counts[0]
        bytes_before = counts[1]
        bytes_after = counts[1]

    if options.validate:
        validate_graph_parts(
            nodes, params, inputs, outputs, loss_out, symbol_count
        )
        validate_buffer_aliases_parts(
            nodes,
            params,
            inputs,
            outputs,
            loss_out,
            symbol_count,
            buffer_aliases,
        )

    return CompileStats(
        compiled=True,
        inference_only=options.inference_only,
        nodes_before=nodes_before,
        nodes_after=len(nodes),
        removed_nodes=removed_nodes,
        params_before=params_before,
        params_after=len(params),
        removed_params=removed_params,
        inference_nodes=inf_nodes,
        activation_slots_before=slots_before,
        activation_slots_after=slots_after,
        reused_buffers=slots_before - slots_after,
        activation_bytes_before=bytes_before,
        activation_bytes_after=bytes_after,
        fused_ops=fused_ops,
    )
