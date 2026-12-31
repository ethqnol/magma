from std.os import abort

from magma import TensorShape, dtype_byte_width

from ..node import Node
from ..ops import OP
from ..params import ParamDict
from ..symbol import Symbol


@always_inline
def _requires_grad(sym: Symbol) -> Bool:
    return sym.trainable and sym.dtype.is_floating_point()


@always_inline
def _pin_symbol(sym: Symbol, mut pinned: List[Bool], n_syms: Int):
    var sid = Int(sym.name)
    if sid >= 0 and sid < n_syms:
        pinned[sid] = True


def _mark_backward_saved(
    nodes: List[Node], mut pinned: List[Bool], n_syms: Int
):
    """Pin forward tensors read during `Model.backward()`."""
    for i in range(len(nodes)):
        ref node = nodes[i]
        var op = node.operator

        # Ops whose backward only reads upstream grad (never forward inputs).
        if (
            op == OP.ADD
            or op == OP.SUB
            or op == OP.SUM
            or op == OP.MEAN
            or op == OP.RESHAPE
            or op == OP.FLATTEN
            or op == OP.TRANSPOSE
            or op == OP.SQUEEZE
            or op == OP.UNSQUEEZE
            or op == OP.SLICE
            or op == OP.CONCAT
            or op == OP.SPLIT
            or op == OP.CAST
            or op == OP.ROPE
            or op == OP.CAUSAL_MASK
            or op == OP.AVGPOOL2D
        ):
            continue

        if op == OP.DROPOUT:
            if (
                len(node.inputs) >= 1
                and _requires_grad(node.inputs[0])
                and len(node.outputs) >= 2
                and node.outputs[0].dtype == node.inputs[0].dtype
            ):
                _pin_symbol(node.outputs[1], pinned, n_syms)
            continue

        if op == OP.BATCHNORM2D:
            if len(node.inputs) >= 3 and len(node.outputs) >= 3:
                if (
                    _requires_grad(node.inputs[0])
                    or _requires_grad(node.inputs[1])
                    or _requires_grad(node.inputs[2])
                ):
                    _pin_symbol(node.inputs[0], pinned, n_syms)
                    _pin_symbol(node.inputs[1], pinned, n_syms)
                    _pin_symbol(node.outputs[1], pinned, n_syms)
                    _pin_symbol(node.outputs[2], pinned, n_syms)
            continue

        if (
            op == OP.EXP
            or op == OP.ABS
            or op == OP.LOG
            or op == OP.MAX
            or op == OP.SIGMOID
            or op == OP.RELU
            or op == OP.LEAKYRELU
            or op == OP.TANH
            or op == OP.CLIP
            or op == OP.SILU
            or op == OP.GELU
            or op == OP.ELU
            or op == OP.MISH
            or op == OP.HARDSWISH
            or op == OP.MAXPOOL2D
        ):
            if len(node.inputs) >= 1 and _requires_grad(node.inputs[0]):
                _pin_symbol(node.inputs[0], pinned, n_syms)
            continue

        if (
            op == OP.MUL
            or op == OP.DOT
            or op == OP.DOT_ADD
            or op == OP.CONV2D
            or op == OP.CONVTRANSPOSE2D
            or op == OP.FMA
        ):
            if len(node.inputs) >= 2:
                if _requires_grad(node.inputs[0]):
                    _pin_symbol(node.inputs[1], pinned, n_syms)
                if _requires_grad(node.inputs[1]):
                    _pin_symbol(node.inputs[0], pinned, n_syms)
            continue

        if op == OP.FUSED_SOFTMAX:
            if (
                len(node.inputs) >= 1
                and _requires_grad(node.inputs[0])
                and len(node.outputs) >= 1
            ):
                _pin_symbol(node.outputs[0], pinned, n_syms)
            continue

        if op == OP.ADD_RMSNORM or op == OP.ADD_LAYERNORM:
            if len(node.inputs) >= 3 and len(node.outputs) >= 2:
                var req_ab = _requires_grad(node.inputs[0]) or _requires_grad(
                    node.inputs[1]
                )
                if req_ab:
                    _pin_symbol(node.outputs[1], pinned, n_syms)
                    _pin_symbol(node.inputs[2], pinned, n_syms)
                if _requires_grad(node.inputs[2]):
                    _pin_symbol(node.outputs[1], pinned, n_syms)
            continue

        if op == OP.DIV:
            if len(node.inputs) >= 2:
                if _requires_grad(node.inputs[0]):
                    _pin_symbol(node.inputs[1], pinned, n_syms)
                if _requires_grad(node.inputs[1]):
                    _pin_symbol(node.inputs[0], pinned, n_syms)
                    _pin_symbol(node.inputs[1], pinned, n_syms)
            continue

        if (
            op == OP.POW
            or op == OP.L1_LOSS
            or op == OP.HUBER_LOSS
            or op == OP.BCE_WITH_LOGITS
        ):
            if len(node.inputs) >= 2 and (
                _requires_grad(node.inputs[0]) or _requires_grad(node.inputs[1])
            ):
                _pin_symbol(node.inputs[0], pinned, n_syms)
                _pin_symbol(node.inputs[1], pinned, n_syms)
            continue

        if op == OP.LAYERNORM or op == OP.RMSNORM or op == OP.GROUPNORM:
            if len(node.inputs) >= 2:
                if _requires_grad(node.inputs[0]):
                    _pin_symbol(node.inputs[0], pinned, n_syms)
                    _pin_symbol(node.inputs[1], pinned, n_syms)
                if _requires_grad(node.inputs[1]):
                    _pin_symbol(node.inputs[0], pinned, n_syms)
            continue

        if op == OP.EMBEDDING:
            if len(node.inputs) >= 2 and _requires_grad(node.inputs[0]):
                _pin_symbol(node.inputs[1], pinned, n_syms)
            continue

        if op == OP.CROSS_ENTROPY_IDX:
            if len(node.inputs) >= 2 and _requires_grad(node.inputs[0]):
                _pin_symbol(node.inputs[0], pinned, n_syms)
                _pin_symbol(node.inputs[1], pinned, n_syms)
            continue

        # Conservative fallback for any unrecognized operator.
        var any_req = False
        for j in range(len(node.inputs)):
            if _requires_grad(node.inputs[j]):
                any_req = True
                break
        if any_req:
            for j in range(len(node.inputs)):
                _pin_symbol(node.inputs[j], pinned, n_syms)
            for j in range(len(node.outputs)):
                _pin_symbol(node.outputs[j], pinned, n_syms)


def count_activation_slots_and_bytes(nodes: List[Node]) -> Tuple[Int, Int]:
    """Count total node output slots and their unaliased byte footprint."""
    var slots = 0
    var total_bytes = 0
    for i in range(len(nodes)):
        ref node = nodes[i]
        for j in range(len(node.outputs)):
            var out = node.outputs[j]
            slots += 1
            total_bytes += out.shape.num_elements() * dtype_byte_width(
                out.dtype
            )
    return (slots, total_bytes)


def plan_activation_buffers_parts(
    nodes: List[Node],
    params: ParamDict,
    inputs: List[Symbol],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
    mut buffer_aliases: List[Int],
    inference_only: Bool = False,
) -> Tuple[Int, Int, Int, Int]:
    """Plan static slot reuse via closed-interval liveness analysis.

    Returns `(slots_before, slots_after, bytes_before, bytes_after)` and
    populates `buffer_aliases` indexed by symbol ID (`-1` = own slot, `>= 0` =
    root symbol ID whose physical `TensorSlot` is shared).
    """
    var baseline = count_activation_slots_and_bytes(nodes)
    var slots_before = baseline[0]
    var bytes_before = baseline[1]

    if len(nodes) == 0 or (len(outputs) == 0 and not loss_out):
        buffer_aliases = List[Int]()
        return (slots_before, slots_before, bytes_before, bytes_before)

    var n_syms = Int(symbol_count)
    var is_graph_root = List[Bool](length=n_syms, fill=False)
    var pinned = List[Bool](length=n_syms, fill=False)

    for i in range(len(inputs)):
        _pin_symbol(inputs[i], is_graph_root, n_syms)
        _pin_symbol(inputs[i], pinned, n_syms)
    for i in range(len(params.symbols)):
        _pin_symbol(params.symbols[i], is_graph_root, n_syms)
        _pin_symbol(params.symbols[i], pinned, n_syms)
    for i in range(len(outputs)):
        _pin_symbol(outputs[i], is_graph_root, n_syms)
        _pin_symbol(outputs[i], pinned, n_syms)
    if loss_out:
        _pin_symbol(loss_out.value(), is_graph_root, n_syms)
        _pin_symbol(loss_out.value(), pinned, n_syms)

    if not inference_only:
        _mark_backward_saved(nodes, pinned, n_syms)

    var last_use = List[Int](length=n_syms, fill=-1)
    for i in range(len(nodes)):
        ref node = nodes[i]
        for j in range(len(node.outputs)):
            var oid = Int(node.outputs[j].name)
            if oid >= 0 and oid < n_syms:
                last_use[oid] = i
        for j in range(len(node.inputs)):
            var iid = Int(node.inputs[j].name)
            if iid >= 0 and iid < n_syms and i > last_use[iid]:
                last_use[iid] = i

    var aliases = List[Int](length=n_syms, fill=-1)
    var pool_owner = List[Int]()
    var pool_shape = List[TensorShape]()
    var pool_dtype = List[DType]()
    var pool_last_use = List[Int]()

    var slots_after = 0
    var bytes_after = 0

    for i in range(len(nodes)):
        ref node = nodes[i]
        var is_view_op = (
            (node.operator == OP.RESHAPE or node.operator == OP.FLATTEN)
            and len(node.inputs) == 1
            and len(node.outputs) == 1
        )
        for j in range(len(node.outputs)):
            var out = node.outputs[j]
            var oid = Int(out.name)
            var nb = out.shape.num_elements() * dtype_byte_width(out.dtype)

            # Zero-copy view alias for RESHAPE / FLATTEN intermediates.
            if (
                is_view_op
                and oid >= 0
                and oid < n_syms
                and not is_graph_root[oid]
            ):
                var inp = node.inputs[0]
                var iid = Int(inp.name)
                if (
                    iid >= 0
                    and iid < n_syms
                    and inp.dtype == out.dtype
                    and inp.shape.num_elements() == out.shape.num_elements()
                ):
                    var in_root = aliases[iid] if aliases[iid] >= 0 else iid
                    aliases[oid] = in_root
                    var ext_end = len(nodes) if pinned[oid] else last_use[oid]
                    if pinned[oid]:
                        pinned[in_root] = True
                    if ext_end > last_use[in_root]:
                        last_use[in_root] = ext_end
                    for p in range(len(pool_owner)):
                        if (
                            pool_owner[p] == in_root
                            and ext_end > pool_last_use[p]
                        ):
                            pool_last_use[p] = ext_end
                            break
                    continue

            if oid < 0 or oid >= n_syms or pinned[oid]:
                slots_after += 1
                bytes_after += nb
                continue

            var matched = -1
            for p in range(len(pool_owner)):
                if (
                    pool_last_use[p] < i
                    and pool_dtype[p] == out.dtype
                    and pool_shape[p] == out.shape
                ):
                    matched = p
                    break

            if matched >= 0:
                aliases[oid] = pool_owner[matched]
                pool_last_use[matched] = last_use[oid]
            else:
                pool_owner.append(oid)
                pool_shape.append(out.shape)
                pool_dtype.append(out.dtype)
                pool_last_use.append(last_use[oid])
                slots_after += 1
                bytes_after += nb

    buffer_aliases = aliases^
    return (slots_before, slots_after, bytes_before, bytes_after)


def validate_buffer_aliases_parts(
    nodes: List[Node],
    params: ParamDict,
    inputs: List[Symbol],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
    buffer_aliases: List[Int],
):
    """Verify buffer alias targets match shape/dtype and never overlap."""
    if len(buffer_aliases) == 0:
        return

    var n_syms = Int(symbol_count)
    if len(buffer_aliases) != n_syms:
        abort("Buffer alias validation failed: buffer_aliases length mismatch")

    for i in range(len(inputs)):
        var sid = Int(inputs[i].name)
        if buffer_aliases[sid] >= 0:
            abort("Buffer alias validation failed: input symbol cannot alias")
    for i in range(len(params.symbols)):
        var sid = Int(params.symbols[i].name)
        if buffer_aliases[sid] >= 0:
            abort("Buffer alias validation failed: param symbol cannot alias")
    for i in range(len(outputs)):
        var sid = Int(outputs[i].name)
        if buffer_aliases[sid] >= 0:
            abort("Buffer alias validation failed: output symbol cannot alias")
    if loss_out:
        var lid = Int(loss_out.value().name)
        if buffer_aliases[lid] >= 0:
            abort("Buffer alias validation failed: loss symbol cannot alias")

    var sym_shape = List[TensorShape](length=n_syms, fill=TensorShape())
    var sym_dtype = List[DType](length=n_syms, fill=DType.float32)
    var birth = List[Int](length=n_syms, fill=-2)
    var last_use = List[Int](length=n_syms, fill=-1)

    for i in range(len(inputs)):
        var sym = inputs[i]
        var sid = Int(sym.name)
        sym_shape[sid] = sym.shape
        sym_dtype[sid] = sym.dtype
        birth[sid] = -1
    for i in range(len(params.symbols)):
        var sym = params.symbols[i]
        var sid = Int(sym.name)
        sym_shape[sid] = sym.shape
        sym_dtype[sid] = sym.dtype
        birth[sid] = -1

    for i in range(len(nodes)):
        ref node = nodes[i]
        for j in range(len(node.outputs)):
            var sym = node.outputs[j]
            var oid = Int(sym.name)
            sym_shape[oid] = sym.shape
            sym_dtype[oid] = sym.dtype
            birth[oid] = i
            last_use[oid] = i
        for j in range(len(node.inputs)):
            var iid = Int(node.inputs[j].name)
            if i > last_use[iid]:
                last_use[iid] = i

    var slot_busy_until = List[Int](length=n_syms, fill=-1)

    for i in range(len(nodes)):
        ref node = nodes[i]
        var is_view_op = (
            (node.operator == OP.RESHAPE or node.operator == OP.FLATTEN)
            and len(node.inputs) == 1
            and len(node.outputs) == 1
        )
        for j in range(len(node.outputs)):
            var out = node.outputs[j]
            var oid = Int(out.name)
            var target = buffer_aliases[oid]
            var root = oid
            var is_view_alias = False

            if target >= 0:
                if target >= n_syms or buffer_aliases[target] >= 0:
                    abort(
                        "Buffer alias validation failed: invalid alias target"
                    )
                if is_view_op:
                    var iid = Int(node.inputs[0].name)
                    var in_root = (
                        buffer_aliases[iid] if buffer_aliases[iid] >= 0 else iid
                    )
                    is_view_alias = target == in_root

                if is_view_alias:
                    if birth[target] < -1 or birth[target] >= i:
                        abort(
                            "Buffer alias validation failed: view target not"
                            " born before consumer node"
                        )
                    if sym_dtype[target] != out.dtype:
                        abort(
                            "Buffer alias validation failed: alias dtype"
                            " mismatch"
                        )
                    if (
                        sym_shape[target].num_elements()
                        != out.shape.num_elements()
                    ):
                        abort(
                            "Buffer alias validation failed: view alias element"
                            " count mismatch"
                        )
                else:
                    if birth[target] < 0 or birth[target] >= i:
                        abort(
                            "Buffer alias validation failed: target not born"
                            " before consumer node"
                        )
                    if sym_dtype[target] != out.dtype:
                        abort(
                            "Buffer alias validation failed: alias dtype"
                            " mismatch"
                        )
                    if sym_shape[target] != out.shape:
                        abort(
                            "Buffer alias validation failed: alias shape"
                            " mismatch"
                        )
                    if slot_busy_until[target] >= i:
                        abort(
                            "Buffer alias validation failed: overlapping live"
                            " buffer reuse"
                        )
                root = target

            if is_view_alias:
                if last_use[oid] > slot_busy_until[root]:
                    slot_busy_until[root] = last_use[oid]
            else:
                slot_busy_until[root] = last_use[oid]
                for k in range(len(node.inputs)):
                    var iid = Int(node.inputs[k].name)
                    var in_root = (
                        buffer_aliases[iid] if buffer_aliases[iid] >= 0 else iid
                    )
                    if in_root == root:
                        abort(
                            "Buffer alias validation failed: node output"
                            " aliases own input"
                        )
