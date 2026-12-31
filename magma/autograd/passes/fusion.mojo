from magma import TensorShape

from ..attributes import Attribute, AttributeVector
from ..node import Node
from ..ops import OP
from ..params import ParamDict
from ..symbol import Symbol


def _is_pinned_root(
    sid: Int, outputs: List[Symbol], loss_out: Optional[Symbol]
) -> Bool:
    for i in range(len(outputs)):
        if Int(outputs[i].name) == sid:
            return True
    if loss_out and Int(loss_out.value().name) == sid:
        return True
    return False


def _const_scalar_value(sym: Symbol, params: ParamDict) -> Optional[Float64]:
    if (
        sym.trainable
        or not sym.dtype.is_floating_point()
        or sym.shape != TensorShape(1)
    ):
        return None
    for i in range(len(params)):
        if params.symbols[i] == sym:
            ref p = params.values[i]
            if (
                not p.initializer
                and p.float_data
                and len(p.float_data.value()) == 1
            ):
                return p.float_data.value()[0]
            return None
    return None


def _build_use_and_producer(
    nodes: List[Node], n_syms: Int
) -> Tuple[List[Int], List[Int], List[Int]]:
    var use_count = List[Int](length=n_syms, fill=0)
    var producer = List[Int](length=n_syms, fill=-1)
    var birth = List[Int](length=n_syms, fill=-1)
    for i in range(len(nodes)):
        ref node = nodes[i]
        for j in range(len(node.outputs)):
            var oid = Int(node.outputs[j].name)
            if oid >= 0 and oid < n_syms:
                producer[oid] = i
                birth[oid] = i
        for j in range(len(node.inputs)):
            var iid = Int(node.inputs[j].name)
            if iid >= 0 and iid < n_syms:
                use_count[iid] += 1
    return (use_count^, producer^, birth^)


def _compact_nodes(mut nodes: List[Node], deleted: List[Bool]):
    var kept = List[Node](capacity=len(nodes))
    for i in range(len(nodes)):
        if not deleted[i]:
            kept.append(nodes[i].copy())
    nodes = kept^


def _axis_matches_last(node: Node, rank: Int) -> Bool:
    var axis_attr = node.attributes["axis"]
    if not axis_attr or rank < 1:
        return False
    var ax = axis_attr.value().to_int()
    return ax == rank - 1 or ax == -1


def _fuse_softmax_parts(
    mut nodes: List[Node],
    params: ParamDict,
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    n_syms: Int,
) -> Int:
    """Fuse `([MUL(scale)] -> [CAUSAL_MASK] ->) MAX/SUB/EXP/SUM/DIV` softmax."""
    if len(nodes) == 0:
        return 0

    var maps = _build_use_and_producer(nodes, n_syms)
    ref use_count = maps[0]
    ref producer = maps[1]
    var deleted = List[Bool](length=len(nodes), fill=False)
    var fused = 0

    for div_idx in range(len(nodes)):
        if deleted[div_idx] or nodes[div_idx].operator != OP.DIV:
            continue
        if len(nodes[div_idx].inputs) != 2 or len(nodes[div_idx].outputs) != 1:
            continue

        var e = nodes[div_idx].inputs[0]
        var u = nodes[div_idx].inputs[1]
        var div_out = nodes[div_idx].outputs[0]
        var e_sid = Int(e.name)
        var u_sid = Int(u.name)
        if not e.dtype.is_floating_point() or e.dtype != div_out.dtype:
            continue
        if _is_pinned_root(e_sid, outputs, loss_out) or _is_pinned_root(
            u_sid, outputs, loss_out
        ):
            continue
        if use_count[e_sid] != 2 or use_count[u_sid] != 1:
            continue

        var e_idx = producer[e_sid]
        var u_idx = producer[u_sid]
        if (
            e_idx < 0
            or u_idx < 0
            or deleted[e_idx]
            or deleted[u_idx]
            or nodes[e_idx].operator != OP.EXP
            or nodes[u_idx].operator != OP.SUM
        ):
            continue
        if nodes[u_idx].inputs[0] != e:
            continue
        if not _axis_matches_last(nodes[u_idx], e.shape.rank()):
            continue

        var d = nodes[e_idx].inputs[0]
        var d_sid = Int(d.name)
        if _is_pinned_root(d_sid, outputs, loss_out) or use_count[d_sid] != 1:
            continue
        var d_idx = producer[d_sid]
        if d_idx < 0 or deleted[d_idx] or nodes[d_idx].operator != OP.SUB:
            continue

        var s = nodes[d_idx].inputs[0]
        var m = nodes[d_idx].inputs[1]
        var m_sid = Int(m.name)
        if _is_pinned_root(m_sid, outputs, loss_out) or use_count[m_sid] != 1:
            continue
        var m_idx = producer[m_sid]
        if (
            m_idx < 0
            or deleted[m_idx]
            or nodes[m_idx].operator != OP.MAX
            or nodes[m_idx].inputs[0] != s
        ):
            continue
        if not _axis_matches_last(nodes[m_idx], s.shape.rank()):
            continue
        if s.shape != e.shape or s.dtype != e.dtype:
            continue

        var root_sym = s
        var scale_val: Float64 = 1.0
        var causal_flag = 0
        var absorb_mask_idx = -1
        var absorb_mul_idx = -1

        var s_sid = Int(root_sym.name)
        if (
            not _is_pinned_root(s_sid, outputs, loss_out)
            and use_count[s_sid] == 2
        ):
            var s_idx = producer[s_sid]
            if (
                s_idx >= 0
                and not deleted[s_idx]
                and nodes[s_idx].operator == OP.CAUSAL_MASK
            ):
                var s_prev = nodes[s_idx].inputs[0]
                if s_prev.shape.rank() >= 2 and s_prev.dtype == root_sym.dtype:
                    causal_flag = 1
                    absorb_mask_idx = s_idx
                    root_sym = s_prev

            var mul_cand_idx = producer[Int(root_sym.name)]
            var expected_uses = 1 if causal_flag == 1 else 2
            var r_sid = Int(root_sym.name)
            if (
                not _is_pinned_root(r_sid, outputs, loss_out)
                and use_count[r_sid] == expected_uses
                and mul_cand_idx >= 0
                and not deleted[mul_cand_idx]
                and nodes[mul_cand_idx].operator == OP.MUL
                and len(nodes[mul_cand_idx].inputs) == 2
            ):
                var m0 = nodes[mul_cand_idx].inputs[0]
                var m1 = nodes[mul_cand_idx].inputs[1]
                var c1 = _const_scalar_value(m1, params)
                if (
                    c1
                    and m0.shape == root_sym.shape
                    and m0.dtype == root_sym.dtype
                ):
                    scale_val = c1.value()
                    absorb_mul_idx = mul_cand_idx
                    root_sym = m0
                else:
                    var c0 = _const_scalar_value(m0, params)
                    if (
                        c0
                        and m1.shape == root_sym.shape
                        and m1.dtype == root_sym.dtype
                    ):
                        scale_val = c0.value()
                        absorb_mul_idx = mul_cand_idx
                        root_sym = m1

        deleted[m_idx] = True
        deleted[d_idx] = True
        deleted[e_idx] = True
        deleted[u_idx] = True
        if absorb_mask_idx >= 0:
            deleted[absorb_mask_idx] = True
        if absorb_mul_idx >= 0:
            deleted[absorb_mul_idx] = True

        var new_inputs: List[Symbol] = [root_sym]
        var new_outputs: List[Symbol] = [div_out]
        nodes[div_idx] = Node(
            OP.FUSED_SOFTMAX,
            new_inputs^,
            new_outputs^,
            AttributeVector(
                Attribute("scale", scale_val),
                Attribute("causal", causal_flag),
            ),
        )
        fused += 1

    if fused > 0:
        _compact_nodes(nodes, deleted)
    return fused


def _fuse_dot_add_parts(
    mut nodes: List[Node],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    n_syms: Int,
) -> Int:
    """Fuse `ADD(DOT(x, w), b)` (and commutative `ADD(b, DOT(x, w))`)."""
    if len(nodes) == 0:
        return 0

    var maps = _build_use_and_producer(nodes, n_syms)
    ref use_count = maps[0]
    ref producer = maps[1]
    var deleted = List[Bool](length=len(nodes), fill=False)
    var fused = 0

    for j in range(len(nodes)):
        if deleted[j] or nodes[j].operator != OP.ADD:
            continue
        if len(nodes[j].inputs) != 2 or len(nodes[j].outputs) != 1:
            continue

        var in0 = nodes[j].inputs[0]
        var in1 = nodes[j].inputs[1]
        var add_out = nodes[j].outputs[0]

        for side in range(2):
            var z = in0 if side == 0 else in1
            var b = in1 if side == 0 else in0
            if z == b:
                continue
            var z_sid = Int(z.name)
            if _is_pinned_root(z_sid, outputs, loss_out):
                continue
            if use_count[z_sid] != 1:
                continue
            var z_idx = producer[z_sid]
            if (
                z_idx < 0
                or z_idx >= j
                or deleted[z_idx]
                or nodes[z_idx].operator != OP.DOT
            ):
                continue
            if b.shape.rank() != 1 or b.shape[0] != z.shape[z.shape.rank() - 1]:
                continue

            var x = nodes[z_idx].inputs[0]
            var w = nodes[z_idx].inputs[1]
            if (
                x.dtype != w.dtype
                or w.dtype != b.dtype
                or b.dtype != z.dtype
                or z.dtype != add_out.dtype
            ):
                continue

            deleted[z_idx] = True
            var new_inputs: List[Symbol] = [x, w, b]
            var new_outputs: List[Symbol] = [add_out]
            nodes[j] = Node(OP.DOT_ADD, new_inputs^, new_outputs^)
            fused += 1
            break

    if fused > 0:
        _compact_nodes(nodes, deleted)
    return fused


def _fuse_add_norm_parts(
    mut nodes: List[Node],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    n_syms: Int,
) -> Int:
    """Fuse `ADD(a, b) -> RMSNORM / LAYERNORM` into single two-output node."""
    if len(nodes) == 0:
        return 0

    var maps = _build_use_and_producer(nodes, n_syms)
    ref use_count = maps[0]
    ref producer = maps[1]
    ref birth = maps[2]
    var deleted = List[Bool](length=len(nodes), fill=False)
    var add_fused = List[Bool](length=len(nodes), fill=False)
    var fused = 0

    for j in range(len(nodes)):
        if deleted[j]:
            continue
        var op = nodes[j].operator
        if op != OP.RMSNORM and op != OP.LAYERNORM:
            continue

        var s = nodes[j].inputs[0]
        var s_sid = Int(s.name)
        var w = nodes[j].inputs[1]
        var y = nodes[j].outputs[0]

        var i = producer[s_sid]
        if (
            i < 0
            or i >= j
            or deleted[i]
            or add_fused[i]
            or nodes[i].operator != OP.ADD
        ):
            continue

        if loss_out and loss_out.value() == s:
            continue

        var a = nodes[i].inputs[0]
        var b = nodes[i].inputs[1]
        if (
            a.shape != b.shape
            or not a.dtype.is_floating_point()
            or a.dtype != b.dtype
            or b.dtype != w.dtype
            or w.dtype != s.dtype
            or s.dtype != y.dtype
        ):
            continue

        var w_ready_at_i = birth[Int(w.name)] < i
        if op == OP.LAYERNORM:
            var bias = nodes[j].inputs[2]
            if bias.dtype != y.dtype:
                continue
            w_ready_at_i = w_ready_at_i and birth[Int(bias.name)] < i

        var new_op = OP.ADD_RMSNORM if op == OP.RMSNORM else OP.ADD_LAYERNORM
        var new_inputs: List[Symbol]
        if op == OP.RMSNORM:
            new_inputs = [a, b, w]
        else:
            new_inputs = [a, b, w, nodes[j].inputs[2]]
        var new_outputs: List[Symbol] = [y, s]
        var attrs = nodes[j].attributes

        if w_ready_at_i:
            nodes[i] = Node(new_op, new_inputs^, new_outputs^, attrs)
            deleted[j] = True
            add_fused[i] = True
            fused += 1
        elif use_count[s_sid] == 1 and not _is_pinned_root(
            s_sid, outputs, loss_out
        ):
            nodes[j] = Node(new_op, new_inputs^, new_outputs^, attrs)
            deleted[i] = True
            add_fused[i] = True
            fused += 1

    if fused > 0:
        _compact_nodes(nodes, deleted)
    return fused


def _is_last_two_axes_transpose(node: Node) -> Bool:
    if node.operator != OP.TRANSPOSE:
        return False
    if len(node.inputs) != 1 or len(node.outputs) != 1:
        return False
    var rank = node.inputs[0].shape.rank()
    if rank < 2:
        return False
    var axes_attr = node.attributes["axes"]
    if not axes_attr:
        return rank == 2
    var axes = axes_attr.value().to_shape()
    if axes.rank() != rank:
        return False
    for i in range(rank - 2):
        if axes[i] != i:
            return False
    return axes[rank - 2] == rank - 1 and axes[rank - 1] == rank - 2


def _fuse_transpose_dot_parts(
    mut nodes: List[Node],
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    n_syms: Int,
) -> Int:
    """Fuse `TRANSPOSE(last two axes) -> DOT / DOT_ADD` into `transpose_b=1`."""
    if len(nodes) == 0:
        return 0

    var maps = _build_use_and_producer(nodes, n_syms)
    ref use_count = maps[0]
    ref producer = maps[1]
    var deleted = List[Bool](length=len(nodes), fill=False)
    var fused = 0

    for j in range(len(nodes)):
        if deleted[j]:
            continue
        var op = nodes[j].operator
        if op != OP.DOT and op != OP.DOT_ADD:
            continue
        if len(nodes[j].inputs) < 2 or len(nodes[j].outputs) != 1:
            continue
        if nodes[j].attributes["transpose_b"]:
            continue
        if len(nodes[j].attributes) != 0:
            continue

        var t_sym = nodes[j].inputs[1]
        var t_sid = Int(t_sym.name)
        if _is_pinned_root(t_sid, outputs, loss_out):
            continue
        if use_count[t_sid] != 1:
            continue
        var t_idx = producer[t_sid]
        if t_idx < 0 or deleted[t_idx]:
            continue
        if not _is_last_two_axes_transpose(nodes[t_idx]):
            continue

        var b_sym = nodes[t_idx].inputs[0]
        if (
            b_sym.dtype != t_sym.dtype
            or b_sym.dtype != nodes[j].inputs[0].dtype
        ):
            continue

        var new_inputs = List[Symbol](capacity=len(nodes[j].inputs))
        new_inputs.append(nodes[j].inputs[0])
        new_inputs.append(b_sym)
        if op == OP.DOT_ADD:
            new_inputs.append(nodes[j].inputs[2])
        var new_outputs: List[Symbol] = [nodes[j].outputs[0]]
        nodes[j] = Node(
            op,
            new_inputs^,
            new_outputs^,
            AttributeVector(Attribute("transpose_b", 1)),
        )
        deleted[t_idx] = True
        fused += 1

    if fused > 0:
        _compact_nodes(nodes, deleted)
    return fused


def fuse_ops_parts(
    mut nodes: List[Node],
    params: ParamDict,
    outputs: List[Symbol],
    loss_out: Optional[Symbol],
    symbol_count: UInt32,
) -> Int:
    """Apply compile-time operator fusion rewrites and return fusion count."""
    var n_syms = Int(symbol_count)
    var total_fused = _fuse_softmax_parts(
        nodes, params, outputs, loss_out, n_syms
    )
    total_fused += _fuse_dot_add_parts(nodes, outputs, loss_out, n_syms)
    total_fused += _fuse_transpose_dot_parts(nodes, outputs, loss_out, n_syms)
    total_fused += _fuse_add_norm_parts(nodes, outputs, loss_out, n_syms)
    return total_fused
