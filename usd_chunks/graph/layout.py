"""Pure auto-layout math for the node graphs, with no Qt or USD dependency.

That keeps it unit-testable without a real scene or stage. The frontends supply the rest:
node sizes, position persistence, and the connection data (exec and typed alike), which
`chunk_graph.layout_graph` assembles before calling in here.

Columns come from depth: a node sits one column right of the deepest node wired into it,
so every wire runs left to right and none goes backwards. A node nothing feeds sits just
left of what it feeds, not at the far left. Rows come from the wiring read as trees: from
each node nothing is wired below, its inputs are stacked top to bottom in port order, each
with what feeds it, as tightly as the columns they share allow. A node fed by one input
sits level with it, so a chain is one straight row; a node fed by several sits between the
first and the last. A wire passing a column keeps that column clear at its height, so no
node lands on it. Chunkgroups are subnets, not spatial containers, so the layout works on
individual nodes with no grouping concept at all.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

X_GAP = 65  # horizontal gap between depth columns
Y_GAP = 55  # vertical gap between nodes in the same column (or around a locked obstacle)
CHAIN_GAP = 60  # vertical gap between disconnected components
ANCHOR = 24.0  # how far below a node's top its wires attach by default: the header's middle
WIRE_CLEARANCE = 10.0  # half the height a wire keeps clear in the columns it passes

SizeOf = Callable[[str], tuple[float, float]]
PosOf = Callable[[str], tuple[float, float]]
IsLocked = Callable[[str], bool]
InputOrder = Callable[[str], list[str]]
AnchorOf = Callable[[str], float]
AdjacencyMap = dict[str, set[str]]


def find_connected_components(node_ids: list[str], up_of: AdjacencyMap, down_of: AdjacencyMap) -> list[list[str]]:
    """Union-find over node_ids using only edges where both ends are in node_ids."""
    ids = list(node_ids)
    id_set = set(ids)
    parent = {nid: nid for nid in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for nid in ids:
        for u in up_of.get(nid, ()):
            if u in id_set:
                union(nid, u)
        for d in down_of.get(nid, ()):
            if d in id_set:
                union(nid, d)

    buckets: dict[str, list[str]] = {}
    for nid in ids:
        buckets.setdefault(find(nid), []).append(nid)
    return list(buckets.values())


def topo_depth(ids: list[str], up_of: AdjacencyMap) -> dict[str, int]:
    """Longest-path-from-a-source depth, restricted to upstream neighbors within ids."""
    id_set = set(ids)
    depth: dict[str, int] = {}

    def _d(nid: str) -> int:
        if nid in depth:
            return depth[nid]
        depth[nid] = 0  # cycle guard: a node re-entered mid-recursion reads depth 0, not infinite
        md = -1
        for u in up_of.get(nid, ()):
            if u in id_set:
                md = max(md, _d(u))
        depth[nid] = md + 1
        return depth[nid]

    for nid in ids:
        _d(nid)
    return depth


def _rects_overlap(
    ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float, gap: float
) -> bool:
    return ax < bx + bw + gap and ax + aw + gap > bx and ay < by + bh + gap and ay + ah + gap > by


def column_depths(ids: list[str], up_of: AdjacencyMap, down_of: AdjacencyMap) -> dict[str, int]:
    """The column of each node: topo_depth, with a node nothing feeds moved up to just left
    of the nearest node it feeds, so a short branch does not start at the far left.

    Still strictly less than every node it feeds, so no wire goes backwards.
    """
    depth = topo_depth(ids, up_of)
    id_set = set(ids)
    for nid in ids:
        if any(u in id_set for u in up_of.get(nid, ())):
            continue
        downs = [depth[d] for d in down_of.get(nid, ()) if d in id_set]
        if downs:
            depth[nid] = max(depth[nid], min(downs) - 1)
    return depth


Contour = dict[int, list[float]]  # column -> [top, bottom] of what a block holds there


def _widen(contour: Contour, col: int, top: float, bottom: float) -> None:
    span = contour.get(col)
    if span is None:
        contour[col] = [top, bottom]
    else:
        span[0] = min(span[0], top)
        span[1] = max(span[1], bottom)


def _below(upper: Contour, lower: Contour, lower_top: float, keep_order_after: float | None) -> float:
    """How far to move a block (lower) down, in upper's frame, to sit clear below upper:
    Y_GAP apart in every column they share, and never with its top above keep_order_after."""
    shift = None
    for col, (top, _bottom) in lower.items():
        span = upper.get(col)
        if span is not None:
            need = span[1] + Y_GAP - top
            shift = need if shift is None else max(shift, need)
    if keep_order_after is not None:
        need = keep_order_after - lower_top
        shift = need if shift is None else max(shift, need)
    return shift if shift is not None else 0.0


def _trees(comp: list[str], inputs: InputOrder, roots: list[str]) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Read a component as trees: each node is claimed by the first node that reaches it,
    walking from the roots depth first through inputs in port order.

    Returns:
        (children of each node, the roots in order, every node in post-order).
    """
    comp_set = set(comp)
    children: dict[str, list[str]] = {n: [] for n in comp}
    seen: set[str] = set()
    tree_roots: list[str] = []
    post: list[str] = []
    for root in roots + comp:  # comp catches what no root reaches: a loop
        if root in seen:
            continue
        seen.add(root)
        tree_roots.append(root)
        stack = [(root, iter(inputs(root)))]
        while stack:
            node, it = stack[-1]
            for up in it:
                if up in comp_set and up not in seen:
                    seen.add(up)
                    children[node].append(up)
                    stack.append((up, iter(inputs(up))))
                    break
            else:
                stack.pop()
                post.append(node)
    return children, tree_roots, post


def _pack_component(comp: list[str], depth: dict[str, int], size_of: SizeOf, anchor_of: AnchorOf,
                    inputs: InputOrder, roots: list[str]) -> dict[str, float]:
    """The top of every node of a component, relative to one another: tree packing.

    Each node's block is its own rect and its inputs' blocks, stacked top to bottom in port
    order as tightly as the columns they share allow. A block's contour (its extent in each
    column) is kept in the frame of its first input's block and grown in place, so a long
    chain costs one step per node rather than a copy per node.
    """
    children, tree_roots, post = _trees(comp, inputs, roots)
    contour_of: dict[str, Contour] = {}
    top_in_frame: dict[str, float] = {}
    rel: dict[str, float] = {}  # a node's top minus its tree parent's

    def place_kids(kids: list[str], until: int | None) -> tuple[Contour, list[float]]:
        """Stack blocks top to bottom; with until (the parent's column), each kid's wire to
        it keeps the columns between them clear at its height."""
        contour = contour_of.pop(kids[0])
        tops = [top_in_frame.pop(kids[0])]
        if until is not None:
            _corridor(contour, kids[0], tops[0], until)
        for kid in kids[1:]:
            kc, kt = contour_of.pop(kid), top_in_frame.pop(kid)
            shift = _below(contour, kc, kt, tops[-1])
            for col, (top, bottom) in kc.items():
                _widen(contour, col, top + shift, bottom + shift)
            tops.append(kt + shift)
            if until is not None:
                _corridor(contour, kid, tops[-1], until)
        return contour, tops

    def _corridor(contour: Contour, kid: str, kid_top: float, until: int) -> None:
        y = kid_top + anchor_of(kid)
        for col in range(depth[kid] + 1, until):
            _widen(contour, col, y - WIRE_CLEARANCE, y + WIRE_CLEARANCE)

    for node in post:
        kids = children[node]
        col = depth[node]
        _, h = size_of(node)
        if kids:
            contour, tops = place_kids(kids, col)
            first = tops[0] + anchor_of(kids[0])
            last = tops[-1] + anchor_of(kids[-1])
            top = (first + last) / 2 - anchor_of(node)
            span = contour.get(col)
            if span is not None and top < span[1] + Y_GAP and top + h > span[0] - Y_GAP:
                top = span[1] + Y_GAP  # its own column is taken (a loop): go below
            for kid, kid_top in zip(kids, tops):
                rel[kid] = kid_top - top
        else:
            contour, top = {}, 0.0
        _widen(contour, col, top, top + h)
        contour_of[node] = contour
        top_in_frame[node] = top

    _, root_tops = place_kids(tree_roots, None)
    tops: dict[str, float] = {}
    stack = list(zip(tree_roots, root_tops))
    while stack:
        node, top = stack.pop()
        tops[node] = top
        stack.extend((kid, top + rel[kid]) for kid in children[node])
    return tops


def layout_positions(
    node_ids: list[str],
    size_of: SizeOf,
    is_locked: IsLocked,
    current_pos: PosOf,
    up_of: AdjacencyMap,
    down_of: AdjacencyMap,
    origin: tuple[float, float] | None = None,
    obstacles: Iterable[tuple[float, float, float, float]] = (),
    input_order: InputOrder | None = None,
    anchor_of: AnchorOf | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute new positions for every node in `node_ids` that is not locked.

    Every wire runs left to right (column_depths); each node nothing is wired below roots a
    tree of its inputs, stacked in port order (_pack_component). Locked nodes are never
    included in the result -- callers must leave them exactly where they are -- and they
    are obstacles: a connected group of movable nodes that would overlap a locked node's
    real rect moves down, whole, until it is clear.

    Args:
        node_ids: The nodes to lay out.
        size_of: Takes a node id and returns its (width, height).
        is_locked: Takes a node id and returns whether it must stay put.
        current_pos: Takes a node id and returns its current (x, y).
        up_of: Upstream neighbours of each node. Must only contain edges where BOTH ends are
            in node_ids -- callers building them from a "grow selection to its full connected
            subgraph" BFS closure already guarantee this, so this function doesn't filter
            external references itself.
        down_of: Downstream neighbours of each node, under the same rule as `up_of`.
        origin: The (x, y) the layout starts at, top left. None starts where the nodes
            already are: the leftmost x and topmost y among them.
        obstacles: More (x, y, w, h) rects no node may land on, kept clear of the same way
            as a locked node's, without being anyone's neighbour.
        input_order: Takes a node id and returns its upstream neighbours in the order their
            ports run, top to bottom. None: in the order they are now, top to bottom.
        anchor_of: Takes a node id and returns how far below its top its wires attach.
            None: ANCHOR, or half the node's height if that is less.

    Returns:
        {node_id: (x, y)} for every movable node.
    """
    if not node_ids:
        return {}

    movable = [nid for nid in node_ids if not is_locked(nid)]
    locked = [nid for nid in node_ids if is_locked(nid)]
    if not movable:
        return {}

    if origin is not None:
        start_x, start_y = origin
    else:
        start_x = min(current_pos(nid)[0] for nid in node_ids)
        start_y = min(current_pos(nid)[1] for nid in node_ids)

    def where(nid: str) -> tuple[float, str]:
        return current_pos(nid)[1], nid

    if input_order is None:
        def input_order(nid: str) -> list[str]:
            return sorted(up_of.get(nid, ()), key=where)
    if anchor_of is None:
        def anchor_of(nid: str) -> float:
            return min(ANCHOR, size_of(nid)[1] / 2)

    keep_clear: list[tuple[float, float, float, float]] = [(*current_pos(nid), *size_of(nid)) for nid in locked]
    keep_clear.extend(obstacles)

    components = find_connected_components(movable, up_of, down_of)
    # Largest first, anchoring the top of the canvas; then top to bottom as they are now.
    components.sort(key=lambda comp: (-len(comp), min(where(nid) for nid in comp)))

    result: dict[str, tuple[float, float]] = {}
    cursor_y = start_y

    for comp_ids in components:
        comp_set = set(comp_ids)
        depth = column_depths(comp_ids, up_of, down_of)
        cols = sorted(set(depth.values()))
        col_x: dict[int, float] = {}
        cur_x = start_x
        for ci in cols:
            col_x[ci] = cur_x
            cur_x += max(size_of(nid)[0] for nid in comp_ids if depth[nid] == ci) + X_GAP

        roots = sorted((nid for nid in comp_ids if not any(d in comp_set for d in down_of.get(nid, ()))), key=where)
        tops = _pack_component(comp_ids, depth, size_of, anchor_of, input_order, roots)
        dy = cursor_y - min(tops.values())
        placed = {nid: (col_x[depth[nid]], tops[nid] + dy) for nid in comp_ids}

        # Clear of locked nodes and obstacles, as one block so its shape holds. Only ever
        # down, so it ends: past the lowest of them at the latest.
        for _ in range(len(keep_clear) + 1):
            push = 0.0
            for nid, (x, y) in placed.items():
                w, h = size_of(nid)
                for lx, ly, lw, lh in keep_clear:
                    if _rects_overlap(x, y, w, h, lx, ly, lw, lh, Y_GAP):
                        push = max(push, ly + lh + Y_GAP - y)
            if push <= 0:
                break
            placed = {nid: (x, y + push) for nid, (x, y) in placed.items()}

        result.update(placed)
        cursor_y = max(y + size_of(nid)[1] for nid, (_x, y) in placed.items()) + CHAIN_GAP

    return result


Rect = tuple[float, float, float, float]


@dataclass
class Box:
    """A backdrop, for layout_nested.

    Attributes:
        nodes: The nodes directly in it, not in a smaller box inside it.
        children: The boxes directly in it.
        rect: Where it is now: (x, y, w, h).
        locked: It must not move.
    """

    nodes: list[str]
    children: list[str] = field(default_factory=list)
    rect: Rect = (0.0, 0.0, 0.0, 0.0)
    locked: bool = False


def layout_nested(
    node_ids: list[str],
    size_of: SizeOf,
    is_locked: IsLocked,
    current_pos: PosOf,
    up_of: AdjacencyMap,
    down_of: AdjacencyMap,
    boxes: dict[str, Box],
    inner_origin: tuple[float, float],
    pad: float,
    inside: str | None = None,
    obstacles: Iterable[Rect] = (),
    input_order: InputOrder | None = None,
    anchor_of: AnchorOf | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[str, Rect]]:
    """Lay out nodes that sit in boxes (backdrops), boxes inside boxes included, without
    pulling any box apart.

    A box's contents are laid out inside it first: its nodes, and its own boxes, each laid
    out the same way and placed as one block. Then the box is one block where it sits, the
    size it now needs, wired to whatever is inside it is wired to. A box holding a locked
    node or a locked box, or locked itself, stays where it is, contents and all, and is an
    obstacle like a locked node.

    Args:
        node_ids: The nodes to lay out.
        size_of: Takes a node id and returns its (width, height).
        is_locked: Takes a node id and returns whether it must stay put.
        current_pos: Takes a node id and returns its current (x, y).
        up_of: Upstream neighbours of each node, both ends in node_ids.
        down_of: Downstream neighbours of each node, both ends in node_ids.
        boxes: Box id -> Box. A node is directly in one box at most. Box ids must not be
            node ids.
        inner_origin: Where a box's contents start, from its top-left corner.
        pad: Space left between a box's contents and its right and bottom edges.
        inside: Lay out only what is in this box, from its top-left corner, and fit the box
            around it. None: node_ids and the boxes they are in, as a whole graph.
        obstacles: (x, y, w, h) rects nothing may land on.
        input_order: As layout_positions takes it, for nodes; a box's inputs are its nodes'.
        anchor_of: As layout_positions takes it, for nodes.

    Returns:
        ({node id: (x, y)} for every node that moves, {box id: (x, y, w, h)} for every box
        that moves or is resized).
    """
    id_set = set(node_ids)
    under: dict[str, list[str]] = {}
    frozen: dict[str, bool] = {}

    def nodes_under(b: str) -> list[str]:
        if b not in under:
            found = [n for n in boxes[b].nodes if n in id_set]
            for c in boxes[b].children:
                found += nodes_under(c)
            under[b] = found
        return under[b]

    def is_frozen(b: str) -> bool:
        if b not in frozen:
            box = boxes[b]
            frozen[b] = (box.locked or any(is_locked(n) for n in box.nodes if n in id_set)
                         or any(is_frozen(c) for c in box.children))
        return frozen[b]

    def lay(nodes, children, origin, keep_clear):
        """Lay out nodes and boxes side by side. Returns positions, rects, and the bottom
        right corner of everything placed, or None when there was nothing."""
        nodes = [n for n in nodes if n in id_set]
        children = [c for c in children if nodes_under(c)]
        items = nodes + children
        if not items:
            return {}, {}, None
        inner = {}
        for c in children:
            if not is_frozen(c):
                rel_pos, rel_rects, corner = lay(boxes[c].nodes, boxes[c].children, inner_origin, ())
                inner[c] = (rel_pos, rel_rects, (corner[0] + pad, corner[1] + pad))
        rep = {n: n for n in nodes}
        for c in children:
            rep.update((n, c) for n in nodes_under(c))

        def size(i):
            if i in inner:
                return inner[i][2]
            return (boxes[i].rect[2], boxes[i].rect[3]) if i in boxes else size_of(i)

        def pos(i):
            return (boxes[i].rect[0], boxes[i].rect[1]) if i in boxes else current_pos(i)

        def locked(i):
            return is_frozen(i) if i in boxes else is_locked(i)

        item_up: AdjacencyMap = {}
        item_down: AdjacencyMap = {}
        for n, r in rep.items():
            for u in up_of.get(n, ()):
                if u in rep and rep[u] != r:
                    item_up.setdefault(r, set()).add(rep[u])
                    item_down.setdefault(rep[u], set()).add(r)
        members: dict[str, list[str]] = {}
        for n, r in rep.items():
            members.setdefault(r, []).append(n)

        def item_inputs(i):
            if input_order is None:
                return sorted(item_up.get(i, ()), key=lambda u: (pos(u)[1], u))
            found = [rep[u] for n in members.get(i, ()) for u in input_order(n) if u in rep and rep[u] != i]
            return list(dict.fromkeys(found))

        def item_anchor(i):
            if anchor_of is not None and i not in boxes:
                return anchor_of(i)
            return min(ANCHOR, size(i)[1] / 2)

        placed = layout_positions(items, size, locked, pos, item_up, item_down, origin=origin,
                                  obstacles=keep_clear, input_order=item_inputs, anchor_of=item_anchor)
        positions: dict[str, tuple[float, float]] = {}
        rects: dict[str, Rect] = {}
        for i, (x, y) in placed.items():
            if i in inner:
                rel_pos, rel_rects, (w, h) = inner[i]
                rects[i] = (x, y, w, h)
                positions.update((n, (x + rx, y + ry)) for n, (rx, ry) in rel_pos.items())
                rects.update((k, (x + r[0], y + r[1], r[2], r[3])) for k, r in rel_rects.items())
            else:
                positions[i] = (x, y)
        corner = (max(placed.get(i, pos(i))[0] + size(i)[0] for i in items),
                  max(placed.get(i, pos(i))[1] + size(i)[1] for i in items))
        return positions, rects, corner

    if inside is None:
        in_a_box = {n for box in boxes.values() for n in box.nodes}
        nested = {c for box in boxes.values() for c in box.children}
        loose = [n for n in node_ids if n not in in_a_box]
        positions, rects, _ = lay(loose, [b for b in boxes if b not in nested], None, obstacles)
        return positions, rects

    box = boxes[inside]
    x, y = box.rect[0], box.rect[1]
    positions, rects, corner = lay(box.nodes, box.children, (x + inner_origin[0], y + inner_origin[1]), obstacles)
    if corner is not None:
        rects[inside] = (x, y, corner[0] + pad - x, corner[1] + pad - y)
    return positions, rects


def grow_to_connected_subgraph(seed_ids: list[str], up_of: AdjacencyMap, down_of: AdjacencyMap) -> set[str]:
    """Every node reachable from the seeds through any connection, up or down.

    The maps are the FULL adjacency and may reference ids outside `seed_ids` -- that is the
    point: this is how "layout selected" finds everything the selection is wired to.

    Args:
        seed_ids: The nodes to start from.
        up_of: Upstream neighbours of each node.
        down_of: Downstream neighbours of each node.

    Returns:
        Every node reached, the seeds included.
    """
    visited: set[str] = set(seed_ids)
    frontier = list(seed_ids)
    while frontier:
        nid = frontier.pop()
        neighbors = up_of.get(nid, set()) | down_of.get(nid, set())
        for neighbor in neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return visited
