"""Build a RuntimeInteractionGraph from raw trace events.

The graph is constructed from *measured* dependency structure, never from a
hand-declared system map: parent/child spans give the call tree, and explicit
``dependency_ids`` give the cross-stream synchronisation edges that time overlap
alone cannot establish. The critical path is the longest chain through that DAG,
weighted by a node's *exclusive* time (a node's inclusive time already contains
its children, so adding inclusive weights would double-count).
"""

from __future__ import annotations

import json
from pathlib import Path

from .infra_types import (
    RuntimeEdge,
    RuntimeInteractionGraph,
    RuntimeNode,
    TraceEvent,
)

# Edge kinds for explicit cross-span dependencies carried in `dependency_ids`.
EDGE_KIND = "dependency"


def _nodes(events: list[TraceEvent]) -> dict[str, RuntimeNode]:
    by_id = {}
    children: dict[str, list[TraceEvent]] = {}
    roots: list[TraceEvent] = []
    for ev in events:
        by_id[ev.span_id] = ev
        if ev.parent_id and ev.parent_id in {e.span_id for e in events}:
            children.setdefault(ev.parent_id, []).append(ev)
        else:
            roots.append(ev)

    nodes: dict[str, RuntimeNode] = {}
    for ev in events:
        inclusive = max(0, ev.end_ns - ev.start_ns)
        kids = sum(
            max(0, c.end_ns - c.start_ns) for c in children.get(ev.span_id, [])
        )
        exclusive = max(0, inclusive - kids)
        node = RuntimeNode(
            id=ev.span_id,
            component=ev.component,
            kind=ev.layer,  # the stage/logical layer doubles as the node kind here
            layer=ev.layer,
            inclusive_ns=inclusive,
            exclusive_ns=exclusive,
            critical_ns=0,  # filled by the critical-path pass
            resource=f"{ev.device}:{ev.stream or 'default'}",
            attrs=dict(ev.attrs or {}),
        )
        nodes[ev.span_id] = node
    return nodes


def _edges(events: list[TraceEvent]) -> list[RuntimeEdge]:
    ids = {ev.span_id for ev in events}
    by_id = {ev.span_id: ev for ev in events}
    edges: list[RuntimeEdge] = []

    # Group children by parent and chain the *non-overlapping* ones on each
    # thread into a serial sequence. A single thread executes its sibling spans
    # one after another — a decode loop's 48 `embed -> transformer_layers`
    # calls are a serial chain, not a parallel fan — so the critical path is the
    # *sum* of their exclusive times, not the max. Overlapping siblings (real
    # parallel branches, e.g. compute hidden under a collective) stay fanned out
    # under the parent, because a single thread cannot genuinely overlap itself.
    children: dict[str, list[TraceEvent]] = {}
    for ev in events:
        if ev.parent_id and ev.parent_id in ids:
            children.setdefault(ev.parent_id, []).append(ev)

    for parent_id, kids in children.items():
        kids = sorted(kids, key=lambda e: (e.start_ns, e.end_ns))
        edges.append(RuntimeEdge(src=parent_id, dst=kids[0].span_id, kind="call", wait_ns=0, attrs={}))
        last = kids[0]
        for kid in kids[1:]:
            if kid.start_ns >= last.end_ns:
                edges.append(
                    RuntimeEdge(src=last.span_id, dst=kid.span_id, kind="call", wait_ns=0,
                                attrs={"sequential": True})
                )
                last = kid
            else:
                edges.append(RuntimeEdge(src=parent_id, dst=kid.span_id, kind="call", wait_ns=0, attrs={}))

    for ev in events:
        for dep in ev.dependency_ids:
            if dep in ids:
                # The wait is the real measured gap, not the time overlap. Without
                # a trustworthy clock alignment we refuse to claim one; 0 is fine
                # for the in-process spans the first graph is built from.
                edges.append(
                    RuntimeEdge(
                        src=dep,
                        dst=ev.span_id,
                        kind=EDGE_KIND,
                        wait_ns=0,
                        attrs={"correlation_id": ev.correlation_id or ""},
                    )
                )
    return edges


def _domain_aligned(events: list[TraceEvent]) -> bool:
    """Whether every event shares one clock domain (or carries an offset).

    When events span CPU/GPU/multi-process domains and no sync marker supplies a
    clock offset, cross-domain ``wait_ns`` is unknowable and a "global critical
    path" would be a guess. The v1 graph refuses rather than fabricates.
    """
    domains = {ev.clock_domain for ev in events}
    if len(domains) <= 1:
        return True
    return all(ev.clock_offset_ns is not None for ev in events)


def _critical_path(
    nodes: dict[str, RuntimeNode], edges: list[RuntimeEdge]
) -> tuple[list[str], dict[str, int]]:
    """Longest depend chain through the DAG, node-weight = exclusive time.

    Returns the ordered node ids on the critical path and a map from node id to
    its critical contribution (exclusive time on the path, else 0).
    """
    weight = {nid: max(0, nodes[nid].exclusive_ns) for nid in nodes}
    return _longest_path(nodes, edges, weight)


def _longest_path(
    nodes: dict[str, RuntimeNode], edges: list[RuntimeEdge], weight: dict[str, int]
) -> tuple[list[str], dict[str, int]]:
    from collections import deque

    ids = list(nodes)
    successors: dict[str, list[str]] = {nid: [] for nid in ids}
    predecessors: dict[str, list[tuple[str, int]]] = {nid: [] for nid in ids}
    indeg = {nid: 0 for nid in ids}
    for e in edges:
        if e.src in ids and e.dst in ids:
            successors[e.src].append(e.dst)
            predecessors[e.dst].append((e.src, max(0, e.wait_ns)))
            indeg[e.dst] += 1

    # Topological order (roots first), deterministic for reproducibility.
    order: list[str] = []
    queue = deque(sorted(n for n in ids if indeg[n] == 0))
    while queue:
        n = queue.popleft()
        order.append(n)
        for m in successors[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)

    # A cycle (shouldn't happen from a real trace) would leave nodes unordered;
    # fall back to time order rather than crashing the analysis.
    if len(order) != len(ids):
        order = sorted(ids, key=lambda nid: nodes[nid].inclusive_ns)

    # Forward DP: a node's finish value = its own weight plus the best of its
    # predecessors (including any synchronisation wait on the incoming edge).
    best = {nid: weight[nid] for nid in ids}
    prev = {nid: None for nid in ids}
    for nid in order:
        for src, wait in predecessors[nid]:
            cand = best[src] + wait + weight[nid]
            # `>=` (not `>`): a parent whose exclusive time was fully attributed
            # to its children has weight 0, and `cand == weight[nid] == best[nid]`
            # for a zero-weight predecessor must still record the link, or the
            # reconstructed path silently drops that parent from the chain.
            if cand >= best[nid] and (prev[nid] is None or cand > best[nid]):
                best[nid] = cand
                prev[nid] = src

    end = max(ids, key=lambda nid: best[nid]) if ids else None
    path: list[str] = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    on_path = set(path)
    critical = {nid: (weight[nid] if nid in on_path else 0) for nid in ids}
    return path, critical


def build_graph(
    events: list[TraceEvent],
    *,
    workload_hash: str = "",
    environment_hash: str = "",
) -> RuntimeInteractionGraph:
    """Assemble nodes, edges and the critical path from a list of span events."""
    node_map = _nodes(events)
    edge_list = _edges(events)
    critical_path: list[str] = []
    if _domain_aligned(events) and node_map:
        critical_path, critical_ns = _critical_path(node_map, edge_list)
        for nid, ns in critical_ns.items():
            node_map[nid].critical_ns = ns
    # Order nodes deterministically (by id) so the stored graph is reproducible.
    nodes = [node_map[nid] for nid in sorted(node_map)]
    return RuntimeInteractionGraph(
        nodes=nodes,
        edges=edge_list,
        critical_path=critical_path,
        workload_hash=workload_hash,
        environment_hash=environment_hash,
    )


def critical_path_length(graph: RuntimeInteractionGraph) -> int:
    """Total exclusive time consumed on the critical path (nanoseconds)."""
    total = 0
    on_path = set(graph.critical_path)
    for node in graph.nodes:
        if node.id in on_path:
            total += max(0, node.exclusive_ns)
    return total


def critical_path_of(
    nodes: list[RuntimeNode], edges: list[RuntimeEdge]
) -> tuple[list[str], int]:
    """Recompute the critical path of an arbitrary node/edge set.

    Counterfactual replay mutates node times and needs the *new* critical path,
    so the DP is exposed here rather than only inside ``build_graph``.
    """
    node_map = {n.id: n for n in nodes}
    weight = {nid: max(0, node_map[nid].exclusive_ns) for nid in node_map}
    path, critical = _longest_path(node_map, edges, weight)
    total = sum(critical[nid] for nid in path)
    return path, total


def save_graph(path: Path, graph: RuntimeInteractionGraph) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    return path


def load_graph(path: Path) -> RuntimeInteractionGraph:
    return RuntimeInteractionGraph.from_dict(
        json.loads(path.read_text(encoding="utf-8"))
    )


def events_from_raw(rows: list[dict]) -> list[TraceEvent]:
    """Parse the raw span dicts a grader emits into ``TraceEvent``s.

    The grader writes plain JSON (no trace-level fields it does not know about);
    this is where those rows become typed events with the fields the graph
    builder reads (clock domain, dependency ids, counters).
    """
    events: list[TraceEvent] = []
    for r in rows:
        events.append(
            TraceEvent(
                trace_id=str(r.get("trace_id", "")),
                span_id=str(r["span_id"]),
                parent_id=r.get("parent_id"),
                process_id=str(r.get("process_id", "cand")),
                thread_id=str(r.get("thread_id", "main")),
                component=str(r.get("component", "")),
                layer=str(r.get("layer", "")),
                start_ns=int(r["start_ns"]),
                end_ns=int(r["end_ns"]),
                clock_domain=str(r.get("clock_domain", "cpu")),
                clock_offset_ns=r.get("clock_offset_ns"),
                clock_drift_ppm=r.get("clock_drift_ppm"),
                sync_marker_id=r.get("sync_marker_id"),
                device=str(r.get("device", "cpu")),
                stream=r.get("stream"),
                correlation_id=r.get("correlation_id"),
                dependency_ids=list(r.get("dependency_ids", [])),
                bytes_read=r.get("bytes_read"),
                bytes_written=r.get("bytes_written"),
                counters=dict(r.get("counters", {})),
                attrs=dict(r.get("attrs", {})),
            )
        )
    return events