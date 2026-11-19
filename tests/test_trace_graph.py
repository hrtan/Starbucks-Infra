"""The RuntimeInteractionGraph: nesting, explicit sync, and clock alignment.

The graph must come from measured dependency structure, not from timestamps
alone. These tests pin three properties: parent/child spans nest into ``call``
edges and a weighted critical path; explicit ``dependency_ids`` create cross-
stream edges; and a graph that cannot align its clock domains refuses to claim a
global critical path rather than guessing one.
"""

from __future__ import annotations

from bayes.infra_types import TraceEvent
from bayes.trace_graph import build_graph, critical_path_length, events_from_raw


def _ev(span_id, *, parent=None, start, end, domain="cpu", deps=(), offset=None):
    return TraceEvent(
        trace_id="t",
        span_id=span_id,
        parent_id=parent,
        process_id="p",
        thread_id="m",
        component=span_id,
        layer=span_id,
        start_ns=start,
        end_ns=end,
        clock_domain=domain,
        clock_offset_ns=offset,
        dependency_ids=list(deps),
    )


def test_nested_spans_nest_and_critical_path_matches_exclusive_time():
    # run (inclusive 100) with two non-overlapping sequential children a(10-70)
    # and b(70-100). A single thread runs them one after another, so the critical
    # path is run -> a -> b and its length is the *sum* of exclusive times.
    events = [
        _ev("run", start=0, end=100),
        _ev("a", parent="run", start=10, end=70),
        _ev("b", parent="run", start=70, end=100),
    ]
    g = build_graph(events)
    nodes = {n.id: n for n in g.nodes}
    assert nodes["run"].inclusive_ns == 100
    assert nodes["run"].exclusive_ns == 10
    assert nodes["a"].exclusive_ns == 60
    assert nodes["b"].exclusive_ns == 30
    # run -> a -> b, length = 10 + 60 + 30 = 100 (the full serial time).
    assert g.critical_path == ["run", "a", "b"]
    assert critical_path_length(g) == 100


def test_sequential_decode_steps_chain_into_a_serial_critical_path():
    # A decode loop: 3 token steps, each `embed -> transformer_layers`. All spans
    # are non-overlapping siblings under `run`; they must chain into one serial
    # path whose length is the sum, not the max of one stage call.
    events = [
        _ev("run", start=0, end=90),
        _ev("e1", parent="run", start=0, end=10),
        _ev("t1", parent="run", start=10, end=30),
        _ev("e2", parent="run", start=30, end=40),
        _ev("t2", parent="run", start=40, end=60),
        _ev("e3", parent="run", start=60, end=70),
        _ev("t3", parent="run", start=70, end=90),
    ]
    g = build_graph(events)
    assert g.critical_path == ["run", "e1", "t1", "e2", "t2", "e3", "t3"]
    assert critical_path_length(g) == 90
    # The component headroom must account for ALL its repeated calls, so zeroing
    # one component shortens the path by that component's serial total.
    from bayes.counterfactual import replay_scaled_length

    base = critical_path_length(g)
    shortened = replay_scaled_length(g, ["t1", "t2", "t3"], 0.0)
    assert base - shortened == 20 + 20 + 20


def test_explicit_dependency_creates_cross_stream_edge():
    # Two roots, and b declares a dependency on a. Without the explicit id the
    # time overlap would look like nesting; the edge says otherwise.
    events = [
        _ev("a", start=0, end=50),
        _ev("b", start=50, end=100, deps=("a",)),
        _ev("c", start=0, end=10),
    ]
    g = build_graph(events)
    dependency_edges = [e for e in g.edges if e.kind == "dependency"]
    assert len(dependency_edges) == 1
    assert dependency_edges[0].src == "a"
    assert dependency_edges[0].dst == "b"


def test_unaliased_clock_domains_refuse_global_critical_path():
    events = [
        _ev("cpu0", start=0, end=100, domain="cpu"),
        _ev("gpu0", start=1000, end=2000, domain="gpu"),  # no offset -> unknowable wait
    ]
    g = build_graph(events)
    assert g.critical_path == []
    # The nodes are still there; only the cross-domain claim is withheld.
    assert {n.id for n in g.nodes} == {"cpu0", "gpu0"}


def test_clock_offsets_allow_cross_domain_critical_path():
    events = [
        _ev("cpu0", start=0, end=100, domain="cpu", offset=0),
        _ev("gpu0", start=1000, end=2000, domain="gpu", offset=1000),
    ]
    g = build_graph(events)
    assert len(g.critical_path) == 1


def test_events_from_raw_parses_grader_rows():
    rows = [
        {"trace_id": "pipeline", "span_id": "s1", "parent_id": None,
         "start_ns": 0, "end_ns": 100, "component": "run", "layer": "run",
         "process_id": "cand", "thread_id": "main", "clock_domain": "cpu"}
    ]
    events = events_from_raw(rows)
    assert events[0].span_id == "s1"
    assert events[0].component == "run"
    assert events[0].clock_domain == "cpu"


def test_graph_roundtrips_through_json(tmp_path):
    events = [_ev("run", start=0, end=100), _ev("a", parent="run", start=0, end=80)]
    g = build_graph(events)
    from bayes.trace_graph import load_graph, save_graph

    save_graph(tmp_path / "g.json", g)
    g2 = load_graph(tmp_path / "g.json")
    assert [n.component for n in g2.nodes] == [n.component for n in g.nodes]
    assert g2.critical_path == g.critical_path