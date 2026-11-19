"""Counterfactual end-to-end headroom and cross-component synergy.

The question "is component c worth optimizing" is *not* "does c consume time" —
a component fully hidden under another on the critical path has zero headroom.
This module computes, by replaying the measured dependency DAG with a component's
time scaled toward zero, how much the *critical path* (and hence the end-to-end
latency objective) could actually shrink, plus the pair synergy that says two
components are worth joining into one intervention.

This is a screening aid, not ground truth: replay cannot simulate control-flow
changes, and its error must be recorded against real measurements later.
"""

from __future__ import annotations

from dataclasses import replace

from .infra_types import (
    CounterfactualReport,
    InterventionResult,
    InterventionSpec,
    RuntimeInteractionGraph,
    RuntimeNode,
    RuntimeState,
)
from .trace_graph import critical_path_length, critical_path_of


def _scale_exclusive(nodes: list[RuntimeNode], targets: set[str], factor: float) -> list[RuntimeNode]:
    """Clone nodes with the exclusive time of ``targets`` multiplied by ``factor``."""
    out = []
    for n in nodes:
        ex = int(n.exclusive_ns * factor) if n.id in targets else n.exclusive_ns
        out.append(replace(n, exclusive_ns=max(0, ex), critical_ns=0))
    return out


def replay_scaled_length(
    graph: RuntimeInteractionGraph, targets: list[str], factor: float
) -> int:
    """Critical-path length if the target nodes' time is scaled by ``factor``.

    ``factor=0`` is the "this component is free" counterfactual; ``0.25`` / ``0.5``
    are the gentler versions used for a bounded, deterministic headroom curve.
    """
    _, length = critical_path_of(_scale_exclusive(graph.nodes, set(targets), factor), graph.edges)
    return length


def _node_ids(graph: RuntimeInteractionGraph, components: set[str]) -> list[str]:
    return [n.id for n in graph.nodes if n.component in components]


def single_component_headroom(graph: RuntimeInteractionGraph) -> dict[str, float]:
    """Per-component headroom: how much the critical path could shrink if that
    component were free. A component off the critical path yields 0."""
    base = critical_path_length(graph)
    out: dict[str, float] = {}
    for component in {n.component for n in graph.nodes}:
        ids = _node_ids(graph, {component})
        out[component] = base - replay_scaled_length(graph, ids, 0.0)
    return out


def pair_synergy(graph: RuntimeInteractionGraph, top_n: int = 8) -> dict[tuple[str, str], float]:
    """Synergy for critical-path Top-N component pairs.

    ``S(c,d) = H(c,d) - H(c) - H(d)``; positive means the joint intervention
    beats the sum of its parts (e.g. compute/communication overlap).
    """
    base = critical_path_length(graph)
    headroom = single_component_headroom(graph)
    ordered = sorted(headroom, key=lambda c: headroom[c], reverse=True)[:top_n]
    synergy: dict[tuple[str, str], float] = {}
    for i, c in enumerate(ordered):
        for d in ordered[i + 1 :]:
            ids = _node_ids(graph, {c, d})
            h_cd = base - replay_scaled_length(graph, ids, 0.0)
            s = h_cd - headroom[c] - headroom[d]
            # Only keep pairs worth a second look; the rest are exact-zero noise.
            if abs(s) > 1e-9:
                synergy[(c, d)] = s
    return synergy


def estimate_headroom_and_synergy(
    graph: RuntimeInteractionGraph, state: RuntimeState | None = None, top_n: int = 8
) -> CounterfactualReport:
    """The full counterfactual report for one runtime state."""
    return CounterfactualReport(
        baseline_state_ref=(state.state_id if state else ""),
        single_component_headroom=single_component_headroom(graph),
        pair_synergy=pair_synergy(graph, top_n=top_n),
        assumptions=[
            "time-based utility only; latency / critical path is the objective direction",
            "trace replay holds the dependency DAG fixed (no control-flow changes)",
            "off-critical-path time is assumed not to become critical",
        ],
        replay_error_history={},
    )


def render_headroom(report: CounterfactualReport, top_n: int = 6) -> str:
    """The headroom estimate, as the hypothesis agent should see it.

    This number already decides things: ``end_to_end_headroom`` rejects a
    candidate whose target measures off the critical path. It was computed
    every generation, used as that gate, and never shown to the agent being
    gated -- the hypothesis prompt has carried a ``{headroom}`` slot for as
    long as it has existed and no caller ever filled it. So the loop asked
    for twenty ideas from someone who could not see the ruler they would be
    measured against, and then discarded the ones that missed.

    Rendered with its own caveats because the module's first paragraph is
    emphatic that this is a screening aid: replay holds the dependency graph
    fixed, so it cannot see a transformation that changes control flow, and
    a component it scores at zero is one that *this* trace could not show on
    the critical path -- not one that is proven irrelevant.
    """
    single = {c: v for c, v in report.single_component_headroom.items() if v > 0}
    if not single:
        return ""
    ranked = sorted(single.items(), key=lambda kv: -kv[1])[:top_n]
    lines = [
        "END-TO-END HEADROOM (critical-path replay: how much the step could shrink",
        "if that component were free. A component that is busy but fully overlapped",
        "scores zero, and a hypothesis targeting one is rejected before it is built.)",
    ]
    lines += [f"  {c:<28} {v / 1e6:8.3f} ms" for c, v in ranked]
    pairs = sorted(report.pair_synergy.items(), key=lambda kv: -kv[1])[:3]
    pairs = [(p, s) for p, s in pairs if s > 0]
    if pairs:
        lines.append("  joint moves worth more than the sum of their parts:")
        lines += [f"    {a} + {b:<22} +{s / 1e6:.3f} ms beyond doing either alone"
                  for (a, b), s in pairs]
    lines.append("  Replay keeps the dependency graph fixed, so it cannot model a change "
                 "to control flow; a zero here means this trace could not show the "
                 "component on the critical path, not that it is proven irrelevant.")
    return "\n".join(lines) + "\n\n"


def apply_intervention(spec: InterventionSpec, graph: RuntimeInteractionGraph) -> InterventionResult:
    """A first-stage counterfactual: replay-scale the target nodes and report the
    predicted critical-path objective. No real execution happens here."""
    factors = {0: 1.0, 0.25: 0.75, 0.5: 0.5, 1.0: 0.0}
    factor = factors.get(spec.params.get("scale", 0), 1.0)
    new_len = replay_scaled_length(graph, spec.targets, factor)
    return InterventionResult(
        predicted_objectives={"critical_path_ns": new_len},
        measured_objectives=None,
        repetitions=0,
        variance={},
        correctness=None,
        evidence_refs=[f"replay_scale {factor} on {len(spec.targets)} nodes"],
    )


def oriented_utility(objectives: dict[str, float], directions: dict[str, str]) -> float:
    """A direction-consistent scalar utility (higher is better).

    Throughput keeps its sign; latency/memory are negated. This is the single
    quantity counterfactual headroom must *increase*; a bare multi-objective sum
    with mixed signs would reward the wrong direction.
    """
    total = 0.0
    for key, value in objectives.items():
        total += float(value) if directions.get(key, "max") == "max" else -float(value)
    return total


def constraint_violations(objectives: dict[str, float], constraints: dict) -> list[str]:
    """Hard constraints are satisfied or not — never traded off by the utility.

    ``constraints`` maps objective name -> dict with an optional ``max`` bound and
    a ``min`` bound; a value outside either is a violation that makes the state
    infeasible regardless of how good the scalar utility looks.
    """
    reasons: list[str] = []
    for key, spec in constraints.items():
        if key not in objectives:
            continue
        value = objectives[key]
        if "max" in spec and value > spec["max"]:
            reasons.append(f"{key} {value} > max {spec['max']}")
        if "min" in spec and value < spec["min"]:
            reasons.append(f"{key} {value} < min {spec['min']}")
    return reasons