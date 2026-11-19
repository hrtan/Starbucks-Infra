"""Build and persist a RuntimeState from measured objectives and a trace graph.

A ``RuntimeState`` is deliberately not a single scalar: it carries per-objective
``MetricEstimate``s, the set of current bottlenecks (derived from the critical
path, so a component that is merely *busy* but overlapped is not mis-labelled as
a bottleneck), and the model/hardware/workload fingerprints that condition it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .infra_types import (
    Bottleneck,
    MetricEstimate,
    RuntimeInteractionGraph,
    RuntimeState,
)
from .trace_graph import critical_path_length


def state_fingerprint(commit_hash: str, fingerprints: list[dict]) -> str:
    canon = json.dumps([commit_hash, *fingerprints], sort_keys=True, default=str)
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]


def derive_bottlenecks(
    graph: RuntimeInteractionGraph, top_n: int = 8
) -> list[Bottleneck]:
    """The current bottlenecks: on-critical-path nodes, largest share first.

    A node's share is its *exclusive* critical time over the whole critical
    path, so a stage fully hidden under another is not offered as a target.
    """
    total = critical_path_length(graph)
    if total <= 0:
        return []
    rows = []
    on_path = set(graph.critical_path)
    for node in graph.nodes:
        if node.id in on_path and node.critical_ns > 0:
            share = node.critical_ns / total
            rows.append(
                Bottleneck(
                    node_id=node.id,
                    component=node.component,
                    resource=node.resource,
                    critical_share=share,
                    saturation=None,
                    evidence=[f"exclusive critical time {node.critical_ns}ns"],
                    confidence=1.0,
                )
            )
    rows.sort(key=lambda b: b.critical_share, reverse=True)
    return rows[:top_n]


def build_runtime_state(
    *,
    commit_hash: str,
    objectives: dict[str, MetricEstimate],
    graph: RuntimeInteractionGraph,
    model_fingerprint: dict | None = None,
    hardware_fingerprint: dict | None = None,
    workload_fingerprint: dict | None = None,
    invariants: dict | None = None,
    graph_ref: str = "",
    top_n_bottlenecks: int = 8,
) -> RuntimeState:
    model_fingerprint = model_fingerprint or {}
    hardware_fingerprint = hardware_fingerprint or {}
    workload_fingerprint = workload_fingerprint or {}
    state_id = state_fingerprint(
        commit_hash,
        [model_fingerprint, hardware_fingerprint, workload_fingerprint],
    )
    return RuntimeState(
        trace_nodes=len(getattr(graph, 'nodes', ()) or ()),
        state_id=state_id,
        commit_hash=commit_hash,
        model_fingerprint=model_fingerprint,
        hardware_fingerprint=hardware_fingerprint,
        workload_fingerprint=workload_fingerprint,
        objectives=objectives,
        bottlenecks=derive_bottlenecks(graph, top_n=top_n_bottlenecks),
        graph_ref=graph_ref,
        invariants=invariants or {},
    )


def save_state(path: Path, state: RuntimeState) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    return path


def load_state(path: Path) -> RuntimeState:
    return RuntimeState.from_dict(json.loads(path.read_text(encoding="utf-8")))