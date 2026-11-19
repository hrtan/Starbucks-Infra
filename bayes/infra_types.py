"""Structured data contracts for the inference-infra evolution path.

Every type is a plain ``dataclass`` with a JSON round-trip (``to_dict`` /
``from_dict``), because these objects are the unit of persistence: a runtime
state, a hypothesis, a judgment and a transition are each written to their own
file under the run's ``shared/`` tree and read back across process boundaries and
restarts.

Design note: the *knowledge unit* is a state transition (see ``TransitionCase``),
not a scalar ``plan -> score`` relation. The types here express "in what runtime
state was what cross-layer intervention attempted, and where did the bottleneck
move to" — that is what the case-based ICL judge reasons over.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field

# Bump whenever any of these on-disk shapes change; readers migrate lazily.
SCHEMA_VERSION = 2


def _as_mapping(value) -> dict:
    """``preconditions`` as a dict, whatever shape the model emitted.

    Declared an object, emitted as a dict, a list of pairs, a list of
    sentences, or one sentence. Normalised here, where a hypothesis is built,
    so no consumer downstream ever sees the other shapes: on h3-video gen 16
    a list of sentences reached ``dict(...)`` in the recipe library and
    crashed the driver four times at the end of a measured generation.
    Prose is kept under ``text`` rather than dropped.
    """
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (list, tuple)):
        merged: dict = {}
        prose: list[str] = []
        for item in value:
            if isinstance(item, dict):
                merged.update(item)
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merged[item[0]] = item[1]
            elif isinstance(item, str) and item.strip():
                prose.append(item.strip())
        if prose:
            merged.setdefault("text", " | ".join(prose))
        return merged
    if isinstance(value, str) and value.strip():
        return {"text": value.strip()}
    return {}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


# --- Runtime interaction graph (section 3) -----------------------------------


@dataclass
class TraceEvent:
    trace_id: str
    span_id: str
    parent_id: str | None
    process_id: str
    thread_id: str
    component: str
    layer: str
    start_ns: int
    end_ns: int
    clock_domain: str
    clock_offset_ns: int | None = None
    clock_drift_ppm: float | None = None
    sync_marker_id: str | None = None
    device: str = "cpu"
    stream: str | None = None
    correlation_id: str | None = None
    dependency_ids: list[str] = field(default_factory=list)
    bytes_read: int | None = None
    bytes_written: int | None = None
    counters: dict[str, float] = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _json_safe(self.__dict__.copy())

    @classmethod
    def from_dict(cls, d: dict) -> TraceEvent:
        return cls(
            trace_id=d["trace_id"],
            span_id=d["span_id"],
            parent_id=d.get("parent_id"),
            process_id=d["process_id"],
            thread_id=d["thread_id"],
            component=d["component"],
            layer=d["layer"],
            start_ns=d["start_ns"],
            end_ns=d["end_ns"],
            clock_domain=d["clock_domain"],
            clock_offset_ns=d.get("clock_offset_ns"),
            clock_drift_ppm=d.get("clock_drift_ppm"),
            sync_marker_id=d.get("sync_marker_id"),
            device=d.get("device", "cpu"),
            stream=d.get("stream"),
            correlation_id=d.get("correlation_id"),
            dependency_ids=d.get("dependency_ids", []),
            bytes_read=d.get("bytes_read"),
            bytes_written=d.get("bytes_written"),
            counters=d.get("counters", {}),
            attrs=d.get("attrs", {}),
        )


@dataclass
class RuntimeNode:
    id: str
    component: str
    kind: str
    layer: str
    inclusive_ns: int
    exclusive_ns: int
    critical_ns: int
    resource: str
    attrs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _json_safe(self.__dict__.copy())

    @classmethod
    def from_dict(cls, d: dict) -> RuntimeNode:
        return cls(
            id=d["id"],
            component=d["component"],
            kind=d["kind"],
            layer=d["layer"],
            inclusive_ns=d["inclusive_ns"],
            exclusive_ns=d["exclusive_ns"],
            critical_ns=d["critical_ns"],
            resource=d["resource"],
            attrs=d.get("attrs", {}),
        )


@dataclass
class RuntimeEdge:
    src: str
    dst: str
    kind: str  # call | data | sync | contention | control
    wait_ns: int
    bytes: int | None = None
    attrs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _json_safe(self.__dict__.copy())

    @classmethod
    def from_dict(cls, d: dict) -> RuntimeEdge:
        return cls(
            src=d["src"],
            dst=d["dst"],
            kind=d["kind"],
            wait_ns=d["wait_ns"],
            bytes=d.get("bytes"),
            attrs=d.get("attrs", {}),
        )


@dataclass
class RuntimeInteractionGraph:
    nodes: list[RuntimeNode]
    edges: list[RuntimeEdge]
    critical_path: list[str]
    workload_hash: str
    environment_hash: str

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "critical_path": list(self.critical_path),
            "workload_hash": self.workload_hash,
            "environment_hash": self.environment_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> RuntimeInteractionGraph:
        return cls(
            nodes=[RuntimeNode.from_dict(n) for n in d["nodes"]],
            edges=[RuntimeEdge.from_dict(e) for e in d["edges"]],
            critical_path=list(d.get("critical_path", [])),
            workload_hash=d.get("workload_hash", ""),
            environment_hash=d.get("environment_hash", ""),
        )


# --- RuntimeState (section 3.2) ----------------------------------------------


@dataclass
class MetricEstimate:
    value: float
    n: int
    std_error: float | None = None

    def to_dict(self) -> dict:
        return {"value": self.value, "n": self.n, "std_error": self.std_error}

    @classmethod
    def from_dict(cls, d: dict) -> MetricEstimate:
        return cls(value=d["value"], n=d.get("n", 1), std_error=d.get("std_error"))


@dataclass
class Bottleneck:
    node_id: str
    component: str
    resource: str
    critical_share: float
    saturation: float | None = None
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "component": self.component,
            "resource": self.resource,
            "critical_share": self.critical_share,
            "saturation": self.saturation,
            "evidence": list(self.evidence),
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Bottleneck:
        return cls(
            node_id=d["node_id"],
            component=d["component"],
            resource=d["resource"],
            critical_share=d["critical_share"],
            saturation=d.get("saturation"),
            evidence=d.get("evidence", []),
            confidence=d.get("confidence", 0.0),
        )


@dataclass
class RuntimeState:
    state_id: str
    commit_hash: str
    model_fingerprint: dict = field(default_factory=dict)
    hardware_fingerprint: dict = field(default_factory=dict)
    workload_fingerprint: dict = field(default_factory=dict)
    objectives: dict[str, MetricEstimate] = field(default_factory=dict)
    bottlenecks: list[Bottleneck] = field(default_factory=list)
    graph_ref: str = ""
    # How many nodes the trace this state was built from actually had.
    # `graph_ref` cannot answer that: it is just the commit prefix, so it is
    # non-empty even when the grader reported no trace events at all and the
    # graph came out with zero nodes. Without this, an empty `bottlenecks`
    # renders as "(none)", which reads as "measured, nothing stood out" when
    # the truth is "never measured". ``None`` means the record predates this
    # field -- unknown, not zero, so old runs are not relabelled.
    trace_nodes: int | None = None
    invariants: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "state_id": self.state_id,
            "commit_hash": self.commit_hash,
            "model_fingerprint": _json_safe(self.model_fingerprint),
            "hardware_fingerprint": _json_safe(self.hardware_fingerprint),
            "workload_fingerprint": _json_safe(self.workload_fingerprint),
            "objectives": {k: v.to_dict() for k, v in self.objectives.items()},
            "bottlenecks": [b.to_dict() for b in self.bottlenecks],
            "graph_ref": self.graph_ref,
            "trace_nodes": self.trace_nodes,
            "invariants": _json_safe(self.invariants),
        }

    @classmethod
    def from_dict(cls, d: dict) -> RuntimeState:
        return cls(
            state_id=d["state_id"],
            commit_hash=d.get("commit_hash", ""),
            model_fingerprint=d.get("model_fingerprint", {}),
            hardware_fingerprint=d.get("hardware_fingerprint", {}),
            workload_fingerprint=d.get("workload_fingerprint", {}),
            objectives={k: MetricEstimate.from_dict(v) for k, v in d.get("objectives", {}).items()},
            bottlenecks=[Bottleneck.from_dict(b) for b in d.get("bottlenecks", [])],
            graph_ref=d.get("graph_ref", ""),
            trace_nodes=d.get("trace_nodes"),
            invariants=d.get("invariants", {}),
        )


# --- Counterfactual headroom (section 4) -------------------------------------


@dataclass
class InterventionSpec:
    intervention_id: str
    targets: list[str]
    mode: str  # replay_scale | bypass | knob
    params: dict = field(default_factory=dict)


@dataclass
class InterventionResult:
    predicted_objectives: dict[str, float]
    measured_objectives: dict[str, float] | None
    repetitions: int
    variance: dict[str, float]
    correctness: bool | None = None
    evidence_refs: list[str] = field(default_factory=list)


@dataclass
class CounterfactualReport:
    baseline_state_ref: str
    single_component_headroom: dict[str, float]
    pair_synergy: dict[tuple[str, str], float]
    assumptions: list[str] = field(default_factory=list)
    replay_error_history: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "baseline_state_ref": self.baseline_state_ref,
            "single_component_headroom": dict(self.single_component_headroom),
            # tuple keys survive JSON as "a||b" so they round-trip deterministically.
            "pair_synergy": {
                "||".join(k): v for k, v in self.pair_synergy.items()
            },
            "assumptions": list(self.assumptions),
            "replay_error_history": dict(self.replay_error_history),
        }

    @classmethod
    def from_dict(cls, d: dict) -> CounterfactualReport:
        return cls(
            baseline_state_ref=d.get("baseline_state_ref", ""),
            single_component_headroom=d.get("single_component_headroom", {}),
            pair_synergy={
                tuple(k.split("||")): v for k, v in d.get("pair_synergy", {}).items()
            },
            assumptions=d.get("assumptions", []),
            replay_error_history=d.get("replay_error_history", {}),
        )


# --- Structured cross-layer hypothesis (section 5) ----------------------------


@dataclass
class InfraOperation:
    layer: str  # scheduler | memory | runtime | kernel | communication
    component: str
    symbol: str | None
    action: str
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "component": self.component,
            "symbol": self.symbol,
            "action": self.action,
            "params": _json_safe(self.params),
        }

    @classmethod
    def from_dict(cls, d: dict) -> InfraOperation:
        return cls(
            layer=d["layer"],
            component=d["component"],
            symbol=d.get("symbol"),
            action=d["action"],
            params=d.get("params", {}),
        )


@dataclass
class ExpectedTransition:
    relieved_bottlenecks: list[str]
    expected_new_bottlenecks: list[str]
    metric_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "relieved_bottlenecks": list(self.relieved_bottlenecks),
            "expected_new_bottlenecks": list(self.expected_new_bottlenecks),
            "metric_ranges": {k: list(v) for k, v in self.metric_ranges.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> ExpectedTransition:
        return cls(
            relieved_bottlenecks=d.get("relieved_bottlenecks", []),
            expected_new_bottlenecks=d.get("expected_new_bottlenecks", []),
            metric_ranges={
                k: tuple(v) for k, v in d.get("metric_ranges", {}).items()
            },
        )


@dataclass
class FalsificationTest:
    metric: str
    condition: str
    minimum_effect: float | None = None

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "condition": self.condition,
            "minimum_effect": self.minimum_effect,
        }

    @classmethod
    def from_dict(cls, d: dict) -> FalsificationTest:
        return cls(
            metric=d["metric"],
            condition=d["condition"],
            minimum_effect=d.get("minimum_effect"),
        )


@dataclass
class InfraHypothesis:
    schema_version: int
    summary: str
    target_bottleneck: str
    preconditions: dict
    operations: list[InfraOperation]
    mechanism: str
    expected_transition: ExpectedTransition
    invariants: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    falsification_tests: list[FalsificationTest] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    # Which kind of move this is relative to its parent -- deepen, broaden,
    # repair, simplify, backtrack. The brood prompt has always asked for it
    # ("put the strategy key in each hypothesis's `strategy` field") and this
    # class had nowhere to put it, so every label the model wrote was dropped
    # at parse time: 61 stored hypotheses, not one of them carrying a kind.
    #
    # Without it the declared 7:5:3:3:2 mix is a prior nothing can ever
    # update, and "which kind of move actually pays here" is unanswerable
    # from a finished run's own records.
    strategy: str = ""
    # Where in the parent's code the plan lands: [{"file", "symbol"}], each
    # annotated with "verified" once the driver has looked the symbol up in
    # the parent tree. The target used to be free text only, and
    # `operations[].symbol` was null on about half of all operations, so
    # nothing could check that a plan was about code that exists.
    code_refs: list[dict] = field(default_factory=list)

    @property
    def hypothesis_id(self) -> str:
        # Stable identity independent of any generated plan text: the pre-state
        # fingerprint plus a digest of the operations is what makes a hypothesis
        # referenceable across a plan that renders it to prose and back.
        import hashlib

        canon = "|".join(
            f"{op.layer}:{op.component}:{op.action}" for op in sorted(
                self.operations, key=lambda o: (o.layer, o.component, o.action)
            )
        )
        return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]

    def __post_init__(self) -> None:
        self.preconditions = _as_mapping(self.preconditions)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "summary": self.summary,
            "target_bottleneck": self.target_bottleneck,
            "preconditions": _json_safe(self.preconditions),
            "operations": [o.to_dict() for o in self.operations],
            "mechanism": self.mechanism,
            "expected_transition": self.expected_transition.to_dict(),
            "invariants": list(self.invariants),
            "risks": list(self.risks),
            "falsification_tests": [f.to_dict() for f in self.falsification_tests],
            "evidence_refs": list(self.evidence_refs),
            "strategy": self.strategy,
            "code_refs": [dict(r) for r in self.code_refs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> InfraHypothesis:
        return cls(
            schema_version=d["schema_version"],
            summary=d["summary"],
            target_bottleneck=d["target_bottleneck"],
            preconditions=d.get("preconditions", {}),
            operations=[InfraOperation.from_dict(o) for o in d["operations"]],
            mechanism=d["mechanism"],
            expected_transition=ExpectedTransition.from_dict(d["expected_transition"]),
            invariants=d.get("invariants", []),
            risks=d.get("risks", []),
            falsification_tests=[
                FalsificationTest.from_dict(f) for f in d.get("falsification_tests", [])
            ],
            evidence_refs=d.get("evidence_refs", []),
            # Normalised, because the label travels through a model: "Deepen"
            # and " deepen " are the same kind. An unrecognised value is kept
            # verbatim rather than blanked -- a strategy that shows up as junk
            # is a prompt bug, and silently dropping it would hide that.
            strategy=str(d.get("strategy") or "").strip().lower(),
            code_refs=[dict(r) for r in (d.get("code_refs") or []) if isinstance(r, dict)],
        )


# --- Bottleneck migration (section 6) ----------------------------------------


@dataclass
class StateTransition:
    transition_id: str
    parent_state_ref: str
    child_state_ref: str
    hypothesis_id: str
    objective_delta: dict[str, float]
    relieved: list[str]
    emerged: list[str]
    unchanged: list[str] = field(default_factory=list)
    bottleneck_moved: bool = False
    measured_noise: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "transition_id": self.transition_id,
            "parent_state_ref": self.parent_state_ref,
            "child_state_ref": self.child_state_ref,
            "hypothesis_id": self.hypothesis_id,
            "objective_delta": _json_safe(self.objective_delta),
            "relieved": list(self.relieved),
            "emerged": list(self.emerged),
            "unchanged": list(self.unchanged),
            "bottleneck_moved": self.bottleneck_moved,
            "measured_noise": _json_safe(self.measured_noise),
        }

    @classmethod
    def from_dict(cls, d: dict) -> StateTransition:
        return cls(
            transition_id=d["transition_id"],
            parent_state_ref=d.get("parent_state_ref", ""),
            child_state_ref=d.get("child_state_ref", ""),
            hypothesis_id=d.get("hypothesis_id", ""),
            objective_delta=d.get("objective_delta", {}),
            relieved=d.get("relieved", []),
            emerged=d.get("emerged", []),
            unchanged=d.get("unchanged", []),
            bottleneck_moved=d.get("bottleneck_moved", False),
            measured_noise=d.get("measured_noise", {}),
        )


# --- TransitionCase (the ICL knowledge unit, section 7.2) --------------------


@dataclass
class TransitionCase:
    case_id: str
    decision_timestamp: str
    result_timestamp: str | None
    parent_commit: str
    candidate_commit: str | None
    workload_split: str
    pre_state_summary: dict
    hypothesis: InfraHypothesis
    code_diff_ref: str
    status: str
    outcome: dict | None = None
    post_state_summary: dict | None = None
    transition: StateTransition | None = None
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "case_id": self.case_id,
            "decision_timestamp": self.decision_timestamp,
            "result_timestamp": self.result_timestamp,
            "parent_commit": self.parent_commit,
            "candidate_commit": self.candidate_commit,
            "workload_split": self.workload_split,
            "pre_state_summary": _json_safe(self.pre_state_summary),
            "hypothesis": self.hypothesis.to_dict(),
            "code_diff_ref": self.code_diff_ref,
            "status": self.status,
            "outcome": _json_safe(self.outcome),
            "post_state_summary": _json_safe(self.post_state_summary),
            "transition": self.transition.to_dict() if self.transition else None,
            "provenance": _json_safe(self.provenance),
        }

    @classmethod
    def from_dict(cls, d: dict) -> TransitionCase:
        return cls(
            case_id=d["case_id"],
            decision_timestamp=d.get("decision_timestamp", ""),
            result_timestamp=d.get("result_timestamp"),
            parent_commit=d.get("parent_commit", ""),
            candidate_commit=d.get("candidate_commit"),
            workload_split=d.get("workload_split", ""),
            pre_state_summary=d.get("pre_state_summary", {}),
            hypothesis=InfraHypothesis.from_dict(d["hypothesis"]),
            code_diff_ref=d.get("code_diff_ref", ""),
            status=d.get("status", ""),
            outcome=d.get("outcome"),
            post_state_summary=d.get("post_state_summary"),
            transition=StateTransition.from_dict(d["transition"]) if d.get("transition") else None,
            provenance=d.get("provenance", {}),
        )


# --- Case retrieval (section 7.3) --------------------------------------------


@dataclass
class RetrievalSupport:
    nearest_case_ids: list[str]
    distances: list[float]
    coverage: float
    unsupported_dimensions: list[str]
    effective_case_count: float


# --- ICL judgment (section 7.5) ----------------------------------------------


def _floats3(v):
    """Coerce an elicited interval to a 3-tuple of floats; model output is not
    promised to be a well-formed ``[lo, center, hi]``."""
    if not isinstance(v, (list, tuple)):
        v = [0.0, 0.0, 0.0]
    v = list(v) + [0.0, 0.0, 0.0]
    return (float(v[0]), float(v[1]), float(v[2]))


def _float_map(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


@dataclass
class JudgeSample:
    predicted_delta: dict[str, float]
    elicited_intervals: dict[str, tuple[float, float, float]]
    migration_scores: dict[str, float]
    regression_risk_score: float
    evidence_case_ids: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "predicted_delta": _json_safe(self.predicted_delta),
            "elicited_intervals": {k: list(v) for k, v in self.elicited_intervals.items()},
            "migration_scores": _json_safe(self.migration_scores),
            "regression_risk_score": self.regression_risk_score,
            "evidence_case_ids": list(self.evidence_case_ids),
            "unsupported_claims": list(self.unsupported_claims),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, d: dict) -> JudgeSample:
        try:
            risk = float(d.get("regression_risk_score", 0.0))
        except (TypeError, ValueError):
            risk = 0.0
        return cls(
            predicted_delta=_float_map(d.get("predicted_delta") or {}),
            elicited_intervals={
                k: _floats3(v) for k, v in (d.get("elicited_intervals") or {}).items()
            },
            migration_scores=_float_map(d.get("migration_scores") or {}),
            regression_risk_score=risk,
            evidence_case_ids=list(d.get("evidence_case_ids", [])),
            unsupported_claims=list(d.get("unsupported_claims", [])),
            rationale=d.get("rationale", ""),
        )


@dataclass
class ICLJudgment:
    expected_delta: dict[str, float]
    elicited_intervals: dict[str, tuple[float, float, float]]
    migration_scores: dict[str, float]
    regression_risk_score: float
    aleatoric_noise: float
    prompt_sensitivity: float
    novelty_penalty: float
    evidence_coverage: float
    pairwise_score: float | None
    order_consistency: float
    calibration_status: str  # uncalibrated | prequentially_calibrated
    abstain: bool
    evidence_refs: list[str] = field(default_factory=list)

    #: Keys that ARE the headline throughput gain, in priority order. The
    #: judge is asked for a "speedup" and usually gives one, but it names its
    #: own metrics (the prompt schema says `{"<metric>": ...}`), so it also
    #: writes `tok_s`, `decode_tok_s`, `overall_speedup`, `tokens_per_s_b1_chat`.
    #: Reading only the literal key cost this search real candidates: a
    #: measured 45% int4 prediction was read as 0.0 and the plan never built.
    _PRIMARY_EXACT = ("speedup", "overall_speedup", "score", "overall_score")

    #: A key is a throughput alias when it mentions a speedup or a token rate.
    #: `s(?![a-z])` and not `\b`: an underscore is a word character, so `\b`
    #: never fires in `tokens_per_s_b1_chat` -- the exact key this fix is for.
    #: Written as explicit alternatives rather than one chain of optionals:
    #: the clever version backtracked `token` + plural `s` out of
    #: `tokens_streamed` and scored a BYTE COUNT as a token rate.
    _PRIMARY_PATTERN = re.compile(
        r"speedup|throughput"
        r"|tokens?[_ /-]?per[_ /-]?s(?:ec(?:ond)?)?(?![a-z])"   # tokens_per_s, tokens/second
        r"|tok[_ -]?s(?![a-z])"                                  # tok_s, decode_tok_s
        r"|(?:^|[_ -])tps(?![a-z])"
    )

    #: ...but NOT when it is one of these. Three different reasons, all of
    #: which would corrupt the ranking rather than merely weaken it:
    #:   - a LATENCY (`ms_per_step`, `load_s`) runs the other way, so a
    #:     predicted improvement is a negative number and adding it to the
    #:     value function would rank a good plan below a bad one;
    #:   - `offspec_*` is the off-spec legs, which the watchdog already prices
    #:     separately -- counting it here would double-weight it;
    #:   - quality/accuracy is not speed at all.
    _PRIMARY_EXCLUDE = re.compile(
        r"ms_per|_ms\b|latency|load_s|peak_rss|offspec|quality|acc|rigidity|determinism"
    )

    def primary_delta(self, default: float = 0.0) -> float:
        """The headline predicted gain, whatever the judge chose to call it.

        Exact names win in priority order; failing that, every throughput-ish
        key that is not excluded votes and the MEDIAN is taken. The median,
        not the max: picking the largest would let a judge buy rank by
        naming the same prediction three ways, which is the failure this
        function exists to stop, inverted.
        """
        d = self.expected_delta or {}
        for k in self._PRIMARY_EXACT:
            v = d.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        hits = sorted(
            float(v) for k, v in d.items()
            if isinstance(v, (int, float))
            and self._PRIMARY_PATTERN.search(k.lower())
            and not self._PRIMARY_EXCLUDE.search(k.lower())
        )
        if not hits:
            return default
        n = len(hits)
        return hits[n // 2] if n % 2 else (hits[n // 2 - 1] + hits[n // 2]) / 2.0

    def to_dict(self) -> dict:
        return {
            "expected_delta": _json_safe(self.expected_delta),
            "elicited_intervals": {k: list(v) for k, v in self.elicited_intervals.items()},
            "migration_scores": _json_safe(self.migration_scores),
            "regression_risk_score": self.regression_risk_score,
            "aleatoric_noise": self.aleatoric_noise,
            "prompt_sensitivity": self.prompt_sensitivity,
            "novelty_penalty": self.novelty_penalty,
            "evidence_coverage": self.evidence_coverage,
            "pairwise_score": self.pairwise_score,
            "order_consistency": self.order_consistency,
            "calibration_status": self.calibration_status,
            "abstain": self.abstain,
            "evidence_refs": list(self.evidence_refs),
        }

    @classmethod
    def from_dict(cls, d: dict) -> ICLJudgment:
        return cls(
            expected_delta=d.get("expected_delta", {}),
            elicited_intervals={
                k: tuple(v) for k, v in d.get("elicited_intervals", {}).items()
            },
            migration_scores=d.get("migration_scores", {}),
            regression_risk_score=d.get("regression_risk_score", 0.0),
            aleatoric_noise=d.get("aleatoric_noise", 0.0),
            prompt_sensitivity=d.get("prompt_sensitivity", 0.0),
            novelty_penalty=d.get("novelty_penalty", 0.0),
            evidence_coverage=d.get("evidence_coverage", 0.0),
            pairwise_score=d.get("pairwise_score"),
            order_consistency=d.get("order_consistency", 0.0),
            calibration_status=d.get("calibration_status", "uncalibrated"),
            abstain=d.get("abstain", False),
            evidence_refs=d.get("evidence_refs", []),
        )


# --- Screening gate decision (section 8.4) -----------------------------------


@dataclass
class ScreeningDecision:
    plan_id: str
    passed: bool
    gate_results: dict[str, str]
    acquisition_value: float
    reason: str


def overlay_report(meta: dict | None) -> tuple[list[str], list[str]]:
    """What a grader says landed, as ``(files, modules)`` whatever shape it used.

    There is no agreed schema here and three graders invented three:
    vllm_spec reports a dict ``{"files": [...], "modules_overridden": [...]}``,
    h3_video reports a bare list of shadowed module names under ``overlay``
    plus a sibling ``overridden_modules``, and qwen_image reports no
    ``overlay`` key at all. Both consumers were written against the dict, so
    `overlay.get(...)` on h3's list raises ``AttributeError: 'list' object has
    no attribute 'get'`` -- not on the baseline, whose overlay is empty and so
    falsy, but on the first candidate that actually shadows something. For
    qwen_image the same code silently returned nothing, so its lineage would
    have recorded "NO CODE LANDED" for every candidate that did land code,
    which is the exact failure `code_diff_ref` exists to prevent.

    Normalising in the reader rather than rewriting three graders keeps each
    grader's own metadata contract (its fingerprint takes the list form) and
    makes the consumers total.
    """
    meta = meta or {}
    raw = meta.get("overlay")
    files: list[str] = []
    modules: list[str] = []
    if isinstance(raw, dict):
        files = [str(x) for x in (raw.get("files") or [])]
        modules = [str(x) for x in (raw.get("modules_overridden") or [])]
    elif isinstance(raw, (list, tuple)):
        # A bare sequence mixes the two in practice: h3_video fills it with
        # overlay FILE paths while its sibling key carries module names.
        # Classify per entry instead of guessing for the whole list -- calling
        # a path a module is the "right number, wrong name" failure this
        # repository keeps paying for, and it is not cosmetic here: the no-op
        # gate fires on `files and not shadowed`, so filing every path under
        # `modules` makes that condition unreachable and silently retires the
        # check for "wrote an overlay that shadows nothing".
        for x in raw:
            s = str(x)
            (files if ("/" in s or s.endswith(".py")) else modules).append(s)
    # The sibling key, for graders that report it separately.
    for x in (meta.get("overridden_modules") or []):
        if str(x) not in modules:
            modules.append(str(x))
    return files, modules
