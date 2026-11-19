"""The gate between prediction and the expensive truth.

Only a Top-K subset of children survives to a real benchmark. Everything else
was predicted, embedded and then discarded for the cost of a forward pass —
which is the entire point of track B: pay for K executions, not N.
"""

from __future__ import annotations

import numpy as np

from .plans import Plan


class ExecutionInterceptor:
    def __init__(self, kappa_child: float = 1.0, top_k: int = 2):
        self.kappa_child = kappa_child
        self.top_k = top_k

    def acquisition(self, mu, sigma) -> np.ndarray:
        """UCB: ``mu + kappa_child * sigma``. ``mu``/``sigma`` are already in
        the surrogate's "higher is better" space, so larger is always better."""
        return np.asarray(mu, dtype=float) + self.kappa_child * np.asarray(sigma, dtype=float)

    def rank(self, children: list[Plan], mu, sigma) -> list[tuple[Plan, float]]:
        scores = self.acquisition(mu, sigma)
        order = np.argsort(scores)[::-1]  # best first
        return [(children[int(i)], float(scores[int(i)])) for i in order]

    def select(self, children: list[Plan], mu, sigma) -> list[Plan]:
        """The Top-K children, best UCB first. These, and only these, run."""
        ranked = self.rank(children, mu, sigma)
        return [plan for plan, _ in ranked[: self.top_k]]

# --- Infra screening: gates instead of UCB ------------------------------------


def _as_hypothesis(plan):
    """A Plan's hypothesis may be stored as a dict or an InfraHypothesis."""
    from .infra_types import InfraHypothesis

    if plan.hypothesis is None:
        return None
    if isinstance(plan.hypothesis, InfraHypothesis):
        return plan.hypothesis
    return InfraHypothesis.from_dict(plan.hypothesis)


def _canon(value) -> str:
    """Compare fact values loosely: ``True``/``"true"`` and ``[1, 8]``/``"[1,8]"`` agree."""
    return "".join(str(value).split()).lower().replace("'", '"')


def _adjudicable(required) -> bool:
    """Is this precondition a fact assertion the gate can actually check?

    ``preconditions`` is a free-form dict and hypotheses use it two ways. One
    is what it was designed for -- ``dtype: float32``, ``batch_sizes: [1, 8]``
    -- a value that can be compared with a declared fact. The other is prose:
    ``device: GB200 sm10.0 (PDL capable)``, ``model: GQA 14q/2kv head_dim 64``.
    That is a description of what the transformation leans on, not a claim the
    gate can adjudicate against ``NVIDIA GB200``.

    Comparing prose by string similarity invents a verdict the data does not
    support, and it rejected roughly a quarter of every generation. So the
    gate checks what it can check and lets the rest through -- the real safety
    net for an inapplicable transformation is the grader's correctness gate,
    which is a measurement rather than a string comparison.
    """
    s = str(required)
    return "(" not in s and len(s.split()) <= 2


def _elements(value) -> list[str] | None:
    """The element sequence of a multi-value fact, or None if it is not one.

    ``['a', 'b']``, ``"[a, b]"`` and ``"a,b"`` are one declaration written
    three ways: a list in the task's static facts, a stringified list, and the
    comma-joined form a hypothesis tends to produce because every value in
    ``preconditions`` is a string. ``_canon`` keeps the brackets and quotes, so
    the bare comma-joined form could never equal the list form however true it
    was, and the plan died for stating a correct fact in the wrong shape.

    Measured on a qwen-image brood: two of five hypotheses were screened out
    with ``sizes needs 1024x1024,768x768, state has ['1024x1024', '768x768']``
    -- the same two sizes on both sides. In the same hypothesis
    ``steps: "[4, 8, 20]"`` sailed through, because its spaces made
    ``_adjudicable`` read it as prose; which of two equally true facts got
    checked came down to whether the model happened to type a space.

    Returns None for a single value, so the caller keeps its refinement rule
    (``float32 (TF32 off)`` satisfies ``float32``) for everything else.
    """
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        s = str(value).strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        if "," not in s:
            return None                      # single value: not a sequence
        items = s.split(",")
    out = [_canon(x).strip('"') for x in items]
    out = [x for x in out if x]
    return out or None


def _satisfies(required, actual) -> bool:
    """Equal after canonicalisation, or a refinement of it.

    A refinement is a value that leads with the fact and adds detail, which is
    how hypotheses usually write one: ``float32 (TF32 off)`` for ``float32``.
    Only that direction is accepted, so ``bfloat16`` still fails ``float32``
    and ``[8]`` still fails ``[1, 8]``.

    A multi-value fact is compared element by element, so the three spellings
    of one list agree, and a precondition may name a SUBSET of it: ``[1]``
    against ``[1, 8]`` is a fast path guarded on batch 1, which the contract's
    fallback rule covers for batch 8, not a contradiction. It used to require
    equality, and on qwen38_flash_vllm that refused a batch-1 split-KV decode
    plan as "batch_sizes needs [1], state has [1, 8]" -- seven of that task's
    eight scored shapes are batch 1. A value outside the fact (``[16]``) still
    fails.
    """
    er, ea = _elements(required), _elements(actual)
    if ea is not None:
        if er is None:                       # one value against a multi-value fact
            return _canon(required).strip("[]").strip('"') in ea
        return bool(er) and set(er) <= set(ea)
    a, r = _canon(actual), _canon(required)
    return r == a or r.startswith(a)


def apply_infra_gates(state, hypothesis, counterfactuals) -> dict[str, str]:
    """The four infra-specific gates from section 7.8 / 8.4.

    Each returns ``"pass"`` or ``"fail: <reason>"``. They are binary checks with a
    human-readable reason, so a rejected candidate is diagnosable, not just gone.
    """
    if hypothesis is None or counterfactuals is None:
        return {
            "applicability": "fail: no hypothesis",
            "end_to_end_headroom": "fail: no counterfactuals",
            "coupling_completeness": "fail: no hypothesis",
            "robustness": "fail: no hypothesis",
        }
    gates: dict[str, str] = {}

    # 1. Applicability: does the intervention's precondition hold on this
    #    model / hardware / parallel layout?
    conflicts, unchecked = [], []
    pre = hypothesis.preconditions
    if isinstance(pre, (list, tuple)):
        # Malformed output: a model occasionally emits `preconditions` as a
        # list. Collapse dict / (k, v) items into one dict; anything that
        # cannot be interpreted is dropped, which is the gate's own
        # "unknown -> skip" escape hatch rather than a crash.
        merged: dict = {}
        for item in pre:
            if isinstance(item, dict):
                merged.update(item)
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merged[item[0]] = item[1]
        pre = merged
    if not isinstance(pre, dict):
        pre = {}
    for key, required in pre.items():
        # Both fingerprints, not one shadowing the other. `device` is the case
        # that bit: a task declares `device: cuda:0` in its static facts AND the
        # probe reports `device: NVIDIA GB200`, so a hypothesis using the task's
        # own vocabulary was told its precondition contradicted the state. Two
        # of the shipped sentinels declare exactly that and were being rejected
        # by the task's own gate.
        # A ModelFacts schema field that was never populated sits at its zero
        # default -- 0 for the integer facts, "" for architecture. That is the
        # ABSENCE of a measurement, not a measurement of zero, and it happens
        # whenever the target is not an LLM the facts reader can parse (a task
        # with no model_dir hand-writes its facts instead). Letting such a
        # default adjudicate turns every hypothesis that names the field into a
        # false conflict: a Qwen-Image run had all eight of its DiT hypotheses
        # rejected with "hidden_size needs 4096, state has 0", which left the
        # search unable to touch 94% of the runtime. Treat an unpopulated
        # default as unknown, which is the declared escape hatch below.
        candidates = [d.get(key) for d in (state.hardware_fingerprint or {},
                                           state.model_fingerprint or {})
                      if d and key in d and d.get(key) is not None
                      and d.get(key) != 0 and d.get(key) != ""]
        if not candidates:
            continue                      # unknown key: the declared escape hatch
        if not _adjudicable(required):
            unchecked.append(f"{key}={required}")
            continue
        # The same test on the other side: a fact written as prose cannot
        # adjudicate a short claim either. qwen38_flash_vllm's `kernel_surface`
        # fact is a sentence, so "q38spec/kernels/src/*.cu" -- true -- was
        # refused as a contradiction and a fused-kernel plan died before the
        # judge saw it.
        adjudicable = [a for a in candidates
                       if isinstance(a, (list, tuple)) or _elements(a) is not None
                       or _adjudicable(a)]
        if not adjudicable:
            unchecked.append(f"{key}={required} (the declared fact is prose)")
            continue
        if not any(_satisfies(required, a) for a in adjudicable):
            shown = " / ".join(str(a) for a in candidates)
            conflicts.append(f"{key} needs {required}, state has {shown}")
    if conflicts:
        gates["applicability"] = "fail: " + "; ".join(conflicts)
    elif unchecked:
        gates["applicability"] = ("pass; not adjudicable, so not checked: "
                                  + "; ".join(unchecked))
    else:
        gates["applicability"] = "pass"

    # 2. End-to-end headroom: the targeted bottleneck must actually be on the
    #    critical path. A kernel that is busy but fully hidden scores none. The
    #    primary target is the hypothesis's ``target_bottleneck``; the operation
    #    components are a secondary hint, so an agent that names a real hotspot
    #    but describes its inner pieces by other names is not wrongly rejected.
    components = {op.component for op in hypothesis.operations}
    candidates = set(components)
    if hypothesis.target_bottleneck:
        candidates.add(hypothesis.target_bottleneck)
    headroom_map = counterfactuals.single_component_headroom
    headroom = max((headroom_map.get(c, 0.0) for c in candidates), default=0.0)
    if headroom > 0:
        gates["end_to_end_headroom"] = "pass"
    elif any(c in headroom_map for c in candidates):
        # Measurable *and* off the critical path: a component that is busy but
        # overlapped. This is the case the gate exists to reject.
        gates["end_to_end_headroom"] = "fail: target measured off the critical path"
    else:
        # Not attributable in this trace (a candidate that renamed/fused stages):
        # we cannot MEASURE that it is off-path, so we do not claim it is. Per
        # "don't assert what you cannot measure", pass rather than fabricate.
        gates["end_to_end_headroom"] = "pass: target not attributable in trace"

    # 3. Coupling completeness: a strong synergy pair is a hint that touching
    #    only one member leaves most of the win on the table.
    missing = []
    for (c, d), s in counterfactuals.pair_synergy.items():
        touched = components & {c, d}
        if not touched or touched == {c, d}:
            continue
        # Only flag when the *joint* removal recovers meaningfully more than
        # touching the named component alone. A sibling that is a sliver of the
        # critical path is a numeric artifact of the flat span topology, not a
        # co-coupled component the intervention must also modify.
        h_touched = sum(counterfactuals.single_component_headroom.get(x, 0.0) for x in touched)
        if s > 0.25 * max(h_touched, 1.0):
            missing.append(
                f"{c}+{d} synergy ({s:.0f}ns) touches only {sorted(touched)} "
                f"of headroom {h_touched:.0f}ns"
            )
    gates["coupling_completeness"] = "pass" if not missing else "fail: " + "; ".join(missing)

    # 4. Robustness: the candidate must declare a falsification test and an
    #    invariant, so it can be shown wrong instead of silently overfit.
    gates["robustness"] = (
        "pass"
        if hypothesis.falsification_tests and hypothesis.invariants
        else "fail: no falsification test or invariant declared"
    )
    return gates


class InfraExecutionInterceptor:
    """Screen a batch: replaces the UCB Top-K with four infra gates.

    It no longer receives ``mu``/``sigma`` arrays; it reasons over hypotheses,
    judgments and the counterfactual report, and emits one ``ScreeningDecision``
    per plan (including which gate it failed and why).
    """

    def __init__(self, gates=("applicability", "end_to_end_headroom",
                               "coupling_completeness", "robustness")):
        self.gates = gates

    def screen(self, state, plans, judgments, counterfactuals) -> list:
        from .infra_types import ScreeningDecision

        decisions = []
        for plan, judgment in zip(plans, judgments, strict=False):
            hypothesis = _as_hypothesis(plan)
            gate_results = apply_infra_gates(state, hypothesis, counterfactuals)
            # Honour the configured set. `self.gates` was assigned in __init__
            # and then never read, so every gate ran whatever a caller asked
            # for -- one standalone driver deliberately enables three and was
            # silently given four. A gate that cannot be turned off also
            # cannot be ablated, which makes "how much does this gate buy"
            # an unanswerable question about a component that rejects
            # candidates on every generation.
            gate_results = {k: v for k, v in gate_results.items() if k in self.gates}
            failed = [k for k, v in gate_results.items() if not v.startswith("pass")]
            # Same resolution as the ranking function, deliberately: this is
            # what gets persisted for a plan that is screened out, and a
            # logged value that disagrees with the one that ranked it makes
            # the run unauditable after the fact.
            value = judgment.pairwise_score if judgment.pairwise_score is not None \
                else judgment.primary_delta()
            reason = "all gates passed" if not failed else \
                "; ".join(gate_results[k] for k in failed)
            decisions.append(
                ScreeningDecision(
                    plan_id=plan.id,
                    passed=not failed,
                    gate_results=gate_results,
                    acquisition_value=value,
                    reason=reason,
                )
            )
        return decisions
