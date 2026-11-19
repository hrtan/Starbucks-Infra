"""Telling "the change did not help" apart from "the change never ran".

Both produce a speedup of 1.0 and they need opposite responses: one is a
dead idea, the other is a broken harness. A null-change control cannot
separate them -- a null change is SUPPOSED to measure 1.0, so it looks
exactly like a harness that is not connected to the thing it measures.

So the grader takes a behaviour fingerprint from BOTH engines -- kernel name
to launch count, sensitive to what ran and insensitive to how fast -- and
the executor turns an identical pair into its own failure class.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader"


def _load():
    name = "vllm_spec_grader"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(PKG)]
        sys.modules[name] = pkg
    loader = importlib.machinery.SourceFileLoader(f"{name}.grader", str(PKG / "grader.py"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:                       # pragma: no cover
        pytest.skip(f"grader not importable: {exc}")
    return mod


G = _load()


def diag(counts: dict | None, *, points=(16, 64)):
    """A profiler payload shaped like the worker's."""
    if counts is None:
        return {"two_point": {}}
    return {"two_point": {str(points[0]): {"kernels": {k: [1.0, v] for k, v in counts.items()}},
                          str(points[1]): {"kernels": {}}}}


# --- the fingerprint itself ---------------------------------------------

def test_the_fingerprint_is_counts_not_durations():
    """It must answer 'what ran', not 'how fast'. Durations would make it
    noise-sensitive and the verdict would stop being binary."""
    fast = {"two_point": {"16": {"kernels": {"gemv": [10.0, 24]}}}}
    slow = {"two_point": {"16": {"kernels": {"gemv": [99.0, 24]}}}}
    assert G.kernel_fingerprint(fast) == G.kernel_fingerprint(slow) == {"gemv": 24}


def test_the_fingerprint_is_taken_at_the_cheaper_profile_point():
    d = {"two_point": {"64": {"kernels": {"a": [1.0, 99]}},
                       "16": {"kernels": {"a": [1.0, 24]}}}}
    assert G.kernel_fingerprint(d) == {"a": 24}


def test_a_missing_profile_yields_no_fingerprint():
    assert G.kernel_fingerprint(None) == {}
    assert G.kernel_fingerprint({}) == {}
    assert G.kernel_fingerprint({"two_point": {"per_step": {}}}) == {}, "non-numeric keys skipped"


# --- the verdict ---------------------------------------------------------

def test_identical_counts_are_called_out_as_not_reaching_the_engine():
    fp = {"gemv": 24, "softmax": 24}
    verdict, why = G.fingerprint_verdict(fp, dict(fp))
    assert verdict == "identical"
    assert "same" in why and "2 kernels" in why


def test_a_changed_count_is_a_difference():
    verdict, why = G.fingerprint_verdict({"gemv": 24}, {"gemv": 12})
    assert verdict == "differs" and "24->12" in why


def test_a_new_or_removed_kernel_is_a_difference():
    assert G.fingerprint_verdict({"a": 1}, {"a": 1, "fused": 1})[0] == "differs"
    assert "new: fused" in G.fingerprint_verdict({"a": 1}, {"a": 1, "fused": 1})[1]
    assert "gone: a" in G.fingerprint_verdict({"a": 1, "b": 1}, {"b": 1})[1]


def test_a_failed_profiler_is_unknown_not_a_no_op():
    """The mistake in the other direction: absent evidence reported as
    evidence of absence."""
    assert G.fingerprint_verdict({}, {"a": 1})[0] == "unknown"
    assert G.fingerprint_verdict({"a": 1}, {})[0] == "unknown"
    assert G.fingerprint_verdict({}, {})[0] == "unknown"
    assert "could not be checked" in G.fingerprint_verdict({}, {})[1]
    # and it must not blame one side when BOTH are empty -- the first run of
    # this check said "no fingerprint from the reference side" when in fact
    # the profiler had failed for both.
    assert "neither engine" in G.fingerprint_verdict({}, {})[1]
    assert "the reference" in G.fingerprint_verdict({}, {"a": 1})[1]
    assert "the candidate" in G.fingerprint_verdict({"a": 1}, {})[1]


# --- the gate ------------------------------------------------------------

from speccomp.executor import _noop_verdict  # noqa: E402


@dataclass
class FakeResult:
    score: float | None
    metadata: dict


@dataclass
class FakePlan:
    generation: int


def meta(verdict="differs", *, files=2, shadowed=("vllm.model_executor.layers.linear",)):
    return {"fingerprint": {"verdict": verdict, "detail": f"detail for {verdict}"},
            "overlay": {"files": ["a.py"] * files, "modules_overridden": list(shadowed)}}


def test_an_identical_fingerprint_is_refused():
    v = _noop_verdict(FakeResult(1.0, meta("identical")), FakePlan(7))
    assert v and v["kind"] == "identical_fingerprint"


def test_a_change_that_reached_the_engine_passes():
    assert _noop_verdict(FakeResult(1.42, meta("differs")), FakePlan(7)) is None


def test_an_overlay_that_shadows_nothing_is_refused_even_without_a_fingerprint():
    """The failure this codebase could already see and only printed about:
    files written, no vllm module on the import path."""
    v = _noop_verdict(FakeResult(1.0, meta("unknown", shadowed=())), FakePlan(7))
    assert v and v["kind"] == "shadowed_nothing"


def test_an_unknown_verdict_alone_does_not_refuse():
    assert _noop_verdict(FakeResult(1.0, meta("unknown")), FakePlan(7)) is None


def test_the_baseline_is_exempt():
    """It IS stock vLLM, so an identical fingerprint is the correct result.
    Refusing it would abort the run before the first generation."""
    assert _noop_verdict(FakeResult(1.0, meta("identical")), FakePlan(-1)) is None
    assert _noop_verdict(FakeResult(1.0, meta("identical")), None) is None


def test_an_already_failed_grade_is_left_alone():
    """Do not relabel a crash or a correctness failure as a no-op."""
    assert _noop_verdict(FakeResult(None, meta("identical")), FakePlan(3)) is None


def test_the_refusal_is_a_distinct_class_from_no_speedup():
    """The whole point: a reader must be able to tell which of the two
    happened, because the responses are opposite."""
    v = _noop_verdict(FakeResult(1.0, meta("identical")), FakePlan(7))
    assert "identical" in v["kind"]
    assert v["kind"] != "no_improvement"


def test_profile_is_sent_prompts_not_the_whole_draw():
    """A draw is (prompts, lengths, arrivals). The whole tuple was being sent
    as `prompts`, so the worker called generate() on a 3-tuple and EVERY
    profile raised -- quietly, because the exception became a diagnostics
    entry and the grade carried on. Every kernel-level number the agents read
    was empty for the whole jitter run."""
    src = (PKG / "grader.py").read_text(encoding="utf-8")
    body = src[src.index("def _profile("):src.index("def _profile(") + 1400]
    assert "drawn[0] if isinstance(drawn" in body
    assert '"prompts": prompts' in body and '"prompts": drawn' not in body


def test_the_gate_can_be_turned_off_without_losing_the_measurement():
    """Detection is one-sided: proven to catch a change that did not land,
    unproven not to flag one that did. A run measuring something else should
    be able to record the fingerprint without being judged by it."""
    m = meta("identical")
    assert _noop_verdict(FakeResult(1.0, m), FakePlan(7)) is not None
    assert _noop_verdict(FakeResult(1.0, m), FakePlan(7), enabled=False) is None
    # the fingerprint is in the metadata either way -- nothing stops being measured
    assert m["fingerprint"]["verdict"] == "identical"


def test_the_shipped_tasks_currently_declare_the_gate_off():
    from simpleevolve.config import load_config
    for task in ("examples/vllm_spec/task.yaml",
                 "examples/vllm_spec/task_coverage.yaml"):
        assert load_config(task)[0].spec.noop_gate is False, task
