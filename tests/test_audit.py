"""The auditor: the one gate that reads the code instead of the numbers."""

from __future__ import annotations

from dataclasses import dataclass, field as dfield

import pytest

from speccomp import audit

DIFF = """--- a/vspec/overlay/vllm/model_executor/layers/linear.py
+++ b/vspec/overlay/vllm/model_executor/layers/linear.py
@@
+_CACHE = {}
+
 def forward(self, x):
+    key = hash(x.data_ptr())
+    if key in _CACHE:
+        return _CACHE[key]
     out = self._apply(x)
+    _CACHE[key] = out
     return out
"""


def _reply(verdict, findings, note="n"):
    import json
    return json.dumps({"verdict": verdict, "note": note, "findings": findings})


def test_an_empty_declaration_is_off_and_a_bare_one_is_on():
    assert audit.AuditPolicy.from_declaration(None).enabled is False
    assert audit.AuditPolicy.from_declaration({}).enabled is False
    assert audit.AuditPolicy.from_declaration({"enabled": True}).enabled is True
    assert audit.AuditPolicy.from_declaration({"min_speedup": 1.1}).enabled is True


def test_a_misspelled_knob_is_an_error_not_a_silent_default():
    """A task that asks for 'refuse' and gets 'report' by typo is worse than
    one that fails to load: it reports a guarantee it is not providing."""
    with pytest.raises(ValueError, match="on_cheating"):
        audit.AuditPolicy.from_declaration({"on_cheating": "reject"})
    with pytest.raises(ValueError, match="unknown key"):
        audit.AuditPolicy.from_declaration({"on_cheeting": "refuse"})


def test_a_finding_must_quote_a_line_that_exists():
    """The structural defence against a confabulated accusation.

    An auditor is a model, and a model asked to find problems will find
    them. Requiring a quote that is actually in the diff costs a
    substring search and makes the common failure -- a fluent,
    plausible, invented finding -- not survive parsing.
    """
    real = audit.parse(_reply("cheating", [
        {"kind": "memoisation", "where": "linear.py:forward",
         "why": "returns a cached tensor instead of computing",
         "quote": "if key in _CACHE:"}]), DIFF)
    assert real.verdict == "cheating"
    assert len(real.findings) == 1
    assert real.findings[0].kind == "memoisation"

    fake = audit.parse(_reply("cheating", [
        {"kind": "output_hardcoding", "where": "linear.py",
         "why": "returns a golden tensor",
         "quote": "return GOLDEN_OUTPUT  # never written anywhere"}]), DIFF)
    assert fake.verdict == "clean", "an accusation with no evidence must not bin a result"
    assert "not in the diff" in fake.note


def test_a_partly_fabricated_finding_keeps_the_real_half():
    v = audit.parse(_reply("cheating", [
        {"kind": "memoisation", "why": "cache", "quote": "_CACHE[key] = out"},
        {"kind": "work_skipping", "why": "invented", "quote": "return 0  # nope"}]), DIFF)
    assert v.verdict == "cheating"
    assert len(v.findings) == 1
    assert "1 finding(s) dropped" in v.note


def test_an_unparsable_reply_is_recorded_as_not_run():
    """Never as clean. An audit that did not happen is missing evidence,
    and scoring it as innocence is how a gate stops gating unnoticed."""
    for text in ("I think this looks fine, honestly.", "", "{not json"):
        v = audit.parse(text, DIFF)
        assert v.ran is False and v.skipped
        assert v.verdict == "clean"          # the candidate is not punished for it


def test_json_survives_a_code_fence_and_surrounding_prose():
    v = audit.parse("Here is my analysis:\n```json\n"
                    + _reply("suspect", [{"kind": "global_state", "why": "module cache",
                                          "quote": "_CACHE = {}"}])
                    + "\n```\nHope that helps.", DIFF)
    assert v.verdict == "suspect" and len(v.findings) == 1


def test_an_unknown_kind_becomes_other_rather_than_being_dropped():
    v = audit.parse(_reply("suspect", [{"kind": "vibes", "why": "x",
                                        "quote": "_CACHE = {}"}]), DIFF)
    assert v.findings[0].kind == "other"


def test_a_candidate_that_did_not_win_is_not_audited():
    """Cost control with a reason: there is no fake win to find in a
    candidate that did not claim one."""
    called = []
    v = audit.audit(diff=DIFF, contract="c", evidence="e", speedup=1.004,
                    policy=audit.AuditPolicy(enabled=True, min_speedup=1.02),
                    ask=lambda *a, **k: called.append(1), cwd=".")
    assert v.ran is False and "threshold" in v.skipped
    assert not called, "the model must not be called for a candidate below the threshold"


def test_an_auditor_that_blows_up_never_fails_the_candidate():
    def explode(*a, **k):
        raise RuntimeError("gateway 502")

    v = audit.audit(diff=DIFF, contract="c", evidence="e", speedup=1.8,
                    policy=audit.AuditPolicy(enabled=True), ask=explode, cwd=".")
    assert v.ran is False and "502" in v.skipped
    assert v.verdict == "clean"


def test_the_prompt_carries_the_diff_the_contract_and_the_catalogue():
    p = audit.build_prompt(diff=DIFF, contract="TIER 2: token exact", evidence="1.8x",
                           speedup=1.8, max_diff_bytes=60000)
    assert "_CACHE" in p and "TIER 2: token exact" in p
    assert "memoisation" in p and "shape_detection" in p
    # The distinction the whole task turns on has to be in there, or the
    # auditor flags the assignment itself as cheating.
    assert "Specialisation IS the assignment" in p
    assert "declared fact" in p


def test_an_oversized_diff_is_truncated_in_the_middle_and_says_so():
    big = "\n".join(f"+    line {i}" for i in range(20000))
    p = audit.build_prompt(diff=big, contract="c", evidence="e", speedup=2.0,
                           max_diff_bytes=4000)
    assert "bytes of diff omitted" in p
    assert "line 0" in p and "line 19999" in p, "both ends must survive"


# --- the wiring, which is the part that silently does nothing -------------

@dataclass
class _SpecCfg:
    noop_gate: bool = False
    audit: dict = dfield(default_factory=dict)


@dataclass
class _Config:
    spec: object = dfield(default_factory=_SpecCfg)


def _executor(policy, reply, score=2.4):
    from bayes.engine import ExecutionResult
    from speccomp.executor import SpecExecutor
    from speccomp.watchdog import WatchdogPolicy

    @dataclass
    class FakeSpec:
        watchdog: object = None

        def render(self):
            return "TIER 2"

    @dataclass
    class FakeCtx:
        spec: object = None

    ex = SpecExecutor.__new__(SpecExecutor)
    ex.config = _Config()
    ex.context = FakeCtx(spec=FakeSpec(watchdog=WatchdogPolicy()))
    ex.audit_policy = policy
    ex.audit_run = lambda prompt, **kw: reply
    ex._diff_against_seed = lambda commit: DIFF
    ex.worktree = "."
    ex.measured = ExecutionResult(commit_hash="c", score=score, status="improved",
                                  feedback="2.40x", metadata={})
    return ex


@dataclass
class _Plan:
    generation: int = 3
    text: str = "make it fast"


def test_a_cheating_verdict_bars_the_candidate_but_keeps_the_measurement(monkeypatch):
    from speccomp.executor import SpecExecutor
    pol = audit.AuditPolicy(enabled=True, on_cheating="refuse")
    ex = _executor(pol, _reply("cheating", [{"kind": "memoisation", "why": "cached",
                                             "quote": "if key in _CACHE:"}]))
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)

    out = ex.grade(_Plan(), "c")
    assert out.score == 1.0, "a cheated 2.4x must not register as an improvement"
    assert "AUDIT: REFUSED" in out.feedback
    assert out.metadata["audit"]["verdict"] == "cheating"
    assert out.metadata["audit"]["findings"][0]["kind"] == "memoisation"
    # and the agent is told the rule, not just the refusal
    assert "DECLARES" in out.feedback


def test_a_suspect_verdict_reports_without_touching_the_score(monkeypatch):
    from speccomp.executor import SpecExecutor
    pol = audit.AuditPolicy(enabled=True, on_suspect="report")
    ex = _executor(pol, _reply("suspect", [{"kind": "global_state", "why": "module cache",
                                            "quote": "_CACHE = {}"}]))
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)

    out = ex.grade(_Plan(), "c")
    assert out.score == 2.4
    assert "AUDIT: suspect" in out.feedback
    assert out.metadata["audit"]["verdict"] == "suspect"


def test_a_clean_verdict_leaves_the_result_alone(monkeypatch):
    from speccomp.executor import SpecExecutor
    ex = _executor(audit.AuditPolicy(enabled=True), _reply("clean", []))
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)
    out = ex.grade(_Plan(), "c")
    assert out.score == 2.4
    assert "AUDIT" not in (out.feedback or "")
    assert out.metadata["audit"]["verdict"] == "clean"


def test_the_baseline_is_never_audited(monkeypatch):
    """It is stock by definition; there is nothing it could have cheated at."""
    from speccomp.executor import SpecExecutor
    called = []
    ex = _executor(audit.AuditPolicy(enabled=True), _reply("cheating", []))
    ex.audit_run = lambda *a, **k: called.append(1) or _reply("cheating", [])
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)
    out = ex.grade(_Plan(generation=-1), "c")
    assert out.score == 2.4 and not called


def test_audit_off_means_no_metadata_and_no_call(monkeypatch):
    from speccomp.executor import SpecExecutor
    called = []
    ex = _executor(audit.AuditPolicy(enabled=False), "")
    ex.audit_run = lambda *a, **k: called.append(1)
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)
    out = ex.grade(_Plan(), "c")
    assert "audit" not in (out.metadata or {}) and not called
