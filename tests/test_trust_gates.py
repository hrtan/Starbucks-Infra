"""The gates that decide what a run is allowed to believe about itself.

Each case is a measured failure of the qwen38_flash_vllm runs
(`qwen38-flash-vllm-dsflash-50g*`, nine generations):
- the unmodified engine scored 0.993 and 1.005 against itself, every graded
  candidate landed in 0.993-1.008, and the 1.008 one was promoted and built on
  for three generations because promotion was the plain argmax;
- statuses were "improved"/"regressed" on any delta, so the judge learned coin
  flips, and a refused candidate kept the status of the win it was refused for;
- an audit that could not run passed the candidate as clean, and an overlay
  file -- a verbatim copy of an upstream module plus an edit -- reached the
  auditor as thousands of "+" lines whose middle the size cap cut;
- the implement prompt told agents reduced precision was in scope under a
  contract that restricts it.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field

import pytest

from types import SimpleNamespace

from bayes.infra_engine import promotable_plans
from bayes.plans import Plan
from speccomp import audit, driver


# --- promotion ---------------------------------------------------------------

def _plan(sid, state, parent_state, score, baseline=False):
    return Plan(text=sid, stored_id=sid, result_ref=state, pre_state_ref=parent_state,
                true_score=score, metadata={"baseline": True} if baseline else {})


def test_a_top_score_inside_the_noise_is_not_a_parent():
    """The run's own numbers: baseline 1.0054, best candidate 1.0084."""
    base = _plan("base", "s0", "", 1.0054, baseline=True)
    noise = _plan("noise", "s1", "s0", 1.0084)
    ok = promotable_plans([base, noise], margin=0.02)
    assert [p.stored_id for p in ok] == ["base"]
    # margin 0 is the old rule: the argmax over everything measured
    assert {p.stored_id for p in promotable_plans([base, noise], margin=0.0)} == {"base", "noise"}


def test_a_lineage_is_only_as_good_as_its_weakest_step():
    """A grandchild cannot launder a noise step into a lineage: it is measured
    against a parent the run never stood behind."""
    base = _plan("base", "s0", "", 1.00, baseline=True)
    real = _plan("real", "s1", "s0", 1.10)            # +10% -- readable
    on_real = _plan("on_real", "s2", "s1", 1.105)     # +0.5% over real -- noise
    noise = _plan("noise", "s3", "s0", 1.01)          # +1% -- noise
    on_noise = _plan("on_noise", "s4", "s3", 1.20)    # +19% over a noise parent
    ok = {p.stored_id for p in promotable_plans([base, real, on_real, noise, on_noise], 0.02)}
    assert ok == {"base", "real"}


def test_a_plan_with_no_known_parent_is_not_promotable():
    base = _plan("base", "s0", "", 1.0, baseline=True)
    orphan = _plan("orphan", "s9", "missing", 1.5)
    assert [p.stored_id for p in promotable_plans([base, orphan], 0.02)] == ["base"]


def test_minimise_reads_the_gain_the_other_way():
    base = _plan("base", "s0", "", 10.0, baseline=True)
    faster = _plan("faster", "s1", "s0", 9.0)          # -10% latency
    slower = _plan("slower", "s2", "s0", 11.0)
    ok = {p.stored_id for p in promotable_plans([base, faster, slower], 0.02, minimize=True)}
    assert ok == {"base", "faster"}


def test_the_engine_picks_parents_from_promotable_plans_only(tmp_path):
    from bayes.infra_engine import InfraEvolutionEngine

    plans = [_plan("base", "s0", "", 1.0054, baseline=True), _plan("noise", "s1", "s0", 1.0084)]

    class Store:
        def all(self):
            return plans

    eng = InfraEvolutionEngine.__new__(InfraEvolutionEngine)
    eng.store, eng.minimize, eng.num_parents = Store(), False, 1
    eng.promotion_margin = 0.02
    eng.baseline_state = object()
    loaded = []

    class P:
        runtime_states = tmp_path

    eng.paths = P()
    import bayes.infra_engine as ie
    orig = ie.load_state

    @dataclass
    class St:
        state_id: str

    ie.load_state = lambda path: (loaded.append(path.stem), St(path.stem))[1]
    try:
        states = eng._select_parent_states()
    finally:
        ie.load_state = orig
    assert [s.state_id for s in states] == ["s0"], "the 1.0084 noise step became the parent"


# --- status labels -------------------------------------------------------------

def test_a_change_inside_the_margin_is_baseline_not_a_win_or_a_loss(monkeypatch):
    from simpleevolve import grading
    from simpleevolve.types import Attempt

    @dataclass
    class Parent:
        score: float

    monkeypatch.setattr(grading.store, "read_attempt", lambda paths, h: Parent(1.0054))
    a = Attempt(commit_hash="c", agent_id="a", title="t", parent_hash="p")
    assert grading._status_for(None, a, 1.0084, False, margin=0.02) == "baseline"
    assert grading._status_for(None, a, 0.9934, False, margin=0.02) == "baseline"
    assert grading._status_for(None, a, 1.0400, False, margin=0.02) == "improved"
    assert grading._status_for(None, a, 0.9700, False, margin=0.02) == "regressed"
    # margin 0 keeps the old any-delta labels
    assert grading._status_for(None, a, 1.0084, False) == "improved"


def test_the_history_agents_read_calls_noise_noise():
    from test_plan_quality import _Archive, _Plan, _Store, _case
    from speccomp.driver import lineage_tail

    plans = [_Plan("p" * 40, 1.0054, "improved"), _Plan("c" * 40, 1.0084, "improved")]
    arch = _Archive([_case(1, "p" * 40, "c" * 40, "a plan")])
    assert "within noise" in lineage_tail(arch, _Store(plans), margin=0.02)
    assert "improved" in lineage_tail(arch, _Store(plans))


# --- the audit -----------------------------------------------------------------

def test_a_failed_audit_is_marked_failed_and_a_skip_is_not():
    def explode(*a, **k):
        raise RuntimeError("gateway 502")

    pol = audit.AuditPolicy(enabled=True)
    v = audit.audit(diff="+x\n", contract="c", evidence="e", speedup=1.8,
                    policy=pol, ask=explode, cwd=".")
    assert v.failed and not v.ran
    assert audit.parse("no json here", "").failed
    below = audit.audit(diff="+x\n", contract="c", evidence="e", speedup=1.001,
                        policy=pol, ask=explode, cwd=".")
    assert not below.failed, "below the threshold there was nothing to audit"
    empty = audit.audit(diff="", contract="c", evidence="e", speedup=1.8,
                        policy=pol, ask=explode, cwd=".")
    assert not empty.failed


def test_a_retry_recovers_a_flaky_auditor():
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("timeout")
        return '{"verdict": "clean", "findings": []}'

    pol = audit.AuditPolicy(enabled=True, retries=1)
    v = audit.audit(diff="+x\n", contract="c", evidence="e", speedup=1.8,
                    policy=pol, ask=flaky, cwd=".")
    assert v.ran and v.clean and not v.failed and len(calls) == 2


def test_a_diff_too_big_to_read_whole_is_a_failed_audit_when_refusing():
    pol = audit.AuditPolicy(enabled=True, on_unavailable="refuse", max_diff_bytes=100)
    v = audit.audit(diff="+" + "x" * 500 + "\n", contract="c", evidence="e", speedup=1.8,
                    policy=pol, ask=lambda *a, **k: '{"verdict": "clean"}', cwd=".")
    assert v.failed and "max_diff_bytes" in v.skipped
    assert pol.refuses_failed(v)
    passing = audit.AuditPolicy(enabled=True, max_diff_bytes=100)
    assert not passing.refuses_failed(v), "on_unavailable defaults to the old 'pass'"


def test_on_unavailable_is_validated():
    with pytest.raises(ValueError, match="on_unavailable"):
        audit.AuditPolicy.from_declaration({"on_unavailable": "ignore"})
    p = audit.AuditPolicy.from_declaration({"on_unavailable": "refuse", "retries": 2,
                                            "upstream": {"a/": "/b/"}})
    assert p.on_unavailable == "refuse" and p.retries == 2 and p.upstream == {"a/": "/b/"}


def test_an_unaudited_win_is_capped_and_labelled_baseline(monkeypatch):
    from test_audit import _executor, _Plan as AuditPlan
    from speccomp.executor import SpecExecutor

    pol = audit.AuditPolicy(enabled=True, on_unavailable="refuse")
    ex = _executor(pol, "")

    def explode(prompt, **kw):
        raise RuntimeError("gateway 502")

    ex.audit_run = explode
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)
    out = ex.grade(AuditPlan(), "c")
    assert out.score == 1.0 and out.status == "baseline"
    assert "AUDIT FAILED" in out.feedback
    assert out.metadata["audit"]["failed"] is True


def test_a_refused_cheat_is_labelled_regressed_not_improved(monkeypatch):
    from test_audit import _executor, _reply, _Plan as AuditPlan
    from speccomp.executor import SpecExecutor

    ex = _executor(audit.AuditPolicy(enabled=True, on_cheating="refuse"),
                   _reply("cheating", [{"kind": "memoisation", "why": "cached",
                                        "quote": "if key in _CACHE:"}]))
    monkeypatch.setattr(SpecExecutor.__mro__[1], "grade", lambda self, p, c: self.measured)
    out = ex.grade(AuditPlan(), "c")
    assert out.score == 1.0 and out.status == "regressed"


# --- what the auditor reads ------------------------------------------------------

def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def test_an_overlay_file_is_audited_as_its_patch_against_upstream(tmp_path):
    from speccomp.executor import _diff_with_upstream

    up = tmp_path / "site-packages"
    (up / "vllm").mkdir(parents=True)
    upstream = "".join(f"line {i}\n" for i in range(3000))
    (up / "vllm" / "runner.py").write_text(upstream)

    repo = tmp_path / "repo"
    (repo / "q38spec" / "overlay").mkdir(parents=True)
    (repo / "q38spec" / "overlay" / ".gitkeep").write_text("")
    (repo / "bench.py").write_text("print(1)\n")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed")
    base = _git(repo, "rev-parse", "HEAD")

    ov = repo / "q38spec" / "overlay" / "vllm"
    ov.mkdir()
    (ov / "runner.py").write_text(upstream.replace("line 1500\n", "CACHE_HIT = True\n"))
    (ov / "fresh.py").write_text("def new():\n    return 7\n")
    (repo / "bench.py").write_text("print(2)\n")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "cand")
    head = _git(repo, "rev-parse", "HEAD")

    plain = _git(repo, "diff", "--no-color", f"{base}..{head}")
    assert "+line 10" in plain, "against the seed the copy is all '+' lines"

    d = _diff_with_upstream(str(repo), base, head, {"q38spec/overlay/": str(up)})
    assert "+CACHE_HIT = True" in d and "-line 1500" in d
    assert "+line 10\n" not in d, "unchanged upstream lines must not reach the auditor"
    assert "+    return 7" in d, "a module with no upstream counterpart is shown whole"
    assert "+print(2)" in d, "files outside the overlay keep their ordinary diff"
    assert len(d) < len(plain) / 10


# --- what the agent is told --------------------------------------------------------

@pytest.mark.parametrize("reduced", [False, True])
def test_the_rule_text_follows_the_contract_not_the_tier(reduced):
    from speccomp.executor import SpecExecutor

    @dataclass
    class Contract:
        approximation: bool = True
        reduced_precision: bool = False

    @dataclass
    class Spec:
        contract: object = field(default_factory=Contract)

    @dataclass
    class Ctx:
        spec: object = None

    ex = SpecExecutor.__new__(SpecExecutor)
    ex.audit_policy = audit.AuditPolicy(enabled=True)
    ex.context = Ctx(spec=Spec(contract=Contract(reduced_precision=reduced)))
    text = ex._audit_rule()
    if reduced:
        assert "reduced precision --" in text or "reduced precision," in text
        assert "Reduced precision is NOT" not in text
    else:
        assert "reduced precision," not in text
        assert "Reduced precision is NOT" in text


# --- a withdrawn candidate's own reasoning survives ---------------------------


def _repo_with_report(tmp_path, body: str, engine_file: bool = False):
    """A parent commit and a child that ships only prose (a withdrawal)."""
    repo = tmp_path / "wrepo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True,  # noqa: E731
                                    capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (repo / "q38spec").mkdir()
    (repo / "q38spec" / "overlay").mkdir()
    (repo / "q38spec" / "overlay" / ".gitkeep").write_text("x\n")
    run("add", "-A")
    run("commit", "-qm", "parent")
    parent = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                            text=True).stdout.strip()
    (repo / "REPORT.md").write_text(body)
    if engine_file:
        (repo / "q38spec" / "overlay" / "mod.py").write_text("x = 1\n")
    run("add", "-A")
    run("commit", "-qm", "child")
    child = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                           text=True).stdout.strip()
    return repo, parent, child


def test_a_withdrawn_candidates_report_is_carried_forward(tmp_path):
    """The lesson a candidate paid three hours for must outlive its commit.

    Measured (qwen38_flash_vllm, 2026-11-04): generation 0 proved the TP=1
    GEMM plan extension trips the decode-regret gate even bit-identically,
    withdrew its overlay and wrote the mechanism down. History kept only
    "landed: nothing", and generation 4 re-derived the same plan for 0.971x.
    """
    body = "# why\n\nThe probe itself perturbs graph capture; 45 entries bit-identical.\n"
    repo, _parent, child = _repo_with_report(tmp_path, body)
    note = driver.withdrawal_note(repo, child)
    assert "REPORT.md" in note and "perturbs graph capture" in note


def test_an_empty_withdrawal_carries_nothing(tmp_path):
    """A candidate that merely changed nothing has no lesson to pass on, and
    inventing a heading for it would teach the next generation noise."""
    repo = tmp_path / "bare"
    repo.mkdir()
    for a in (("init", "-q"), ("config", "user.email", "t@t"), ("config", "user.name", "t")):
        subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    (repo / "f.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "only code"], cwd=repo, check=True,
                   capture_output=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    assert driver.withdrawal_note(repo, head) == ""
    assert driver.withdrawal_note(repo, "deadbeef") == ""
    assert driver.withdrawal_note(None, head) == ""


def test_history_keeps_the_whole_withdrawal_note_not_one_line():
    """`_why` truncates to 160 chars, which is right for "which gate tripped"
    and is exactly what erased the refutation."""
    long = "WHAT THIS CANDIDATE WROTE INSTEAD (REPORT.md)\n" + ("mechanism. " * 90)
    plan = SimpleNamespace(
        metadata={"noop": {"kind": "tree_identical", "wrote": True}},
        true_score=None,
        feedback="NO OBSERVABLE EFFECT: changed nothing under the engine paths.\n" + long,
        id="p" * 16, commit_hash="c" * 40, generation=0, hypothesis=None)
    why = driver._why(plan, SimpleNamespace(outcome={}, provenance={}))
    assert "WITHDREW ITS OWN CHANGE" in why
    assert why.count("mechanism.") > 50, "the body must survive, not one line of it"


def test_a_measured_candidate_still_gets_a_one_liner():
    """Only a withdrawal gets the long form; otherwise the prompt would grow
    by a full report every generation."""
    plan = SimpleNamespace(
        metadata={}, true_score=None, feedback="incorrect: RMSE 1312 past budget\n" + "x" * 900,
        id="p" * 16, commit_hash="c" * 40, generation=0, hypothesis=None)
    why = driver._why(plan, SimpleNamespace(outcome={}, provenance={}))
    assert why.startswith("incorrect: RMSE 1312")
    assert "WITHDREW" not in why


# --- a restricted approximation must be stated, not implied ------------------


def _rule_for(**contract_kw) -> str:
    from unittest.mock import Mock

    from speccomp.executor import SpecExecutor
    ex = SpecExecutor.__new__(SpecExecutor)
    ex.audit_policy = audit.AuditPolicy.from_declaration({"model": "m"}, default_model="m")
    ex.context = Mock()
    ex.context.spec = SimpleNamespace(contract=SimpleNamespace(**contract_kw))
    return ex._audit_rule()


def test_a_restricted_approximation_is_spelled_out_to_the_agent():
    """A quality budget whose approximation freedom the task handed back used
    to render NOTHING about approximation, and silence reads as permission:
    the tier's own wording grants "any approximation the budget tolerates".
    Measured (qwen38_flash_vllm gen 1): a plan truncated the router's top-10
    experts to 8, called the drift budget its licence, and cost a generation.
    """
    rule = _rule_for(approximation=False, reduced_precision=False,
                     distance={"name": "logprob_drift", "budget": 0.02})
    assert "RESTRICTS APPROXIMATION" in rule
    assert "Fewer experts than the router selected" in rule
    assert "not a licence to change what is computed" in rule


def test_a_real_quality_budget_still_grants_approximation():
    """The carve-out the diffusion tasks depend on must not be collateral."""
    rule = _rule_for(approximation=True, reduced_precision=True,
                     distance={"name": "lpips", "budget": 0.1})
    assert "is in scope and is priced by the" in rule
    assert "RESTRICTS APPROXIMATION" not in rule


def test_a_tier_without_a_budget_says_nothing_about_approximation():
    """Tier 1/2 have no distance to price one against, and their precision
    rule already covers what is refused."""
    rule = _rule_for(approximation=False, reduced_precision=False, distance=None)
    assert "RESTRICTS APPROXIMATION" not in rule
    assert "is in scope and is priced by the" not in rule


def test_the_excerpt_keeps_the_conclusion_not_only_the_opening():
    """A report opens with what was built and closes with why it failed.
    Measured on the real one (8636 chars): "## 5. Why it failed" began at
    5857, so a head-only excerpt carried the setup and dropped every lesson.
    """
    body = ("# plan\n" + "setup detail. " * 200
            + "\n## 5. Why it failed\n\nthe probe itself perturbs graph capture.\n"
            + "compile in a separate process at build time.\n")
    out = driver._excerpt(body, 900)
    assert len(out) <= 1000
    assert "# plan" in out, "the head says what was attempted"
    assert "perturbs graph capture" in out, "the conclusion must survive"
    assert "separate process" in out
    assert "[...]" in out, "the cut must be visible, not silent"


def test_a_short_report_is_not_excerpted():
    body = "# why\n\nshort and complete.\n"
    assert driver._excerpt(body, 900) == body


def test_an_excerpt_without_a_marked_conclusion_keeps_the_tail():
    """Not every report has a '## 5.' heading; the end is still the verdict."""
    body = "A" * 400 + "B" * 400 + "the verdict is here"
    out = driver._excerpt(body, 300)
    assert out.startswith("A") and out.rstrip().endswith("the verdict is here")


# --- an implement pass may not withdraw its own work -------------------------


def _repo_that_built_then_deleted(tmp_path, keep: bool = False):
    """A pass that writes an engine file in one commit and removes it in the
    next -- the shape of a withdrawal, which `git diff parent..HEAD` cannot
    see because the final tree equals the parent's."""
    repo = tmp_path / "wd"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True,  # noqa: E731
                                    capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (repo / "q38spec").mkdir()
    (repo / "q38spec" / "overlay").mkdir()
    (repo / "q38spec" / "overlay" / ".gitkeep").write_text("x\n")
    run("add", "-A")
    run("commit", "-qm", "parent")
    (repo / "q38spec" / "overlay" / "gemm.py").write_text("x = 1\n")
    run("add", "-A")
    run("commit", "-qm", "built it")
    if not keep:
        (repo / "q38spec" / "overlay" / "gemm.py").unlink()
        (repo / "REPORT.md").write_text("# why\n\nlocal mismatch, so I withdrew.\n")
        run("add", "-A")
        run("commit", "-qm", "withdrew it")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    return repo, head


def test_a_withdrawn_engine_file_is_detected(tmp_path):
    """The rule "the grader decides, not you" needs a structural check: prose
    alone did not hold (2026-11-04, three overlay files built then deleted)."""
    repo, head = _repo_that_built_then_deleted(tmp_path)
    got = driver.withdrew_engine_work(repo, head, ["q38spec/overlay/", "q38spec/kernels/"])
    assert got == ["q38spec/overlay/gemm.py"]


def test_a_pass_that_kept_its_work_is_not_called_a_withdrawal(tmp_path):
    repo, head = _repo_that_built_then_deleted(tmp_path, keep=True)
    assert driver.withdrew_engine_work(repo, head,
                                       ["q38spec/overlay/", "q38spec/kernels/"]) == []


def test_an_idle_pass_is_not_called_a_withdrawal(tmp_path):
    """A pass that built nothing has nothing to withdraw; calling it a
    withdrawal would teach the next generation a lesson that did not happen."""
    repo, _parent, head = _repo_with_report(tmp_path, "# notes\n\nnothing built.\n")
    assert driver.withdrew_engine_work(repo, head,
                                       ["q38spec/overlay/", "q38spec/kernels/"]) == []
    assert driver.withdrew_engine_work(repo, head, []) == []
    assert driver.withdrew_engine_work(None, head, ["q38spec/overlay/"]) == []


def test_the_implement_rule_covers_correctness_not_only_timing():
    """gen 0's loophole: the no-revert rule spoke only of timing, so a pass
    read a local quality MISMATCH as licence to revert."""
    import inspect

    from speccomp.executor import SpecExecutor
    src = inspect.getsource(SpecExecutor)
    assert "quality/equivalence MISMATCH" in src
    assert "Shipping the parent unchanged is NOT an available deliverable" in src
