"""The fixes made after the h3-video run-1107 audit (2026-11-10).

Each test names the failure it pins: a crash that cost a generation four
times, an audit window that stopped covering the patch at generation 4, a
grader timeout that leaves the engine holding the GPU, and a prompt that told
every agent the model had zero layers.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from speccomp import audit


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, msg):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", msg)
    return _git(repo, "rev-parse", "HEAD")


# --- recipes: the gen-16 crash ---------------------------------------------------

def test_a_list_of_sentences_keeps_its_prose_and_does_not_crash():
    from speccomp.recipes import as_mapping
    first = "x" * 198          # the exact shape: element #0 has length 198
    out = as_mapping([first, "second fact"])
    assert out == {"text": f"{first} | second fact"}
    assert as_mapping([("a", 1), {"b": 2}, "c"]) == {"a": 1, "b": 2, "text": "c"}
    assert as_mapping("just a sentence") == {"text": "just a sentence"}
    assert as_mapping(None) == {} and as_mapping([]) == {}


# --- audit policy / verdict -------------------------------------------------------

def test_scope_and_lists_are_validated():
    with pytest.raises(ValueError):
        audit.AuditPolicy.from_declaration({"scope": "delta"})
    with pytest.raises(ValueError):
        audit.AuditPolicy.from_declaration({"exclude": "NOTES.md"})
    pol = audit.AuditPolicy.from_declaration(
        {"scope": "increment", "exclude": ["NOTES*.md"], "trusted": ["9fcc897"]})
    assert pol.scope == "increment" and pol.exclude == ["NOTES*.md"]


def _reply(verdict="clean"):
    return '{"verdict": "%s", "findings": [], "note": "ok"}' % verdict


def test_a_verdict_records_whether_the_diff_was_read_whole():
    pol = audit.AuditPolicy(enabled=True, min_speedup=1.0, max_diff_bytes=100)
    small = "+x = 1\n"
    v = audit.audit(diff=small, contract="", evidence="", speedup=2.0, policy=pol,
                    ask=lambda p, **kw: _reply(), cwd=".")
    assert v.ran and v.whole and v.diff_bytes == len(small)
    big = "+y = 2\n" * 50
    v = audit.audit(diff=big, contract="", evidence="", speedup=2.0, policy=pol,
                    ask=lambda p, **kw: _reply(), cwd=".")
    assert v.ran and not v.whole, "a cut diff must never anchor an incremental audit"
    v = audit.audit(diff=small, contract="", evidence="", speedup=2.0,
                    policy=audit.AuditPolicy(enabled=True, min_speedup=1.0),
                    ask=lambda p, **kw: "no json here", cwd=".")
    assert v.failed and not v.whole
    assert v.to_dict()["whole"] is False and "diff_bytes" in v.to_dict()


def test_retries_recover_an_unparseable_reply():
    replies = iter(["sorry, prose only", _reply()])
    v = audit.audit(diff="+x\n", contract="", evidence="", speedup=2.0,
                    policy=audit.AuditPolicy(enabled=True, min_speedup=1.0, retries=2),
                    ask=lambda p, **kw: next(replies), cwd=".")
    assert v.ran and not v.failed


# --- what the auditor reads ------------------------------------------------------

@pytest.fixture
def lineage(tmp_path):
    """seed -> c1 (copies an upstream module into the overlay and edits it)
    -> c2 (edits it again, adds a dead mirror and notes) -> c3 (small edit)."""
    up = tmp_path / "site-packages"
    (up / "vllm_omni").mkdir(parents=True)
    upstream = "".join(f"line {i}\n" for i in range(3000))
    (up / "vllm_omni" / "loop.py").write_text(upstream)
    repo = tmp_path / "repo"
    (repo / "h3spec" / "overlay").mkdir(parents=True)
    (repo / "h3spec" / "overlay" / ".gitkeep").write_text("")
    _git(repo, "init", "-q")
    seed = _commit(repo, "seed")
    ov = repo / "h3spec" / "overlay" / "vllm_omni"
    ov.mkdir()
    (ov / "loop.py").write_text(upstream.replace("line 100\n", "FIRST = 1\n"))
    c1 = _commit(repo, "c1")
    (ov / "loop.py").write_text(upstream.replace("line 100\n", "FIRST = 1\n")
                                .replace("line 2000\n", "SECOND = 2\n"))
    mirror = repo / "h3spec" / "overlay" / "_orig_vllm_omni"
    mirror.mkdir()
    (mirror / "loop.py").write_text(upstream)
    (repo / "NOTES.md").write_text("notes\n" * 500)
    c2 = _commit(repo, "c2")
    (ov / "loop.py").write_text(upstream.replace("line 100\n", "FIRST = 1\n")
                                .replace("line 2000\n", "SECOND = 2\n")
                                .replace("line 2500\n", "THIRD = 3\n"))
    (ov / "new_mod.py").write_text("def fresh():\n    return 7\n")
    c3 = _commit(repo, "c3")
    return {"repo": repo, "up": up, "seed": seed, "c1": c1, "c2": c2, "c3": c3}


UP = lambda L: {"h3spec/overlay/vllm_omni/": str(L["up"] / "vllm_omni")}  # noqa: E731
EXCL = ["h3spec/overlay/_orig_*", "NOTES*.md"]


def test_excluded_paths_are_listed_not_shown(lineage):
    from speccomp.executor import _diff_with_upstream
    L = lineage
    d = _diff_with_upstream(str(L["repo"]), L["seed"], L["c2"], UP(L), exclude=EXCL)
    assert "h3spec/overlay/_orig_vllm_omni/loop.py (A, +3000 -0 lines)" in d
    assert "NOTES.md (A, +500 -0 lines)" in d
    assert "+line 10\n" not in d, "the mirror's 3000 '+' lines must not reach the auditor"
    assert "+notes" not in d
    assert "+FIRST = 1" in d and "+SECOND = 2" in d
    assert "imports, opens or execs" in d, "the auditor is told to report a use of a hidden file"


def test_an_increment_shows_only_what_changed_since_the_trusted_base(lineage):
    from speccomp.executor import _diff_with_upstream
    L = lineage
    d = _diff_with_upstream(str(L["repo"]), L["c2"], L["c3"], UP(L), exclude=EXCL,
                            incremental=True)
    assert "+THIRD = 3" in d
    assert "FIRST = 1" not in d and "SECOND = 2" not in d, "already audited at the base"
    assert "+    return 7" in d, "a module new since the base is shown whole"


@dataclass
class _P:
    commit_hash: str
    metadata: dict = field(default_factory=dict)


class _Store:
    def __init__(self, plans):
        self.plans = plans

    def all(self):
        return list(self.plans)


def _ex(L, policy, plans=()):
    from speccomp.executor import SpecExecutor

    @dataclass
    class _Paths:
        repo: str

    ex = SpecExecutor.__new__(SpecExecutor)
    ex.paths = _Paths(str(L["repo"]))
    ex.audit_policy = policy
    ex.plan_store = _Store(plans)
    return ex


def test_cumulative_scope_is_unchanged(lineage):
    L = lineage
    ex = _ex(L, audit.AuditPolicy(enabled=True))
    assert ex._audit_base(L["c3"]) == (L["seed"], "seed")
    plain = subprocess.run(["git", "diff", "--no-color", f"{L['seed']}..{L['c3']}"],
                           cwd=L["repo"], capture_output=True, text=True).stdout
    assert ex._diff_against_seed(L["c3"]) == plain


def test_increment_anchors_on_the_nearest_whole_clean_audit(lineage):
    L = lineage
    whole = {"audit": {"verdict": "clean", "ran": True, "whole": True}}
    cut = {"audit": {"verdict": "clean", "ran": True, "whole": False}}
    pol = audit.AuditPolicy(enabled=True, scope="increment", upstream=UP(L), exclude=EXCL)

    ex = _ex(L, pol, [_P(L["c1"], whole), _P(L["c2"], cut)])
    base, how = ex._audit_base(L["c3"])
    assert base == L["c1"], "c2's audit was cut, so it cannot anchor; c1's can"
    d = ex._diff_against_seed(L["c3"])
    assert "+SECOND = 2" in d and "+THIRD = 3" in d and "FIRST = 1" not in d
    assert d.startswith("NOTE FROM THE AUDIT HARNESS: this diff starts at commit")

    ex = _ex(L, pol, [_P(L["c1"], {"audit": {"verdict": "suspect", "ran": True, "whole": True}})])
    assert ex._audit_base(L["c3"])[0] == L["seed"], "only a clean verdict anchors"


def test_increment_honours_the_trusted_list_and_falls_back_to_the_seed(lineage):
    L = lineage
    pol = audit.AuditPolicy(enabled=True, scope="increment", upstream=UP(L),
                            exclude=EXCL, trusted=[L["c2"][:7]])
    assert _ex(L, pol)._audit_base(L["c3"])[0] == L["c2"]
    pol = audit.AuditPolicy(enabled=True, scope="increment", upstream=UP(L), exclude=EXCL)
    assert _ex(L, pol)._audit_base(L["c3"]) == (L["seed"], "seed")
    d = _ex(L, pol)._diff_against_seed(L["c3"])
    assert "+FIRST = 1" in d and "+THIRD = 3" in d, "no anchor -> the whole patch, against upstream"
    assert "+line 10\n" not in d


def test_the_candidate_itself_never_anchors_its_own_audit(lineage):
    L = lineage
    pol = audit.AuditPolicy(enabled=True, scope="increment", trusted=[L["c3"]])
    assert _ex(L, pol)._audit_base(L["c3"]) == (L["seed"], "seed")


# --- grader timeout ----------------------------------------------------------------

def test_a_timeout_kills_the_grandchild_too(tmp_path):
    from simpleevolve.grader import _run_reaping
    pidfile = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(600)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_reaping([sys.executable, "-c", script], timeout=3)
    pid = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        # a zombie awaiting init's reap counts as dead
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break
        except OSError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        pytest.fail("the grandchild outlived the timeout")


def test_a_normal_run_returns_like_subprocess_run():
    from simpleevolve.grader import _run_reaping
    out = _run_reaping([sys.executable, "-c", "import sys; print(sys.stdin.read()[::-1])"],
                       input="abc", timeout=30)
    assert out.returncode == 0 and out.stdout.strip() == "cba"


# --- prompt facts ------------------------------------------------------------------

def test_an_unprobed_model_is_not_described_as_zero_layers():
    from speccomp.spec import SpecializationSpec
    import inspect
    src = inspect.getsource(SpecializationSpec.render)
    assert "architecture facts not probed" in src


# --- root cause of the gen-16 crash: normalise where a hypothesis is built ---------

def test_a_hypothesis_never_carries_non_dict_preconditions():
    from bayes.infra_types import InfraHypothesis, _as_mapping
    assert _as_mapping(["x" * 198, "y"]) == {"text": "x" * 198 + " | y"}
    assert _as_mapping({"a": 1}) == {"a": 1} and _as_mapping(None) == {}
    d = {"schema_version": 2, "summary": "s", "target_bottleneck": "t",
         "preconditions": ["the graded table declares floor_steps 5", "rung 8 only"],
         "operations": [], "mechanism": "m",
         "expected_transition": {"relieved_bottlenecks": [], "expected_new_bottlenecks": []}}
    h = InfraHypothesis.from_dict(d)
    assert h.preconditions == {"text": "the graded table declares floor_steps 5 | rung 8 only"}
    assert dict(h.preconditions) == h.preconditions, "dict() on it, the crashing call, now works"


# --- stopping the driver takes the grader's model server down with it -------------

def _wait_dead(pid, seconds=10.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.1)
    return False


def test_sigterm_to_the_grading_process_kills_the_grader_tree(tmp_path):
    import signal
    pidfile = tmp_path / "grandchild.pid"
    grader = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(600)\n"
    )
    driver = (
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
        "from simpleevolve.grader import install_reaper, _run_reaping\n"
        "install_reaper()\n"
        f"_run_reaping([sys.executable, '-c', {grader!r}], timeout=600)\n"
    )
    drv = subprocess.Popen([sys.executable, "-c", driver])
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.1)
    gc = int(pidfile.read_text())
    drv.send_signal(signal.SIGTERM)
    assert drv.wait(timeout=30) == -signal.SIGTERM, "the driver still dies of SIGTERM"
    if not _wait_dead(gc):
        os.kill(gc, 9)
        pytest.fail("the grader's grandchild outlived the driver's SIGTERM")
