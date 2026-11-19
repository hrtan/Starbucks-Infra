"""The hypothesis agent's working directory, wired end to end.

`test_plan_quality.py` covers each piece on its own. This drives the real
`driver.build()` against a real run directory, with `claude` replaced by a
function that records what it was given -- because the failure being fixed
was precisely a renderer nobody called and a directory nobody set: the
hypothesis call ran in `Path.cwd()` for the whole life of the project and
the prompt never said where it was.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from bayes.plans import Plan, PlanStore
from bayes.runtime_state import RuntimeState
from simpleevolve.config import load_config
from simpleevolve.workspace import create_run
from speccomp.context import CompilerContext
from speccomp.driver import HYPOTHESIS_AGENT, build, mirror_contract
from speccomp.recipes import RecipeLibrary
from speccomp.spec import SpecializationSpec
from speccomp.target import TargetProfile

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "prime_speedup"


class _Tracker:
    """Stands in for LoggingClaude: records every call and answers plausibly."""

    def __init__(self):
        self.calls = []
        self.n_calls = 0
        self.uid = 0
        self.home = ""

    def __call__(self, prompt, *, cwd, model, kind="call", **kw):
        self.calls.append({"kind": kind, "cwd": Path(cwd), "prompt": prompt})
        self.n_calls += 1
        if kind == "hypothesis":
            return json.dumps({
                "schema_version": 2,
                "summary": "sieve the composites once",
                "target_bottleneck": "trial division",
                "preconditions": {},
                "operations": [{"layer": "runtime", "component": "sieve", "symbol": "run",
                                "action": "vectorize", "params": {}}],
                "mechanism": "one pass instead of per-candidate division",
                "expected_transition": {"relieved_bottlenecks": ["trial division"],
                                        "expected_new_bottlenecks": ["allocation"],
                                        "metric_ranges": {"speedup": [1.5, 3.0]}},
                "invariants": ["same primes returned"],
                "risks": [],
                "falsification_tests": [{"metric": "speedup", "condition": "output matches",
                                         "minimum_effect": None}],
                "evidence_refs": [],
                "strategy": "deepen",
                "code_refs": [{"file": "solve.py", "symbol": "run"}],
            })
        return "{}"


@pytest.fixture()
def rig(tmp_path):
    config, task_dir = load_config(EXAMPLE / "task.yaml", [f"run.run_dir={tmp_path}"])
    mirror_contract(config)
    paths = create_run(config, task_dir)
    tracker = _Tracker()
    ctx = CompilerContext(spec=SpecializationSpec.from_config(config), target=TargetProfile(),
                          recipes=RecipeLibrary(tmp_path / "recipes.json"))
    engine, store, archive, _memory = build(
        paths, config, task_dir, tracker, ctx,
        workers=1, n_children=1, top_k=1, num_parents=1, use_context=True,
    )
    return paths, config, tracker, engine, store, ctx


def _head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True, check=True).stdout.strip()


def test_build_gives_the_hypothesis_agent_a_worktree_of_its_own(rig):
    paths, _config, _tracker, _engine, _store, _ctx = rig
    tree = paths.worktree(HYPOTHESIS_AGENT)
    assert tree.is_dir(), "the agent that reads code needs a checkout to read"
    assert (tree / "solve.py").exists(), "the engine under optimisation is in it"
    assert "not yours to change" in (tree / "CLAUDE.md").read_text() \
        or "Do not edit" in (tree / "CLAUDE.md").read_text()
    # The measurement is not in it, by the same rules the implement worktrees get.
    settings = json.loads((tree / ".claude" / "settings.local.json").read_text())
    assert any("private" in rule for rule in settings["permissions"]["deny"])
    assert "Bash(git *)" in settings["permissions"]["deny"]


def test_the_brood_runs_in_that_tree_and_the_prompt_says_what_it_is(rig):
    paths, _config, tracker, engine, store, _ctx = rig
    repo_head = _head(paths.repo)
    state = RuntimeState(state_id="s0", commit_hash=repo_head)
    store.save(Plan(text="baseline", generation=-1, commit_hash=repo_head, true_score=1.0,
                   status="improved"))

    got = engine.generate_hypotheses(state, [], 1)
    assert len(got) == 1

    asked = [c for c in tracker.calls if c["kind"] == "hypothesis"]
    assert asked, "no hypothesis call was made"
    tree = paths.worktree(HYPOTHESIS_AGENT)
    assert asked[0]["cwd"] == tree, "the brood must be written where the parent's code is"

    prompt = asked[0]["prompt"]
    assert "THE PARENT'S CODE (your working directory)" in prompt
    assert repo_head[:12] in prompt, "the prompt names the commit the tree holds"
    assert "code_refs" in prompt, "the schema must ask for the anchors that get checked"


def test_the_tree_follows_the_parent_rather_than_staying_on_the_seed(rig):
    """A brood after a step back must read the parent it actually branches
    from -- otherwise the plan is written against the wrong code, which is
    the original bug one level along."""
    paths, _config, tracker, engine, store, _ctx = rig
    tree = paths.worktree(HYPOTHESIS_AGENT)
    seed = _head(paths.repo)

    # A candidate lands on a branch: the repo's HEAD does not move, so a tree
    # left alone would still show the seed.
    work = paths.worktree("spec-0")
    (work / "solve.py").write_text("def run(n):\n    return 'specialised'\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=work, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "candidate"], cwd=work, check=True,
                   capture_output=True)
    candidate = _head(work)
    assert candidate != seed
    assert "specialised" not in (tree / "solve.py").read_text(), \
        "precondition: the tree starts on the seed, so the reset is what moves it"

    store.save(Plan(text="baseline", generation=-1, commit_hash=seed, true_score=1.0,
                   status="improved"))
    store.save(Plan(text="candidate", generation=0, commit_hash=candidate, true_score=2.0,
                   status="improved"))
    engine.generate_hypotheses(RuntimeState(state_id="s1", commit_hash=candidate), [], 1)

    assert "specialised" in (tree / "solve.py").read_text(), \
        "the hypothesis tree is still on the seed, not on the parent"
    prompt = [c for c in tracker.calls if c["kind"] == "hypothesis"][-1]["prompt"]
    assert candidate[:12] in prompt


def test_the_judge_runs_in_the_same_tree_as_the_brood_it_ranks(rig):
    """It drops to the agent uid too, so it cannot be left pointed at the run
    directory that uid is excluded from."""
    paths, _config, tracker, engine, _store, _ctx = rig
    state = RuntimeState(state_id="s0", commit_hash=_head(paths.repo))
    hyp = engine.generate_hypotheses(state, [], 1)
    engine.judge_hypotheses(state, hyp, [])
    judged = [c for c in tracker.calls if c["kind"] == "judge"]
    assert judged, "no judge call was made"
    assert all(c["cwd"] == paths.worktree(HYPOTHESIS_AGENT) for c in judged)
