"""What the hypothesis agent is told, and whether it can be held to it.

Every case here covers a measured failure of one qwen_image run (prior,
`qwen-image-gpu-shapes-dsv41flash-50g`), not a hypothetical:

- The hypothesis call ran in the FRAMEWORK's directory, so the agent that
  writes plans about the parent's code could not read the parent's code, and
  was root while every protected directory was 0700 for the agent uid. Its
  transcripts read the grader's timing source and listed the private prompt
  corpus.
- 46 implemented candidates, 16 of which beat their parent; the history the
  next generation read carried neither the parent's score (1.49x reads as a
  win against a 1.54x incumbent) nor why a rejection was rejected, so
  "fp8 attention breaks the RMSE budget at 1312" had to be rediscovered.
- Every `backtrack` plan in that run was implemented on the incumbent, the
  brief having told the model it was branching from an ancestor. The winner's
  own text says "branch from the gen-7 ancestor"; its parent was gen 11.
- About half of all `operations[].symbol` fields were null and nothing checked
  the rest, so a plan could be about code that does not exist.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from bayes.adapters import (
    ClaudeHypothesisGenerator,
    hypothesis_to_text,
    validate_hypothesis,
)
from bayes.infra_types import InfraHypothesis
from bayes.runtime_state import RuntimeState
from speccomp import coderefs
from speccomp.driver import DROPPED_KINDS, lineage_tail, parent_tree_block, point_tree
from speccomp.mutations import BACKTRACK_IN_PLACE, MUTATIONS, MutationPolicy, brood, render

# --- 1. the measurement is out of reach of every call that can read ----------


def test_every_llm_role_that_runs_under_isolation_drops_privilege():
    """`drop = self.uid if kind == "implement" else 0` protected one role.

    The grader is kept out of reach by file mode, which only binds a process
    that is not root. The hypothesis and judge calls are the same `claude -p`
    with the same wholesale Bash, so as root they read straight past it --
    and the point of the hypothesis call is now to read code.
    """
    for kind in ("hypothesis", "judge", "implement", "broodplan", "audit"):
        assert kind in DROPPED_KINDS, f"{kind} would run as root past a 0700 grader"


def test_the_hypothesis_generator_reads_where_it_is_pointed():
    """Not `Path.cwd()`: that is the compiler's own checkout, which holds the
    seed, the grader and the framework, and not the candidate being extended."""
    seen = {}

    def fake(prompt, *, cwd, model, **kw):
        seen["cwd"] = cwd
        return json.dumps(_hypothesis())

    gen = ClaudeHypothesisGenerator(run_claude=fake, cwd=Path("/tmp/some-parent-tree"))
    gen(RuntimeState(state_id="s", commit_hash="c" * 40), [], 1)
    assert seen["cwd"] == Path("/tmp/some-parent-tree")


# --- 2. the parent's tree IS the working directory ---------------------------


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    """A two-commit repo: seed, then a candidate that edits one file."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (repo / "engine.py").write_text("def step():\n    return 1\n", encoding="utf-8")
    run("add", "-A")
    run("commit", "-qm", "seed")
    seed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    (repo / "engine.py").write_text("def step():\n    return 2\n\nclass Cache:\n"
                                    "    def warm(self):\n        pass\n", encoding="utf-8")
    run("add", "-A")
    run("commit", "-qm", "candidate")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    return repo, seed, head


def test_the_tree_is_reset_to_the_parent_and_the_prompt_says_which(tmp_path):
    repo, seed, head = _repo(tmp_path)
    tree = tmp_path / "tree"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(tree), seed],
                   cwd=repo, check=True, capture_output=True)
    assert point_tree(tree, head) == ""
    assert "return 2" in (tree / "engine.py").read_text(), "not the parent's code"

    block = parent_tree_block(repo, head, 1.47)
    assert head[:12] in block and "1.4700x" in block
    assert "engine.py" in block, "the lineage's own diff is what a plan starts from"


def test_a_tree_that_could_not_be_reset_is_not_passed_off_as_the_parent(tmp_path):
    """Silence here would be the worst outcome: the agent would read the
    PREVIOUS brood's tree as the parent and plan against the wrong code."""
    repo, _seed, head = _repo(tmp_path)
    block = parent_tree_block(repo, head, 1.47, failed="fatal: not a git repository")
    assert "could NOT be reset" in block
    assert "Do not read it as the parent's code" in block


# --- 3. history carries the lesson, not just the verdict ---------------------


@dataclass
class _Plan:
    commit_hash: str
    true_score: float | None
    status: str = ""
    feedback: str = ""
    metadata: dict | None = None


class _Store:
    def __init__(self, plans):
        self._plans = plans

    def all(self):
        return self._plans


class _Archive:
    def __init__(self, cases):
        self._cases = cases

    def all(self):
        return self._cases


def _case(gen, parent, cand, summary, strategy="deepen", status="improved", layer="kernel"):
    @dataclass
    class C:
        case_id: str
        parent_commit: str
        candidate_commit: str
        hypothesis: InfraHypothesis
        status: str
        code_diff_ref: str = ""
        outcome: dict | None = None
        provenance: dict | None = None
        result_timestamp: str = ""
        decision_timestamp: str = ""

    h = validate_hypothesis(_hypothesis(summary=summary, strategy=strategy, layer=layer))
    return C(case_id=f"c{gen}", parent_commit=parent, candidate_commit=cand, hypothesis=h,
             status=status, provenance={"generation": gen},
             result_timestamp=f"2026-01-0{gen}")


def test_a_row_says_what_the_candidate_did_to_its_parent():
    """1.49x is a win against 1.27x and a regression against 1.54x, and the
    history used to print the bare number for both."""
    plans = [_Plan("p" * 40, 1.54, "improved"), _Plan("c" * 40, 1.49, "improved")]
    text = lineage_tail(_Archive([_case(3, "p" * 40, "c" * 40, "a plan")]), _Store(plans))
    assert "1.490x" in text
    assert "-3.2%" in text and "parent 1.540x" in text
    assert "regressed" in text, "a number below the parent's is not an improvement"


def test_a_rejected_candidate_carries_the_reason_it_was_rejected():
    """`[incorrect]` was the whole record, so every generation paid again to
    learn that fp8 attention breaks the budget at one shape."""
    plans = [_Plan("p" * 40, 1.48, "improved"),
             _Plan("c" * 40, None, "incorrect",
                   feedback="1312x1312|s8__2: image_rmse=2.881 exceeds budget 2.55\n"
                            "(diagnostics written to .claude/shared/eval_logs/dd4e3d19/)")]
    text = lineage_tail(_Archive([_case(4, "p" * 40, "c" * 40, "fp8 attention",
                                        status="incorrect")]), _Store(plans))
    assert "image_rmse=2.881 exceeds budget 2.55" in text
    assert "diagnostics written to" not in text, "the path is not the lesson"


def test_a_priced_or_refused_candidate_says_so_from_the_record():
    plans = [_Plan("p" * 40, 1.20, "improved"),
             _Plan("c" * 40, 1.00, "improved",
                   metadata={"watchdog": {"measured": 1.31, "priced": 1.00, "accepted": False,
                                          "worst_offspec": 0.62},
                             "audit": {"ran": True, "verdict": "cheating"}})]
    text = lineage_tail(_Archive([_case(5, "p" * 40, "c" * 40, "a narrow win")]), _Store(plans))
    assert "refused by the watchdog" in text and "0.620x" in text
    assert "audit: cheating" in text


def test_what_landed_comes_from_the_repository_when_the_grader_is_silent(tmp_path):
    """`code_diff_ref` is built from an overlay report. qwen_image's grader
    writes none, so every row in that run read "NO CODE LANDED" -- including
    a 1.475x improvement."""
    repo, seed, head = _repo(tmp_path)
    plans = [_Plan(seed, 1.00, "improved"), _Plan(head, 1.47, "improved")]
    text = lineage_tail(_Archive([_case(2, seed, head, "a plan")]), _Store(plans), repo=repo)
    assert "engine.py" in text and "NO CODE LANDED" not in text


def test_the_aggregate_table_does_not_grow_with_the_run():
    """Thirty rows are listed; the per-layer table covers all of them, so the
    oldest lesson survives the cut without the prompt growing per generation."""
    plans = [_Plan("p" * 40, 1.0, "improved")]
    cases = []
    for g in range(1, 60):
        cand = f"{g:040d}"
        plans.append(_Plan(cand, 1.0 + g / 100, "improved"))
        cases.append(_case(g, "p" * 40, cand, f"plan {g}",
                           layer="memory" if g % 2 else "kernel"))
    text = lineage_tail(_Archive(cases), _Store(plans))
    assert "LAST 30 OF 59 CANDIDATES" in text
    assert "EVERY CANDIDATE SO FAR, BY LAYER (59 in all" in text
    assert "memory" in text and "kernel" in text
    assert "plan 1 " not in text and "plan 59" in text


# --- 4. backtrack asks for a move the tree allows ---------------------------


def test_backtrack_on_the_incumbent_asks_to_undo_rather_than_to_branch():
    """The engine breeds every child of a generation from ONE parent and only
    steps back when generations go barren. Told it was branching from an
    ancestor, the model wrote plans for a checkout the implementer never had."""
    mix = MutationPolicy.from_declaration({"backtrack": 1, "deepen": 1})
    on_incumbent = render(brood(2, mix), on_incumbent=True)
    assert "undo one of the incumbent's earlier changes" in on_incumbent
    assert BACKTRACK_IN_PLACE[:50] in on_incumbent
    assert "branching from an ANCESTOR" not in on_incumbent

    stepped_back = render(brood(2, mix), on_incumbent=False)
    assert "ANCESTOR" in stepped_back, "a real step back still says so"


def test_a_fixed_mix_is_not_described_as_having_shifted():
    """`fixed: true` means the mix does NOT change when a generation goes
    barren, and the barren header said it had -- on exactly the tasks that
    declare one."""
    mix = MutationPolicy.from_declaration({"deepen": 1, "backtrack": 1, "fixed": True})
    text = render(brood(2, mix, barren=2), barren=2, fixed=True, on_incumbent=True)
    assert "declared mix is fixed" in text
    assert "mix has shifted" not in text
    assert "no older one to step back to" in text


# --- 5. a plan names code that exists ---------------------------------------


def _tree_with_code(tmp_path: Path) -> Path:
    tree = tmp_path / "parent"
    (tree / "qispec" / "overlay").mkdir(parents=True)
    (tree / "qispec" / "overlay" / "pipeline.py").write_text(
        "STEP_TABLE = [1, 2]\n\n\n"
        "def denoise(x):\n    return x\n\n\n"
        "class Attention:\n    def forward(self, x):\n        return x\n",
        encoding="utf-8")
    return tree


def test_a_symbol_the_file_really_defines_is_verified(tmp_path):
    index = coderefs.SymbolIndex(_tree_with_code(tmp_path))
    refs = [{"file": "qispec/overlay/pipeline.py", "symbol": "denoise"},
            {"file": "pipeline.py", "symbol": "Attention.forward"},
            {"file": "qispec/overlay/pipeline.py", "symbol": "STEP_TABLE"}]
    assert index.problems(refs) == []
    assert all(r["verified"] for r in refs)


def test_a_symbol_that_is_only_mentioned_does_not_count(tmp_path):
    """Grep would match a name in a comment, a string or an import, and a plan
    anchored to a mention rather than a definition is the failure this catches."""
    tree = tmp_path / "parent"
    tree.mkdir()
    (tree / "engine.py").write_text(
        "# teacache_step is what we should add\n"
        "HINT = 'teacache_step'\n"
        "from elsewhere import teacache_step\n", encoding="utf-8")
    index = coderefs.SymbolIndex(tree)
    refs = [{"file": "engine.py", "symbol": "teacache_step"}]
    problems = index.problems(refs)
    assert problems and "defines no 'teacache_step'" in problems[0]
    assert refs[0]["verified"] is False


def test_a_missing_file_and_an_empty_list_are_both_named(tmp_path):
    index = coderefs.SymbolIndex(_tree_with_code(tmp_path))
    assert "not a file" in index.problems([{"file": "nope.py", "symbol": "x"}])[0]
    assert "code_refs is empty" in index.problems([])[0]
    assert index.problems([], minimum=0) == [], "0 disables the ask as well as the check"


def test_an_unverified_reference_is_flagged_to_the_implementer_not_deleted():
    """A plan may name the symbol it intends to create, and the implement
    prompt already says to land the closest faithful version. It can only do
    that if it knows which anchor did not resolve."""
    h = validate_hypothesis(_hypothesis())
    h.code_refs = [{"file": "a.py", "symbol": "real", "verified": True},
                   {"file": "a.py", "symbol": "imagined", "verified": False}]
    text = hypothesis_to_text(h)
    assert "a.py::real" in text
    assert "a.py::imagined (NOT found in the parent's code)" in text


def test_unresolvable_references_buy_exactly_one_repair_round():
    calls = []

    def fake(prompt, *, cwd, model, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(_hypothesis(refs=[{"file": "ghost.py", "symbol": "nope"}]))
        return json.dumps(_hypothesis(refs=[{"file": "real.py", "symbol": "yes"}]))

    def check(h):
        return [] if any(r["file"] == "real.py" for r in h.code_refs) else ["ghost.py missing"]

    gen = ClaudeHypothesisGenerator(run_claude=fake, check_refs=check)
    out = gen(RuntimeState(state_id="s", commit_hash="c" * 40), [], 1)
    assert len(calls) == 2, "one repair, not a loop"
    assert out[0].code_refs[0]["file"] == "real.py"
    assert "ghost.py missing" in calls[1]


def test_a_repair_that_returns_fewer_hypotheses_loses_to_the_original():
    """The repair is for the references, and a generation must not shrink
    because one anchor did not resolve."""
    calls = []

    def fake(prompt, *, cwd, model, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            return "\n".join(json.dumps(_hypothesis(summary=f"plan {i}")) for i in range(3))
        return "{not json at all}"

    gen = ClaudeHypothesisGenerator(run_claude=fake, check_refs=lambda h: ["unresolved"])
    out = gen(RuntimeState(state_id="s", commit_hash="c" * 40), [], 3)
    assert len(out) == 3, "a failed repair must not cost the brood its hypotheses"


def test_the_anchoring_rate_is_reported_rather_than_left_in_the_plan_json():
    """This codebase's recurring failure is a thing built, declared, and never
    reached the place that uses it -- `test_tier1_gate` names three. A check
    whose result only exists inside a JSON file nobody opens is a fourth."""
    h = validate_hypothesis(_hypothesis())
    h.code_refs = [{"file": "a.py", "symbol": "ok", "verified": True},
                   {"file": "b.py", "symbol": "ghost", "verified": False}]
    missed = validate_hypothesis(_hypothesis(summary="other"))
    missed.code_refs = [{"file": "c.py", "symbol": "ghost", "verified": False}]

    t = coderefs.tally([h, missed])
    assert (t["plans"], t["anchored"], t["refs"], t["resolved"]) == (2, 1, 3, 1)
    assert t["fraction"] == 0.5
    assert "1/2 plan(s) named code that exists" in coderefs.render_tally(t)


def test_a_generation_with_no_brood_is_not_reported_as_nothing_anchored():
    """A failed hypothesis call says nothing about anchoring, and scoring it
    0% would blame the check for an outage."""
    assert coderefs.tally([]) is None
    assert coderefs.tally(None) is None
    assert coderefs.render_tally(None) == ""


def test_a_brood_where_nothing_resolved_says_to_suspect_the_harness():
    """0 of 11 is not eleven bad plans; it is a tree that is not where the
    index thinks it is."""
    h = validate_hypothesis(_hypothesis())
    h.code_refs = [{"file": "a.py", "symbol": "ghost", "verified": False}]
    assert "check that the tree reset is landing" in coderefs.render_tally(coderefs.tally([h]))


def test_adding_a_column_does_not_misalign_a_resumed_runs_curve(tmp_path):
    """A resume writes rows with the CURRENT fieldnames while the file keeps
    the header it was created with, so a new column writes N+1 values under N
    headings and every later row is off by one. These runs are resumed by
    re-running the same --run-dir, so that is the normal path, not the edge."""
    import csv

    from speccomp.driver import PROGRESS_FIELDS, migrate_progress

    old = [c for c in PROGRESS_FIELDS if c != "plans_anchored"]
    path = tmp_path / "progress.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerow({"gen": 0, "evals": 6, "best_so_far": 1.07, "wall_elapsed_s": 2718.8,
                    "n_claude_calls": 8, "n_cases": 1, "min_roofline_fraction": ""})

    rows, fields = migrate_progress(path, list(csv.DictReader(path.open(newline=""))))
    assert fields == PROGRESS_FIELDS
    with path.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(
            {**{k: "" for k in fields}, "gen": 1, "best_so_far": 1.2, "plans_anchored": 0.8})

    back = list(csv.DictReader(path.open(newline="")))
    assert [r["gen"] for r in back] == ["0", "1"]
    assert back[0]["best_so_far"] == "1.07", "the pre-existing curve moved"
    assert back[0]["plans_anchored"] == "", "blank is the honest value for a row that predates it"
    assert back[1]["plans_anchored"] == "0.8"


def test_a_column_this_version_does_not_know_is_kept_not_dropped(tmp_path):
    """The file may have been written by a newer driver; deleting a curve
    someone recorded is worse than carrying a column we ignore."""
    import csv

    from speccomp.driver import PROGRESS_FIELDS, migrate_progress

    path = tmp_path / "progress.csv"
    header = [c for c in PROGRESS_FIELDS if c != "plans_anchored"] + ["something_newer"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerow({**{k: "" for k in header}, "gen": 0, "best_so_far": 1.0,
                    "something_newer": "keep me"})
    rows, fields = migrate_progress(path, list(csv.DictReader(path.open(newline=""))))
    assert "something_newer" in fields and "plans_anchored" in fields
    assert rows[0]["something_newer"] == "keep me"


def test_the_shadowed_packages_are_known_before_the_overlay_has_anything_in_it():
    """h3_video's seed ships an EMPTY overlay -- the candidate's patch is what
    fills it -- so at generation 0 the overlay's shape names nothing. The
    finder module is the authority anyway: it is the code that does the
    shadowing, and it declares what it shadows."""
    seed = Path(__file__).resolve().parent.parent / "examples"
    assert coderefs._finder_targets(seed / "h3_video/seed/h3spec/__init__.py") == \
        ["vllm_omni", "vllm"]
    assert coderefs._finder_targets(seed / "qwen_image/seed/qispec/__init__.py") == ["diffusers"]
    # Read by AST, so nothing from the tree under optimisation is imported.
    assert coderefs._finder_targets(seed / "prime_speedup/seed/solve.py") == []


def test_the_installed_packages_an_overlay_shadows_are_searchable(tmp_path):
    """On h3_video and qwen_image the candidate is a thin overlay over an
    installed package, so most code a plan touches is not in the tree yet.
    The names come from the overlay's own shape, not a new declaration."""
    tree = tmp_path / "parent"
    (tree / "h3spec" / "overlay" / "json").mkdir(parents=True)
    (tree / "h3spec" / "overlay" / "not_a_package").mkdir(parents=True)
    roots = coderefs.engine_roots(tree, ["h3spec/overlay/"])
    assert any(r.name == "json" for r in roots), "the shadowed package resolves by import"
    index = coderefs.SymbolIndex(tree, roots)
    # `json.dumps` is defined in the real stdlib json package this resolved to.
    assert index.problems([{"file": "encoder.py", "symbol": "JSONEncoder"}]) == []


# --- helpers ----------------------------------------------------------------


def _hypothesis(summary="a plan", strategy="deepen", layer="kernel", refs=None) -> dict:
    return {
        "schema_version": 2,
        "summary": summary,
        "target_bottleneck": "attention",
        "preconditions": {},
        "operations": [{"layer": layer, "component": "attn", "symbol": "forward",
                        "action": "fuse", "params": {}}],
        "mechanism": "fewer launches",
        "expected_transition": {"relieved_bottlenecks": ["attention"],
                                "expected_new_bottlenecks": ["memory"],
                                "metric_ranges": {"speedup": [1.0, 1.2]}},
        "invariants": ["numerics unchanged"],
        "risks": [],
        "falsification_tests": [{"metric": "speedup", "condition": "output matches",
                                 "minimum_effect": None}],
        "evidence_refs": [],
        "strategy": strategy,
        "code_refs": refs if refs is not None else [{"file": "a.py", "symbol": "forward"}],
    }
