"""Tier 1 holds the RAW numeric output invariant, and used to hold nothing.

It declared three clauses -- logits within a relative tolerance, no tensor's
dtype changed, artifact identical -- and the grader implemented only the
third. A task could declare `raw_tolerance` and be graded by the tier-2
token check, with `correctness.level` reporting the hardcoded string
"token_exact" whatever the task said. Tier 3 refuses to load without a
declared distance; tier 1 loaded happily and ran a weaker gate in silence.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader"


def _load(name):
    if "vllm_spec_grader" not in sys.modules:
        pkg = types.ModuleType("vllm_spec_grader")
        pkg.__path__ = [str(PKG)]
        sys.modules["vllm_spec_grader"] = pkg
    ldr = importlib.machinery.SourceFileLoader(f"vllm_spec_grader.{name}", str(PKG / f"{name}.py"))
    spec = importlib.util.spec_from_loader(ldr.name, ldr)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ldr.name] = m
    spec.loader.exec_module(m)
    return m


G = _load("grader")
_mismatch_at = G._mismatch_at
RTOL = 1e-4


def rows(*vals):
    """One request, one step, top-k as (token, logit) pairs."""
    return [[[(100 + i, v) for i, v in enumerate(vals)]]]


# --- the numeric gate ----------------------------------------------------

def test_identical_logits_pass():
    assert G.logit_mismatch(rows(8.0, 3.0, 1.0), rows(8.0, 3.0, 1.0), RTOL) is None


def test_reassociation_noise_passes():
    """fp32 reassociation perturbs ~1e-6 relative -- two orders inside the
    budget. This tier exists to allow split-K and tree reductions."""
    assert G.logit_mismatch(rows(8.0, 3.0), rows(8.000008, 2.999997), RTOL) is None


def test_reduced_precision_is_caught():
    """bf16 weights move a logit ~1e-2 relative, 100x over."""
    bad = G.logit_mismatch(rows(8.0, 3.0), rows(8.08, 3.01), RTOL)
    assert bad and "relative difference" in bad and "over the declared" in bad


def test_a_perturbation_too_small_to_move_the_argmax_is_still_caught():
    """The whole reason tier 1 reads logits: token ids are a coarse probe.
    Here the ranking is untouched, so the tier-2 gate sees nothing, and the
    arithmetic has still left the declared tolerance."""
    ref, cand = rows(8.0, 3.0), rows(8.05, 3.0)
    assert [t for t, _ in ref[0][0]] == [t for t, _ in cand[0][0]], "argmax unchanged"
    assert G.logit_mismatch(ref, cand, RTOL) is not None


def test_values_attached_to_the_wrong_tokens_are_still_caught():
    """A true permutation -- the values moved between tokens -- is a real
    defect and still fails.

    This test used to assert the message "reordered the distribution",
    produced by comparing the two top-k lists position by position. That
    comparison also failed a harmless rank swap between two logits that
    agree to 1e-9, which is the argmax problem living inside the numeric
    gate. Comparing by token id keeps the real catch (below, 1.67e+00
    off) and drops the false one.
    """
    bad = G.logit_mismatch(rows(8.0, 3.0), [[[(101, 8.0), (100, 3.0)]]], RTOL)
    assert bad and "token 101" in bad and "1.67e+00" in bad


def test_near_zero_logits_do_not_demand_exact_equality():
    """A relative tolerance on a value near zero would be unsatisfiable."""
    assert G.logit_mismatch(rows(1e-9), rows(2e-9), RTOL) is None


def test_shape_disagreement_is_reported_not_ignored():
    assert "requests" in G.logit_mismatch(rows(1.0) * 2, rows(1.0), RTOL)
    assert "steps of logits" in G.logit_mismatch([[[(1, 1.0)], [(1, 1.0)]]], [[[(1, 1.0)]]], RTOL)


def test_no_logits_at_all_is_not_silently_a_pass():
    assert G.logit_mismatch([], [[[(1, 1.0)]]], RTOL) is not None
    assert G.logit_mismatch([], [], RTOL) is None, "both absent is not a mismatch"


# --- the dtype gate ------------------------------------------------------

FP32 = {"torch.float32": {"tensors": 290, "elements": 494032768}}


def test_an_unchanged_model_passes():
    assert G.dtype_mismatch(FP32, dict(FP32)) is None


def test_a_cast_weight_is_caught_where_the_flag_check_cannot_see_it():
    """`_lossy_flags` watches three torch globals. A candidate that casts a
    tensor and runs the matmul lower trips none of them."""
    cast = {"torch.float32": {"tensors": 289, "elements": 1},
            "torch.bfloat16": {"tensors": 1, "elements": 494031000}}
    bad = G.dtype_mismatch(FP32, cast)
    assert bad and "bfloat16" in bad


def test_the_same_dtypes_in_different_amounts_is_caught():
    assert G.dtype_mismatch(FP32, {"torch.float32": {"tensors": 288, "elements": 1}})


def test_a_missing_histogram_does_not_fail_the_candidate():
    """Absent evidence is not evidence -- the same rule the no-op detector
    follows for a failed profiler."""
    assert G.dtype_mismatch({}, FP32) is None
    assert G.dtype_mismatch(FP32, {}) is None


# --- the wiring that makes any of it run ---------------------------------

def test_the_tier_reaches_the_grader():
    """The grader runs in its own venv and cannot import speccomp; it only
    ever sees `config.grader.args`. A tier not copied there is a tier the
    measurement never applies."""
    from simpleevolve.config import load_config

    from speccomp.spec import SpecializationSpec
    cfg, _ = load_config("examples/vllm_spec/task.yaml")
    spec = SpecializationSpec.from_config(cfg)
    cfg.grader.args.setdefault("equivalence_tier", spec.contract.tier.name)
    cfg.grader.args.setdefault("tier_rank", spec.contract.tier.rank)
    assert cfg.grader.args["tier_rank"] == spec.contract.tier.rank
    src = (ROOT / "speccomp" / "driver.py").read_text(encoding="utf-8")
    for key in ("equivalence_tier", "tier_rank", "logit_rtol"):
        assert f'"{key}"' in src, f"{key} is never mirrored into grader args"


def test_tier_one_declares_a_tolerance_to_gate_on():
    from speccomp.tiers import TIERS
    t1 = TIERS["raw_tolerance"]
    assert t1.rank == 1 and t1.dtype_frozen is True
    assert 0 < t1.default_rel_tol < 1e-3, "tier 1 needs a usable numeric budget"


def test_the_reported_level_is_no_longer_hardcoded():
    """`correctness.level` said "token_exact" whatever the task declared."""
    src = (PKG / "grader.py").read_text(encoding="utf-8")
    assert '"level": "token_exact"' not in src
    assert 'self.args.get("equivalence_tier"' in src


def test_only_tier_one_pays_for_raw_logits():
    """Building the engine in raw-logits mode is a tier-1 cost; tiers 2 and
    3 must not be slowed down by a check they do not use."""
    src = (PKG / "grader.py").read_text(encoding="utf-8")
    assert 'if int(a.get("tier_rank", 2)) == 1 else 0' in src


def test_every_path_that_loads_config_mirrors_the_tier():
    """Third instance of one failure mode in this codebase: a thing that was
    built, declared, and never reached the place that uses it. The watchdog
    had zero callers; the mutation mix was missing from the resumed run's
    config; the tier was mirrored after the baseline had already been
    graded. So the mirror lives in the one function every path loads config
    through, and this pins it there."""
    src = (ROOT / "speccomp" / "driver.py").read_text(encoding="utf-8")
    calls = [ln for ln in src.splitlines()
             if ln.strip() == "mirror_contract(config)"]
    assert len(calls) == 2, (
        f"both the fresh-config and resumed-config returns must mirror, found {len(calls)}")
    # and it must be defined, and every call must sit, before anything grades
    assert src.index("def mirror_contract") < src.index("grading.grade_one")
    last_call = max(i for i, ln in enumerate(src.splitlines())
                    if ln.strip() == "mirror_contract(config)")
    grade = next(i for i, ln in enumerate(src.splitlines()) if "grading.grade_one" in ln)
    assert last_call < grade, "the baseline is graded before the tier is mirrored"


@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task_tier1.yaml"))
def test_the_mirror_produces_the_tier_the_task_declared(task):
    from simpleevolve.config import load_config

    from speccomp.driver import mirror_contract
    from speccomp.spec import SpecializationSpec
    cfg, _ = load_config(task)
    mirror_contract(cfg)
    want = SpecializationSpec.from_config(cfg).contract.tier
    assert cfg.grader.args["tier_rank"] == want.rank
    assert cfg.grader.args["equivalence_tier"] == want.name
    if want.rank == 1:
        assert cfg.grader.args["logit_rtol"] == want.default_rel_tol


# --- the spec describes what the grader measures, not the reverse --------

@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task_coverage.yaml",
                                  "examples/vllm_spec/task_tier1.yaml"))
def test_workload_facts_are_derived_from_the_grader(task):
    """They were declared by hand in two places -- the prose and
    `spec.static_facts` -- and both went stale the moment the scored
    scenarios changed: the agents were told batch 8 and 256-token prompts
    while the grader measured batch 1 at up to 22000. The grader is what
    runs, so it is the source."""
    from simpleevolve.config import load_config

    from speccomp.driver import derive_workload_facts, mirror_contract
    cfg, _ = load_config(task)
    mirror_contract(cfg)
    want = derive_workload_facts(cfg)
    scen = cfg.grader.args["scenarios"]
    assert want["batch_sizes"] == str(sorted({int(s["batch"]) for s in scen}))
    assert want["max_prompt_len"] == max(int(s["prompt_len"][1]) for s in scen)
    assert want["max_model_len"] == int(cfg.grader.args["max_model_len"])
    for k, v in want.items():
        assert cfg.spec.static_facts[k] == v, f"{k} not derived into static_facts"


def test_a_hand_written_workload_fact_is_overwritten_not_believed():
    from simpleevolve.config import load_config

    from speccomp.driver import mirror_contract
    cfg, _ = load_config("examples/vllm_spec/task.yaml")
    cfg.spec.static_facts["batch_sizes"] = "[1, 8, 64]"      # a lie
    cfg.spec.static_facts["max_prompt_len"] = 256
    mirror_contract(cfg)
    assert cfg.spec.static_facts["batch_sizes"] == "[1]"
    assert cfg.spec.static_facts["max_prompt_len"] == 22000


def test_the_prose_no_longer_restates_the_numbers():
    """One source, and it is the one that runs."""
    for task in ("examples/vllm_spec/task.yaml", "examples/vllm_spec/task_coverage.yaml"):
        text = Path(task).read_text(encoding="utf-8")
        head = text[:text.index("THE CONTRACT")]
        assert "b8_batch" not in head, f"{task}: prose still names a scored scenario"
        assert "max_model_len=2048" not in head, f"{task}: prose still fixes a stale limit"


def test_ignore_eos_is_only_a_fact_when_every_scenario_agrees():
    """A candidate may not assume something the scored set disagrees on."""
    from simpleevolve.config import load_config

    from speccomp.driver import derive_workload_facts
    cfg, _ = load_config("examples/vllm_spec/task.yaml")
    cfg.grader.args["scenarios"] = [
        {"name": "a", "batch": 1, "prompt_len": [10, 20], "max_new_tokens": 8,
         "sampling": {"ignore_eos": True}},
        {"name": "b", "batch": 1, "prompt_len": [10, 20], "max_new_tokens": 8,
         "sampling": {"ignore_eos": False}},
    ]
    assert "ignore_eos" not in derive_workload_facts(cfg)


@pytest.mark.parametrize("task", ("examples/vllm_spec/task.yaml",
                                  "examples/vllm_spec/task_coverage.yaml",
                                  "examples/vllm_spec/task_tier1.yaml"))
def test_no_duplicate_top_level_keys(task):
    """YAML lets a later key silently replace an earlier one, so a mangled
    edit loads fine and runs with half the file ignored. An edit that
    searched for `spec:` to find the end of a block matched inside
    `offspec:` -- the string ends with it -- and left the previous off-spec
    list orphaned under a second `spec:` key. Everything still parsed,
    every test still passed, and the file carried a dead block."""
    import yaml
    text = Path(task).read_text(encoding="utf-8")
    top = [ln.split(":")[0] for ln in text.splitlines()
           if ln and not ln[0].isspace() and ":" in ln and not ln.startswith("#")]
    dupes = {k for k in top if top.count(k) > 1}
    assert not dupes, f"{task}: duplicate top-level keys {dupes}"
    yaml.safe_load(text)


# --- the measurement is not handed to the thing being measured -----------

def test_nothing_tells_an_agent_to_read_the_grader():
    """Four places used to: two in the shared prompt template, two in the
    specialising executor's own instructions, plus a symlink that put the
    grader inside every worktree. The agent is supposed to optimise the
    engine, not the scorer."""
    for rel in ("simpleevolve/prompts.py", "speccomp/executor.py",
                "simpleevolve/workspace.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        # the path may appear in a comment explaining why it is gone
        live = "\n".join(ln for ln in src.splitlines()
                         if ".claude/grader" in ln and not ln.lstrip().startswith("#"))
        assert not live, f"{rel} still points an agent at the grader:\n{live}"


def test_the_contract_still_reaches_the_agent():
    """Removing the grader must not remove the rules. A candidate cannot
    aim at a tier it was never told about."""
    src = (ROOT / "speccomp" / "executor.py").read_text(encoding="utf-8")
    assert "contract" in src.lower()
    from speccomp.context import CompilerContext
    assert hasattr(CompilerContext, "render")


def test_the_model_name_is_derived_from_the_directory_the_grader_loads(tmp_path):
    """Copying a task to a second model must not leave the old name behind.

    Found by doing exactly that. `spec.model_dir` pointed at Qwen2.5-1.5B
    while `static_facts.model` still said 0.5B, which is two failures at
    once: the agents are handed a false declared fact to specialise on,
    and `CompilerContext.target_key` -- which keys the shared recipe
    library on the model -- collides, so every recipe proven on the 0.5B
    arrives at the 1.5B run labelled as proven there.
    """
    import yaml

    from simpleevolve.config import load_config
    from speccomp.driver import derive_workload_facts, mirror_contract
    from speccomp.spec import SpecializationSpec

    src = Path("examples/vllm_spec/task_t1_qwen05.yaml")
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    # A real second checkpoint, because from_config reads its config.json.
    other = Path("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-1.5B")
    raw["spec"]["model_dir"] = str(other)
    raw["spec"]["static_facts"]["model"] = "Qwen2.5-0.5B"      # the stale hand-written one
    moved = tmp_path / "task.yaml"
    moved.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    config, _ = load_config(moved)
    assert derive_workload_facts(config)["model"] == "Qwen2.5-1.5B"

    if other.exists():
        mirror_contract(config)
        spec = SpecializationSpec.from_config(config)
        assert spec.static_facts["model"] == "Qwen2.5-1.5B", \
            "the hand-written name must be replaced, not merged under"


def test_two_models_do_not_share_a_recipe_target(tmp_path):
    from simpleevolve.config import load_config
    from speccomp.context import CompilerContext
    from speccomp.driver import mirror_contract
    from speccomp.spec import SpecializationSpec
    from speccomp.target import TargetProfile

    keys = []
    for name in ("task_t1_qwen05.yaml", "task_t1_qwen15.yaml"):
        config, _ = load_config(Path("examples/vllm_spec") / name)
        mirror_contract(config)
        ctx = CompilerContext(spec=SpecializationSpec.from_config(config),
                              target=TargetProfile(device="gb200"))
        keys.append(ctx.target_key)
    assert keys[0] != keys[1], f"both runs would share recipes: {keys[0]}"
    assert "0.5B" in keys[0] and "1.5B" in keys[1]


# --- the tolerance gate must tolerate, including in rank order ----------

def _row(*pairs):
    """One request, one decode step, as the worker returns top-k."""
    return [[list(pairs)]]


def test_a_rank_swap_between_equal_logits_is_not_a_violation():
    """The argmax problem was hiding inside the numeric check.

    `logit_mismatch` used to walk the two top-k lists position by
    position and fail the candidate the moment the rank-r token differed.
    Two logits a nanovolt apart swap rank under any reassociation -- and
    reassociation is the headline thing tier 1 ALLOWS. So the tolerance
    gate behaved like an equality gate at exactly the places tolerance
    exists for.
    """
    ref = _row((7, 5.0000001), (9, 5.0000000), (3, 2.0))
    swapped = _row((9, 5.0000000), (7, 5.0000001), (3, 2.0))
    assert G.logit_mismatch(ref, swapped, RTOL) is None

    # and a value genuinely outside the tolerance still fails, same ranks
    moved = _row((7, 5.0010000), (9, 5.0000000), (3, 2.0))
    bad = G.logit_mismatch(ref, moved, RTOL)
    assert bad and "2.00e-04" in bad and "token 7" in bad


def test_a_token_that_outranks_what_the_candidate_kept_is_a_violation():
    ref = _row((7, 5.0), (9, 4.0), (3, 2.0))
    missing = _row((9, 4.0), (3, 2.0), (11, 1.0))      # 7 gone, and it was top
    bad = G.logit_mismatch(ref, missing, RTOL)
    assert bad and "token 7" in bad and "absent" in bad


def test_a_token_lost_at_the_top_k_boundary_is_not():
    """Truncation at k means the k-th and (k+1)-th trade places. That says
    nothing about agreement and must not be read as one."""
    ref = _row((7, 5.0), (9, 4.0), (3, 2.0))
    boundary = _row((7, 5.0), (9, 4.0), (11, 1.999999))
    assert G.logit_mismatch(ref, boundary, RTOL) is None


def test_the_tie_rate_counts_positions_no_one_can_reproduce():
    """A step whose top two logits are closer than the tolerance has no
    reproducible argmax -- not for a candidate, not for stock against
    itself. Measuring the rate is what turns "is this model lossless-able"
    from an assumption into a number."""
    rows = [[[(7, 5.0), (9, 5.0)],            # dead tie
             [(7, 5.0), (9, 1.0)],            # clear
             [(7, 5.0), (9, 4.9999)]]]        # within 1e-4 relative
    t = G.tie_rate(rows, RTOL)
    assert t["positions"] == 3
    assert t["ties"] == 2
    assert abs(t["rate"] - 2 / 3) < 1e-9
    assert t["closest_gap"] == 0.0

    none_tied = [[[(7, 5.0), (9, 1.0)]]]
    assert G.tie_rate(none_tied, RTOL)["ties"] == 0


def test_offspec_correctness_is_checked_a_fixed_number_of_times():
    """The number of inputs a candidate is judged on must be a decision.

    The correctness check used to live in the same loop as the timing
    measurement, which stops when the SPEED ratio converges. So a busy
    machine took more repetitions, drew more prompts, and had more
    chances to hit a rare disagreement -- reported as "the candidate
    broke correctness". The same candidate on a quiet machine passed.
    This pins the check count so the verdict does not depend on the
    weather.
    """
    src = (ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader/grader.py").read_text(
        encoding="utf-8")
    assert 'check_reps = _even(int(self.args.get("offspec_correctness_reps", 8)))' in src
    # the guard is on the check, not on the generation: the timing loop
    # still runs to convergence, it just stops judging. Tier 3 made this an
    # if/elif rather than a conditional expression -- a tier that lets the
    # output change cannot be judged by token equality -- so what is pinned
    # here is the property, not the one-liner it used to be written as:
    # past check_reps nothing is judged, whatever the tier.
    assert "if r >= check_reps:\n                        bad = None" in src
    assert '_first_mismatch(outs["cand"], outs["ref"])' in src
    assert '"offspec_correctness_reps": check_reps,' in src


def test_logit_spread_measures_the_instrument_against_itself():
    """The number that replaces a hardcoded tolerance.

    1e-4 was calibrated on a 0.5B model and then applied to every model
    as if it were a constant. It is not: it is a property of model x
    hardware x runtime. At Qwen2.5-1.5B the reference disagreed with
    ITSELF by 1.1e-4, so the declared gate failed stock vLLM against
    stock vLLM -- a statement about the instrument that was being
    recorded as a statement about candidates.
    """
    a = [[[(7, 5.0), (9, 4.0)], [(7, 2.0), (9, 1.0)]]]
    b = [[[(7, 5.0005), (9, 4.0)], [(7, 2.0), (9, 1.0)]]]
    out = G.logit_spread(a, b)
    assert abs(out["max_rel"] - 0.0001) < 1e-9     # 5.0005 vs 5.0 -> 1e-4
    assert out["steps"] == 2
    assert out["argmax_flips"] == 0
    assert out["worst_at"]["token"] == 7

    # an argmax flip between the two readings of the SAME engine
    c = [[[(7, 5.0), (9, 5.1)]]]
    d = [[[(7, 5.1), (9, 5.0)]]]
    assert G.logit_spread(c, d)["argmax_flips"] == 1

    # identical readings have no spread at all
    assert G.logit_spread(a, a)["max_rel"] == 0.0


def test_the_gate_calibrates_on_the_cross_process_floor_not_self_noise(tmp_path):
    """The first version of this gate measured the wrong reproducibility.

    It asked the reference the same question twice, which measures
    repeatability WITHIN one process -- exactly 0.0 in 6 of 6 measured
    runs, because the kernels are deterministic given identical state. The
    comparison the gate performs is BETWEEN two processes, where two
    identically configured stock engines were measured to differ by a
    fixed 3e-4..8e-4 (cudagraph capture under different free memory). So
    the gate never widened, and stock vLLM failed its own baseline.
    """
    g = G.Grader()
    g.private_dir = str(tmp_path)

    # Nothing measured yet: the gate stays where the task put it, and says
    # so rather than inventing a floor.
    assert g._known_floor() == 0.0

    g._record_floor({"max_rel": 5.0e-4, "steps": 32, "worst_at": None})
    assert g._known_floor() == pytest.approx(5.0e-4)

    # Monotone: a quieter later baseline must not shrink a gate that a
    # noisier one already proved necessary.
    g._record_floor({"max_rel": 1.0e-4, "steps": 32, "worst_at": None})
    assert g._known_floor() == pytest.approx(5.0e-4)

    # And the floor is kept where the thing being measured cannot read it.
    assert (tmp_path / "logit_floor.json").exists()

    src = (ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader/grader.py").read_text(
        encoding="utf-8")
    # the gate is raised to the measured cross-process floor, keyed to the
    # shape it is judging ...
    assert 'known = max(self._known_floor(s0.name), self._known_floor())' in src
    assert 'effective = max(rtol, known * float(self.args.get("noise_margin", 2.0)))' in src
    assert 'bad = logit_mismatch(rl, cl, effective, floor)' in src
    # ... only a candidate that shadows nothing may write that floor ...
    assert 'if not (cand_ready.get("overridden_modules") or []):' in src
    # ... and both numbers are recorded, so a reader can see which one bound
    assert '"reference_self_noise": float(self._noise["max_rel"]),' in src
    assert '"cross_process_floor": known,' in src


def test_the_floor_is_measured_before_anything_is_judged():
    """Ordering, not arithmetic, was what made the first fix incomplete.

    The floor was recorded inside the tier-1 gate, which runs after the
    scored loop AND after the off-spec loop. A run whose off-spec check
    failed therefore reached it with no floor on disk, so the
    undecidable-position test short-circuited and a stock 1.5B baseline
    still failed 1 run in 3.
    """
    src = (ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader/grader.py").read_text(
        encoding="utf-8")
    calib = src.index("self._calibrate_floors(ref, cand, cand_ready")
    scored = src.index("        per_scenario = {}")
    offspec = src.index("for s, draws in off:")
    gate = src.index("if tier == 1:")
    assert calib < scored < offspec < gate


def test_the_floor_is_keyed_by_shape(tmp_path):
    """A floor measured at batch 1 says nothing about batch 16.

    The offset comes from cudagraph capture, and which captured graph is
    replayed is selected by batch size. Measured: a baseline calibrated
    on b1_chat (batch 1) did not excuse an undecidable token in off_wide
    (batch 16), and the run failed.
    """
    g = G.Grader()
    g.private_dir = str(tmp_path)
    g._record_floor(1.0e-4, key="b1_chat")
    g._record_floor(9.0e-4, key="off_wide")
    assert g._known_floor("b1_chat") == pytest.approx(1.0e-4)
    assert g._known_floor("off_wide") == pytest.approx(9.0e-4)
    # an unmeasured shape is not silently given someone else's floor
    assert g._known_floor("off_ultralong") == 0.0


def test_an_unreproducible_draw_is_voided_rather_than_blamed():
    """A draw the reference cannot repeat decides nothing about a candidate.

    Before this, a token flip was attributed to the candidate whatever
    its cause, so engine nondeterminism entered the search's history as
    "this candidate broke correctness" -- and the search then bred away
    from a change that was never at fault.
    """
    src = (ROOT / "examples/vllm_spec/grader/src/vllm_spec_grader/grader.py").read_text(
        encoding="utf-8")
    # the reference is re-asked before any blame is assigned
    assert "def _blame(self, gen, ref, prompts, s, stored_ref, req_to)" in src
    # scored loop: void, keep the timing, do not fail the candidate
    assert 'self._voids.append(f"{s.name} rep {r}: {self_bad[:120]}")' in src
    # off-spec loop: same
    assert 'if bad and self._blame(gen, ref, prompts, s, outs["ref"], req_to):' in src
    # and a flood of voids is a measurement verdict, not a candidate one
    assert 'max_voids = int(self.args.get("max_voided_draws", 4))' in src
    assert "Not a verdict on the candidate" in src
    assert '"voided_draws": list(getattr(self, "_voids", [])),' in src


# --- a token the instrument could never have called -------------------------

class _FakeRef:
    """A reference worker that answers one gen_logits question."""

    def __init__(self, top2=None, fail=False):
        self.top2, self.fail, self.asked = top2, fail, []

    def request(self, cmd, timeout):
        self.asked.append(cmd)
        if self.fail:
            raise G.WorkerError("no raw logits on this engine")
        # one row, `n` steps, each step a sorted top-k of (token, logit)
        steps = [self.top2 for _ in range(int(cmd["n"]))]
        return {"out": [steps]}, 0.0


class _S:
    sampling: dict = {}
    name = "off_batch4"


def _drawn(arrive=(0,)):
    return ([[1, 2, 3]], [8], list(arrive))


def test_mismatch_at_reports_the_position_not_the_prose():
    assert _mismatch_at([[1, 2, 9]], [[1, 2, 3]]) == (0, 2)
    assert _mismatch_at([[1, 2, 3]], [[1, 2, 3]]) is None
    # a length disagreement has no single position; the formatter covers it
    assert _mismatch_at([[1], [2]], [[1]]) is None


def _grader(tmp_path, floor=None):
    g = G.Grader()
    g.private_dir = str(tmp_path)
    g.args = {"logit_abs_floor": 1e-3, "noise_margin": 2.0}
    if floor is not None:
        g._record_floor({"max_rel": floor})
    return g


def test_a_token_inside_the_harness_floor_is_voided_not_blamed(tmp_path):
    # floor 5e-4 relative, top logit 10.0 -> 1.0e-2 of absolute room
    g = _grader(tmp_path, floor=5.0e-4)
    ref = _FakeRef(top2=[(7, 10.0), (8, 9.995)])        # margin 5e-3, inside
    why = g._undecidable(ref, _drawn(), _S(), 0, 3, req_to=60)
    assert why and "not decidable by this measurement" in why
    assert ref.asked[0]["op"] == "gen_logits" and ref.asked[0]["n"] == 4


def test_a_token_well_outside_the_floor_stays_the_candidates_fault(tmp_path):
    g = _grader(tmp_path, floor=5.0e-4)
    ref = _FakeRef(top2=[(7, 10.0), (8, 9.95)])         # margin 5e-2, outside
    assert g._undecidable(ref, _drawn(), _S(), 0, 3, req_to=60) is None


def test_nothing_is_excused_before_a_floor_has_been_measured(tmp_path):
    g = _grader(tmp_path)                                # no baseline recorded
    ref = _FakeRef(top2=[(7, 10.0), (8, 10.0)])          # margin 0
    assert g._undecidable(ref, _drawn(), _S(), 0, 3, req_to=60) is None


def test_a_question_that_cannot_be_asked_is_not_a_free_pass(tmp_path):
    """The dangerous way to write this check is to excuse what it cannot see."""
    g = _grader(tmp_path, floor=5.0e-4)
    assert g._undecidable(_FakeRef(fail=True), _drawn(), _S(), 0, 3, req_to=60) is None
    # mid-decode arrivals: step 3 of a re-ask is not step 3 of what diverged
    ref = _FakeRef(top2=[(7, 10.0), (8, 10.0)])
    assert g._undecidable(ref, _drawn(arrive=(2,)), _S(), 0, 3, req_to=60) is None
    assert not ref.asked
