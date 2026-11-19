"""Non-uniform generation lengths: the invariant removal, and its blast radius.

The search kept converging on freezing the decode into one static shape, and
the reason was not cleverness on the candidate's part -- it was that the
harness handed it an invariant real traffic never has. A single
``SamplingParams`` for the whole batch means every request stops at the same
step, which is exactly the precondition a whole-decode CUDA graph needs. The
engine's own eligibility check already refuses a batch whose members have
different numbers of tokens left; the harness was just never producing one.

So the fix is not a rule against capturing. It is to draw a length per
request. These tests pin the two halves of that: it does remove the
invariant, and -- because changing how a shared RNG is consumed silently
rewrites every prompt drawn after it -- it changes nothing at all for a task
that has not asked for it.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B")


def _workload():
    path = ROOT / "examples" / "vllm_spec" / "grader" / "src" / "vllm_spec_grader" / "workload.py"
    pkg = types.ModuleType("vllm_spec_grader")
    pkg.__path__ = [str(path.parent)]
    sys.modules.setdefault("vllm_spec_grader", pkg)
    spec = importlib.util.spec_from_file_location("vllm_spec_grader.workload", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vllm_spec_grader.workload"] = mod
    spec.loader.exec_module(mod)
    return mod


W = _workload()


def _scen(**kw):
    d = {"name": "s", "batch": 8, "prompt_len": [32, 256], "max_new_tokens": 64}
    d.update(kw)
    return W.Scenario.from_dict(d)


def test_without_a_declared_jitter_every_request_shares_the_declared_length():
    s = _scen()
    assert s.new_tokens_jitter is None
    rng = random.Random(7)
    assert W.new_token_counts(rng, s) == [64] * 8


def test_a_scenario_without_jitter_consumes_nothing_from_the_shared_rng():
    """The prompt factory and the length draw share one generator, consumed in
    order. An unconditional draw here would shift every later prompt and
    quietly change the workload of every task that never asked for jitter."""
    s = _scen()
    a, b = random.Random(11), random.Random(11)
    W.new_token_counts(a, s)
    assert a.random() == b.random(), "rng advanced for a scenario with no jitter"


def test_a_declared_jitter_produces_a_batch_with_no_uniform_remaining():
    s = _scen(new_tokens_jitter=[24, 96])
    counts = W.new_token_counts(random.Random(3), s)
    assert len(counts) == 8
    assert all(24 <= c <= 96 for c in counts)
    # the property the whole-decode capture needs, now absent
    assert len(set(counts)) > 1, "a jittered batch must not have one uniform length"


def test_the_draw_is_reproducible_from_the_seed():
    s = _scen(new_tokens_jitter=[24, 96])
    assert W.new_token_counts(random.Random(5), s) == W.new_token_counts(random.Random(5), s)


@pytest.mark.skipif(not MODEL.exists(), reason="model checkpoint not on this machine")
def test_prompts_are_byte_identical_to_the_pre_jitter_draw_order(tmp_path):
    """The real regression risk: the new draw order changing old workloads."""
    pool = tmp_path / "passages.json"
    pool.write_text(json.dumps({"passages": [
        "The quick brown fox jumps over the lazy dog. " * 40,
        "Specialising an engine means removing a generality it does not need. " * 30,
    ]}), encoding="utf-8")
    factory = W.PromptFactory(pool, MODEL)
    scens = [_scen(name="a", batch=2, max_new_tokens=16),
             _scen(name="b", batch=3, max_new_tokens=8)]

    # old order: prompts only, in scenario order
    rng = random.Random(99)
    old = [factory.batch(rng, s) for s in scens]
    # new order: prompts then lengths, per scenario
    rng = random.Random(99)
    new = []
    for s in scens:
        p = factory.batch(rng, s)
        W.new_token_counts(rng, s)
        new.append(p)
    assert old == new, "adding the length draw must not perturb prompts without jitter"

    # and with jitter it legitimately does -- which is why it is opt-in
    jit = [_scen(name="a", batch=2, max_new_tokens=16, new_tokens_jitter=[8, 24]),
           _scen(name="b", batch=3, max_new_tokens=8)]
    rng = random.Random(99)
    shifted = []
    for s in jit:
        p = factory.batch(rng, s)
        W.new_token_counts(rng, s)
        shifted.append(p)
    assert shifted[1] != old[1], "a jittered scenario is expected to shift later draws"


# --- arrivals: the other invariant a captured graph is built on -------------

def test_without_declared_arrivals_everyone_starts_together():
    s = _scen()
    assert s.arrivals is None
    assert W.arrival_steps(random.Random(4), s) == [0] * 8


def test_a_scenario_without_arrivals_consumes_nothing_from_the_shared_rng():
    a, b = random.Random(13), random.Random(13)
    W.arrival_steps(a, _scen())
    assert a.random() == b.random(), "rng advanced for a scenario with no arrivals"


def test_declared_arrivals_grow_the_batch_over_time():
    s = _scen(arrivals=[1, 40])
    steps = W.arrival_steps(random.Random(2), s)
    assert len(steps) == 8
    # something must be running for a step to happen at all
    assert steps[0] == 0
    assert all(1 <= x <= 40 for x in steps[1:])
    assert steps == sorted(steps), "arrivals are handed over in schedule order"
    # the property a batch-size-keyed capture needs, now absent
    assert len(set(steps)) > 1, "the batch size must change while it decodes"


def test_a_single_request_cannot_have_arrivals():
    """One request is the batch; there is nothing to join."""
    assert W.arrival_steps(random.Random(1), _scen(batch=1, arrivals=[1, 40])) == [0]


def test_the_scored_workload_still_removes_both_invariants():
    """The jitter/arrivals ablation pair is gone -- the two task files became
    identical once scoring dropped to batch 1, so there was nothing left to
    ablate. What the treatment arm existed to prove must still hold in the
    single remaining task: the scored workload must not hand a candidate a
    fixed shape. It now does that through length rather than through batch
    membership, which batch 1 cannot have."""
    from simpleevolve.config import load_config
    s = load_config("examples/vllm_spec/task.yaml")[0].grader.args["scenarios"][0]
    assert s["stratify_length"] is True
    assert s["new_tokens_jitter"], "generation length must still vary per request"
    assert s["sampling"].get("ignore_eos") is False, "EOS must still be able to stop a run early"
def test_a_batch_of_one_still_gets_its_drawn_length():
    """Regression: the dispatch asked "is the batch non-uniform?" when it
    should have asked "does the draw differ from the declared length?".
    A single-request batch is trivially uniform, so its jitter was discarded
    and the engine kept receiving the constant from the task file."""
    s = _scen(batch=1, max_new_tokens=128, new_tokens_jitter=[64, 192])
    drawn = W.new_token_counts(random.Random(0), s)
    assert len(drawn) == 1

    def dispatch(lengths, scenario):          # the rule the grader applies
        return (lengths if any(x != scenario.max_new_tokens for x in lengths)
                else scenario.max_new_tokens)

    # whatever is drawn, if it is not the declared value it must be sent
    for v in (64, 137, 192):
        assert dispatch([v], s) == [v], f"a drawn {v} must reach the engine"
    assert dispatch([128], s) == 128, "a draw equal to the declared value needs no list"
