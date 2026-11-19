"""The three ways a declaration can exist and mean nothing.

Every bug these pin was found the same way and cost the same thing: something
was asked for, nothing objected, and the feature simply did not exist. None of
them made a test red, because the tests checked the components and not the
seam between them.

1. A PROMPT asks a model for a field the dataclass has no room for. The brood
   prompt told the model to put its strategy key in each hypothesis's
   `strategy` field for as long as mutations existed; `InfraHypothesis` had no
   such field, so `from_dict` dropped all 61 of them. The declared 7:5:3:3:2
   mix was a prior nothing could ever update, and "which kind of move pays
   here" was unanswerable from a finished run's own records.

2. `to_dict` writes a field `from_dict` does not read. The same loss, one
   layer down: the value survives into the JSON and dies on the way back, so
   it is present in the file a reader inspects and absent in the object the
   code uses.

3. A TASK FILE key is misspelled and silently ignored. `max_rigidty` loses an
   `i` and the rigidity gate is off while the task says it is on;
   `stratify_lenght` loses a `t` and the workload stops spanning the range the
   task describes; `new_token_jitter` loses an `s` and every request in the
   batch shares a generation length again -- which is exactly the invariant
   the jitter was added to remove.
"""

from __future__ import annotations

import ast
import inspect
import pytest

from bayes import adapters, icl_judge, infra_types


def _top_level_keys(schema: str) -> set[str]:
    """Keys at depth 1 of a JSON-ish schema string.

    Hand-written, because these schemas are illustrative rather than valid
    JSON -- they carry `[lo, hi]`, `null or number` and prose placeholders.
    """
    keys, depth, i = set(), 0, 0
    while i < len(schema):
        c = schema[i]
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        elif c == '"':
            j = schema.index('"', i + 1)
            word = schema[i + 1:j]
            k = j + 1
            while k < len(schema) and schema[k] in " \n":
                k += 1
            if depth == 1 and k < len(schema) and schema[k] == ":":
                keys.add(word)
            i = j
        i += 1
    return keys


# Schemas pasted into a model prompt, and the class the reply is parsed into.
PROMPT_SCHEMAS = [
    ("bayes.adapters._HYPOTHESIS_SCHEMA", adapters._HYPOTHESIS_SCHEMA,
     infra_types.InfraHypothesis),
    ("bayes.icl_judge._SAMPLE_SCHEMA", icl_judge._SAMPLE_SCHEMA,
     infra_types.JudgeSample),
]


@pytest.mark.parametrize("name,schema,cls", PROMPT_SCHEMAS,
                         ids=[n for n, _s, _c in PROMPT_SCHEMAS])
def test_every_field_a_prompt_asks_for_has_somewhere_to_land(name, schema, cls):
    asked = _top_level_keys(schema)
    assert asked, f"{name}: no keys parsed out of the schema -- the scanner is wrong"
    lost = asked - set(cls.__dataclass_fields__)
    assert not lost, (
        f"{name} asks the model for {sorted(lost)}, and {cls.__name__} has nowhere to "
        f"put it, so every value the model supplies is dropped at parse time. This is "
        f"how `strategy` went missing for the whole life of the mutations feature.")


def _dict_keys_written(fn: ast.FunctionDef) -> set[str]:
    out = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Dict):
            out |= {k.value for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return out


def _dict_keys_read(fn: ast.FunctionDef) -> set[str]:
    out = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args
                and isinstance(node.args[0], ast.Constant)):
            out.add(node.args[0].value)
        if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            out.add(node.slice.value)
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)):
            out.add(node.left.value)          # `"rel_tol" in d`
    return out


# Keys a `to_dict` emits on purpose without `from_dict` reading them back.
# Each needs a reason: the point of the test is that silence is not one.
ASYMMETRY_ALLOWED = {
    # `id` is derived from stored_id or the text hash, so reading it back
    # would let a stale file override the identity the code computes.
    ("Plan", "id"),
    # A version stamp, written from the module constant rather than from the
    # object, with no field to land in. Nothing a model or a task supplied is
    # lost. It is worth knowing that the stamp is currently decorative: these
    # three readers do not branch on it, so a file written by an older schema
    # is read as though it were current. That is a migration hazard the day
    # the schema moves, not a defect today -- and inventing a field nobody
    # reads would not fix it.
    ("RuntimeState", "schema_version"),
    ("StateTransition", "schema_version"),
    ("TransitionCase", "schema_version"),
}


def _round_trip_classes():
    for name, cls in vars(infra_types).items():
        if not (inspect.isclass(cls) and hasattr(cls, "to_dict")
                and hasattr(cls, "from_dict") and hasattr(cls, "__dataclass_fields__")):
            continue
        yield name, cls


@pytest.mark.parametrize("name,cls", list(_round_trip_classes()),
                         ids=[n for n, _c in _round_trip_classes()])
def test_what_to_dict_writes_from_dict_reads(name, cls):
    """A field that survives into the file and dies on the way back.

    Static rather than a real round trip, because constructing a valid
    instance of each of these generically is more fiction than test -- and
    the asymmetry is a property of the two functions, visible without
    running them.
    """
    src = inspect.getsource(cls)
    tree = ast.parse(inspect.cleandoc(src))
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "to_dict" not in fns or "from_dict" not in fns:
        pytest.skip("inherited, not defined here")
    written = _dict_keys_written(fns["to_dict"])
    read = _dict_keys_read(fns["from_dict"])
    lost = {k for k in written - read if (name, k) not in ASYMMETRY_ALLOWED}
    assert not lost, (
        f"{name}.to_dict writes {sorted(lost)} and {name}.from_dict never reads it, so "
        f"the value is in the JSON on disk and gone from the object in memory.")


# --- a misspelled task-file key must not be ignored -------------------------

def test_watchdog_refuses_a_misspelled_key():
    from speccomp.watchdog import WatchdogPolicy

    WatchdogPolicy.from_declaration({"offspec_weight": 0.25, "max_rigidity": 1.0})
    with pytest.raises(ValueError, match="max_rigidty"):
        WatchdogPolicy.from_declaration({"offspec_weight": 0.25, "max_rigidty": 1.0})


def test_equivalence_contract_refuses_a_misspelled_key():
    from speccomp import tiers

    tiers.resolve("raw_tolerance", {"rel_tol": 1e-4, "abs_floor": 1e-3})
    with pytest.raises(ValueError, match="abs_flooor"):
        tiers.resolve("raw_tolerance", {"rel_tol": 1e-4, "abs_flooor": 1e-3})


def test_scenario_refuses_a_misspelled_key():
    """The highest-cost version: this one changes what gets measured.

    Both typos below leave a scenario that loads, runs and scores. The first
    stops the lengths being bucketed across the declared range; the second
    gives every request in the batch the same generation length, restoring
    the invariant a whole-decode graph capture depends on.
    """
    import sys

    sys.path.insert(0, "examples/vllm_spec/grader/src")
    from vllm_spec_grader.workload import Scenario

    good = {"name": "b1", "batch": 1, "prompt_len": [10, 22000],
            "stratify_length": True, "max_new_tokens": 512,
            "new_tokens_jitter": [100, 10000], "sampling": {"ignore_eos": False}}
    assert Scenario.from_dict(good).stratify_length is True

    for typo, wrong in (("stratify_lenght", "stratify_length"),
                        ("new_token_jitter", "new_tokens_jitter")):
        bad = dict(good)
        bad[typo] = bad.pop(wrong)
        with pytest.raises(ValueError, match=typo):
            Scenario.from_dict(bad)


def test_the_auditor_is_told_the_truth_about_correctness():
    """The evidence block read a key no grader writes.

    `correctness.ok` was absent everywhere -- the graders write `passed` --
    and `.get("ok", True)` turned that absence into a pass. The auditor, whose
    whole job is to judge whether a win was earned, was told on every single
    candidate that correctness held.
    """
    from speccomp import audit

    base = {"objectives": {"speedup": 1.2}}
    passed = audit.evidence_block({**base, "correctness": {"passed": True, "level": "t"}}, 1.2)
    failed = audit.evidence_block({**base, "correctness": {"passed": False, "level": "t"}}, 1.2)
    silent = audit.evidence_block({**base, "correctness": {"level": "t"}}, 1.2)

    assert "passed" in passed and "FAILED" not in passed
    assert "FAILED" in failed, "a failing candidate must not be described as passing"
    # An absent gate is not a passing gate.
    assert "not recorded" in silent and "FAILED" not in silent


# --- mechanisms that existed but were not connected to anything ------------


def test_the_headroom_gate_is_shown_to_the_agent_it_gates():
    """The prompt slot existed; no caller ever filled it.

    `end_to_end_headroom` rejects a candidate whose target measures off the
    critical path. The number was computed every generation, used as that
    gate, and never rendered -- so the loop asked for twenty ideas from
    someone who could not see the ruler, then discarded the ones that missed.
    """
    from bayes.counterfactual import render_headroom
    from bayes.infra_types import CounterfactualReport

    empty = CounterfactualReport(baseline_state_ref="s", single_component_headroom={},
                                 pair_synergy={}, assumptions=[], replay_error_history={})
    assert render_headroom(empty) == "", "nothing measurable means nothing asserted"

    report = CounterfactualReport(
        baseline_state_ref="s",
        single_component_headroom={"sampler": 4_000_000.0, "attention": 1_000_000.0,
                                   "hidden": 0.0},
        pair_synergy={("sampler", "attention"): 500_000.0},
        assumptions=[], replay_error_history={})
    block = render_headroom(report)
    assert "sampler" in block and "4.000 ms" in block
    # The component the gate scores at zero is not advertised as an opportunity.
    assert "hidden" not in block
    assert "sampler + attention" in block
    # The caveat the module insists on travels with the number.
    assert "control flow" in block and "not that it is proven irrelevant" in block


def test_the_generator_is_actually_handed_the_headroom():
    """A renderer nobody calls is the same bug one layer along."""
    import inspect

    from speccomp import driver

    src = inspect.getsource(driver.build)
    assert "headroom_block=headroom_for(state)" in src, (
        "the driver must pass the headroom into the hypothesis prompt; the slot "
        "has been in the template since it was written and was always empty")


def test_the_four_gates_can_be_configured():
    """`self.gates` was assigned and never read, so every gate always ran.

    A gate that cannot be switched off cannot be ablated either, which makes
    "what does this gate buy" unanswerable about a component that rejects
    candidates every generation.
    """
    from bayes.interceptor import InfraExecutionInterceptor

    class _Plan:
        id = "p"
        hypothesis = None
        metadata: dict = {}

    class _J:
        pairwise_score = 0.5
        expected_delta: dict = {}

    full = InfraExecutionInterceptor()
    one = InfraExecutionInterceptor(gates=("robustness",))
    plans, judgments = [_Plan()], [_J()]
    assert len(full.screen(None, plans, judgments, None)[0].gate_results) == 4
    assert set(one.screen(None, plans, judgments, None)[0].gate_results) == {"robustness"}


def test_the_judge_block_reaches_the_judge_and_its_defaults_are_the_truth():
    """Declaring a `judge:` section used to be parsed and ignored.

    The defaults also have to match what the driver already did: wiring the
    block up while `pairwise` still defaulted to True would have switched
    pairwise voting on for every existing task at once -- a large silent
    change in cost and behaviour, arriving disguised as a bug fix.
    """
    from simpleevolve.config import JudgeConfig, load_config

    d = JudgeConfig()
    assert (d.cheap, d.pairwise, d.order_swap, d.retrieval_k) == (True, False, False, 6)

    cfg, _ = load_config("examples/vllm_spec/task_t1_qwen05.yaml",
                         ["judge.pairwise=true", "judge.cheap=false"])
    assert cfg.judge.pairwise is True and cfg.judge.cheap is False
