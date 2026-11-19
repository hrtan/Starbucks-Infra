"""The tier system must stay honest about three things.

A tier is the one object in this system that *licenses* a transformation, so
the ways it can be wrong are specific. It can quietly permit what the grader
forbids, which puts a contradiction in the same prompt. It can describe itself
in one modality's vocabulary, which silently makes the framework
language-model-only. And it can leak a nested value into the applicability
fingerprint, where preconditions are compared as canonicalised strings and a
dict would never match anything.

These tests pin those three, plus the backward compatibility that lets a live
run keep its own wording.
"""

from __future__ import annotations

import json

import pytest

from speccomp.tiers import ALIASES, EQUIVALENCE_LEVELS, TIERS, resolve

T3 = {"probe": {"name": "next_token_topk", "args": {"top_k": 64}},
      "distance": {"name": "topk_kl", "budget": 0.02}}


def test_every_legacy_name_still_resolves():
    """A task file written before the rename must keep loading."""
    assert resolve("bit_exact_logits").tier.name == "raw_tolerance"
    assert resolve("token_exact").tier.name == "artifact_exact"
    assert resolve("tolerance", T3).tier.name == "quality_budget"
    # and the canonical names work too
    assert resolve("raw_tolerance").tier.rank == 1
    assert resolve("artifact_exact").tier.rank == 2
    assert set(ALIASES) <= set(EQUIVALENCE_LEVELS)


def test_the_declared_string_survives_resolution():
    """``spec.equivalence`` keeps what the task wrote, so its own render,
    its recipes and its frozen config all keep reading the same word."""
    c = resolve("token_exact")
    assert c.declared_as == "token_exact"
    assert "token_exact" in c.render()
    assert c.fingerprint_facts()["equivalence"] == "token_exact"


def test_unknown_tier_is_refused():
    with pytest.raises(ValueError, match="must be one of"):
        resolve("close_enough")


def test_a_quality_tier_without_a_distance_is_refused():
    """The framework will not invent a quality metric: what quality means is
    modality-specific, so the task has to say."""
    with pytest.raises(ValueError, match="will not guess a quality metric"):
        resolve("quality_budget")
    with pytest.raises(ValueError, match="needs a 'budget'"):
        resolve("quality_budget", {"distance": {"name": "topk_kl"}})


def test_an_exact_tier_with_a_distance_is_refused():
    """A budget that would never be consulted is a misunderstanding, not a
    harmless extra: it reads as permission the gate does not grant."""
    with pytest.raises(ValueError, match="would never be consulted"):
        resolve("token_exact", {"distance": {"name": "topk_kl", "budget": 0.1}})


def test_tier_one_defaults_to_the_measured_threshold():
    """1e-4 sits in the 1600x gap between reduction noise (~4e-6 accumulated)
    and the loosest reduced precision (fp16 weights, ~6e-3)."""
    assert resolve("raw_tolerance").rel_tol == pytest.approx(1e-4)
    assert resolve("raw_tolerance", {"rel_tol": 1e-5}).rel_tol == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="positive"):
        resolve("raw_tolerance", {"rel_tol": 0})


def test_no_tier_DEFINES_itself_in_one_modality_s_vocabulary():
    """What makes the same three tiers serve a language model and an image
    model is that the *definition* -- the invariant and the gate -- never
    names a modality. The ``allows``/``forbids`` lists are illustrations of
    techniques, and those are domain-flavoured on purpose (tier 3 names
    multi-token prediction because the user asked for it); an image task
    would illustrate the same tier with different techniques. So the rule is
    scoped to the definition, which is the part the framework reasons with.
    """
    banned = ("token", "logit", "vocab", "pixel", "argmax", "expert")
    for t in TIERS.values():
        definition = f"{t.invariant} {t.gate}".lower()
        assert not [w for w in banned if w in definition], \
            f"{t.name} defines itself in one modality's terms: {definition}"
    # the per-task gate detail may name the artifact, because that IS the
    # task's modality talking -- which is the point of the artifact field
    assert "token_ids" in resolve("token_exact").gate_detail()
    assert "pixels_u8" in resolve("token_exact", {"artifact": "pixels_u8"}).gate_detail()


def test_a_task_may_keep_less_freedom_than_its_tier_offers():
    """vLLM specialisation sits at tier 2 but declares float32 as a static
    fact, so the 16-bit freedom tier 2 grants is one it does not take. Saying
    so is what stops the tier block contradicting the task text."""
    wide = resolve("token_exact")
    narrow = resolve("token_exact", {"restrict": ["reduced_precision"]})

    assert wide.reduced_precision and not wide.dtype_frozen
    assert not narrow.reduced_precision and narrow.dtype_frozen

    assert any("16-bit" in a for a in wide.effective_allows())
    assert not any("16-bit" in a for a in narrow.effective_allows())
    assert any("reduced precision" in f for f in narrow.effective_forbids())
    assert "narrowed" in narrow.render()

    # and the narrowing is what the gate is told, not the tier's ceiling
    assert narrow.fingerprint_facts()["reduced_precision"] is False
    assert narrow.to_dict()["dtype_frozen"] is True


def test_restrict_rejects_a_name_it_cannot_act_on():
    with pytest.raises(ValueError, match="unknown"):
        resolve("token_exact", {"restrict": ["typo_precision"]})


def test_fingerprint_facts_are_flat_scalars():
    """``bayes.interceptor._canon`` stringifies both sides, so a nested value
    would stringify and never match a precondition anyone would write."""
    for name, decl in (("raw_tolerance", None), ("token_exact", None), ("quality_budget", T3)):
        for k, v in resolve(name, decl).fingerprint_facts().items():
            assert isinstance(v, (str, int, float, bool)), f"{name}.{k} is {type(v)}"


def test_the_contract_crosses_the_process_boundary_as_json():
    """The grader runs in a venv where speccomp is not importable, so the
    contract must travel as plain data, not as an import."""
    d = resolve("quality_budget", T3).to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["rank"] == 3 and d["distances"][0]["budget"] == 0.02
    assert d["probe"]["args"]["top_k"] == 64


def test_each_tier_states_its_own_gate_with_this_task_s_numbers():
    assert "0.0001 relative" in resolve("raw_tolerance").gate_detail()
    assert "token_ids" in resolve("token_exact").gate_detail()
    assert "0.02" in resolve("quality_budget", T3).gate_detail()
    # the three render differently, and each names its own invariant
    texts = [resolve(n, d).render() for n, d in
             (("raw_tolerance", None), ("token_exact", None), ("quality_budget", T3))]
    assert len(set(texts)) == 3
    for t, tier in zip(texts, ("raw_tolerance", "artifact_exact", "quality_budget"), strict=True):
        assert TIERS[tier].invariant in t


def test_the_live_task_resolves_to_what_its_grader_actually_enforces():
    """vllm_spec's grader checks the precision switches. If the contract said
    16-bit were available, the agent would be told two different things in one
    prompt."""
    from simpleevolve.config import load_config
    from speccomp.spec import SpecializationSpec

    spec = SpecializationSpec.from_config(load_config("examples/vllm_spec/task.yaml")[0])
    assert spec.equivalence == "token_exact"           # unchanged for the frozen run
    assert spec.contract.tier.rank == 2
    assert spec.contract.reduced_precision is False    # matches LOSSLESS_FLAGS
    assert spec.contract.dtype_frozen is True


# --- tier 3: several distances, some of them only reported -----------------
#
# Quality is rarely one number. The tier-3 vLLM task gates on accuracy and
# reports perplexity beside it, so `distance` accepts a list and an entry may
# declare `budget: null` to be measured without ever being gated on.

T3_LIST = {"distance": [
    {"name": "accuracy_drop", "budget": 0.01, "mode": "relative", "per_task": 0.03},
    {"name": "perplexity_ratio", "budget": None},
]}


def test_distance_accepts_a_list_and_a_lone_mapping_alike():
    """The single-metric form has to keep working: it is what every existing
    tier-3 declaration and every doc example writes."""
    one = resolve("quality_budget", T3)
    assert len(one.distances) == 1 and one.distances[0].name == "topk_kl"
    many = resolve("quality_budget", T3_LIST)
    assert [d.name for d in many.distances] == ["accuracy_drop", "perplexity_ratio"]


def test_a_null_budget_is_reported_but_never_gated():
    c = resolve("quality_budget", T3_LIST)
    assert [d.name for d in c.gated_distances] == ["accuracy_drop"]
    assert [d.name for d in c.reported_distances] == ["perplexity_ratio"]
    # the one-clause readings pick the gated one, never the reported one
    assert "accuracy_drop" in c.short_gate()
    assert "perplexity_ratio" not in c.default_invariant()
    # but the gate's full detail still says the reported one exists
    assert "perplexity_ratio" in c.gate_detail()


def test_a_tier_three_contract_with_only_reported_distances_is_refused():
    """A tier that lets the output change, with nothing that can fail, is a
    contract that licenses anything."""
    with pytest.raises(ValueError, match="at least one GATED"):
        resolve("quality_budget", {"distance": [{"name": "perplexity_ratio",
                                                 "budget": None}]})


def test_an_omitted_budget_is_a_typo_and_an_explicit_null_is_a_decision():
    with pytest.raises(ValueError, match="needs a 'budget'"):
        resolve("quality_budget", {"distance": [{"name": "accuracy_drop"}]})
    assert resolve("quality_budget", {"distance": [
        {"name": "accuracy_drop", "budget": 0.01},
        {"name": "ppl", "budget": None}]}).reported_distances[0].name == "ppl"


def test_budget_mode_says_which_reading_of_one_percent_is_meant():
    rel = resolve("quality_budget", {"distance": {"name": "acc", "budget": 0.01}})
    pts = resolve("quality_budget", {"distance": {"name": "acc", "budget": 0.01,
                                                  "mode": "points"}})
    assert rel.distances[0].mode == "relative"      # the default
    assert "relative" in rel.gate_detail() and "points" in pts.gate_detail()
    with pytest.raises(ValueError, match="expected one of"):
        resolve("quality_budget", {"distance": {"name": "acc", "budget": 0.01,
                                                "mode": "percent"}})


def test_a_per_task_floor_needs_a_budget_to_sit_under():
    with pytest.raises(ValueError, match="per_task floor but no"):
        resolve("quality_budget", {"distance": [{"name": "acc", "budget": None,
                                                 "per_task": 0.03}]})


def test_a_repeated_distance_name_is_refused():
    """Two entries with one name means the later silently wins, and the task
    author believes both are in force."""
    with pytest.raises(ValueError, match="repeats a name"):
        resolve("quality_budget", {"distance": [{"name": "acc", "budget": 0.01},
                                                {"name": "acc", "budget": 0.02}]})


def test_a_negative_budget_is_refused():
    with pytest.raises(ValueError, match="negative budget"):
        resolve("quality_budget", {"distance": {"name": "acc", "budget": -0.01}})


# --- the tier-1/tier-2 reproducibility guard -------------------------------

def test_fingerprint_facts_keys_are_frozen():
    """Every key here is a hard legality gate on hypothesis preconditions via
    `bayes.interceptor._canon`, so adding one retroactively changes which
    hypotheses were legal in the tier-1 and tier-2 runs already on record.
    Tier-3 work must not widen this set; it carries its numbers in
    `to_dict()` and in the grader args instead."""
    expected = {"equivalence", "equivalence_tier", "dtype_frozen",
                "reduced_precision", "quantisation"}
    for name, decl in (("raw_tolerance", None), ("token_exact", None),
                       ("quality_budget", T3), ("quality_budget", T3_LIST)):
        assert set(resolve(name, decl).fingerprint_facts()) == expected, name


def test_the_exact_tiers_carry_no_distance_key_at_all():
    """A tier-1 or tier-2 contract reaching the grader with a distance key
    would be a new shape on a frozen path."""
    for name in ("raw_tolerance", "token_exact"):
        d = resolve(name).to_dict()
        assert "distance" not in d and "distances" not in d
