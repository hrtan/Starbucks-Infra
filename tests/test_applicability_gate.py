"""The applicability gate must reject contradictions, not vocabulary.

This gate sits in front of the expensive part of a generation: a hypothesis it
refuses is never built or measured. Across the two completed runs it refused
52 preconditions, and exactly one of those was a real contradiction. The other
51 were a hypothesis naming the right fact in its own words, or using a key the
task's own static facts declare.

Two failures produced them. A `device` key exists in both the hardware probe
("NVIDIA GB200") and the task's static facts ("cuda:0"), and the hardware one
shadowed the other -- so a hypothesis quoting the task's vocabulary was told it
contradicted the state, and two of the task's own shipped sentinels were
rejected by the task's own gate. And `preconditions` is free-form, so
hypotheses write prose in it ("GB200 sm10.0 (PDL capable)"); comparing that to
"NVIDIA GB200" as a string invents a verdict the data cannot support.
"""

from __future__ import annotations

from bayes.infra_types import (
    ExpectedTransition,
    FalsificationTest,
    InfraHypothesis,
    InfraOperation,
)
from bayes.interceptor import _adjudicable, _satisfies, apply_infra_gates

HW = {"device": "NVIDIA GB200", "sm_count": 152, "compute_capability": "10.0"}
MODEL = {"architecture": "Qwen2ForCausalLM", "model": "Qwen2.5-0.5B", "dtype": "float32",
         "device": "cuda:0", "batch_sizes": [1, 8], "sampling": "greedy"}


class _State:
    hardware_fingerprint = HW
    model_fingerprint = MODEL


def _hyp(preconditions):
    return InfraHypothesis(
        schema_version=2, summary="s", target_bottleneck="compute",
        preconditions=preconditions,
        operations=[InfraOperation(layer="kernel", component="c", symbol=None, action="a")],
        mechanism="m",
        expected_transition=ExpectedTransition(relieved_bottlenecks=["compute"],
                                               expected_new_bottlenecks=[]),
        invariants=["x"], falsification_tests=[FalsificationTest(metric="speedup", condition="c")],
    )


class _CF:                                  # maps, not callables
    single_component_headroom = {"c": 5.0}
    pair_synergy: dict = {}


def _gate(preconditions) -> str:
    return apply_infra_gates(_State(), _hyp(preconditions), _CF())["applicability"]


def test_a_key_in_both_fingerprints_is_satisfied_by_either():
    """`device` is "NVIDIA GB200" to the probe and "cuda:0" to the task. A
    hypothesis may quote whichever it means; the shipped `weight_streaming`
    and `reduction_order` sentinels quote the task's."""
    assert _gate({"device": "cuda:0"}).startswith("pass")
    assert _gate({"device": "NVIDIA GB200"}).startswith("pass")


def test_a_real_contradiction_is_still_refused():
    assert _gate({"dtype": "bfloat16"}).startswith("fail")
    # a value outside the declared facts is a contradiction
    assert _gate({"batch_sizes": "[16]"}).startswith("fail")
    assert "batch_sizes" in _gate({"batch_sizes": "[16]"})


def test_a_subset_of_a_declared_list_is_a_guarded_fast_path_not_a_contradiction():
    """qwen38_flash_vllm refused a batch-1 decode plan as "batch_sizes needs [1],
    state has [1, 8]"; the contract's fallback rule covers the other sizes."""
    assert _gate({"batch_sizes": "[1]"}).startswith("pass")
    assert _gate({"batch_sizes": "[8]"}).startswith("pass")
    assert _gate({"batch_sizes": "1"}).startswith("pass")
    assert _satisfies("[8]", "[1, 8]")
    assert not _satisfies("[1, 16]", "[1, 8]")


def test_a_prose_fact_does_not_refuse_a_short_true_claim():
    """The other side of the prose rule: qwen38's `kernel_surface` fact is a
    sentence, and "q38spec/kernels/src/*.cu" was refused as contradicting it."""
    class Prose(_State):
        model_fingerprint = {**MODEL, "kernel_surface": "q38spec/kernels/src/ — *.cu (CUDA) "
                             "and *.cpp (host C++) compiled by nvcc -shared"}

    out = apply_infra_gates(Prose(), _hyp({"kernel_surface": "q38spec/kernels/src/*.cu"}),
                            _CF())["applicability"]
    assert out.startswith("pass"), out
    assert "prose" in out, "an unchecked precondition must be visible"


def test_prose_is_passed_through_and_said_so_rather_than_adjudicated():
    for prose in ("GB200 sm10.0 (PDL capable)",
                  "GQA 14q/2kv head_dim 64",
                  "Qwen2.5-0.5B (hidden 896, ffn 4864)",
                  "EOS handled by segment-boundary check every k steps"):
        assert not _adjudicable(prose), prose
    out = _gate({"device": "GB200 sm10.0 (PDL capable)"})
    assert out.startswith("pass")
    assert "not adjudicable" in out, "an unchecked precondition must be visible"


def test_a_two_word_annotation_is_a_refinement_and_reaches_this_branch():
    """Short annotations slip past the prose test -- two words, no bracket --
    so they are the ones the prefix rule actually has to catch. All three
    below are real: they are every adjudicable precondition in the two runs
    that needed it (3 of 498; the other 495 matched exactly).
    """
    assert _adjudicable("Qwen2.5-0.5B fp32"), "must reach _satisfies, not the prose path"
    assert _satisfies("Qwen2.5-0.5B fp32", "Qwen2.5-0.5B")
    assert _satisfies("vllm-0.30.0 tensor_parallel_size=1", "vllm-0.30.0")
    # and the gate as a whole accepts it without calling it unchecked
    assert _gate({"model": "Qwen2.5-0.5B fp32"}) == "pass"

    # only in that direction
    assert not _satisfies("bfloat16", "float32")
    assert not _satisfies("[16]", "[1, 8]")


def test_an_unknown_key_still_passes_as_the_documented_escape_hatch():
    assert _gate({"fast_path_batch": 8}) == "pass"


def test_the_shipped_sentinels_all_clear_their_own_gate():
    """Two of them declare `device: cuda:0`, which the gate used to refuse."""
    import yaml
    from pathlib import Path
    task = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "examples" / "vllm_spec" / "task.yaml")
        .read_text(encoding="utf-8"))
    for s in task["spec"]["sentinels"]:
        pc = s.get("preconditions") or {}
        if not pc:
            continue
        assert _gate(pc).startswith("pass"), f"{s['component']} rejected by its own gate: {pc}"
