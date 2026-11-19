"""The device dossier must stay distinguishable from measurement.

Researched facts are the one input to this system that nobody measured. The
risk is not that a search returns nothing useful — it is that it returns
something confident and wrong, which then reads exactly like the probe's
output. These tests pin the three properties that keep the two apart:
provenance is never dropped, checkable claims are checked against this
machine, and a source caught being wrong is demoted and announced.
"""

from __future__ import annotations

from speccomp.dossier import Dossier, build, cache_key, parse
from speccomp.target import TargetProfile


def target():
    return TargetProfile(device="NVIDIA GB200", compute_capability="10.0", sm_count=152,
                         l2_cache_mb=129.2, device_memory_gb=184.3, hbm_gbps=6693.0,
                         graph_launch_us=1.2)


def line(claim, **kw):
    import json
    return json.dumps({"claim": claim, "kind": kw.get("kind", "mechanism"),
                       "actionable": kw.get("actionable", "do a thing"),
                       "source": "docs", "confidence": kw.get("confidence", "high")})


def test_parses_facts_and_keeps_provenance():
    facts, bad = parse(line("the architecture provides an async bulk copy engine"), target())
    assert len(facts) == 1 and bad == 0
    assert facts[0].provenance == "documented"
    assert "researched from documentation, NOT measured" in \
        Dossier(device="x", facts=facts).render()


def test_cross_checks_a_claim_against_the_probe_and_agrees():
    facts, bad = parse(line("this part has 152 SMs"), target())
    assert bad == 0
    assert "agrees" in facts[0].cross_check and "152" in facts[0].cross_check


def test_demotes_and_counts_a_claim_the_probe_contradicts():
    """A source wrong about something checkable is not trusted elsewhere."""
    facts, bad = parse(line("this part has 132 SMs", confidence="high"), target())
    assert bad == 1
    assert "DISAGREES" in facts[0].cross_check
    assert facts[0].confidence == "low"
    text = Dossier(device="x", facts=facts, disagreements=bad).render()
    assert "WARNING" in text and "contradict" in text


def test_a_disagreeing_source_sinks_below_the_rest():
    text = "\n".join([line("this part has 132 SMs"),
                      line("it supports distributed shared memory")])
    facts, bad = parse(text, target())
    assert bad == 1
    assert "DISAGREES" not in facts[0].cross_check      # the clean fact comes first
    assert "DISAGREES" in facts[-1].cross_check


def test_ignores_prose_and_malformed_lines():
    text = "Here is what I found:\n```\nnot json\n{\"kind\": \"mechanism\"}\n" + \
           line("L2 is 129 MB") + "\n```"
    facts, _ = parse(text, target())
    assert len(facts) == 1                              # the one with a claim
    assert "agrees" in facts[0].cross_check


def test_build_is_cached_per_device_and_never_calls_twice(tmp_path):
    calls = []

    def fake(prompt, *, cwd, model, **kw):
        calls.append(prompt)
        return line("it has an async bulk copy engine")

    t = target()
    first = build(t, fake, cache_dir=tmp_path, model="m")
    second = build(t, fake, cache_dir=tmp_path, model="m")
    assert len(calls) == 1
    assert [f.claim for f in first.facts] == [f.claim for f in second.facts]
    assert (tmp_path / f"dossier-{cache_key(t)}.json").exists()


def test_build_degrades_quietly_when_research_fails(tmp_path):
    def boom(prompt, *, cwd, model, **kw):
        raise RuntimeError("no network")

    d = build(target(), boom, cache_dir=tmp_path, model="m")
    assert d.facts == [] and d.render() == ""           # absent, not invented


def test_build_without_a_runner_returns_an_empty_dossier(tmp_path):
    d = build(target(), None, cache_dir=tmp_path)
    assert d.facts == []
