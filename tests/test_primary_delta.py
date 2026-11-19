"""The judge names its own metrics; the ranking has to understand them.

Regression test for a real loss. In one 8-generation run only 45% of the
judgments used the literal key ``speedup``; every other plan was ranked on
a constant 0.0 no matter what the judge predicted. An int4 weight-quantisation
plan was replayed afterwards and the judge gave it +45% three times out of
three, under the key ``tokens_per_s_b1_chat``. It was never built.
"""

from bayes.infra_types import ICLJudgment


def judgment(delta: dict) -> ICLJudgment:
    return ICLJudgment(
        expected_delta=delta, elicited_intervals={}, migration_scores={},
        regression_risk_score=0.0, aleatoric_noise=0.0, prompt_sensitivity=0.0,
        novelty_penalty=0.0, evidence_coverage=0.0, pairwise_score=None,
        order_consistency=0.0, calibration_status="uncalibrated", abstain=False,
    )


def test_literal_speedup_still_wins():
    assert judgment({"speedup": 0.55, "tok_s": 0.99}).primary_delta() == 0.55


def test_exact_names_take_priority_over_patterns():
    assert judgment({"overall_speedup": 0.3, "tok_s": 0.9}).primary_delta() == 0.3


def test_the_int4_judgment_that_was_lost():
    # Verbatim from the replay of the plan the run screened out.
    assert judgment({"tokens_per_s_b1_chat": 0.45, "step_bytes_streamed": 0.46,
                     "quality_acc_cand": -0.01,
                     "determinism_identical_runs": 0.0}).primary_delta() == 0.45


def test_rate_aliases():
    for key, val in (("tok_s", 0.2), ("decode_tok_s", 0.25),
                     ("tokens_per_second", 0.5), ("throughput_gain", 0.4)):
        assert judgment({key: val}).primary_delta() == val, key


def test_latency_is_not_a_speedup():
    """A latency improves by going DOWN; counting it would invert the ranking."""
    assert judgment({"b1_chat_ms_per_step": -120.0, "load_s": -0.4}).primary_delta() == 0.0


def test_offspec_is_priced_elsewhere():
    assert judgment({"offspec_speedup": 0.3}).primary_delta() == 0.0


def test_a_byte_count_is_not_a_token_rate():
    """`tokens_streamed` is bytes moved. An earlier pattern backtracked
    `token` + plural `s` out of it and scored it as a rate."""
    assert judgment({"tokens_streamed": 0.9}).primary_delta() == 0.0
    assert judgment({"step_bytes_streamed": 0.46}).primary_delta() == 0.0


def test_several_aliases_take_the_median_not_the_max():
    """Otherwise a judge buys rank by naming one prediction three ways."""
    assert judgment({"decode_tok_s": 0.2, "tok_s": 0.6}).primary_delta() == 0.4
    assert judgment({"tok_s": 0.1, "decode_tok_s": 0.2,
                     "throughput": 0.9}).primary_delta() == 0.2


def test_nothing_recognisable_falls_back():
    assert judgment({}).primary_delta() == 0.0
    assert judgment({"peak_rss": 0.3}).primary_delta() == 0.0
    assert judgment({}).primary_delta(default=-1.0) == -1.0


def test_both_call_sites_use_it():
    """The ranking and the persisted value must not disagree -- a logged
    number that did not rank the plan makes the run unauditable."""
    import inspect
    from bayes import infra_engine, interceptor
    assert "primary_delta()" in inspect.getsource(infra_engine.InfraEvolutionEngine._acquisition)
    assert "primary_delta()" in inspect.getsource(interceptor.InfraExecutionInterceptor.screen)


def test_prompt_schema_names_the_key():
    """The root cause: `"<metric>"` was a free placeholder."""
    from bayes.icl_judge import _SAMPLE_SCHEMA
    assert '"speedup"' in _SAMPLE_SCHEMA
    assert '"<metric>"' not in _SAMPLE_SCHEMA
