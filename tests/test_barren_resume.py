"""Barrenness must survive a restart.

It was a local in the run loop. Every restart set it to zero, and with it
the one fact that mattered: the incumbent had already failed to produce a
measurable child. Generations 12 and 13 of run-jitter both went barren, a
restart in between cleared the count, and generation 14 bred from the same
parent for the third time -- twelve more candidates against a parent twice
proven unable to pass the correctness gate.
"""

from __future__ import annotations

from dataclasses import dataclass

from speccomp.driver import barren_streak


@dataclass
class FakePlan:
    generation: int
    true_score: float | None


class FakeStore:
    def __init__(self, plans):
        self._plans = plans

    def all(self):
        return self._plans


def store(**by_gen):
    plans = []
    for key, scores in by_gen.items():
        gen = int(key.lstrip("g"))
        plans.extend(FakePlan(gen, s) for s in scores)
    return FakeStore(plans)


def test_a_restart_remembers_that_the_incumbent_is_failing():
    """The exact shape of run-jitter: 12 and 13 barren, restart, resume at 14."""
    s = store(g11=[1.5, None], g12=[None] * 8, g13=[None] * 8)
    assert barren_streak(s, 14) == 2


def test_a_productive_generation_ends_the_streak():
    s = store(g11=[None] * 8, g12=[1.42, None], g13=[None] * 8)
    assert barren_streak(s, 14) == 1, "only the run of barren generations counts"


def test_nothing_barren_means_the_incumbent_keeps_the_brood():
    s = store(g12=[None, 1.3], g13=[1.5, None])
    assert barren_streak(s, 14) == 0


def test_a_generation_that_never_ran_is_not_barren():
    """A gap is 'has not happened', not 'measured nothing'. Counting it would
    make a fresh run branch off the baseline for no reason."""
    s = store(g13=[None] * 8)
    assert barren_streak(s, 20) == 0, "the walk must stop at the gap, not through it"
    assert barren_streak(s, 14) == 1


def test_a_fresh_run_has_no_streak():
    assert barren_streak(FakeStore([]), 0) == 0
    assert barren_streak(FakeStore([]), 5) == 0


def test_the_baseline_generation_is_not_walked_into():
    """Generation -1 is the baseline, not a generation of the search."""
    s = store(g13=[None] * 4)
    plans = s.all() + [FakePlan(-1, None)]
    assert barren_streak(FakeStore(plans), 14) == 1


def test_a_revoked_plan_still_counts_as_measured():
    """Revocation caps the score at 1.0; it does not erase the measurement.
    A generation that produced one is not barren -- the machinery worked."""
    s = store(g13=[1.0, None, None])
    assert barren_streak(s, 14) == 0
