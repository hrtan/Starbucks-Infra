"""When the search is allowed to be declared finished.

The plateau rule stopped run-jitter twice, both times wrongly. It counted
barren generations -- which append an unchanged best and mean the machinery
failed, not that the search is out of ideas -- and it compared scores from
either side of a rescoring, where `best_so_far` legitimately went DOWN.
The second stop landed one generation after the run escaped a bad lineage
and improved.
"""

from __future__ import annotations

from speccomp.roofline import RooflineReport, StopDecision, comparable_tail, should_stop


class NoFloor(RooflineReport):
    """A report that never triggers the roofline stop, so only the plateau
    rule is under test."""

    def __init__(self):
        pass

    def min_fraction(self):
        return None


R = NoFloor()


def stop(history, *, measured=None, window=6, gain=0.01) -> StopDecision:
    return should_stop(R, history, roofline_fraction=0.9,
                       plateau_generations=window, min_gain=gain, measured=measured)


# --- only one scale at a time -------------------------------------------

def test_best_so_far_only_falls_when_the_rule_changed():
    """It is monotone while scoring is fixed, so a drop marks a rescoring
    and everything before it is on a superseded scale."""
    assert comparable_tail([1.1, 1.3, 1.5]) == [1.1, 1.3, 1.5]
    assert comparable_tail([1.68, 1.45, 1.50, 1.52]) == [1.45, 1.50, 1.52]
    assert comparable_tail([1.2, 1.1, 1.3, 1.15, 1.4]) == [1.15, 1.4], "the LAST drop wins"
    assert comparable_tail([]) == [] and comparable_tail([1.0]) == [1.0]


def test_a_rescoring_is_not_a_stall():
    """Real numbers: 1.681 on the raw scale against 1.502 on the priced one
    was read as six generations of no progress."""
    history = [1.11, 1.33, 1.38, 1.38, 1.38, 1.43, 1.681, 1.448, 1.502]
    assert not stop(history).stop, "the drop at the rescoring must reset the window"


# --- barren generations are not stalls ----------------------------------

def test_barren_generations_do_not_count_toward_a_plateau():
    """Generations 11-14: every candidate inherited one parent's correctness
    defect, so nothing was graded at all. That is the machinery failing."""
    history = [1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50]
    barren = [True] + [False] * 7
    assert not stop(history, measured=barren).stop
    # the same flat history, every generation actually measured, IS a stall
    assert stop(history, measured=[True] * 8).stop


def test_the_real_run_would_not_have_been_stopped():
    history = [1.115, 1.325, 1.375, 1.375, 1.375, 1.431, 1.681, 1.448,
               1.502, 1.504, 1.504, 1.504, 1.502, 1.502, 1.502, 1.515]
    measured = [True] * 11 + [False] * 4 + [True]
    assert not stop(history, measured=measured).stop


def test_a_genuine_plateau_is_still_caught():
    """The rule has to keep working, or a run burns its budget on nothing."""
    history = [1.50, 1.501, 1.502, 1.503, 1.504, 1.505, 1.506]
    d = stop(history, measured=[True] * 7)
    assert d.stop and "plateau" in d.reason
    assert "measured something" in d.reason, "say what was counted"


def test_real_progress_prevents_the_stop():
    history = [1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50]
    assert not stop(history, measured=[True] * 7).stop


# --- the escape hatch ----------------------------------------------------

def test_the_plateau_rule_can_be_turned_off_entirely():
    """Then the generation budget is the only limit."""
    flat = [1.5] * 30
    assert stop(flat, measured=[True] * 30).stop
    assert not stop(flat, measured=[True] * 30, window=0).stop
    assert not stop(flat, measured=[True] * 30, window=-1).stop


def test_a_short_history_never_stops():
    assert not stop([1.5, 1.5, 1.5], measured=[True] * 3).stop


def test_missing_measured_data_falls_back_to_the_old_reading():
    """Callers that do not know which generations graded anything still get
    a working rule rather than an exception."""
    assert stop([1.5] * 8).stop
    assert not stop([1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]).stop
