"""A recipe's wording is a proposal; its ratio belongs to what shipped.

The library distils the HYPOTHESIS an agent wrote and attaches the score of
the candidate that carried it, with nothing checking that the two describe
the same change. Measured on the live CPU library: ten recipes describe
multi-threaded worker pools, each with a measured ratio, and all 47 scored
candidates in that run were single-threaded. A later run reading that file
is told a four-worker pool is "proven on this target".

These tests pin the check that keeps the two apart.
"""

from __future__ import annotations

import subprocess

import pytest

from speccomp.recipes import (
    CONTRACT_RELEVANT,
    Observation,
    Recipe,
    claimed_markers,
    delivered_markers,
)


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "t@t")
    git(r, "config", "user.name", "t")
    (r / "engine.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "base")
    return r


def head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                          capture_output=True, text=True).stdout.strip()


# --- prose vs code: the same mechanism, two vocabularies -------------------

def test_prose_claims_threads_without_naming_an_api():
    """The first version of this check used the code patterns on prose and
    found nothing: a plan saying "a persistent spin-barrier worker pool
    pinned to the four cgroup CPUs" contains no `pthread_create`."""
    text = "Replace the per-op thread pool with a persistent spin-barrier worker pool"
    assert "threads" in claimed_markers(text)


def test_prose_claims_reduced_precision():
    assert "reduced_precision" in claimed_markers(
        "Keep every projection weight resident in bfloat16 and widen inside the microkernel")


def test_only_contract_relevant_markers_are_warned_about():
    """A plan that says "arena" and ships a plain contiguous tensor has not
    misled anyone about what the contract allows."""
    text = "Place the weights in one contiguous huge-page-backed arena"
    assert "prefetch" in claimed_markers(text)
    assert claimed_markers(text, only_contract=True) == []
    assert set(CONTRACT_RELEVANT) == {"threads", "reduced_precision"}


# --- delivered markers come from the diff, not the plan --------------------

def test_delivered_sees_threads_actually_added(repo):
    base = head(repo)
    (repo / "pool.c").write_text("#include <pthread.h>\nvoid f(){pthread_create(0,0,0,0);}\n",
                                 encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "pool")
    assert "threads" in delivered_markers(repo, base, head(repo))


def test_delivered_is_empty_when_nothing_of_the_kind_shipped(repo):
    base = head(repo)
    (repo / "engine.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "tweak")
    assert delivered_markers(repo, base, head(repo)) == []


def test_delivered_reads_added_lines_only(repo):
    """A mechanism being REMOVED is not a mechanism being used."""
    (repo / "pool.c").write_text("#include <pthread.h>\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "add pool")
    base = head(repo)
    (repo / "pool.c").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "drop pool")
    assert "threads" not in delivered_markers(repo, base, head(repo))


def test_unreadable_repo_reports_nothing_rather_than_none_found():
    """`None` later distinguishes "could not look" from "looked and found
    nothing" — the pattern this whole module exists to enforce."""
    assert delivered_markers(None, "a", "b") == []
    assert delivered_markers("/nonexistent", "a", "b") == []


# --- the recipe surfaces the gap -------------------------------------------

def mkrecipe(title, mechanism, delivered):
    return Recipe(
        recipe_id="x", title=title, signature="s", mechanism=mechanism,
        target_bottleneck="b",
        observations=[Observation(target="t", run="r", case_id="c", ratio=1.4,
                                  score=1.4, delivered=delivered)],
    )


def test_a_thread_plan_shipped_without_threads_is_flagged():
    r = mkrecipe("parallelise the GEMM across the four cgroup CPUs",
                 "a worker pool splits every matmul", delivered=["compiled_kernel"])
    assert r.unconfirmed == ["threads"]


def test_a_thread_plan_that_did_ship_threads_is_not_flagged():
    r = mkrecipe("parallelise the GEMM across the four cgroup CPUs",
                 "a worker pool splits every matmul", delivered=["threads"])
    assert r.unconfirmed == []


def test_nothing_is_claimed_when_the_diff_was_never_read():
    """An observation recorded before this check existed has
    `delivered=None`, and must not be reported as contradicting anything."""
    r = mkrecipe("parallelise across four CPUs", "a worker pool", delivered=None)
    assert r.unconfirmed == []


def test_render_warns_in_the_text_an_agent_reads():
    r = mkrecipe("parallelise across the four cgroup CPUs",
                 "a worker pool splits every matmul", delivered=["compiled_kernel"])
    from speccomp.recipes import RecipeLibrary
    lib = RecipeLibrary("/nonexistent/lib.json")
    lib.recipes = {"x": r}
    out = lib.render({}, "t")
    assert "CAUTION" in out and "threads" in out
    assert "proposed mechanism" in out


# --- a floor the engine has already beaten is not a floor ------------------

def test_a_fraction_above_one_does_not_stop_the_search():
    """Tier 2 reached 354% of its analytical floor in two generations and
    stopped a 20-generation run at generation 1. The floor counts bytes at
    float32 while the engine streams bfloat16; past 1.0 the floor has
    disqualified itself and cannot be the thing that ends the search."""
    from speccomp.roofline import RooflineReport, ScenarioFloor, should_stop
    floors = {"s": ScenarioFloor(name="s", prefill_s=1.0, decode_step_s=0.0,
                                 total_s=1.0, bound="memory")}
    over = RooflineReport(floors=floors, measured_s={"s": 0.28})   # 354% of floor
    assert over.min_fraction() > 1.0
    assert should_stop(over, [1.0, 2.7], roofline_fraction=1.5,
                       plateau_generations=6, min_gain=0.01).stop is False


def test_a_real_floor_still_stops_the_search():
    from speccomp.roofline import RooflineReport, ScenarioFloor, should_stop
    floors = {"s": ScenarioFloor(name="s", prefill_s=1.0, decode_step_s=0.0,
                                 total_s=1.0, bound="memory")}
    near = RooflineReport(floors=floors, measured_s={"s": 1.15})   # 87% of floor
    d = should_stop(near, [1.0, 1.1], roofline_fraction=0.8,
                    plateau_generations=6, min_gain=0.01)
    assert d.stop is True and "roofline floor" in d.reason
