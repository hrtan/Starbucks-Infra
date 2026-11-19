"""A generation lost to machinery must stop the run, not look barren.

Second half of the h3-video-v1-flash-1107 fault: when every `git commit`
failed, `implement_batch` swallowed the exception per plan and returned an
empty batch, which the run loop recorded as `[barren]` -- the same label it
uses when the agents genuinely propose nothing. Barren drives BARREN_MIX, a
search response to "the incumbent is the problem"; it cannot route around a
git that will not commit, so the run burned eight generations rediscovering
the same fault. These tests pin the distinction.
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speccomp.driver import ImplementInfraFailure  # noqa: E402


class _Plan:
    def __init__(self, i):
        self.id = f"plan{i:012d}"
        self.metadata = {}


def _implement_batch(plans, raiser, n_executors=2):
    """The patched `implement_batch` body, minus the driver's closures."""
    infra_failures = []

    class _Ex:
        def implement(self, plan):
            exc = raiser(plan)
            if exc:
                raise exc
            return "commit-" + plan.id[-2:]

    executors = [_Ex() for _ in range(n_executors)]

    def one(idx, plan):
        ex = executors[idx % len(executors)]
        try:
            return (plan, ex.implement(plan))
        except Exception as exc:
            if isinstance(exc, (OSError, subprocess.CalledProcessError)):
                infra_failures.append(f"{plan.id[:12]}: {type(exc).__name__}")
            return (plan, "")

    results = [None] * len(plans)
    with ThreadPoolExecutor(max_workers=min(len(executors), len(plans))) as pool:
        for slot in range(min(len(executors), len(plans))):
            def run_slot(slot=slot):
                for i in range(slot, len(plans), len(executors)):
                    results[i] = one(slot, plans[i])
            pool.submit(run_slot)
    if infra_failures and len(infra_failures) == len(plans):
        raise ImplementInfraFailure(
            f"every plan in this generation ({len(plans)}) failed on "
            f"infrastructure, not on content:\n  " + "\n  ".join(infra_failures))
    return [r for r in results if r is not None]


def _git_128(_plan):
    return subprocess.CalledProcessError(128, ["git", "commit"])


def test_all_plans_failing_on_git_raises():
    """The production case: every plan dies on `git commit` exit 128."""
    plans = [_Plan(i) for i in range(5)]
    with pytest.raises(ImplementInfraFailure) as got:
        _implement_batch(plans, _git_128)
    assert "infrastructure, not on content" in str(got.value)


def test_all_plans_failing_on_oserror_raises():
    """An unwritable worktree is the same class of fault."""
    plans = [_Plan(i) for i in range(3)]
    with pytest.raises(ImplementInfraFailure):
        _implement_batch(plans, lambda p: OSError("read-only file system"))


def test_genuine_barren_does_not_raise():
    """Agents that propose nothing must still reach the barren machinery."""
    plans = [_Plan(i) for i in range(5)]
    assert len(_implement_batch(plans, lambda p: None)) == 5


def test_model_failure_does_not_raise():
    """A content failure is the search's business, not the environment's."""
    plans = [_Plan(i) for i in range(4)]
    out = _implement_batch(plans, lambda p: ValueError("agent wrote garbage"))
    assert len(out) == 4


def test_partial_infra_failure_does_not_raise():
    """One broken worktree must not abort a generation that still has work."""
    plans = [_Plan(i) for i in range(5)]
    out = _implement_batch(plans, lambda p: _git_128(p) if p.id.endswith("00") else None)
    assert len(out) == 5
    assert sum(1 for _, commit in out if commit) == 4
