"""A run must refuse to start when it cannot measure anything.

Regression test for the failure that cost h3-video-v1-flash-1107 fourteen
generations (~9 h of GPU). `grader.args.ref_tensors_dir` pointed at
/opt/h3ref/taskdata_tensors; a container restart emptied /opt; the tier-3
quality gate then found no gold tensors, compared nothing, and returned
`passed: False` for every candidate. The driver recorded each generation as
`[barren]` -- the same word it uses when the agents genuinely propose
nothing -- so the loop kept broodding against a grader that could not score.

The lesson is not "fix that path". It is that a broken measurement
environment must never be reported through the same channel as a negative
result, because then nobody can tell them apart.
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speccomp.driver import EPHEMERAL_ROOTS, preflight_inputs  # noqa: E402


def _config(args: dict):
    return types.SimpleNamespace(grader=types.SimpleNamespace(args=args))


def test_missing_graded_reference_is_fatal():
    """The production case: the directory is simply gone."""
    fatal = preflight_inputs(
        _config({"ref_tensors_dir": "/opt/h3ref/taskdata_tensors"}), log=lambda m: None)
    assert fatal, "a missing graded reference must stop the run"
    assert "does not exist" in fatal[0]
    # The message has to say what it costs, or it will be skimmed past again.
    assert "0.0" in fatal[0] and "barren" in fatal[0]


def test_present_but_ephemeral_warns_without_blocking(tmp_path):
    """Works today, gone after the next restart: say so, but do not block."""
    logged: list[str] = []
    for root in EPHEMERAL_ROOTS:
        if not Path(root).is_dir():
            continue
        fatal = preflight_inputs(_config({"ref_tensors_dir": root}), log=logged.append)
        assert not fatal, f"{root} exists, so it must not be fatal"
        assert logged and "WARNING" in logged[-1]
        return
    raise AssertionError("no ephemeral root available to test against")


def _durable_dir():
    """A real, non-empty directory on a volume that survives a restart."""
    for base in ("/mnt/workspace", "/mnt"):
        b = Path(base)
        if b.is_dir() and not str(b).startswith(EPHEMERAL_ROOTS) and any(b.iterdir()):
            return b
    return None


def test_durable_path_is_silent():
    """A reference on a surviving volume produces no noise at all.

    Deliberately not pytest's `tmp_path`: that lives under /tmp, which this
    check is supposed to flag. The repository's own directory is on the
    volume a run is meant to keep its references on.
    """
    # The path must be durable AND populated, and must not depend on where
    # this checkout lives: extracted into /tmp (restoring a backup, say) the
    # repo's own directory IS ephemeral, and an earlier version of this test
    # failed there while the code under test was behaving correctly.
    durable = _durable_dir()
    if durable is None:
        pytest.skip("no durable volume on this machine to test against")
    logged: list[str] = []
    fatal = preflight_inputs(_config({"ref_tensors_dir": str(durable)}), log=logged.append)
    assert not fatal, fatal
    assert not logged, logged


def test_task_declaring_no_graded_inputs_is_unaffected():
    """Most tasks declare none of these keys; they must be untouched."""
    logged: list[str] = []
    assert not preflight_inputs(_config({}), log=logged.append)
    assert not logged


def test_every_graded_key_is_checked(tmp_path):
    """Each key naming graded data gets the same treatment, not just the one
    that happened to break."""
    from speccomp.driver import GRADED_INPUT_KEYS

    for key in GRADED_INPUT_KEYS:
        fatal = preflight_inputs(
            _config({key: str(tmp_path / "definitely-absent")}), log=lambda m: None)
        assert fatal, f"{key} is graded data and must be checked"


def test_empty_reference_directory_is_fatal(tmp_path):
    """An empty directory grades exactly as badly as a missing one.

    This is the likelier state in practice: someone notices the path is gone,
    recreates it, and a check that only tested `exists()` would wave the run
    through to the same silent zeros.
    """
    empty = tmp_path / "taskdata_tensors"
    empty.mkdir()
    fatal = preflight_inputs(
        _config({"ref_tensors_dir": str(empty)}), log=lambda m: None)
    assert fatal, "an empty reference directory must stop the run"
    assert "empty" in fatal[0]


def test_populated_reference_directory_passes(tmp_path):
    """The positive control: references present means the run may start."""
    refs = tmp_path / "taskdata_tensors"
    (refs / "t2va|448x256|d4.0|s50__0").mkdir(parents=True)
    (refs / "floors.json").write_text("{}")
    fatal = preflight_inputs(_config({"ref_tensors_dir": str(refs)}), log=lambda m: None)
    assert not fatal, fatal


def test_ephemeral_cache_warns_but_never_blocks():
    """A cache on /tmp is a cost, not a correctness problem.

    `ref_cache_path` held the stock timings every candidate is scored
    against. On /tmp it vanished with each restart, so every grade paid a
    second engine load and 43 extra requests to rebuild it -- and took twice
    the exposure to the engine's known transient wedge. Worth a warning;
    never worth refusing to start, because the data is regenerable.
    """
    from speccomp.driver import CACHE_PATH_KEYS

    for key in CACHE_PATH_KEYS:
        logged: list[str] = []
        fatal = preflight_inputs(
            _config({key: "/tmp/some_cache.json"}), log=logged.append)
        assert not fatal, f"{key} is a cache and must never be fatal"
        assert logged and "WARNING" in logged[-1], logged


def test_durable_cache_is_silent():
    d = _durable_dir()
    if d is None:
        pytest.skip("no durable volume on this machine to test against")
    durable = str(d / "cache.json")
    logged: list[str] = []
    assert not preflight_inputs(_config({"ref_cache_path": durable}), log=logged.append)
    assert not logged, logged
