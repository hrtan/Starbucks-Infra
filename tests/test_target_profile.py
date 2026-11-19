"""What the compiler says about a machine it did not measure, or measured wrong.

The probe is an input to the search, not a banner: its bandwidth and GEMM rate
set the roofline floor, its launch cost sets the small-kernel threshold, its
`kind` decides which mechanisms the agents are told about, and its fraction of
the floor decides when the run stops. So a number measured on something other
than what it names, or a sentence asserting a measurement nobody took, is a
correctness bug in the search.

Each test here pins one claim the system used to make and could not support,
all of them found on the CPU host this run executes on:

- the CPU bandwidth probe read an untouched ``torch.empty`` buffer, i.e. the
  kernel's shared read-only zero page, and reported 128 GB/s where the same
  loop over faulted-in memory gives 28 (stride-16 21.3 against 1.4, gather 3.0
  against 0.4);
- the CPU GEMM ran at m=1024, three matrices of 12 MB inside this host's 114
  MB L3, so the "dense GEMM" rate was a cache rate: 1443 GFLOP/s at 16 threads
  against 319 at m=4096, which does not fit;
- ``kind`` was set only in the CPU branch, so a disabled, failed or timed-out
  probe inherited the "cuda" default and passed every CUDA gate;
- one timed-out probe was cached forever as an all-None profile;
- the CPU block claimed single-thread figures from a probe nobody had pinned;
- "no floor" rendered as a blank, as "0.0%", and as a ValueError in the
  report reader;
- every CPU host in the world shared the recipe key "cpu".
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from speccomp import driver, kernels as kern, selfcheck
from speccomp.context import CompilerContext
from speccomp.executor import cuda_sync_hint
from speccomp.roofline import RooflineReport, launch_diagnosis
from speccomp.spec import ModelFacts, ScenarioFacts, SpecializationSpec
from speccomp.target import _PROBE, PROBE_VERSION, TargetProfile

ROOT = Path(__file__).resolve().parents[1]


def _analyze_run():
    """``analyze_run.py`` is a top-level script, so load it by path."""
    spec = importlib.util.spec_from_file_location("analyze_run", ROOT / "analyze_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cpu_target(**kw) -> TargetProfile:
    """This host, as the fixed probe measures it (one thread)."""
    base = dict(kind="cpu", device="cpu", cpu_model="Neoverse-V2", cpu_quota=4.0,
                probe_threads=1, hbm_gbps=28.0, gemv_gbps=11.1, bw_strided16_gbps=1.4,
                bw_gather_gbps=0.4, fp32_tflops=0.0979, launch_us=1.74, graph_launch_us=None,
                torch="2.9.1")
    return TargetProfile(**{**base, **kw})


def _cuda_target(**kw) -> TargetProfile:
    base = dict(kind="cuda", device="NVIDIA GB200", sm_count=152, compute_capability="10.0",
                hbm_gbps=5000.0, gemv_gbps=4000.0, fp32_tflops=60.0, launch_us=10.0,
                graph_launch_us=1.0, cpu_model="Neoverse-V2", torch="2.9.1")
    return TargetProfile(**{**base, **kw})


def _spec() -> SpecializationSpec:
    model = ModelFacts(architecture="Qwen2ForCausalLM", num_layers=24, hidden_size=896,
                       intermediate_size=4864, num_heads=14, num_kv_heads=2, head_dim=64,
                       vocab_size=151936, tie_word_embeddings=True,
                       total_params=494_032_768, embedding_params=136_134_656)
    return SpecializationSpec(
        model=model,
        scenarios=[ScenarioFacts("b1", 1, (64, 384), 16)],
        offspec=[],
        static_facts={"model": "Qwen2.5-0.5B", "engine": "ref", "dtype": "float32"},
    )


# --- the probe measures what it says it measures -------------------------------------


def _cpu_branch() -> str:
    """The half of the probe script that runs when there is no accelerator."""
    marker = 'out["kind"] = "cpu"'
    assert marker in _PROBE
    return _PROBE.split(marker, 1)[1]


def test_cpu_bandwidth_probe_does_not_measure_the_kernel_zero_page():
    """The probe is a program shipped as text, so the text is the instrument.

    Its output cannot catch this one: a copy that reads the zero page returns
    a plausible-looking 128 GB/s, and nothing downstream can tell that from a
    fast memory system. Only the allocation says which of the two it is.
    """
    cpu = _cpu_branch()
    assert "a = torch.randn(n, dtype=torch.float32)" in cpu
    # `torch.empty(n, ...)` is untouched anonymous memory: every read of it is
    # served by one shared 4 KiB page, so the 256 MB working set is fiction.
    assert "torch.empty(n" not in cpu


def test_cpu_gemm_is_measured_outside_the_cache():
    """12 MB of matrices sit in L3 here; the rate that comes back is L3's."""
    m = int(re.search(r"^\s*m = (\d+)", _cpu_branch(), re.M).group(1))
    # Three m x m float32 matrices must not fit in the largest cache this
    # probe is likely to meet (114 MB of L3 on this host).
    assert 3 * m * m * 4 > 114 * 2**20


def test_probe_sets_kind_in_both_branches():
    """An unmeasured profile must not be able to claim it is a CUDA device."""
    assert 'out["kind"] = "cuda"' in _PROBE
    assert 'out["kind"] = "cpu"' in _PROBE
    assert TargetProfile().kind == "unknown"


def test_a_cached_profile_without_a_kind_is_read_from_what_it_measured():
    """Profiles cached before `kind` carried a value exist on disk with
    ``"kind": null`` (examples/vllm_spec has a GB200 one). Reading those as
    "not CUDA" would discard a complete measurement of a real accelerator."""
    gb200 = TargetProfile.from_dict({"device": "NVIDIA GB200", "kind": None, "sm_count": 152,
                                     "compute_capability": "10.0", "hbm_gbps": 6700.7})
    assert gb200.kind == "cuda" and "NVIDIA GB200" in gb200.render()

    host = TargetProfile.from_dict({"device": "cpu", "probe_threads": 1, "hbm_gbps": 28.0})
    assert host.kind == "cpu"

    assert TargetProfile.from_dict({"probe_error": "boom"}).kind == "unknown"


# --- a profile nobody measured --------------------------------------------------------


def test_unmeasured_profile_fails_every_cuda_gate():
    """`kind` defaulted to "cuda", which is how a CPU-only run was told to
    call torch.cuda.synchronize() and to aim at CUDA graphs."""
    unknown = TargetProfile()
    assert cuda_sync_hint(unknown) == ""
    assert cuda_sync_hint(_cpu_target()) == ""
    assert "torch.cuda.synchronize()" in cuda_sync_hint(_cuda_target())

    rules = CompilerContext(spec=_spec(), target=unknown).hypothesis_rules()
    assert "CUDA-graph" not in rules
    assert "CUDA-graph" in CompilerContext(spec=_spec(), target=_cuda_target()).hypothesis_rules()


def test_unmeasured_profile_does_not_render_a_device_block():
    """Rendering the CUDA block with every field None reads as a device with
    no features, not as the absence of a measurement."""
    text = TargetProfile(probe_error="probe did not finish within 300s").render()
    assert "not measured" in text and "no roofline" in text
    for gpu_only in ("TMA/bulk-async", "tensor cores", "CUDA graph"):
        assert gpu_only not in text
    assert "probe did not finish within 300s" in text


# --- a failed probe is not a description of the machine --------------------------------


def test_a_failed_probe_is_never_cached(tmp_path, monkeypatch):
    """One transient timeout used to make the machine permanently unmeasured."""
    path = tmp_path / "target_profile.json"
    monkeypatch.setattr(TargetProfile, "probe",
                        classmethod(lambda cls, **kw: cls(probe_error="timed out")))
    failed = TargetProfile.load_or_probe(path)
    assert failed.probe_error == "timed out"
    assert not path.exists()            # nothing to load next run, so it re-probes

    monkeypatch.setattr(TargetProfile, "probe", classmethod(
        lambda cls, **kw: cls(kind="cpu", hbm_gbps=28.0, probe_version=PROBE_VERSION)))
    good = TargetProfile.load_or_probe(path)
    assert good.hbm_gbps == 28.0 and path.exists()
    # and the saved one is what a later run loads, without probing again
    monkeypatch.setattr(TargetProfile, "probe",
                        classmethod(lambda cls, **kw: pytest.fail("should not re-probe")))
    assert TargetProfile.load_or_probe(path).hbm_gbps == 28.0


def test_a_profile_from_an_older_probe_is_re_measured(tmp_path, monkeypatch):
    """Otherwise the zero-page bandwidth lives on in every run directory that
    already has a cache: the fix to the probe reaches nothing that was
    measured before it."""
    path = tmp_path / "target_profile.json"
    stale = _cpu_target(hbm_gbps=128.5)          # v1: the zero-page number
    stale.probe_version = 1
    stale.save(path)

    monkeypatch.setattr(TargetProfile, "probe", classmethod(
        lambda cls, **kw: _cpu_target(hbm_gbps=28.0, probe_version=PROBE_VERSION)))
    fresh = TargetProfile.load_or_probe(path)
    assert fresh.hbm_gbps == 28.0
    # and the re-measured one is cached, so the next run does not probe again
    reread = TargetProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert reread.hbm_gbps == 28.0 and reread.probe_version == PROBE_VERSION
    monkeypatch.setattr(TargetProfile, "probe",
                        classmethod(lambda cls, **kw: pytest.fail("should not re-probe")))
    assert TargetProfile.load_or_probe(path).hbm_gbps == 28.0


def test_a_timeout_keeps_the_result_the_probe_already_printed(monkeypatch):
    """The kill can land after the print — torch tearing its thread pools down
    is enough — and the line on stdout is a complete measurement."""
    line = '<<<TARGET>>>{"kind": "cpu", "hbm_gbps": 28.0, "probe_threads": 1}\n'

    def _timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="probe", timeout=300, output="noise\n" + line)

    monkeypatch.setattr(subprocess, "run", _timeout)
    prof = TargetProfile.probe(timeout=300)
    assert prof.kind == "cpu" and prof.hbm_gbps == 28.0 and prof.probe_error is None


def test_a_timeout_with_nothing_printed_reports_the_timeout(monkeypatch):
    def _timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="probe", timeout=7, output="half a li")

    monkeypatch.setattr(subprocess, "run", _timeout)
    prof = TargetProfile.probe(timeout=7)
    assert prof.probe_error and "7s" in prof.probe_error
    assert prof.kind == "unknown" and prof.hbm_gbps is None


# --- the thread count is measured, not asserted ----------------------------------------


def test_probe_pins_the_thread_count_it_is_given(monkeypatch):
    seen = {}

    class _Done:
        stdout = '<<<TARGET>>>{"kind": "cpu"}'
        stderr = ""

    def _run(cmd, **kw):
        seen.update(kw.get("env") or {})
        return _Done()

    monkeypatch.delenv("SPEC_THREADS", raising=False)
    monkeypatch.setattr(subprocess, "run", _run)
    TargetProfile.probe(threads=3)
    # SPEC_THREADS is what the probe reads; the OpenMP knobs stop the pools
    # being built at the inherited size before torch.set_num_threads() runs.
    assert seen["SPEC_THREADS"] == "3" and seen["OMP_NUM_THREADS"] == "3"

    seen.clear()
    TargetProfile.probe()
    assert "SPEC_THREADS" not in seen
    assert seen.get("OMP_NUM_THREADS") == os.environ.get("OMP_NUM_THREADS")


def test_cpu_block_reports_the_thread_count_it_actually_ran_at():
    """It used to assert single-thread figures unconditionally, while the
    probe inherited torch's default of one thread per core (144 here)."""
    pinned = _cpu_target(probe_threads=1).render()
    assert "single-thread figures" in pinned and "1 thread used" in pinned

    many = _cpu_target(probe_threads=144).render()
    assert "single-thread" not in many
    assert "144-thread figures" in many and "144 threads used" in many

    unknown = _cpu_target(probe_threads=None).render()
    assert "single-thread figures" not in unknown
    assert "thread count not recorded" in unknown and "was not recorded" in unknown


# --- one key per machine, not one key per world ----------------------------------------


def test_two_cpu_hosts_are_two_targets():
    """`device` is the literal "cpu" on every machine with no accelerator, so
    a recipe measured on somebody else's host rendered as proven on this one."""
    here = CompilerContext(spec=_spec(), target=_cpu_target())
    elsewhere = CompilerContext(spec=_spec(), target=_cpu_target(cpu_model="EPYC 9654"))
    assert "Neoverse-V2" in here.target_key
    assert here.target_key != elsewhere.target_key
    assert _cpu_target().fingerprint() != _cpu_target(cpu_model="EPYC 9654").fingerprint()
    # The gate's vocabulary is unchanged: hypotheses write `device: cpu`.
    assert _cpu_target().fingerprint()["device"] == "cpu"
    # A measured accelerator still keys on the accelerator.
    assert "NVIDIA GB200" in CompilerContext(spec=_spec(), target=_cuda_target()).target_key
    # Nothing measured: the host is all the identity there is, and it is used.
    assert "Neoverse-V2" in TargetProfile(cpu_model="Neoverse-V2").device_key


# --- what the renderers say when there is no floor and no graph ------------------------


def test_launch_diagnosis_quotes_a_graph_only_where_one_was_measured():
    """`graph_launch_us or launch_us` reprinted the eager number under the
    label "if replayed from a CUDA graph" — on CPU, for a mechanism the host
    does not have, promising a saving of exactly zero."""
    meta = {"objectives": {"launches_per_token": 100, "device_busy_frac": 0.5}}

    cpu = launch_diagnosis(_cpu_target(), meta)
    assert "0.17 ms/token" in cpu           # 100 launches x 1.74 us
    assert "graph" not in cpu.lower()

    cuda = launch_diagnosis(_cuda_target(), meta)
    assert "1.00 ms/token" in cuda and "0.10 ms if replayed from a CUDA graph" in cuda

    assert "graph" not in launch_diagnosis(_cuda_target(graph_launch_us=None), meta).lower()


def test_no_floor_is_rendered_as_a_reason_not_as_a_blank():
    """The reason is carried, not guessed at render time.

    This used to assert the one hardcoded sentence the renderer could produce
    -- "this machine's bandwidth and GEMM rate were not measured" -- which is
    only one of the ways a floor goes missing, and the renderer stated it
    unconditionally. A live run printed it directly under a probe report
    showing 6694.9 GB/s. A blank is bad; a confident wrong diagnosis is worse,
    so the cause now comes from the caller that checked it.
    """
    bare = RooflineReport(floors={}, measured_s={}).render()
    assert bare.strip() and "no floor" in bare

    given = RooflineReport(floors={}, measured_s={},
                           no_floor_reason="the task declares no `model_dir`").render()
    assert "no `model_dir`" in given
    assert "not measured" not in given

    # the unprobed machine still gets the message it always got
    text = CompilerContext(spec=_spec(), target=TargetProfile()).render()
    assert "ROOFLINE (unavailable on this run)" in text
    assert "no floor" in text and "not measured" in text


def test_no_floor_is_n_a_in_the_status_line_and_empty_in_the_csv():
    """"0.0%" reads as an engine catastrophically far from its floor, which is
    the opposite of "nobody measured the machine"; and `if frac` also wrote
    the blank for a legitimate fraction of 0.0."""
    assert driver.roofline_cells(None) == ("", "n/a")
    assert driver.roofline_cells(0.0) == (0.0, "0.0%")
    assert driver.roofline_cells(0.4237) == (0.4237, "42.4%")


def test_the_report_reader_survives_a_run_with_no_floor():
    """``float("")`` over the column raised ValueError and took the whole
    report with it — on exactly the runs whose curve most needed reading."""
    pct = _analyze_run()._percent
    assert pct("") == "n/a" and pct(None) == "n/a" and pct("none") == "n/a"
    assert pct("0.0") == "0.0%" and pct("0.8312") == "83.1%"


# --- the small-kernel threshold, and the units it is reported in ------------------------


def test_small_kernel_threshold_falls_back_to_the_measured_dispatch_cost():
    """On CPU the threshold was always the 2.0 literal while a measured
    dispatch cost sat unused in the same profile, so no op was ever small and
    the small-kernel tax read ~0 on the host where dispatch dominates."""
    assert selfcheck.small_kernel_threshold(_cuda_target()) == pytest.approx(2.0)
    assert selfcheck.small_kernel_threshold(_cpu_target()) == pytest.approx(3.48)
    assert selfcheck.small_kernel_threshold(TargetProfile()) == pytest.approx(2.0)

    # The consequence: a 2.5 us aten op is small on this host and was not.
    meta = {"diagnostics": {"two_point": {
        "per_kernel": [{"name": "aten::add_", "us_per_step": 250.0,
                        "calls_per_step": 100.0, "us_per_call": 2.5}],
        "per_step": {"device_s": 0.001, "launches": 100}}}}
    bd = kern.build(meta)
    bd.small_us = selfcheck.small_kernel_threshold(_cpu_target())
    assert bd.small_tax_us == pytest.approx(250.0)
    bd.small_us = 2.0
    assert bd.small_tax_us == 0.0


def test_device_constants_check_names_the_constant_it_used():
    cpu = selfcheck.run(_spec(), _cpu_target(), {})[0]
    assert cpu.ok and "dispatch cost" in cpu.detail and "1.740" in cpu.detail

    cuda = selfcheck.run(_spec(), _cuda_target(), {})[0]
    assert cuda.ok and "graph-replay" in cuda.detail

    nothing = selfcheck.run(_spec(), TargetProfile(), {})[0]
    assert not nothing.ok and "literal" in nothing.detail


def test_bandwidth_table_picks_the_unit_from_the_magnitude():
    """A CPU ceiling of 11 GB/s printed as "0.01 TB/s", and every kernel under
    it as "0.00 TB/s", so the table reported zero bandwidth for everything."""
    rows = [{"name": "linear_forward", "us_per_step": 1000.0,
             "calls_per_step": 24.0, "us_per_call": 41.7}]
    bd = kern.build({"diagnostics": {"two_point": {"per_kernel": rows,
                                                   "per_step": {"device_s": 0.001}}}})
    cpu = kern.bandwidth_table(bd, {"linear": 10e6}, 11.1)
    assert "10.0 GB/s" in cpu and "11.1 GB/s" in cpu and "TB/s" not in cpu

    device = kern.bandwidth_table(bd, {"linear": 2e9}, 4000.0)
    assert "2.00 TB/s" in device and "4.00 TB/s" in device
