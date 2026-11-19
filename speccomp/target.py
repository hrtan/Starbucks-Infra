"""TargetProfile: what the compiler compiles *to*.

A specialising compiler needs a machine description. Here it is measured, not
looked up: a one-off probe (in a subprocess, so the driver never initialises
CUDA itself) records the device, its achievable memory bandwidth and float32
GEMM rate, the per-kernel launch cost the host can sustain, the CPU budget the
cgroup actually grants, and the software stack versions. The profile feeds the
roofline (``speccomp.roofline``), the agents' prompts, and the hardware
fingerprint the applicability gate checks hypothesis preconditions against.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

_PROBE = r"""
import json, os, time
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda_runtime"] = torch.version.cuda
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        p = torch.cuda.get_device_properties(0)
        # Set in both branches, never left to the dataclass default: a profile
        # whose probe failed or never ran must not claim to describe a CUDA
        # device, because three gates (the dossier, the synchronize() hint,
        # the CUDA-graph layer hint) read this field and nothing else.
        out["kind"] = "cuda"
        out["device"] = p.name
        out["sm_count"] = p.multi_processor_count
        out["device_memory_gb"] = round(p.total_memory / 2**30, 1)
        out["compute_capability"] = f"{p.major}.{p.minor}"
        # Achievable HBM bandwidth: device-to-device copy (read + write).
        n = 256 * 2**20  # 1 GiB of float32
        a = torch.empty(n, dtype=torch.float32, device="cuda"); b = torch.empty_like(a)
        for _ in range(3): b.copy_(a)
        torch.cuda.synchronize(); t = time.perf_counter(); iters = 20
        for _ in range(iters): b.copy_(a)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / iters
        out["hbm_gbps"] = round(2 * n * 4 / dt / 1e9, 1)

        def bw(fn, nbytes, iters=20):
            for _ in range(3): fn()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.cuda.synchronize()
            return round(nbytes / ((time.perf_counter() - t0) / iters) / 1e9, 1)

        # Strided read: one float every 16 (a full cache line wasted per element).
        # The ratio to the linear number is how much a bad layout costs.
        out["bw_strided16_gbps"] = bw(lambda: a[::16].sum(), n // 16 * 4)
        # Gathered read: random row indices, the access pattern a block table
        # (paged KV) or an embedding lookup produces.
        idx = torch.randint(0, n, (n // 16,), device="cuda")
        out["bw_gather_gbps"] = bw(lambda: a.index_select(0, idx), n // 16 * 4)
        del a, b, idx
        torch.cuda.empty_cache()

        # Decode-shaped GEMV: stream a weight matrix once against one vector.
        # This -- not the copy number -- is the real ceiling for memory-bound
        # decode, because no GEMV kernel reaches copy bandwidth.
        gn = 8192
        w = torch.randn(gn, gn, device="cuda"); v = torch.randn(gn, device="cuda")
        out["gemv_gbps"] = bw(lambda: w @ v, gn * gn * 4)
        del w, v
        torch.cuda.empty_cache()

        # float32 GEMM rate with TF32 off (the lossless regime: CUDA cores only,
        # because Blackwell tensor cores have no IEEE-fp32 MMA).
        m = 4096
        x = torch.randn(m, m, device="cuda"); y = torch.randn(m, m, device="cuda")
        for _ in range(3): x @ y
        torch.cuda.synchronize(); t = time.perf_counter(); iters = 10
        for _ in range(iters): x @ y
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / iters
        out["fp32_tflops"] = round(2 * m ** 3 / dt / 1e12, 1)
        del x, y

        # What the tensor cores would give, per dtype. Every one of these needs
        # an equivalence contract looser than bit-exact fp32, so they are
        # reported as the price of the lossless contract, not as a free option.
        tc = {}
        for name, dtype, tf32 in (("bf16", torch.bfloat16, False),
                                  ("fp16", torch.float16, False),
                                  ("tf32", torch.float32, True)):
            try:
                torch.backends.cuda.matmul.allow_tf32 = tf32
                xa = torch.randn(m, m, device="cuda", dtype=dtype)
                ya = torch.randn(m, m, device="cuda", dtype=dtype)
                for _ in range(3): xa @ ya
                torch.cuda.synchronize(); t = time.perf_counter()
                for _ in range(10): xa @ ya
                torch.cuda.synchronize()
                tc[name] = round(2 * m ** 3 / ((time.perf_counter() - t) / 10) / 1e12, 1)
                del xa, ya
            except Exception:
                continue
        torch.backends.cuda.matmul.allow_tf32 = False
        out["tensor_core_tflops"] = tc
        torch.cuda.empty_cache()

        # Capacities and features the agent needs to reason about layout.
        out["l2_cache_mb"] = round(getattr(p, "L2_cache_size", 0) / 2**20, 1) or None
        out["shared_mem_per_sm_kb"] = round(
            getattr(p, "shared_memory_per_multiprocessor", 0) / 1024, 1) or None
        out["max_threads_per_sm"] = getattr(p, "max_threads_per_multi_processor", None)
        out["tma_capable"] = p.major >= 9          # TMA / bulk async copy
        out["cluster_capable"] = p.major >= 9      # thread-block clusters, DSMEM
        # Host-side launch cost: many tiny kernels back to back.
        s = torch.zeros(16, device="cuda")
        for _ in range(100): s.add_(1)
        torch.cuda.synchronize(); t = time.perf_counter(); iters = 2000
        for _ in range(iters): s.add_(1)
        torch.cuda.synchronize()
        out["launch_us"] = round((time.perf_counter() - t) / iters * 1e6, 2)
        # The same launches replayed from a CUDA graph: the floor graphs buy.
        try:
            g = torch.cuda.CUDAGraph(); st = torch.cuda.Stream()
            with torch.cuda.stream(st):
                for _ in range(3): s.add_(1)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                for _ in range(200): s.add_(1)
            g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(10): g.replay()
            torch.cuda.synchronize()
            out["graph_launch_us"] = round((time.perf_counter() - t) / 2000 * 1e6, 2)
        except Exception as exc:
            out["graph_launch_us"] = None
    else:
        # No accelerator. Measure the host with the same questions, rather
        # than leaving the numbers None for the roofline to fill in with a
        # default -- a floor computed against an imaginary device is worse
        # than no floor, because it looks like a measurement.
        #
        # Pinned to the thread count the caller asks for -- the driver passes
        # the grader's own `threads` -- because a bandwidth measured with four
        # threads is not the ceiling a single-threaded decode step can reach.
        # With SPEC_THREADS unset nobody asked, and the count is whatever
        # torch defaults to (one per core: 144 on this host); that is why
        # `probe_threads` is recorded and rendered beside every figure, rather
        # than the renderer asserting a thread count of its own.
        threads = max(1, int(os.environ.get("SPEC_THREADS", torch.get_num_threads())))
        torch.set_num_threads(threads)
        out["kind"] = "cpu"
        out["probe_threads"] = threads
        out["device"] = "cpu"
        out["tma_capable"] = False
        out["cluster_capable"] = False
        out["graph_launch_us"] = None

        def bw(fn, nbytes, iters=10):
            for _ in range(3): fn()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            return round(nbytes / ((time.perf_counter() - t0) / iters) / 1e9, 1)

        n = 64 * 2**20  # 256 MB of float32, past any cache here
        # randn, not empty: `torch.empty` hands back anonymous memory Linux
        # has not faulted in, so every read of it is served by the one shared
        # read-only zero page and the working set is 4 KiB, not 256 MB. The
        # three numbers below were therefore a cache measurement wearing a
        # DRAM label. Measured here at one thread, untouched vs faulted in:
        # copy 128.2 -> 28.1 GB/s, stride-16 21.3 -> 1.4, gather 3.0 -> 0.4.
        # `b` needs no such treatment -- the copy's own warm-up writes it, and
        # a write faults its page in whatever the buffer started as.
        a = torch.randn(n, dtype=torch.float32); b = torch.empty_like(a)
        out["hbm_gbps"] = bw(lambda: b.copy_(a), 2 * n * 4)
        out["bw_strided16_gbps"] = bw(lambda: a[::16].sum(), n // 16 * 4)
        idx = torch.randint(0, n, (n // 16,))
        out["bw_gather_gbps"] = bw(lambda: a.index_select(0, idx), n // 16 * 4)
        del a, b, idx

        # Decode-shaped GEMV: stream a weight matrix once against one vector.
        # This, not the copy number, is the ceiling a memory-bound decode step
        # can reach.
        gn = 4096
        w = torch.randn(gn, gn); v = torch.randn(gn)
        out["gemv_gbps"] = bw(lambda: w @ v, gn * gn * 4, iters=20)
        del w, v

        # 4096, like the CUDA branch, and for the same reason: at m=1024 the
        # three matrices are 12 MB and live inside this host's 114 MB L3, so
        # the figure is a cache rate rather than a GEMM rate. Measured here at
        # 16 threads: 1443 GFLOP/s at m=1024 against 319 at m=4096, whose 192
        # MB does not fit. (At one thread the two agree to within 1% -- 96.3
        # vs 97.5 -- because a single core is compute-bound either way; the
        # size matters as soon as the probe is given more than a few threads.)
        # Five timed iterations, not ten: one 4096 GEMM costs ~1.4 s at one
        # thread, and the probe has a 300 s budget for everything.
        m = 4096
        x = torch.randn(m, m); y = torch.randn(m, m)
        for _ in range(3): x @ y
        t = time.perf_counter(); iters = 5
        for _ in range(iters): x @ y
        dt = (time.perf_counter() - t) / iters
        out["fp32_tflops"] = round(2 * m ** 3 / dt / 1e12, 4)
        del x, y

        # What the narrower types are worth ON THIS HOST, measured the same
        # way as fp32. Mirrors the CUDA branch's tensor-core sweep and
        # carries the same caveat: each needs an equivalence contract that
        # permits it, and which one applies is the contract block's sentence
        # to speak, not this one's.
        #
        # Smaller m than the fp32 figure and one timed pass each: the first
        # version used m=4096 with warm-ups and took the whole probe past
        # its 300 s budget, because fp16 has no accelerated path here and
        # fell back to something very slow. fp16 is dropped for that reason
        # -- this ISA advertises bf16 and i8mm, not fp16 -- and each
        # remaining type is wrapped so a pathological kernel cannot hang the
        # probe. These are cache-resident at this size, so read them as a
        # ratio between types, not as an absolute ceiling.
        mn, narrow = 2048, {}
        try:
            xb = torch.randn(mn, mn, dtype=torch.bfloat16)
            yb = torch.randn(mn, mn, dtype=torch.bfloat16)
            xb @ yb
            t = time.perf_counter(); xb @ yb
            narrow["bf16"] = round(2 * mn ** 3 / (time.perf_counter() - t) / 1e12, 4)
            del xb, yb
        except Exception:
            pass
        try:
            xi = torch.randint(-8, 8, (mn, mn), dtype=torch.int8)
            yi = torch.randint(-8, 8, (mn, mn), dtype=torch.int8)
            torch._int_mm(xi, yi)
            t = time.perf_counter(); torch._int_mm(xi, yi)
            narrow["int8"] = round(2 * mn ** 3 / (time.perf_counter() - t) / 1e12, 4)
            del xi, yi
        except Exception:
            pass
        out["narrow_tflops"] = narrow
        out["narrow_gemm_m"] = mn
        try:
            with open("/proc/cpuinfo") as _f:
                _flags = _f.read()
            out["isa_narrow"] = sorted(f for f in ("bf16", "i8mm", "svebf16", "svei8mm")
                                       if f in _flags)
        except OSError:
            out["isa_narrow"] = []

        # Per-op dispatch cost: the CPU analogue of kernel launch overhead,
        # and on a small model at batch 1 it is a large share of a step.
        s = torch.zeros(16)
        for _ in range(100): s.add_(1)
        t = time.perf_counter(); iters = 20000
        for _ in range(iters): s.add_(1)
        out["launch_us"] = round((time.perf_counter() - t) / iters * 1e6, 3)
except Exception as exc:
    out["probe_error"] = f"{type(exc).__name__}: {exc}"
print("<<<TARGET>>>" + json.dumps(out))
"""


# Bumped whenever the probe changes what it measures, so a profile cached by
# an older probe is re-measured instead of believed. A cache has no way to
# know the numbers in it answer a different question than the ones asked now:
# every run directory on this host holds a v1 profile whose CPU copy
# bandwidth reads 128.5 GB/s, measured against the kernel's zero page, where
# the same loop over faulted-in memory gives 28.
#   1: the original probe.
#   2: CPU bandwidth buffer faulted in; CPU GEMM moved out of cache (m=4096).
PROBE_VERSION = 2


def _parse_probe(stdout) -> dict:
    """The probe's result line, or ``{}`` if it never got that far.

    Tolerant on purpose: ``stdout`` may be bytes (a killed subprocess), None
    (nothing captured), or a line truncated by the kill, and none of those is
    worth raising over -- the caller's fallback is "no measurement", which is
    already a state every consumer handles.
    """
    if not stdout:
        return {}
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", "replace")
    for line in stdout.splitlines():
        if line.startswith("<<<TARGET>>>"):
            try:
                parsed = json.loads(line[len("<<<TARGET>>>"):])
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return {}


def _cpu_quota() -> float | None:
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return None if quota == "max" else round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        return None


def _cpu_model() -> str:
    try:
        for line in subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def _versions(packages=("triton", "flashinfer-python", "vllm", "transformers", "numpy")) -> dict:
    from importlib import metadata

    found = {}
    for name in packages:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


@dataclass
class TargetProfile:
    device: str = "unknown"
    # "cuda" | "cpu" | "unknown". Which set of questions the numbers below
    # answer, so a reader does not have to infer it from which fields are
    # None. The default is "unknown" and the probe sets it in both branches:
    # a profile nobody measured (probe disabled, failed, or timed out) used to
    # default to "cuda" and so passed every `kind == "cuda"` gate -- the
    # dossier research, the torch.cuda.synchronize() hint, the CUDA-graph
    # layer hint -- for a machine that may have no accelerator at all. Those
    # gates now test for "cuda" rather than against "cpu", so unknown is
    # treated as not-CUDA everywhere.
    kind: str = "unknown"
    probe_threads: int | None = None
    sm_count: int | None = None
    device_memory_gb: float | None = None
    compute_capability: str | None = None
    hbm_gbps: float | None = None
    bw_strided16_gbps: float | None = None
    bw_gather_gbps: float | None = None
    gemv_gbps: float | None = None
    fp32_tflops: float | None = None
    tensor_core_tflops: dict = field(default_factory=dict)
    narrow_tflops: dict = field(default_factory=dict)
    isa_narrow: list = field(default_factory=list)
    narrow_gemm_m: int | None = None
    l2_cache_mb: float | None = None
    shared_mem_per_sm_kb: float | None = None
    max_threads_per_sm: int | None = None
    tma_capable: bool | None = None
    cluster_capable: bool | None = None
    launch_us: float | None = None
    graph_launch_us: float | None = None
    # Which probe measured this. 0 means a profile saved before the probe was
    # versioned, i.e. one that predates ``PROBE_VERSION``'s first bump.
    probe_version: int = 0
    cpu_model: str = "unknown"
    cpu_quota: float | None = None
    torch: str | None = None
    cuda_runtime: str | None = None
    software: dict = field(default_factory=dict)
    probe_error: str | None = None

    # --- construction -----------------------------------------------------

    @classmethod
    def probe(cls, python: str = sys.executable, timeout: int = 300,
              threads: int | None = None) -> TargetProfile:
        """Measure this machine in a subprocess.

        ``threads`` pins the measurement, and the renderer reports the pin it
        was given. Without it the probe inherits whatever torch defaults to,
        which is one thread per core (144 here) -- a figure that describes no
        configuration this framework ever runs.
        """
        env = dict(os.environ)
        if threads:
            # SPEC_THREADS is what the probe reads; the other two stop the
            # thread pools from being built at the inherited size before
            # torch.set_num_threads() ever runs.
            env["SPEC_THREADS"] = str(int(threads))
            env["OMP_NUM_THREADS"] = str(int(threads))
            env["MKL_NUM_THREADS"] = str(int(threads))
        data: dict = {}
        try:
            proc = subprocess.run([python, "-c", _PROBE], capture_output=True, text=True,
                                  timeout=timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            # A probe that hangs must not take the run with it: the profile is
            # a description of the machine, and every consumer already handles
            # not having one. A cold import on a network mount is enough.
            # The timeout can also land after the result was printed (the
            # subprocess is killed while torch tears its thread pools down),
            # so read what it did say before declaring nothing was measured.
            data = _parse_probe(exc.stdout)
            if not data:
                data = {"probe_error": f"probe did not finish within {timeout}s"}
        else:
            data = _parse_probe(proc.stdout)
            if not data:
                data = {"probe_error": (proc.stderr or "probe produced no result")[-500:]}
        prof = cls.from_dict(data)
        prof.probe_version = PROBE_VERSION
        prof.cpu_model = _cpu_model()
        prof.cpu_quota = _cpu_quota() or float(os.cpu_count() or 1)
        prof.software = _versions()
        return prof

    @classmethod
    def load_or_probe(cls, path: Path, **kw) -> TargetProfile:
        path = Path(path)
        if path.exists():
            try:
                cached = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                cached = None
            # A profile from an older probe answers questions this one no
            # longer asks the same way, and the cache cannot tell that from a
            # current one, so it is re-measured rather than read.
            if cached is not None and cached.probe_version >= PROBE_VERSION:
                return cached
        prof = cls.probe(**kw)
        # A failed probe is not a description of the machine, and caching one
        # makes a transient fault permanent: the first timeout wrote an
        # all-None profile that every later run loaded and believed, so the
        # machine stayed unmeasured until somebody deleted the file by hand.
        # Not saving costs one re-probe per run; saving costs the roofline.
        if not prof.probe_error:
            prof.save(path)
        return prof

    @classmethod
    def from_dict(cls, d: dict) -> TargetProfile:
        known = {f for f in cls.__dataclass_fields__}
        prof = cls(**{k: v for k, v in d.items() if k in known})
        if prof.kind not in ("cuda", "cpu"):
            prof.kind = prof._infer_kind()
        return prof

    def _infer_kind(self) -> str:
        """``kind`` for a profile written before the field carried a value.

        Cached profiles from earlier runs exist with ``"kind": null`` -- the
        GB200 one under examples/vllm_spec is one -- and treating those as
        "not a CUDA device" would throw away a complete measurement of a real
        accelerator. Only the CUDA branch of the probe can fill ``sm_count``
        and ``compute_capability``, and only the CPU branch writes
        ``device == "cpu"`` or a ``probe_threads``, so the fields that are
        there say which branch ran. Nothing measured stays unknown.
        """
        if self.sm_count or self.compute_capability:
            return "cuda"
        if self.device == "cpu" or self.probe_threads:
            return "cpu"
        return "unknown"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".target.", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    # --- uses ---------------------------------------------------------------

    @property
    def device_key(self) -> str:
        """The machine identity a result is 'proven on'.

        On a host with no accelerator the probe reports ``device = "cpu"``,
        which is the same three letters on every machine in the world -- so a
        key built on it makes a recipe measured on somebody else's laptop
        render as proven on this target. ``cpu_model`` is measured here
        (lscpu, in-process, so it survives a failed probe) and is what tells
        two hosts apart. An unprobed profile keeps its "unknown" device in
        the key as well: nothing is known about the accelerator, so two
        unprobed hosts are only the same target if the host is the same too.
        """
        if self.kind == "cuda":
            return self.device
        host = self.cpu_model or "unknown"
        return host if self.kind == "cpu" else f"{self.device} on {host}"

    def fingerprint(self) -> dict:
        """Flat facts for ``RuntimeState.hardware_fingerprint`` (the
        applicability gate compares hypothesis preconditions against these).

        ``device`` stays the probe's own word for the device, because that is
        the vocabulary hypotheses quote back at the gate ("cpu", "NVIDIA
        GB200"). It is not an identity: every CPU host answers "cpu" to it,
        and case retrieval scored two machines as the same hardware on that
        basis. ``cpu_model`` and ``kind`` are what make the dict identify a
        host, and they are measured rather than assumed.
        """
        return {
            "device": self.device,
            "kind": self.kind,
            "cpu_model": self.cpu_model,
            "compute_capability": self.compute_capability,
            "sm_count": self.sm_count,
            "cpu_quota": self.cpu_quota,
            "torch": self.torch,
        }

    @property
    def decode_bw_gbps(self) -> float | None:
        """The ceiling a memory-bound decode step can actually reach.

        A GEMV never reaches copy bandwidth, so the copy number overstates the
        floor. Prefer the measured GEMV rate and fall back to the copy.
        """
        return self.gemv_gbps or self.hbm_gbps

    def render(self) -> str:
        sw = ", ".join(f"{k} {v}" for k, v in sorted(self.software.items()))
        tc = ", ".join(f"{k} {v} TFLOP/s" for k, v in sorted(self.tensor_core_tflops.items()))
        pct = (lambda v: f" ({v / self.hbm_gbps * 100:.0f}% of copy)"
               if v and self.hbm_gbps else "")
        if self.kind == "cpu":
            return self._render_cpu(sw, pct)
        if self.kind != "cuda":
            return self._render_unmeasured(sw)
        lines = [
            f"device      {self.device} (sm {self.compute_capability}, {self.sm_count} SMs, "
            f"{self.device_memory_gb} GB, L2 {self.l2_cache_mb} MB, "
            f"{self.shared_mem_per_sm_kb} KB smem/SM)",
            f"bandwidth   copy {self.hbm_gbps} GB/s | "
            f"GEMV {self.gemv_gbps} GB/s{pct(self.gemv_gbps)} | "
            f"stride-16 {self.bw_strided16_gbps} GB/s{pct(self.bw_strided16_gbps)} | "
            f"gather {self.bw_gather_gbps} GB/s{pct(self.bw_gather_gbps)}",
            f"            (a memory-bound decode step is ceilinged by the GEMV number, not the copy "
            f"number; the stride/gather numbers are what a bad layout or an indirection costs)",
            f"compute     float32 (TF32 off, CUDA cores) {self.fp32_tflops} TFLOP/s"
            + (f" | tensor cores: {tc}" if tc else ""),
            "            (tensor cores have no IEEE-fp32 MMA: every rate above is a reduced "
            "precision. Whether this run may use one is the contract's business, not the "
            "device's — see the dtype line in the contract block)",
            f"launch cost {self.launch_us} us/kernel from Python eager; "
            f"{self.graph_launch_us} us/kernel replayed from a CUDA graph",
            f"features    TMA/bulk-async {self.tma_capable}, thread-block clusters {self.cluster_capable}",
            f"host        {self.cpu_model}, {self.cpu_quota} CPUs granted by the cgroup",
            f"software    torch {self.torch} (CUDA {self.cuda_runtime}); {sw}",
        ]
        if self.probe_error:
            lines.append(f"probe error {self.probe_error}")
        return "\n".join(lines)

    def _render_unmeasured(self, sw: str) -> str:
        """Neither branch of the probe ran, so there is nothing to report.

        Rendering the CUDA block here was the old behaviour and the worst
        option available: it printed a full device description -- bandwidth,
        tensor cores, TMA, CUDA-graph launch cost -- for a machine nothing
        was measured on, every field reading `None`, which an agent reads as
        a device with no features rather than as an absence of measurement.
        """
        lines = [
            "device      not measured. The probe did not run or did not finish, so nothing "
            "below is a fact about this machine:",
            "            no bandwidth, no GEMM rate, no launch cost, and therefore no roofline "
            "and no analytical floor. Whether there is an accelerator here is unknown.",
            f"host        {self.cpu_model}, {self.cpu_quota} CPUs granted by the cgroup "
            "(read from the OS, not from the probe)",
            f"software    torch {self.torch} (CUDA {self.cuda_runtime}); {sw}",
        ]
        if self.probe_error:
            lines.append(f"probe error {self.probe_error}")
        return "\n".join(lines)

    def _render_cpu(self, sw: str, pct) -> str:
        nt = ", ".join(f"{k} {v * 1000:.0f} GFLOP/s"
                       for k, v in sorted(self.narrow_tflops.items())) if self.narrow_tflops else ""
        """The same questions, asked of a host with no accelerator.

        Deliberately not the GPU block with the GPU fields blanked out: a
        reader of `sm None, TMA None` cannot tell "not measured" from "not
        applicable", and the agent acts on the difference.
        """
        gflops = None if self.fp32_tflops is None else self.fp32_tflops * 1000
        # The thread count is reported, never asserted. This block used to say
        # the figures were single-thread "because the measurement is
        # single-thread", while the probe inherited whatever torch defaults to
        # -- one per core, 144 on this host -- so the sentence was a claim
        # about a pin nobody had applied.
        if self.probe_threads == 1:
            threads_said = (f"{self.cpu_quota} CPUs granted by the cgroup, "
                            "1 thread used for every number below")
            threads_note = ("These are single-thread figures: the probe was pinned to one "
                            "thread, the count the engines under test run at")
        elif self.probe_threads:
            threads_said = (f"{self.cpu_quota} CPUs granted by the cgroup, "
                            f"{self.probe_threads} threads used for every number below")
            threads_note = (f"These are {self.probe_threads}-thread figures; one thread reaches "
                            "less, so do not read them as a per-thread ceiling")
        else:
            threads_said = (f"{self.cpu_quota} CPUs granted by the cgroup, "
                            "thread count not recorded")
            threads_note = ("The thread count these were measured at was not recorded, so they "
                            "are neither a single-thread nor an all-core ceiling")
        lines = [
            f"device      {self.cpu_model} (CPU, no accelerator; {threads_said})",
            f"bandwidth   copy {self.hbm_gbps} GB/s | "
            f"GEMV {self.gemv_gbps} GB/s{pct(self.gemv_gbps)} | "
            f"stride-16 {self.bw_strided16_gbps} GB/s{pct(self.bw_strided16_gbps)} | "
            f"gather {self.bw_gather_gbps} GB/s{pct(self.bw_gather_gbps)}",
            "            (a memory-bound decode step is ceilinged by the GEMV number, not the "
            "copy number; the stride/gather numbers are what a bad layout or an indirection "
            f"costs. {threads_note})",
            f"compute     float32 {gflops and round(gflops, 1)} GFLOP/s dense GEMM"
            + (f" | narrower: {nt}" if nt else ""),
            # This line used to assert "the contract freezes dtypes", which
            # was true when only tiers 1 and 2 ran on CPU and false the
            # moment tier 3 arrived -- so the device block contradicted the
            # contract block three lines below it, and it contradicted it in
            # the direction that suppresses the largest opportunity the tier
            # opens. A hardware description must not restate the contract.
            # It says what the host can do; what this run may do is the
            # contract's sentence to speak.
            "            (what the host offers, not what the contract permits -- see the "
            "contract block for which of these this run may use"
            + (f"; ISA: {', '.join(self.isa_narrow)}" if self.isa_narrow else "")
            + ")",
            f"dispatch    {self.launch_us} us per aten op from Python eager. There is no graph "
            "to replay into: on CPU the way to stop paying this is to call fewer, bigger ops",
            f"software    torch {self.torch} (CUDA {self.cuda_runtime}); {sw}",
        ]
        if self.probe_error:
            lines.append(f"probe error {self.probe_error}")
        return "\n".join(lines)
