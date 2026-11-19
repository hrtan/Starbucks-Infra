"""Grader for the MiniMax-H3 video+audio specialisation.

Score is latency speedup against stock vLLM-Omni, under a bit-exact gate on the
delivered signal.

Three facts about this target shape the harness, and each one is a deliberate
departure from the text-generation examples in this repo:

1. **Reference and candidate cannot be co-resident.** One H3 partition is
   115.6 GiB and the device has 185 GiB. So they do not alternate within a
   repetition; each role loads alone and runs its whole block.

2. **Correctness needs no reference run at all.** Stock H3 was verified
   bit-exact reproducible here, within a process and across process restarts,
   so the reference digests are frozen once into private refdata and compared
   against forever. That removes a 78-second model load from every evaluation
   and makes the gate strictly stronger than a live comparison: a candidate is
   checked against the stock answer for *every* prompt in the pool, not just
   the ones a live reference happened to be asked.

3. **Only the reference *timing* can drift**, so that alone is re-measured,
   on a TTL. Generation cost here is set by the shape, not the prompt, so a
   cached reference timing stays comparable across prompt draws. Its age rides
   in the metadata, and a stale cache is re-measured before it is used.

The gate itself is on the raw signal the pipeline produces, *before* the lossy
MP4 muxing: the uint8 RGB frames under ``images[0]`` and the float audio
samples under ``_multimodal_output['audio']``. The audio side is a true
floating-point comparison, so a single-ULP change in the denoise or audio-VAE
path is caught rather than quantised away.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .workload import PromptPool, Scenario


def _open_gpu_lock(path):
    """Open the shared GPU lock so a dropped-privilege agent can take it too.

    `open(path, "w")` needs write permission on an existing file. Under
    enforced isolation the implement agent runs as a different uid than the
    grader, so whichever of the two created the file locked the other out --
    and for the agent that meant it could not run the bench script this task
    tells it to run before and after every edit. The file carries no data,
    only the flock, so it is created and kept world-writable. The explicit
    fchmod is the part that matters: the mode passed to os.open is masked by
    umask, which is usually 022.
    """
    import os as _os
    fd = _os.open(path, _os.O_RDWR | _os.O_CREAT, 0o666)
    try:
        _os.fchmod(fd, 0o666)
    except OSError:
        pass            # not the owner; whoever created it already set the mode
    return _os.fdopen(fd, "w")

WORKER = str(Path(__file__).resolve().parent / "_worker.py")

# Reduced precision is excluded by the contract, so it is checked as flags
# rather than inferred from the output. The comparison is against STOCK's own
# settings, recorded in refdata, not against an absolute table: stock H3 runs
# with torch's default `cudnn.allow_tf32 = True`, so a hardcoded "all must be
# False" fails the unmodified engine. What the contract forbids is a candidate
# *changing* the precision it is given.


def _geomean(xs: list[float]) -> float:
    xs = [x for x in xs if x > 0]
    if not xs:
        return 0.0
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _mad(xs: list[float]) -> float:
    """Median absolute deviation, relative to the median."""
    if len(xs) < 2:
        return 0.0
    m = statistics.median(xs)
    if m <= 0:
        return 0.0
    return statistics.median([abs(x - m) for x in xs]) / m


def _load_npy(path) -> "np.ndarray | None":
    """Load a dumped tensor, or None when it is absent."""
    import numpy as np

    p = Path(path)
    if not p.is_file():
        return None
    return np.load(p)


class _EngineWedge(TimeoutError):
    """A request neither completed nor failed — the engine stalled.

    Stock vLLM-Omni occasionally wedges in its own CPU-side postprocess
    (`video.detach().cpu().numpy()`: GPU idle, orchestrator spinning). Observed
    ~1/3 of engine sessions under this 9-shape interleaved schedule, ~50
    requests in. It is NOT a signal about the candidate: the identical wedge
    hits the pristine seed. A distinct type (rather than a bare TimeoutError,
    which a slow model load also raises) lets the caller retry the block safely
    and bounded, since reloading the engine clears it.
    """


class _Worker:
    """One engine process, one role. Context-managed so a crash still reaps it."""

    def __init__(self, role: str, codebase_path: str, model_dir: str, log_path: Path,
                 load_timeout: float, python: str):
        self.role = role
        self.log_path = log_path
        self.load_timeout = load_timeout
        # Not sys.executable: the grader runs in its own venv, which has no
        # vllm-omni. The engine must come from the H3 venv that holds
        # vllm-omni 0.30.0, torch 2.13.0+cu130 and the TRTLLM kernels.
        self._cmd = [python, "-u", WORKER, role, codebase_path, model_dir]
        self.proc: subprocess.Popen | None = None
        self.ready: dict = {}

    def __enter__(self):
        # Append, not truncate. A wedge is retried by building a NEW _Worker
        # (block_retries, see _measure), and with "wb" each retry wiped the
        # log of the attempt before it -- so a 3-retry failure left one
        # engine load in the file and looked like no retry had happened at
        # all. That cost a long detour diagnosing "retries never fire" when
        # they were firing and only the evidence was gone. The separator
        # makes the attempt boundary findable.
        fresh = not self.log_path.exists() or self.log_path.stat().st_size == 0
        self._log = open(self.log_path, "ab")
        if not fresh:
            self._log.write(
                b"\n===== new " + self.role.encode() + b" worker (retry) =====\n")
            self._log.flush()
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)   # the host image points it at a different torch
        self.proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        self.ready = self._await("ready", self.load_timeout)
        return self

    def _reap_gpu_descendants(self) -> list[int]:
        """Kill engine children still holding HBM after the parent exits.

        vLLM-Omni runs the model in a `vLLM-Omni::DiffusionWorker` child. It
        does not always die with its parent, and a survivor holds ~116 GiB,
        which makes the next candidate fail to load. Only descendants of this
        worker are touched, so an unrelated process on the device is safe.
        """
        if not self.proc:
            return []
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=60).stdout
        except Exception:
            return []
        gpu_pids = {int(x) for x in out.split() if x.strip().isdigit()}
        killed = []
        for pid in gpu_pids:
            if self._is_descendant(pid, self.proc.pid):
                try:
                    os.kill(pid, 9)
                    killed.append(pid)
                except ProcessLookupError:
                    pass
        if killed:
            deadline = time.time() + 180
            while time.time() < deadline:
                try:
                    used = int(subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=60).stdout.strip())
                except Exception:
                    break
                if used < 2000:
                    break
                time.sleep(2)
        return killed

    @staticmethod
    def _is_descendant(pid: int, ancestor: int) -> bool:
        seen = 0
        while pid > 1 and seen < 40:
            if pid == ancestor:
                return True
            try:
                ppid = int(Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[1])
            except Exception:
                return False
            pid, seen = ppid, seen + 1
        return False

    def __exit__(self, *exc):
        raised = exc[0] if exc and exc[0] else None
        try:
            if self.proc is not None:
                # Reap GPU descendants FIRST, while the parent is still alive and
                # the descendant chain is intact. After the worker dies, its
                # DiffusionWorker child orphans to init and this walk misses it —
                # the survivor then eats the next candidate's load. Doing it here
                # (before killing the worker) also un-wedges a stalled engine: the
                # generate() that was stuck on its dead child returns promptly.
                self.reaped = self._reap_gpu_descendants()
                if self.proc.poll() is None:
                    try:
                        self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                        self.proc.stdin.flush()
                    except Exception:
                        pass
                    if raised is not None:
                        # The body raised (often a wedged engine that will never
                        # read the exit command). Kill, don't burn the graceful
                        # 120 s budget per retry.
                        self.proc.kill()
                        try:
                            self.proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                    else:
                        try:
                            self.proc.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=60)
            else:
                self.reaped = self._reap_gpu_descendants()
        finally:
            self._log.close()
        return False

    def _await(self, event: str, timeout: float) -> dict:
        # select(), not a bare blocking readline(): if the worker dies but an
        # orphaned engine child (vLLM-Omni fork's its DiffusionWorker) still
        # holds the write end of this pipe, EOF never arrives and readline()
        # blocks forever. The poll()/deadline checks this loop depends on were
        # unreachable once readline() wedged — a leaked child converted a dead
        # engine into a hung grader that no timeout could interrupt. A bounded
        # select() re-checks both every tick instead.
        import select

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _EngineWedge(f"{self.role} worker: no '{event}' within {timeout:.0f}s")
            readable, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.5))
            # A dead worker is fatal even when its orphaned child keeps the
            # pipe open; do not wait for an EOF that will never come.
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.role} worker exited with code {self.proc.returncode} "
                    f"before '{event}'; see {self.log_path.name}"
                )
            if not readable:
                continue
            line = self.proc.stdout.readline()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue      # engine chatter that escaped the fd redirect
            if msg.get("event") == event:
                return msg
            if msg.get("event") in ("error", "gen_error"):
                raise RuntimeError(f"{self.role}: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec: dict, timeout: float, dump_to: str | None = None) -> dict:
        """Run one request. Timed on this side of the pipe, as a caller sees it."""
        payload = {"cmd": "gen", "spec": spec}
        if dump_to:
            payload["dump_to"] = dump_to
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        msg = self._await("done", timeout)
        msg["wall_s"] = time.perf_counter() - t0
        return msg


class Grader:
    # Injected by the harness before evaluate().
    codebase_path: str
    private_dir: str
    eval_logs_dir: str
    args: dict
    timeout: int

    # ---------------------------------------------------------------- helpers

    def _fail(self, reason: str, **extra) -> dict:
        meta = {
            "correctness": {
                "passed": False, "level": self.args.get("equivalence_tier", "raw_tolerance"),
                "tier_rank": int(self.args.get("tier_rank", 1)), "offspec_checked": False,
                "reason": reason,
            },
            "objectives": {},
        }
        meta.update(extra)
        return {"score": 0.0, "feedback": reason, "metadata": meta}

    def _logs(self) -> Path:
        p = Path(self.eval_logs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------- evaluation

    def evaluate(self) -> dict:
        a = self.args
        logs = self._logs()

        scored = [Scenario.from_dict(d) for d in a["shapes"]]
        offspec = [Scenario.from_dict(d) for d in a.get("offspec_shapes", [])]
        reps = int(a.get("repetitions", 3))
        off_reps = int(a.get("offspec_repetitions", 2))
        warmup = int(a.get("warmup_rounds", 1))
        req_timeout = float(a.get("request_timeout", 900))
        load_timeout = float(a.get("load_timeout", 1200))

        rtol = float(a.get("logit_rtol", 0.0) or 0.0)
        atol = float(a.get("logit_abs_floor", 0.0) or 0.0)
        tier_rank = int(a.get("tier_rank", 1))

        pool = PromptPool.load(Path(self.private_dir) / "taskdata" / "prompts.json")
        refdata = json.loads((Path(self.private_dir) / "taskdata" / "reference.json").read_text())

        # Fresh prompts per evaluation; replayable via SPEC_WORKLOAD_SEED.
        wseed = int(os.environ.get("SPEC_WORKLOAD_SEED", time.time_ns() % (2 ** 31)))
        rng = random.Random(wseed)

        # Round-robin, not grouped by scenario. Grouping put every off-spec
        # request at the end of the block, after ~65 s of sustained load, and
        # the two roles are measured minutes apart -- so the tail state did not
        # cancel between them. Measured on two stock engines that should have
        # tied: off_long came out 4.69 s against 2.18 s, a 2.15x artefact that
        # would have tripped the watchdog's min_offspec floor on every
        # candidate. Interleaving makes each scenario sample the whole block,
        # so whatever drift remains hits both roles the same way.
        draws: dict[str, list[tuple[int, str]]] = {}
        for scen in scored:
            draws[scen.name] = pool.draw(rng, reps)
        for scen in offspec:
            draws[scen.name] = pool.draw(rng, off_reps)

        plan: list[tuple[Scenario, int, str, int, bool]] = []   # scen, idx, prompt, seed, is_scored
        for r in range(max(reps, off_reps)):
            for scen, is_scored in [(s_, True) for s_ in scored] + [(s_, False) for s_ in offspec]:
                d = draws[scen.name]
                if r < len(d):
                    idx, prompt = d[r]
                    plan.append((scen, idx, prompt, self._seed_for(idx), is_scored))

        # Measurement is serial: a second process on this GPU distorts every
        # number already taken, and the driver may grade with >1 worker.
        lock_path = a.get("gpu_lock_path", "/tmp/h3_video_gpu.lock")
        with _open_gpu_lock(lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self._measure(plan, scored, offspec, refdata, warmup, req_timeout,
                                     load_timeout, rtol, atol, tier_rank, wseed, logs)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _worker_python(self) -> str:
        """Interpreter that owns the engine. Must exist, or nothing can run."""
        py = self.args.get("worker_python") or sys.executable
        if not Path(py).is_file():
            raise RuntimeError(f"worker_python does not exist: {py}")
        return py

    @staticmethod
    def _seed_for(prompt_idx: int) -> int:
        """Deterministic per prompt, so a frozen reference answer stays valid.

        Variation across evaluations comes from which prompts are drawn, not
        from the sampling seed — otherwise the frozen reference could never be
        reused and every evaluation would pay for a reference load.
        """
        return 1_000_000 + prompt_idx

    def _measure(self, plan, scored, offspec, refdata, warmup, req_timeout, load_timeout,
                 rtol, atol, tier_rank, wseed, logs) -> dict:
        a = self.args
        # The exactness gate reads this; tier 2 means "artifact bit-exact,
        # floats quantised" rather than "every dtype bitwise".
        self._tier = int(tier_rank)
        model_dir = a["pipeline_dir"]

        # ---- candidate block ------------------------------------------------
        cand_times: dict[str, list[float]] = {}
        cand_digests: dict[tuple[str, int], list[dict]] = {}
        cand_stage: dict[str, list[float]] = {}
        cand_peak = 0.0
        dump_root = logs / "cand_tensors"

        def run_candidate_block() -> dict:
            """One full candidate pass. Retried on engine wedge (reload clears it)."""
            times: dict[str, list[float]] = {}
            digests: dict[tuple[str, int], list[dict]] = {}
            stage: dict[str, list[float]] = {}
            peak = 0.0
            dump_map: dict[tuple[str, int], str] = {}
            dumped_scens: set[str] = set()
            with _Worker("cand", self.codebase_path, model_dir,
                         logs / "cand_stderr.log", load_timeout, self._worker_python()) as w:
                ready = dict(w.ready)
                warm = plan[0]
                for _ in range(warmup):
                    w.gen(warm[0].request(warm[2], warm[3]), req_timeout)
                for (scen, idx, prompt, seed, is_scored) in plan:
                    # Tier 3 compares raw outputs for quality (RMSE). Dumping
                    # every repetition costs ~2.5 GB of synchronous writes per
                    # candidate and pushes eval past the 7200s budget; one
                    # representative sample per scenario is enough to price
                    # quality, so dump only the first request of each scenario.
                    dump_to = None
                    if self._tier == 3 and scen.name not in dumped_scens:
                        d = dump_root / f"{scen.key()}__{idx}"
                        d.mkdir(parents=True, exist_ok=True)
                        dump_to = str(d)
                        dump_map[(scen.key(), idx)] = str(d)
                        dumped_scens.add(scen.name)
                    r = w.gen(scen.request(prompt, seed), req_timeout, dump_to=dump_to)
                    times.setdefault(scen.name, []).append(r["wall_s"])
                    digests.setdefault((scen.key(), idx), []).append(r["digests"])
                    peak = max(peak, float(r.get("device_peak_mib", 0.0)))
                    for k, v in (r.get("stage_durations") or {}).items():
                        stage.setdefault(k, []).append(float(v))
            return {"ready": ready, "times": times, "digests": digests,
                    "stage": stage, "peak": peak, "dump_map": dump_map}

        # A wedge here could smell like a candidate bug — it is not. Stock
        # wedges identically, so a stall must be retried before it can fail the
        # candidate. A retry reloads the engine (the only thing that clears it).
        try:
            for attempt in range(1, 1 + int(a.get("block_retries", 3))):
                try:
                    cb = run_candidate_block()
                    break
                except _EngineWedge as exc:
                    if attempt == int(a.get("block_retries", 3)):
                        raise
                    print(f"    [retry] candidate wedge on attempt {attempt}"
                          f" ({exc}); reloading engine", flush=True)
        except Exception as exc:
            return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")

        cand_ready = cb["ready"]
        cand_times = cb["times"]
        cand_digests = cb["digests"]
        cand_stage = cb["stage"]
        cand_peak = cb["peak"]
        cand_dump_map = cb.get("dump_map", {})

        # ---- gate 1: reduced precision. The tier-1 contract excludes a
        # precision switch change outright; tier 2 (artifact-exact) lets the
        # candidate make that switch, but the float gate below then rejects it
        # on magnitude — so the switch check only runs at tier 1. ------------
        if self._tier == 1:
            flags = cand_ready.get("precision_flags", {})
            stock_flags = refdata.get("stock_precision_flags") or {}
            if not stock_flags:
                return self._fail(
                    "refdata has no stock_precision_flags; rebuild taskdata/reference.json "
                    "so the precision gate has something to compare against")
            bad = {k: {"stock": v, "candidate": flags.get(k)}
                   for k, v in stock_flags.items() if flags.get(k) != v}
            if bad:
                return self._fail(
                    f"precision switches differ from stock, which the contract excludes: {bad}")

        # ---- gate 2: exactness (tier 1/2) or quality budget (tier 3) -------
        scen_by_key = {s.key(): s for s in list(scored) + list(offspec)}
        verdict = self._check_quality(cand_dump_map, scen_by_key, logs,
                                      offspec_names={s.name for s in offspec}) \
            if self._tier == 3 \
            else self._check_exact(cand_digests, refdata, rtol, atol, dump_root, logs)
        if not verdict["passed"]:
            return self._fail(verdict["reason"], correctness_detail=verdict)

        # ---- reference timing (frozen hashes, but timing can drift) ---------
        try:
            ref_times = ref_meta = ref_raw = None
            for attempt in range(1, 1 + int(a.get("block_retries", 3))):
                try:
                    ref_times, ref_meta, ref_raw = self._reference_times(
                        plan, model_dir, warmup, req_timeout, load_timeout, logs)
                    break
                except _EngineWedge as exc:
                    if attempt == int(a.get("block_retries", 3)):
                        raise
                    print(f"    [retry] reference wedge on attempt {attempt}"
                          f" ({exc}); reloading engine", flush=True)
        except Exception as exc:
            return self._fail(f"reference timing failed: {type(exc).__name__}: {exc}")

        # ---- score ----------------------------------------------------------
        per_scenario: dict[str, float] = {}
        for scen in scored:
            c = statistics.median(cand_times[scen.name])
            r = ref_times.get(scen.name)
            if not r or c <= 0:
                return self._fail(f"missing timing for scored scenario {scen.name}")
            per_scenario[scen.name] = r / c
        score = _geomean(list(per_scenario.values()))

        off_speedups: dict[str, float] = {}
        for scen in offspec:
            c = statistics.median(cand_times.get(scen.name, []) or [0])
            r = ref_times.get(scen.name)
            if r and c > 0:
                off_speedups[scen.name] = r / c
        # A win measured on an output that broke its own quality floor is not
        # a win. Void it to 1.0 -- "the fast path did not fire here" -- which
        # is the value watchdog.Rigidity already interprets as costing the
        # whole win. Voiding rather than zeroing keeps it above the declared
        # min_offspec floor, so this prices the candidate (via priced_score
        # against `worst`) instead of hard-rejecting it through the back door.
        broke = set(verdict.get("offspec_quality_failed") or ())
        off_quality_voided = sorted(n for n in broke if n in off_speedups)
        for name in off_quality_voided:
            off_speedups[name] = min(off_speedups[name], 1.0)

        # The bare "speedup" key is what speccomp.watchdog.from_metadata keys
        # off. Without it the whole watchdog was silently inert on this task:
        # the declared `min_offspec: 0.8` and `offspec_weight: 0.25` never
        # priced anything, and no attempt record ever carried a `watchdog`
        # block. That matters more under the step ladder than it did before,
        # because an adaptive step cache is most likely to fail exactly where
        # the watchdog looks -- off-spec requests below the cache's effective
        # step floor, where it can only add overhead.
        objectives: dict[str, float] = {"load_s": float(cand_ready.get("load_s", 0.0)),
                                        "speedup": float(score)}
        for name, sp in per_scenario.items():
            objectives[f"{name}_speedup"] = sp
            objectives[f"{name}_s"] = statistics.median(cand_times[name])
        for name, sp in off_speedups.items():
            objectives[f"offspec_{name}_speedup"] = sp
        objectives["offspec_quality_voided"] = float(len(off_quality_voided))
        off_all = [t for s in offspec for t in cand_times.get(s.name, [])]
        if off_speedups:
            objectives["offspec_speedup"] = _geomean(list(off_speedups.values()))
            objectives["offspec_mad"] = _mad(off_all)
            objectives["offspec_reps"] = float(len(off_all))
            objectives["offspec_precise"] = bool(
                _mad(off_all) <= float(a.get("offspec_mad_target", 0.05)))
        objectives["device_peak_mib"] = float(cand_peak)

        overlay = cand_ready.get("overlay", [])
        feedback = self._feedback(per_scenario, off_speedups, cand_times, ref_times, overlay)

        return {
            "score": float(score),
            "feedback": feedback,
            "metadata": {
                "objectives": objectives,
                "correctness": {
                    "passed": True,
                    "level": a.get("equivalence_tier", "raw_tolerance"),
                    "tier_rank": tier_rank,
                    "offspec_checked": bool(offspec),
                    "reason": verdict["reason"],
                    "exactness": verdict,
                },
                "fingerprint": self._fingerprint(overlay),
                # Two framework readers consume these keys with fixed shapes,
                # and guessing a richer shape breaks them:
                #   audit.evidence_block does float(offspec_scenarios[name]),
                #     so that mapping must be name -> speedup, not a dict. A
                #     dict there crashed the driver on every candidate good
                #     enough to audit -- the better the run, the harder it broke.
                #   roofline.build_report reads scenarios[name]["cand_s"], so
                #     the candidate's own time must be under that exact key.
                # Everything richer lives under *_detail, which nothing parses.
                "scenarios": {s.name: {"cand_s": statistics.median(cand_times[s.name]),
                                       "median_s": statistics.median(cand_times[s.name]),
                                       "reps": cand_times[s.name],
                                       "mad": _mad(cand_times[s.name]),
                                       "ref_median_s": ref_times.get(s.name),
                                       "ref_reps": ref_raw.get(s.name)}
                              for s in scored},
                "offspec_scenarios": {name: float(sp) for name, sp in off_speedups.items()},
                "offspec_detail": {s.name: {"cand_s": statistics.median(cand_times[s.name]),
                                            "reps": cand_times[s.name],
                                            "mad": _mad(cand_times[s.name]),
                                            "ref_median_s": ref_times.get(s.name),
                                            "ref_reps": ref_raw.get(s.name)}
                                   for s in offspec if cand_times.get(s.name)},
                "offspec_mad": objectives.get("offspec_mad", 0.0),
                "offspec_reps": objectives.get("offspec_reps", 0.0),
                "offspec_precise": objectives.get("offspec_precise", False),
                "overlay": overlay,
                "overridden_modules": cand_ready.get("overridden", []),
                "per_stage_s": {k: statistics.median(v) for k, v in cand_stage.items()},
                "measurement_noise": {s.name: _mad(cand_times[s.name]) for s in scored},
                "workload_seed": wseed,
                "reference": ref_meta,
                "environment": {
                    "precision_flags": cand_ready.get("precision_flags", {}),
                    "stock_precision_flags": refdata.get("stock_precision_flags") or {},
                    "param_dtypes": cand_ready.get("param_dtypes", {}),
                },
                "load_s": cand_ready.get("load_s"),
            },
        }

    # ------------------------------------------------------------- exactness

    def _check_quality(self, cand_dump_map, scen_by_key, logs,
                       offspec_names=()) -> dict:
        """Tier-3 gate: measured against the model's own step-degradation curve.

        The criterion for every dumped sample is

            your output is no further from GOLD than STOCK AT floor_steps is

        where gold is stock at the production step count and `floor_steps` is
        the scenario's declared budget. Nothing is run at `floor_steps` during
        grading -- the thresholds were computed once when the references were
        frozen and live in `floors.json` beside them, so a grade pays for one
        comparison per sample and no extra generation.

        This replaced `video_rmse <= 6.0 vs stock-at-the-same-steps`, which
        read as a quality budget and behaved as a trajectory-preservation
        constraint: every technique that carries real speedup on a diffusion
        engine (step caching, sparse attention, reduced precision, a cheaper
        solver) perturbs the path and lands far outside it while looking fine.
        See quality.py for the measurement and why there are three criteria
        rather than one.

        Two kinds of criterion, anchored differently, because they answer
        different questions:

          `distance` is the BUDGET. Threshold = how far stock-at-floor_steps
            sits from gold. This is the declared trade and it needs the
            distance to move monotonically with step count, which it does for
            video (verified across the frozen ladder).

          `floor` is a DESTRUCTION GUARD, anchored to stock at the SAME
            request. It is not a budget and must not borrow the floor
            reference's value: neither detail nor loudness is monotone in step
            count. Measured, hf_energy at a scenario's own step count ranged
            0.85x to 1.29x of its floor reference's, and the stock baseline
            failed its own gate twice on that assumption before this split.
            Anchored here, stock passes by construction and the guard still
            catches an output that was destroyed rather than approximated.

        `budget: 0.10` is fractional slack either way.
        """
        import numpy as np

        from . import quality as Q

        a = self.args
        dists = a.get("quality_distances") or []
        declared = {d.get("name"): d for d in dists}
        unknown = sorted(set(declared) - set(Q.METRICS))
        if unknown:
            return {"passed": False, "mismatched": 0, "tier": 3,
                    "reason": (f"tier 3 declares distance(s) {unknown}, which this task's "
                               f"grader does not implement; it knows {sorted(Q.METRICS)}")}

        gold_steps = int(a.get("gold_steps", 50))
        ref_root = Path(a.get("ref_tensors_dir")
                        or (Path(self.private_dir) / "taskdata" / "tensors"))
        floors = {}
        fpath = ref_root / "floors.json"
        if fpath.is_file():
            floors = (json.loads(fpath.read_text()) or {}).get("entries", {})

        metrics: dict[str, list] = {}
        failures: list[str] = []
        # Off-spec violations are PRICED, not fatal. An off-spec scenario is
        # there to detect over-narrow specialisation, and the honest cost of
        # breaking quality on traffic you were not built for is that you get
        # no credit for being fast on it -- the watchdog already has the
        # machinery. Hard-failing on it instead destroyed a measured 1.723x
        # Cache-DiT candidate (32785df8) over a single prompt on a 12-step
        # off-spec rung, where the loudness guard's +-10% slack is narrower
        # than the +-14% this quantity naturally moves under ANY trajectory
        # change: across the 9 samples that candidate was checked on, the
        # ratio spanned 0.809..1.266, mean 1.009 -- no systematic loss at
        # all. A gate held tighter than the noise it measures is a lottery,
        # and on 9 draws that lottery condemns a sound candidate ~85% of the
        # time. Scored scenarios keep the hard reject.
        off_failures: list[str] = []
        offspec_broke: set = set()
        detail: dict[str, dict] = {}
        checked = 0
        for (skey, idx), cand_dir in sorted(cand_dump_map.items()):
            scen = scen_by_key.get(skey)
            if scen is None:
                failures.append(f"{skey}: dumped a sample for an undeclared scenario")
                continue
            gold_dir = ref_root / f"{scen.gold_key(gold_steps)}__{idx}"
            if not gold_dir.is_dir():
                failures.append(f"{scen.name}__{idx}: no frozen gold tensors at "
                                f"{gold_dir.name} (rebuild make_refdata.py)")
                continue
            cdir = Path(cand_dir)
            c_vid = _load_npy(cdir / "[0]_images[0].npy")
            g_vid = _load_npy(gold_dir / "[0]_images[0].npy")
            c_aud = _load_npy(cdir / "[0]__multimodal_output_audio.npy")
            g_aud = _load_npy(gold_dir / "[0]__multimodal_output_audio.npy")
            if c_vid is None or g_vid is None or c_aud is None or g_aud is None:
                failures.append(f"{scen.name}__{idx}: missing dumped tensor(s)")
                continue

            fl = floors.get(f"{scen.name}|{idx}")
            if fl is None:
                failures.append(f"{scen.name}__{idx}: no frozen floor for this scenario "
                                "and prompt (rebuild make_refdata.py)")
                continue
            checked += 1
            is_off = scen.name in set(offspec_names)

            here = {}
            for name, spec in Q.METRICS.items():
                args = (c_vid, g_vid) if spec["on"] == "video" else (c_aud, g_aud)
                val = spec["fn"](*args) if spec["kind"] != "floor" else spec["fn"](args[0])
                here[name] = val
                metrics.setdefault(name, []).append(val)

                d = declared.get(name)
                if d is None or d.get("budget") is None or spec["kind"] == "report":
                    continue
                slack = float(d["budget"])
                base = fl.get(name)
                if base is None:
                    failures.append(f"{scen.name}__{idx}: floor has no {name}")
                    continue
                if spec["kind"] == "distance":
                    limit = float(base) * (1.0 + slack)
                    bad = val > limit
                    msg = (f"{scen.name}__{idx}: {name}={val:.4g} is further from gold "
                           f"than stock@{scen.floor_steps or gold_steps} "
                           f"({base:.4g}) allows, limit {limit:.4g}")
                else:                                   # "floor"
                    limit = float(base) * (1.0 - slack)
                    bad = val < limit
                    msg = (f"{scen.name}__{idx}: {name}={val:.4g} is below what stock "
                           f"at this same request ({scen.steps} steps) produced "
                           f"({base:.4g}), limit {limit:.4g}")
                if bad:
                    if is_off:
                        off_failures.append(msg)
                        offspec_broke.add(scen.name)
                    else:
                        failures.append(msg)
            detail[f"{scen.name}|{idx}"] = {"measured": here, "floor": fl}

        # Flat {name: float}. speccomp.executor.declared_change_not_observed
        # reads exactly this shape and goes silent if it changes.
        agg = {k: float(np.mean([v for v in vals if np.isfinite(v)]) if
                        any(np.isfinite(v) for v in vals) else float("inf"))
               for k, vals in metrics.items()}
        (logs / "quality.json").write_text(json.dumps(
            {"checked": checked, "gold_steps": gold_steps, "metrics": agg,
             "per_sample": detail, "failures": failures,
             "offspec_failures": off_failures,
             "offspec_quality_failed": sorted(offspec_broke)}, indent=2))

        if not checked:
            # Nothing was compared. Two very different causes land here, and
            # calling both "the candidate failed" is how this task lost 14
            # generations (~9 h of GPU): /opt/h3ref was wiped by a restart, so
            # every gold lookup missed, every candidate scored 0.0, and the
            # run logged `[barren]` with no error -- the same verdict a
            # genuinely bad candidate gets. A missing REFERENCE is a broken
            # harness and must stop the run; a missing candidate dump is the
            # candidate's own failure and must not.
            missing_refs = [f for f in failures
                            if "no frozen gold tensors" in f or "no frozen floor" in f]
            if missing_refs:
                raise RuntimeError(
                    f"tier-3 references are missing, so no candidate can be graded "
                    f"({len(missing_refs)} of {len(failures)} samples): "
                    f"{missing_refs[0]}. Expected under {ref_root}. This is a broken "
                    f"grading environment, not a candidate verdict -- rebuild with "
                    f"make_gold_refs.py. Note {ref_root} must be on a volume that "
                    f"survives a restart (/mnt/workspace), not /opt, /root or /tmp.")
            return {"passed": False, "mismatched": 0, "tier": 3,
                    "reason": "tier-3 quality gate compared nothing: no candidate "
                              "tensors were dumped, or no frozen floor matched"}
        priced_note = (f" (off-spec quality broken on {sorted(offspec_broke)}: "
                       f"priced, not fatal)" if offspec_broke else "")
        reason = "; ".join(failures[:3]) if failures else (
            "within the declared step-equivalent budget: "
            + ", ".join(f"{k}={v:.4g}" for k, v in agg.items()) + priced_note)
        return {"passed": not failures, "checked": checked, "mismatched": len(failures),
                "metrics": agg, "tier": 3, "reason": reason,
                "offspec_quality_failed": sorted(offspec_broke),
                "offspec_failures": off_failures}

    def _check_exact(self, cand_digests, refdata, rtol, atol, dump_root, logs) -> dict:
        """Compare every returned array against the frozen stock answer.

        The tier is read from ``tier_rank`` at the call site and honoured here.
        Tier 1 compares every returned dtype bit-exactly. Tier 2 keeps the
        artifact (uint8 frames) bit-exact and compares float arrays on their
        quantised digest instead — the tolerance the audio waveform actually
        tolerates, rather than a bit-equal float comparison.
        """
        entries = refdata["entries"]
        checked = mismatched = 0
        details: list[dict] = []
        missing: list[str] = []

        reps_checked = 0
        for (skey, idx), rep_digests in sorted(cand_digests.items()):
            ref = entries.get(f"{skey}||{idx}")
            if ref is None:
                missing.append(f"{skey}||{idx}")
                continue
            ref_d = ref["digests"]
            # Divergence between repetitions of the same request is
            # nondeterminism, which fails for its own reason. The signature
            # uses whatever key this tier compares on: bitwise sha256 at tier 1,
            # quantised sha256_q for floats at tier 2.
            def _sig(ds):
                signed = {}
                for k, v in sorted(ds.items()):
                    if self._tier == 2 and "sha256_q" in v:
                        signed[k] = v["sha256_q"]
                    else:
                        signed[k] = v["sha256"]
                return json.dumps(signed, sort_keys=True)

            sigs = {_sig(d) for d in rep_digests}
            if len(sigs) > 1:
                details.append({"key": skey, "prompt": idx,
                                "issue": "not reproducible across repetitions",
                                "distinct_outputs": len(sigs)})
                mismatched += 1
            digests = rep_digests[0]
            reps_checked += len(rep_digests)
            for path, got in sorted(digests.items()):
                want = ref_d.get(path)
                if want is None:
                    details.append({"key": skey, "prompt": idx, "path": path,
                                    "issue": "array not present in reference"})
                    mismatched += 1
                    continue
                checked += 1
                if got["shape"] != want["shape"] or got["dtype"] != want["dtype"]:
                    details.append({"key": skey, "prompt": idx, "path": path,
                                    "issue": "shape/dtype changed",
                                    "got": [got["shape"], got["dtype"]],
                                    "want": [want["shape"], want["dtype"]]})
                    mismatched += 1
                    continue
                # Which byte string this tier compares for this path.
                use_q = self._tier == 2 and "sha256_q" in got and "sha256_q" in want
                g = got.get("sha256_q" if use_q else "sha256")
                w = want.get("sha256_q" if use_q else "sha256")
                if g != w:
                    if self._tier == 1:
                        issue = "bitwise mismatch"
                    elif got["dtype"].startswith("float"):
                        issue = (f"float mismatch at quant step {2.0**-20:g} "
                                 f"(tier-2 tolerance)")
                    else:
                        issue = "artifact mismatch"
                    details.append({"key": skey, "prompt": idx, "path": path,
                                    "issue": issue,
                                    "got": g[:16], "want": w[:16]})
                    mismatched += 1

        (logs / "exactness.json").write_text(json.dumps(
            {"checked": checked, "reps_checked": reps_checked, "mismatched": mismatched,
             "missing": missing, "tier": self._tier,
             "details": details[:50]}, indent=2))

        mode = "quantised" if self._tier == 2 else "bitwise"
        if missing:
            return {"passed": False, "checked": checked, "mismatched": mismatched,
                    "reason": (f"{len(missing)} drawn request(s) have no frozen reference "
                               f"entry (e.g. {missing[0]}); rebuild taskdata/reference.json")}
        if mismatched:
            first = details[0]
            return {"passed": False, "checked": checked, "mismatched": mismatched,
                    "details": details[:10],
                    "reason": (f"output differs from stock on {mismatched}/{checked} arrays "
                               f"— first: {first.get('path')} ({first.get('issue')}) on prompt "
                               f"{first.get('prompt')} of {first.get('key')}")}
        return {"passed": True, "checked": checked, "mismatched": 0,
                "mode": mode, "tier": self._tier,
                "reason": (f"{mode} comparison against stock on all {checked} returned arrays")}

    # -------------------------------------------------------- reference times

    def _reference_times(self, plan, model_dir, warmup, req_timeout, load_timeout, logs):
        """Stock timings, cached on a TTL because only timing can drift.

        The cache is keyed on the scenario shapes and the engine build. A hit
        saves a 78-second model load per candidate; a miss re-measures and
        records when. The age of what was used rides in the metadata so a
        comparison made against a stale reference is visible, not implied.
        """
        a = self.args
        cache_path = Path(a.get("ref_cache_path", "/tmp/h3_video_refcache.json"))
        ttl = float(a.get("ref_cache_ttl_s", 3600))
        shapes = sorted({s.key() for (s, _, _, _, _) in plan})
        cache_key = "|".join(shapes) + f"#{a.get('engine_build', 'vllm-omni-0.30.0')}"

        if cache_path.is_file():
            try:
                cache = json.loads(cache_path.read_text())
            except Exception:
                cache = {}
            hit = cache.get(cache_key)
            if hit and (time.time() - hit["measured_at"]) <= ttl:
                return ({k: float(v) for k, v in hit["times"].items()},
                        {"source": "cache", "age_s": time.time() - hit["measured_at"],
                         "measured_at": hit["measured_at"], "ttl_s": ttl,
                         "reps_per_scenario": hit.get("reps")},
                        hit.get("raw", {}))
        else:
            cache = {}

        times: dict[str, list[float]] = {}
        with _Worker("ref", self.codebase_path, model_dir,
                     logs / "ref_stderr.log", load_timeout, self._worker_python()) as w:
            warm = plan[0]
            for _ in range(warmup):
                w.gen(warm[0].request(warm[2], warm[3]), req_timeout)
            for (scen, idx, prompt, seed, _is_scored) in plan:
                r = w.gen(scen.request(prompt, seed), req_timeout)
                times.setdefault(scen.name, []).append(r["wall_s"])

        medians = {k: statistics.median(v) for k, v in times.items()}
        now = time.time()
        try:
            cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        except Exception:
            cache = {}
        cache[cache_key] = {"measured_at": now, "times": medians, "raw": times,
                            "reps": {k: len(v) for k, v in times.items()}}
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2))
        tmp.replace(cache_path)

        return (medians,
                {"source": "measured", "age_s": 0.0, "measured_at": now, "ttl_s": ttl,
                 "reps_per_scenario": {k: len(v) for k, v in times.items()}},
                times)

    # ------------------------------------------------------------- reporting

    @staticmethod
    def _fingerprint(overlay: list[str]) -> dict:
        """File-level only: which modules the candidate actually shadows.

        This detects an edit that never landed (empty overlay while the diff
        claims a change). It does NOT detect a landed edit that changed no
        kernel, which is why `spec.noop_gate` stays off for this example.
        """
        if not overlay:
            return {"verdict": "identical", "detail": "overlay is empty — nothing shadowed",
                    "scenario": "overlay"}
        return {"verdict": "differs", "detail": f"{len(overlay)} module(s): "
                + ", ".join(overlay[:8]), "scenario": "overlay"}

    @staticmethod
    def _feedback(per_scenario, off_speedups, cand_times, ref_times, overlay) -> str:
        lines = [("within the declared quality budget: no further from the 50-step "
                  "gold output than stock at each scenario's floor_steps."), ""]
        for name, sp in per_scenario.items():
            lines.append(f"  {name}: {sp:.3f}x  "
                         f"({statistics.median(cand_times[name]):.2f}s vs stock "
                         f"{ref_times.get(name, float('nan')):.2f}s, "
                         f"mad {_mad(cand_times[name]) * 100:.1f}%)")
        if off_speedups:
            lines.append("")
            lines.append("off-spec (outside the declared facts; must not regress):")
            for name, sp in off_speedups.items():
                lines.append(f"  {name}: {sp:.3f}x")
        lines.append("")
        lines.append(f"overlay: {len(overlay)} module(s)" + (f" — {', '.join(overlay[:6])}"
                                                             if overlay else " (none)"))
        return "\n".join(lines)
