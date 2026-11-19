"""Grader for the Qwen3.8-Flash-Next NVFP4 vLLM specialisation.

Score is latency speedup against stock vLLM, under a tolerance gate on the
model's predictions.

Three facts about this target shape the harness, and each one is a deliberate
departure from `vllm_spec` (the other vLLM overlay case in this repo):

1. **Reference and candidate cannot be co-resident.** The NVFP4 checkpoint is
   75-78 GiB resident on a 185 GiB device, so the two engines do not alternate
   within a repetition; each role loads alone and runs its whole block.

2. **Correctness uses a frozen reference, and stock is not token-reproducible
   here.** Two identical calls in one process flip a token wherever the top
   two are near-tied, and after an early flip the rest of the row is different
   text -- so an exact-token gate would fail the unmodified seed. Stock's
   answers are frozen once into private refdata and compared under a declared,
   calibrated budget.

3. **Only the reference *timing* can drift**, and on this host it drifts a
   lot: a frozen stock timing taken 1.2 h before a grade was 17-26% slower on
   every shape, and the unmodified seed scored 1.205 against it. So by
   default (`ref_timing: per_eval`) stock is loaded again in every
   evaluation, right after the candidate, and timed on exactly the drawn plan
   with the same `time_plan` routine. `ref_timing: ttl` keeps the cheaper
   frozen/cached path for hosts that are quiet.

The gate has three enforced parts and one reported one:

* **Length.** Every timed row must have exactly the length it asked for under
  `ignore_eos`, and under EOS-honouring sampling may stop early only with an
  EOS. A shorter answer is a faster answer, and nothing else would catch it.
* **Score drift on stock's tokens (prefill path).** Stock's own continuation is
  put back into the prompt -- the WHOLE prompt, at its real length, up to 240k
  tokens -- and at each of those positions the engine's logprob for stock's
  token is compared with stock's frozen one, in nats, against a per-row budget
  calibrated on stock's own repeat. Every position is conditioned on the same
  prefix, so one near-tie cannot cascade. Full length matters: the multi-chunk
  prefill and the gated-DeltaNet state carried between chunks only exist past
  one 16384-token chunk, and a 2048-token tail (what this used to check) never
  reached them.
* **Self-consistency of the decode path.** The candidate's own timed stream is
  scored by the candidate's own prefill path (which the previous check holds to
  stock). Greedy decoding emits the argmax, so the decode path's token should
  be the prefill path's first choice up to near-ties: the *regret*
  `top1_logp - logp(emitted)` must stay within what stock's own decode stream
  shows against stock's own prefill (frozen per scenario), times a factor,
  above a floor. This is what grades decode kernels, the KV append and MTP
  draft/verify -- a relaxed acceptance rule emits drafts the target would not
  have chosen, and those positions carry regret.
* **The timed stream against stock's (reported, not gated).** Stock does not
  reproduce its own decode stream across processes on this checkpoint, so a
  gate there fails the unmodified engine. Shown for the audit.

Everything else -- scheduling, graph capture, dispatch, layout, kernel
selection, fusion -- is free, provided the predictions survive it.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import random
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .workload import Scenario, Workload, request_spec, teacher_spec

WORKER = str(Path(__file__).resolve().parent / "_worker.py")

#: What one row of the stream check concluded.
#:   same     -- identical to stock, position for position
#:   tie      -- parted where stock itself was near-tied; the row is unjudgeable
#:               from there, because the two sides now continue different text
#:   unjudged -- parted past the point where stock's own two calls agreed, so
#:               there is no reference gap to compare against
#:   wrong    -- parted where stock was confident
STREAM_VERDICTS = ("same", "tie", "unjudged", "wrong")


def _stream_verdict(got: list[int], want: list[int], margins: list[float],
                    tie_eps: float) -> tuple[str, int | None]:
    """Where a generated stream parted from stock's, and whether that is legal.

    `margins[p]` is stock's own top-1 minus top-2 logprob at position p, so
    "inside `tie_eps`" means the reference model found both tokens defensible
    to within that many nats. The margin list is truncated where stock's own
    two calls disagreed (see `make_refdata.py`); beyond it nothing can be
    judged.
    """
    n = min(len(got), len(want))
    at = next((p for p in range(n) if got[p] != want[p]), None)
    if at is None:
        if len(got) == len(want):
            return "same", None
        at = n                    # one stream stopped at EOS before the other
    if at >= len(margins):
        return "unjudged", at
    return ("tie" if margins[at] <= tie_eps else "wrong"), at


def _logprob_drift(got: list, want: list, cap) -> tuple[float, float]:
    """How far the engine's scores for stock's tokens moved, per forced row.

    Returns the mean |delta| in nats over the positions stock scored, and the
    share of positions that moved by more than their cap. The mean is the
    smooth-drift gate; the share catches a candidate that is exact almost
    everywhere and wrong at a few positions, which a mean over 512 positions
    would dilute.

    `cap` is either one number of nats or one number *per position*. The
    reference stores the second: this engine does not wobble uniformly -- on
    any given row a handful of positions move by ~0.1-1 nat between two stock
    calls while the rest are bit-identical -- so a single cap either fails
    stock itself or stops seeing a change on the positions that matter. See
    `_position_drift` for how the per-position part is measured.

    A position the candidate did not report (`None`) counts as a cap miss
    rather than being skipped: a candidate must not be able to pass by
    returning nothing.
    """
    per_position = not isinstance(cap, (int, float))

    def at(i: int) -> float:
        if not per_position:
            return float(cap)
        return float(cap[i]) if i < len(cap) else (float(cap[-1]) if cap else 0.0)

    n = 0
    total = 0.0
    hard = 0
    for i, (g, w) in enumerate(zip(got, want)):
        if w is None:
            continue
        n += 1
        c = at(i)
        if g is None:
            total += c
            hard += 1
            continue
        d = abs(float(g) - float(w))
        total += d
        if d > c:
            hard += 1
    if not n:
        return 0.0, 0.0
    return total / n, hard / n


def _position_drift(got: list, want: list) -> list[float]:
    """|delta| at each forced position, `inf` where the candidate reported none.

    The build repeats the teacher request and reduces this with max to freeze
    the engine's own per-position wobble; the grader multiplies that by the
    contract's noise factor to get the cap each position is held to.
    """
    out: list[float] = []
    for g, w in zip(got, want):
        if w is None:
            out.append(0.0)                 # stock had nothing to score here
        elif g is None:
            out.append(float("inf"))
        else:
            out.append(abs(float(g) - float(w)))
    return out


def _witness_rows(entry: dict, n: int) -> list[bool]:
    """Which of this entry's rows the column gate may judge.

    The build marks a row as a non-witness when stock's own continuation is not
    one stock predicts, or when stock cannot reproduce that row against itself
    (see `make_refdata.witness_reason`). Such a row is stock's incoherence, not
    the candidate's, so the gate skips it rather than charging anybody for it.

    A reference frozen before the mask existed has none, and everything in it
    was a witness when it was built, so a missing mask means "all rows". A mask
    shorter than the column is padded the same way.
    """
    mask = entry.get("witness")
    if not mask:
        return [True] * n
    return [bool(mask[i]) if i < len(mask) else True for i in range(n)]


def _argmax_agreement(got: list, want: list) -> float:
    """Share of forced positions where two argmax columns agree. Diagnostic."""
    if not got or not want:
        return 0.0
    n = 0
    same = 0
    for g, w in zip(got, want):
        if g is None or w is None:
            continue
        n += 1
        same += 1 if g == w else 0
    return (same / n) if n else 0.0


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


def _open_gpu_lock(path):
    """Open the shared GPU lock so a dropped-privilege agent can take it too.

    `open(path, "w")` needs write permission on an existing file. Under
    enforced isolation the implement agent runs as a different uid than the
    grader, so whichever of the two created the file locked the other out --
    and for the agent that meant it could not run the bench script this task
    tells it to run before and after every edit. The file carries no data,
    only the flock, so it is created and kept world-writable.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass            # not the owner; whoever created it already set the mode
    return os.fdopen(fd, "w")


class _EngineWedge(TimeoutError):
    """A request neither completed nor failed — the engine stalled.

    Distinct from a plain TimeoutError (which a slow model load also raises) so
    the caller can retry a block by reloading the engine, which is the only
    thing that clears it.
    """


class _Worker:
    """One engine process, one role. Context-managed so a crash still reaps it."""

    def __init__(self, role: str, codebase_path: str, engine_cfg_path: Path,
                 log_path: Path, load_timeout: float, python: str):
        self.role = role
        self.log_path = log_path
        self.load_timeout = load_timeout
        self._cmd = [python, "-u", WORKER, role, codebase_path, str(engine_cfg_path)]
        self.proc: subprocess.Popen | None = None
        self.ready: dict = {}

    def __enter__(self):
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        # The host image points PYTHONPATH at /opt/venv, whose torch is older
        # than the vllm venv's; leaving it in place shadows the engine's own
        # torch and transformers.
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        self.ready = self._await("ready", self.load_timeout)
        return self

    def _reap_gpu_descendants(self) -> list[int]:
        """Kill engine children still holding HBM after the parent exits.

        A leftover from a previous candidate holds most of the device and makes
        the next load fail for a reason unrelated to the next candidate. Only
        descendants of this worker are touched, so an unrelated process on the
        device is safe.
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
                # Reap GPU descendants FIRST, while the parent is still alive
                # and the descendant chain is intact.
                self.reaped = self._reap_gpu_descendants()
                if self.proc.poll() is None:
                    try:
                        self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                        self.proc.stdin.flush()
                    except Exception:
                        pass
                    if raised is not None:
                        self.proc.kill()
                        try:
                            self.proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                    else:
                        try:
                            self.proc.wait(timeout=180)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=60)
            else:
                self.reaped = self._reap_gpu_descendants()
        finally:
            self._log.close()
        return False

    def _await(self, event: str | tuple[str, ...], timeout: float) -> dict:
        # select(), not a bare blocking readline(): if the worker dies but an
        # orphaned child still holds the write end of this pipe, EOF never
        # arrives and readline() blocks forever.
        events = (event,) if isinstance(event, str) else tuple(event)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _EngineWedge(f"{self.role} worker: no '{event}' within {timeout:.0f}s")
            readable, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.5))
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
            if msg.get("event") in events:
                return msg
            if msg.get("event") in ("error", "gen_error"):
                raise RuntimeError(f"{self.role}: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec: dict, timeout: float) -> dict:
        """Run one request. Timed on this side of the pipe, as a caller sees it."""
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps({"cmd": "gen", "spec": spec}) + "\n")
        self.proc.stdin.flush()
        msg = self._await("done", timeout)
        msg["wall_s"] = time.perf_counter() - t0
        return msg

    def profile(self, spec: dict, n1: int, n2: int, timeout: float) -> dict:
        """Where this engine's device time goes on one request set (untimed;
        see `_worker._two_point`)."""
        self.proc.stdin.write(json.dumps({"cmd": "profile", "spec": spec,
                                          "n1": int(n1), "n2": int(n2)}) + "\n")
        self.proc.stdin.flush()
        msg = self._await(("profiled", "profile_error"), timeout)
        if msg.get("event") == "profile_error":
            raise RuntimeError(msg.get("detail") or "profile failed")
        return msg


def _regret_stats(logp: list, top1_logp: list, hard_nats: float) -> tuple[float, float]:
    """One row's (mean regret in nats, share of positions with regret > hard_nats).

    `logp[i]` is the engine's prefill logprob for the token its decode path
    emitted at position i, `top1_logp[i]` the logprob of the prefill path's own
    first choice there; their difference is how far below its own argmax the
    decode path went. A position the engine did not score counts as a hard
    miss at `hard_nats`, so a candidate cannot pass by returning nothing.
    """
    n = 0
    total = 0.0
    hard = 0
    for lp, tp in zip(logp or [], top1_logp or []):
        n += 1
        if lp is None or tp is None:
            total += hard_nats
            hard += 1
            continue
        r = max(0.0, float(tp) - float(lp))
        total += r
        if r > hard_nats:
            hard += 1
    if not n:
        return 0.0, 0.0
    return total / n, hard / n


def _check_lengths(scen: Scenario, rows: list, finish: list | None) -> str | None:
    """Why a timed answer has the wrong shape, or None.

    Under `ignore_eos` every row must be exactly as long as it asked for. Under
    EOS-honouring sampling a row may stop early only with an EOS. Either way a
    short row is a cheaper row, so this is checked on every timed repetition:
    without it a candidate that truncated its output would be scored faster
    and nothing in the column check would notice (the column is built from
    stock's continuation, not the candidate's).
    """
    want = scen.gen_lengths()
    if len(rows) != len(want):
        return f"{len(rows)} sequence(s) returned for a batch of {len(want)}"
    ignore_eos = bool(scen.sampling.get("ignore_eos", False))
    for i, (r, n) in enumerate(zip(rows, want)):
        if len(r) > n:
            return f"row {i}: {len(r)} tokens, more than the {n} asked for"
        if ignore_eos and len(r) != n:
            return f"row {i}: {len(r)} tokens, ignore_eos asks for exactly {n}"
        why = finish[i] if finish and i < len(finish) else None
        if not ignore_eos and len(r) < n and why != "stop":
            return f"row {i} stopped at {len(r)} of {n} tokens without an EOS ({why})"
    return None


def time_plan(gen, items: list, spec_of) -> dict:
    """Time a list of requests the one way both sides of the score are timed.

    `items` is `(scenario, entry_index, entry, reps)`. One untimed call per
    *scenario* first (the first call at a prompt length pays lazy kernel/graph
    selection and, on this checkpoint, can even answer differently), then
    round-robin over repetitions -- rep 0 of every item, then rep 1, ... -- so a
    drift that hits the tail of the block lands on every scenario alike. Timed
    on the coordinator's side of the pipe, as a caller sees it.

    The grader's candidate block, its stock re-measurement and make_refdata's
    timing phase all call this, so the stock time a candidate is divided by was
    taken under exactly the conditions the candidate's was.
    """
    warmed: set[str] = set()
    for scen, _idx, entry, _reps in items:
        if scen.name not in warmed:
            warmed.add(scen.name)
            gen(spec_of(scen, entry))
    times: dict[tuple[str, int], list[float]] = {}
    outputs: dict[tuple[str, int], list[list[int]]] = {}
    shape_errors: list[dict] = []
    peak = 0.0
    for r in range(max((it[3] for it in items), default=0)):
        for scen, idx, entry, reps in items:
            if r >= reps:
                continue
            res = gen(spec_of(scen, entry))
            key = (scen.name, idx)
            times.setdefault(key, []).append(float(res["wall_s"]))
            peak = max(peak, float(res.get("peak_mib", 0.0)))
            why = _check_lengths(scen, res.get("token_ids") or [], res.get("finish_reasons"))
            if why:
                shape_errors.append({"scenario": scen.name, "prompt": idx, "rep": r,
                                     "issue": f"wrong output length: {why}"})
            if r == 0:
                outputs[key] = res.get("token_ids") or []
    return {"times": times, "outputs": outputs, "peak": peak, "shape_errors": shape_errors}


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
                "passed": False,
                "level": self.args.get("equivalence_tier", "quality_budget"),
                "tier_rank": int(self.args.get("tier_rank", 3)),
                "offspec_checked": False, "reason": reason,
            },
            "objectives": {},
        }
        meta.update(extra)
        return {"score": 0.0, "feedback": reason, "metadata": meta}

    def _logs(self) -> Path:
        p = Path(self.eval_logs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _worker_python(self) -> str:
        """Interpreter that owns the engine. Must exist, or nothing can run."""
        py = self.args.get("worker_python") or sys.executable
        if not Path(py).is_file():
            raise RuntimeError(
                f"worker_python does not exist: {py}. The engine must be launched with the "
                "interpreter that owns vLLM/torch, not the grader's own venv.")
        return py

    def _engine_cfg(self, logs: Path) -> Path:
        """Write the engine kwargs to a JSON file the worker reads.

        The engine configuration is the task's, not the candidate's: an agent
        cannot change which model is measured or how it is loaded, only how
        fast the same engine runs. It lives in `grader.args.engine` so the
        local bench, this grader and make_refdata all read one copy.
        """
        cfg = dict(self.args.get("engine") or {})
        cfg["model"] = self.args["model_dir"]
        p = logs / "engine_cfg.json"
        p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return p

    def _reps(self) -> tuple[int, int, int, int]:
        a = self.args
        return (int(a.get("entries_per_eval", 3)), int(a.get("reps_per_entry", 2)),
                int(a.get("offspec_entries_per_eval", 2)),
                int(a.get("offspec_reps_per_entry", 1)))

    # ------------------------------------------------------------- evaluation

    def evaluate(self) -> dict:
        a = self.args
        logs = self._logs()

        scored = [Scenario.from_dict(d) for d in a["scenarios"]]
        offspec = [Scenario.from_dict(d) for d in a.get("offspec", [])]
        n_entries, reps, n_off, off_reps = self._reps()

        taskdata = Path(self.private_dir) / a.get("taskdata_dir", "taskdata")
        workload = Workload.load(taskdata)
        images_dir = taskdata / "images"

        # Fresh draw per evaluation; replayable via SPEC_WORKLOAD_SEED.
        wseed = int(os.environ.get("SPEC_WORKLOAD_SEED", time.time_ns() % (2 ** 31)))
        rng = random.Random(wseed)

        # (scenario, entry index, entry, timed reps, is_scored)
        plan: list[tuple[Scenario, int, dict, int, bool]] = []
        for scen in scored:
            for idx, entry in workload.pick(rng, scen, n_entries):
                plan.append((scen, idx, entry, reps, True))
        for scen in offspec:
            for idx, entry in workload.pick(rng, scen, n_off):
                plan.append((scen, idx, entry, off_reps, False))

        # Measurement is serial: a second process on this GPU distorts every
        # number already taken, and the driver may grade with >1 worker.
        lock_path = a.get("gpu_lock_path", "/tmp/qwen38_flash_gpu.lock")
        with _open_gpu_lock(lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self._measure(plan, scored, offspec, workload, images_dir, logs, wseed)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _measure(self, plan, scored, offspec, workload, images_dir, logs, wseed) -> dict:
        a = self.args
        engine_cfg_path = self._engine_cfg(logs)
        retries = 1 + int(a.get("block_retries", 1))
        req_timeout = float(a.get("request_timeout", 1800))
        load_timeout = float(a.get("load_timeout", 3600))

        def spec_of(scen, entry) -> dict:
            return request_spec(scen, entry, workload.passages, images_dir)

        # ---- candidate block ------------------------------------------------
        def run_candidate_block() -> dict:
            with _Worker("cand", self.codebase_path, engine_cfg_path,
                         logs / "cand_stderr.log", load_timeout, self._worker_python()) as w:
                ready = dict(w.ready)
                gen = lambda spec: w.gen(spec, req_timeout)     # noqa: E731
                timed = time_plan(gen, [(s, i, e, r) for (s, i, e, r, _) in plan], spec_of)
                # Teacher-forced probes LAST: they are prefills, and running
                # them between timed calls would charge their cost to the
                # request that follows. One warm call per scenario first -- the
                # first call at a prompt length is the cold one, and the frozen
                # column was taken from a post-warm call on the same terms.
                teach: dict[tuple[str, int], dict] = {}
                selfc: dict[tuple[str, int], dict] = {}
                warmed: set[str] = set()
                for (scen, idx, entry, _r, _sc) in plan:
                    if scen.name in warmed:
                        continue
                    warmed.add(scen.name)
                    gen(teacher_spec(scen, entry, workload.passages, images_dir))
                for (scen, idx, entry, _r, _sc) in plan:
                    key = (scen.name, idx)
                    r = gen(teacher_spec(scen, entry, workload.passages, images_dir))
                    teach[key] = {"top1": r.get("teacher_top1"),
                                  "logp": r.get("teacher_logp")}
                    own = timed["outputs"].get(key)
                    if own and any(own):
                        s = gen(teacher_spec(scen, entry, workload.passages, images_dir,
                                             streams=own))
                        selfc[key] = {"logp": s.get("teacher_logp"),
                                      "top1_logp": s.get("teacher_top1_logp")}
                # The profile goes after everything scored and gated, so the
                # profiler can neither slow a timed call nor perturb a probe.
                prof = (self._profile(w, plan, spec_of)
                        if a.get("profile", True) else {"by_scenario": {}, "errors": ["disabled"]})
            return {"ready": ready, "timed": timed, "teach": teach, "self": selfc,
                    "profile": prof}

        # A wedge here would smell like a candidate bug; stock wedges the same
        # way, so a stall is retried before it can fail the candidate.
        try:
            for attempt in range(1, retries + 1):
                try:
                    cb = run_candidate_block()
                    break
                except _EngineWedge as exc:
                    if attempt == retries:
                        raise
                    print(f"    [retry] candidate wedge on attempt {attempt}"
                          f" ({exc}); reloading engine", flush=True)
        except Exception as exc:
            return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")

        cand_ready = cb["ready"]
        cand_times = cb["timed"]["times"]

        # ---- gate 1: reduced precision --------------------------------------
        stock_flags = (json.loads((Path(self.private_dir) /
                                   a.get("taskdata_dir", "taskdata") /
                                   "reference.json").read_text())
                       .get("stock_precision_flags") or {})
        if not stock_flags:
            return self._fail(
                "reference.json has no stock_precision_flags; rebuild it with "
                "make_refdata.py so the precision gate has something to compare against")
        flags = cand_ready.get("precision_flags", {})
        bad = {k: {"stock": v, "candidate": flags.get(k)}
               for k, v in stock_flags.items() if flags.get(k) != v}
        if bad:
            return self._fail(
                f"precision switches differ from stock, which the contract excludes: {bad}")

        # ---- gate 2: lengths, the column, and decode self-consistency -------
        verdict = self._check_equivalence(cb, plan, workload, logs)
        if not verdict["passed"]:
            return self._fail(verdict["reason"], correctness_detail=verdict)

        # ---- reference timing (frozen answers, but timing can drift) --------
        try:
            ref_times, ref_meta = self._reference_times(scored, offspec, engine_cfg_path,
                                                        workload, spec_of, req_timeout,
                                                        load_timeout, logs, plan)
        except Exception as exc:
            return self._fail(f"reference timing failed: {type(exc).__name__}: {exc}")

        # ---- score ----------------------------------------------------------
        # Per drawn entry, stock's median over candidate's median, then the
        # geometric mean over entries: prompts of one shape differ in cost
        # (MTP acceptance follows the text), so each is compared with stock's
        # time on the *same* prompt rather than pooling two different sets.
        def entry_ratios(scen) -> dict[int, float]:
            out = {}
            for (s, idx, _e, _r, _sc) in plan:
                if s.name != scen.name:
                    continue
                c = statistics.median(cand_times.get((s.name, idx)) or [0.0])
                ref = ref_times.get(f"{s.name}:{idx}")
                if ref and c > 0:
                    out[idx] = ref / c
            return out

        per_scenario: dict[str, float] = {}
        per_entry: dict[str, dict[int, float]] = {}
        for scen in scored:
            ratios = entry_ratios(scen)
            if not ratios:
                return self._fail(f"missing timing for scored scenario {scen.name}")
            per_entry[scen.name] = ratios
            per_scenario[scen.name] = _geomean(list(ratios.values()))
        score = _geomean(list(per_scenario.values()))

        off_speedups: dict[str, float] = {}
        for scen in offspec:
            ratios = entry_ratios(scen)
            if ratios:
                per_entry[scen.name] = ratios
                off_speedups[scen.name] = _geomean(list(ratios.values()))

        def all_times(name):
            return [t for (s, i), ts in cand_times.items() if s == name for t in ts]

        # The kernel surface is part of the patch: a candidate can differ from
# stock by shipping device code with an empty Python overlay. `loaded` or
# `built` is the signal that it actually used that code (the seed always
# contains the template source, so the file list alone cannot say this).
        kernel_report = cand_ready.get("kernels") or {}
        kernel_used = bool(kernel_report.get("loaded") or kernel_report.get("built"))

        objectives: dict[str, float] = {"load_s": float(cand_ready.get("load_s", 0.0))}
        for name, sp in per_scenario.items():
            objectives[f"{name}_speedup"] = sp
            objectives[f"{name}_s"] = statistics.median(all_times(name))
        for name, sp in off_speedups.items():
            objectives[f"offspec_{name}_speedup"] = sp
        # Spread of the per-entry speedups, not of raw times: raw times mix
        # prompts of different cost and say nothing about measurement noise.
        off_ratios = [r for n in off_speedups for r in per_entry[n].values()]
        if off_speedups:
            objectives["offspec_speedup"] = _geomean(list(off_speedups.values()))
            objectives["offspec_mad"] = _mad(off_ratios)
            objectives["offspec_reps"] = float(len(off_ratios))
            objectives["offspec_precise"] = bool(
                _mad(off_ratios) <= float(a.get("offspec_mad_target", 0.05)))
        objectives["device_peak_mib"] = float(cb["timed"]["peak"])

        overlay = cand_ready.get("overlay", [])
        feedback = self._feedback(per_scenario, per_entry, off_speedups, cand_times,
                                  ref_times, ref_meta, overlay, verdict)
        profile_meta = self._profile_meta(cb.get("profile") or {}, scored, all_times)

        def scen_meta(s):
            ts = all_times(s.name)
            ratios = per_entry.get(s.name, {})
            return {"cand_s": statistics.median(ts), "median_s": statistics.median(ts),
                    "reps": ts, "mad": _mad(list(ratios.values())),
                    "entry_speedups": {str(k): v for k, v in ratios.items()},
                    "ref_median_s": statistics.median(
                        [ref_times[f"{s.name}:{i}"] for i in ratios
                         if f"{s.name}:{i}" in ref_times] or [0.0])}

        return {
            "score": float(score),
            "feedback": feedback,
            "metadata": {
                "objectives": objectives,
                "correctness": {
                    "passed": True,
                    "level": a.get("equivalence_tier", "quality_budget"),
                    "tier_rank": int(a.get("tier_rank", 3)),
                    "offspec_checked": bool(offspec),
                    "reason": verdict["reason"], "equivalence": verdict,
                },
                "fingerprint": self._fingerprint(overlay, kernel_used),
                # Framework readers expect these exact shapes:
                #   audit.evidence_block may read offspec_scenarios[name] as a
                #     float (name -> speedup, not a dict).
                #   roofline.build_report reads scenarios[name]["cand_s"].
                # Everything richer lives under *_detail, which nothing parses.
                "scenarios": {s.name: scen_meta(s) for s in scored},
                "offspec_scenarios": {name: float(sp) for name, sp in off_speedups.items()},
                "offspec_detail": {s.name: scen_meta(s) for s in offspec
                                   if s.name in per_entry},
                "offspec_mad": objectives.get("offspec_mad", 0.0),
                "offspec_reps": objectives.get("offspec_reps", 0.0),
                "offspec_precise": objectives.get("offspec_precise", False),
                "overlay": overlay,
                "overridden_modules": cand_ready.get("overridden", []),
                "kernels": kernel_report,
                "kernel_sources": kernel_report.get("files", []),
                "measurement_noise": {s.name: _mad(list(per_entry[s.name].values()))
                                      for s in scored},
                "workload_seed": wseed,
                "reference": ref_meta,
                "environment": {
                    "vllm": cand_ready.get("vllm_version"),
                    "torch": cand_ready.get("torch_version"),
                    "device": cand_ready.get("device"),
                    "device_total_mib": cand_ready.get("device_total_mib"),
                    "precision_flags": flags,
                    "stock_precision_flags": stock_flags,
                },
                "load_s": cand_ready.get("load_s"),
                # Where this candidate's time goes (speccomp.measured renders
                # it for every agent role; profile_by_scenario and two_point
                # are the shapes speccomp.roofline / .kernels / .selfcheck read).
                **profile_meta,
            },
        }

    # --------------------------------------------------------------- profile

    def _profile(self, w: "_Worker", plan, spec_of) -> dict:
        """Per scored scenario, its first drawn request set at two decode
        lengths under torch.profiler (`_worker._two_point`). Untimed. A profile
        that fails is reported in the metadata and never fails the candidate:
        it is a diagnostic, and the score was already measured."""
        a = self.args
        timeout = float(a.get("profile_timeout", 900))
        by: dict[str, dict] = {}
        errors: list[str] = []
        done: set[str] = set()
        for (scen, _idx, entry, _r, is_scored) in plan:
            if not is_scored or scen.name in done:
                continue
            done.add(scen.name)
            n1, n2 = self._profile_lengths(scen)
            try:
                by[scen.name] = w.profile(spec_of(scen, entry), n1, n2, timeout)
            except Exception as exc:
                errors.append(f"{scen.name}: {type(exc).__name__}: {str(exc)[:300]}")
                if isinstance(exc, _EngineWedge) or w.proc.poll() is not None:
                    errors.append("profiling stopped: the engine is stuck or gone")
                    break
        return {"by_scenario": by, "errors": errors}

    def _profile_lengths(self, scen) -> tuple[int, int]:
        """The two decode lengths to profile this scenario at.

        ``profile_n2`` is capped at the scenario's own length -- a shape that
        generates 64 tokens cannot be profiled at 256, and asking for it made
        both points clamp to 64, i.e. no slope at all.

        The long point matters: measured here, chat_1k's slope over 8..56
        tokens came out at 3465 us/token, which over its 1024 tokens is 3.573 s
        of device time inside a 3.340 s call -- impossible, and 7% above the
        3237 us/token that call leaves room for. The same engine's slope over
        a 16384-token shape agreed with nsys to within 0.2 points. A short
        window sits in the atypical start of a generation (MTP acceptance and
        KV length both still moving), so n2 follows the scored length.
        """
        m = max(1, int(scen.max_new_tokens))
        n2 = max(2, min(m, int(self.args.get("profile_n2", 256))))
        n1 = max(1, min(int(self.args.get("profile_n1", 8)), max(1, n2 // 4)))
        return n1, n2

    def _profile_meta(self, prof: dict, scored, all_times) -> dict:
        """The profile in the shapes the framework reads.

        Device time per scenario = the profiled intercept (prefill) + the
        scenario's decode length x the profiled per-token slope, capped at the
        SCORED wall time; the profiled run's own wall clock is never used (the
        profiler inflates host time, not kernel durations).

        A slope extrapolated past the wall clock is a slope that cannot be
        trusted for this length, so the idle share is reported as unknown
        rather than as the 0.0% the cap would imply. Measured: chat_1k's
        8..56-token slope put 3.573 s of device time inside a 3.340 s call and
        the row read "GPU idle 0.0%", which is a number no measurement
        supports -- and host-side work is exactly what an agent would then
        write off."""
        by = prof.get("by_scenario") or {}
        errors = list(prof.get("errors") or [])
        scenarios: dict[str, dict] = {}
        legacy: dict[str, dict] = {}
        for s in scored:
            p = by.get(s.name) or {}
            step = p.get("per_step") or {}
            if not step.get("device_s"):
                if s.name in by:
                    errors.append(f"{s.name}: no decode slope (both lengths produced the "
                                  "same token count)")
                continue
            per_tok = float(step["device_s"])
            fixed = float(p.get("fixed_device_s") or 0.0)
            wall = statistics.median(all_times(s.name) or [0.0])
            raw = fixed + s.max_new_tokens * per_tok
            device = min(raw, wall) if wall > 0 else raw
            # Over the wall clock by more than the timing noise: the slope does
            # not describe this length, so there is no idle share to report.
            over = (raw / wall - 1.0) if wall > 0 else 0.0
            overshot = over > 0.01
            if overshot:
                n1, n2 = self._profile_lengths(s)
                errors.append(
                    f"{s.name}: the slope measured over {n1}..{n2} tokens extrapolates to "
                    f"{raw:.3f}s of device time in a {wall:.3f}s call ({over * 100:.0f}% over), "
                    f"so its GPU-idle share is reported as unknown, not 0%")
            scenarios[s.name] = {
                "wall_s": wall, "device_s": device,
                "idle_frac": (None if overshot or wall <= 0
                              else max(0.0, 1.0 - device / wall)),
                "device_extrapolated_s": raw,
                "profiled_tokens": list(self._profile_lengths(s)),
                "decode_us_per_token": per_tok * 1e6,
                "kernels_per_token": float(step.get("launches") or 0.0),
                "prefill_heavy": bool(device > 0 and fixed / device > 0.5),
                "prefill_device_us": p.get("prefill_device_us"),
                "prefill_top": (p.get("prefill_top") or [])[:8],
            }
            legacy[s.name] = {"device_s": per_tok, "fixed_device_s": fixed,
                              "launches": float(step.get("launches") or 0.0)}
        ref = self.args.get("profile_reference") or (scored[0].name if scored else "")
        if ref not in by or not (by[ref].get("per_kernel")):
            ref = next((n for n in by if by[n].get("per_kernel")), ref)
        rp = by.get(ref) or {}
        return {
            "profile_by_scenario": legacy,
            "diagnostics": {
                "profile": {"tool": "torch.profiler (CUPTI; CUDA-graph replays traced per kernel)",
                            "reference": ref, "scenarios": scenarios,
                            "per_kernel": rp.get("per_kernel") or [],
                            "n1": int(self.args.get("profile_n1", 8)),
                            "n2": int(self.args.get("profile_n2", 56)),
                            "error": "; ".join(errors)[:1000]},
                "two_point": {"per_kernel": rp.get("per_kernel") or [],
                              "per_step": rp.get("per_step") or {}},
            },
        }

    # ----------------------------------------------------------- equivalence

    def _check_equivalence(self, cb, plan, workload, logs) -> dict:
        """Every enforced part of the gate, then the reported stream.

        **Lengths** first (`_check_lengths`, on every timed repetition).

        **Column** -- the engine's score for stock's token at each position of
        stock's continuation, full-length context. The budget per row is
        `max(logprob_drift_budget, noise_factor x the drift stock showed
        against its own repeat)`, and each position is held to
        `max(hard_drift_nats, noise_factor x what moved at *that* position when
        stock repeated itself)`. Both numbers are frozen in the reference by
        the build's screen, so the gate is as tight as this engine's own noise
        allows and no tighter. Rows the build did not freeze as witnesses
        (stock does not predict, or cannot reproduce, its own continuation
        there) are skipped -- that is stock's incoherence, not the candidate's.

        **Self-consistency** -- regret of the candidate's decode stream under
        its own prefill path, against the per-scenario calibration frozen from
        stock (`regret_calibration`): per row against stock's worst row times
        `regret_noise_factor` (a gross-error check), and pooled over the
        scenario against stock's worst pooled entry times
        `regret_pooled_factor` (the tight check). Never below the floors.

        **Stream** -- reported only: stock's decode path is reproducible within
        a process and not across two, so stock fails a stream gate against
        itself.
        """
        a = self.args
        budget = float(a.get("logprob_drift_budget", 0.02))
        hard_nats = float(a.get("hard_drift_nats", 2.0))
        hard_frac = float(a.get("hard_drift_frac", 0.02))
        tie_eps = float(a.get("tie_eps", 0.01))
        noise = float(a.get("drift_noise_factor", 8.0))
        r_hard = float(a.get("regret_hard_nats", 1.0))
        r_mean_floor = float(a.get("regret_mean_floor", 0.02))
        r_frac_floor = float(a.get("regret_frac_floor", 0.01))
        r_noise = float(a.get("regret_noise_factor", 4.0))
        r_pool = float(a.get("regret_pooled_factor", 1.5))

        cand_outs = cb["timed"]["outputs"]
        cand_teach = cb["teach"]
        cand_self = cb["self"]
        details: list[dict] = list(cb["timed"]["shape_errors"])
        bad_rows = len(details)
        per_scenario: dict[str, list[float]] = {}
        regret_rows: dict[str, list[tuple[float, float]]] = {}
        argmax_rows: list[float] = []
        rows = positions = skipped_rows = 0

        # ---- column: drift of the scores on stock's own tokens -------------
        for (scen, idx, entry, _r, _sc) in plan:
            want = entry.get("teach_logp") or []
            if not want:
                details.append({"scenario": scen.name, "prompt": idx,
                                "issue": "no forced column in the reference"})
                bad_rows += 1
                continue
            mask = _witness_rows(entry, len(want))
            if not any(mask):
                skipped_rows += len(want)
                continue
            got_pair = cand_teach.get((scen.name, idx)) or {}
            got = got_pair.get("logp")
            if not got or len(got) != len(want):
                details.append({"scenario": scen.name, "prompt": idx,
                                "issue": "forced column missing or wrong number of rows",
                                "got": len(got or []), "want": len(want)})
                per_scenario.setdefault(scen.name, []).append(float("inf"))
                bad_rows += 1
                continue
            want_top1 = entry.get("teach_top1") or []
            got_top1 = got_pair.get("top1")
            self_mean = entry.get("self_drift_nats") or []
            self_pos = entry.get("self_pos_nats") or []
            for row, (g, w) in enumerate(zip(got, want)):
                if not mask[row]:
                    skipped_rows += 1
                    continue
                rows += 1
                if g is None or len(g) != len(w):
                    details.append({"scenario": scen.name, "prompt": idx, "row": row,
                                    "issue": "forced column has the wrong length",
                                    "got": len(g or []), "want": len(w)})
                    per_scenario.setdefault(scen.name, []).append(float("inf"))
                    bad_rows += 1
                    continue
                positions += sum(1 for x in w if x is not None)
                row_self = self_mean[row] if row < len(self_mean) else 0.0
                row_budget = max(budget, noise * float(row_self))
                pos_self = self_pos[row] if row < len(self_pos) else []
                caps = [max(hard_nats, noise * float(x)) for x in pos_self]
                if len(caps) < len(w):
                    caps += [max(hard_nats, noise * (float(pos_self[-1]) if pos_self else 0.0))] * (
                        len(w) - len(caps))
                mean, share = _logprob_drift(g, w, caps)
                per_scenario.setdefault(scen.name, []).append(mean)
                if got_top1 and row < len(got_top1) and row < len(want_top1):
                    argmax_rows.append(_argmax_agreement(got_top1[row], want_top1[row]))
                if mean > row_budget or share > hard_frac:
                    bad_rows += 1
                    details.append({"scenario": scen.name, "prompt": idx, "row": row,
                                    "issue": "forced column drifted from stock",
                                    "mean_drift_nats": round(mean, 4),
                                    "share_beyond_hard": round(share, 4),
                                    "budget_nats": round(row_budget, 4),
                                    "stock_self_nats": round(float(row_self), 4),
                                    "hard_nats": hard_nats,
                                    "hard_frac": hard_frac,
                                    "positions": len(w)})

        # ---- self-consistency: the decode stream under the prefill path ----
        for (scen, idx, entry, _r, _sc) in plan:
            own = cand_outs.get((scen.name, idx)) or []
            if not own or not any(own):
                continue                    # nothing generated; lengths judged it
            got = cand_self.get((scen.name, idx)) or {}
            lps, tops = got.get("logp"), got.get("top1_logp")
            calib = workload.regret_calibration.get(scen.name) or {}
            allow_mean = max(r_mean_floor, r_noise * float(calib.get("mean", 0.0)))
            allow_share = max(r_frac_floor, r_noise * float(calib.get("share", 0.0)))
            if not lps or not tops or len(lps) != len(own):
                details.append({"scenario": scen.name, "prompt": idx,
                                "issue": "no self-consistency column for the timed stream"})
                bad_rows += 1
                continue
            for row, (lp, tp) in enumerate(zip(lps, tops)):
                if not own[row]:
                    continue
                if lp is None or tp is None:
                    details.append({"scenario": scen.name, "prompt": idx, "row": row,
                                    "issue": "self-consistency column missing for a row"})
                    bad_rows += 1
                    continue
                m, s = _regret_stats(lp, tp, r_hard)
                regret_rows.setdefault(scen.name, []).append((m, s, len(lp)))
                if m > allow_mean or s > allow_share:
                    bad_rows += 1
                    details.append({
                        "scenario": scen.name, "prompt": idx, "row": row,
                        "issue": "decode stream is not what the prefill path ranks first",
                        "mean_regret_nats": round(m, 4),
                        "share_regret_beyond_hard": round(s, 4),
                        "allowed_mean": round(allow_mean, 4),
                        "allowed_share": round(allow_share, 4),
                        "regret_hard_nats": r_hard,
                        "stock_mean": calib.get("mean"), "stock_share": calib.get("share"),
                        "positions": len(lp)})

        # ---- self-consistency, pooled over the scenario --------------------
        # The tight check. One row's share is coarse (one bad position in 64
        # is 1.6%) and stock's worst single row is noisy, so the per-row check
        # above only catches a row that is broken outright. Pooled over every
        # row the candidate was drawn for a scenario, the statistic is stable,
        # and it is compared with stock's worst pooled *entry* (make_refdata:
        # every row of one entry, worst over entries and teacher repeats).
        for name, rs in regret_rows.items():
            calib = workload.regret_calibration.get(name) or {}
            if "pooled_mean" not in calib:
                continue                    # a reference without the pooled calibration
            n = sum(r[2] for r in rs)
            if not n:
                continue
            pm = sum(r[0] * r[2] for r in rs) / n
            ps = sum(r[1] * r[2] for r in rs) / n
            allow_pm = max(r_mean_floor, r_pool * float(calib["pooled_mean"]))
            allow_ps = max(r_frac_floor, r_pool * float(calib["pooled_share"]))
            if pm > allow_pm or ps > allow_ps:
                bad_rows += 1
                details.append({
                    "scenario": name,
                    "issue": "decode stream, pooled over the scenario, is not what the "
                             "prefill path ranks first",
                    "mean_regret_nats": round(pm, 4),
                    "share_regret_beyond_hard": round(ps, 4),
                    "allowed_mean": round(allow_pm, 4),
                    "allowed_share": round(allow_ps, 4),
                    "regret_hard_nats": r_hard,
                    "stock_pooled_mean": calib["pooled_mean"],
                    "stock_pooled_share": calib["pooled_share"],
                    "positions": n})

        # ---- stream: reported, not enforced --------------------------------
        stream: dict[str, dict[str, int]] = {}
        for (scen, idx, entry, _r, _sc) in plan:
            want = entry["token_ids"]
            margins = entry.get("margins") or []
            got = cand_outs.get((scen.name, idx)) or []
            tally = stream.setdefault(scen.name, {v: 0 for v in STREAM_VERDICTS})
            for row, (g, w) in enumerate(zip(got, want)):
                m = margins[row] if row < len(margins) else []
                v, _at = _stream_verdict(g, w, m, tie_eps)
                tally[v] += 1

        stream_wrong = sum(t.get("wrong", 0) for t in stream.values())
        stream_tie = sum(t.get("tie", 0) for t in stream.values())
        stream_unjudged = sum(t.get("unjudged", 0) for t in stream.values())
        flat = [r for rs in per_scenario.values() for r in rs]
        finite = [r for r in flat if math.isfinite(r)]
        worst = max(flat) if flat else 0.0
        mean_drift = (sum(finite) / len(finite)) if finite else 0.0
        argmax_mean = (sum(argmax_rows) / len(argmax_rows)) if argmax_rows else 0.0
        regret_flat = [x for rs in regret_rows.values() for x in rs]
        worst_regret = max((x[0] for x in regret_flat), default=0.0)
        worst_regret_share = max((x[1] for x in regret_flat), default=0.0)

        base = {"rows": rows, "positions": positions,
                "rows_not_witness": skipped_rows,
                "mean_drift_nats": mean_drift, "worst_row_drift": worst,
                "budget": budget, "hard_nats": hard_nats, "hard_frac": hard_frac,
                "noise_factor": noise,
                "rows_over_budget": bad_rows, "tie_eps": tie_eps,
                "argmax_agreement": argmax_mean,
                "per_scenario_drift": per_scenario,
                "regret": {name: {"worst_mean": max(x[0] for x in rs),
                                  "worst_share": max(x[1] for x in rs),
                                  "pooled_mean": (sum(x[0] * x[2] for x in rs)
                                                  / max(1, sum(x[2] for x in rs))),
                                  "pooled_share": (sum(x[1] * x[2] for x in rs)
                                                   / max(1, sum(x[2] for x in rs))),
                                  "stock": workload.regret_calibration.get(name)}
                           for name, rs in regret_rows.items()},
                "worst_regret_nats": worst_regret,
                "worst_regret_share": worst_regret_share,
                "stream": stream,
                "stream_wrong": stream_wrong, "stream_near_tie": stream_tie,
                "stream_unjudged": stream_unjudged, "details": details[:10]}

        # Structured form for the evolution loop. This gate has two different
        # currencies -- forced-column drift and prefill/decode regret -- and the
        # next proposal needs to know which one it missed, by how much, and on
        # how many rows, not just that something was wrong somewhere.
        candidates = []
        for x in details:
            if "mean_drift_nats" in x and x.get("budget_nats"):
                candidates.append((
                    "logprob_drift_nats", float(x["mean_drift_nats"]),
                    float(x["budget_nats"]),
                    f"{x.get('scenario')}#{x.get('prompt')}r{x.get('row')}"))
            elif "mean_regret_nats" in x and x.get("allowed_mean"):
                leg = (f"{x.get('scenario')} (pooled)"
                       if "pooled" in str(x.get("issue", ""))
                       else f"{x.get('scenario')}#{x.get('prompt')}r{x.get('row')}")
                candidates.append(("logprob_regret_nats", float(x["mean_regret_nats"]),
                                   float(x["allowed_mean"]), leg))
        if candidates:
            metric, measured, limit, leg = max(
                candidates, key=lambda c: (c[1] / c[2]) if c[2] else c[1])
            base["failure"] = {
                "kind": "quality_budget",
                "metric": metric,
                "worst_leg": leg,
                "measured": measured,
                "budget": limit,
                "legs_over": int(bad_rows),
                "legs_checked": int(rows),
            }
        (logs / "equivalence.json").write_text(json.dumps(
            {**base, "details": details[:50]}, indent=2))

        if bad_rows:
            d = details[0]
            reason = (f"output differs from stock on scenario {d.get('scenario')}"
                      + (f" prompt {d['prompt']}" if "prompt" in d else "")
                      + (f" row {d['row']}" if "row" in d else "") + f": {d.get('issue')}")
            if "mean_drift_nats" in d:
                reason += (f" -- mean drift {d['mean_drift_nats']:.3f} nats "
                           f"(budget {d['budget_nats']:g} for this row: "
                           f"{d['stock_self_nats']:g} nats of stock's own wobble x "
                           f"{noise:g}); {d['share_beyond_hard'] * 100:.1f}% of "
                           f"positions past their cap (allowed "
                           f"{hard_frac * 100:.1f}%)")
            elif "mean_regret_nats" in d:
                reason += (f" -- mean regret {d['mean_regret_nats']:.3f} nats (allowed "
                           f"{d['allowed_mean']:g}), {d['share_regret_beyond_hard'] * 100:.2f}% "
                           f"of positions more than {r_hard:g} nats below the prefill "
                           f"argmax (allowed {d['allowed_share'] * 100:.2f}%)")
            return {"passed": False, **base, "reason": reason}

        return {"passed": True, **base,
                "reason": (f"lengths exact; the engine's score for stock's own token moved "
                           f"by {mean_drift:.4f} nats on average over {positions} forced "
                           f"positions at full context (worst row {worst:.4f}; each row's "
                           f"budget is {budget:g} nats or {noise:g}x its own measured "
                           f"wobble); decode stream vs own prefill: worst row mean regret "
                           f"{worst_regret:.4f} nats, {worst_regret_share * 100:.2f}% of "
                           f"positions past {r_hard:g} nats; argmax agrees on "
                           f"{argmax_mean * 100:.1f}% (diagnostic); timed streams vs stock: "
                           f"{stream_wrong} parted where stock was confident, {stream_tie} "
                           f"near-tie, {stream_unjudged} unjudgeable (diagnostic -- stock "
                           f"does not reproduce its own decode stream across processes)")}

    # -------------------------------------------------------- reference times

    def _reference_times(self, scored, offspec, engine_cfg_path, workload, spec_of,
                         req_timeout, load_timeout, logs, plan=None):
        """Stock timing per drawn entry.

        `ref_timing: per_eval` (the default): stock is loaded in THIS
        evaluation, right after the candidate, and timed on exactly the
        candidate's plan with the same `time_plan`. Measured on this host, a
        frozen stock timing taken 1.2 h earlier was 17-26% slower on every
        shape (the whole machine was slower then: even the engine load took
        1098 s instead of 818 s), and an unmodified seed scored 1.205 against
        it. Machine state on a shared one-core host moves more than any
        candidate does, so the two sides of a ratio are measured minutes
        apart, not hours. Costs one extra engine load per evaluation.

        `ref_timing: ttl`: the cheaper path below -- frozen while fresh,
        re-measured after the TTL.
        """
        if self.args.get("ref_timing", "per_eval") == "per_eval" and plan:
            with _Worker("ref", self.codebase_path, engine_cfg_path,
                         logs / "ref_stderr.log", load_timeout, self._worker_python()) as w:
                res = time_plan(lambda spec: w.gen(spec, req_timeout),
                                [(s, i, e, r) for (s, i, e, r, _) in plan], spec_of)
            return ({f"{n}:{i}": statistics.median(ts) for (n, i), ts in res["times"].items()},
                    {"source": "measured_this_eval", "age_s": 0.0,
                     "measured_at": time.time(), "ttl_s": 0.0})
        return self._reference_times_ttl(scored, offspec, engine_cfg_path, workload, spec_of,
                                         req_timeout, load_timeout, logs)

    def _reference_times_ttl(self, scored, offspec, engine_cfg_path, workload, spec_of,
                             req_timeout, load_timeout, logs):
        """Stock timing per pool entry: frozen while fresh, re-measured after the TTL.

        The token answers never expire; only the clock does. Both sources are
        produced by `time_plan` -- the frozen one by make_refdata's timing
        phase, a re-measurement here -- over EVERY pool entry, so any later
        draw finds its entries already timed. The cache is keyed on the
        reference's content hash and the engine configuration, so a rebuilt
        pool or a changed engine can never reuse old numbers.

        The TTL is long (a week by default) on purpose: a re-measurement swaps
        the denominator of every later score, and inside one evolution run the
        stability of that denominator is worth more than its freshness. The
        source and age ride in the metadata either way.
        """
        import hashlib

        a = self.args
        ttl = float(a.get("ref_cache_ttl_s", 7 * 86400))
        cache_path = Path(a.get("ref_cache_path", "/tmp/qwen38_flash_refcache.json"))
        cfg_hash = hashlib.sha256(Path(engine_cfg_path).read_bytes()).hexdigest()[:12]
        cache_key = f"{workload.ref_hash}#{cfg_hash}#{a.get('engine_build', 'vllm')}"
        now = time.time()

        frozen = {f"{name}:{i}": float(e["stock_wall_s"])
                  for name, rows in workload.entries.items()
                  for i, e in enumerate(rows) if e.get("stock_wall_s")}
        frozen_ok = (bool(frozen) and workload.timing_at > 0
                     and now - workload.timing_at <= ttl)

        cache: dict = {}
        if cache_path.is_file():
            try:
                cache = json.loads(cache_path.read_text())
            except Exception:
                cache = {}
        hit = cache.get(cache_key)
        hit_ok = bool(hit) and now - float(hit["measured_at"]) <= ttl
        if hit_ok and (not frozen_ok or float(hit["measured_at"]) > workload.timing_at):
            return ({k: float(v) for k, v in hit["times"].items()},
                    {"source": "cache", "age_s": now - float(hit["measured_at"]),
                     "measured_at": hit["measured_at"], "ttl_s": ttl})
        if frozen_ok:
            return frozen, {"source": "frozen", "age_s": now - workload.timing_at,
                            "measured_at": workload.timing_at, "ttl_s": ttl}

        ref_reps = int(a.get("ref_reps_per_entry", 3))
        items = [(scen, i, e, ref_reps)
                 for scen in list(scored) + list(offspec)
                 for i, e in enumerate(workload.entries.get(scen.name) or [])]
        with _Worker("ref", self.codebase_path, engine_cfg_path,
                     logs / "ref_stderr.log", load_timeout, self._worker_python()) as w:
            res = time_plan(lambda spec: w.gen(spec, req_timeout), items, spec_of)
        medians = {f"{name}:{i}": statistics.median(ts)
                   for (name, i), ts in res["times"].items()}
        cache[cache_key] = {"measured_at": now, "times": medians,
                            "raw": {f"{n}:{i}": ts for (n, i), ts in res["times"].items()}}
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2))
        tmp.replace(cache_path)
        return medians, {"source": "measured", "age_s": 0.0, "measured_at": now,
                         "ttl_s": ttl}

    # ------------------------------------------------------------- reporting

    @staticmethod
    def _fingerprint(overlay: list[str], kernel_used: bool = False) -> dict:
        """File-level only: which modules the candidate actually shadows."""
        parts = []
        if overlay:
            parts.append(f"{len(overlay)} module(s): " + ", ".join(overlay[:8]))
        if kernel_used:
            parts.append("a candidate CUDA library was built/loaded")
        if not parts:
            return {"verdict": "identical",
                    "detail": "overlay is empty and no kernel library was loaded",
                    "scenario": "overlay"}
        return {"verdict": "differs", "detail": "; ".join(parts),
                "scenario": "overlay"}

    @staticmethod
    def _feedback(per_scenario, per_entry, off_speedups, cand_times, ref_times, ref_meta,
                  overlay, verdict) -> str:
        skip = (f" {verdict['rows_not_witness']} row(s) skipped as not "
                f"stock-certified." if verdict.get("rows_not_witness") else "")
        lines = [f"score drift on stock's own tokens (full context): "
                 f"{verdict['mean_drift_nats']:.4f} nats mean, "
                 f"{verdict['worst_row_drift']:.4f} worst row (floor {verdict['budget']:g}); "
                 f"decode vs own prefill: worst mean regret "
                 f"{verdict['worst_regret_nats']:.4f} nats, "
                 f"{verdict['worst_regret_share'] * 100:.2f}% of positions past the cap; "
                 f"timed streams vs stock {verdict['stream_wrong']} parted, "
                 f"{verdict['stream_near_tie']} near-tie, {verdict['stream_unjudged']} "
                 f"unjudgeable (diagnostic).{skip}",
                 f"stock timing: {ref_meta.get('source')}, "
                 f"{ref_meta.get('age_s', 0) / 3600:.1f} h old", ""]

        def line(name, sp):
            ents = per_entry.get(name, {})
            ts = [t for (s, _i), v in cand_times.items() if s == name for t in v]
            spread = (max(ents.values()) - min(ents.values())) if len(ents) > 1 else 0.0
            return (f"  {name}: {sp:.3f}x  over {len(ents)} prompt(s) "
                    f"(per-prompt {', '.join(f'{x:.3f}' for x in ents.values())}; "
                    f"spread {spread * 100:.1f} pts; median {statistics.median(ts):.3f}s)")

        for name, sp in per_scenario.items():
            lines.append(line(name, sp))
        if off_speedups:
            lines.append("")
            lines.append("off-spec (outside the declared facts; must not regress):")
            for name, sp in off_speedups.items():
                lines.append(line(name, sp))
        lines.append("")
        lines.append(f"overlay: {len(overlay)} module(s)" + (f" — {', '.join(overlay[:6])}"
                                                             if overlay else " (none)"))
        return "\n".join(lines)
