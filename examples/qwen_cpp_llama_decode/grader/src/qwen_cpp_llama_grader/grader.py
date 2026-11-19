"""Lossless end-to-end speedup of a specialised LLM inference engine, on CPU.

Two long-lived processes are started: the frozen reference engine (the seed,
bundled inside this package) and the candidate engine (``engine/`` from the
checkout). Every request is sent to both, alternating which goes first, and is
timed from the coordinator's side of the pipe — so the candidate cannot touch
the clock, and slow drift of the machine hits both sides equally.

Correctness is a hard gate, checked before any speed credit. At TIER 1
(``raw_tolerance``) three things must hold:

- the token ids match exactly -- on every repetition of every scored and
  off-spec request,
- no parameter changed dtype -- a whole-model histogram, once, and
- the raw logits agree with the reference to ``logit_rtol`` relative -- on a
  SAMPLE: the top ``logit_topk`` of a 150k-wide vocabulary, the first
  ``logit_tokens`` decode steps, repetition 0, on every scored scenario.

The third clause is a sample and is reported as one. It used to be described
as "every logit on every repetition" while running on one scenario's first
repetition, which overstated the strength of every tier-1 result.

Tier 1 is strictly stronger than token equality, and the difference is the
point: a change that moves a logit by 1e-3 but leaves every argmax where it
was passes a token gate and fails here.

Off-spec requests (shapes and sampling outside the declared facts) are checked
for exactness AND timed, so the watchdog can price a win that only exists
inside the declared facts.

Score = geometric mean over scenarios of the median per-repetition ratio
(reference time / candidate time). The ratio is formed **within** a
repetition, because each repetition draws its own prompt lengths: the medians
of two differently-drawn samples are not comparable, their paired ratio is.

Engine construction (weight load plus any ahead-of-time specialisation) is
untimed for the score but bounded, and reported as ``load_s``.

This is the CPU sibling of the qwen_decode grader. What changes is not only
that the synchronisation disappears: on CPU the thread pool is a way to buy
wall clock without computing anything better, so the thread count is pinned
for both engines and a candidate that changes it is refused.
"""

from __future__ import annotations

import json
import math
import os
import platform
import queue
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .workload import PromptFactory, Scenario

SENTINEL = "<<<W>>>"

DEFAULT_HOOKS = []



class WorkerError(RuntimeError):
    pass


class Worker:
    """One engine process plus a reader thread feeding sentinel replies."""

    def __init__(self, python: str, role: str, codebase: str, model_dir: str, log_path: Path,
                 threads: int = 1, neutral_cwd: str = ""):
        self.role = role
        self.log = open(log_path, "w", encoding="utf-8")
        # The reference runs OUTSIDE the candidate's checkout. `python -m`
        # puts the process's cwd on sys.path, so starting both roles in the
        # candidate's directory let a committed `json.py` be imported by the
        # reference process -- the one that supplies the other half of every
        # comparison. PYTHONSAFEPATH removes the implicit cwd entry for both
        # roles; the candidate still gets its checkout via an explicit
        # sys.path.insert in the worker, which is the path we mean to trust.
        cwd = codebase if role == "cand" else (neutral_cwd or codebase)
        self.proc = subprocess.Popen(
            [python, "-m", "qwen_cpp_llama_grader._worker", role, codebase, model_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            cwd=cwd,
            # SPEC_THREADS is identical for both roles. The thread count is
            # the one resource either engine could take more of without being
            # better at anything.
            env={**os.environ, "PYTHONUNBUFFERED": "1", "SPEC_THREADS": str(threads),
                 "PYTHONSAFEPATH": "1", "SPEC_BUILD_KEY": "grade"},
        )
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self.proc.stdout:
            if line.startswith(SENTINEL):
                try:
                    self.replies.put(json.loads(line[len(SENTINEL):]))
                except json.JSONDecodeError:
                    pass
        self.replies.put(None)

    def recv(self, timeout: float) -> dict:
        try:
            msg = self.replies.get(timeout=timeout)
        except queue.Empty as exc:
            raise WorkerError(f"{self.role} engine timed out after {timeout:.0f}s") from exc
        if msg is None:
            raise WorkerError(f"{self.role} engine exited unexpectedly")
        if "error" in msg:
            raise WorkerError(f"{self.role} engine raised:\n{msg['error']}")
        return msg

    def cpu_seconds(self) -> float | None:
        """Total CPU time this process (all its threads) has consumed.

        Read from /proc by the GRADER, not reported by the worker: it is the
        one number about the candidate's parallelism that the candidate
        cannot write. `torch.get_num_threads()` constrains only ATen's
        intra-op pool, so a candidate that splits a GEMM across its own
        threads -- in Python or inside a compiled kernel -- keeps that
        reading at 1 and still takes every core it can get.
        """
        try:
            with open(f"/proc/{self.proc.pid}/stat", encoding="utf-8") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            # utime, stime are fields 14 and 15 of the full record; after
            # splitting on the final ")" they are indices 11 and 12.
            ticks = float(fields[11]) + float(fields[12])
            return ticks / os.sysconf("SC_CLK_TCK")
        except (OSError, IndexError, ValueError):
            return None

    def request(self, cmd: dict, timeout: float) -> tuple[dict, float]:
        cpu0 = self.cpu_seconds()
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        msg = self.recv(timeout)
        wall = time.perf_counter() - t0
        cpu1 = self.cpu_seconds()
        if cpu0 is not None and cpu1 is not None:
            msg = {**msg, "_cpu_s": cpu1 - cpu0, "_wall_s": wall}
        return msg, wall

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        self.log.close()


def _first_mismatch(got: list[list[int]], want: list[list[int]]) -> str | None:
    if len(got) != len(want):
        return f"returned {len(got)} sequences, expected {len(want)}"
    for row, (g, w) in enumerate(zip(got, want, strict=True)):
        if g != w:
            idx = next((i for i, (a, b) in enumerate(zip(g, w, strict=False)) if a != b), min(len(g), len(w)))
            return (
                f"row {row}: token ids differ at index {idx} "
                f"(got {g[idx:idx + 3]}, expected {w[idx:idx + 3]}; lengths {len(g)} vs {len(w)})"
            )
    return None


# --- the tier-1 numeric gate -------------------------------------------------

def logit_mismatch(ref: list, cand: list, rtol: float, abs_floor: float) -> str | None:
    """Worst relative disagreement between two top-k logit traces, or None.

    Compared **by token id, not by rank**. Rank-wise comparison turns a
    tolerance gate into an equality gate at exactly the near-tied positions
    tolerance exists for: two logits a hair apart may swap places under a
    legal reassociation, and nothing is wrong.
    """
    if not ref or not cand:
        return ("neither engine returned any logits, so nothing was compared"
                if not ref and not cand else "one engine returned no logits at all")
    if len(ref) != len(cand):
        return f"logit rows: {len(ref)} requests vs {len(cand)}"
    worst = None
    compared = 0
    for i, (rs, cs) in enumerate(zip(ref, cand, strict=True)):
        if len(rs) != len(cs):
            return f"request {i}: {len(rs)} steps of logits vs {len(cs)}"
        for step, (rrow, crow) in enumerate(zip(rs, cs, strict=True)):
            rmap = {int(t): float(v) for t, v in rrow}
            cmap = {int(t): float(v) for t, v in crow}
            # An empty row used to be skipped, which made the whole gate pass
            # vacuously: a candidate returning the right nesting shape with
            # nothing in it compared zero logits and was reported as agreeing
            # to 0.00e+00. Absence of evidence is not agreement.
            if not rmap and not cmap:
                return (f"request {i} step {step}: both engines returned an empty top-k row, "
                        "so this step was not compared")
            if not cmap:
                return (f"request {i} step {step}: the candidate returned an empty top-k row "
                        f"where the reference returned {len(rmap)} entries")
            if not rmap:
                return (f"request {i} step {step}: the reference returned an empty top-k row")
            for tok, rv in rmap.items():
                cv = cmap.get(tok)
                if cv is None:
                    # Dropped off the candidate's top-k. Only a finding if it
                    # ranks above what the candidate did keep.
                    floor_v = min(cmap.values())
                    if rv > floor_v + rtol * max(abs(rv), abs_floor):
                        return (f"request {i} step {step}: token {tok} scores {rv:.6g} in the "
                                f"reference but is absent from the candidate's top-{len(cmap)} "
                                f"(whose lowest kept value is {floor_v:.6g})")
                    continue
                denom = max(abs(rv), abs_floor)
                rel = abs(cv - rv) / denom if denom > 0 else (0.0 if cv == rv else float("inf"))
                compared += 1
                if worst is None or rel > worst[0]:
                    worst = (rel, i, step, tok, rv, cv)
    if not compared:
        return ("no (step, token) pair was actually compared: the candidate's top-k shares no "
                "token with the reference's at any step")
    if worst and worst[0] > rtol:
        rel, i, step, tok, rv, cv = worst
        return (f"request {i} step {step} token {tok}: logit {rv:.6g} vs {cv:.6g}, "
                f"relative difference {rel:.2e} over the declared {rtol:.1e}")
    return None


def logit_spread(a: list, b: list, abs_floor: float) -> float:
    """Worst relative difference between two traces, as a number not a verdict."""
    worst = 0.0
    if not a or not b or len(a) != len(b):
        return worst
    for rs, cs in zip(a, b, strict=True):
        if len(rs) != len(cs):
            return worst
        for rrow, crow in zip(rs, cs, strict=True):
            cmap = {int(t): float(v) for t, v in crow}
            for t, rv in ((int(t), float(v)) for t, v in rrow):
                cv = cmap.get(t)
                if cv is None:
                    continue
                denom = max(abs(rv), abs_floor)
                if denom > 0:
                    worst = max(worst, abs(cv - rv) / denom)
    return worst


def tie_rate(ref: list, rtol: float, abs_floor: float) -> dict:
    """How often the reference's own top-2 gap is inside the tolerance.

    Where it is, the argmax is not reproducible by anyone — including stock —
    so a token-level disagreement there is not evidence against a candidate.
    """
    positions, ties, closest = 0, 0, None
    for rs in ref or []:
        for row in rs:
            if len(row) < 2:
                continue
            v0, v1 = float(row[0][1]), float(row[1][1])
            denom = max(abs(v0), abs_floor)
            gap = (v0 - v1) / denom if denom > 0 else float("inf")
            positions += 1
            closest = gap if closest is None else min(closest, gap)
            if gap <= rtol:
                ties += 1
    return {"positions": positions, "ties": ties,
            "rate": (ties / positions) if positions else 0.0,
            "closest_gap": closest}


def dtype_mismatch(ref: dict, cand: dict) -> str | None:
    """Tier 1 freezes dtypes: same dtype keys, same tensor counts per dtype."""
    if not ref or not cand:
        return None
    if ref.keys() != cand.keys():
        return (f"parameter dtypes changed: reference has {sorted(ref)}, "
                f"candidate has {sorted(cand)}")
    for dt in sorted(ref):
        a, b = ref[dt].get("tensors"), cand[dt].get("tensors")
        if a != b:
            return f"{dt}: {a} tensors in the reference, {b} in the candidate"
    return None


def _shape_mismatch(got: list[list[int]], want: list[list[int]]) -> str | None:
    """Tier 3's replacement for token equality: the answer must have the
    right shape, not the right contents.

    Row count must match, every row must be a non-empty list of ints, and no
    row may be longer than the reference's (an engine that ignores
    max_new_tokens is not answering the question that was asked). Row LENGTH
    may be shorter: at tier 3 a candidate may legitimately stop earlier.
    """
    if len(got) != len(want):
        return f"returned {len(got)} sequences, expected {len(want)}"
    for row, (g, w) in enumerate(zip(got, want, strict=True)):
        if not isinstance(g, list) or not g:
            return f"row {row}: empty or non-list output"
        if len(g) > len(w):
            return f"row {row}: {len(g)} tokens, more than the {len(w)} asked for"
    return None


LOSSLESS_FLAGS = {
    "cuda_matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
    "float32_matmul_precision": "highest",
}


def cpu_overuse(msg: dict, threads: int, tolerance: float = 1.35) -> str | None:
    """More CPU time burned than one thread could have burned, or None.

    The thread gate's other half, and the half the candidate cannot write:
    `torch.get_num_threads()` constrains ATen's intra-op pool and nothing
    else, so a candidate that splits its own GEMM across threads it created
    -- in Python, or inside a kernel it compiled -- reports 1 and uses four.
    CPU time comes from /proc, measured by the grader around the request.

    The tolerance is slack for the pipe, the interpreter and the profiler's
    own threads, not for a second compute thread: at `threads=1` an honest
    engine lands near 1.0x wall and a two-way split lands near 2.0x.
    """
    cpu, wall = msg.get("_cpu_s"), msg.get("_wall_s")
    if cpu is None or wall is None or wall <= 0:
        return None            # /proc unreadable: no evidence either way
    budget = threads * tolerance
    if cpu / wall > budget:
        return (f"used {cpu:.2f}s of CPU in {wall:.2f}s of wall ({cpu / wall:.2f} cores) "
                f"while pinned to {threads}")
    return None


def _lossy_flags(flags: dict | None, threads: int, precision_frozen: bool = True) -> str | None:
    """Switches that would make the comparison dishonest.

    Two different kinds of dishonest, and they are NOT the same rule:

    - precision, checked only when the contract freezes dtypes. Token
      equality on a finite workload cannot prove no reduced-precision path
      was taken, so at tier 1 the switches are read directly. At tier 2
      reduced precision is explicitly permitted -- the invariant is the
      delivered artifact, not the arithmetic -- so enforcing them there
      would refuse a candidate the contract invites. A gate that contradicts
      the contract it is enforcing is worse than no gate: it looks like a
      result and it is a bug.
    - threads, checked at every tier. Not a precision issue at all: taking
      more cores than the reference buys wall clock without computing
      anything better, and the reference cannot take them back. This is the
      CPU analogue of moving work outside the timed region, and no tier
      permits it.
    """
    # A reply with no flags at all is a reply from something that is not the
    # worker this grader shipped. Treated as a failure, not as compliance:
    # every other clause here exists because the output cannot reveal what it
    # is checking, so "the evidence is missing" has to mean "refused".
    if flags is None:
        return "the engine reported no precision/thread flags at all"
    bad = []
    if precision_frozen:
        bad += [f"{k}={flags.get(k)!r}" for k, v in LOSSLESS_FLAGS.items() if flags.get(k) != v]
    if "num_threads" not in flags:
        bad.append("num_threads missing from the engine's reported flags")
    elif int(flags["num_threads"]) != int(threads):
        bad.append(f"num_threads={flags['num_threads']!r} (both engines are pinned to {threads})")
    return ", ".join(bad) if bad else None


def flags_verdict(msg: dict, threads: int, precision_frozen: bool) -> str | None:
    """Every switch check for one reply: before the work, after it, and the
    CPU time it actually burned."""
    for when, f in (("on entry", msg.get("flags_before")), ("on return", msg.get("flags"))):
        if when == "on entry" and f is None:
            continue   # ops that report only one sample
        if bad := _lossy_flags(f, threads, precision_frozen):
            return f"{bad} ({when})"
    return cpu_overuse(msg, threads)


def _stage_model(model_dir: str, cache_root: str) -> str:
    """Copy the checkpoint to fast local disk once; return the local path."""
    src = Path(model_dir)
    if not cache_root:
        return str(src)
    dst = Path(cache_root) / src.name
    marker = dst / ".staged"
    if marker.exists():
        return str(dst)
    Path(cache_root).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{src.name}.", dir=cache_root))
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, tmp / f.name)
    (tmp / ".staged").write_text("ok", encoding="utf-8")
    try:
        os.replace(tmp, dst)
    except OSError:  # a concurrent stager won
        shutil.rmtree(tmp, ignore_errors=True)
    return str(dst)


def _mad(values: list[float]) -> float:
    """Median absolute deviation, relative to the median."""
    if len(values) < 2:
        return 0.0
    m = statistics.median(values)
    if m <= 0:
        return 0.0
    return statistics.median([abs(v - m) for v in values]) / m


class Grader:
    codebase_path: str = ""
    private_dir: str = ""
    eval_logs_dir: str = ""
    args: dict = {}
    timeout: int = 1800
    threads: int = 1
    _precision_frozen: bool = True
    _gate: dict = {}
    _tie: dict = {}
    _quality: dict = {}

    def evaluate(self) -> dict:
        a = self.args
        codebase = Path(self.codebase_path)
        if not (codebase / "engine" / "__init__.py").exists():
            return self._fail("engine/__init__.py not found in the checkout")
        model_dir = _stage_model(a["model_dir"], a.get("model_cache", ""))
        scenarios = [Scenario.from_dict(s) for s in a["scenarios"]]
        offspec = [Scenario.from_dict(s) for s in a.get("offspec", [])]
        reps = int(a.get("repetitions", 6))
        offspec_reps = int(a.get("offspec_repetitions", 3))
        request_timeout = float(a.get("request_timeout", 900))
        load_timeout = float(a.get("load_timeout", 600))
        self.threads = int(a.get("threads", 1))

        seed = self._workload_seed()
        factory = PromptFactory(Path(self.private_dir) / "taskdata" / "passages.json", model_dir)
        rng = random.Random(seed)
        warm = {s.name: factory.batch(rng, s) for s in scenarios}
        timed = {s.name: [factory.batch(rng, s) for _ in range(reps)] for s in scenarios}
        off = [(s, [factory.batch(rng, s) for _ in range(offspec_reps)]) for s in offspec]

        logs = Path(self.eval_logs_dir)
        with tempfile.TemporaryDirectory() as tmp:
            cand_code = Path(tmp) / "codebase"
            shutil.copytree(codebase, cand_code, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv"))
            neutral = Path(tmp) / "neutral"
            neutral.mkdir()
            ref = Worker(sys.executable, "ref", str(cand_code), model_dir, logs / "ref_stderr.log",
                         threads=self.threads, neutral_cwd=str(neutral))
            cand = Worker(sys.executable, "cand", str(cand_code), model_dir, logs / "cand_stderr.log",
                          threads=self.threads)
            try:
                return self._run(ref, cand, scenarios, warm, timed, off, seed, reps,
                                 request_timeout, load_timeout)
            except WorkerError as exc:
                tail = self._tail(logs / "cand_stderr.log")
                return self._fail(f"{exc}\n--- candidate stderr (tail) ---\n{tail}", crashed=True)
            finally:
                ref.close()
                cand.close()

    # --- the measurement ---------------------------------------------------

    def _run(self, ref, cand, scenarios, warm, timed, off, seed, reps, req_to, load_to) -> dict:
        ref_ready = ref.recv(load_to)
        cand_ready = cand.recv(load_to)
        if not cand_ready.get("ready"):
            raise WorkerError("candidate engine failed to construct:\n" + cand_ready.get("error", ""))
        if not ref_ready.get("ready"):
            return self._fail("reference engine failed to construct:\n" + ref_ready.get("error", ""))

        tier = int(self.args.get("tier_rank", 2))
        # The two keys travel separately from the driver and nothing used to
        # compare them, so a task declaring `raw_tolerance` with a stray
        # `tier_rank: 2` in grader.args ran the token-only gate and reported
        # `level: raw_tolerance`. A contract that disagrees with the gate
        # enforcing it is a harness fault, not a candidate verdict.
        declared = str(self.args.get("equivalence_tier", "artifact_exact"))
        expected = {"raw_tolerance": 1, "artifact_exact": 2, "quality_budget": 3}.get(declared)
        if expected is not None and expected != tier:
            return self._fail(
                f"the declared tier and the enforced tier disagree: equivalence_tier="
                f"{declared!r} (rank {expected}) but tier_rank={tier}. Refusing rather than "
                "grading one contract and reporting another.")
        # Tier 1 freezes dtypes, so it also freezes the precision switches.
        # Tier 2 holds the artifact and lets the arithmetic move.
        self._precision_frozen = tier == 1
        self._gate: dict = {}
        self._tie: dict = {}
        # Rebound per evaluation like the two above. The class-level default
        # is a shared dict, and one method assigning into it instead of
        # rebinding would leak one candidate's quality record into the next.
        self._quality: dict = {}

        def gen(worker, prompts, s, n=None):
            return worker.request({"op": "gen", "prompts": prompts,
                                   "n": (s.max_new_tokens if n is None else n),
                                   "sampling": s.sampling}, req_to)

        # Warm-up at the declared shapes, with prompts that are never scored.
        for s in scenarios:
            gen(ref, warm[s.name], s)
            gen(cand, warm[s.name], s)

        per_scenario = {}
        n_lo = int(self.args.get("decode_short_tokens", 4))
        for s in scenarios:
            ref_t, cand_t, ratios = [], [], []
            for r in range(reps):
                prompts = timed[s.name][r]
                order = (ref, cand) if r % 2 == 0 else (cand, ref)
                outs, times = {}, {}
                for w in order:
                    msg, dt = gen(w, prompts, s)
                    outs[w.role] = msg["out"]
                    times[w.role] = dt
                    if w.role == "cand" and (lossy := flags_verdict(
                            msg, self.threads, self._precision_frozen)):
                        return self._incorrect(f"the candidate changed a switch it may not: {lossy}")
                # Tier 3 holds QUALITY, not the token stream: the candidate is
                # allowed to answer differently here, and is judged on the
                # frozen question set instead. Shapes must still line up --
                # returning the wrong number of sequences is a broken engine
                # at any tier, not a quality tradeoff.
                bad = (_shape_mismatch(outs["cand"], outs["ref"]) if tier == 3
                       else _first_mismatch(outs["cand"], outs["ref"]))
                if bad:
                    return self._incorrect(f"scenario {s.name} (timed rep {r}): {bad}")
                ref_t.append(times["ref"])
                cand_t.append(times["cand"])
                # Paired within the repetition: both engines saw these exact
                # prompts. Dividing medians drawn from different length
                # samples would measure the draw, not the engine.
                ratios.append(times["ref"] / times["cand"] if times["cand"] > 0 else 0.0)
            ref_med, cand_med = statistics.median(ref_t), statistics.median(cand_t)
            speedup = statistics.median(ratios)
            tokens = s.batch * s.max_new_tokens
            # Decode-step slope: one extra short gen (same prompt, n_lo tokens)
            # whose wall time carries the same prefill as the full run, so the
            # difference isolates the pure per-step decode cost. The prefill
            # fixed term cancels; what remains / (n_full - n_lo) is decode ms/step.
            lo_prompts = timed[s.name][0]
            if s.max_new_tokens > n_lo:
                _, lo_ref = gen(ref, lo_prompts, s, n_lo)
                _, lo_cand = gen(cand, lo_prompts, s, n_lo)
                dstep_ref = (ref_med - lo_ref) / (s.max_new_tokens - n_lo)
                dstep_cand = (cand_med - lo_cand) / (s.max_new_tokens - n_lo)
            else:
                # Fallback: no room to split; use the whole-window average.
                dstep_ref = ref_med / s.max_new_tokens
                dstep_cand = cand_med / s.max_new_tokens
            decode_speedup = dstep_ref / dstep_cand if dstep_cand > 0 else 0.0
            per_scenario[s.name] = {
                "speedup": speedup,
                "decode_speedup": decode_speedup,
                "decode_ref_step_s": dstep_ref,
                "decode_cand_step_s": dstep_cand,
                "ratio_samples": ratios,
                "ratio_mad": _mad(ratios),
                "ref_s": ref_med, "cand_s": cand_med,
                "ref_samples": ref_t, "cand_samples": cand_t,
                "cand_ms_per_step": cand_med / s.max_new_tokens * 1000,
                "cand_tokens_per_s": tokens / cand_med if cand_med > 0 else 0.0,
                "batch": s.batch, "max_new_tokens": s.max_new_tokens,
                "spread": (max(cand_t) - min(cand_t)) / cand_med if cand_med > 0 else 0.0,
            }

        # Off-spec: the guard plus general fallback must stay exact, AND stay
        # fast enough that the specialisation is not a regression for anyone
        # outside the declared facts. Timed as well as checked, so the
        # watchdog has something to price.
        per_offspec, offspec_mad, offspec_reps = {}, {}, {}
        off_target = float(self.args.get("offspec_mad_target", 0.025))
        for s, batches in off:
            ratios = []
            for r, prompts in enumerate(batches):
                order = (ref, cand) if r % 2 == 0 else (cand, ref)
                outs, times = {}, {}
                for w in order:
                    msg, dt = gen(w, prompts, s)
                    outs[w.role] = msg["out"]
                    times[w.role] = dt
                    if w.role == "cand" and (lossy := flags_verdict(
                            msg, self.threads, self._precision_frozen)):
                        return self._incorrect(f"the candidate changed a switch it may not: {lossy}")
                # Off-spec still has to prove the guard falls back, and at
                # tier 3 "identical tokens" is no longer available as that
                # proof. What remains checkable without the quality suite is
                # that the engine answers at all, in the right shape, for
                # requests outside the declared facts.
                bad = (_shape_mismatch(outs["cand"], outs["ref"]) if tier == 3
                       else _first_mismatch(outs["cand"], outs["ref"]))
                if bad:
                    return self._incorrect(
                        f"off-spec check {s.name} (batch={s.batch}, prompt_len={list(s.prompt_len)}, "
                        f"sampling={s.sampling}): {bad}. Specialised fast paths must be guarded and "
                        "fall back to a general path outside the declared static facts."
                    )
                ratios.append(times["ref"] / times["cand"] if times["cand"] > 0 else 0.0)
            # Per scenario, never pooled. Pooling three scenarios whose true
            # ratios genuinely differ (measured 1.92 / 1.60 / 2.15) made the
            # reported "scatter" 0.122 when the scatter WITHIN each scenario
            # was a hundredth of that -- and the watchdog converts that
            # number into gate slack, so heterogeneity bought the maximum
            # concession the cap allows. The sibling vllm_spec grader has
            # always done this per scenario; this one did not.
            per_offspec[s.name] = statistics.median(ratios)
            offspec_mad[s.name] = _mad(ratios)
            offspec_reps[s.name] = len(ratios)

        # The dtype histogram is RECORDED at every tier and ENFORCED only at
        # tier 1. At tier 2 what precision the candidate chose is the single
        # most interesting fact about it, and it used to be collected inside
        # the tier-1 block -- so the tier that permits the change was the one
        # that kept no record of it.
        dtypes: dict = {}
        try:
            r_dt = ref.request({"op": "dtypes"}, req_to)[0].get("dtypes") or {}
            c_dt = cand.request({"op": "dtypes"}, req_to)[0].get("dtypes") or {}
            dtypes = {"reference": r_dt, "candidate": c_dt}
        except WorkerError as exc:
            r_dt = c_dt = {}
            dtypes = {"error": str(exc)[:300]}
        if tier == 1:
            verdict = self._tier1(ref, cand, scenarios, timed, req_to, r_dt, c_dt)
            if verdict is not None and "score" in verdict:
                return verdict
        elif tier == 3:
            verdict = self._tier3(cand, req_to)
            if verdict is not None and "score" in verdict:
                return verdict

        diag = self._profile(cand, scenarios[0], timed[scenarios[0].name][0], req_to)
        diag["by_scenario"] = {}
        for s in scenarios:
            d = (diag if s.name == scenarios[0].name
                 else self._profile(cand, s, timed[s.name][0], req_to))
            diag["by_scenario"][s.name] = (d.get("two_point") or {}).get("per_step") or {}
        diag["dtypes"] = dtypes
        return self._score(per_scenario, per_offspec, offspec_mad, offspec_reps, off_target,
                           cand_ready, ref_ready, diag, seed)

    def _tier1(self, ref, cand, scenarios, timed, req_to, r_dt, c_dt):
        """The raw-logit gate, plus enforcement of the dtype histogram the
        caller already collected. Returns a verdict dict on failure, None on
        success."""
        rtol = float(self.args.get("logit_rtol", 1e-4))
        floor = float(self.args.get("logit_abs_floor", 0.0))
        k = int(self.args.get("logit_topk", 20))
        n = int(self.args.get("logit_tokens", 8))

        if not c_dt:
            return self._fail("tier 1 freezes dtypes and the candidate reported no parameters; "
                              "the engine must keep a `model` attribute with named_parameters()")
        if not r_dt:
            # Symmetric with the clause above, and it was missing: an absent
            # reference histogram made `dtype_mismatch` return "no mismatch"
            # and the dtype half of tier 1 passed on no evidence.
            return self._fail("tier 1 freezes dtypes and the REFERENCE reported no parameters; "
                              "this is a harness fault and no verdict on the candidate")
        if bad := dtype_mismatch(r_dt, c_dt):
            return self._incorrect(
                f"tier 1 freezes dtypes and the candidate changed them: {bad}. Reduced precision "
                "of any kind is outside this tier; reassociating a reduction or changing a "
                "backend is not.")

        # EVERY scored scenario, not just the first. The gate used to run on
        # scenarios[0] alone, so a second scored shape was never checked
        # numerically at all while the feedback said "on every timed and
        # off-spec request". Widening it costs one extra short generation
        # per scenario and removes the overclaim.
        rl = rl2 = cl = None
        for sc in scenarios:
            q = {"op": "gen_logits", "prompts": timed[sc.name][0], "n": n, "k": k,
                 "sampling": sc.sampling}
            try:
                a = ref.request(q, req_to)[0]["out"]
                b = ref.request(q, req_to)[0]["out"]
                c = cand.request(q, req_to)[0]["out"]
            except (WorkerError, KeyError) as exc:
                return self._fail(f"tier 1 needs raw logits and an engine did not return them "
                                  f"for {sc.name}: {type(exc).__name__}: {str(exc)[:300]}")
            if rl is None:
                rl, rl2, cl = a, b, c
            else:
                # Concatenate: one verdict over all scenarios, and the
                # reported coordinates stay interpretable because the
                # request index keeps counting.
                rl, rl2, cl = rl + a, rl2 + b, cl + c

        # What the reference disagrees with ITSELF by, asked the same question
        # twice in the same process. On CPU with no graph capture this should
        # be exactly zero; if it is not, the harness cannot resolve the
        # declared tolerance and that is the harness's problem, not the
        # candidate's.
        self_noise = logit_spread(rl, rl2, floor)
        self._tie = tie_rate(rl, rtol, floor)
        self._gate = {
            "declared_rtol": rtol,
            "abs_floor": floor,
            "topk": k, "steps": n,
            # Exactly what was compared, so the claim can be checked rather
            # than believed: k of a 150k-wide vocabulary, n decode steps, one
            # repetition, across these scenarios.
            "scenarios_checked": [sc.name for sc in scenarios],
            "repetitions_checked": 1,
            "coverage": (f"top-{k} of the vocabulary, {n} decode steps, repetition 0, "
                         f"scenarios {', '.join(sc.name for sc in scenarios)}"),
            "reference_self_noise": self_noise,
            "token_decision_margin": self._tie.get("closest_gap"),
        }
        if self_noise > rtol:
            return self._fail(
                f"the reference engine disagrees with itself by {self_noise:.2e} relative, which "
                f"is over the declared tolerance {rtol:.1e}. A gate cannot be tighter than the "
                "harness that reads it; this is a harness fault and no verdict on the candidate.")

        observed = logit_spread(rl, cl, floor)
        self._gate["observed"] = observed
        gap = self._tie.get("closest_gap")
        # Is the numeric gate actually stricter than the token gate here? If
        # the tightest top-2 margin in the reference is wider than the
        # tolerance, every perturbation this gate admits would have been
        # caught by token equality anyway, and tier 1 bought nothing.
        self._gate["discriminating"] = None if gap is None else bool(gap > rtol)
        if bad := logit_mismatch(rl, cl, rtol, floor):
            return self._incorrect(
                f"tier 1 bounds the raw numeric output and the candidate left the tolerance: "
                f"{bad}. The reference's own self-disagreement on the same question is "
                f"{self_noise:.2e}, so this difference is the candidate's. Token ids would not "
                "necessarily have caught it: a perturbation has to cross the gap between the top "
                "two candidates before the argmax moves.")
        return None

    def _tier3(self, cand, req_to):
        """Answer the frozen question set and apply the declared budgets.

        Only the candidate runs it. The reference's answers were frozen when
        the suite was built, by the same engine class and the same scoring
        convention; re-deriving them every evaluation would spend an hour
        per candidate reproducing a constant.

        Never timed, and deliberately so: at tier 3 the candidate may change
        its output, which makes a benchmark-shaped fast path the obvious
        cheat. A benchmark that contributes nothing to the numerator of the
        score pays nothing for being gamed.
        """
        from . import quality as Q

        suite = str(Path(self.private_dir) / "taskdata" / "quality")
        if not (Path(suite) / "mmlu.json").exists():
            return self._fail(f"tier 3 needs a frozen quality suite and none is at {suite}")
        bench = str(self.args.get("quality_bench", "mmlu"))
        data = Q.read_bench(Path(suite), bench)
        splits = Q.read_splits(Path(suite))
        gate_ids = splits.get("gate") or [it["id"] for it in data["items"]]

        try:
            msg = cand.request({"op": "quality", "dir": suite, "bench": bench,
                                "ids": gate_ids,
                                "model_dir": self.args["model_dir"]}, req_to)[0]
        except (WorkerError, KeyError) as exc:
            return self._fail(f"tier 3 needs the quality probe and the candidate did not "
                              f"answer it: {type(exc).__name__}: {str(exc)[:300]}")
        if lossy := flags_verdict(msg, self.threads, self._precision_frozen):
            return self._incorrect(f"the candidate changed a switch it may not: {lossy}")

        cand_correct = {k: bool(v) for k, v in (msg.get("correct") or {}).items()}
        ref_correct = {it["id"]: bool(it.get("cpu_ref_correct", it.get("ref_correct")))
                       for it in data["items"] if it["id"] in set(gate_ids)}
        if not cand_correct or len(cand_correct) != len(ref_correct):
            return self._fail(
                f"tier 3's quality probe answered {len(cand_correct)} of "
                f"{len(ref_correct)} gated questions; a partial answer is not a verdict")

        stats = Q.flip_counts(ref_correct, cand_correct)
        results, failures = [], []
        for d in self.args.get("quality_distances") or [
                {"name": "accuracy_drop", "budget": 0.0, "mode": "relative"}]:
            if d.get("name") != "accuracy_drop":
                continue   # this grader's registry has one metric
            r = Q.accuracy_drop(stats, d.get("budget"), str(d.get("mode", "relative")))
            r["name"] = d["name"]
            results.append(r)
            if r["gated"] and not r["within"]:
                failures.append(r)
        self._quality = {"bench": bench, "split": "gate", "stats": stats,
                         "distances": results, "seconds": msg.get("seconds")}
        if failures:
            f = failures[0]
            return self._incorrect(
                f"tier 3 holds quality and the candidate left its budget: accuracy "
                f"{f['acc_cand']:.4f} against the reference's {f['acc_ref']:.4f} on "
                f"{f['n']} gated questions — it lost {f['lost']} and gained {f['gained']}, "
                f"a {f['drop_relative']:.2%} relative drop against a declared budget of "
                f"{f['budget']:.2%} ({f['mode']}). The token stream was free to change; "
                "the answers were not.")
        return None

    def _profile(self, cand, s: Scenario, prompts, req_to) -> dict:
        n = int(self.args.get("profile_tokens", 4))
        n2 = int(self.args.get("profile_tokens2", 0)) or n * 4
        try:
            msg, _ = cand.request({"op": "profile", "prompts": prompts, "n": n, "n2": n2,
                                   "sampling": s.sampling,
                                   "hooks": self.args.get("hooks", DEFAULT_HOOKS)}, req_to)
            msg["profile_tokens"] = n * s.batch
            msg["profile_scenario"] = s.name
            return msg
        except WorkerError as exc:
            return {"trace_events": [], "error": str(exc)[:500]}

    # --- result shaping ----------------------------------------------------

    def _score(self, per, per_offspec, offspec_mad, offspec_reps, off_target,
               cand_ready, ref_ready, diag, seed) -> dict:
        speedups = [v["decode_speedup"] for v in per.values()]
        score = math.exp(sum(math.log(max(x, 1e-9)) for x in speedups) / len(speedups))
        events = diag.get("trace_events", [])
        inclusive: dict[str, float] = {}
        for e in events:
            inclusive[e["component"]] = inclusive.get(e["component"], 0.0) + (e["end_ns"] - e["start_ns"]) / 1e9
        steps = diag.get("profile_tokens", 1) or 1
        calls = diag.get("kernel_launches", 0)
        op_s = diag.get("device_busy_s", 0.0)
        wall = diag.get("profiled_wall_s", 0.0) or 0.0
        busy_frac = op_s / wall if wall > 0 else 0.0
        per_step = (diag.get("two_point") or {}).get("per_step") or {}

        tier = int(self.args.get("tier_rank", 2))
        if tier == 1:
            cov = (self._gate or {}).get("coverage", "")
            held = (f"token ids exact on every timed and off-spec request; no dtype changed; "
                    f"logits within {float(self.args.get('logit_rtol', 1e-4)):g} relative on "
                    f"the sampled slice ({cov})")
        elif tier == 3:
            q = self._quality or {}
            st = q.get("stats") or {}
            ds = [d for d in (q.get("distances") or []) if d.get("gated")]
            d0 = ds[0] if ds else {}
            held = (f"accuracy {st.get('acc_cand', 0):.4f} vs the reference's "
                    f"{st.get('acc_ref', 0):.4f} on {st.get('n', 0)} gated "
                    f"{q.get('bench', '?')} questions (lost "
                    f"{st.get('b_ref_right_cand_wrong', 0)}, gained "
                    f"{st.get('c_ref_wrong_cand_right', 0)}; budget "
                    f"{d0.get('budget', 0):.2%} {d0.get('mode', '')})")
        else:
            held = "token ids exact on every timed and off-spec request"
        lines = [f"{score:.3f}x geomean decode-step speedup ({held}; "
                 f"{self.threads} thread, median of paired per-repetition ratios)."]
        for name, v in per.items():
            lines.append(
                f"  {name}: decode {v['decode_speedup']:.3f}x (ref {v['decode_ref_step_s'] * 1000:.1f}ms/step "
                f"vs cand {v['decode_cand_step_s'] * 1000:.1f}ms/step); end-to-end {v['speedup']:.3f}x "
                f"cand {v['cand_s'] * 1000:.0f}ms vs ref {v['ref_s'] * 1000:.0f}ms"
            )
        if per_offspec:
            lines.append("  off-spec (timed, outside the declared facts): "
                         + ", ".join(f"{k} {v:.3f}x" for k, v in sorted(per_offspec.items())))
        lines.append(f"  engine construction: cand {cand_ready['load_s']:.1f}s, ref {ref_ready['load_s']:.1f}s")
        if self._gate:
            g = self._gate
            lines.append(
                f"  tier-1 numeric gate: worst observed {g.get('observed', 0.0):.2e} relative "
                f"against a declared {g['declared_rtol']:.1e}; the reference disagrees with "
                f"itself by {g['reference_self_noise']:.2e}")
            if self._tie.get("positions"):
                t = self._tie
                lines.append(
                    f"  reference self-tie rate: {t['ties']}/{t['positions']} decode positions "
                    f"({t['rate'] * 100:.2f}%) have the reference's own top-2 logits closer than "
                    f"the tolerance (closest gap {t['closest_gap']:.2e})")
            if g.get("discriminating") is False:
                lines.append(
                    "  WARNING: the tier-1 numeric gate is not discriminating on this workload. "
                    f"The tightest top-2 margin ({g['token_decision_margin']:.2e}) is inside the "
                    f"tolerance ({g['declared_rtol']:.1e}), so any perturbation this gate admits "
                    "the token check would have caught anyway. Treat the numeric verdict as "
                    "uninformative, not as a pass.")
        if wall > 0:
            lines.append(
                f"  profile ({diag.get('profile_scenario')}, {diag.get('profile_tokens')} tokens): "
                f"{busy_frac * 100:.0f}% of wall inside aten ops, {calls} op calls "
                f"(~{calls / steps:.0f} per generated token). The other "
                f"{(1 - busy_frac) * 100:.0f}% is Python and dispatch.")
        for name, ps in (diag.get("by_scenario") or {}).items():
            if not ps.get("wall_s"):
                continue
            row = per.get(name) or {}
            nsteps = row.get("max_new_tokens") or 1
            measured = row.get("cand_s") or 0.0
            step_wall, step_ops = ps["wall_s"], ps.get("device_s") or 0.0
            fixed_wall = ps.get("fixed_wall_s") or 0.0
            # Both halves of this split come from the SAME two-point slope, so
            # they are comparable. Dividing the scored total by the step count
            # and subtracting the slope's op time instead would charge all of
            # prefill to the interpreter -- which, on this engine, is most of
            # the scenario and none of the interpreter.
            # Slope arithmetic on two noisy points can land just below zero.
            step_ops = max(step_ops, 0.0)
            share = step_ops / step_wall if step_wall > 0 else 0.0
            if share < 0.15:
                # torch.profiler's CPU activity sees aten ops. An engine that
                # has moved its hot path into its own compiled kernels, called
                # through ctypes, is invisible to it -- and the residual is
                # then NOT interpreter time, it is unattributed time. Calling
                # it interpreter would send the search after an overhead that
                # is not there, which is exactly the mistake this line was
                # rewritten once already to stop making.
                lines.append(
                    f"  {name} steady step (prefill removed by slope): {step_wall * 1000:.1f} ms, "
                    f"of which only {step_ops * 1000:.1f} ms ({share * 100:.0f}%) is inside aten "
                    f"ops across {ps['launches']:.0f} op calls/step. The remaining "
                    f"{(step_wall - step_ops) * 1000:.1f} ms is UNATTRIBUTED, not interpreter: "
                    "torch.profiler records aten ops, and work in a compiled kernel called "
                    "through ctypes is invisible to it. Profile that kernel yourself if you "
                    "want the split."
                )
            else:
                lines.append(
                    f"  {name} steady step (prefill removed by slope): {step_wall * 1000:.1f} ms = "
                    f"{step_ops * 1000:.1f} ms in ops + {(step_wall - step_ops) * 1000:.1f} ms "
                    f"interpreter ({(1 - share) * 100:.0f}%), "
                    f"{ps['launches']:.0f} op calls/step"
                )
            # Everything that does not scale with generated tokens: prefill and
            # setup. Reported as a share of the scenario because that is what
            # decides where the time is worth spending.
            rebuilt = fixed_wall + nsteps * step_wall
            resid = (measured - rebuilt) / measured if measured > 0 else 0.0
            lines.append(
                f"  {name} fixed cost (prefill + setup): {fixed_wall * 1000:.0f} ms, "
                f"{fixed_wall / measured * 100:.0f}% of the {measured * 1000:.0f} ms scenario. "
                f"Slope rebuild {rebuilt * 1000:.0f} ms vs {measured * 1000:.0f} ms measured, "
                f"residual {resid * 100:+.0f}% (the profiler inflates the run it measures; a "
                f"large residual means this split is indicative, not exact)."
            )
        lines.append(
            "  (both terms of the steady-step split come from the two-point slope over the same "
            "profiled runs, so they are comparable to each other; neither is the scored clock)"
        )
        if inclusive:
            top = sorted(inclusive.items(), key=lambda kv: kv[1], reverse=True)
            lines.append("  span time (inclusive): " + "  ".join(f"{k}={v * 1000:.1f}ms" for k, v in top))
        if diag.get("hooks_missing"):
            lines.append(f"  hooks not found (fine if you restructured): {', '.join(diag['hooks_missing'][:6])}")
        for k in diag.get("top_kernels", [])[:8]:
            lines.append(f"  op {k['device_ms']:.1f}ms x{k['count']}: {k['name']}")

        objectives = {"speedup": score, "load_s": float(cand_ready["load_s"])}
        for name, v in per.items():
            objectives[f"{name}_speedup"] = v["speedup"]
            objectives[f"{name}_ms_per_step"] = v["cand_ms_per_step"]
            objectives[f"{name}_decode_speedup"] = v["decode_speedup"]
            objectives[f"{name}_decode_ms_per_step"] = v["decode_cand_step_s"] * 1000
        objectives["device_busy_frac"] = busy_frac
        objectives["launches_per_token"] = calls / steps if steps else 0.0
        if per_offspec:
            vals = list(per_offspec.values())
            objectives["offspec_speedup"] = math.exp(
                sum(math.log(max(x, 1e-9)) for x in vals) / len(vals))
            # The worst-measured leg, the weakest leg's repetition count, and
            # an honestly computed precision flag. `offspec_precise` used to
            # be the literal True -- asserting a precision target this grader
            # never had, while the watchdog's own text told the reader the
            # measurement had run until it reached one.
            objectives["offspec_mad"] = max(offspec_mad.values())
            objectives["offspec_reps"] = min(offspec_reps.values())
            objectives["offspec_precise"] = all(m <= off_target for m in offspec_mad.values())
        if per_step.get("steady_busy_frac") is not None:
            # A two-point slope over two noisy profiled runs can land just
            # below zero. The feedback string already clamped; the published
            # objectives did not, so a surrogate fitting on them saw a
            # negative busy fraction while the text said 0%.
            objectives["steady_busy_frac"] = min(max(float(per_step["steady_busy_frac"]), 0.0), 1.0)
            objectives["steady_step_wall_s"] = max(float(per_step["wall_s"]), 0.0)
            objectives["steady_step_device_s"] = max(float(per_step["device_s"]), 0.0)
            objectives["steady_launches_per_step"] = max(float(per_step["launches"]), 0.0)

        if self._quality:
            st = self._quality.get("stats") or {}
            objectives["quality_acc_cand"] = float(st.get("acc_cand", 0.0))
            objectives["quality_acc_ref"] = float(st.get("acc_ref", 0.0))
            objectives["quality_lost"] = float(st.get("b_ref_right_cand_wrong", 0))
            objectives["quality_gained"] = float(st.get("c_ref_wrong_cand_right", 0))
            objectives["quality_n"] = float(st.get("n", 0))

        correctness = {"passed": True,
                       "level": str(self.args.get("equivalence_tier", "artifact_exact")),
                       "tier_rank": tier, "offspec_checked": bool(per_offspec)}
        if self._gate:
            correctness["logit_gate"] = self._gate
            correctness["reference_tie_rate"] = self._tie
        if self._quality:
            # Tier 3 forbids reporting a speedup without the quality numbers
            # that license it. Put them next to the verdict, not in a log.
            correctness["quality"] = self._quality
        metadata = {
            "correctness": correctness,
            "objectives": objectives,
            "scenarios": per,
            "offspec_scenarios": per_offspec,
            # Per scenario as well as aggregated, so a reader can check the
            # aggregate instead of trusting it.
            "offspec_mad": offspec_mad,
            "offspec_reps": offspec_reps,
            "offspec_mad_target": off_target,
            "per_stage_s": inclusive,
            "workload_seed": seed,
            "load_s": cand_ready["load_s"],
            "reference_load_s": ref_ready["load_s"],
            "diagnostics": {k: v for k, v in diag.items() if k != "trace_events"},
            "profile_by_scenario": diag.get("by_scenario") or {},
            "measurement_noise": {"repetitions": len(next(iter(per.values()))["cand_samples"]),
                                  "max_spread": max(v["spread"] for v in per.values()),
                                  "max_ratio_mad": max(v["ratio_mad"] for v in per.values())},
            "environment": {"accelerator": self._cpu_name(), "threads": self.threads,
                            "python": sys.version.split()[0]},
            "trace_events": events,
        }
        logs = Path(self.eval_logs_dir)
        (logs / "timing.json").write_text(json.dumps(
            {"scored_speedup": score, "scenarios": per, "offspec": per_offspec,
             "load_s": cand_ready["load_s"]}, indent=2), encoding="utf-8")
        (logs / "trace.json").write_text(json.dumps({"trace_events": events}), encoding="utf-8")
        (logs / "diagnostics.json").write_text(json.dumps(metadata["diagnostics"], indent=2), encoding="utf-8")
        return {"score": score, "feedback": "\n".join(lines), "metadata": metadata}

    def _incorrect(self, reason: str) -> dict:
        tier = int(self.args.get("tier_rank", 2))
        gate = ("Tier 1 is a hard gate: the raw logits must agree with the reference inside the "
                "declared relative tolerance, no parameter may change dtype, and the token ids "
                "must still match. Reassociating a float32 reduction is inside it; making the "
                "arithmetic cheaper is not."
                if tier == 1 else
                "Lossless is a hard gate: greedy token ids must match the reference exactly.")
        return {
            "score": 0.0,
            "feedback": f"wrong output: {reason}. {gate}",
            "metadata": {"correctness": {
                "passed": False,
                "level": str(self.args.get("equivalence_tier", "artifact_exact")),
                "tier_rank": tier,
                "logit_gate": self._gate or None,
                "quality": self._quality or None,
                "reason": reason[:1000]}},
        }

    def _fail(self, reason: str, crashed: bool = False) -> dict:
        return {"score": 0.0, "feedback": reason[-4000:],
                "metadata": {"correctness": {"passed": False, "crashed": crashed}}}

    # --- helpers -------------------------------------------------------------

    @staticmethod
    def _tail(path: Path, n: int = 2500) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")[-n:]
        except OSError:
            return "(no stderr)"

    @staticmethod
    def _cpu_name() -> str:
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                for key in ("model name", "Model name", "CPU part"):
                    if line.startswith(key):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return platform.machine() or "unknown"

    def _workload_seed(self) -> int:
        """Fresh per run (unknowable in advance), persisted so every eval in a
        run sees the same workload and scores are comparable across evals."""
        path = Path(self.private_dir) / "taskdata" / "workload_seed.json"
        if path.exists():
            try:
                return int(json.loads(path.read_text(encoding="utf-8"))["seed"])
            except (OSError, ValueError, KeyError):
                pass
        seed = int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".seed.", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"seed": seed}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return seed
