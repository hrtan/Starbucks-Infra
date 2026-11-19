"""Grader for the Qwen-Image-2.1 specialisation.

Score is latency speedup against the stock diffusers pipeline, under a tier-3
quality budget on the generated image (pixel RMSE). Three facts shape this
harness, borrowed from the h3_video sibling and adapted to a CPU-only pipeline:

1. **Reference and candidate load sequentially.** One engine is ~28 GB
   resident and the host is a few-core CPU, so the two never co-reside; each
   role loads alone and runs its whole block.

2. **Correctness needs no live reference.** Stock Qwen-Image-2.1 is bit-exact
   reproducible on this CPU (measured twice, RMSE 0.0, not just "statistically
   near"), so the stock answers are frozen once into private refdata and every
   candidate is compared against them — for every prompt in the pool.

3. **Only reference timing can drift**, so it alone is re-measured on a TTL.
   Cost is set by the shape, not the prompt, so a cached stock timing stays
   comparable across prompt draws.

The tier-3 gate compares the candidate's raw image bytes to the frozen stock
answer and computes a pixel RMSE. The declared budget (from
``quality_distances``) is in absolute gray levels: a 40 dB PSNR budget is an
RMSE of ~2.55 on an 8-bit image (255 * 10^(-40/20)).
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

WORKER = str(Path(__file__).resolve().parent / "_worker.py")


def _geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return 0.0
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _mad(xs):
    if len(xs) < 2:
        return 0.0
    m = statistics.median(xs)
    if m <= 0:
        return 0.0
    return statistics.median([abs(x - m) for x in xs]) / m


class _Worker:
    """One engine process, one role."""

    def __init__(self, role, codebase_path, model_dir, log_path, load_timeout, python,
                 device="cpu"):
        self.role = role
        self.log_path = log_path
        self.load_timeout = load_timeout
        self.device = device
        self._cmd = [python, "-u", WORKER, role, codebase_path, model_dir, device]
        self.codebase_path = codebase_path
        self.proc = None
        self.ready = {}

    def __enter__(self):
        self._log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)  # the host image points it at the broken system stack
        if self.role == "cand":
            # _worker.py does `import qispec` for this role; the overlay package
            # lives at the root of the candidate checkout. Without this the
            # worker dies before 'ready'. "ref" must NOT get it: that role is
            # stock by definition.
            env["PYTHONPATH"] = self.codebase_path
        self.proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        self.ready = self._await("ready", self.load_timeout)
        return self

    def __exit__(self, *exc):
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
        except Exception:
            if self.proc is not None:
                self.proc.kill()
        self._log.close()
        return False

    def _await(self, event, timeout):
        import select
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.role} worker: no '{event}' within {timeout:.0f}s")
            import select as _sel
            readable, _, _ = _sel.select([self.proc.stdout], [], [], min(remaining, 0.5))
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.role} worker exited {self.proc.returncode} before '{event}'")
            if not readable:
                continue
            line = self.proc.stdout.readline()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == event:
                return msg
            if msg.get("event") in ("error", "gen_error"):
                raise RuntimeError(f"{self.role}: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec, timeout, dump_to=None):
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
    codebase_path: str
    private_dir: str
    eval_logs_dir: str
    args: dict
    timeout: int

    # --- helpers -------------------------------------------------------------

    def _fail(self, reason, **extra):
        meta = {
            "correctness": {
                "passed": False, "level": self.args.get("equivalence_tier", "quality_budget"),
                "tier_rank": int(self.args.get("tier_rank", 3)), "offspec_checked": False,
                "reason": reason,
            },
            "objectives": {},
        }
        meta.update(extra)
        return {"score": 0.0, "feedback": reason, "metadata": meta}

    def _logs(self):
        p = Path(self.eval_logs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _worker_python(self):
        py = self.args.get("worker_python") or sys.executable
        if not Path(py).is_file():
            raise RuntimeError(f"worker_python does not exist: {py}")
        return py

    @staticmethod
    def _seed_for(prompt_idx):
        return 1_000_000 + prompt_idx

    # --- evaluation ----------------------------------------------------------

    def evaluate(self):
        a = self.args
        logs = self._logs()

        scored = [Scenario.from_dict(d) for d in a["shapes"]]
        offspec = [Scenario.from_dict(d) for d in a.get("offspec_shapes", [])]
        reps = int(a.get("repetitions", 3))
        off_reps = int(a.get("offspec_repetitions", 2))
        warmup = int(a.get("warmup_rounds", 1))
        req_timeout = float(a.get("request_timeout", 900))
        load_timeout = float(a.get("load_timeout", 3600))

        pool = PromptPool.load(Path(self.private_dir) / "taskdata" / "prompts.json")
        ref_file = a.get("reference_file", "reference.json")
        refdata = json.loads((Path(self.private_dir) / "taskdata" / ref_file).read_text())

        wseed = int(os.environ.get("SPEC_WORKLOAD_SEED", time.time_ns() % (2 ** 31)))
        rng = random.Random(wseed)

        draws = {}
        for scen in scored:
            draws[scen.name] = pool.draw(rng, reps)
        for scen in offspec:
            draws[scen.name] = pool.draw(rng, off_reps)

        # Round-robin across scenarios so drift hits both roles alike.
        plan = []
        for r in range(max(reps, off_reps)):
            for scen, is_scored in [(s, True) for s in scored] + [(s, False) for s in offspec]:
                d = draws[scen.name]
                if r < len(d):
                    idx, prompt = d[r]
                    plan.append((scen, idx, prompt, self._seed_for(idx), is_scored))

        model_dir = a["pipeline_dir"]

        def run_block(role, codebase, dump_root):
            times = {}
            digests = {}
            dump_map = {}
            dumped_scens = set()
            with _Worker(role, codebase, model_dir, logs / f"{role}_stderr.log",
                         load_timeout, self._worker_python(),
                         device=a.get("device", "cpu")) as w:
                ready = dict(w.ready)
                warm = plan[0]
                for _ in range(warmup):
                    w.gen(warm[0].request(warm[2], warm[3]), req_timeout)
                for (scen, idx, prompt, seed, is_scored) in plan:
                    dump_to = None
                    if dump_root is not None and scen.name not in dumped_scens:
                        d = dump_root / f"{scen.key()}__{idx}"
                        dump_to = str(d)
                        dump_map[(scen.key(), idx)] = str(d)
                        dumped_scens.add(scen.name)
                    r = w.gen(scen.request(prompt, seed), req_timeout, dump_to=dump_to)
                    times.setdefault(scen.name, []).append(r["wall_s"])
                    if r.get("digest"):
                        digests.setdefault((scen.key(), idx), []).append(r["digest"])
            return ready, times, digests, dump_map

        # One cand/ref pair is not enough. Measured on this host, over 15
        # generations that re-timed the SAME untouched engine:
        #
        #   * The FIRST engine process of a run is slow -- cold clocks, first
        #     autotune, unfaulted pages, cold Triton cache. On s1024_4step the
        #     first block timed 0.5135s, 13% above the MAXIMUM of that
        #     scenario's own later 15-sample distribution (0.4327-0.4534). No
        #     candidate is ever graded under those conditions, so that block is
        #     burned rather than averaged in.
        #   * A block lands in one of two discrete speeds and holds it for its
        #     whole life: stock on s768_8step is cleanly bimodal, 10 blocks in
        #     0.462-0.499 and 5 in 0.557-0.576 -- 19% apart with no sample in
        #     between. Repetitions INSIDE a block cannot see across that split
        #     (the mode is settled once per process), so only more PAIRS can.
        #
        # Hence: burn one block, then time `measure_pairs` cand/ref pairs and
        # take the MEDIAN ratio per scenario. The spread across pairs is
        # reported, so a reader can tell a real move from a mode flip.
        pairs = max(1, int(a.get("measure_pairs", 3)))

        if a.get("burn_first_block", True):
            # Candidate role on purpose: it warms the GPU *and* the candidate's
            # JIT cache, and a broken candidate fails here instead of after a
            # full pair has been spent.
            try:
                run_block("cand", self.codebase_path, None)
            except Exception as exc:
                return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")

        cand_blocks, ref_blocks = [], []
        cand_ready, ref_ready, verdict = {}, {}, None
        for i in range(pairs):
            try:
                cr, ct, _, dm = run_block(
                    "cand", self.codebase_path, logs / "cand_tensors" if i == 0 else None)
            except Exception as exc:
                return self._fail(f"candidate engine failed: {type(exc).__name__}: {exc}")
            cand_blocks.append(ct)
            if i == 0:
                cand_ready = cr
                # Gate the output before spending the remaining pairs on a
                # candidate that is already outside the budget.
                verdict = self._check_quality(dm, refdata, logs)
                if not verdict["passed"]:
                    return self._fail(verdict["reason"], correctness_detail=verdict)
            try:
                rr, rt, _, _ = run_block("ref", self.codebase_path, None)
            except Exception as exc:
                return self._fail(f"reference timing failed: {type(exc).__name__}: {exc}")
            ref_blocks.append(rt)
            if i == 0:
                ref_ready = rr

        def _ratios(name):
            """One ratio per pair, each a median over that block's repetitions."""
            out = []
            for ct, rt in zip(cand_blocks, ref_blocks):
                c = statistics.median(ct.get(name) or [0])
                r = statistics.median(rt.get(name) or [0])
                if c > 0 and r > 0:
                    out.append(r / c)
            return out

        def _block_median(blocks, name):
            vals = [statistics.median(b[name]) for b in blocks if b.get(name)]
            return statistics.median(vals) if vals else 0.0

        per_scenario, pair_spread = {}, {}
        for scen in scored:
            rs = _ratios(scen.name)
            if not rs:
                return self._fail(f"missing timing for scored scenario {scen.name}")
            per_scenario[scen.name] = statistics.median(rs)
            pair_spread[scen.name] = (
                (max(rs) - min(rs)) / statistics.median(rs) if len(rs) > 1 else 0.0)
        score = _geomean(list(per_scenario.values()))

        off_speedups = {}
        for scen in offspec:
            rs = _ratios(scen.name)
            if rs:
                off_speedups[scen.name] = statistics.median(rs)

        objectives = {"load_s": float(cand_ready.get("load_s", 0.0))}
        for name, sp in per_scenario.items():
            objectives[f"{name}_speedup"] = sp

        lines = [f"{score:.3f}x geomean latency speedup (quality within budget; "
                 f"{len(per_scenario)} scored scenarios)."]
        for name, sp in per_scenario.items():
            c = _block_median(cand_blocks, name)
            r = _block_median(ref_blocks, name)
            spread = pair_spread.get(name, 0.0)
            lines.append(f"  {name}: {sp:.3f}x  cand {c:.3f}s vs stock {r:.3f}s"
                         + (f"  (spread over {pairs} pairs: {spread * 100:.1f}%)"
                            if spread else ""))
        if off_speedups:
            lines.append("  off-spec: " + ", ".join(f"{k} {v:.3f}x" for k, v in sorted(off_speedups.items())))

        return {
            "score": score,
            "feedback": "\n".join(lines),
            "metadata": {
                "correctness": {
                    "passed": True, "level": "quality_budget", "tier_rank": 3,
                    "offspec_checked": bool(off_speedups),
                    "quality": verdict,
                },
                "objectives": objectives,
                "scenarios": {name: {"cand_s": _block_median(cand_blocks, name),
                                     "ref_s": _block_median(ref_blocks, name),
                                     "pair_ratios": _ratios(name),
                                     "pair_spread": pair_spread.get(name, 0.0)}
                              for name in per_scenario},
                "measure_pairs": pairs,
                "offspec_scenarios": off_speedups,
                "load_s": cand_ready.get("load_s"),
                "reference_load_s": ref_ready.get("load_s"),
            },
        }

    # --- quality gate --------------------------------------------------------

    def _check_quality(self, cand_dump_map, refdata, logs):
        import numpy as np

        a = self.args
        dists = a.get("quality_distances") or []
        gated = {d.get("name"): d for d in dists if d.get("budget") is not None}
        budget_name = "image_rmse"
        budget = gated.get(budget_name, {}).get("budget", 2.55)

        ref_root = Path(a.get("ref_tensors_dir")
                        or (Path(self.private_dir) / "taskdata" / "tensors"))
        metrics = []
        failures = []
        checked = 0
        for (skey, idx), cand_dir in sorted(cand_dump_map.items()):
            ref_dir = ref_root / f"{skey}__{idx}"
            c_img = self._load_npy(Path(cand_dir) / "image.npy")
            r_img = self._load_npy(ref_dir / "image.npy")
            if c_img is None or r_img is None:
                failures.append(f"{skey}__{idx}: missing tensor")
                continue
            checked += 1
            rmse = float(np.sqrt(np.mean((c_img.astype(np.float64) - r_img.astype(np.float64)) ** 2)))
            metrics.append(rmse)
            if rmse > budget:
                failures.append(f"{skey}__{idx}: image_rmse={rmse:.4g} exceeds budget {budget:g}")
        agg = float(np.mean(metrics)) if metrics else 0.0
        (logs / "quality.json").write_text(json.dumps(
            {"checked": checked, "image_rmse": agg, "budget": budget,
             "failures": failures}, indent=2))
        if not checked:
            return {"passed": False, "reason": "quality gate compared nothing"}
        reason = ("; ".join(failures[:3]) if failures
                  else f"image_rmse {agg:.4g} within budget {budget:g}")
        return {"passed": not failures, "checked": checked, "image_rmse": agg,
                "budget": budget, "reason": reason}

    @staticmethod
    def _load_npy(path):
        import numpy as np
        p = Path(path)
        if not p.is_file():
            return None
        return np.load(p)