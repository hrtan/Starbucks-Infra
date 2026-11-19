#!/usr/bin/env python3
"""Re-time the evolved champion at the production shape, under the same gate.

The evolution scores on scaled-down shapes (2.0 s and 7.1 s) so a generation
fits in minutes. Production is 1344x768, 8 s, 50 steps -- about 283 s measured
end to end. Fixed per-request overheads are a much larger share of a small
request, and all the winning candidates attack exactly those, so the speedup
is expected to shrink here. This measures by how much, and re-checks
bit-exactness at a shape no frozen reference covers.

Takes /tmp/h3_video_gpu.lock, so it queues behind the live evolution rather
than competing with it for a device that fits one engine.
"""
from __future__ import annotations

import fcntl
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORKER = ("/mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler/examples/h3_video"
          "/grader/src/h3_video_grader/_worker.py")
# The champion checkout must be materialised first (git worktree/checkout of
# the winning commit from the run repo) — it does not survive a machine move.
CHAMPION = "/mnt/workspace/tanhaoru_thr/h3/champion"
MODEL = "/root/models/MiniMax-H3/FL2VA"
LOCK = "/tmp/h3_video_gpu.lock"

SHAPE = dict(width=1344, height=768, duration=8.0, steps=50, task="t2va",
             fps=24, aspect_ratio="16:9", flow_shift=12.0, audio_flow_shift=3.0)
PROMPTS = [
    "A lighthouse keeper climbs a spiral staircase at dawn while gulls call outside the glass.",
    "A potter centres clay on a spinning wheel, water splashing, the wheel humming steadily.",
]
WARMUP = 1
REPS = 2


def free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    used, total = (int(x) for x in out.split(","))
    return total - used


def wait_for_device(need_mib: int = 150000, timeout: int = 5400) -> None:
    """Hold until the device is actually free, not merely lock-free.

    The lock only binds processes that take it. Worktrees created before the
    seed's bench.py learned to lock -- and any bench.py an agent has since
    edited -- load the model without it, so "I hold the lock" does not imply
    "the device is empty". Checking the hardware is the only honest test.
    """
    t0 = time.time()
    announced = False
    while time.time() - t0 < timeout:
        if free_mib() >= need_mib:
            if announced:
                print(f"  device free again after {time.time() - t0:.0f}s", flush=True)
            return
        if not announced:
            print(f"  device busy ({free_mib()} MiB free, need {need_mib}); "
                  "an unlocked bench is running -- waiting", flush=True)
            announced = True
        time.sleep(15)
    raise SystemExit(f"device still busy after {timeout}s")


def run_role(role: str, codebase: str, log: Path, attempts: int = 4) -> dict:
    for attempt in range(1, attempts + 1):
        wait_for_device()
        try:
            # Lock only once the device is actually free. Holding it while
            # waiting blocks the evolution's grader -- which does respect the
            # lock -- while doing nothing about the unlocked bench that is the
            # real occupant. Re-check free memory under the lock, because an
            # unlocked process can still have taken the device in between.
            with open(LOCK, "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    if free_mib() < 150000:
                        raise OutOfMemory()
                    return _run_role_once(role, codebase, log)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        except OutOfMemory:
            print(f"  [{role}] attempt {attempt}: lost the device to an unlocked "
                  "process, retrying", flush=True)
            time.sleep(60)
    raise SystemExit(f"{role}: out of memory on every one of {attempts} attempts")


class OutOfMemory(Exception):
    pass


def _run_role_once(role: str, codebase: str, log: Path) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    p = subprocess.Popen(
        ["/root/h3/.venv/bin/python", "-u", WORKER, role, codebase, MODEL],
        # (engine venv: rebuilt on this box, see README "Environment notes")
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "wb"),
        text=True, bufsize=1, env=env)

    def wait(event, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = p.stdout.readline()
            if not line:
                if p.poll() is not None:
                    raise SystemExit(f"{role} worker exited {p.returncode}; see {log}")
                continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("event") == event:
                return m
            if m.get("event") in ("error", "gen_error"):
                raise SystemExit(f"{role}: {m.get('detail')}")
        raise SystemExit(f"{role}: timeout waiting for {event}")

    def exited_oom() -> bool:
        try:
            tail = Path(log).read_bytes()[-20000:].decode("utf-8", "replace")
        except Exception:
            return False
        return "CUDA out of memory" in tail or "OutOfMemoryError" in tail

    try:
        ready = wait("ready", 3600)  # NAS load can exceed 30 min
    except SystemExit:
        if exited_oom():
            raise OutOfMemory()
        raise
    print(f"  [{role}] loaded in {ready['load_s']:.1f}s, "
          f"overlay={len(ready.get('overlay') or [])} module(s)", flush=True)

    times, digests = [], []
    for i in range(WARMUP + REPS):
        spec = dict(SHAPE, prompt=PROMPTS[i % len(PROMPTS)], seed=4242 + (i % len(PROMPTS)))
        p.stdin.write(json.dumps({"cmd": "gen", "spec": spec}) + "\n")
        p.stdin.flush()
        r = wait("done", 3600)
        tag = "warmup" if i < WARMUP else f"rep{i - WARMUP + 1}"
        print(f"  [{role}] {tag}: {r['gen_s']:.2f}s", flush=True)
        if i >= WARMUP:
            times.append(r["gen_s"])
            digests.append({k: v["sha256"] for k, v in sorted(r["digests"].items())})

    p.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
    p.stdin.flush()
    try:
        p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
    return {"times": times, "digests": digests, "load_s": ready["load_s"]}


def main() -> int:
    print(f"production shape: {SHAPE['width']}x{SHAPE['height']}, "
          f"{SHAPE['duration']}s, {SHAPE['steps']} steps; "
          f"{WARMUP} warmup + {REPS} reps per side", flush=True)
    # Each role locks for itself, so the evolution's grader can interleave
    # between the two halves instead of waiting out the whole comparison.
    stock = run_role("ref", CHAMPION, Path("/mnt/workspace/tanhaoru_thr/h3/prod_ref.log"))
    champ = run_role("cand", CHAMPION, Path("/mnt/workspace/tanhaoru_thr/h3/prod_cand.log"))

    s, c = statistics.median(stock["times"]), statistics.median(champ["times"])
    print()
    print(f"stock    : {['%.2f' % t for t in stock['times']]}  median {s:.2f}s")
    print(f"champion : {['%.2f' % t for t in champ['times']]}  median {c:.2f}s")
    print(f"speedup  : {s / c:.4f}x   ({s - c:+.2f}s per 8-second video)")

    exact = stock["digests"] == champ["digests"]
    print(f"bit-exact: {'YES' if exact else 'NO'} "
          f"({len(stock['digests'][0])} arrays per request)")
    if not exact:
        for i, (a, b) in enumerate(zip(stock["digests"], champ["digests"])):
            for k in a:
                if a[k] != b.get(k):
                    print(f"  rep{i+1} MISMATCH on {k}: {a[k][:16]} vs {str(b.get(k))[:16]}")
    json.dump({"stock": stock["times"], "champion": champ["times"],
               "speedup": s / c, "bit_exact": exact, "shape": SHAPE},
              open("/mnt/workspace/tanhaoru_thr/h3/prodcheck.json", "w"), indent=2)
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
