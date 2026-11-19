#!/usr/bin/env python3
"""Freeze the stock H3 answers that every candidate is graded against.

Run once at seed creation, and again whenever the scenario list or the engine
build changes:

    /root/h3/.venv/bin/python examples/h3_video/make_refdata.py

Writes two files from one engine load:

  taskdata/reference.json      private, graded — every prompt x every scenario
  seed/refdata/reference.json  public, for the seed's own bench.py only

Freezing is sound here because stock H3 was verified bit-exact reproducible on
this machine, both within a process and across process restarts. Scenarios are
read from task.yaml rather than restated, so the reference cannot drift away
from what the grader actually measures.

The worker subprocess is the grader's own ``_worker.py``, driven exactly as the
grader drives it, so the digest convention is identical by construction rather
than by agreement.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))

from h3_video_grader.workload import PromptPool, Scenario  # noqa: E402

WORKER = HERE / "grader" / "src" / "h3_video_grader" / "_worker.py"


def seed_for(prompt_idx: int) -> int:
    """Must match h3_video_grader.grader.Grader._seed_for."""
    return 1_000_000 + prompt_idx


def drive(model_dir: str, jobs: list[tuple[Scenario, int, str]], log: Path,
          dump_root: Path | None = None) -> dict:
    """One stock engine load; returns {f'{scenario_key}||{idx}': {digests, wall_s}}.

    `dump_root` is where raw tensors land; the default keeps the tier-1/2
    build writing exactly where it always did. `make_gold_refs.py` passes its
    own root so the tier-3 gold/floor set can be rebuilt without disturbing
    the frozen digests this script owns.
    """
    import os

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    out: dict[str, dict] = {}
    with open(log, "wb") as errlog:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(WORKER), "ref", str(HERE / "seed"), model_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errlog,
            text=True, bufsize=1, env=env,
        )
        try:
            ready = None
            t0 = time.time()
            while time.time() - t0 < 3600:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        raise RuntimeError(f"worker exited {proc.returncode}; see {log}")
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("event") == "ready":
                    ready = msg
                    break
            if ready is None:
                raise TimeoutError("worker never became ready")
            print(f"stock engine loaded in {ready['load_s']:.1f}s", flush=True)
            out["__stock_precision_flags__"] = ready.get("precision_flags", {})

            # One untimed warm-up: the first request on a fresh process pays
            # one-off setup that no later request does.
            s0, i0, p0 = jobs[0]
            proc.stdin.write(json.dumps({"cmd": "gen", "spec": s0.request(p0, seed_for(i0))}) + "\n")
            proc.stdin.flush()
            while True:
                raw = proc.stdout.readline()
                if not raw:
                    if proc.poll() is not None:
                        raise RuntimeError(f"worker exited {proc.returncode}; see {log}")
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("event") in ("done", "gen_error"):
                    break

            for n, (scen, idx, prompt) in enumerate(jobs, 1):
                req = scen.request(prompt, seed_for(idx))
                # Tier-3 (quality budget) needs the raw tensors so the grader can
                # compute an RMSE against them. Only the GRADED (private) entries
                # need tensors — that is what the grader compares. Local entries
                # (seed/refdata, for the agent's bench.py) stay digest-only:
                # their tensors would land in the git-packed seed and stall
                # `git add -A` on the slow NAS mount, and bench.py's job is
                # timing, not the authoritative quality gate.
                dump_to = None
                if idx < 10_000:
                    root = dump_root or (HERE / "taskdata_tensors")
                    dump_dir = root / f"{scen.key()}__{idx}"
                    dump_dir.mkdir(parents=True, exist_ok=True)
                    dump_to = str(dump_dir)
                t = time.perf_counter()
                proc.stdin.write(json.dumps({"cmd": "gen", "spec": req,
                                             "dump_to": dump_to}) + "\n")
                proc.stdin.flush()
                while True:
                    raw = proc.stdout.readline()
                    if not raw:
                        if proc.poll() is not None:
                            raise RuntimeError(f"worker exited {proc.returncode}; see {log}")
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if msg.get("event") == "gen_error":
                        raise RuntimeError(f"stock engine failed on {scen.name}/{idx}: "
                                           f"{msg.get('detail')}")
                    if msg.get("event") == "done":
                        break
                wall = time.perf_counter() - t
                out[f"{scen.key()}||{idx}"] = {
                    "scenario": scen.name,
                    "prompt_index": idx,
                    "seed": seed_for(idx),
                    "digests": msg["digests"],
                    "stock_wall_s": wall,
                }
                print(f"  [{n}/{len(jobs)}] {scen.name} prompt {idx}: {wall:.2f}s "
                      f"({len(msg['digests'])} arrays)", flush=True)
        finally:
            try:
                proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=120)
            except Exception:
                proc.kill()
    return out


def main() -> int:
    import yaml

    task = yaml.safe_load((HERE / "task.yaml").read_text())
    gargs = task["grader"]["args"]
    model_dir = gargs["pipeline_dir"]
    scenarios = [Scenario.from_dict(d) for d in gargs["shapes"]]
    offspec = [Scenario.from_dict(d) for d in gargs.get("offspec_shapes", [])]
    every = scenarios + offspec

    private = PromptPool.load(HERE / "taskdata" / "prompts.json")
    local = PromptPool.load(HERE / "seed" / "refdata" / "prompts.json")

    jobs: list[tuple[Scenario, int, str]] = []
    for scen in every:
        for i, p in enumerate(private.prompts):
            jobs.append((scen, i, p))
    n_private = len(jobs)
    # Local pool indices are offset so they can never collide with a graded key.
    for scen in scenarios:
        for i, p in enumerate(local.prompts):
            jobs.append((scen, 10_000 + i, p))

    print(f"{len(jobs)} stock generations "
          f"({n_private} graded, {len(jobs) - n_private} local)", flush=True)
    entries = drive(model_dir, jobs, HERE / "refdata_build.log")

    meta = {
        "built_at": time.time(),
        "pipeline_dir": model_dir,
        "engine": gargs.get("engine_build", "vllm-omni-0.30.0"),
        "note": ("Bit-exact stock answers. Stock H3 is reproducible on this machine "
                 "within a process and across restarts; see the task description."),
    }
    stock_flags = entries.pop("__stock_precision_flags__", {})
    meta["stock_precision_flags"] = stock_flags
    priv = {k: v for k, v in entries.items() if v["prompt_index"] < 10_000}
    loc = {k: v for k, v in entries.items() if v["prompt_index"] >= 10_000}

    (HERE / "taskdata" / "reference.json").write_text(
        json.dumps({**meta, "entries": priv}, indent=2))
    (HERE / "seed" / "refdata" / "reference.json").write_text(
        json.dumps({**meta, "entries": loc}, indent=2))
    print(f"wrote {len(priv)} graded and {len(loc)} local reference entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
