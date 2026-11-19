#!/usr/bin/env python3
"""Freeze the stock Qwen-Image-2.1 answers every candidate is graded against.

    PYTHONPATH= SPEC_THREADS=4 \
      /tmp/qwenimage_venv/bin/python examples/qwen_image/make_refdata.py

Each (scenario, prompt) generation runs in its OWN subprocess. This is not a
performance preference: the cgroup ceiling here is 32 GB and a loaded pipeline
is ~28 GB of file-mapped weights, so two generations in one process would
accumulate activations past the ceiling and get OOM-killed (exit 137).

Writes:
  taskdata/reference.json       private, graded — every prompt x every scenario
  taskdata/tensors/            frozen .npy images for the tier-3 RMSE gate
  seed/refdata/reference.json  public, for the seed's bench.py only
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))

from qwen_image_grader.workload import PromptPool, Scenario  # noqa: E402

MODEL_DIR = os.environ.get("QWEN_IMAGE_MODEL_DIR", "/tmp/speccomp_models/Qwen-Image-2.1")
TENSORS = HERE / "taskdata" / "tensors"
GEN_ONE = HERE / "_gen_one.py"
WORKER_PY = os.environ.get("QWEN_IMAGE_WORKER_PY", "/tmp/qwenimage_venv/bin/python")
LOCAL_INDEX_OFFSET = 10_000


def seed_for(prompt_idx):
    return 1_000_000 + prompt_idx


def gen_one(scen, idx, prompt, is_private) -> dict:
    """One stock generation in a fresh subprocess."""
    out_npy = None
    if is_private:
        d = TENSORS / f"{scen.key()}__{idx}"
        d.mkdir(parents=True, exist_ok=True)
        out_npy = str(d / "image.npy")
    else:
        out_npy = str(HERE / "seed" / "refdata" / f"tmp_{scen.key()}__{idx}.npy")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["QWEN_IMAGE_MODEL_DIR"] = MODEL_DIR
    r = subprocess.run(
        [WORKER_PY, str(GEN_ONE), prompt, str(scen.width), str(scen.height),
         str(scen.steps), str(seed_for(idx)), out_npy],
        capture_output=True, text=True, timeout=1800, env=env,
    )
    if r.returncode != 0:
        # The real error is in the tail of stderr, but W1020/tqdm chatter can
        # dominate the head. Surface the last line(s) that mention an actual
        # failure, plus the return code.
        tail = "\n".join(l for l in r.stderr.splitlines()
                         if "Error" in l or "error" in l or "Killed" in l
                         or "Traceback" in l or "Exception" in l)[-3000:]
        raise RuntimeError(f"gen_one failed for {scen.name}/{idx} (rc={r.returncode}): {tail or r.stderr[-500:]}")
    for line in reversed(r.stdout.strip().splitlines()):
        if line.lstrip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"no JSON from gen_one for {scen.name}/{idx}")


def main() -> int:
    import yaml

    task = yaml.safe_load((HERE / "task.yaml").read_text())
    gargs = task["grader"]["args"]
    scenarios = [Scenario.from_dict(d) for d in gargs["shapes"]]
    offspec = [Scenario.from_dict(d) for d in gargs.get("offspec_shapes", [])]
    every = scenarios + offspec

    private = PromptPool.load(HERE / "taskdata" / "prompts.json")
    local = PromptPool.load(HERE / "seed" / "refdata" / "prompts.json")

    entries = {}
    total = len(every) * len(private.prompts) + len(scenarios) * len(local.prompts)
    n = 0
    for scen in every:
        for i, p in enumerate(private.prompts):
            rec = gen_one(scen, i, p, True)
            key = f"{scen.key()}||{i}"
            entries[key] = {"scenario": scen.name, "prompt_index": i,
                            "seed": seed_for(i), "digests": rec,
                            "stock_wall_s": rec["wall_s"]}
            n += 1
            print(f"  [{n}/{total}] {scen.name} prompt{i}: {rec['wall_s']:.1f}s", flush=True)
    for scen in scenarios:
        for i, p in enumerate(local.prompts):
            idx = LOCAL_INDEX_OFFSET + i
            rec = gen_one(scen, idx, p, False)
            out_npy = HERE / "seed" / "refdata" / f"tmp_{scen.key()}__{idx}.npy"
            key = f"{scen.key()}||{idx}"
            entries[key] = {"scenario": scen.name, "prompt_index": idx,
                            "seed": seed_for(idx), "digests": rec,
                            "stock_wall_s": rec["wall_s"]}
            out_npy.unlink(missing_ok=True)  # local entries stay digest-only
            n += 1
            print(f"  [{n}/{total}] {scen.name} local{idx}: {rec['wall_s']:.1f}s", flush=True)

    meta = {"built_at": __import__("time").time(), "pipeline_dir": MODEL_DIR,
            "note": "Bit-exact stock Qwen-Image-2.1 answers (CPU, reproducible)."}
    priv = {k: v for k, v in entries.items() if v["prompt_index"] < LOCAL_INDEX_OFFSET}
    loc = {k: v for k, v in entries.items() if v["prompt_index"] >= LOCAL_INDEX_OFFSET}

    (HERE / "taskdata" / "reference.json").write_text(
        json.dumps({**meta, "entries": priv}, indent=2))
    (HERE / "seed" / "refdata" / "reference.json").write_text(
        json.dumps({**meta, "entries": loc}, indent=2))
    print(f"wrote {len(priv)} graded and {len(loc)} local reference entries", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())