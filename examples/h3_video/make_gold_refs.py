#!/usr/bin/env python3
"""Freeze the tier-3 gold/floor references and compute the quality thresholds.

    /root/h3/.venv/bin/python examples/h3_video/make_gold_refs.py

The tier-3 gate asks one question per sample:

    is the candidate no further from GOLD than STOCK AT floor_steps is?

so it needs two frozen stock outputs per (scenario, prompt): gold, which is
stock at `grader.args.gold_steps` for that shape, and floor, which is stock at
that scenario's declared `floor_steps`. Neither is ever generated at grade
time -- the thresholds are computed here, once, and written to floors.json
beside the tensors, so a grade pays for one comparison per sample and no extra
generation at all.

Nothing here runs at a scenario's own declared step count. That reference used
to exist and is now unnecessary: `video_rmse` survives only as a reported
number, and it is reported against gold like everything else.

Keys are `Scenario.key()`, which embeds the step count, so the gold and floor
sets live in the same tree as any other reference without colliding. Reruns
skip (shape, steps, prompt) triples whose tensors are already on disk, so an
interrupted build resumes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))

from h3_video_grader.workload import PromptPool, Scenario  # noqa: E402
from make_refdata import drive, seed_for  # noqa: E402


def needed(scenarios, offspec, gold_steps):
    """Every distinct (shape, steps) the gate will look for, deduped.

    A shape appears once for gold no matter how many scenarios share it, and
    two scenarios that happen to declare the same floor share that reference
    too -- without this the 50-step and 6-step legs of 448x256/4s would each
    pay for their own copy of the same gold.
    """
    want: dict[str, Scenario] = {}
    for s in list(scenarios) + list(offspec):
        # Three references per scenario, not two. `s` itself is the anchor for
        # the destruction guards: they are not a budget and must not assume
        # that detail or loudness move monotonically with step count -- they
        # do not. Measured on the frozen ladder, hf_energy at a scenario's own
        # step count ranged 0.85x to 1.29x of its floor reference's, scattered
        # around 1, and the stock baseline failed its own gate twice because of
        # it. Anchored to stock at the SAME request, the baseline passes by
        # construction and the guard still catches destruction.
        for variant in (s.at_steps(gold_steps),
                        s.at_steps(s.floor_steps or gold_steps),
                        s):
            want.setdefault(variant.key(), variant)
    return want


def main() -> int:
    import yaml

    task = yaml.safe_load((HERE / "task.yaml").read_text())
    gargs = task["grader"]["args"]
    model_dir = gargs["pipeline_dir"]
    gold_steps = int(gargs.get("gold_steps", 50))
    root = Path(gargs["ref_tensors_dir"])
    root.mkdir(parents=True, exist_ok=True)

    scored = [Scenario.from_dict(d) for d in gargs["shapes"]]
    offspec = [Scenario.from_dict(d) for d in gargs.get("offspec_shapes", [])]
    pool = PromptPool.load(HERE / "taskdata" / "prompts.json")

    want = needed(scored, offspec, gold_steps)
    jobs, skipped = [], 0
    for key, variant in sorted(want.items()):
        for i, p in enumerate(pool.prompts):
            if (root / f"{key}__{i}" / "[0]_images[0].npy").is_file():
                skipped += 1
                continue
            jobs.append((variant, i, p))

    print(f"{len(want)} distinct (shape, steps) references x {len(pool.prompts)} prompts "
          f"= {len(want) * len(pool.prompts)} total; {skipped} already on disk, "
          f"{len(jobs)} to generate", flush=True)
    for key, v in sorted(want.items()):
        tag = "gold " if v.steps == gold_steps else "floor"
        print(f"  {tag} {v.width}x{v.height} d{v.duration} s{v.steps}", flush=True)

    if jobs:
        t0 = time.time()
        drive(model_dir, jobs, HERE / "gold_refs_build.log", dump_root=root)
        print(f"generated {len(jobs)} references in {(time.time() - t0) / 60:.1f} min",
              flush=True)

    # ---- thresholds -----------------------------------------------------
    # Computed here and frozen, because lpips(floor, gold) is a constant: it
    # depends on nothing a candidate can touch. Doing it at grade time would
    # double the per-generation cost of the gate for an answer that never
    # changes.
    import numpy as np

    from h3_video_grader import quality as Q

    def load(key, idx, which):
        f = root / f"{key}__{idx}" / which
        return np.load(f) if f.is_file() else None

    entries, missing = {}, []
    for s in scored + offspec:
        gk, fk, ok = s.gold_key(gold_steps), s.floor_key(gold_steps), s.key()
        for i in range(len(pool.prompts)):
            g_vid = load(gk, i, "[0]_images[0].npy")
            f_vid = load(fk, i, "[0]_images[0].npy")
            o_vid = load(ok, i, "[0]_images[0].npy")
            g_aud = load(gk, i, "[0]__multimodal_output_audio.npy")
            f_aud = load(fk, i, "[0]__multimodal_output_audio.npy")
            o_aud = load(ok, i, "[0]__multimodal_output_audio.npy")
            if any(x is None for x in (g_vid, f_vid, g_aud, f_aud, o_vid, o_aud)):
                missing.append(f"{s.name}|{i}")
                continue
            # Driven by the registry, not by a second hand-written list:
            # the first version of this enumerated the metrics here, a metric
            # was added to METRICS, and every floor silently lacked it until
            # the gate refused all nine samples with "floor has no ...".
            # `_check_quality` walks METRICS the same way, so the two cannot
            # drift apart again.
            row = {}
            for name, spec in Q.METRICS.items():
                if spec["kind"] == "floor":
                    # Destruction guard: anchored to stock at the SAME request.
                    row[name] = spec["fn"](o_vid if spec["on"] == "video" else o_aud)
                else:
                    # Budget / reported: how far stock-at-floor_steps sits
                    # from gold, which is the trade the contract declares.
                    args = (f_vid, g_vid) if spec["on"] == "video" else (f_aud, g_aud)
                    row[name] = spec["fn"](*args)
            row.update({"floor_steps": s.floor_steps or gold_steps,
                        "gold_key": gk, "floor_key": fk, "own_key": ok})
            entries[f"{s.name}|{i}"] = row
        done = [k for k in entries if k.startswith(f"{s.name}|")]
        if done:
            lp = [entries[k]["lpips_vs_gold"] for k in done]
            print(f"  {s.name:18} floor@{s.floor_steps or gold_steps:<3} "
                  f"lpips(floor,gold) = {np.mean(lp):.4f} "
                  f"[{min(lp):.4f}..{max(lp):.4f}] over {len(done)} prompts", flush=True)

    out = {"built_at": time.time(), "gold_steps": gold_steps,
           "frames_per_comparison": Q.FRAMES, "entries": entries}
    (root / "floors.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {len(entries)} floor thresholds to {root / 'floors.json'}")
    if missing:
        print(f"MISSING tensors for {len(missing)} (scenario, prompt) pairs: "
              f"{missing[:5]}{' ...' if len(missing) > 5 else ''}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
