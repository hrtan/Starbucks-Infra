#!/usr/bin/env python3
"""Prove the stock baseline clears its own gate on EVERY prompt, before a run.

    /opt/venv/bin/python3 examples/h3_video/verify_gate.py

Why this exists. The grader draws prompts at random per evaluation, so a
baseline grade only ever exercises one (scenario, prompt) pair per scenario.
Twice in a row a gate was declared sound on the strength of one such draw and
then failed the baseline on the next, because the draw had simply missed the
prompt where the assumption broke:

  - `mel_vs_gold` gated: v832_4s_32step prompt 4 sat 0.496 from gold where its
    11-step floor sat 0.255. Audio distance is not monotone in step count.
  - `hf_energy_floor` anchored to the floor reference: p256_4s_8step prompt 5
    measured 4.511 against a floor of 5.286. Detail is not monotone either --
    an unconverged low-step render carries more high-frequency energy, not
    less.

Validating on one random draw is not validating. This walks all 9 scenarios x
12 prompts against the frozen references and reports every violation, with no
GPU and no engine: the candidate it feeds the gate is stock at the scenario's
own step count, which is exactly what the baseline produces.

Exit 0 means the baseline cannot fail the gate for quality reasons on any
draw. Run it after any change to the contract, the floors, or quality.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))

from h3_video_grader.grader import Grader          # noqa: E402
from h3_video_grader.workload import PromptPool, Scenario   # noqa: E402


def main() -> int:
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    g = task["grader"]["args"]
    root = Path(g["ref_tensors_dir"])
    gold_steps = int(g.get("gold_steps", 50))
    scens = ([Scenario.from_dict(d) for d in g["shapes"]]
             + [Scenario.from_dict(d) for d in g.get("offspec_shapes", [])])
    by_key = {s.key(): s for s in scens}
    prompts = PromptPool.load(HERE / "taskdata" / "prompts.json").prompts

    gr = Grader.__new__(Grader)
    gr.private_dir = "/tmp"
    gr.args = {"ref_tensors_dir": str(root), "gold_steps": gold_steps,
               "quality_distances": [{"name": d["name"], "budget": d["budget"]}
                                     for d in task["spec"]["equivalence_contract"]["distance"]]}
    logs = Path("/tmp/verify_gate")
    logs.mkdir(exist_ok=True)

    bad, worst = [], {}
    for s in scens:
        for i in range(len(prompts)):
            # Scenario.key() already ends in ".../<audio_flow_shift>", so the
            # directory is key + "__<idx>" -- not key / "...__<idx>".
            own = root / f"{s.key()}__{i}"
            cand = own if own.is_dir() else None
            if cand is None:
                bad.append(f"{s.name}|{i}: no stock@{s.steps} tensors at {own}")
                continue
            v = gr._check_quality({(s.key(), i): str(cand)}, by_key, logs)
            q = json.loads((logs / "quality.json").read_text())
            for key, row in q.get("per_sample", {}).items():
                m, f = row["measured"], row["floor"]
                for name, val in m.items():
                    base = f.get(name)
                    if base is None:
                        continue
                    r = val / base if base else (0.0 if val == 0 else float("inf"))
                    prev = worst.get(name)
                    if prev is None or r > prev[0]:
                        worst[name] = (r, key)
            if not v["passed"]:
                bad.append(f"{s.name}|{i}: {v['reason']}")

    n = len(scens) * len(prompts)
    print(f"checked {n} (scenario, prompt) pairs against the frozen references")
    print("\nworst ratio of measured-to-threshold seen, per metric:")
    for name, (r, where) in sorted(worst.items()):
        print(f"  {name:20} {r:7.3f}  at {where}")
    if bad:
        print(f"\n{len(bad)} VIOLATION(S) -- the baseline can fail on these draws:")
        for b in bad[:20]:
            print(f"  {b}")
        return 1
    print("\nno violations: the stock baseline clears the gate on every prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
