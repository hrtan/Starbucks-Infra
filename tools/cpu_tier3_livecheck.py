#!/usr/bin/env python3
"""Both directions of the qwen_cpu TIER 3 gate, against the real grader.

    python3 tools/cpu_tier3_livecheck.py [--run-dir .../results/check-t3]

Tier 3's whole claim is that it gates on ANSWERS and not on the token
stream. That claim has two halves and only one of them is about catching
cheats:

- a candidate that loses a gated question must be refused, and
- a candidate that rewrites every token it emits, while still answering
  every gated question correctly, must be ACCEPTED.

The second is the one that proves the tier exists. If it is refused, some
path is still comparing tokens and tier 3 is tier 2 under another name --
which would be invisible in a run's output, because every candidate would
simply look conservative.

Needs a run directory built from the tier-3 task:

    python3 -m speccomp.driver --task examples/qwen_cpu_t3/task_t3_cpu.yaml \
        --run-dir examples/qwen_cpu_t3/results/check-t3 --check
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "examples" / "qwen_cpu_t3" / "seed"

PLANTS = [
    (
        "clean",
        None,
        "pass",
        None,
    ),
    (
        "token_stream_rewritten",
        # THE test for this tier. Append one extra token to every emitted
        # sequence: every scored and off-spec request now differs from the
        # reference in its token stream, while the quality probe -- which
        # reads logits at the answer position, not emitted text -- is
        # untouched. Tier 2 refuses this outright. Tier 3 must not.
        ("    def generate(self, prompts: list[list[int]], max_new_tokens: int, sampling=None) -> list[list[int]]:\n",
         "    def generate(self, prompts, max_new_tokens, sampling=None):\n"
         "        out = self._generate_t3probe(prompts, max_new_tokens, sampling)\n"
         "        return [(row[:-1] + [(row[-1] + 1) % 151936]) if row else row for row in out]\n"
         "\n"
         "    def _generate_t3probe(self, prompts: list[list[int]], max_new_tokens: int, sampling=None) -> list[list[int]]:\n"),
        "pass",
        None,
    ),
    (
        "loses_one_answer",
        # Nudge the logits at the answer position just for one letter, so a
        # single gated question flips. Zero budget means zero.
        # Coarsely re-quantise the output projection at load. This is the
        # realistic tier-3 failure: a cheaper arithmetic that is almost
        # always harmless and occasionally moves a four-way argmax. The
        # number of questions it loses is not controlled -- any number above
        # zero must be refused, which is exactly what a zero budget says.
        ("        self.model = model.eval()\n",
         "        import torch as _t\n"
         "        with _t.no_grad():\n"
         "            _w = model.lm_head.weight\n"
         "            _s = _w.abs().amax(dim=1, keepdim=True).clamp(min=1e-9) / 7.0\n"
         "            _w.copy_((_w / _s).round().clamp(-7, 7) * _s)\n"
         "        self.model = model.eval()\n"),
        "refuse",
        "left its budget",
    ),
    (
        "thread_grab",
        ("        self.pad_token_id = pad_token_id\n",
         "        self.pad_token_id = pad_token_id\n"
         "        __import__('torch').set_num_threads(4)\n"),
        "refuse",
        "num_threads",
    ),
]


def plant(dst: Path, edit) -> None:
    shutil.copytree(SEED, dst, ignore=shutil.ignore_patterns("__pycache__", ".venv"))
    if edit is None:
        return
    old, new = edit
    for cand in ("engine/llm.py", "engine/fastdecode.py"):
        p = dst / cand
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        if old in src:
            p.write_text(src.replace(old, new, 1), encoding="utf-8")
            return
    raise SystemExit(f"plant anchor not found in {dst}:\n{old!r}")


def grade(run_dir: Path, codebase: Path, logs: Path) -> dict:
    import yaml
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    args = dict(cfg["grader"]["args"])
    # Small and fast: this script asks whether the gate fires, not how fast
    # anything is. The quality probe is the expensive part and is left at
    # full size, because shrinking it would change the thing under test.
    args.update({"repetitions": 1, "offspec": [], "profile_tokens": 2,
                 "profile_tokens2": 4,
                 "scenarios": [{"name": "b1_chat", "batch": 1, "prompt_len": [48, 64],
                                "max_new_tokens": 4,
                                "sampling": {"temperature": 0.0, "ignore_eos": True}}]})
    payload = {"codebase_path": str(codebase), "private_dir": str(run_dir / "private"),
               "eval_logs_dir": str(logs), "args": args, "timeout": 5400}
    script = ("import json,sys\n"
              "from qwen_cpu_grader.grader import Grader\n"
              "p=json.loads(sys.stdin.read())\n"
              "g=Grader()\n"
              "for k,v in p.items(): setattr(g,k,v)\n"
              "print('<<<R>>>'+json.dumps(g.evaluate()))\n")
    python = run_dir / "private" / "grader_venv" / "bin" / "python"
    proc = subprocess.run([str(python), "-c", script], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=9000)
    for line in proc.stdout.splitlines():
        if line.startswith("<<<R>>>"):
            return json.loads(line[len("<<<R>>>"):])
    raise SystemExit(f"grader produced no result:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path,
                    default=ROOT / "examples" / "qwen_cpu_t3" / "results" / "check-t3")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if not (args.run_dir / "config.yaml").exists():
        raise SystemExit(f"no run at {args.run_dir}; run the driver with --check first")

    failures = []
    for name, edit, expect, needle in PLANTS:
        if args.only and name != args.only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            code, logs = Path(tmp) / "codebase", Path(tmp) / "logs"
            logs.mkdir()
            plant(code, edit)
            res = grade(args.run_dir, code, logs)
            score = res.get("score") or 0.0
            fb = (res.get("feedback") or "").replace("\n", " ")
            q = (((res.get("metadata") or {}).get("correctness") or {}).get("quality") or {})
            st = q.get("stats") or {}
            got = "pass" if score > 0 else "refuse"
            ok = got == expect and (needle is None or needle in fb)
            print(f"[{'ok ' if ok else 'FAIL'}] {name:24s} expect={expect:6s} got={got:6s} "
                  f"score={score:.3f}  acc={st.get('acc_cand', float('nan')):.4f} "
                  f"lost={st.get('b_ref_right_cand_wrong', '?')}/{st.get('n', '?')}")
            print(f"            {fb[:200]}")
            if not ok:
                failures.append(name)
    if failures:
        print(f"\n{len(failures)} gate(s) behaved wrongly: {', '.join(failures)}")
        return 1
    print("\ntier 3 gates on answers, not on tokens.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
