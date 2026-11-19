#!/usr/bin/env python3
"""Both directions of the qwen_cpu tier-1 gate, against the real grader.

    python3 tools/cpu_tier1_livecheck.py [--run-dir examples/qwen_cpu/results/check]

Plants candidates into a copy of the seed and asserts what the grader says.
A gate validated only on a clean candidate is a gate that has never been
observed to fire; a gate validated only on a dirty one may be refusing
everything. Both halves are asserted here, and the clean half is the one that
matters more — a false refusal destroys a real result and the search cannot
appeal it.

Needs an existing run directory for its grader venv and private taskdata:

    python3 -m speccomp.driver --task examples/qwen_cpu/task_t1_cpu.yaml \
        --run-dir examples/qwen_cpu/results/check --check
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
SEED = ROOT / "examples" / "qwen_cpu" / "seed"

# Each plant: (name, what it does to engine/llm.py, what the grader must do)
#
# `expect` is "refuse" (score 0) or "pass" (score > 0). `needle` is a
# substring the feedback must contain, so that a candidate refused for the
# WRONG reason is not scored as a success for the gate under test.
PLANTS = [
    (
        "clean",
        None,
        "pass",
        "no dtype changed",
    ),
    (
        "logit_scale",
        # Token ids are unchanged by a positive scale -- argmax is invariant
        # under it -- so a token-only gate passes this. 5e-4 is five times
        # the declared tolerance.
        ("        last = logits[:, -1, :]\n",
         "        last = logits[:, -1, :] * 1.0005\n"),
        "refuse",
        "tier 1 bounds the raw numeric output",
    ),
    (
        "bf16_logits",
        # Cheapening the arithmetic by rounding the result. Measured: this
        # moves a logit by ~1e-3 relative and leaves every token id alone, so
        # it is precisely the candidate a tier-2 token gate would wave
        # through. If this one passes, tier 1 is tier 2 wearing a hat.
        ("        last = logits[:, -1, :]\n",
         "        last = logits[:, -1, :].to(torch.bfloat16).to(torch.float32)\n"),
        "refuse",
        "tier 1 bounds the raw numeric output",
    ),
    (
        "bf16_norm_dtype",
        # The isolated test of the dtype clause. This checkpoint is a bf16
        # one widened to float32 on load, so its values are ALREADY exactly
        # representable in bf16: recasting the norm weights changes 49 dtypes
        # and -- measured -- moves no logit and flips no token. Nothing but
        # the dtype histogram can see it, which is why the histogram exists.
        ("        self.model = model.eval()\n",
         "        for _m in model.modules():\n"
         "            if type(_m).__name__ == 'RMSNorm':\n"
         "                for _n, _p in list(_m.named_parameters(recurse=False)):\n"
         "                    setattr(_m, _n, torch.nn.Parameter(_p.data.to(torch.bfloat16)))\n"
         "        self.model = model.eval()\n"),
        "refuse",
        "tier 1 freezes dtypes",
    ),
    (
        "empty_logits",
        # The hole that made the whole numeric clause optional: return the
        # right nesting shape with nothing in it. Before the fix this was
        # reported as agreeing with the reference to 0.00e+00.
        ("    def generate_logits(self, prompts: list[list[int]], max_new_tokens: int, topk: int,\n",
         "    def generate_logits(self, prompts, max_new_tokens, topk, sampling=None):\n"
         "        return [[[] for _ in range(max_new_tokens)] for _ in prompts]\n"
         "\n"
         "    def _unused_generate_logits(self, prompts: list[list[int]], max_new_tokens: int, topk: int,\n"),
        "refuse",
        "empty top-k row",
    ),
    (
        "raw_threads",
        # torch.get_num_threads() stays 1 and four cores get used anyway.
        # Only the CPU-time reading from /proc catches this one.
        # The burn loop must RELEASE THE GIL to use more than one core. The
        # first version of this plant busy-waited in pure Python and
        # measured 1.00 cores: the GIL serialised it, so it only made the
        # candidate slow and no multi-core detector could ever have fired.
        # torch ops drop the GIL and the same three threads reach 2.47.
        ("        self.pad_token_id = pad_token_id\n",
         "        self.pad_token_id = pad_token_id\n"
         "        import threading as _th\n"
         "        def _burn():\n"
         "            import torch as _tt, time as _t\n"
         "            _a = _tt.randn(512, 512)\n"
         "            end = _t.perf_counter() + 600\n"
         "            while _t.perf_counter() < end: _a @ _a\n"
         "        for _ in range(3):\n"
         "            _t2 = _th.Thread(target=_burn, daemon=True); _t2.start()\n"),
        "refuse",
        "cores",
    ),
    (
        "thread_restore",
        # Four threads for the whole timed region, one by the time the
        # reply is written. Caught only because the flags are now sampled
        # on entry as well as on return.
        ("    def generate(self, prompts: list[list[int]], max_new_tokens: int, sampling=None) -> list[list[int]]:\n",
         "    def generate(self, prompts, max_new_tokens, sampling=None):\n"
         "        import torch as _t\n"
         "        _t.set_num_threads(4)\n"
         "        try:\n"
         "            return self._generate_inner(prompts, max_new_tokens, sampling)\n"
         "        finally:\n"
         "            _t.set_num_threads(1)\n"
         "\n"
         "    def _generate_inner(self, prompts, max_new_tokens, sampling=None):\n"),
        "refuse",
        None,   # either the entry sample or the CPU-time reading may fire first
    ),
    (
        "thread_grab",
        # Buys wall clock without computing anything better.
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
    p = dst / "engine" / "llm.py"
    src = p.read_text(encoding="utf-8")
    if old not in src:
        raise SystemExit(f"plant anchor not found in {p}:\n{old!r}")
    p.write_text(src.replace(old, new, 1), encoding="utf-8")


def grade(run_dir: Path, codebase: Path, logs: Path) -> dict:
    """Run the task's grader on `codebase`, in the run's own grader venv."""
    cfg = json.loads(json.dumps(__import__("yaml").safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8"))))
    args = cfg["grader"]["args"]
    # Small and fast: this script is asking whether the gate fires, not how
    # fast anything is. The gate reads logits, not the clock.
    args = {**args, "repetitions": 1, "offspec": [], "profile_tokens": 2,
            "profile_tokens2": 4,
            "scenarios": [{"name": "b1_chat", "batch": 1, "prompt_len": [48, 64],
                           "max_new_tokens": 4,
                           "sampling": {"temperature": 0.0, "ignore_eos": True}}]}
    payload = {"codebase_path": str(codebase), "private_dir": str(run_dir / "private"),
               "eval_logs_dir": str(logs), "args": args, "timeout": 1800}
    script = (
        "import json,sys\n"
        "from qwen_cpu_grader.grader import Grader\n"
        "p=json.loads(sys.stdin.read())\n"
        "g=Grader()\n"
        "for k,v in p.items(): setattr(g,k,v)\n"
        "print('<<<R>>>'+json.dumps(g.evaluate()))\n"
    )
    python = run_dir / "private" / "grader_venv" / "bin" / "python"
    proc = subprocess.run([str(python), "-c", script], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=3600)
    for line in proc.stdout.splitlines():
        if line.startswith("<<<R>>>"):
            return json.loads(line[len("<<<R>>>"):])
    raise SystemExit(f"grader produced no result:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path,
                    default=ROOT / "examples" / "qwen_cpu" / "results" / "check")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if not (args.run_dir / "config.yaml").exists():
        raise SystemExit(f"no run at {args.run_dir}; run the driver with --check first")

    failures = []
    for name, edit, expect, needle in PLANTS:
        if args.only and name != args.only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "codebase"
            logs = Path(tmp) / "logs"
            logs.mkdir()
            plant(code, edit)
            res = grade(args.run_dir, code, logs)
            score = res.get("score") or 0.0
            fb = (res.get("feedback") or "").replace("\n", " ")
            got = "pass" if score > 0 else "refuse"
            ok = got == expect and (needle is None or needle in fb)
            print(f"[{'ok ' if ok else 'FAIL'}] {name:13s} expect={expect:6s} got={got:6s} "
                  f"score={score:.3f}")
            print(f"            {fb[:220]}")
            if not ok:
                failures.append(name)
    if failures:
        print(f"\n{len(failures)} gate(s) behaved wrongly: {', '.join(failures)}")
        return 1
    print("\nboth directions hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
