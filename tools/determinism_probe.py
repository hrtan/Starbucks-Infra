"""Is stock vLLM reproducible on this model, at these lengths?

The tier-1 baseline for Qwen2.5-1.5B failed against ITSELF: stock vs
stock, token ids diverged at index 48 of 120, on the fifth timed
repetition. The 0.5B baseline passed. Either the larger model picks a
nondeterministic kernel at some shape, or the divergence is
length-dependent -- repetition five of a length-stratified workload is a
long-prompt bucket, not a short one.

Nothing downstream is worth running until this is settled: an evolution
whose reference disagrees with itself scores every candidate against a
coin flip, and the result would look like candidates that keep breaking
correctness.

    python3 tools/determinism_probe.py <model_dir> [--lengths 64,512,4096,16000]
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import pathlib
from pathlib import Path

SENTINEL = "<<<W>>>"
HERE = Path(__file__).resolve().parent.parent
CODEBASE = HERE / "examples/vllm_spec/results/t1-check-15/repo"
PY = HERE / "examples/vllm_spec/results/t1-check-15/private/grader_venv/bin/python"


class Worker:
    def __init__(self, tag: str, model_dir: str, max_model_len: int,
                 logprobs: int = 0):
        self.log = open(f"/tmp/detprobe-{tag}.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [str(PY), "-m", "vllm_spec_grader._worker", tag, str(CODEBASE), model_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, cwd=str(CODEBASE),
            env={**os.environ, "PYTHONUNBUFFERED": "1",
                 "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                 "GLOO_SOCKET_IFNAME": "eth0", "VLLM_HOST_IP": "127.0.0.1",
                 "SPEC_MAX_MODEL_LEN": str(max_model_len),
                 # gen_logits is only answerable if the ENGINE was built
                 # to emit raw logits -- the flag is read at construction,
                 # not per request. Without it the worker returns empty
                 # steps and a logit comparison silently compares nothing
                 # to nothing, which reads as perfect agreement.
                 **({"SPEC_LOGPROBS": str(logprobs)} if logprobs else {})})
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        # The worker announces itself before accepting work. Not consuming
        # that handshake makes the first ask() return READY as if it were
        # the generation result -- which is how this probe sat at 0% GPU
        # with both engines loaded and idle, producing nothing.
        hello = self.q.get(timeout=1800)
        if not hello.get("ready"):
            raise SystemExit(f"{tag} failed to construct: "
                             f"{str(hello.get('error'))[-600:]}")
        print(f"  {tag} ready in {hello.get('load_s', 0):.1f}s", flush=True)

    def _pump(self):
        # Replies are prefixed with the worker's sentinel; everything else
        # on stdout is engine chatter. Matching on "{" instead -- which is
        # what this probe did first -- silently drops every reply and the
        # symptom is a loaded engine at 0% GPU with the client blocked
        # forever on a queue that will never receive anything.
        for line in self.proc.stdout:
            if line.startswith(SENTINEL):
                try:
                    self.q.put(json.loads(line[len(SENTINEL):]))
                except ValueError:
                    pass
        self.q.put({"error": "worker stdout closed"})

    def ask(self, cmd: dict, timeout: int = 1800) -> dict:
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        return self.q.get(timeout=timeout)

    def close(self):
        try:
            self.proc.stdin.write('{"op":"quit"}\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:                       # noqa: BLE001
            self.proc.kill()


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def spread(a, b, abs_floor: float) -> dict:
    """Largest relative gap between two logit sets, compared BY TOKEN ID.

    Deliberately the same arithmetic as the grader's ``logit_spread``: a
    probe that measures the quantity differently from the gate it is
    explaining cannot confirm or refute that gate.
    """
    worst, where, steps = 0.0, None, 0
    for rs, cs in zip(a or [], b or []):
        for step, (arow, brow) in enumerate(zip(rs, cs)):
            amap, bmap = dict(arow), dict(brow)
            if not amap or not bmap:
                continue
            steps += 1
            for tok, av in amap.items():
                bv = bmap.get(tok)
                if bv is None:
                    continue
                rel = abs(bv - av) / max(abs(av), abs_floor)
                if rel > worst:
                    worst, where = rel, (step, tok, av, bv)
    return {"max_rel": worst, "steps": steps, "worst_at": where}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--lengths", default="64,512,4096,16000")
    ap.add_argument("--new-tokens", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-model-len", type=int, default=32768)
    # The roles are not cosmetic: "cand" installs the vspec overlay
    # machinery (a sys.meta_path finder) BEFORE the first `import vllm`.
    # The first version of this probe used two non-cand tags, so it
    # compared stock against stock -- it passed, while the grader, which
    # compares ref against cand, did not. A probe whose configuration
    # differs from the thing it is explaining explains nothing.
    ap.add_argument("--roles", default="detA,detB")
    # Token ids are a coarse probe: a perturbation must cross the gap
    # between the top two candidates before the argmax moves, so stock
    # can agree on every token and still disagree numerically by far
    # more than tier 1 allows. That is exactly the case this mode exists
    # to catch.
    ap.add_argument("--metric", choices=("tokens", "logits"), default="tokens")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--abs-floor", type=float, default=1e-3)
    ap.add_argument("--rtol", type=float, default=1e-4)
    # Write the SECOND engine's replies to a file. The stored-reference
    # design rests on one untested assumption: that a given process SLOT
    # behaves identically across separate launches, not merely within one.
    # Dump twice, diff, and the assumption is either established or dead.
    ap.add_argument("--dump", default="")
    a = ap.parse_args()

    lengths = [int(x) for x in a.lengths.split(",")]
    # TOKEN IDS, not text: the worker builds {"prompt_token_ids": ...}, so a
    # string would be read as a sequence of characters. A fixed pseudo-random
    # id sequence keeps both processes identical while avoiding a degenerate
    # repeated-token prompt, which is not representative of attention work.
    import random
    rng = random.Random(0)
    prompts = {n: [rng.randrange(1000, 100000) for _ in range(n)] for n in lengths}

    print(f"model      {a.model_dir}")
    print(f"lengths    {lengths}  new_tokens={a.new_tokens}  rounds={a.rounds}\n")

    role1, role2 = a.roles.split(",")
    lp = a.k if a.metric == "logits" else 0
    w1 = Worker(role1, a.model_dir, a.max_model_len, lp)
    w2 = Worker(role2, a.model_dir, a.max_model_len, lp)
    bad = 0
    dump: dict = {}
    try:
        for rnd in range(a.rounds):
            for n, ids in prompts.items():
                cmd = {"op": "gen_logits" if a.metric == "logits" else "gen",
                       "prompts": [ids], "n": a.new_tokens, "k": a.k,
                       "sampling": {"ignore_eos": True}}
                # Two questions, not one. Asking the SAME process twice
                # separates "this engine cannot repeat itself" from "two
                # engines disagree" -- different causes and different
                # consequences, and the harness's paired protocol only
                # survives the second one.
                r1, r1b, r2 = w1.ask(cmd), w1.ask(cmd), w2.ask(cmd)
                if "out" not in r1 or "out" not in r1b or "out" not in r2:
                    print(f"  round {rnd} len {n}: unexpected reply "
                          f"{list(r1)} / {list(r2)}", flush=True)
                    bad += 1
                    continue
                if "error" in r1 or "error" in r2:
                    print(f"  round {rnd} len {n}: worker error\n"
                          f"    {(r1.get('error') or r2.get('error'))[-300:]}")
                    bad += 1
                    continue
                if a.dump:
                    dump[f"{rnd}:{n}"] = r2["out"]
                if a.metric == "logits":
                    s_self = spread(r1["out"], r1b["out"], a.abs_floor)
                    s_cross = spread(r1["out"], r2["out"], a.abs_floor)
                    hit = max(s_self["max_rel"], s_cross["max_rel"]) > a.rtol
                    print(f"  round {rnd}  prompt_tokens={n:<6} "
                          f"self={s_self['max_rel']:.2e}  "
                          f"cross={s_cross['max_rel']:.2e}  "
                          f"steps={s_cross['steps']}"
                          f"{'   OVER rtol' if hit else ''}", flush=True)
                    bad += bool(hit)
                    continue
                t1 = r1["out"][0] if isinstance(r1["out"][0], list) else r1["out"][0]["token_ids"]
                t2 = r2["out"][0] if isinstance(r2["out"][0], list) else r2["out"][0]["token_ids"]
                t1b = (r1b["out"][0] if isinstance(r1b["out"][0], list)
                       else r1b["out"][0]["token_ids"])
                d_self = first_divergence(t1, t1b)
                d_cross = first_divergence(t1, t2)
                self_mark = "self=same" if d_self is None else f"self=DIVERGES@{d_self}"
                cross_mark = "cross=same" if d_cross is None else f"cross=DIVERGES@{d_cross}"
                print(f"  round {rnd}  prompt_tokens={n:<6} {self_mark:<18} {cross_mark}",
                      flush=True)
                bad += (d_self is not None) or (d_cross is not None)
    finally:
        w1.close()
        w2.close()
        if a.dump:
            pathlib.Path(a.dump).write_text(json.dumps(dump))
            print(f"  wrote slot-2 replies to {a.dump}", flush=True)
    label = ("within tolerance at every length tried" if a.metric == "logits"
             else "reproducible at every length tried")
    print("\n" + (label if not bad
                  else f"{bad} length(s) over tolerance -- "
                       f"{role1} and {role2} disagree"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
