#!/usr/bin/env python3
"""Local A/B harness: do this overlay's predictions match stock, and is it faster?

    python3 bench.py                          # every scenario, overlay on
    python3 bench.py --scenario chat_1k --reps 5
    python3 bench.py --no-overlay             # stock, to see (and cache) the baseline again
    python3 bench.py --remeasure-stock        # re-time stock first even if the cache is fresh
    python3 bench.py --hard                   # harness self-test (see below)

Run it with the engine's interpreter, not the host one:

    /mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python bench.py

It compares against the stock *answers* frozen in `refdata/`, so correctness
needs no second engine -- which matters here, because a second copy of the
model does not fit on the device beside the first. Stock *timings* are another
matter (see Timing below). Each engine load costs 15-25 minutes; the harness
therefore loads ONCE and runs every shape in that one process. The full set
(up to 240k-token prompts and a 16k-token generation) takes 40-60 minutes; let
it finish.

What it checks is what the grader checks, and it is deliberately not "the ids
are identical": this engine is not token-reproducible on this checkpoint.
Three enforced checks and one report, all mirrored from the grader:

  * **length** -- under ignore_eos every row must be exactly as long as it
    asked for; with EOS honoured it may stop early only with an EOS.
  * **column** -- stock's continuation is put back after the WHOLE prompt, at
    its real length, and at every one of those positions the engine's logprob
    for the token stock put there is compared with stock's. Per row: a mean
    |delta| budget and a cap on how many positions may move more than a hard
    threshold, both floors raised to 8x what stock moved against its own
    repeat. Rows stock itself does not stand behind are skipped.
  * **decode self-consistency** -- your engine's own timed output is scored
    by your engine's own prefill path. The regret (top1 logprob minus the
    emitted token's logprob) per row must stay within the per-scenario
    allowance frozen from stock's own decode stream. This is the check that
    sees decode kernels, the KV append and MTP draft/verify.
  * **stream** -- the timed run's ids against stock's, reported only: stock's
    decode path is reproducible within a process and not across two.

Timing mirrors the grader: one untimed warm-up per scenario, then `--reps`
timed rounds per entry, and the speedup is the geometric mean over entries of
(stock on that entry / you on that entry). "Stock" is stock vLLM timed on THIS
host, recently -- the grader re-times stock in every evaluation for the same
reason. The stock times frozen in `refdata/` when the seed was built are not
comparable any more: an unmodified engine read 1.18x against them (chat_1k
1.29x, prefill_4k 1.67x) while the grader scored it 1.005x. So before an
overlay run, every scenario without a local stock time younger than
Q38_STOCK_TTL_S (default 2 h) is first timed on stock vLLM in a child process
-- one extra engine load -- and the times are cached in Q38_STOCK_CACHE, which
every agent on this host shares. `--no-overlay` runs refresh that cache,
`--remeasure-stock` forces a fresh stock measurement, and `--frozen-stock`
compares against the frozen times instead (labelled as such, not a speedup).
A stock time is still a different process minutes earlier: compare variants
against each other before believing a margin under a few percent.

These prompts are NOT the graded ones, and they are cut from a different
corpus, so a change that only helps here will not score.

`--hard` runs the comparison code against synthetic inputs where a change must
be reported; it loads no model.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The host image exports PYTHONPATH=/opt/venv/lib/python3.12/site-packages, a
# different vllm (0.30), torch and flashinfer. Removing it from os.environ is
# too late for THIS process: the interpreter put those entries on sys.path, in
# front of this venv's own site-packages, before line 1 ran -- so `import vllm`
# here silently loaded 0.30 while every child (and the grader's worker, which
# starts with a clean env) loaded 0.32. The run timed one engine against
# another. So when either variable is set, start over with a clean
# environment; opbench.py and devprofile.py import this module first and are
# covered by the same exec. Only when one of the seed tools IS the program:
# something that merely imports bench (a test) is not re-executed under it.
#
# The same goes for the interpreter itself: `python3` on this host is
# /opt/venv/bin/python3, i.e. the same wrong vllm/torch, and "python3 bench.py"
# is the obvious thing to type. The engine's venv is the grader's
# `worker_python`; any other interpreter is swapped for it.
ENGINE_PYTHON = os.environ.get("Q38_ENGINE_PYTHON",
                               "/mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python")
_HOST_PATH_VARS = ("PYTHONPATH", "PYTHONHOME")
_wrong_python = (Path(ENGINE_PYTHON).is_file()
                 and Path(sys.prefix).resolve() != Path(ENGINE_PYTHON).parent.parent.resolve())
if _wrong_python or any(os.environ.get(k) for k in _HOST_PATH_VARS):
    _main = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] not in ("", "-c", "-m") else None
    if _main is not None and _main.parent == HERE:
        _py = ENGINE_PYTHON if _wrong_python else sys.executable
        os.execve(_py, [_py, *sys.orig_argv[1:]],
                  {k: v for k, v in os.environ.items() if k not in _HOST_PATH_VARS})
    # Imported, not exec'd: drop what PYTHONPATH put on sys.path (and the .pth
    # entries under it), which is right for anything not yet imported.
    _roots = [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    sys.path[:] = [p for p in sys.path
                   if not p or not any(os.path.abspath(p).startswith(r) for r in _roots)]
    for _k in _HOST_PATH_VARS:
        os.environ.pop(_k, None)

# Assignment, not setdefault, for the one the host image gets wrong: it exports
# GLOO_SOCKET_IFNAME=bond1 (an interface this container does not have, so gloo
# refuses to initialise even on one GPU). setdefault leaves it broken.
os.environ["GLOO_SOCKET_IFNAME"] = os.environ.get("Q38_SOCKET_IFNAME", "eth0")
os.environ["NCCL_SOCKET_IFNAME"] = os.environ.get("Q38_SOCKET_IFNAME", "eth0")
os.environ.setdefault("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", os.environ["GLOO_SOCKET_IFNAME"])
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

GPU_LOCK = os.environ.get("Q38_GPU_LOCK", "/tmp/qwen38_flash_gpu.lock")

# Stock timings measured on this host, shared by every agent on it (outside the
# repo, so they are never part of the diff). Every writer holds GPU_LOCK.
STOCK_CACHE = os.environ.get("Q38_STOCK_CACHE", "/tmp/qwen38_flash_local_stock.json")
# How old a local stock time may be. The grader re-times stock every evaluation
# because this host moved 17-26% within 1.2 h once; the local bench pays one
# extra engine load per expiry instead, and prints the age it compared against.
STOCK_TTL_S = float(os.environ.get("Q38_STOCK_TTL_S", 2 * 3600))

# The staged checkpoint. NAS single-stream is ~40 MB/s, so the weights are
# copied to NVMe once (see README); point this at a copy, not at the NAS.
MODEL_DIR = os.environ.get("Q38_MODEL_DIR", "/tmp/q38nvme")

# Mirrors grader.args.engine + grader.args.scenarios in task.yaml. Kept here so
# bench.py runs without the task file; if you change one, change the other.
ENGINE = dict(
    quantization="modelopt",
    max_model_len=262144,
    gpu_memory_utilization=0.78,
    tensor_parallel_size=1,
    trust_remote_code=False,
    enable_prefix_caching=False,
    disable_log_stats=True,
    max_num_batched_tokens=16384,
    speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    limit_mm_per_prompt={"image": 8},
    # Prefill eager, decode in full graphs: the default mode computes every
    # <= 1024-token prefill chunk wrongly on this checkpoint (see task.yaml).
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
)

SCENARIOS = {
    "chat_1k": dict(batch=1, prompt_len=1024, max_new_tokens=1024, corpus="prose"),
    "prefill_4k": dict(batch=1, prompt_len=4096, max_new_tokens=64, corpus="code"),
    "ctx_32k": dict(batch=1, prompt_len=32768, max_new_tokens=3000, corpus="code"),
    "ctx_128k": dict(batch=1, prompt_len=128000, max_new_tokens=512, corpus="prose"),
    "ctx_240k": dict(batch=1, prompt_len=240000, max_new_tokens=256, corpus="code"),
    "gen_16k": dict(batch=1, prompt_len=8192, max_new_tokens=16384, corpus="code"),
    "batch8_2k": dict(batch=8, prompt_len=2048, max_new_tokens=1024, corpus="code"),
    "mm_1024": dict(batch=1, prompt_len=4096, max_new_tokens=256, corpus="code",
                    image_px=1024, image_count=1),
    "off_batch4": dict(batch=4, prompt_len=2048, max_new_tokens=128, corpus="code",
                       scored=False),
    "off_ctx77k": dict(batch=1, prompt_len=77777, max_new_tokens=128, corpus="prose",
                       scored=False),
    "off_short": dict(batch=1, prompt_len=37, max_new_tokens=512, corpus="prose",
                      scored=False),
    "off_eos": dict(batch=2, prompt_len=1024, max_new_tokens=512, corpus="prose",
                    sampling={"temperature": 0.0, "ignore_eos": False}, scored=False),
    "off_mixed": dict(batch=4, prompt_len=4096, lengths=[8, 64, 256, 1024],
                      max_new_tokens=8, corpus="code", scored=False),
}


def read_passages(refdata: Path) -> dict:
    import array

    meta = json.loads((refdata / "passages.json").read_text())
    out = {}
    for p in meta["passages"]:
        a = array.array("I")
        with open(refdata / p["file"], "rb") as f:
            a.frombytes(f.read())
        if sys.byteorder != "little":
            a.byteswap()
        out[p["name"]] = a
    return out


def request(scen: dict, entry: dict, passages: dict, images: Path) -> tuple[list, dict]:
    n = scen["batch"]
    lengths = list(scen.get("lengths") or [scen["max_new_tokens"]] * n)
    prompts = []
    for i in range(n):
        if scen.get("image_px"):
            from PIL import Image

            imgs = [Image.open(images / name).convert("RGB") for name in entry["images"]]
            prompts.append({"prompt": entry["text"],
                            "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
        else:
            p = passages[scen["corpus"]]
            off = int(entry["offsets"][i])
            prompts.append({"prompt_token_ids": list(p[off:off + scen["prompt_len"]])})
    return prompts, lengths


def run(llm, prompts, lengths, sampling):
    from vllm import SamplingParams

    params = [SamplingParams(max_tokens=n, **sampling) for n in lengths]
    outs = llm.generate(prompts, params, use_tqdm=False)
    return ([[int(t) for t in o.outputs[0].token_ids] for o in outs],
            [o.outputs[0].finish_reason for o in outs])


def teacher_request(scen: dict, entry: dict, passages: dict, images: Path,
                    streams: list, tokenizer) -> tuple[list, list[int]]:
    """A continuation put back after the WHOLE prompt, one prediction per position.

    Mirror of the grader's `workload.teacher_spec` + `_worker._prompts`: the
    multimodal leg appends the continuation as decoded text and grades however
    many ids that text re-tokenises to.
    """
    prompts, positions = [], []
    for i in range(scen["batch"]):
        cont = [int(t) for t in streams[i]]
        if scen.get("image_px"):
            from PIL import Image

            imgs = [Image.open(images / name).convert("RGB") for name in entry["images"]]
            suffix = tokenizer.decode(cont)
            prompts.append({"prompt": entry["text"] + suffix,
                            "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
            positions.append(max(1, len(tokenizer.encode(suffix, add_special_tokens=False))))
        else:
            p = passages[scen["corpus"]]
            off = int(entry["offsets"][i])
            prompts.append({"prompt_token_ids": list(p[off:off + scen["prompt_len"]]) + cont})
            positions.append(len(cont))
    return prompts, positions


def run_teacher(llm, prompts, positions, sampling):
    """Per forced position: argmax, logprob of the forced token, argmax logprob.

    Mirrors the grader's worker (`_worker._teacher_columns`): `prompt_logprobs[i]`
    predicts prompt token i, so the last `n` entries are the appended
    continuation, and each dict carries the prompt token itself alongside the
    top-k, so a fixed token's score is always readable.
    """
    from vllm import SamplingParams

    params = [SamplingParams(max_tokens=1, prompt_logprobs=1, **sampling)
              for _ in prompts]
    outs = llm.generate(prompts, params, use_tqdm=False)
    cols = []
    for o, n in zip(outs, positions):
        tail = (o.prompt_logprobs or [])[-n:] if n > 0 else []
        ids = list(getattr(o, "prompt_token_ids", None) or [])
        toks = ids[-n:] if len(ids) >= n else []
        top1, logp, top1_logp = [], [], []
        for j, d in enumerate(tail):
            if not d:
                top1.append(-1)
                logp.append(None)
                top1_logp.append(None)
                continue
            best = min(d, key=lambda t: d[t].rank if d[t].rank is not None else 1 << 30)
            top1.append(int(best))
            top1_logp.append(float(d[best].logprob))
            e = d.get(toks[j]) if j < len(toks) else None
            logp.append(None if e is None else float(e.logprob))
        cols.append((top1, logp, top1_logp))
    return cols


def _regret(logp, top1_logp, hard_nats) -> tuple[float, float]:
    """Mirror of the grader's `_regret_stats`: one row's (mean regret, share past
    `hard_nats`); an unscored position is a hard miss."""
    n = hard = 0
    total = 0.0
    for lp, tp in zip(logp or [], top1_logp or []):
        n += 1
        if lp is None or tp is None:
            total += hard_nats
            hard += 1
            continue
        r = max(0.0, float(tp) - float(lp))
        total += r
        hard += r > hard_nats
    return (total / n, hard / n) if n else (0.0, 0.0)


def _check_lengths(scen: dict, rows: list, finish: list) -> str | None:
    """Mirror of the grader's `_check_lengths`."""
    want = list(scen.get("lengths") or [scen["max_new_tokens"]] * scen["batch"])
    sampling = scen.get("sampling") or {"ignore_eos": True}
    ignore_eos = bool(sampling.get("ignore_eos", False))
    if len(rows) != len(want):
        return f"{len(rows)} sequence(s) for a batch of {len(want)}"
    for i, (r, n) in enumerate(zip(rows, want)):
        if len(r) > n:
            return f"row {i}: {len(r)} tokens, more than the {n} asked for"
        if ignore_eos and len(r) != n:
            return f"row {i}: {len(r)} tokens, ignore_eos asks for exactly {n}"
        if not ignore_eos and len(r) < n and (finish[i] if finish else None) != "stop":
            return f"row {i} stopped at {len(r)} of {n} tokens without an EOS"
    return None


def time_entries(llm, scen: dict, entries: list, passages: dict, images: Path,
                 reps: int, sampling: dict) -> tuple[dict, dict, str | None]:
    """One untimed warm-up, then `reps` round-robin rounds over every entry.

    The one timing routine, for the candidate and for the stock baseline alike.
    Returns per-entry times, each entry's first-round streams, and the first
    length violation (None if there was none).
    """
    import torch

    def timed(entry):
        prompts, lengths = request(scen, entry, passages, images)
        torch.cuda.synchronize()
        t = time.perf_counter()
        got, finish = run(llm, prompts, lengths, sampling)
        torch.cuda.synchronize()
        return got, finish, time.perf_counter() - t

    timed(entries[0])
    times: dict[int, list[float]] = {}
    own: dict[int, list] = {}
    bad = None
    for rep in range(reps):
        for idx, entry in enumerate(entries):
            got, finish, dt = timed(entry)
            times.setdefault(idx, []).append(dt)
            why = _check_lengths(scen, got, finish)
            if why and bad is None:
                bad = f"wrong output length on entry {idx}: {why}"
            if rep == 0:
                own[idx] = got
    return times, own, bad


def _stock_key(name: str, entry: dict) -> str:
    """What a cached stock time is a time OF: engine build and configuration,
    checkpoint, shape and prompt. Any of them changing makes it a miss."""
    import hashlib
    from importlib import metadata

    try:
        build = metadata.version("vllm")
    except metadata.PackageNotFoundError:
        build = "?"
    blob = json.dumps({"vllm": build, "engine": ENGINE, "model": MODEL_DIR,
                       "scenario": SCENARIOS[name],
                       "prompt": [entry.get("offsets"), entry.get("text"),
                                  entry.get("images")]},
                      sort_keys=True, default=str)
    return f"{name}:{hashlib.sha256(blob.encode()).hexdigest()[:16]}"


def _load_stock_cache() -> dict:
    try:
        entries = json.loads(Path(STOCK_CACHE).read_text()).get("entries")
    except (OSError, ValueError, AttributeError):
        return {}
    return entries if isinstance(entries, dict) else {}


def _save_stock_cache(entries: dict) -> None:
    """Rewrite in place, world-writable like the GPU lock: a dropped-privilege
    agent must be able to refresh it, and /tmp's sticky bit refuses a rename
    over another uid's file. Every writer holds GPU_LOCK, so in place is safe."""
    fd = os.open(STOCK_CACHE, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass
    with os.fdopen(fd, "w") as f:
        f.truncate(0)
        json.dump({"note": "stock vLLM per-entry wall times on this host, written by "
                           "bench.py --no-overlay; keyed by engine, checkpoint, shape "
                           "and prompt", "entries": entries}, f, indent=1)


def _fresh_stock(cache: dict, name: str, entries: list, now: float) -> list | None:
    """This scenario's cached stock records, one per entry, or None if any entry
    has none younger than STOCK_TTL_S -- a partial baseline is no baseline."""
    out = []
    for e in entries:
        c = cache.get(_stock_key(name, e))
        if not isinstance(c, dict) or now - float(c.get("measured_at", 0)) > STOCK_TTL_S:
            return None
        out.append(c)
    return out


def _measure_stock(names: list, reps: int) -> bool:
    """Time stock vLLM on `names` in a child process that records into STOCK_CACHE.

    A child, because the overlay is installed into this process's imports and
    cannot be taken out again, and two engines do not fit on the device at once.
    It runs under the GPU lock this process already holds.
    """
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve()), "--no-overlay",
           "--timing-only", "--reps", str(reps)]
    for n in names:
        cmd += ["--scenario", n]
    print("=== stock baseline (child process) ===", flush=True)
    rc = subprocess.call(cmd, env=dict(os.environ, Q38_GPU_LOCK_HELD="1"))
    print(f"=== stock baseline done (exit {rc}); now the candidate ===", flush=True)
    return rc == 0


def _geomean(xs):
    import math

    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def _stream_verdict(got, want, margins, tie_eps) -> tuple[str, int | None]:
    """Mirror of the grader's rule; see `_stream_verdict` there for the why."""
    n = min(len(got), len(want))
    at = next((p for p in range(n) if got[p] != want[p]), None)
    if at is None:
        if len(got) == len(want):
            return "same", None
        at = n
    if at >= len(margins):
        return "unjudged", at
    return ("tie" if margins[at] <= tie_eps else "wrong"), at


def _agreement(got, want) -> float:
    """Worst row's fraction of positions where two argmax columns agree.

    Diagnostic only -- `_drift` is the statistic the budget is stated on.
    """
    if not want or len(got) != len(want):
        return 0.0
    worst = 1.0
    for g, w in zip(got, want):
        if g is None or len(g) != len(w):
            return 0.0
        worst = min(worst, sum(1 for x, y in zip(g, w) if x == y) / max(1, len(w)))
    return worst


def _witness_rows(entry: dict, n: int) -> list[bool]:
    """Which of this entry's rows the column gate may judge.

    Mirror of the grader's `_witness_rows`: the build marks a row as a
    non-witness when stock does not predict its own continuation, or cannot
    reproduce it against itself, and such a row is nobody's failure. A
    reference frozen before the mask existed has none and every row in it was
    a witness, so a missing mask means "all rows".
    """
    mask = entry.get("witness")
    if not mask:
        return [True] * n
    return [bool(mask[i]) if i < len(mask) else True for i in range(n)]


def _row_limits(want: list, self_mean: list, self_pos: list,
                budget: float, hard_nats: float, noise: float) -> tuple[list, list]:
    """Per-row mean budgets and per-position caps, the rule the grader applies.

    The floors -- `logprob_drift_budget` and `hard_drift_nats` -- are what a
    change has to beat on the rows where stock reproduces itself. Where stock
    does not, `noise` times what stock itself moved is the allowance instead,
    because a candidate cannot be held tighter than the engine's own noise:
    0.02 nats would fail stock against stock on a 100k row, and a single
    budget loose enough for that row would stop seeing a change on the rows
    where stock moves 0.0000 nats. `hard_nats` is the gross-error floor for a
    position on a row where stock was bit-exact -- 2 nats here, because stock
    itself moved 1.03-1.41 nats at positions this build froze as quiet -- not
    the tolerance. It does not
    bound what stock itself does: on a witness row of this build one position
    moved 5.0 nats between two processes, and the cap there is `noise` times
    that move, so the floor never decides it.
    """
    budgets, caps = [], []
    for row, w in enumerate(want):
        row_self = float(self_mean[row]) if row < len(self_mean) else 0.0
        budgets.append(max(budget, noise * row_self))
        pos = self_pos[row] if row < len(self_pos) else []
        row_caps = [max(hard_nats, noise * float(x)) for x in pos]
        if len(row_caps) < len(w):
            tail = max(hard_nats, noise * (float(pos[-1]) if pos else 0.0))
            row_caps += [tail] * (len(w) - len(row_caps))
        caps.append(row_caps[:len(w)])
    return budgets, caps


def _drift(got, want, cap) -> tuple[float, float]:
    """One row's (mean |delta| in nats, share of positions past their cap).

    Mirror of the grader's `_logprob_drift`; the caller reduces across rows
    with max, the way the graded budget is applied. `cap` is one number of
    nats or one number *per position* -- the reference stores the second,
    since this engine's noise sits in a few positions on an otherwise quiet
    row. A position the candidate did not report counts as a hard miss, not
    as skipped.
    """
    if not want or got is None or len(got) != len(want):
        return float("inf"), 1.0
    per_position = not isinstance(cap, (int, float))

    def at(i: int) -> float:
        if not per_position:
            return float(cap)
        return float(cap[i]) if i < len(cap) else (float(cap[-1]) if cap else 0.0)

    n = total = hard = 0
    for i, (x, y) in enumerate(zip(got, want)):
        if y is None:
            continue
        n += 1
        c = at(i)
        if x is None:
            total += c
            hard += 1
            continue
        d = abs(float(x) - float(y))
        total += d
        if d > c:
            hard += 1
    if not n:
        return 0.0, 0.0
    return total / n, hard / n


def _self_test() -> int:
    """Prove the comparison catches a change where it matters and forgives one
    where stock itself was tied -- the two directions the gate exists for."""
    ok = True

    def want(label, cond):
        nonlocal ok
        if not cond:
            print(f"FAIL: {label}")
            ok = False

    want("identical streams reported as different",
         _stream_verdict([1, 2, 3], [1, 2, 3], [0.5] * 3, 0.01)[0] == "same")
    want("a one-token change where stock was confident not caught",
         _stream_verdict([1, 2, 9], [1, 2, 3], [0.5] * 3, 0.01) == ("wrong", 2))
    want("a one-token change at a near-tie not forgiven",
         _stream_verdict([1, 2, 9], [1, 2, 3], [0.5, 0.5, 0.001], 0.01) == ("tie", 2))
    want("a change past the frozen margins judged instead of skipped",
         _stream_verdict([1, 2, 9], [1, 2, 3], [0.5, 0.5], 0.01)[0] == "unjudged")
    want("an exact column not scored 100%", _agreement([[1, 2, 3]], [[1, 2, 3]]) == 1.0)
    want("a 3-of-4 column not scored 75%",
         abs(_agreement([[1, 2, 9, 4]], [[1, 2, 3, 4]]) - 0.75) < 1e-9)
    want("identical logprob column not zero drift",
         _drift([-1.0, -2.0], [-1.0, -2.0], 0.5) == (0.0, 0.0))
    want("a 0.25-nat shift not read as 0.25 mean drift",
         abs(_drift([-0.75, -2.0], [-1.0, -2.0], 0.5)[0] - 0.125) < 1e-9)
    want("a single 1-nat jump not counted as one hard position",
         _drift([-1.0, -1.0], [-1.0, -2.0], 0.5) == (0.5, 0.5))
    want("an unreported position not counted as a hard miss",
         _drift([-1.0, None], [-1.0, -2.0], 0.5) == (0.25, 0.5))
    want("an outright argmax disagreement not charged to logprob drift",
         _drift([-1.0, -2.01], [-1.0, -2.0], 0.5)[0] < 0.01)
    want("a quiet row not held to the floors",
         _row_limits([[0, 0]], [0.0], [[0.0, 0.0]], 0.05, 0.5, 3.0)
         == ([0.05], [[0.5, 0.5]]))
    want("a row that moved against itself not given 3x its wobble",
         abs(_row_limits([[0, 0]], [0.2], [[0.4, 0.0]], 0.05, 0.5, 3.0)[0][0] - 0.6)
         < 1e-12
         and abs(_row_limits([[0, 0]], [0.2], [[0.4, 0.0]], 0.05, 0.5, 3.0)[1][0][0]
                 - 1.2) < 1e-12)
    want("a short per-position record not padded with a zero cap",
         _row_limits([[0, 0, 0]], [0.0], [[0.4]], 0.05, 0.5, 3.0)[1]
         == [[3.0 * 0.4] * 3])
    want("a move inside a calibrated cap still counted in the mean",
         _drift([0.0], [1.0], [3.0]) == (1.0, 0.0))
    want("a row stock could not certify still judged",
         _witness_rows({"witness": [True, False]}, 2) == [True, False])
    want("a pre-mask reference not judging nothing",
         _witness_rows({}, 3) == [True, True, True])
    want("a short mask not silently blanking the rows after it",
         _witness_rows({"witness": [False]}, 2) == [False, True])
    want("an empty mask not passing for a witness mask",
         _witness_rows({"witness": []}, 2) == [True, True])
    want("a greedy-consistent row charged regret",
         _regret([-0.1, -0.2], [-0.1, -0.2], 1.0) == (0.0, 0.0))
    want("a 3-nat off-argmax token not counted past the 1-nat cap",
         _regret([-0.1, -3.2], [-0.1, -0.2], 1.0) == (1.5, 0.5))
    want("an unscored decode position not counted as a hard miss",
         _regret([None], [-0.2], 1.0) == (1.0, 1.0))
    want("a truncated ignore_eos row passed",
         _check_lengths({"batch": 1, "max_new_tokens": 4}, [[1, 2, 3]], ["length"])
         is not None)
    want("an exact ignore_eos row failed",
         _check_lengths({"batch": 1, "max_new_tokens": 3}, [[1, 2, 3]], ["length"]) is None)
    want("an EOS stop under EOS sampling failed",
         _check_lengths({"batch": 1, "max_new_tokens": 4,
                         "sampling": {"ignore_eos": False}}, [[1, 2]], ["stop"]) is None)
    want("an early non-EOS stop under EOS sampling passed",
         _check_lengths({"batch": 1, "max_new_tokens": 4,
                         "sampling": {"ignore_eos": False}}, [[1, 2]], ["length"])
         is not None)
    a, b = {"offsets": [10]}, {"offsets": [20]}
    want("two prompts of one shape sharing a stock time",
         _stock_key("chat_1k", a) != _stock_key("chat_1k", b))
    want("one prompt keyed differently twice",
         _stock_key("chat_1k", a) == _stock_key("chat_1k", dict(a)))
    now = 1e9
    fresh = {_stock_key("chat_1k", a): {"median_s": 3.3, "measured_at": now - 60},
             _stock_key("chat_1k", b): {"median_s": 3.4, "measured_at": now - 60}}
    want("a fresh stock baseline not used",
         [c["median_s"] for c in _fresh_stock(fresh, "chat_1k", [a, b], now)] == [3.3, 3.4])
    stale = dict(fresh)
    stale[_stock_key("chat_1k", b)] = {"median_s": 3.4, "measured_at": now - STOCK_TTL_S - 1}
    want("an expired stock time used as a baseline",
         _fresh_stock(stale, "chat_1k", [a, b], now) is None)
    want("a scenario with one entry unmeasured given a partial baseline",
         _fresh_stock({_stock_key("chat_1k", a): fresh[_stock_key("chat_1k", a)]},
                      "chat_1k", [a, b], now) is None)
    print("self-test: comparison " + ("OK" if ok else "BROKEN"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", action="append", help="limit to these scenarios")
    ap.add_argument("--reps", type=int, default=2, help="timed repetitions per entry")
    ap.add_argument("--no-overlay", action="store_true",
                    help="run stock vLLM (and record its times as this host's baseline)")
    ap.add_argument("--timing-only", action="store_true",
                    help="time only; skip the column and regret probes")
    ap.add_argument("--remeasure-stock", action="store_true",
                    help="re-time stock first even where the cached baseline is fresh")
    ap.add_argument("--frozen-stock", action="store_true",
                    help="compare against refdata's frozen stock times (no extra engine "
                         "load; NOT comparable to this host -- see the docstring)")
    ap.add_argument("--hard", action="store_true",
                    help="only run the harness self-test; loads no model")
    args = ap.parse_args()

    if args.hard:
        return _self_test()

    names = args.scenario or list(SCENARIOS)
    bad_names = [n for n in names if n not in SCENARIOS]
    if bad_names:
        print(f"no such scenario: {', '.join(bad_names)}; available: {', '.join(SCENARIOS)}")
        return 2

    refdata = HERE / "refdata"
    ref = json.loads((refdata / "reference.json").read_text())
    images = refdata / "images"
    passages = read_passages(refdata)
    # The numbers the grader will use, written by make_refdata.py from the same
    # task file, so the local verdict and the graded one cannot drift apart.
    budget = ref.get("budget") or {}
    drift_budget = float(budget.get("logprob_drift_budget", 0.02))
    hard_nats = float(budget.get("hard_drift_nats", 2.0))
    hard_frac = float(budget.get("hard_drift_frac", 0.02))
    tie_eps = float(budget.get("tie_eps", 0.01))
    noise = float(budget.get("drift_noise_factor", 8.0))
    r_hard = float(budget.get("regret_hard_nats", 1.0))
    r_mean_floor = float(budget.get("regret_mean_floor", 0.02))
    r_frac_floor = float(budget.get("regret_frac_floor", 0.01))
    r_noise = float(budget.get("regret_noise_factor", 4.0))
    r_pool = float(budget.get("regret_pooled_factor", 1.5))
    calib_all = ref.get("regret_calibration") or {}
    print(f"budget: column drift <= {drift_budget:g} nats mean and <= {hard_frac * 100:.0f}% "
          f"of positions past {hard_nats:g} nats per row (floors, raised to {noise:g}x "
          f"stock's own wobble); decode regret per row <= max(floor {r_mean_floor:g} nats "
          f"/ {r_frac_floor * 100:g}% past {r_hard:g}, {r_noise:g}x stock's worst row)")

    # The stock side of every ratio, settled once before any engine loads so a
    # baseline cannot expire half way through the run.
    cache = _load_stock_cache()
    baseline: dict[str, list] = {}
    if not args.no_overlay and not args.frozen_stock:
        timed_names = [n for n in names if ref["entries"].get(n)]
        stale = [n for n in timed_names if args.remeasure_stock
                 or _fresh_stock(cache, n, ref["entries"][n], time.time()) is None]
        if stale:
            print(f"stock baseline: timing stock vLLM on this host first for "
                  f"{', '.join(stale)} (one extra engine load; cached "
                  f"{STOCK_TTL_S / 3600:g} h in {STOCK_CACHE})", flush=True)
            if not _measure_stock(stale, args.reps):
                print("  WARNING: the stock run failed; scenarios it did not record fall "
                      "back to refdata's frozen times, which are NOT comparable")
            cache = _load_stock_cache()
        now = time.time()
        for n in timed_names:
            got = _fresh_stock(cache, n, ref["entries"][n], now)
            if got is not None:
                baseline[n] = got

    if not args.no_overlay:
        sys.path.insert(0, str(HERE))
        import q38spec

        q38spec.install()
        files = q38spec.overlay_files()
        print(f"overlay: {len(files)} file(s)" + (f" — {', '.join(files[:6])}" if files else ""))
        kfiles = q38spec.kernel_files()
        if kfiles:
            krep = q38spec.kernels.report()
            state = ("built" if krep.get("built") else
                     "stale" if krep.get("stale") else "not built yet (lazy)")
            print(f"kernels: {len(kfiles)} source(s), {state}, arch {krep.get('arch')}"
                  + (f" — {', '.join(kfiles[:6])}"))
    else:
        print("overlay: OFF (stock)")

    from vllm import LLM

    t0 = time.perf_counter()
    llm = LLM(model=MODEL_DIR, **ENGINE)
    tokenizer = llm.get_tokenizer()
    print(f"load: {time.perf_counter() - t0:.1f}s", flush=True)

    if not args.no_overlay:
        import q38spec

        if not q38spec.overridden_modules():
            print("  WARNING: nothing was shadowed — this run is stock vLLM, not your patch")
        if q38spec.kernel_files():
            krep = q38spec.kernels.report()
            if krep.get("loaded"):
                when = ("cached" if krep.get("cached")
                        else f"built in {krep.get('build_s') or 0:.1f}s")
                print(f"kernels: loaded ({when})")
            else:
                print(f"kernels: NOT loaded — {krep.get('load_error') or 'never called load()'}")

    failures = 0
    ratios: dict[str, float] = {}
    against: dict[str, str] = {}             # scenario -> what its ratio is against
    for name in names:
        scen = SCENARIOS[name]
        entries = ref["entries"].get(name) or []
        if not entries:
            print(f"{name:12s} skipped: no frozen local reference for this scenario")
            continue
        sampling = dict(scen.get("sampling") or {"temperature": 0.0, "ignore_eos": True})
        times, own, bad = time_entries(llm, scen, entries, passages, images,
                                       args.reps, sampling)
        worst = bad or ""
        tag = "scored" if scen.get("scored", True) else "off-spec"
        med = statistics.median([t for ts in times.values() for t in ts])

        if args.no_overlay and not bad:
            stamp = time.time()
            for idx, entry in enumerate(entries):
                cache[_stock_key(name, entry)] = {
                    "scenario": name, "entry": idx, "times_s": times[idx],
                    "median_s": statistics.median(times[idx]), "measured_at": stamp}
            _save_stock_cache(cache)

        if args.timing_only:
            if bad:
                failures += 1
                print(f"{name:12s} [{tag}] {med:8.3f}s  MISMATCH — {bad}", flush=True)
            else:
                print(f"{name:12s} [{tag}] {med:8.3f}s  timed (timing only: column and "
                      f"regret not checked)", flush=True)
            continue

        stream = {"same": 0, "tie": 0, "unjudged": 0, "wrong": 0}
        for idx, entry in enumerate(entries):
            margins = entry.get("margins") or []
            for row, (g, w) in enumerate(zip(own[idx], entry["token_ids"])):
                v, _at = _stream_verdict(g, w, margins[row] if row < len(margins) else [],
                                         tie_eps)
                stream[v] += 1

        # The column and the self-consistency probe, on every entry. The first
        # teacher call at a length is a warm-up (the frozen column came from a
        # warmed call too).
        drifts, regrets, rates, pooled_rows = [], [], [], []
        calib = calib_all.get(name) or {}
        allow_mean = max(r_mean_floor, r_noise * float(calib.get("mean", 0.0)))
        allow_share = max(r_frac_floor, r_noise * float(calib.get("share", 0.0)))
        warm_p, warm_n = teacher_request(scen, entries[0], passages, images,
                                         entries[0]["token_ids"], tokenizer)
        run_teacher(llm, warm_p, warm_n, sampling)
        for idx, entry in enumerate(entries):
            prompts, positions = teacher_request(scen, entry, passages, images,
                                                 entry["token_ids"], tokenizer)
            got = run_teacher(llm, prompts, positions, sampling)
            want = entry.get("teach_logp") or []
            budgets, caps = _row_limits(want, entry.get("self_drift_nats") or [],
                                        entry.get("self_pos_nats") or [],
                                        drift_budget, hard_nats, noise)
            mask = _witness_rows(entry, len(want))
            for row, w in enumerate(want):
                if not mask[row]:
                    continue                        # not stock-certified, not ours
                mean, share = _drift(got[row][1] if row < len(got) else None,
                                     w, caps[row] if row < len(caps) else [])
                drifts.append(mean)
                if (mean > budgets[row] or share > hard_frac) and not worst:
                    worst = (f"the engine's score for stock's token drifted {mean:.4f} "
                             f"nats on entry {idx} row {row} and {share * 100:.1f}% of its "
                             f"positions moved past their cap (allowed {budgets[row]:g} "
                             f"nats / {hard_frac * 100:.0f}%)")
            rates.append(_agreement([c[0] for c in got], entry["teach_top1"]))
            if any(own[idx]):
                prompts, positions = teacher_request(scen, entry, passages, images,
                                                     own[idx], tokenizer)
                for row, (_t, lp, tp) in enumerate(run_teacher(llm, prompts, positions,
                                                               sampling)):
                    if not own[idx][row]:
                        continue
                    m, sh = _regret(lp, tp, r_hard)
                    regrets.append(m)
                    pooled_rows.append((m, sh, len(lp)))
                    if (m > allow_mean or sh > allow_share) and not worst:
                        worst = (f"decode stream is not what the prefill path ranks first "
                                 f"on entry {idx} row {row}: mean regret {m:.4f} nats "
                                 f"(allowed {allow_mean:.4f}), {sh * 100:.2f}% of positions "
                                 f"past {r_hard:g} nats (allowed {allow_share * 100:.2f}%)")

        # The tight check, as in the grader: regret pooled over every row of the
        # scenario against stock's worst pooled entry.
        n_pos = sum(r[2] for r in pooled_rows)
        if n_pos and "pooled_mean" in calib:
            pm = sum(r[0] * r[2] for r in pooled_rows) / n_pos
            ps = sum(r[1] * r[2] for r in pooled_rows) / n_pos
            apm = max(r_mean_floor, r_pool * float(calib["pooled_mean"]))
            aps = max(r_frac_floor, r_pool * float(calib["pooled_share"]))
            if (pm > apm or ps > aps) and not worst:
                worst = (f"decode stream, pooled over the scenario, is not what the "
                         f"prefill path ranks first: mean regret {pm:.4f} nats (allowed "
                         f"{apm:.4f}), {ps * 100:.2f}% past {r_hard:g} nats (allowed "
                         f"{aps * 100:.2f}%)")
        if name in baseline:
            stock = [float(c["median_s"]) for c in baseline[name]]
            age = time.time() - min(float(c["measured_at"]) for c in baseline[name])
            against[name] = f"local stock, {age / 60:.0f} min old"
        else:
            stock = [e.get("stock_wall_s") for e in entries]
            against[name] = "FROZEN refdata stock"
        per_entry = [s / statistics.median(times[i]) for i, s in enumerate(stock) if s]
        ratio = _geomean(per_entry)
        ratios[name] = ratio
        if worst:
            failures += 1
            print(f"{name:12s} [{tag}] {med:8.3f}s  MISMATCH — {worst}")
        else:
            print(f"{name:12s} [{tag}] {med:8.3f}s  ({ratio:.3f}x vs {against[name]}; per entry "
                  f"{', '.join(f'{x:.3f}' for x in per_entry)})  drift "
                  f"{max(drifts, default=0):.4f}n, regret {max(regrets, default=0):.4f}n, "
                  f"argmax {min(rates, default=0) * 100:.1f}%  stream (diagnostic) "
                  f"{stream['same']} same / {stream['tie']} near-tie / "
                  f"{stream['unjudged']} unjudgeable / {stream['wrong']} parted", flush=True)

    print()
    if args.timing_only:
        if failures:
            print("VERDICT: wrong output length — the grader would score this 0.")
            return 1
        print("VERDICT: timing only — lengths exact; the column and regret were not checked.")
        return 0
    if failures:
        print("VERDICT: mismatch — the grader would score this 0 regardless of speed.")
        return 1
    scored = [r for n, r in ratios.items() if SCENARIOS[n].get("scored", True)]
    if not scored:
        print("VERDICT: nothing was measured — refdata/ holds no frozen answers. Run "
              "make_refdata.py on the task file first.")
        return 1
    if args.no_overlay:
        print(f"VERDICT: stock is inside every budget against its own frozen answers; it "
              f"runs {_geomean(scored):.3f}x against refdata's frozen stock times, i.e. "
              f"that is how far this host has moved since the seed was built. Its times "
              f"are now the local baseline ({STOCK_CACHE}).")
        return 0
    frozen = [n for n in ratios if SCENARIOS[n].get("scored", True) and n not in baseline]
    if frozen:
        against_what = (f"stock -- but {len(frozen)} of them ({', '.join(frozen)}) against "
                        f"refdata's FROZEN stock times, which this host no longer matches "
                        f"(an unmodified engine read 1.18x against them): those ratios are "
                        f"not speedups.")
    else:
        oldest = min(float(c["measured_at"]) for n in ratios if n in baseline
                     for c in baseline[n])
        against_what = (f"stock timed on this host (oldest "
                        f"{(time.time() - oldest) / 60:.0f} min ago).")
    print(f"VERDICT: inside every budget; geomean over the scored shapes run "
          f"{_geomean(scored):.3f}x, slowest {min(scored):.3f}x vs {against_what}")
    print("Remember: these are not the graded prompts, stock was timed in a different "
          "process, and an engine load dominates the wall clock. Compare variants against "
          "each other before believing a margin under a few percent.")
    return 0


def _open_gpu_lock(path):
    """Open the shared GPU lock, world-writable so a dropped-privilege agent can take it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass
    return os.fdopen(fd, "w")


if __name__ == "__main__":
    if "--hard" in sys.argv or os.environ.get("Q38_GPU_LOCK_HELD") == "1":
        # The self-test loads no model, so it must not wait on the GPU lock; the
        # stock-baseline child runs under the lock its parent already holds (a
        # second flock on a new open file would wait on that parent forever).
        sys.exit(main())
    with _open_gpu_lock(GPU_LOCK) as _lock:
        print(f"waiting for the GPU lock ({GPU_LOCK}) ...", flush=True)
        fcntl.flock(_lock, fcntl.LOCK_EX)
        print("got it", flush=True)
        try:
            sys.exit(main())
        finally:
            fcntl.flock(_lock, fcntl.LOCK_UN)