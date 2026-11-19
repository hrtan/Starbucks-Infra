#!/usr/bin/env python3
"""Op-level A/B: iterate on ONE function in minutes, not on the whole engine in an hour.

A decode step here is ~1700 small kernels (see the task's profile), so the work
is replacing one op at a time -- a hyper-connection kernel, a GEMM, the MoE call
-- and every check through `bench.py` costs an engine load (7+ min) and a
40-60 min run. This tool records the real inputs of a function once, from the
stock engine, and then replays them against stock and against your version:

    # once per target (one stock engine load, ~8 min):
    python3 opbench.py capture --target vllm.models.qwen4_exp.nvidia.ops.hc:hc_combine_norm

    # every iteration (~2-4 min, no engine):
    python3 opbench.py run --target vllm.models.qwen4_exp.nvidia.ops.hc:hc_combine_norm
    python3 opbench.py run --target ... --impl q38spec.fast_hc:hc_combine_norm

    python3 opbench.py list

`run` replays every recorded call twice -- stock vLLM, and your overlay (or
``--impl``) -- each in its own process, compares the outputs (and any tensor
argument the op writes in place) with what stock produced in the engine, and
times both: eager (with launch overhead) and as a one-call CUDA graph (device
time, which is what a decode step pays, since decode runs in FULL graphs).

Rules of the road:

* The target must be a FUNCTION whose arguments are tensors, numbers, None,
  strings, dtypes, devices, and tuples/lists/dicts of those -- an op wrapper
  such as ``hc_combine_norm`` or ``torch.nn.functional.linear``, not a module's
  ``forward`` (``self`` is a whole layer). Every reference to it in a loaded
  module is patched, so ``from .ops.hc import hc_combine_norm`` call sites are
  seen too.
* Captures come from a stock engine run EAGER (``enforce_eager``): a decode
  step replayed from a CUDA graph never enters Python, so it cannot be
  recorded. Shapes are the unpadded eager ones; batch-1 decode with MTP is 2
  tokens per step.
* A match here is necessary, not sufficient. The column, the regret and the
  timing that score are `bench.py`'s and the grader's; run them before you
  claim anything.
* Captures live outside the repo (``Q38_OPCAP_DIR``, default
  /tmp/qwen38_opcap) and are shared by everyone on this host.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  -- host env fixes, ENGINE, SCENARIOS, prompts, GPU lock

OUT = Path(os.environ.get("Q38_OPCAP_DIR", "/tmp/qwen38_opcap"))
SIMPLE = (int, float, bool, str, type(None))


def _slug(target: str) -> str:
    return target.replace(":", "__").replace(".", "_")


def _resolve(target: str):
    mod_name, _, qual = target.partition(":")
    if not qual:
        raise SystemExit(f"--target must be MODULE:FUNCTION, got {target!r}")
    obj = importlib.import_module(mod_name)
    for part in qual.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise SystemExit(f"{target} is not callable")
    return obj


# --- (de)serialising call arguments ------------------------------------------------

class Unsupported(TypeError):
    pass


def _to_cpu(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, SIMPLE) or isinstance(x, (torch.dtype, torch.device)):
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    raise Unsupported(type(x).__name__)


def _to_dev(x, device):
    import torch

    if isinstance(x, torch.Tensor):
        return x.to(device, copy=True)
    if isinstance(x, (list, tuple)):
        return type(x)(_to_dev(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to_dev(v, device) for k, v in x.items()}
    return x


def _tensors(x, path="out"):
    """(path, tensor) for every tensor in a nested structure."""
    import torch

    if isinstance(x, torch.Tensor):
        yield path, x
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _tensors(v, f"{path}[{i}]")
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _tensors(v, f"{path}[{k!r}]")


def _sig(args, kwargs) -> str:
    """Leading dims of the tensor arguments: the shape class a call belongs to."""
    dims = [str(t.shape[0]) if t.dim() else "s" for _, t in _tensors((args, kwargs))]
    return "x".join(dims[:3]) or "noargs"


# --- capture ---------------------------------------------------------------------

def cmd_capture(a) -> int:
    targets = a.target
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from vllm import LLM, SamplingParams

    engine = dict(bench.ENGINE)
    engine.pop("compilation_config", None)
    t0 = time.perf_counter()
    llm = LLM(model=bench.MODEL_DIR, enforce_eager=True, **engine)
    print(f"stock engine (eager) loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    state = {}
    for target in targets:
        fn = _resolve(target)
        d = out / _slug(target)
        d.mkdir(exist_ok=True)
        st = state[target] = {"dir": d, "per_sig": {}, "seen": {}, "saved": 0,
                              "unsupported": set(), "fn": fn}

        def wrapper(*args, __st=st, __fn=fn, **kwargs):
            sig = _sig(args, kwargs)
            seen = __st["seen"][sig] = __st["seen"].get(sig, 0) + 1
            take = (seen > a.skip and __st["per_sig"].get(sig, 0) < a.per_shape
                    and (sig in __st["per_sig"] or len(__st["per_sig"]) < a.max_shapes))
            if not take:
                return __fn(*args, **kwargs)
            try:
                before = _to_cpu((args, kwargs))
            except Unsupported as exc:
                __st["unsupported"].add(str(exc))
                return __fn(*args, **kwargs)
            result = __fn(*args, **kwargs)
            torch.cuda.synchronize()
            mutated = {}
            for (path, now), (_, was) in zip(_tensors((args, kwargs), "in"),
                                             _tensors(before, "in")):
                cur = now.detach().cpu()
                if cur.shape != was.shape or not torch.equal(cur, was):
                    mutated[path] = cur
            k = __st["per_sig"][sig] = __st["per_sig"].get(sig, 0) + 1
            torch.save({"args": before[0], "kwargs": before[1], "out": _to_cpu(result),
                        "mutated": mutated, "sig": sig, "call": seen},
                       __st["dir"] / f"{sig}_{k}.pt")
            __st["saved"] += 1
            return result

        patched = 0
        for m in list(sys.modules.values()):
            for name, val in list(getattr(m, "__dict__", {}).items()):
                if val is fn:
                    setattr(m, name, wrapper)
                    patched += 1
        print(f"{target}: patched {patched} reference(s)", flush=True)
        if not patched:
            print("  WARNING: nothing references it -- is it on the path this model runs?")

    names = a.scenario or ["chat_1k"]
    refdata = HERE / "refdata"
    ref = json.loads((refdata / "reference.json").read_text())
    passages = bench.read_passages(refdata)
    for name in names:
        scen = bench.SCENARIOS[name]
        entry = ref["entries"][name][0]
        prompts, lengths = bench.request(scen, entry, passages, refdata / "images")
        params = [SamplingParams(max_tokens=min(n, a.tokens), temperature=0.0, ignore_eos=True)
                  for n in lengths]
        llm.generate(prompts, params, use_tqdm=False)
        print(f"ran {name} ({scen['prompt_len']} x {scen['batch']} prompt, "
              f"{min(lengths[0], a.tokens)} tokens)", flush=True)

    for target, st in state.items():
        meta = {"target": target, "vllm": _vllm_version(), "model": bench.MODEL_DIR,
                "scenarios": names, "calls_by_shape": st["seen"],
                "captured_by_shape": st["per_sig"], "captured_at": time.time(),
                "unsupported_arg_types": sorted(st["unsupported"])}
        (st["dir"] / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{target}: {st['saved']} call(s) saved to {st['dir']}  "
              f"(calls seen by shape: {st['seen']})")
        if st["unsupported"]:
            print(f"  some calls were skipped: argument type(s) {sorted(st['unsupported'])} "
                  "cannot be recorded -- target a lower-level function")
    return 0


def _vllm_version() -> str:
    from importlib import metadata

    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return "?"


# --- replay ------------------------------------------------------------------------

def _child(a) -> int:
    """One side of `run`: import the function, replay every capture, time it."""
    import torch

    if a.side == "cand":
        import q38spec

        q38spec.install()
    fn = _resolve(a.impl if (a.side == "cand" and a.impl) else a.target)
    src = Path(a.out) / _slug(a.target)
    caps = sorted(p for p in src.glob("*.pt"))
    lock = bench._open_gpu_lock(bench.GPU_LOCK)
    if os.environ.get("Q38_GPU_LOCK_HELD") != "1":
        fcntl.flock(lock, fcntl.LOCK_EX)       # GPU work only; imports ran unlocked
    report = []
    try:
        for cap_path in caps:
            cap = torch.load(cap_path, weights_only=False)
            args, kwargs = _to_dev((cap["args"], cap["kwargs"]), "cuda")
            out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            mutated = {p: t.detach().cpu() for p, t in _tensors((args, kwargs), "in")
                       if p in cap["mutated"]}
            torch.save({"out": _to_cpu(out), "mutated": mutated},
                       Path(a.result) / f"{a.side}_{cap_path.stem}.pt")
            row = {"capture": cap_path.stem, "sig": cap["sig"]}
            for _ in range(3):
                fn(*args, **kwargs)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(a.reps):
                fn(*args, **kwargs)
            end.record()
            torch.cuda.synchronize()
            row["eager_us"] = start.elapsed_time(end) * 1e3 / a.reps
            try:
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    fn(*args, **kwargs)
                torch.cuda.current_stream().wait_stream(s)
                with torch.cuda.graph(g):
                    fn(*args, **kwargs)
                g.replay()
                torch.cuda.synchronize()
                start.record()
                for _ in range(a.reps):
                    g.replay()
                end.record()
                torch.cuda.synchronize()
                row["graph_us"] = start.elapsed_time(end) * 1e3 / a.reps
            except Exception as exc:              # noqa: BLE001 -- not capturable is a finding
                row["graph_us"] = None
                row["graph_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            report.append(row)
    finally:
        if os.environ.get("Q38_GPU_LOCK_HELD") != "1":
            fcntl.flock(lock, fcntl.LOCK_UN)
    (Path(a.result) / f"{a.side}.json").write_text(json.dumps(report))
    return 0


def _compare(ref, got) -> dict:
    import torch

    worst = {"max_abs": 0.0, "max_rel": 0.0, "mean_rel": 0.0, "exact": True, "problem": ""}
    ref_t, got_t = list(_tensors(ref)), list(_tensors(got))
    if len(ref_t) != len(got_t):
        worst.update(exact=False, problem=f"{len(got_t)} output tensor(s), stock has {len(ref_t)}")
        return worst
    for (path, r), (_, g) in zip(ref_t, got_t):
        if r.shape != g.shape or r.dtype != g.dtype:
            worst.update(exact=False, problem=f"{path}: {tuple(g.shape)} {g.dtype}, stock "
                                              f"{tuple(r.shape)} {r.dtype}")
            return worst
        if r.numel() == 0:
            continue
        rf, gf = r.float(), g.float()
        if not torch.equal(r, g):
            worst["exact"] = False
        if not torch.isfinite(gf).all() and torch.isfinite(rf).all():
            worst.update(problem=f"{path}: non-finite values")
        d = (rf - gf).abs().nan_to_num(float("inf"))
        worst["max_abs"] = max(worst["max_abs"], float(d.max()))
        scale = float(rf.abs().max()) or 1.0
        worst["max_rel"] = max(worst["max_rel"], float(d.max()) / scale)
        # Mean over mean: rounding from a new reduction order is a few ulps at
        # scattered positions (small mean), a wrong kernel is wrong everywhere
        # (mean ~ max). A deliberate 1% scale error sat at max_rel 0.93-1.3e-2,
        # under a max-only threshold on three calls of seven.
        worst["mean_rel"] = max(worst["mean_rel"], float(d.mean()) / (float(rf.abs().mean()) or 1.0))
    return worst


def cmd_run(a) -> int:
    import torch

    src = Path(a.out) / _slug(a.target)
    caps = sorted(src.glob("*.pt"))
    if not caps:
        print(f"no captures for {a.target} under {src}; run `opbench.py capture` first")
        return 2
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").is_file() else {}
    if meta.get("vllm") not in (None, _vllm_version()):
        print(f"WARNING: captured with vLLM {meta.get('vllm')}, running {_vllm_version()}")
    with tempfile.TemporaryDirectory(prefix="q38opbench_") as res:
        procs = []
        for side in ("stock", "cand"):
            cmd = [sys.executable, str(Path(__file__).resolve()), "_child", "--side", side,
                   "--target", a.target, "--out", a.out, "--result", res, "--reps", str(a.reps)]
            if a.impl:
                cmd += ["--impl", a.impl]
            procs.append((side, subprocess.Popen(cmd)))
        for side, p in procs:
            if p.wait() != 0:
                print(f"the {side} side failed (exit {p.returncode}); see its traceback above")
                return 1
        stock_t = {r["capture"]: r for r in json.loads((Path(res) / "stock.json").read_text())}
        cand_t = {r["capture"]: r for r in json.loads((Path(res) / "cand.json").read_text())}
        print(f"\n{a.target}  vs  {a.impl or 'your overlay'}   ({len(caps)} recorded call(s))")
        print(f"{'call':16s} {'stock vs engine':>22s} {'yours vs engine':>36s} "
              f"{'stock us':>16s} {'yours us':>16s} {'speedup':>8s}")
        bad = 0
        for cap_path in caps:
            k = cap_path.stem
            cap = torch.load(cap_path, weights_only=False)
            row = []
            for side in ("stock", "cand"):
                got = torch.load(Path(res) / f"{side}_{k}.pt", weights_only=False)
                c = _compare((cap["out"], cap["mutated"]), (got["out"], got["mutated"]))
                row.append(c)
            s, y = row
            ok = not y["problem"] and (y["exact"] or (
                y["max_rel"] <= max(a.rtol, 4 * s["max_rel"])
                and y["mean_rel"] <= max(a.mtol, 4 * s["mean_rel"])))
            bad += not ok
            st, ct = stock_t[k], cand_t[k]
            sg, cg = st.get("graph_us"), ct.get("graph_us")
            sp = (sg / cg) if sg and cg else st["eager_us"] / ct["eager_us"]

            def fmt(c):
                return "exact" if c["exact"] else (
                    c["problem"] or f"max {c['max_rel']:.1e} mean {c['mean_rel']:.1e}")

            def us(eager, graph):
                return f"{eager:7.1f}/" + (f"{graph:.1f}" if graph else "-")

            verdict = fmt(y) + ("" if ok else "  <-- MISMATCH")
            print(f"{k:16s} {fmt(s):>22s} {verdict:>36s} {us(st['eager_us'], sg):>16s} "
                  f"{us(ct['eager_us'], cg):>16s} {sp:7.3f}x")
            for side, t in (("stock", st), ("yours", ct)):
                if t.get("graph_error"):
                    print(f"{'':16s} {side} not graph-capturable: {t['graph_error']}")
        print("\ntimes: eager/graph microseconds per call; speedup uses graph time when both "
              "sides capture (decode runs in FULL graphs).")
        print(f"a call MISMATCHES when it is not bit-exact and its error exceeds max(--rtol "
              f"{a.rtol:g}, 4x stock's own) at the worst element relative to the largest, or "
              f"max(--mtol {a.mtol:g}, 4x stock's own) on average relative to the average. "
              f"This is a screen: the verdict that counts is bench.py's column and regret.")
        return 1 if bad else 0


def cmd_list(a) -> int:
    for meta_path in sorted(Path(a.out).glob("*/meta.json")):
        m = json.loads(meta_path.read_text())
        age = (time.time() - m.get("captured_at", 0)) / 3600
        print(f"{m['target']}\n    {m.get('captured_by_shape')}  from {m.get('scenarios')}, "
              f"{age:.1f} h old, vLLM {m.get('vllm')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="record a function's calls from the stock engine")
    c.add_argument("--target", action="append", required=True, help="MODULE:FUNCTION")
    c.add_argument("--scenario", action="append", help="workload to run (default chat_1k)")
    c.add_argument("--tokens", type=int, default=16, help="tokens to generate per row")
    c.add_argument("--per-shape", type=int, default=2, help="calls kept per shape class")
    c.add_argument("--max-shapes", type=int, default=4, help="shape classes kept per target")
    c.add_argument("--skip", type=int, default=0, help="skip the first N calls of each shape")
    r = sub.add_parser("run", help="replay captures against stock and your version")
    r.add_argument("--target", required=True)
    r.add_argument("--impl", help="MODULE:FUNCTION to test instead of the overlaid target")
    r.add_argument("--reps", type=int, default=50)
    r.add_argument("--rtol", type=float, default=2e-2,
                   help="worst-element error / largest |stock| (a few bf16 ulps)")
    r.add_argument("--mtol", type=float, default=2e-3,
                   help="mean |error| / mean |stock|: catches an error spread over every element")
    sub.add_parser("list", help="what has been captured")
    ch = sub.add_parser("_child")
    ch.add_argument("--side", choices=("stock", "cand"), required=True)
    ch.add_argument("--target", required=True)
    ch.add_argument("--impl")
    ch.add_argument("--result", required=True)
    ch.add_argument("--reps", type=int, default=50)
    for p in (c, r, ch, sub.choices["list"]):
        p.add_argument("--out", default=str(OUT), help="capture directory")
    a = ap.parse_args()
    if a.cmd == "_child":
        return _child(a)
    if a.cmd == "list":
        return cmd_list(a)
    if a.cmd == "run":
        return cmd_run(a)
    if os.environ.get("Q38_GPU_LOCK_HELD") == "1":
        return cmd_capture(a)
    with bench._open_gpu_lock(bench.GPU_LOCK) as lock:
        print(f"waiting for the GPU lock ({bench.GPU_LOCK}) ...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return cmd_capture(a)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    sys.exit(main())
