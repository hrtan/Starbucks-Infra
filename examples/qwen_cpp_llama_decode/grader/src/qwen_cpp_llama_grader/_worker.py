"""A long-lived engine process driven over stdin/stdout by the grader.

``python -m qwen_cpp_llama_grader._worker <ref|cand> <codebase> <model_dir>``

The two roles differ only in *which* llama.cpp library they load:

* ``ref``  — the frozen seed. Its ``libllama.so`` (and the ggml group) is bundled
  inside this package under ``_reference_engine/bin/``, and the Python wrapper is
  the frozen copy in ``_reference_engine/``. It never compiles anything.
* ``cand`` — the candidate checkout's code. Its ``engine/`` wrapper builds and
  loads the candidate's ``cpp/`` tree at construction time.

Both roles read the same GGUF weights, are pinned to the same thread count, and
the coordinator times every request from its own side of the pipe — so nothing
this process does to its own clocks changes the measurement.

CPU fairness (the thread gate). llama.cpp with a CPU backend uses OpenMP for
its intra-op parallelism; like torch's ATen pool, more threads buy wall clock
without computing anything better. ``SPEC_THREADS`` is pinned here — before any
llama.cpp code runs — and reported back with every reply so the grader can
confirm the candidate did not reset it. The grader additionally reads
``/proc/<pid>/stat`` and refuses a request whose CPU-seconds exceed the wall
clock by more than a thread's worth.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

SENTINEL = "<<<W>>>"
_out = os.fdopen(os.dup(1), "w", buffering=1)

THREADS = max(1, int(os.environ.get("SPEC_THREADS", "1")))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(THREADS)


def send(obj: dict) -> None:
    _out.write(SENTINEL + json.dumps(obj) + "\n")
    _out.flush()


def numerics_flags(engine) -> dict:
    """The switches a lossy CPU build would flip, read from the live engine.

    llama.cpp on this backend computes in fp32; there is no TF32 knob and no
    reduced matmul precision, so the two TF32 booleans and the precision string
    are the constants a compliant fp32 build answers with. The thread count is
    the one real knob, and it is pinned: the grader treats a change as a
    contract violation rather than an optimisation.
    """
    return {
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "float32_matmul_precision": "highest",
        "num_threads": int(getattr(engine, "threads", THREADS)),
        "num_interop_threads": 1,
    }


def param_dtypes(engine) -> dict:
    """Histogram of every weight's dtype, from the GGUF census.

    ``numerics_flags`` watches globals; it cannot see a candidate that quantised
    its own build of the weights. Tier 1 freezes dtypes, so it needs the tensors
    themselves. llama.cpp's weights are the tensors in the single GGUF file —
    ``engine.model`` replays that census through ``named_parameters()``.
    """
    hist: dict = {}
    model = getattr(engine, "model", None)
    if model is None or not hasattr(model, "named_parameters"):
        return hist
    for name, t in model.named_parameters():
        e = hist.setdefault(str(t.dtype), {"tensors": 0, "elements": 0, "example": name})
        e["tensors"] += 1
        e["elements"] += int(t.numel())
    return hist


def profile(engine, cmd: dict) -> dict:
    """Two diagnostic passes over a short workload (never timed for score).

    llama.cpp exposes no per-op profiler through the C API this engine uses, so
    what is reported is the two-point wall-clock split: time a short generation
    and a longer one, and separate the fixed (prefill + setup) cost from the
    per-decode-step cost by slope. The span pass wraps the engine's own decode
    boundary for the runtime interaction graph.
    """
    perf_ns = time.perf_counter_ns
    spans: list[dict] = []
    stack: list[str] = []
    counter = [0]

    def wrap(fn, component):
        def inner(*a, **k):
            counter[0] += 1
            span_id = f"s{counter[0]}"
            parent = stack[-1] if stack else None
            stack.append(span_id)
            start = perf_ns()
            try:
                return fn(*a, **k)
            finally:
                end = perf_ns()
                stack.pop()
                spans.append({
                    "trace_id": "cand", "span_id": span_id, "parent_id": parent,
                    "process_id": "cand", "thread_id": "main",
                    "component": component, "layer": component,
                    "start_ns": start, "end_ns": end, "clock_domain": "cpu",
                })
        inner.__wrapped_original__ = fn
        return inner

    # The grader sends torch-hook targets; this engine has none of those internals,
    # so ignore the list and wrap its own boundary points.
    installed = []
    for attr, comp in (("generate", "generate"), ("_decode", "decode")):
        if hasattr(engine, attr):
            original = getattr(engine, attr)
            setattr(engine, attr, wrap(original, comp))
            installed.append((attr, original))

    prompts, n, sampling = cmd["prompts"], int(cmd["n"]), cmd["sampling"]
    try:
        engine.generate(prompts, n, sampling)
    finally:
        for attr, original in installed:
            setattr(engine, attr, original)

    def timed_run(tokens: int) -> tuple[float, float]:
        t0 = time.perf_counter()
        engine.generate(prompts, tokens, sampling)
        return time.perf_counter() - t0, 0.0  # (wall, device) — device == wall on CPU

    two: dict = {}
    try:
        n2 = max(int(cmd.get("n2") or 0), n + 1)
        results = {}
        for tokens in (n, n2):
            wall = 0.0
            reps = 1
            for _ in range(reps):
                w, d = timed_run(tokens)
                wall += w
            wall /= reps
            results[str(tokens)] = {"tokens": tokens, "wall_s": wall,
                                    "device_s": wall, "launches": 0}
        a, b = results[str(n)], results[str(n2)]
        dn = b["tokens"] - a["tokens"]
        step_wall = (b["wall_s"] - a["wall_s"]) / dn
        two = {
            str(n): {**results[str(n)], "kernels": {}},
            str(n2): {**results[str(n2)], "kernels": {}},
            "per_step": {
                "device_s": step_wall,
                "wall_s": step_wall,
                "launches": 0,
                "steady_busy_frac": 1.0,
                "fixed_wall_s": max(a["wall_s"] - a["tokens"] * step_wall, 0.0),
                "fixed_device_s": max(a["wall_s"] - a["tokens"] * step_wall, 0.0),
            },
            "per_kernel": [],
        }
    except Exception as exc:  # noqa: BLE001
        two = {"error": f"profile failed: {type(exc).__name__}: {exc}"[:120]}

    return {
        "trace_events": spans,
        "hooks_missing": [],
        "kernel_launches": 0,
        "device_busy_s": two.get(str(n), {}).get("wall_s", 0.0) if isinstance(two, dict) else 0.0,
        "profiled_wall_s": two.get(str(n), {}).get("wall_s", 0.0) if isinstance(two, dict) else 0.0,
        "timing_domain": "cpu",
        "two_point": two,
        "top_kernels": [],
    }


def main() -> None:
    role, codebase, model_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    try:
        # Time the whole of engine construction — for the candidate this is
        # where the cpp/ build (untimed for the score, but bounded + reported)
        # happens, together with the GGUF load.
        t0 = time.perf_counter()
        if role == "ref":
            # The frozen seed: bundled .so + bundled Python wrapper. No
            # ``sys.path`` entry for the checkout and no chdir into it, so a
            # ``json.py`` committed by a candidate can never be imported by the
            # process supplying the answer key. PYTHONSAFEPATH in the worker env
            # is the belt to that braces.
            from qwen_cpp_llama_grader._reference_engine import LLMEngine

            frozen_dir = Path(__file__).resolve().parent / "_reference_engine" / "bin"
            engine = LLMEngine(model_dir, lib_dir=str(frozen_dir))
        else:
            sys.path.insert(0, codebase)
            os.chdir(codebase)
            from engine import LLMEngine

            engine = LLMEngine(model_dir)
        load_s = time.perf_counter() - t0
        send({"ready": True, "load_s": load_s, "flags": numerics_flags(engine)})
    except BaseException:
        send({"ready": False, "error": traceback.format_exc()[-3000:]})
        return

    for line in sys.stdin:
        if not line.strip():
            continue
        cmd = json.loads(line)
        op = cmd.get("op")
        try:
            if op == "gen":
                before = numerics_flags(engine)
                out = engine.generate(cmd["prompts"], int(cmd["n"]), cmd["sampling"])
                send({"out": [[int(t) for t in row] for row in out],
                      "flags": numerics_flags(engine), "flags_before": before})
            elif op == "gen_logits":
                fn = getattr(engine, "generate_logits", None)
                if fn is None:
                    raise AttributeError("engine has no generate_logits(); tier 1 needs raw logits")
                out = fn(cmd["prompts"], int(cmd["n"]), int(cmd["k"]), cmd.get("sampling"))
                send({"out": out, "flags": numerics_flags(engine)})
            elif op == "dtypes":
                send({"dtypes": param_dtypes(engine), "flags": numerics_flags(engine)})
            elif op == "profile":
                send(profile(engine, cmd))
            elif op == "quit":
                break
            else:
                send({"error": f"unknown op {op!r}"})
        except BaseException:
            send({"error": traceback.format_exc()[-3000:]})


if __name__ == "__main__":
    main()