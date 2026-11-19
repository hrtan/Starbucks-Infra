"""Resident vLLM engine subprocess: one role (``ref`` or ``cand``) per process.

Why a subprocess per role rather than two engines in one process, as the text
examples do: the NVFP4 checkpoint is 75-78 GiB resident on a 185 GiB device, so
the reference and the candidate **cannot** be co-resident. Each role loads
alone, serves every request asked of it, and exits. The coordinator times from
its side of the pipe, so the number includes the engine front-end exactly the
way a caller experiences it.

Why the engine interpreter is passed in rather than inherited: the grader runs
in its own venv (built from `grader/pyproject.toml`, stdlib only), while the
engine lives in the vllm venv (`worker_python` in task.yaml) with torch 2.13
and the FlashInfer/NVFP4 kernels. `python -u _worker.py ...` is launched with
that interpreter; nothing is imported from this package, so the worker venv
needs no installation step.

Protocol: line-delimited JSON on stdin/stdout. Everything the engine prints is
redirected to fd 2 (the coordinator captures it to a log) so engine chatter
cannot corrupt the protocol. Commands: ``gen``, ``profile`` (untimed, see
``_two_point``), ``exit``. Events: ``ready``, ``done``, ``gen_error``,
``profiled``, ``profile_error``, ``error``.

One ``gen`` command carries a request set, and each request says which extra
column it wants back: nothing (the timed call), ``logprobs`` (stock's top-2 gap
at each generated position) or ``prompt_logprobs`` (at each forced position,
the engine's logprob for stock's token and -- as a diagnostic -- its argmax).
The extra columns ride the same ``done`` event because they come from the same
forward pass; the engine is never asked twice for one shape just to read a
different field. ``prompt_lens`` and ``plp_lens`` travel with them because the
column is only meaningful when ``prompt_logprobs`` carries one entry per prompt
token: a length mismatch would silently score every position against its
neighbour, and the caller can only notice if the engine reports it.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Must precede any torch/vllm import.
#
# Assignment, not setdefault: the host image exports GLOO_SOCKET_IFNAME=bond1,
# an interface that does not exist in this container, and gloo then fails to
# initialise even for a single-GPU run ("Unable to find address for: bond1").
# setdefault left the broken value in place. This case is single-node and
# single-GPU by declaration, so eth0 is what the container actually has;
# Q38_SOCKET_IFNAME exists for a host whose data interface differs.
_ifname = os.environ.get("Q38_SOCKET_IFNAME", "eth0")
os.environ["GLOO_SOCKET_IFNAME"] = _ifname
os.environ["NCCL_SOCKET_IFNAME"] = _ifname
# NVSHMEM bootstraps its own socket for the same reason (vLLM 0.32 pulls it in
# for the NVFP4 MoE path); leaving it unset makes it fall back to the broken
# image default on some hosts.
os.environ.setdefault("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", _ifname)
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Keep the engine in THIS process. With the V1 EngineCore split out, killing a
# wedged worker leaves a child holding 129 GiB, and the next candidate fails to
# load for a reason that has nothing to do with it.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

# The engine logs on stdout; the protocol needs that stream to itself. Duplicate
# the real stdout to a private fd and repoint fd 1 at stderr. Redirecting the fd
# rather than sys.stdout also captures writes from C extensions and from any
# child process, which inherits fd 1.
_PROTOCOL_FD = os.dup(1)
os.dup2(2, 1)
_PROTOCOL = os.fdopen(_PROTOCOL_FD, "w")


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload) + "\n")
    _PROTOCOL.flush()


def _install_overlay(codebase_path: str) -> tuple[list[str], list[str]]:
    """Activate the candidate's overlay before the first vllm import."""
    sys.path.insert(0, codebase_path)
    import q38spec

    q38spec.install()
    return q38spec.overlay_files(), q38spec.overridden_modules()


def _kernel_report() -> dict:
    """What the candidate's kernel tree did, read after construction.

    Read after ``_build`` so a library the overlay loaded at module scope is
    visible as ``loaded``; reading it at install time would report every
    candidate as having built nothing.  A broken kernel tree is data, not a
    crash: the overlay may simply never have used it.
    """
    try:
        import q38spec

        report = q38spec.kernels.report()
        report["files"] = q38spec.kernel_files()
        return report
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "files": []}


def _precision_flags() -> dict:
    """Reduced precision is a declared violation, so report the switches directly."""
    import torch

    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "matmul_allow_fp16_reduced": bool(
            getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True)
        ),
        "matmul_allow_bf16_reduced": bool(
            getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)
        ),
    }


def _build(engine_cfg: dict):
    from vllm import LLM

    return LLM(**engine_cfg)


def _sampling_params(spec: dict):
    from vllm import SamplingParams

    shared = dict(spec.get("sampling") or {})
    out = []
    for r in spec["requests"]:
        kw = dict(shared)
        kw["max_tokens"] = int(r["max_tokens"])
        # Per-request, because one generate() call mixes the timed requests
        # (no logprobs) with the two diagnostic shapes below.
        if r.get("prompt_logprobs") is not None:
            # 0 would return only the prompt token's own score, not the argmax.
            kw["prompt_logprobs"] = max(1, int(r["prompt_logprobs"]))
        if r.get("logprobs") is not None:
            kw["logprobs"] = max(1, int(r["logprobs"]))
        out.append(SamplingParams(**kw))
    return out


def _teacher_columns(out, n: int):
    """Per forced position: the engine's argmax, its logprob for the forced
    token, the argmax's own logprob, and the forced token itself.

    `prompt_logprobs[i]` is the prediction for prompt token i (index 0 is
    None), so the last `n` entries are exactly the appended continuation, and
    `prompt_token_ids[-n:]` are the tokens being predicted there. Every
    position's dict carries the top-k entries *plus the prompt token itself*
    (`vllm/logprobs.py::append_logprobs_for_next_position` inserts it first),
    so the score the engine assigns to the token that is actually in the
    prompt can be read back exactly -- no top-k coverage assumption.

    The logprob column is the contract's; the argmax column is a diagnostic.
    Argmax flips at a near-tie whenever the numerics move, and two stock
    processes on this checkpoint disagree at several percent of positions,
    while the logprob of a *fixed* token moves by its tie width -- which is
    tiny exactly where the argmax is unreliable.

    The argmax's logprob is what the self-consistency check needs: when the
    forced tokens are the engine's *own* decode output, `top1_logp - logp` is
    how far below the prefill path's first choice the decode path went (its
    regret). A greedy decode path has regret ~0 except at near-ties.
    """
    plp = getattr(out, "prompt_logprobs", None)
    ids = getattr(out, "prompt_token_ids", None) or []
    if n <= 0 or not plp:
        return None, None, None, None
    tail = plp[-n:]
    toks = list(ids[-n:]) if len(ids) >= n else []
    top1: list[int] = []
    logp: list[float | None] = []
    top1_logp: list[float | None] = []
    for j, d in enumerate(tail):
        if not d:
            top1.append(-1)
            logp.append(None)
            top1_logp.append(None)
            continue
        best = min(d, key=lambda t: d[t].rank if d[t].rank is not None else 1 << 30)
        top1.append(int(best))
        top1_logp.append(float(d[best].logprob))
        entry = d.get(toks[j]) if j < len(toks) else None
        logp.append(None if entry is None else float(entry.logprob))
    return top1, logp, top1_logp, [int(t) for t in toks]


def _top2_gap(out):
    """Per generated position, the gap (nats) between the top-1 and top-2.

    Stock's own gap is what licenses "the other token was equally defensible":
    a flip where the reference separated its two candidates by a wide margin
    is a wrong answer, and one inside the tie band is not.
    """
    lps = getattr(out.outputs[0], "logprobs", None)
    if not lps:
        return None
    gaps = []
    for d in lps:
        if not d:
            gaps.append(None)
            continue
        vals = sorted((v.logprob for v in d.values()), reverse=True)
        gaps.append(float(vals[0] - vals[1]) if len(vals) > 1 else float("inf"))
    return gaps


def _prompts(spec: dict, tokenizer):
    """vLLM prompt for each request: token ids for text, text+images for MM.

    A multimodal teacher request carries its continuation as ``append_ids``:
    they are decoded and appended as text, and ``teacher_positions`` is set to
    how many ids that text re-tokenises to, so the column covers exactly the
    appended part. Done here, with the engine's own tokenizer, so the build and
    the grade cannot count it differently.
    """
    out = []
    for r in spec["requests"]:
        if r.get("image_paths"):
            from PIL import Image

            imgs = [Image.open(p).convert("RGB") for p in r["image_paths"]]
            prompt = r["prompt"]
            if r.get("append_ids") is not None:
                suffix = tokenizer.decode(list(r["append_ids"]))
                prompt += suffix
                r["teacher_positions"] = max(
                    1, len(tokenizer.encode(suffix, add_special_tokens=False)))
            out.append({"prompt": prompt,
                        "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}})
        else:
            out.append({"prompt_token_ids": list(r["prompt_token_ids"])})
    return out


def _union_us(intervals: list[tuple[float, float]]) -> float:
    """Device time as the union of kernel intervals: concurrent streams overlap
    (measured here: summed kernel time was 1.3x the union on a decode step), so
    a plain sum would understate the GPU's idle time."""
    total, cs, ce = 0.0, None, None
    for s, e in sorted(intervals):
        if cs is None or s > ce:
            if cs is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return total + ((ce - cs) if cs is not None else 0.0)


def _profiled_generate(engine, prompts, params) -> dict:
    """One generate under torch.profiler: per-kernel device time and count,
    the union of device intervals, and the generated token count. torch 2.13
    records kernels launched from CUDA-graph replays individually, which is
    what makes the decode step visible at all (decode runs in FULL graphs)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        outs = engine.generate(prompts, params, use_tqdm=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    kernels: dict[str, list[float]] = {}
    spans: list[tuple[float, float]] = []
    for ev in prof.events():
        if "CUDA" not in str(getattr(ev, "device_type", "")):
            continue
        # The event's own interval, not `device_time`: that property reads 0
        # for an event the profiler did not attribute to a device op.
        tr = getattr(ev, "time_range", None)
        if tr is None or tr.end <= tr.start:
            continue
        dur = float(tr.end - tr.start)
        spans.append((float(tr.start), float(tr.end)))
        k = kernels.setdefault(ev.name[:120], [0.0, 0])
        k[0] += dur
        k[1] += 1
    return {"wall_s": wall, "busy_us": _union_us(spans),
            "sum_us": sum(v[0] for v in kernels.values()),
            "launches": sum(v[1] for v in kernels.values()),
            "tokens": sum(len(o.outputs[0].token_ids) for o in outs), "kernels": kernels}


def _two_point(a: dict, b: dict, rows: int, top: int = 40) -> dict:
    """Per generated token (per row) by slope between two decode lengths, so the
    prefill and setup cancel; the intercept is the fixed (prefill) device time."""
    dn = (b["tokens"] - a["tokens"]) / max(1, rows)
    out = {"n1": {k: a[k] for k in ("wall_s", "busy_us", "sum_us", "launches", "tokens")},
           "n2": {k: b[k] for k in ("wall_s", "busy_us", "sum_us", "launches", "tokens")}}
    if dn > 0:
        step_us = (b["busy_us"] - a["busy_us"]) / dn
        out["per_step"] = {"device_s": step_us / 1e6,
                           "device_sum_s": (b["sum_us"] - a["sum_us"]) / dn / 1e6,
                           "launches": (b["launches"] - a["launches"]) / dn,
                           "wall_s": (b["wall_s"] - a["wall_s"]) / dn}
        out["fixed_device_s"] = max(0.0, a["busy_us"] - (a["tokens"] / max(1, rows)) * step_us) / 1e6
        rows_k = []
        for name in set(a["kernels"]) | set(b["kernels"]):
            d0, c0 = a["kernels"].get(name, [0.0, 0])
            d1, c1 = b["kernels"].get(name, [0.0, 0])
            us, calls = (d1 - d0) / dn, (c1 - c0) / dn
            if us <= 0.05 and calls <= 0.01:
                continue                         # prefill-only, or noise
            rows_k.append({"name": name, "us_per_step": us, "calls_per_step": calls,
                           "us_per_call": (us / calls) if calls > 0 else 0.0})
        rows_k.sort(key=lambda r: -r["us_per_step"])
        out["per_kernel"] = rows_k[:top]
    else:
        out["fixed_device_s"] = a["busy_us"] / 1e6
    # The short run is mostly prefill: its heaviest kernels are the prefill's.
    pre = sorted(a["kernels"].items(), key=lambda kv: -kv[1][0])[:15]
    out["prefill_top"] = [{"name": k, "us": v[0], "calls": v[1]} for k, v in pre]
    out["prefill_device_us"] = a["busy_us"]
    return out


def main() -> int:
    role = sys.argv[1]
    codebase_path = sys.argv[2]
    engine_cfg_path = sys.argv[3]
    engine_cfg = json.loads(Path(engine_cfg_path).read_text())

    overlay: list[str] = []
    overridden: list[str] = []
    if role == "cand":
        overlay, overridden = _install_overlay(codebase_path)

    import torch

    t0 = time.perf_counter()
    engine = _build(engine_cfg)
    load_s = time.perf_counter() - t0

    # After construction: an overlay module that calls kernels.try_load() at
    # module scope builds during _build(), inside the untimed region.
    kernel_report = _kernel_report() if role == "cand" else {"sources": [], "files": []}

    import vllm

    emit(
        event="ready",
        role=role,
        load_s=load_s,
        overlay=overlay,
        overridden=overridden,
        kernels=kernel_report,
        vllm_version=getattr(vllm, "__version__", "?"),
        torch_version=torch.__version__,
        device=torch.cuda.get_device_name(0),
        device_total_mib=torch.cuda.get_device_properties(0).total_memory / (1024 ** 2),
        precision_flags=_precision_flags(),
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            continue
        if cmd.get("cmd") == "exit":
            break
        if cmd.get("cmd") == "profile":
            # Untimed, after the scored block: where this engine's time goes on
            # one request of a scenario, at two decode lengths (see _two_point).
            try:
                spec = cmd["spec"]
                n1, n2 = int(cmd["n1"]), int(cmd["n2"])
                prompts = _prompts(spec, engine.get_tokenizer())

                def sized(n):
                    s = json.loads(json.dumps(spec))
                    for r in s["requests"]:
                        r["max_tokens"] = max(1, min(int(r["max_tokens"]), n))
                        r.pop("prompt_logprobs", None)
                        r.pop("logprobs", None)
                    return _sampling_params(s)

                engine.generate(prompts, sized(n2), use_tqdm=False)       # warm, untraced
                a = _profiled_generate(engine, prompts, sized(n1))
                b = _profiled_generate(engine, prompts, sized(n2))
                emit(event="profiled", **_two_point(a, b, rows=len(spec["requests"])))
            except Exception as exc:  # a profile that fails costs the candidate nothing
                emit(event="profile_error", detail=f"{type(exc).__name__}: {exc}"[:500])
            continue
        if cmd.get("cmd") != "gen":
            emit(event="error", detail=f"unknown cmd {cmd.get('cmd')!r}")
            continue

        spec = cmd["spec"]
        try:
            prompts = _prompts(spec, engine.get_tokenizer())
            params = _sampling_params(spec)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = engine.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
        except Exception as exc:  # a candidate that crashes is a failed candidate
            import traceback

            emit(event="gen_error", detail=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc()[-4000:])
            continue

        tcols = [_teacher_columns(o, int(r.get("teacher_positions") or 0))
                 for r, o in zip(spec["requests"], outs)]
        emit(
            event="done",
            gen_s=gen_s,
            token_ids=[[int(t) for t in o.outputs[0].token_ids] for o in outs],
            teacher_top1=[c[0] for c in tcols],
            teacher_logp=[c[1] for c in tcols],
            teacher_top1_logp=[c[2] for c in tcols],
            teacher_tokens=[c[3] for c in tcols],
            # The teacher column is only meaningful if `prompt_logprobs` has one
            # entry per prompt token: `_teacher_columns` aligns the two by taking
            # the same tail of each, so a length mismatch silently scores every
            # position against its neighbour. Reported so the caller can check.
            prompt_lens=[len(getattr(o, "prompt_token_ids", None) or []) for o in outs],
            plp_lens=[len(getattr(o, "prompt_logprobs", None) or []) for o in outs],
            logprob_gap=[_top2_gap(o) for o in outs],
            finish_reasons=[o.outputs[0].finish_reason for o in outs],
            # Peak of THIS request: reset above, so a candidate that trades
            # memory for speed is visible in the metadata rather than hidden
            # behind the construction high-water mark.
            peak_mib=torch.cuda.max_memory_allocated() / (1024 ** 2),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())