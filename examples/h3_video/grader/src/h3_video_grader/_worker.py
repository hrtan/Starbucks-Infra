"""Resident H3 engine subprocess: one role (``ref`` or ``cand``) per process.

Why a subprocess per role rather than two engines in one process, as the
text-generation examples do: an H3 partition is 115.6 GiB resident and the
device has 185 GiB, so reference and candidate **cannot** be co-resident. Each
role loads alone, serves every request asked of it, and exits. The coordinator
times from its side of the pipe, so engine-internal bookkeeping is included in
exactly the way a caller would experience it.

Protocol: line-delimited JSON. Commands arrive on stdin, events leave on
stdout; everything else the engine prints goes to stderr and is captured to a
log. Tensors never cross the pipe — the worker hashes them in-process and
sends digests, optionally dumping one repetition to .npy for a tolerance
comparison the coordinator does itself.
"""

from __future__ import annotations

import hashlib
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
# setdefault left the broken value in place. This example is single-node and
# single-GPU by declaration, so loopback is correct; H3_SOCKET_IFNAME exists
# for the case where that stops being true.
_ifname = os.environ.get("H3_SOCKET_IFNAME", "lo")
os.environ["GLOO_SOCKET_IFNAME"] = _ifname
os.environ["NCCL_SOCKET_IFNAME"] = _ifname
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")


# The engine logs to stdout (vLLM-Omni prefixes lines with "(DiffusionWorker
# pid=...)"), which would corrupt a JSON protocol sharing that stream. So the
# real stdout is duplicated to a private fd for the protocol, and fd 1 is
# repointed at stderr before anything else is imported. Redirecting the fd
# rather than sys.stdout also captures writes from C extensions and from the
# spawned worker process, which inherits fd 1.
_PROTOCOL_FD = os.dup(1)
os.dup2(2, 1)
_PROTOCOL = os.fdopen(_PROTOCOL_FD, "w")


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload) + "\n")
    _PROTOCOL.flush()


def _install_overlay(codebase_path: str) -> list[str]:
    """Activate the candidate's overlay before the first vllm/vllm_omni import."""
    sys.path.insert(0, codebase_path)
    import h3spec

    h3spec.install()
    return h3spec.overlay_files()


def _as_array(obj):
    """Return a contiguous numpy view of a torch tensor or numpy array, else None.

    H3 hands back both kinds: the frames arrive as a uint8 numpy array under
    ``images[0]`` and the audio as a float array under
    ``_multimodal_output['audio']``, while intermediates are torch tensors.
    """
    import numpy as np
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().numpy()
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj)
    return None


# Tier-2 audio gate: the float waveform is compared bit-exact *after* this
# deterministic absolute quantisation. The step is the tolerance the gate
# admits. Measured on stock H3: the audio VAE is an FP32 contract, so a legal
# reassociation perturbs the waveform by ~1 ULP of float32 (~4e-9 absolute at
# the observed 0.042 peak), while a precision downgrade (TF32/bf16 accumulation)
# moves it ~1e-5. 2^-20 sits four orders of magnitude above the first and below
# the second, so it absorbs scheduling reorder and refuses cheaper arithmetic.
AUDIO_QUANT_STEP = 2.0 ** -20


def _tensor_digests(obj, prefix: str = "", out: dict | None = None, depth: int = 0):
    """Every array reachable in the output, as path -> digest dict.

    Hashing *everything returned* rather than a single named field keeps the
    gate from silently narrowing if the pipeline's output shape changes, and
    costs nothing: the walk is over a handful of objects. Float arrays carry a
    second, quantised digest ("sha256_q") so a tier-2 gate can compare them at
    the tolerance the artefact actually tolerates instead of bit-for-bit.
    """
    if out is None:
        out = {}
    if depth > 6:
        return out
    arr = _as_array(obj)
    if arr is not None:
        import numpy as np

        d = {
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        if str(arr.dtype).startswith("float"):
            q = np.rint(arr / AUDIO_QUANT_STEP).astype(np.int64)
            d["sha256_q"] = hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest()
        out[prefix or "<root>"] = d
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _tensor_digests(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _tensor_digests(v, f"{prefix}[{i}]", out, depth + 1)
        return out
    if hasattr(obj, "__dataclass_fields__"):
        for f in obj.__dataclass_fields__:
            _tensor_digests(getattr(obj, f, None), f"{prefix}.{f}" if prefix else f, out, depth + 1)
        return out
    return out


def _dump_tensors(obj, dest: Path) -> list[str]:
    """Persist reachable tensors so the coordinator can compare within a tolerance."""
    import numpy as np

    dest.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def walk(o, prefix="", depth=0):
        if depth > 6:
            return
        arr = _as_array(o)
        if arr is not None:
            name = (prefix or "root").replace("/", "_").replace(".", "_").strip("_")
            np.save(dest / f"{name}.npy", arr)
            written.append(name)
            return
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k), depth + 1)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{prefix}[{i}]", depth + 1)
        elif hasattr(o, "__dataclass_fields__"):
            for f in o.__dataclass_fields__:
                walk(getattr(o, f, None), f"{prefix}.{f}" if prefix else f, depth + 1)

    walk(obj)
    return written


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


def _param_dtypes(engine) -> dict:
    """Histogram of parameter dtypes, to catch a silent weight downcast."""
    import torch

    hist: dict[str, int] = {}
    seen = 0
    for obj in (engine,):
        for attr in dir(obj):
            if attr.startswith("_"):
                continue
            try:
                v = getattr(obj, attr)
            except Exception:
                continue
            if isinstance(v, torch.nn.Module):
                for p in v.parameters():
                    hist[str(p.dtype)] = hist.get(str(p.dtype), 0) + p.numel()
                    seen += 1
    return {"histogram": hist, "modules_seen": seen}


def _stage_seconds(sd: dict) -> dict:
    """vLLM-Omni's stage map, normalised to SECONDS.

    Upstream encodes the unit in the key name -- its own printer chooses
    `" (ms)" if stage.endswith("_ms") else " (s)"` -- so the map it hands back
    mixes the two. This grader publishes it as `per_stage_s`, the key every
    other grader in this repo fills with seconds and that the compiler context
    renders by multiplying by 1000.

    Passed through unconverted, a stage that really takes 2.9 s reached the
    agent as `stage_0_gen_ms=2910356.3ms`, next to a genuinely-seconds entry
    that rendered correctly. The ranking those two feed is "attack the largest
    term first", and two scales in one ordering is a wrong answer waiting for
    the terms to get close.
    """
    out: dict = {}
    for k, v in sd.items():
        k = str(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        out[k[:-3] if k.endswith("_ms") else k] = v / 1000.0 if k.endswith("_ms") else v
    return out


def main() -> int:
    role = sys.argv[1]
    codebase_path = sys.argv[2]
    model_dir = sys.argv[3]

    overlay: list[str] = []
    if role == "cand":
        overlay = _install_overlay(codebase_path)

    import torch  # noqa: F401  (after the overlay is installed)

    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    # FIX (default ON): replace the postprocess pageable D2H (.cpu()) with a
    # pinned-memory copy on a dedicated CUDA stream. The stock .cpu() hangs
    # (orchestrator spins, GPU idle) only in the subprocess worker under the
    # interleaved offspec schedule, deterministically around request ~44; a
    # fresh stream + pinned staging buffer avoids the pageable-copy staging
    # path that wedges. Verified: stock wedges at ~44/51, this completes 51/51.
    # Only the final output transfer changes — all GPU compute is untouched,
    # and candidate/reference both run this file so the comparison stays fair.
    # Set H3_POST_PIN=0 to reproduce the original wedge.
    if os.environ.get("H3_POST_PIN", "1") == "1":
        import vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 as _h3pipe
        _orig_post = _h3pipe._minimax_h3_post_process
        def _d2h_pinned(t):
            t = t.detach()
            pin = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                pin.copy_(t, non_blocking=True)
            s.synchronize()
            return pin.numpy()
        def _post_pinned(output, output_type="np"):
            if output_type == "np" and isinstance(output, tuple) and len(output) == 2:
                video, audio = output
                if torch.is_tensor(video) and video.is_cuda and video.dtype == torch.uint8:
                    video = _d2h_pinned(video)
                    audio = _d2h_pinned(audio.detach().float())
                    video = [sample for sample in video]
                    return {"video": video, "audio": audio,
                            "audio_sample_rate": _h3pipe.MINIMAX_H3_AUDIO_SAMPLE_RATE,
                            "fps": _h3pipe.MINIMAX_H3_FPS}
            return _orig_post(output, output_type)
        _h3pipe._minimax_h3_post_process = _post_pinned

    t0 = time.perf_counter()
    engine = Omni(
        model=model_dir,
        trust_remote_code=True,
        enforce_eager=True,
        # Weights sit on NAS: shard loading alone can outlast the engine's
        # default 600 s orchestrator startup budget (first attempt on this box
        # timed out at 600 s with shards still streaming). The score does not
        # time loads, so a generous budget only trades wall time for success.
        init_timeout=3600,
        stage_init_timeout=3600,
    )
    load_s = time.perf_counter() - t0

    emit(
        event="ready",
        role=role,
        load_s=load_s,
        overlay=overlay,
        overridden=(__import__("h3spec").overridden_modules() if role == "cand" else []),
        precision_flags=_precision_flags(),
        param_dtypes=_param_dtypes(engine),
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if cmd.get("cmd") == "exit":
            break
        if cmd.get("cmd") != "gen":
            emit(event="error", detail=f"unknown cmd {cmd.get('cmd')!r}")
            continue

        s = cmd["spec"]
        params = OmniDiffusionSamplingParams(
            height=s["height"],
            width=s["width"],
            fps=s.get("fps", 24),
            num_inference_steps=s["steps"],
            seed=s["seed"],
            extra_args={
                "task": s.get("task", "t2va"),
                "duration": s["duration"],
                "aspect_ratio": s.get("aspect_ratio", "16:9"),
                "flow_shift": s.get("flow_shift", 12.0),
                "audio_flow_shift": s.get("audio_flow_shift", 3.0),
            },
        )
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = engine.generate(s["prompt"], params, use_tqdm=False)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
        except Exception as exc:  # a candidate that crashes is a failed candidate
            import traceback

            emit(event="gen_error", detail=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc()[-4000:])
            continue

        digests = _tensor_digests(outs)
        dumped: list[str] = []
        if cmd.get("dump_to"):
            dumped = _dump_tensors(outs, Path(cmd["dump_to"]))

        stage = {}
        peak = 0.0
        for o in outs if isinstance(outs, (list, tuple)) else [outs]:
            sd = getattr(o, "stage_durations", None)
            if isinstance(sd, dict):
                stage.update(_stage_seconds(sd))
            peak = max(peak, float(getattr(o, "peak_memory_mb", 0.0) or 0.0))

        emit(
            event="done",
            gen_s=gen_s,
            digests=digests,
            dumped=dumped,
            stage_durations=stage,
            peak_memory_mb=peak,
            device_peak_mib=torch.cuda.max_memory_allocated() / (1024 ** 2),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
