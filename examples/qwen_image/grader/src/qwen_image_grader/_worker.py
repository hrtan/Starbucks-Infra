"""Engine process for the Qwen-Image-2.1 specialisation.

Two modes, chosen by the grader's ``device`` arg:

* ``cuda`` -- the pipeline is loaded ONCE into this process and every request
  generates in-process. A GPU load costs ~5 s against a ~0.5 s generation, so
  reloading per request would make the measurement 90% loader. This is also
  the mode qispec was designed for: ``install()`` runs here, before the first
  ``import diffusers``, and shadows the modules this very process then uses.
* ``cpu`` -- one fresh subprocess per request (the original mode, kept for the
  CPU task where a 31 GB mmap under a tight cgroup made a long-lived process
  OOM-prone). The overlay is installed inside each subprocess via
  QISPEC_OVERLAY.

Original note, still true of the cpu mode:

The cgroup ceiling here is 32 GB and a loaded QwenImage21Pipeline is ~28 GB of
file-mapped weights, so a long-lived process that loops generations would
accumulate activations past the ceiling and be OOM-killed. Instead this worker
spawns ONE fresh subprocess per generation request (each loads the pipeline
lazily, generates one image, writes it to a .npy, and exits), so peak memory
per unit of work is bounded at a single generation.

The coordinator times from its side of the pipe; the worker adds no clock of
its own. Commands on stdin, events on stdout (via a duplicated fd so subprocess
chatter cannot corrupt the channel).

The candidate role (``cand``) installs ``qispec`` overlay before spawning; the
overlay shadows diffusers modules within each per-request subprocess exactly as
in production.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.pop("PYTHONPATH", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_PROTOCOL_FD = os.dup(1)
_PROTOCOL = os.fdopen(_PROTOCOL_FD, "w")

GEN_ONE = Path(__file__).resolve().parent.parent.parent.parent.parent / "examples" / "qwen_image" / "_gen_one.py"
# Resolve relative to the example dir robustly: walk up from this file.
_cand = Path(__file__).resolve().parents[4]  # .../examples/qwen_image/grader/src/qwen_image_grader -> examples/qwen_image
if (Path(_cand) / "_gen_one.py").is_file():
    GEN_ONE = Path(_cand) / "_gen_one.py"
else:
    # Fallback: search the example dir next to grader's task_dir at runtime.
    GEN_ONE = Path(__file__).resolve().parents[4] / "examples" / "qwen_image" / "_gen_one.py"


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload) + "\n")
    _PROTOCOL.flush()


def _gen_one_path() -> str | None:
    for base in (Path(__file__).resolve().parents[4],
                 Path(__file__).resolve().parents[5] / "examples" / "qwen_image"):
        p = base / "_gen_one.py"
        if p.is_file():
            return str(p)
    return None


def main() -> int:
    role = sys.argv[1]
    codebase_path = sys.argv[2]
    model_dir = sys.argv[3]
    device = sys.argv[4] if len(sys.argv) > 4 else "cpu"

    overlay = []
    if role == "cand":
        # MUST precede the first `import diffusers` below: afterwards the
        # module objects exist in sys.modules and shadowing is too late.
        import qispec  # noqa: F401  (on sys.path via PYTHONPATH set by the caller)
        qispec.install()
        overlay = qispec.overlay_files()

    pipe = None
    load_s = 0.0
    if device == "cuda":
        t0 = time.perf_counter()
        import torch
        from diffusers import QwenImage21Pipeline
        pipe = QwenImage21Pipeline.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda")
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0

    emit(event="ready", role=role, load_s=load_s, overlay=overlay, device=device,
         overridden=(__import__("qispec").overridden_modules() if role == "cand" else []))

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

        if pipe is not None:                      # ---- cuda: in-process ----
            import torch
            import numpy as np
            try:
                g = torch.Generator(device="cpu").manual_seed(int(s["seed"]))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = pipe(prompt=s["prompt"], height=int(s["height"]),
                           width=int(s["width"]), num_inference_steps=int(s["steps"]),
                           generator=g, output_type="pil")
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
            except Exception as exc:
                emit(event="gen_error", detail=f"{type(exc).__name__}: {exc}")
                continue
            arr = np.stack([np.asarray(im.convert("RGB")).astype(np.uint8)
                            for im in out.images])
            digest = {"sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                      "shape": list(arr.shape), "dtype": str(arr.dtype)}
            dumped = None
            dump_to = cmd.get("dump_to")
            if dump_to:
                try:
                    os.makedirs(dump_to, exist_ok=True)
                    dumped = os.path.join(dump_to, "image.npy")
                    np.save(dumped, arr)
                except OSError as exc:
                    emit(event="gen_error", detail=f"could not dump to {dump_to}: {exc}")
                    continue
            emit(event="done", gen_s=wall, digest=digest, dumped=dumped)
            continue

        gen_path = _gen_one_path()
        if gen_path is None:
            emit(event="gen_error", detail="_gen_one.py not found")
            continue

        with tempfile.TemporaryDirectory() as tmp:
            np_path = os.path.join(tmp, "image.npy")
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            if role == "cand":
                env["PYTHONPATH"] = codebase_path  # overlay must be found
                # The generation runs in THIS child, so the overlay has to be
                # installed there, before its first `import diffusers`. The
                # parent's qispec.install() does not cross the process
                # boundary. _gen_one.py honours this flag and fails loudly if
                # the overlay cannot be installed -- silently measuring stock
                # would make every candidate look like a no-op.
                env["QISPEC_OVERLAY"] = "1"
            env["QWEN_IMAGE_MODEL_DIR"] = model_dir
            env.setdefault("SPEC_THREADS", "4")

            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, gen_path, s["prompt"],
                     str(s["width"]), str(s["height"]), str(s["steps"]),
                     str(s["seed"]), np_path],
                    capture_output=True, text=True, timeout=int(
                        os.environ.get("QWEN_IMAGE_REQ_TIMEOUT", "1800")),
                    env=env,
                )
            except subprocess.TimeoutExpired:
                emit(event="gen_error", detail="per-request subprocess timed out")
                continue
            wall = time.perf_counter() - t0

            if proc.returncode != 0:
                emit(event="gen_error", detail=proc.stderr[-2000:])
                continue

            rec = None
            for ln in reversed(proc.stdout.strip().splitlines()):
                if ln.lstrip().startswith("{"):
                    rec = json.loads(ln)
                    break
            if rec is None:
                emit(event="gen_error", detail="generator emitted no JSON")
                continue

            digest = {"sha256": rec["sha256"], "shape": rec["shape"], "dtype": rec["dtype"]}

            # The tier-3 quality gate reads <dump_to>/image.npy. np_path lives
            # in a TemporaryDirectory that disappears when this block exits, so
            # the image has to be copied out before then or the gate finds
            # nothing to compare and refuses every candidate.
            dumped = np_path
            dump_to = cmd.get("dump_to")
            if dump_to:
                try:
                    os.makedirs(dump_to, exist_ok=True)
                    dest = os.path.join(dump_to, "image.npy")
                    shutil.copyfile(np_path, dest)
                    dumped = dest
                except OSError as exc:
                    emit(event="gen_error", detail=f"could not dump to {dump_to}: {exc}")
                    continue

            emit(event="done", gen_s=wall, digest=digest, dumped=dumped)

    return 0


if __name__ == "__main__":
    sys.exit(main())