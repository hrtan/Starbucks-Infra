#!/usr/bin/env python3
"""One stock image per process: used by make_refdata.py to stay under the
cgroup's 32 GB ceiling (a pipeline is ~28 GB of file-mapped weights, so two
generations never share one process).

    PYTHONPATH= /tmp/qwenimage_venv/bin/python _gen_one.py <prompt> <w> <h> <steps> <seed> <out_npy>

Writes the uint8 RGB image (as a .npy) and its sha256 to stdout as JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def release_file_cache(model_dir) -> None:
    """Drop the file-cache pages of every weight shard this process touched.

    The cgroup ceiling is 32 GB and a Qwen-Image-2.1 load mmaps ~26 GB of
    safetensors; those pages count against ``memory.current`` as file cache and
    stay resident after the process exits, so a sequence of one-image
    subprocesses accumulates past the ceiling and the N-th one is OOM-killed
    (exit 137). ``posix_fadvise(POSIX_FADV_DONTNEED)`` releases exactly the
    pages this process's own file descriptors mapped — a per-process, standard
    POSIX hint, not the global drop_caches hammer.
    """
    try:
        import mmap as _mmap
        for shard in sorted(Path(model_dir).rglob("*.safetensors")):
            try:
                fd = os.open(shard, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, os.fstat(fd).st_size,
                                     os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
    except Exception:
        pass


def main() -> int:
    prompt, w, h, steps, seed, out_npy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), \
        int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]

    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("SPEC_THREADS", "4"))
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # The overlay must be installed before the first `import diffusers`:
    # afterwards the module objects already exist in sys.modules and shadowing
    # is too late (see qispec/__init__.py). Only the grader's "cand" role sets
    # this; make_refdata.py and the "ref" role clear PYTHONPATH and so stay
    # stock. A failure here is raised, never swallowed -- falling back to stock
    # would make a broken overlay look like a candidate that changed nothing.
    if os.environ.get("QISPEC_OVERLAY") == "1":
        import qispec
        qispec.install()

    import torch
    torch.set_num_threads(int(os.environ.get("SPEC_THREADS", "4")))
    from diffusers import QwenImage21Pipeline

    model_dir = os.environ.get("QWEN_IMAGE_MODEL_DIR", "/tmp/speccomp_models/Qwen-Image-2.1")
    pipe = QwenImage21Pipeline.from_pretrained(model_dir, dtype=torch.bfloat16)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = time.perf_counter()
    out = pipe(prompt=prompt, height=h, width=w, num_inference_steps=steps,
               generator=gen, output_type="pil")
    wall = time.perf_counter() - t

    arr = np.stack([np.asarray(im.convert("RGB")).astype(np.uint8)
                    for im in out.images], axis=0)
    np.save(out_npy, arr)
    release_file_cache(model_dir)
    print(json.dumps({
        "wall_s": wall,
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())