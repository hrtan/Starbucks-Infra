#!/usr/bin/env python3
"""Encode the frozen stock references to watchable MP4s.

    /opt/venv/bin/python3 examples/h3_video/encode_refs.py [--out DIR]

These are already on disk as raw tensors -- the gold (50-step) and floor
(low-step) references the tier-3 gate measures against -- so this needs no
GPU and does not touch the running evolution. The point is to see what the
declared quality budget actually costs: same prompt, same seed, same shape,
only the step count differs, and `floor_steps` is the rung the contract says
a candidate may fall back to.

Each ladder also gets a side-by-side with the step count burned in, because
the interesting question ("is 16-step quality acceptable here?") is answered
by looking, not by reading an LPIPS number.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))
from h3_video_grader.workload import PromptPool  # noqa: E402

SR = 32000


def encode(video: np.ndarray, audio: np.ndarray, dest: Path, fps: int = 24) -> None:
    """Raw frames + stereo float wave -> H.264/AAC MP4, via one ffmpeg pipe."""
    frames, h, w, _ = video.shape
    wav = dest.with_suffix(".wav")
    a = np.asarray(audio, dtype=np.float32)
    while a.ndim > 2:
        a = a[0]
    inter = np.clip(a.T, -1.0, 1.0)                      # (n, 2)
    import wave as wavmod
    with wavmod.open(str(wav), "wb") as f:
        f.setnchannels(inter.shape[1]); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes((inter * 32767).astype("<i2").tobytes())
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0",
           "-i", str(wav),
           "-c:v", "libx264", "-preset", "slow", "-crf", "14",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
           "-shortest", str(dest)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.communicate(np.ascontiguousarray(video).tobytes())
    wav.unlink(missing_ok=True)
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed on {dest}")


def stack(paths: list[Path], labels: list[str], dest: Path) -> None:
    """One row, step count burned into each pane."""
    ins, filt = [], ""
    for i, p in enumerate(paths):
        ins += ["-i", str(p)]
        filt += (f"[{i}:v]drawtext=text='{labels[i]}':x=10:y=10:fontsize=28:"
                 f"fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6[v{i}];")
    filt += "".join(f"[v{i}]" for i in range(len(paths))) + f"hstack=inputs={len(paths)}[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins,
                    "-filter_complex", filt, "-map", "[out]", "-map", "0:a?",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/mnt/workspace/tanhaoru_thr/h3_compare"))
    ap.add_argument("--prompts", type=int, nargs="*", default=[0, 3, 7],
                    help="prompt indices to encode")
    args = ap.parse_args()

    task = yaml.safe_load((HERE / "task.yaml").read_text())
    g = task["grader"]["args"]
    root = Path(g["ref_tensors_dir"])
    floors = {s["name"]: s.get("floor_steps") for s in g["shapes"] + g.get("offspec_shapes", [])}
    pool = PromptPool.load(HERE / "taskdata" / "prompts.json").prompts
    args.out.mkdir(parents=True, exist_ok=True)

    # Group the frozen references by shape, so each shape becomes one ladder.
    ladders: dict[str, dict[int, Path]] = defaultdict(dict)
    for d in root.iterdir():
        if not d.is_dir():
            continue
        parts = d.name.split("|")
        if len(parts) < 4:
            continue
        ladders["|".join(parts[:3])][int(parts[3][1:])] = d

    index = []
    for shape, bysteps in sorted(ladders.items()):
        if len(bysteps) < 2:
            continue
        tag = shape.replace("t2va|", "").replace("|", "_")
        for idx in args.prompts:
            made, labels = [], []
            for steps in sorted(bysteps):
                sub = bysteps[steps] / f"3.0__{idx}"
                v = sub / "[0]_images[0].npy"
                a = sub / "[0]__multimodal_output_audio.npy"
                if not v.is_file():
                    continue
                dest = args.out / f"{tag}_p{idx}_s{steps:02d}.mp4"
                if not dest.is_file():
                    encode(np.load(v), np.load(a), dest)
                made.append(dest)
                labels.append(f"{steps} steps")
            if len(made) >= 2:
                side = args.out / f"{tag}_p{idx}_SIDEBYSIDE.mp4"
                stack(made, labels, side)
                index.append({"shape": tag, "prompt_index": idx,
                              "prompt": pool[idx] if idx < len(pool) else "",
                              "steps": [int(l.split()[0]) for l in labels],
                              "side_by_side": side.name,
                              "singles": [p.name for p in made]})
                print(f"  {tag} p{idx}: {' / '.join(labels)} -> {side.name}", flush=True)

    (args.out / "index.json").write_text(json.dumps(
        {"note": "stock vLLM-Omni MiniMax-H3, same prompt and seed, step count varies. "
                 "floor_steps is the rung the tier-3 contract lets a candidate fall back to.",
         "floor_steps": floors, "clips": index}, indent=2))
    print(f"\n{len(index)} ladders written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
