"""Tier-3 quality criteria for the H3 video workload.

Why this file exists at all. The previous gate was `video_rmse <= 6.0` against
the stock output of the *same request*. For a diffusion model that is not a
quality constraint, it is a TRAJECTORY-PRESERVATION constraint: anything that
perturbs the sampling path -- adaptive step caching, block-sparse attention,
reduced precision, a cheaper solver -- diverges within a few steps and lands
tens of gray levels away while looking perfectly good. Measured against the
published state of the art, that budget excludes the techniques that carry the
speedup: NVIDIA's own Sol-Engine ships an MXFP8 mode at 13.82 dB PSNR against
its own BF16 output, where 6.0 gray levels is about 32.6 dB. A run under the
old gate is a tier-2 run wearing a tier-3 label, and the h3 lineage behaved
exactly so -- 16 graded candidates, 98% of the declared budget unspent.

The replacement uses the model's OWN step-count degradation curve as the
yardstick. For each shape we freeze a `gold` output (stock at the production
step count) and, for each scenario, a `floor` output (stock at the scenario's
declared `floor_steps`). The criterion is:

    your output must be no further from gold than stock-at-floor_steps is.

That makes the budget self-calibrating -- no magic constant survives, the
threshold is whatever this model does to itself at that shape and that step
count -- and it makes the attainable speedup explicit, because the floor IS
the ceiling: (fix + steps) / (fix + floor_steps).

Three criteria, because one is gameable:

  `lpips_vs_gold`    perceptual distance, the main gate.
  `hf_energy_floor`  a one-sided DETAIL LOWER BOUND. A pure distance can be
                     reduced by outputting something smoother -- blur moves
                     toward the mean of every trajectory and scores well on
                     any L_p or feature distance while looking worse. This
                     says the candidate may not be blurrier than the floor.
  `mel_vs_gold`      the same idea for audio, on a log-mel spectrogram, which
                     is the audible axis rather than the waveform axis.

The metric model must not be reachable by the thing it measures. LPIPS runs a
torchvision VGG16 out of the grader venv under `private/`, NOT H3's own video
VAE: the VAE is part of the system under optimisation, so a candidate that
edited it would be editing the ruler.
"""

from __future__ import annotations

import os

import numpy as np

# Frames sampled per comparison. LPIPS over 16 frames of 256x448 costs ~30 s on
# this CPU; 8 is ~15 s and the per-frame spread over a 107-frame clip is far
# below the margin the gate allows, so the extra frames buy precision the
# decision cannot use.
FRAMES = 8

# CPU by default and deliberately: at grade time the GPU belongs to the engine
# under the measurement lock, and a metric that contends for it would perturb
# the thing it is scoring. The offline reference build sets this to "cuda",
# where the GPU is idle and 108 comparisons go from ~27 min to under one.
DEVICE = os.environ.get("H3_QUALITY_DEVICE", "cpu")

_LPIPS = None


def _lpips_model():
    global _LPIPS
    if _LPIPS is None:
        import lpips  # noqa: PLC0415 -- heavyweight, and only tier 3 needs it
        import torch

        _LPIPS = lpips.LPIPS(net="vgg", verbose=False).eval().to(DEVICE)
        for p in _LPIPS.parameters():
            p.requires_grad_(False)
        torch.set_grad_enabled(False)
    return _LPIPS


def _pick(n: int, k: int) -> np.ndarray:
    """k frame indices spread evenly over n, endpoints included."""
    k = min(k, n)
    return np.linspace(0, n - 1, k).round().astype(int)


def _as_nchw(video: np.ndarray, idx: np.ndarray):
    """(frames, H, W, 3) uint8 -> (k, 3, H, W) float in [-1, 1], which is what
    LPIPS declares as its input range."""
    import torch

    x = torch.from_numpy(video[idx].astype(np.float32)).permute(0, 3, 1, 2)
    return (x / 127.5 - 1.0).to(DEVICE)


def lpips_vs_gold(cand: np.ndarray, gold: np.ndarray, frames: int = FRAMES) -> float:
    """Mean LPIPS between candidate and gold over evenly spaced frames."""
    import torch

    if cand.shape != gold.shape:
        # A changed frame count is a changed deliverable, not a quality
        # question; say so numerically rather than crashing the grade.
        return float("inf")
    idx = _pick(len(gold), frames)
    model = _lpips_model()
    with torch.no_grad():
        d = model(_as_nchw(cand, idx), _as_nchw(gold, idx))
    return float(d.mean())


def hf_energy(video: np.ndarray, frames: int = FRAMES) -> float:
    """Mean absolute spatial gradient on luma -- a blur detector.

    Deliberately not a distance: it is evaluated on ONE video and compared
    against the floor's own value, so the gate can say "no blurrier than
    stock at floor_steps" without caring which direction the content moved.
    """
    idx = _pick(len(video), frames)
    f = video[idx].astype(np.float32)
    luma = f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114
    gx = np.abs(np.diff(luma, axis=2)).mean()
    gy = np.abs(np.diff(luma, axis=1)).mean()
    return float(gx + gy)


def _log_mel(wave: np.ndarray, sr: int = 32000, n_mels: int = 64):
    import torch
    import torchaudio

    x = torch.from_numpy(np.asarray(wave, dtype=np.float32))
    while x.dim() > 2:          # (1, 2, N) -> (2, N)
        x = x.squeeze(0)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=1024, hop_length=256, n_mels=n_mels)(x)
    return torch.log(mel + 1e-6)


def mel_vs_gold(cand: np.ndarray, gold: np.ndarray, sr: int = 32000) -> float:
    """Mean |log-mel| difference, normalised by the gold's own log-mel spread.

    Relative, so the number means the same thing for a quiet clip and a loud
    one -- the waveform-domain `audio_rel_rmse` it replaces did not, and it
    also counted an inaudible phase shift as a full-scale error.
    """
    import torch

    if cand.shape != gold.shape:
        return float("inf")
    c, g = _log_mel(cand, sr), _log_mel(gold, sr)
    denom = float(torch.std(g)) or 1.0
    return float(torch.mean(torch.abs(c - g)) / denom)


def audio_energy(wave: np.ndarray) -> float:
    """RMS of the waveform -- a destruction detector, not a fidelity one.

    `mel_vs_gold` cannot serve as a budget and is reported instead: measured
    across the frozen ladder, the distance from a stock render to the 50-step
    stock render is NOT monotone in step count. On v832_4s_32step the 32-step
    audio sat 0.496 from gold while the 11-step audio sat 0.255 -- the model
    writes a different but equally valid soundtrack at each step count, and
    which one happens to resemble the 50-step take is luck, not quality. The
    stock baseline failed its own gate on exactly that.

    Loudness does move monotonically: across all seven frozen shapes the
    low-step render is 14-57% quieter than the 50-step one, never louder. So
    "no quieter than the floor reference" is a direction the data supports,
    and it catches the failure that actually matters -- audio gone silent,
    collapsed or dropped. It does NOT catch loud-but-wrong; the auditor and
    the gated video path are what remain against that.
    """
    return float(np.sqrt(np.mean(np.asarray(wave, dtype=np.float64) ** 2)))


def video_rmse(cand: np.ndarray, gold: np.ndarray) -> float:
    """Kept from the old contract, now reported rather than gated.

    It stays in `metrics` for two reasons: continuity with every candidate
    graded before this change, and `speccomp.executor.declared_change_not_
    observed`, which reads this dict and needs at least one entry that is
    exactly zero when a declared numeric change did not actually land.
    """
    if cand.shape != gold.shape:
        return float("inf")
    return float(np.sqrt(np.mean((cand.astype(np.float64) - gold.astype(np.float64)) ** 2)))


def audio_rel_rmse(cand: np.ndarray, gold: np.ndarray) -> float:
    if cand.shape != gold.shape:
        return float("inf")
    err = np.sqrt(np.mean((cand.astype(np.float64) - gold.astype(np.float64)) ** 2))
    rms = float(np.sqrt(np.mean(gold.astype(np.float64) ** 2)))
    return float(err / rms) if rms > 0 else 0.0


# What `spec.equivalence_contract.distance[].name` may say. Resolved here and
# nowhere else: the framework never learns what a frame is. A name the task
# declares and this table does not have is a run that dies at grade time, so
# `tests/test_h3_quality.py` asserts the two stay in step.
#
# `kind` decides how the budget is read:
#   "distance"  -> value must be <= floor_value * (1 + budget)
#   "floor"     -> value must be >= floor_value * (1 - budget)
#   "report"    -> never gated, recorded only
METRICS = {
    "lpips_vs_gold":   {"fn": lpips_vs_gold,   "kind": "distance", "on": "video"},
    "mel_vs_gold":     {"fn": mel_vs_gold,     "kind": "report",   "on": "audio"},
    "audio_energy_floor": {"fn": audio_energy, "kind": "floor",    "on": "audio"},
    "hf_energy_floor": {"fn": hf_energy,       "kind": "floor",    "on": "video"},
    "video_rmse":      {"fn": video_rmse,      "kind": "report",   "on": "video"},
    "audio_rel_rmse":  {"fn": audio_rel_rmse,  "kind": "report",   "on": "audio"},
}
