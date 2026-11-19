"""Scenario declaration and prompt drawing for the Qwen-Image-2.1 workload.

A diffusion image request, like the video sibling, has a cost set by the
*shape* (resolution x denoise steps), not the prompt: the prompt changes what
is generated, never how long it takes. So prompts are drawn fresh per
evaluation while the timing comparison stays valid across draws.

The scored shapes span several image sizes and aspect ratios — the axis the
task declares as the thing to specialise on, and the one a per-shape win must
be diluted across. All dimensions are divisible by (vae_scale_factor * 2), the
pipeline's own constraint for t2i output.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    width: int
    height: int
    steps: int

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown key(s) in scenario {d.get('name')!r}: {sorted(unknown)}")
        return cls(**d)

    def key(self) -> str:
        """Shape identity, for keying frozen reference data and timing caches."""
        return f"{self.width}x{self.height}|s{self.steps}"

    def request(self, prompt: str, seed: int) -> dict:
        return {
            "prompt": prompt,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "seed": seed,
        }


@dataclass
class PromptPool:
    prompts: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "PromptPool":
        data = json.loads(Path(path).read_text())
        prompts = data["prompts"] if isinstance(data, dict) else data
        if not prompts:
            raise ValueError(f"empty prompt pool at {path}")
        return cls(prompts=list(prompts))

    def draw(self, rng: random.Random, n: int) -> list[tuple[int, str]]:
        """n (index, prompt) pairs. Indices are what the frozen reference is keyed on."""
        idx = [rng.randrange(len(self.prompts)) for _ in range(n)]
        return [(i, self.prompts[i]) for i in idx]