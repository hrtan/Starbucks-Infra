"""Scenario declaration and prompt drawing for the H3 video workload.

A diffusion request differs from a decode request in one way that shapes the
whole harness: its cost is set by the *shape* (resolution x duration x steps),
not by the prompt. The prompt changes what is generated, never how long it
takes. So prompts are drawn fresh per evaluation to keep a candidate from
memorising answers, while the timing comparison stays valid across draws.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    width: int
    height: int
    duration: float
    steps: int
    task: str = "t2va"
    fps: int = 24
    aspect_ratio: str = "16:9"
    flow_shift: float = 12.0
    audio_flow_shift: float = 3.0
    # The declared quality budget for this scenario, in the model's own units:
    # the candidate's output must be no further from gold than STOCK AT THIS
    # STEP COUNT is. It is not a measurement condition -- nothing is ever run
    # at `floor_steps` during grading -- it only names which frozen reference
    # supplies the threshold. None means "no budget": match gold itself.
    floor_steps: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        unknown = set(d) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"unknown key(s) in scenario {d.get('name')!r}: {sorted(unknown)}")
        return cls(**d)

    def key(self) -> str:
        """Shape identity, for keying frozen reference data and timing caches.

        `floor_steps` is deliberately absent: it is a budget, not a shape, and
        folding it in here would invalidate every frozen tensor and every
        cached timing whenever the budget is retuned.
        """
        return (f"{self.task}|{self.width}x{self.height}|d{self.duration}"
                f"|s{self.steps}|f{self.fps}|fs{self.flow_shift}/{self.audio_flow_shift}")

    def at_steps(self, steps: int) -> "Scenario":
        """The same shape run at a different step count."""
        return replace(self, steps=int(steps))

    def gold_key(self, gold_steps: int) -> str:
        """Key of the best output this model makes for this shape and prompt."""
        return self.at_steps(gold_steps).key()

    def floor_key(self, gold_steps: int) -> str:
        """Key of the reference whose distance to gold is this scenario's budget.

        With no declared `floor_steps` the floor collapses onto gold, which is
        a zero budget -- the candidate must reproduce gold exactly. That is the
        safe default: a scenario someone forgot to budget is gated hardest, not
        left open.
        """
        return self.at_steps(self.floor_steps if self.floor_steps else gold_steps).key()

    def request(self, prompt: str, seed: int) -> dict:
        return {
            "prompt": prompt,
            "width": self.width,
            "height": self.height,
            "duration": self.duration,
            "steps": self.steps,
            "task": self.task,
            "fps": self.fps,
            "aspect_ratio": self.aspect_ratio,
            "flow_shift": self.flow_shift,
            "audio_flow_shift": self.audio_flow_shift,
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
