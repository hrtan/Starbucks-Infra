"""Sampling parameters, matching the other speccompiler tasks' shape.

Only greedy (``temperature == 0.0``) is declared by the task; the engine's
decode uses the sampler's config precisely (``ignore_eos`` switches early
stopping), and any other mode is refused because it is outside the declared
static facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    ignore_eos: bool = False
    stop_token_ids: list[int] = field(default_factory=list)
    logprobs: bool = False
    seed: int | None = None

    @classmethod
    def coerce(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        return cls(**dict(value))