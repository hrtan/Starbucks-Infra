"""Workload construction: real-text prompts at the shapes the spec declares.

Prompts are random crops of a private passage pool, tokenized with the model's
own tokenizer, so they look like real traffic (no near-uniform logits from
random ids) while being unknowable in advance.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scenario:
    name: str
    batch: int
    prompt_len: tuple[int, int]  # inclusive range of prompt lengths, in tokens
    max_new_tokens: int
    sampling: dict

    @classmethod
    def from_dict(cls, d: dict) -> Scenario:
        # A key this class does not know is a typo, and a silently dropped
        # typo changes the workload while the task file still describes the
        # one it meant. `stratify_lenght` loses a letter and the lengths stop
        # being bucketed; `new_token_jitter` loses an `s` and every request in
        # the batch goes back to a shared generation length -- which is the
        # exact invariant the jitter was added to remove, and which a captured
        # whole-decode graph depends on. Neither failure is visible in a
        # result, so the names are checked here.
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown key(s) in scenario {d.get('name', '?')!r}: "
                f"{', '.join(sorted(unknown))}; expected a subset of "
                f"{sorted(cls.__dataclass_fields__)}")
        lo, hi = d["prompt_len"]
        return cls(
            name=str(d["name"]),
            batch=int(d["batch"]),
            prompt_len=(int(lo), int(hi)),
            max_new_tokens=int(d["max_new_tokens"]),
            sampling=dict(d.get("sampling") or {"temperature": 0.0, "ignore_eos": True}),
        )


class PromptFactory:
    def __init__(self, passages_path: Path, model_dir: Path):
        from tokenizers import Tokenizer

        self.passages = json.loads(Path(passages_path).read_text(encoding="utf-8"))["passages"]
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def prompt(self, rng: random.Random, length: int) -> list[int]:
        ids: list[int] = []
        while len(ids) < length:
            text = rng.choice(self.passages)
            start = rng.randrange(0, max(1, len(text) // 2))
            ids.extend(self.tokenizer.encode(text[start:]).ids)
        return ids[:length]

    def batch(self, rng: random.Random, scenario: Scenario) -> list[list[int]]:
        lo, hi = scenario.prompt_len
        return [self.prompt(rng, rng.randint(lo, hi)) for _ in range(scenario.batch)]
