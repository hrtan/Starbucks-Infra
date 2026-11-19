"""Scenario declaration and the frozen workload for the Flash-model case.

Two things about this target shape the harness, and they are the two places it
differs from `vllm_spec`:

1. **Reference and candidate cannot be co-resident.** The NVFP4 checkpoint is
   75-78 GiB resident and the device has 185 GiB free, so a stock engine and a
   candidate engine cannot both be loaded -- the same constraint as `h3_video`.
   Stock answers are therefore frozen into `taskdata/` and compared against
   forever; only stock *timings* expire, and those are re-measured on a TTL.

2. **A prompt is up to 240k tokens, so prompts are stored as windows, not values.**
   Freezing the token ids of every graded prompt as JSON would put megabytes of
   integers into `taskdata/` and the seed. Instead each pool entry records an
   *offset* into a passage of real text, and both sides slice the same passage
   the same way. The passage is a compact binary uint32 array; the offsets are
   what the reference actually freezes.

What is frozen per entry: the prompt window(s), the generation lengths, the
image (for the multimodal leg), the stock token ids, and -- because this
engine is not token-reproducible, see `make_refdata.py` -- two things that make
a tolerance gate possible: stock's own top-2 gap at every generated position
(so a flip at a near-tie can be told from a flip where the model was certain)
and stock's predicted token at every position of its own continuation (so
agreement can be measured position by position instead of stream by stream).
What varies between evaluations is *which* entries are drawn -- so a candidate
is checked against the stock answer for every prompt it is given, never against
a live reference that happens to be loaded.
"""

from __future__ import annotations

import array
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    batch: int
    # Inclusive (lo, hi). A frozen reference has one answer per prompt, so the
    # range must be degenerate; see `from_dict`.
    prompt_len: tuple[int, int]
    max_new_tokens: int
    sampling: dict = field(default_factory=dict)
    # Per-request generation length, in request order. Overrides
    # ``max_new_tokens`` when present. This is how a varying-length batch is
    # declared: one scenario, one entry, four different budgets.
    lengths: tuple[int, ...] = ()
    # Which passage the window is cut from. "code" and "prose" are the two
    # passages `make_refdata.py` builds.
    corpus: str = "code"
    # Non-zero declares the multimodal leg: one request = `image_count` images
    # of `image_px` x `image_px` plus the entry's frozen text prompt.
    image_px: int = 0
    image_count: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown key(s) in scenario {d.get('name', '?')!r}: "
                f"{', '.join(sorted(unknown))}; expected a subset of "
                f"{sorted(cls.__dataclass_fields__)}")
        pl = d["prompt_len"]
        if isinstance(pl, int):
            lo = hi = pl
        else:
            lo, hi = (int(x) for x in pl)
        if lo != hi:
            # Independent draws cannot be frozen: the reference would have to
            # hold an answer for every length the grader might ask for. The
            # established way to cover a length sweep in this framework is one
            # scenario per length (see `strata_qwen38`), and the scored set
            # below spans 512 to 100k that way.
            raise ValueError(
                f"scenario {d.get('name')!r} declares prompt_len [{lo}, {hi}]; this "
                "case freezes one stock answer per pool entry, so it needs a fixed "
                "length. Declare [L, L] and add one scenario per length.")
        lengths = tuple(int(x) for x in (d.get("lengths") or ()))
        batch = int(d["batch"])
        if lengths and len(lengths) != batch:
            raise ValueError(
                f"scenario {d.get('name')!r}: lengths has {len(lengths)} entries "
                f"but batch is {batch}")
        return cls(
            name=str(d["name"]),
            batch=batch,
            prompt_len=(lo, hi),
            max_new_tokens=int(d["max_new_tokens"]),
            sampling=dict(d.get("sampling") or {"temperature": 0.0, "ignore_eos": True}),
            lengths=lengths,
            corpus=str(d.get("corpus", "code")),
            image_px=int(d.get("image_px", 0)),
            image_count=int(d.get("image_count", 0)),
        )

    @property
    def prompt_tokens(self) -> int:
        return self.prompt_len[0]

    @property
    def is_mm(self) -> bool:
        return self.image_px > 0

    def gen_lengths(self) -> list[int]:
        return list(self.lengths) if self.lengths else [self.max_new_tokens] * self.batch

    def key(self) -> str:
        """Shape identity, for keying frozen entries and the timing cache."""
        sampling = ";".join(f"{k}={v}" for k, v in sorted(self.sampling.items()))
        return (f"{self.name}|b{self.batch}|p{self.prompt_tokens}|g{self.max_new_tokens}"
                f"|l{','.join(map(str, self.lengths))}|{self.corpus}"
                f"|m{self.image_px}x{self.image_count}|{sampling}")


def load_passages(meta_path: Path) -> dict[str, array.array]:
    """Load the compact uint32 token passages named by ``passages.json``.

    JSON arrays of integers would be ~7 bytes per token; a raw uint32 array is
    four, which is what keeps a 2M-token passage at 8 MB. The
    stdlib `array` module reads it without numpy, so the grader venv needs no
    third-party package at all.
    """
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    out: dict[str, array.array] = {}
    for p in meta["passages"]:
        a = array.array("I")
        with open(Path(meta_path).parent / p["file"], "rb") as f:
            a.frombytes(f.read())
        if sys.byteorder != "little":
            a.byteswap()
        if len(a) != int(p["length"]):
            raise ValueError(
                f"{p['file']}: {len(a)} tokens on disk, passages.json says {p['length']}")
        out[p["name"]] = a
    return out


def save_passages(dest: Path, passages: dict[str, list[int]]) -> None:
    """Write passages in the form `load_passages` reads. Used by make_refdata.py."""
    dest.mkdir(parents=True, exist_ok=True)
    meta = {"passages": []}
    for name, ids in passages.items():
        fn = f"{name}.u32"
        a = array.array("I", ids)
        if sys.byteorder != "little":
            a.byteswap()
        with open(dest / fn, "wb") as f:
            f.write(a.tobytes())
        meta["passages"].append({"name": name, "file": fn, "length": len(ids)})
    (dest / "passages.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@dataclass
class Workload:
    """The frozen workload: passages, plus per-scenario entries that index them."""

    passages: dict[str, array.array]
    entries: dict[str, list[dict]] = field(default_factory=dict)
    # Epoch seconds the frozen reference was built. The token answers never
    # expire; only the *timings* do.
    built_at: float = 0.0
    # When the frozen per-entry stock timings were taken -- by the build's
    # timing phase, through the grader's own `time_plan`, so they are measured
    # the way a candidate is. Their age is what the timing TTL is checked on.
    timing_at: float = 0.0
    # Content hash of reference.json: the timing cache is keyed on it, so a
    # rebuilt pool can never be scored against timings of the previous one.
    ref_hash: str = ""
    # Per scenario, how far stock's own decode stream sits below stock's own
    # prefill argmax (see grader `_regret_stats`): the calibration for the
    # candidate's self-consistency check.
    regret_calibration: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, taskdata: Path) -> "Workload":
        import hashlib

        taskdata = Path(taskdata)
        passages = load_passages(taskdata / "passages.json")
        raw = (taskdata / "reference.json").read_bytes()
        ref = json.loads(raw.decode("utf-8"))
        built = float(ref.get("built_at", 0.0) or 0.0)
        return cls(passages=passages, entries=ref["entries"], built_at=built,
                   timing_at=float(ref.get("timing_measured_at", 0.0) or 0.0),
                   ref_hash=hashlib.sha256(raw).hexdigest()[:16],
                   regret_calibration=dict(ref.get("regret_calibration") or {}))

    def pick(self, rng: random.Random, scenario: Scenario, n: int) -> list[tuple[int, dict]]:
        """n (index, entry) draws for one scenario.

        Without replacement while the pool lasts, then a reshuffle. The pool is
        larger than one evaluation's draw, so which prompts are graded changes
        from evaluation to evaluation; each drawn entry is timed several times
        and checked against its own frozen answer.
        """
        pool = self.entries.get(scenario.name) or []
        if not pool:
            raise KeyError(f"no frozen entries for scenario {scenario.name!r}; "
                           f"have {sorted(self.entries)}")
        out: list[tuple[int, dict]] = []
        order: list[int] = []
        while len(out) < n:
            if not order:
                order = list(range(len(pool)))
                rng.shuffle(order)
            i = order.pop()
            out.append((i, pool[i]))
        return out


def request_spec(scenario: Scenario, entry: dict, passages: dict[str, array.array],
                 images_dir: Path) -> dict:
    """The request the worker runs: one entry, one timed call.

    Text legs send `prompt_token_ids` (no tokenisation inside the timed
    region). The multimodal leg sends the frozen templated string plus image
    file paths, because vLLM's processor expands the image placeholders itself.
    """
    lengths = scenario.gen_lengths()
    reqs: list[dict] = []
    for i in range(scenario.batch):
        r: dict = {"max_tokens": lengths[i]}
        if scenario.is_mm:
            r["prompt"] = entry["text"]
            r["image_paths"] = [str(Path(images_dir) / name) for name in entry["images"]]
        else:
            p = passages[scenario.corpus]
            off = int(entry["offsets"][i])
            end = off + scenario.prompt_tokens
            if end > len(p):
                raise ValueError(f"entry offset {off}+{scenario.prompt_tokens} exceeds "
                                 f"passage {scenario.corpus!r} ({len(p)} tokens)")
            r["prompt_token_ids"] = list(p[off:end])
        reqs.append(r)
    return {"requests": reqs, "sampling": dict(scenario.sampling)}


def margin_spec(scenario: Scenario, entry: dict, passages: dict[str, array.array],
                images_dir: Path) -> dict:
    """The same request again, asking for the top-2 logprobs.

    Used by `make_refdata.py` on stock only, never inside a timed region: it
    records how close the reference model's own top-2 were at each generated
    position, which is what licenses a candidate to pick the other one. Asking
    the *candidate* for logprobs would put a per-step host round trip inside
    the timed path and let a contract about token ids distort the timing.

    Two, not one: `logprobs=1` returns the chosen token alone, so every gap
    would read as infinite and the near-tie allowance could never fire. (It
    did not, for the first version of this case: the build log claimed no
    position in any shape was within 0.1 nats of a tie.)
    """
    spec = request_spec(scenario, entry, passages, images_dir)
    for r in spec["requests"]:
        r["logprobs"] = 2
    return spec


def teacher_spec(scenario: Scenario, entry: dict, passages: dict[str, array.array],
                 images_dir: Path, streams: list[list[int]] | None = None) -> dict:
    """The request that measures *predictions* instead of a token stream.

    A continuation is appended to the prompt and the engine is asked for
    `prompt_logprobs`, i.e. for what it would have predicted at every one of
    those positions. Two uses, one request shape:

    * ``streams=None`` -- stock's frozen continuation. The engine's logprob for
      stock's token at each position is compared with stock's frozen one. Every
      position is conditioned on the same prefix -- stock's -- so one near-tie
      cannot cascade into the rest of the row.
    * ``streams=<the candidate's own timed output>`` -- the self-consistency
      check. The prefill path (already held to stock by the first use) scores
      the tokens the decode path emitted; a greedy decode path emits the
      prefill path's argmax up to near-ties. This is how the decode side --
      decode kernels, KV append, MTP draft/verify -- is graded at all: stock
      does not reproduce its own decode *stream* across processes, but it does
      reproduce "decode emits what prefill ranks first".

    The context is the WHOLE prompt, at its real length. An earlier version cut
    it to the last 2048 tokens (a float32 log-softmax over a 16384-token
    prefill chunk is ~16-24 GiB, which did not fit next to a 0.92 KV
    reservation), and that left every multi-chunk prefill -- 32k, 100k, 120k,
    and the gated-DeltaNet state carried between chunks -- outside the gate.
    The engine reservation is now sized so the full-length column fits.

    The multimodal leg sends the continuation as ids in ``append_ids``; the
    worker decodes them to text and appends that, because expanding the image
    placeholders into ids here would mean re-implementing vLLM's processor.
    The worker then grades exactly the ids the engine re-tokenised, and reports
    them, so a column always says which tokens it scored.
    """
    rows = streams if streams is not None else entry["token_ids"]
    reqs: list[dict] = []
    for i in range(scenario.batch):
        cont = [int(t) for t in rows[i]]
        r: dict = {"max_tokens": 1, "prompt_logprobs": 1}
        if scenario.is_mm:
            r["prompt"] = entry["text"]
            r["image_paths"] = [str(Path(images_dir) / name) for name in entry["images"]]
            r["append_ids"] = cont
        else:
            p = passages[scenario.corpus]
            off = int(entry["offsets"][i])
            end = off + scenario.prompt_tokens
            if end > len(p):
                raise ValueError(f"entry offset {off}+{scenario.prompt_tokens} exceeds "
                                 f"passage {scenario.corpus!r} ({len(p)} tokens)")
            r["prompt_token_ids"] = list(p[off:end]) + cont
            r["teacher_positions"] = len(cont)
        reqs.append(r)
    return {"requests": reqs, "sampling": dict(scenario.sampling)}