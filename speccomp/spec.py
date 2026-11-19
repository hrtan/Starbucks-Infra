"""SpecializationSpec: the static inputs the engine is compiled against.

In partial-evaluation terms the general engine is the program, and the spec is
the part of its input that is known at compile time: the model (architecture
and every shape), the device, the workload shapes and the sampling mode. The
spec also carries the *equivalence contract* every transformation must keep and
whether specialised paths must fall back to the general one outside the facts.

Everything here is derived from the task file plus the checkpoint itself, so
the facts the agents are told and the facts the grader tests cannot drift.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .tiers import EQUIVALENCE_LEVELS, EquivalenceContract, resolve_contract  # noqa: F401
from .mutations import MutationPolicy
from .watchdog import WatchdogPolicy

_DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def checkpoint_param_counts(model_dir: Path) -> dict[str, int]:
    """Parameter counts per tensor name, read from safetensors headers only."""
    counts: dict[str, int] = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with open(shard, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            size = 1
            for d in meta["shape"]:
                size *= int(d)
            counts[name] = size
    return counts


@dataclass
class ModelFacts:
    architecture: str = ""
    num_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    vocab_size: int = 0
    tie_word_embeddings: bool = False
    total_params: int = 0
    embedding_params: int = 0

    @classmethod
    def from_checkpoint(cls, model_dir: str | Path) -> ModelFacts:
        model_dir = Path(model_dir)
        outer = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        # Multimodal checkpoints (vision-language) nest the language tower's
        # facts under ``text_config``. Specialisation targets the language
        # engine, so read those facts when present instead of failing on a
        # missing top-level ``num_attention_heads``. ``architectures`` stays
        # at the top level for these checkpoints, so it is read from the
        # outer config when the nested one does not carry it.
        text = outer.get("text_config") or outer
        raw = text if text is not outer and "num_attention_heads" in text else outer
        # A sparse MoE checkpoint may declare no single dense FFN width, only
        # the per-expert width. The expert FFN is the width the decode path
        # streams, so it is the fact a specialisation needs.
        ffn = raw.get("intermediate_size", raw.get("moe_intermediate_size",
                                                   raw.get("shared_expert_intermediate_size")))
        if ffn is None:
            raise KeyError("config.json has no intermediate_size, moe_intermediate_size "
                           "or shared_expert_intermediate_size")
        heads = int(raw["num_attention_heads"])
        counts = checkpoint_param_counts(model_dir)
        emb = sum(v for k, v in counts.items() if k.endswith("embed_tokens.weight"))
        return cls(
            architecture=((raw.get("architectures") or outer.get("architectures") or ["?"])[0]),
            num_layers=int(raw["num_hidden_layers"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(ffn),
            num_heads=heads,
            num_kv_heads=int(raw.get("num_key_value_heads", heads)),
            head_dim=int(raw.get("head_dim") or int(raw["hidden_size"]) // heads),
            vocab_size=int(raw["vocab_size"]),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            total_params=sum(counts.values()),
            embedding_params=emb,
        )

    def weights_read_per_step(self) -> int:
        """Parameters a decode step must stream from memory.

        The embedding table is only gathered (a few rows), but the LM head is a
        full GEMV over vocab x hidden — which, for tied embeddings, is the same
        table read once more.
        """
        lm_head = self.vocab_size * self.hidden_size
        return self.total_params - self.embedding_params + lm_head

    def kv_bytes_per_token(self, dtype_bytes: int) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes


@dataclass
class ScenarioFacts:
    name: str
    batch: int = 1
    prompt_len: tuple[int, int] = (0, 0)
    max_new_tokens: int = 0
    sampling: dict = field(default_factory=dict)
    # Per-request generation length range. Its absence is itself a fact an
    # agent will exploit -- a batch that always stops at the same step is what
    # makes a whole-decode capture legal -- so it is rendered either way.
    new_tokens_jitter: tuple[int, int] | None = None
    arrivals: tuple[int, int] | None = None
    # Not every engine decodes tokens. A diffusion workload is a resolution,
    # a duration and a step count -- none of the fields above -- and the task
    # files that declare one use their own key (`shapes`) for it. Both halves
    # of that mismatch used to end in the same place: `scenarios` and
    # `offspec` came back EMPTY, silently. The contract block then told the
    # agent "the grader checks off-spec requests: (none declared)" while the
    # grader was measuring three of them and the watchdog was pricing them,
    # and the roofline reported the machine as unmeasured. Carrying the shape
    # here, under its own vocabulary, is what stops a declared workload from
    # being invisible to everything downstream.
    kind: str = "llm"
    shape: dict = field(default_factory=dict)

    def render(self) -> str:
        """One line for the contract block, in this scenario's own terms."""
        if self.kind != "llm":
            inner = ", ".join(f"{k} {v}" for k, v in self.shape.items())
            return f"{self.name} ({inner})" if inner else self.name
        return (f"{self.name} (batch {self.batch}, "
                f"prompt {self.prompt_len[0]}-{self.prompt_len[1]}, "
                f"sampling {self.sampling})")


@dataclass
class SpecializationSpec:
    model: ModelFacts
    scenarios: list[ScenarioFacts]
    offspec: list[ScenarioFacts]
    static_facts: dict
    equivalence: str = "token_exact"
    fallback_required: bool = True
    dtype: str = "float32"
    engine_paths: list[str] = field(default_factory=list)
    # Kernel-name fragment -> the projection groups it streams. Declared by the
    # task because kernel names belong to the engine being optimised.
    kernel_byte_groups: dict = field(default_factory=dict)
    # See simpleevolve.config.SpecConfig: the task author's measured profile
    # text, and the kernel-name categories the measured breakdown groups by.
    measured_profile: str = ""
    kernel_categories: list = field(default_factory=list)
    # The task's numbers for its tier: tolerance, probe, distance budget. Empty
    # for the two exact tiers, which need no numbers beyond the tier itself.
    contract_decl: dict = field(default_factory=dict)
    # What the task will tolerate in a win that only exists at one exact shape.
    watchdog_decl: dict = field(default_factory=dict)
    # How a generation's brood should differ from its parent and from each
    # other. Undeclared means the historical behaviour: eight samples from
    # one prompt against the incumbent.
    mutations_decl: dict = field(default_factory=dict)

    @cached_property
    def watchdog(self) -> WatchdogPolicy:
        return WatchdogPolicy.from_declaration(self.watchdog_decl)

    @cached_property
    def mutations(self) -> MutationPolicy:
        return MutationPolicy.from_declaration(self.mutations_decl)

    @cached_property
    def contract(self) -> EquivalenceContract:
        """The resolved tier. ``equivalence`` keeps the literal task wrote."""
        return resolve_contract(self.equivalence, self.contract_decl)

    @classmethod
    def from_config(cls, config) -> SpecializationSpec:
        spec = config.spec
        decl = dict(getattr(spec, "equivalence_contract", {}) or {})
        resolve_contract(spec.equivalence, decl)   # refuse an unknown or under-declared tier here
        wd = dict(getattr(spec, "watchdog", {}) or {})
        WatchdogPolicy.from_declaration(wd)        # refuse a malformed policy here too
        model_dir = spec.model_dir or config.grader.args.get("model_dir", "")
        model = ModelFacts.from_checkpoint(model_dir) if model_dir else ModelFacts()

        def scen(d):
            # Dispatch on the fields present, not on the key the task filed
            # them under: `shapes` and `scenarios` are both "what the grader
            # will measure", and an engine without a token loop simply has no
            # prompt_len to offer.
            if "prompt_len" not in d:
                return ScenarioFacts(
                    str(d.get("name", "")), kind="shape",
                    shape={k: v for k, v in d.items() if k != "name"})
            lo, hi = d["prompt_len"]
            j = d.get("new_tokens_jitter")
            return ScenarioFacts(str(d["name"]), int(d["batch"]), (int(lo), int(hi)),
                                 int(d["max_new_tokens"]), dict(d.get("sampling") or {}),
                                 (int(j[0]), int(j[1])) if j else None,
                                 (lambda a: (int(a[0]), int(a[1])) if a else None)(
                                     d.get("arrivals")))

        args = config.grader.args or {}
        return cls(
            model=model,
            scenarios=[scen(d) for d in (args.get("scenarios") or args.get("shapes") or [])],
            offspec=[scen(d) for d in (args.get("offspec") or args.get("offspec_shapes") or [])],
            static_facts=dict(spec.static_facts),
            equivalence=spec.equivalence,
            fallback_required=spec.fallback_required,
            dtype=str(spec.static_facts.get("dtype", "float32")),
            engine_paths=list(spec.engine_paths),
            kernel_byte_groups=dict(getattr(spec, "kernel_byte_groups", {}) or {}),
            measured_profile=str(getattr(spec, "measured_profile", "") or ""),
            kernel_categories=[list(x) for x in (getattr(spec, "kernel_categories", None) or [])],
            contract_decl=decl,
            watchdog_decl=wd,
            mutations_decl=dict(getattr(spec, "mutations", {}) or {}),
        )

    @property
    def dtype_bytes(self) -> int:
        return _DTYPE_BYTES.get(self.dtype, 4)

    def fingerprint(self) -> dict:
        """Flat facts for ``RuntimeState.model_fingerprint``.

        The applicability gate compares a hypothesis's ``preconditions`` with
        these keys, which turns it into a legality check: a transformation that
        assumes ``batch_sizes=[1]`` is rejected when the spec declares [1, 8].
        """
        facts = {
            "architecture": self.model.architecture,
            "num_layers": self.model.num_layers,
            "hidden_size": self.model.hidden_size,
            "num_heads": self.model.num_heads,
            "num_kv_heads": self.model.num_kv_heads,
            "head_dim": self.model.head_dim,
            "vocab_size": self.model.vocab_size,
            "tie_word_embeddings": self.model.tie_word_embeddings,
            **self.contract.fingerprint_facts(),
        }
        for k, v in self.static_facts.items():
            facts.setdefault(k, v)
        return facts

    def render(self) -> str:
        m = self.model
        if m.num_layers or m.hidden_size or m.total_params:
            model_line = (
                f"model       {self.static_facts.get('model', m.architecture)} ({m.architecture}): {m.num_layers} layers, "
                f"hidden {m.hidden_size}, ffn {m.intermediate_size}, {m.num_heads} q heads / {m.num_kv_heads} kv heads, "
                f"head_dim {m.head_dim}, vocab {m.vocab_size}, tied embeddings {m.tie_word_embeddings}, "
                f"{m.total_params / 1e6:.0f}M params, dtype {self.dtype}")
        else:
            # Not a decoder LLM (h3_video's video/audio DiT): the ModelFacts
            # schema was never populated, and printing its zero defaults told
            # every agent call the model had "0 layers ... 0M params".
            model_line = (
                f"model       {self.static_facts.get('model', m.architecture) or '(unnamed)'}: "
                f"architecture facts not probed for this model (read the code); dtype {self.dtype}")
        lines = [model_line]
        for s in self.scenarios:
            if s.new_tokens_jitter:
                lo, hi = s.new_tokens_jitter
                length = (f"{lo}-{hi} new tokens DRAWN PER REQUEST (the batch has no single "
                          f"number of remaining steps at any point)")
            else:
                length = (f"{s.max_new_tokens} new tokens for every request in the batch "
                          f"(so the batch does share one remaining-step count)")
            if s.arrivals:
                lo, hi = s.arrivals
                members = (f"batch GROWS to {s.batch}: the first request starts alone and the rest "
                           f"join at decode steps drawn from {lo}-{hi}, so there is no fixed "
                           f"batch size to build around")
            else:
                members = (f"batch {s.batch}, all starting together and staying for the whole "
                           f"decode")
            lines.append(
                f"scenario    {s.name}: {members}, prompt {s.prompt_len[0]}-{s.prompt_len[1]} tokens, "
                f"{length}, sampling {s.sampling}"
            )
        other = {k: v for k, v in self.static_facts.items() if k not in ("model", "architecture", "dtype")}
        if other:
            lines.append("facts       " + ", ".join(f"{k}={v}" for k, v in other.items()))
        lines.append(self.contract.render())
        if self.fallback_required:
            off = "; ".join(s.render() for s in self.offspec)
            lines.append(
                "guards      every specialised path must test the facts it assumes and fall back to the "
                f"general path otherwise; the grader checks off-spec requests: {off or '(none declared)'}"
            )
        return "\n".join(lines)
