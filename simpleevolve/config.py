"""YAML config with dotted-path overrides, built on plain dataclasses.

No config framework. A task file is small enough that `yaml.safe_load` plus a
recursive constructor covers it, and keeping the schema as dataclasses means an
unknown key is an error at load time rather than a silent no-op.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass
class TaskConfig:
    name: str = "task"
    description: str = ""
    # True when a lower score is better (e.g. loss). Flips the leaderboard and
    # the plateau detector together, so they can never disagree.
    minimize: bool = False


@dataclass
class WorkspaceConfig:
    repo: str = "."
    seed: str = ""
    results_dir: str = "results"
    # Shell commands run once inside each fresh agent worktree.
    setup: list[str] = field(default_factory=list)


@dataclass
class GraderConfig:
    entrypoint: str = ""
    setup: list[str] = field(default_factory=list)
    # Paths copied into <run>/private/, the one place agents cannot read.
    private: list[str] = field(default_factory=list)
    timeout: int = 600
    args: dict = field(default_factory=dict)
    # Create the grader venv with --system-site-packages, so GPU tasks can use
    # the machine's torch/CUDA stack instead of reinstalling it per run.
    system_site_packages: bool = False


@dataclass
class AgentsConfig:
    count: int = 2
    model: str = "sonnet"
    # 0 = no cap; let the CLI run until it exits on its own.
    max_turns: int = 0
    # Reasoning effort for every agent, passed as ``claude --effort``. Empty
    # means "do not
    # set it", which leaves the CLI at its own default rather than inheriting
    # whatever the launching shell happened to have.
    effort: str = ""
    # A Claude settings JSON whose `env` block is applied to the search's own
    # subprocesses -- hypothesis, judge, implement, dossier -- and to nothing
    # else. This is how those agents reach a gateway or a model the launching
    # shell is not configured for, without the process environment changing:
    # exporting it would move every call in the run, this session included,
    # and `spec.audit.settings` would stop being the independent choice it is
    # meant to be. The auditor keeps its own.
    settings: str = ""
    # Distinct opening directions for generation 0, one per agent. At t=0 the
    # population has no history, so every agent otherwise reasons from identical
    # information and lands the same first change — measured at 6 of 8 agents in
    # a prior run. Fewer angles than agents is fine; the rest get no angle.
    angles: list[str] = field(default_factory=list)


@dataclass
class CadenceConfig:
    # Every N generations, the highest-scoring agent also rewrites SETTLED.md.
    # 0 disables it. Reflection is not here: writing memory happens every
    # generation, because a fresh session is all an agent gets.
    consolidate_every: int = 3


@dataclass
class RunConfig:
    # How many generations to run. Total evals is generations * agents.count,
    # so adding agents can no longer silently divide each one's depth.
    generations: int = 10
    # Wall-clock bound on one generation. An agent still working when it expires
    # is killed and contributes no candidate that generation. This is the whole
    # of stall handling: there is nothing to exempt, because nothing waits.
    generation_timeout: int = 2400
    # How often the barrier checks for finished agents and the STOP file.
    poll_seconds: float = 2.0
    run_dir: str = ""


@dataclass
class BayesConfig:
    """Hyperparameters for the dual-track Bayesian loop (the ``bayes`` engine).

    Kept here — on the shared config — rather than in the ``bayes`` package so a
    single task.yaml can drive either engine, and so ``load_config`` accepts the
    ``bayes:`` section without the engine having to reach into simpleevolve's
    private config machinery.
    """

    # Which engine drives the loop: 'legacy' (dual-track RF/UCB) or 'infra'
    # (runtime-state evolution with ICL judgment). Legacy paths stay readable.
    mode: str = "legacy"

    generations: int = 10
    # Outer track: parent acquisition = true_score + kappa_parent * sigma_parent.
    kappa_parent: float = 1.0
    # Inner track: child UCB = mu + kappa_child * sigma.
    kappa_child: float = 1.0
    num_parents: int = 1  # M: parents chosen per iteration (1..M)
    n_children: int = 8  # N: children generated per iteration
    top_k: int = 2  # K: children that survive to a real benchmark
    # Idle seconds between consecutive benchmarks (they run strictly serially).
    eval_cooldown: float = 0.0
    selection: str = "roulette"  # roulette | top
    temperature: float = 1.0  # roulette sharpness
    # Embedding backend. Empty endpoint = no service configured: the
    # deterministic hash mock is used. mock=None means "try real, degrade".
    embedding_endpoint: str = ""
    embedding_model: str = "qwen3.7-text-embedding"
    embedding_dim: int = 1024
    embedding_mock: bool | None = None
    # ideaLAB AK (Bearer). Empty reads the IDEALAB_API_KEY env var.
    embedding_api_key: str = ""
    # Optional cold-start plans, benchmarked before the first iteration.
    seed_texts: list[str] = field(default_factory=list)
    # Surrogate: project embeddings down before fitting. High-dim embeddings
    # (1024) with a handful of samples make the random forest pure noise; a
    # fixed, seeded Gaussian projection to a low dim keeps pairwise distance
    # structure while making tree splits meaningful. 0 disables the projection.
    surrogate_proj_dim: int = 64
    # Min evaluated samples before the surrogate is trusted to select children
    # or score parents. Below this, the tracks fall back to uniform-random
    # selection — the honest cold start, since a surrogate fitted on a few
    # points is worse than a coin flip.
    surrogate_min_samples: int = 24


@dataclass
class InfraConfig:
    """Conditioning facts for the inference-infra search (section 8.8)."""

    # `model_family`, `architecture_features`, `trace_adapter` and `workloads`
    # used to sit here and were read by nothing anywhere in the repo. A
    # config field with no consumer is a promise the code does not keep: a
    # task author sets it, nothing objects, and nothing happens -- the same
    # shape as the brood strategy label that was requested for the life of
    # the feature and never stored. Removed rather than left as
    # documentation, so a task that sets one now fails at load with
    # "unknown key" instead of being quietly ignored.
    hardware: dict = field(default_factory=dict)
    objectives: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)
    # Selection weights (section 7.8's value = trust·judge + beta·explore +
    # zeta·unreliability + lookahead + eta·diversity − rho·risk). Kept here so
    # a task can restate them; the defaults are the engine's own literals, so a
    # task that declares nothing gets exactly the historical behaviour.
    rho: float = 1.0
    lookahead: float = 0.3
    beta: float = 0.5
    zeta: float = 0.2
    eta: float = 0.2


@dataclass
class JudgeConfig:
    """The ICL judge (section 8.3). ``kind: legacy_rf`` keeps the RF as a shadow."""

    # This whole block used to be read by nobody: the driver built the judge
    # from literals, so a task that declared a `judge:` section was parsed
    # and ignored. That is why the judge -- the one component that decides
    # which five of twenty candidates are worth a benchmark -- could be
    # neither configured nor ablated, and why the signals that only the
    # pairwise and multi-sample paths produce were permanently absent.
    #
    # The defaults below are now what the driver actually does, which is NOT
    # what they said before: `pairwise` and `order_swap` claimed True while
    # production ran them False, and `cheap` was not representable at all.
    # Wiring the block up without this correction would have turned pairwise
    # voting on for every existing task at once -- a large, silent change in
    # both cost and behaviour, arriving as a bug fix.
    kind: str = "icl"  # icl | legacy_rf
    model: str = ""              # empty: follow agents.model
    initial_samples: int = 2
    escalation_samples: int = 6
    # One sample, one role, one prompt family per candidate. The multi-view
    # machinery exists and is off for cost; turning it on is now a task's
    # decision rather than an edit to the driver.
    cheap: bool = True
    pairwise: bool = False
    order_swap: bool = False
    parallel: bool = True
    retrieval_k: int = 6
    abstain_below_coverage: float = 0.25
    calibration: str = "residual_quantile"


@dataclass
class SpecConfig:
    """What the specialising compiler compiles *for* (speccomp).

    ``static_facts`` are the inputs fixed at compile time — model, device,
    workload shapes, sampling mode. A candidate may assume them only behind a
    guard that falls back to the general path; the grader's off-spec checks
    enforce that. ``equivalence`` is the contract a transformation must keep.
    """

    model_dir: str = ""
    equivalence: str = "token_exact"  # raw_tolerance | artifact_exact | quality_budget
    # The tier's numbers: rel_tol/abs_floor for tier 1, probe + distance budget
    # for tier 3. Tier 3 is refused without a distance -- see speccomp.tiers.
    equivalence_contract: dict = field(default_factory=dict)
    # How much narrowness this task will pay for. Empty = report only, which
    # leaves every existing task's score byte-identical. See speccomp.watchdog.
    watchdog: dict = field(default_factory=dict)
    # The auditor: a model that reads each winning candidate's diff and
    # says whether the speedup was earned. Empty = off. See speccomp.audit
    # for the knobs; `{}` alone turns it on with the defaults.
    audit: dict = field(default_factory=dict)
    # Who allocates the brood. Empty = the declared `mutations` mix is
    # used unchanged, which is the behaviour every run had before this
    # existed. See speccomp/broodplan.py for why it is opt-in.
    brood_planner: dict = field(default_factory=dict)
    # What a brood of paraphrases costs: report | regenerate | drop.
    # Empty = report, which is what every run did before the check
    # existed. See speccomp/broodplan.py:DuplicatePolicy.
    brood_duplicates: dict = field(default_factory=dict)
    # Counts per mutation strategy for a generation's brood. Empty keeps the
    # historical behaviour: every child a sample from one prompt against the
    # incumbent. See speccomp.mutations.
    mutations: dict = field(default_factory=dict)
    # Of the candidates benchmarked each generation, how many go to one the
    # judge did NOT pick, drawn at random from those that cleared the gates.
    #
    # The judge's output is only ever used to rank, and until this existed a
    # run could not tell a judge that ranks well from one that ranks at
    # random: the only candidates ever measured were the ones it chose, which
    # shows whether the order within its picks was right and never whether it
    # separates good from bad. One slot in five buys the missing arm, and
    # caps what a bad judge can cost a generation. 0 keeps the old behaviour.
    control_slots: int = 0
    # Fold past gated-but-never-selected plans back into each generation's
    # selection pool, so a candidate the judge passed over keeps a chance to be
    # implemented later instead of expiring after one generation.
    replay_history: bool = False
    # Geometric decay applied to a replayed plan's stored value per generation
    # since it was screened out. A plan passed over long ago keeps a nonzero
    # chance but stops crowding out fresh candidates: value * decay^age.
    replay_decay: float = 0.7
    static_facts: dict = field(default_factory=dict)
    fallback_required: bool = True
    # Code the agent may change (informational; the repo is the boundary).
    engine_paths: list[str] = field(default_factory=list)
    # How many of a hypothesis's `code_refs` must name code that already
    # exists, checked by AST against the parent's tree and the installed
    # packages its overlay shadows. A failure buys one repair round and is
    # then annotated on the plan, never a rejection: a plan may name the
    # symbol it intends to create. 0 disables the check (and the ask).
    min_code_refs: int = 1
    # Hardware probing for the TargetProfile (bandwidth, launch latency, ...).
    probe_target: bool = True
    # Research the accelerator's documented mechanisms with a web-capable
    # agent. Skipped automatically when the probe found no accelerator.
    device_dossier: bool = True
    # Roofline-based stopping: stop when the best candidate reaches this fraction
    # of the analytical floor on every scenario, or after ``plateau_generations``
    # generations without a ``min_gain`` relative improvement.
    stop_at_roofline_fraction: float = 0.8
    plateau_generations: int = 8
    # Fail a candidate whose kernel fingerprint is identical to stock, i.e.
    # one whose change never reached the engine. Detection always runs and is
    # always recorded; this only decides whether it REFUSES. Off while the
    # detector is still one-sided -- it is proven to catch a change that did
    # not land, and unproven not to flag one that did, so a run measuring
    # something else should not have its candidates judged by it.
    noop_gate: bool = True
    # Run implement agents as this uid so the measurement is out of their
    # reach. The permission file cannot do this job: `Bash` is allowed
    # wholesale, so a Read() deny stops the Read tool and not `cat`.
    # Measured before this existed: an agent's working directory could read
    # both the grader source and the whole prompt corpus.
    #
    #   -1  work it out from the machine
    #    0  off (the default)
    #   >0  that uid exactly
    #
    # Off by default because enforcement costs the agent its inner loop on
    # a machine like the one this was built for: the model checkpoint sits
    # behind a 0700 shared mount, so a dropped agent cannot run the
    # `bench_command` the prompt tells it to run before and after every
    # edit. Measured live -- every candidate would have been a blind edit,
    # and the symptom would have looked like a weak model. Turn it on only
    # where `isolation.setup` reports no CANNOT REACH lines. Detection
    # (deny rules + tripwire) stays on at every setting; the audit agent in
    # speccomp.audit is the other half, and it does not need privilege.
    agent_uid: int = 0
    # Refuse to start when the machine cannot enforce, instead of running
    # with detection only. Off by default: most machines are not root, and
    # a framework that will not run for them is not a framework. Turn it on
    # for a run whose numbers are going into a paper.
    isolation_required: bool = False
    # Where agent worktrees live. Empty means "work it out": they stay in
    # the run when `agent_uid` can reach it, and move to the system temp
    # directory when it cannot. On the machine this was built for
    # /mnt/workspace is drwx------, so dropping privileges locked the agent
    # out of its own worktree as well as out of the grader, and the first
    # symptom was candidates that produced nothing. Probing for that beats
    # asking every new user to know it.
    agent_worktree_root: str = ""
    min_gain: float = 0.01
    # Promotion on a readable gain instead of on the argmax. 0 keeps the old
    # rule: any measured gain over the parent is "improved" and the top score
    # becomes the next parent. Above 0, a candidate is "improved" only when it
    # beats its parent by this fraction (inside the band it is "baseline"),
    # and only a lineage made of such steps may be built on. Set it above the
    # run's self-noise: on qwen38_flash_vllm the unmodified engine scored
    # 0.993 and 1.005 against itself, and a 1.008 candidate -- noise -- was
    # promoted and built on for three generations.
    promotion_margin: float = 0.0
    # Recipe library shared across runs (enables transfer to other models).
    recipe_library: str = ""
    # Fallback hypotheses used only when the model fails to produce enough
    # valid ones. They are *priors supplied by the task author*, so they are
    # declared here rather than hidden in the driver: an improvement that came
    # from a sentinel is not evidence that the search found anything, and the
    # `--no-sentinels` ablation exists to measure exactly that difference.
    sentinels: list = field(default_factory=list)
    # A ready-made A/B harness shipped inside the seed. When set, implement
    # agents are told to use it instead of writing their own: they are
    # API-bound, so the model turns spent building a harness cost far more
    # than the seconds it runs.
    bench_command: str = ""
    # Which projection groups a kernel-name fragment streams, e.g.
    # {"gemv2T": ["gate_up"]}. Declared per task because only the task knows
    # its engine's kernel names; coverage against the model's true per-step
    # traffic is reported, so an out-of-date map shows up as a low number
    # rather than as a confident wrong bandwidth.
    kernel_byte_groups: dict = field(default_factory=dict)
    # What the agents are told about where the time goes, when the grader's
    # own profile is missing or as a fixed reference beside it. Text written
    # by the task author from a real measurement (e.g. an nsys trace of
    # stock); rendered into the context of every agent role.
    measured_profile: str = ""
    # Kernel-name regex -> category, as [[category, regex], ...], first match
    # wins. Lets the measured breakdown speak in the engine's own terms
    # (moe, attention, gemm, ...) instead of a list of template names.
    kernel_categories: list = field(default_factory=list)
    # Refuse to search when the baseline evaluation carries no profile: no
    # per-scenario device time and no per-kernel rows. A run that cannot say
    # where the time goes plans blind (qwen38_flash_vllm: nine generations of
    # host-side edits against a GPU-bound engine).
    require_profile: bool = False


@dataclass
class Config:
    task: TaskConfig = field(default_factory=TaskConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    grader: GraderConfig = field(default_factory=GraderConfig)
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    cadence: CadenceConfig = field(default_factory=CadenceConfig)
    bayes: BayesConfig = field(default_factory=BayesConfig)
    infra: InfraConfig = field(default_factory=InfraConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    spec: SpecConfig = field(default_factory=SpecConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def _build(cls, data: dict, where: str):
    # get_type_hints, not field.type: `from __future__ import annotations` makes
    # the latter a string, and a string is never a dataclass.
    hints = get_type_hints(cls)
    unknown = set(data) - set(hints)
    if unknown:
        raise ValueError(f"unknown key(s) in {where}: {', '.join(sorted(unknown))}")
    kwargs = {}
    for name, value in data.items():
        ftype = hints[name]
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _build(ftype, value, f"{where}.{name}")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _apply_override(data: dict, dotted: str) -> None:
    key, _, raw = dotted.partition("=")
    if not _:
        raise ValueError(f"override must be key.path=value, got {dotted!r}")
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot descend into {key!r}: {part} is not a mapping")
    node[parts[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> tuple[Config, Path]:
    """Load a task file. Returns the config and the directory it came from.

    That directory is the anchor for every relative path in the file (repo,
    seed, grader package, private data), so it is returned rather than
    recomputed later from a path that may have been resolved differently.
    """
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "task.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no task file at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for dotted in overrides or []:
        _apply_override(data, dotted)
    config = _build(Config, data, "task.yaml")
    if not config.grader.entrypoint:
        raise ValueError("grader.entrypoint is required (e.g. 'mypkg.grader:Grader')")
    return config, path.parent
