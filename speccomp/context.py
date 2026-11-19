"""The compiler context shown to every agent: target, facts, contract, floor.

Both the HypothesisAgent and the implement agents see the same four blocks —
what the engine is compiled *to* (TargetProfile), what it is compiled *for*
(SpecializationSpec + equivalence contract), how far the best candidate is from
the analytical floor (roofline), and which transformations are already known to
pay (recipe library). Keeping one renderer means the search and the implementer
can never be told different facts.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import dossier as dsr
from . import kernels as kern
from . import selfcheck
from . import watchdog
from .recipes import RecipeLibrary
from .roofline import attribute_gap, build_report, launch_diagnosis, render_attribution
from . import measured
from .spec import SpecializationSpec
from .target import TargetProfile


def component_breakdown(metadata: dict | None, limit: int = 8) -> str:
    per = (metadata or {}).get("per_stage_s") or {}
    if not per:
        return ""
    top = sorted(per.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return "synced span time by component (inclusive, profiled run): " + ", ".join(
        f"{k}={v * 1000:.1f}ms" for k, v in top
    )


@dataclass
class CompilerContext:
    spec: SpecializationSpec
    target: TargetProfile
    recipes: RecipeLibrary | None = None
    use_recipes: bool = True
    # Limits the self-check found in this run's own measurements. Rendered
    # beside the numbers they qualify, so a caveat cannot be read separately
    # from the figure it applies to.
    selfcheck_note: str = ""
    # What the UNMODIFIED engine measured itself at this run. It should be
    # 1.0; it is not, and the gap is this run's noise floor. Rendered because
    # every speedup below is divided by that same baseline, so a reader
    # without this number cannot tell a 1.01 candidate from no change at all.
    noise_floor: float | None = None
    # Within-run repeat spread (the grader's own MAD across repetitions),
    # kept separate from the floor above: they have different causes and only
    # one of them can be reduced by repeating more.
    repeat_noise: dict | None = None
    # How often the attribution's named cause turned out to be what moved.
    # Shown with the terms, because a term's name is only as good as its
    # record of predicting what an intervention does.
    track_record: str = ""
    # What the device can do, researched rather than measured. Rendered after
    # the measurements and explicitly labelled, so a documented mechanism is
    # never read as an observation of this machine.
    device_dossier: "dsr.Dossier | None" = None

    def render_noise(self) -> str:
        """The floor a candidate has to clear before it has shown anything.

        The unmodified engine is graded exactly like a candidate, so its score
        is a direct measurement of what this harness returns for "no change".
        Three h3_video runs returned 0.9837, 1.0020 and 1.0072 for the same
        stock code: a 2.4% spread, while the grader's own repeat MAD inside a
        run was 0.2-1%. The gap between those two numbers is the point --
        reference and candidate cannot be co-resident on this device, so each
        runs as one whole block with a model load between them, and nothing
        cancels the between-block difference. Repeating more inside a block
        cannot shrink it; only more block pairs can.
        """
        off = abs((self.noise_floor or 1.0) - 1.0)
        lines = [f"unmodified engine measured itself at {self.noise_floor:.4f}x "
                 f"-- so this harness's answer for 'no change' is off 1.0 by {off * 100:.1f}%"]
        rep = self.repeat_noise or {}
        vals = [float(v) for v in rep.values() if isinstance(v, (int, float))]
        if vals:
            lines.append(f"within-run repeat spread (grader MAD): "
                         f"{min(vals) * 100:.1f}-{max(vals) * 100:.1f}% per scenario")
        # The threshold is the LARGER of the two, not the offset alone. A run
        # whose baseline happens to land near 1.0 would otherwise publish a
        # threshold below its own repeat spread -- one sample dressed up as an
        # uncertainty, which is the error this block exists to prevent.
        floor = max(off, max(vals) if vals else 0.0)
        lines.append(f"so: treat anything under {1 + floor:.3f}x as unproven, and note this is a "
                     "LOWER bound -- a single run cannot measure its own run-to-run spread "
                     "(across three h3_video runs the same untouched engine spanned 2.4%)")
        return "\n".join("  " + x for x in lines)

    @property
    def target_key(self) -> str:
        """Identity a recipe is 'proven on'.

        The engine belongs in the key: two tasks can share a model and a device
        and still be different programs, and a recipe found while specialising
        one engine must not be presented as proven on the other. So does the
        tier: a transformation that paid off where the output was allowed to
        change is not evidence about a run where it is not.

        The device comes from ``TargetProfile.device_key`` rather than
        ``device``, because on a host with no accelerator the probe reports
        the literal "cpu" — the same string on every machine there is — and a
        recipe measured on another CPU then rendered as proven on this target.
        """
        model = self.spec.static_facts.get("model", self.spec.model.architecture)
        engine = self.spec.static_facts.get("engine", "engine")
        return (f"{model} @ {self.target.device_key} / {engine} "
                f"/ t{self.spec.contract.tier.rank}")

    def render(self, best_metadata: dict | None = None, subject: str = "THE BEST CANDIDATE") -> str:
        """``subject`` names whose metadata this is. It is the best candidate
        unless the run has stepped back, and then it is the parent the brood
        is built on -- the numbers a plan for that tree has to work from."""
        report = build_report(self.spec, self.target, best_metadata)
        # The heading promised a floor "from the measured target" and then
        # printed nothing when there was no measurement, which reads as a
        # rendering bug rather than as the fact it is. Say which of the two
        # the reader is looking at.
        roofline_head = ("ROOFLINE (analytical floor from the measured target; "
                         "fraction = floor / time)" if report.floors else
                         "ROOFLINE (unavailable on this run)")
        parts = [
            "COMPILATION TARGET (measured on this machine)\n" + self.target.render(),
            *( ["MEASUREMENT NOISE ON THIS RUN (read every speedup against this)\n"
                + self.render_noise()] if self.noise_floor is not None else []),
            "STATIC FACTS AND CONTRACT (what the engine is specialised for)\n" + self.spec.render(),
            roofline_head + "\n" + report.render(),
        ]
        attribution = render_attribution(attribute_gap(self.spec, self.target, best_metadata))
        diag = launch_diagnosis(self.target, best_metadata)
        comp = component_breakdown(best_metadata)
        if attribution or diag or comp:
            parts.append(
                f"WHERE {subject} SPENDS ITS TIME (attack the largest term first)\n"
                + "\n".join(x for x in (attribution, diag, comp) if x)
            )
        # Always rendered, with or without a probe or a floor: what the grader
        # measured (or, explicitly, that it measured nothing), plus the task
        # author's declared profile. The block above needs a probed device and
        # a dense-model floor; without them it is silent, and silence is how a
        # planner ends up guessing where the time goes.
        parts.append(measured.render(best_metadata, self.spec, subject))
        # The "kernel inefficiency" term above is a residual; this splits it
        # into named kernels, a count-driven fusion target, and per-family
        # achieved bandwidth, which is what a candidate can actually aim at.
        bd = kern.build(best_metadata)
        detail = kern.render(bd, layers=self.spec.model.num_layers or None,
                             small_us=selfcheck.small_kernel_threshold(self.target))
        bw = kern.bandwidth_table(
            bd, self.kernel_bytes(), self.target.decode_bw_gbps,
            total_bytes=self.spec.model.weights_read_per_step() * self.spec.dtype_bytes,
            sm_count=self.target.sm_count,
        )
        # The self-check's caveats and the attribution's hit rate qualify every
        # number above, not only the kernel table. They used to be appended to
        # that table alone, so a task whose grader reports no kernels --
        # h3_video, qwen_image -- never showed either, while the driver's
        # comment promised the agents were shown the self-check's findings.
        limits = ""
        if self.selfcheck_note:
            limits += ("\nLIMITS OF THE NUMBERS ABOVE (this run's own attribution self-check)\n"
                       + self.selfcheck_note)
        if self.track_record:
            limits += "\n" + self.track_record
        if detail:
            block = "INSIDE THE DEVICE TIME (the kernel-inefficiency term, broken out)\n" + \
                    "\n".join(x for x in (detail, bw) if x)
            parts.append(block + limits)
        elif limits:
            parts.append(limits.lstrip("\n"))
        rig = watchdog.from_metadata(best_metadata)
        if rig is not None:
            block = rig.render()
            if block:
                parts.append(block)
        if self.device_dossier is not None:
            block = self.device_dossier.render()
            if block:
                parts.append(block)
        if self.use_recipes and self.recipes is not None:
            parts.append(
                "SPECIALISATION RECIPES (learned transformations; a transferred recipe is a lead, not a fact)\n"
                + self.recipes.render(self.spec.fingerprint(), self.target_key)
            )
        return "\n\n".join(parts) + "\n\n"

    def kernel_bytes(self) -> dict[str, float]:
        """Bytes per step for each kernel family the TASK declared a map for.

        The map is a task declaration rather than a literal here: kernel names
        belong to the engine under optimisation, and a candidate renames one as
        soon as it replaces it. An unmapped family is simply absent — the
        coverage line then says how much of the traffic went unexplained,
        instead of a confident bandwidth computed from a stale guess.
        """
        groups = getattr(self.spec, "kernel_byte_groups", None) or {}
        sizes = selfcheck.projection_bytes(self.spec)
        return {frag: sum(sizes.get(n, 0.0) for n in names)
                for frag, names in groups.items()
                if sum(sizes.get(n, 0.0) for n in names) > 0}

    def hypothesis_rules(self) -> str:
        return (
            "COMPILER RULES FOR HYPOTHESES\n"
            "- Every hypothesis is a specialisation: put the static facts it exploits in `preconditions` "
            "(use the fact names above, e.g. {\"batch_sizes\": \"[1, 8]\", \"sampling\": \"greedy\"}). "
            "A precondition that contradicts a declared fact is rejected by the applicability gate. To specialise "
            "for a subset (e.g. a batch-1-only fast path), use a new key such as `fast_path_batch: 1` and say "
            "in `invariants` how other shapes fall back.\n"
            "- Put the guard in `invariants`: which condition is checked at runtime and which general path "
            "runs when it fails. Off-spec requests are graded.\n"
            f"- The contract is stated in full above. In short: {self.spec.contract.short_gate()}. "
            "Name in `risks` anything that perturbs a float — the two failure modes are a perturbation "
            "large enough to cross the gate, and a kernel that does not reproduce run to run — and say "
            "in `invariants` what fixes the combine order.\n"
            "- A win that exists only at the declared shape is reported as `rigidity` above. It is "
            "legal, and it is not the same achievement as making the engine faster: say in `risks` "
            "which conditions your fast path requires that the declared facts do not already "
            "guarantee, and what runs when they do not hold.\n"
            "- Aim at the gap to the roofline floor, largest first. Use layer `graph` for "
            # Only a measured CUDA device is told about CUDA graphs. An
            # unprobed profile used to reach this branch by defaulting to
            # "cuda", and named a mechanism the machine may not have.
            + ("CUDA-graph / compilation work.\n\n"
               if getattr(self.target, "kind", "unknown") == "cuda"
               else "compilation and whole-step capture work.\n\n")
        )
