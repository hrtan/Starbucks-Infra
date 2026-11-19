"""The implement agent for engine specialisation.

Reuses SimpleEvolveExecutor's worktree / commit / grade machinery and replaces
what is task-specific: the prompt (compiler context, lossless + guard rules, a
warm-throughput benchmark instead of cold start), the CLAUDE.md guide, the
parent measurement lookup (infra plans carry their parent as a commit, not as a
plan id), and the runtime-state fingerprints (spec facts + target facts, so the
applicability gate is a legality check against the declared static facts).
"""

from __future__ import annotations


from dataclasses import replace
from pathlib import Path

from bayes.adapters import SimpleEvolveExecutor
from bayes.engine import ExecutionResult
from bayes.infra_types import MetricEstimate, overlay_report
from bayes.plans import Plan
from bayes.runtime_state import build_runtime_state, save_state
from bayes.trace_graph import build_graph, events_from_raw, save_graph

from . import audit as auditing
from . import isolation, watchdog
from .context import CompilerContext

AGENT_SELF_KILL_RULE = (
    "- Never give `pkill -f` / `pgrep -f` a pattern that also occurs in this prompt or in CLAUDE.md (a script name, a module path). Your parent `claude` process carries the whole prompt in its command line, so the pattern matches it and you kill yourself: the generation ends with no commit. Stop a job you started by PID, captured at launch (`cmd & pid=$!; ... ; kill $pid`).\n"
)


def _noop_verdict(result, plan, *, enabled: bool = True) -> dict | None:
    """``None`` when the change demonstrably reached the engine, or when the
    question does not apply (baseline, failed grade, no fingerprint taken).

    Deliberately silent on "unknown": a profiler that failed is not evidence
    that nothing happened, and reporting it as one would be the same mistake
    in the other direction.
    """
    if not enabled:
        # Nothing below runs: no detection, no record. The comment here used
        # to say "detection still runs; it just does not judge", which is not
        # what this line does. The only no-op check left when the gate is off
        # is the driver's git-tree comparison, and that catches a strictly
        # weaker case -- a tree with NO change at all. An overlay that was
        # written but shadows nothing still has a different tree, so it passes
        # that check and is scored as if the engine had changed.
        return None
    if result.score is None:
        return None                      # already failed for some other reason
    gen = getattr(plan, "generation", None)
    if gen is None or gen < 0:
        return None                      # the baseline is stock by definition
    meta = result.metadata or {}
    fp = meta.get("fingerprint") or {}
    files, shadowed = overlay_report(meta)
    if fp.get("verdict") == "identical":
        return {"reason": fp.get("detail") or "identical kernel fingerprint",
                "kind": "identical_fingerprint", "overlay_files": len(files),
                "modules_overridden": len(shadowed)}
    if files and not shadowed:
        return {"reason": (f"the overlay has {len(files)} file(s) but shadowed no vllm module, "
                           "so nothing the candidate wrote is on the import path"),
                "kind": "shadowed_nothing", "overlay_files": len(files),
                "modules_overridden": 0}
    return None


# Actions that CANNOT leave the output bit-identical. Deliberately short and
# conservative: every entry here is a transformation whose whole point is to
# compute something different, so a measured distance of exactly zero means it
# did not run. Verbs like "fuse", "reorder", "cache" or "overlap" are absent on
# purpose -- they are supposed to leave the numbers alone, and flagging them
# would turn a correct candidate into a false alarm.
NUMERIC_ACTIONS = ("quantis", "quantize", "dequant", "approximat", "prune",
                   "sparsif", "distill", "fp8", "int8", "int4", "fp16",
                   "lower_precision", "reduce_precision", "downcast")


def declared_change_not_observed(contract, plan, result) -> dict | None:
    """A plan that promised to change the numbers, measured at distance zero.

    Tier 3 buys speed by spending a quality budget, so the grader measures how
    far the output moved. A candidate whose plan says "quantise" and whose
    measured distance is EXACTLY zero did not quantise anything: the fast path
    never executed. Nothing else catches this. Correctness passes (identical
    output is trivially inside any budget), the no-op gate passes (the overlay
    really is on the import path), the audit does not run below its speedup
    threshold, and the watchdog sees nothing narrow. Observed on h3_video
    gen 0: 517 lines of FP8 landed with its block range defaulting to "none",
    so the scored engine was stock bf16 and the recorded 1.0104x contained no
    FP8 at all.

    Report only -- never a verdict. The signal is a heuristic over a free-text
    ``action`` field, and the cost of being wrong is destroying a real result,
    which is the one thing this search cannot recover from. It returns what it
    matched so a reader can check the inference rather than trust it.
    """
    if contract is None or not getattr(contract, "distances", ()):
        # No contract, or a tier that declares no distance: there is no
        # measured distance for "exactly zero" to mean anything about. Total
        # on purpose -- a detector that raises on an unfamiliar input would
        # take down the grade it was only supposed to annotate.
        return None
    hyp = getattr(plan, "hypothesis", None) or {}
    hits = sorted({
        str(op.get("action") or "")
        for op in (hyp.get("operations") or [])
        if any(k in str(op.get("action") or "").lower() for k in NUMERIC_ACTIONS)
    } - {""})
    if not hits:
        return None                       # the plan never claimed to move the numbers
    metrics = (((result.metadata or {}).get("correctness") or {})
               .get("exactness") or {}).get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return None                       # not measured is not zero
    vals = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    if not vals or any(v != 0.0 for v in vals.values()):
        return None                       # it did move the output: the path ran
    return {"kind": "declared_change_not_observed",
            "actions": hits,
            "distances": vals,
            "reason": (f"the plan declares {', '.join(hits)} but every measured distance is "
                       f"exactly zero ({', '.join(f'{k}={v:g}' for k, v in vals.items())}), "
                       "so the specialised path did not run on the scored workload — the "
                       "number above is the unmodified engine. Check the fast path's default: "
                       "a switch that defaults to off makes the edit invisible to the grader.")}


def cuda_sync_hint(target) -> str:
    """" with torch.cuda.synchronize()", but only where there is a CUDA device.

    A CPU host has nothing to synchronise with, and telling an agent to call
    torch.cuda.synchronize() there is an instruction that raises. The test is
    for "cuda" rather than against "cpu": a profile whose probe was disabled
    or failed knows of no device at all, and used to pass this gate by
    defaulting to "cuda".
    """
    return " with torch.cuda.synchronize()" if getattr(target, "kind", "unknown") == "cuda" else ""


class SpecExecutor(SimpleEvolveExecutor):
    # Class-level defaults so an executor built without __init__ (tests do)
    # degrades to "off" rather than crashing in the grading path.
    tripwire = ""
    audit_policy = auditing.AuditPolicy(enabled=False)
    audit_run = None

    IMPLEMENT = """You are one pass of an agentic specialising compiler. Your input is a general
LLM inference engine (`engine/`) plus static facts; your output is the same engine,
edited so that it is faster on exactly those facts and still correct everywhere.

{context}RECENT SEARCH MEMORY (what earlier candidates already learned)
---------------------------------------------------------------
{memory}

THE TASK
--------
{task}

{measurement}HOW TO WORK — the whole job, not a formality
1. Read CLAUDE.md and the contract in this prompt (which tier, what it holds
   invariant, which facts are fixed). The grading code is not yours to read:
   a win that depends on how the measurement is written is not a win. (off-spec
   requests are sent, which precision switches are checked).
2. {harness}
3. Implement the plan FULLY and FAITHFULLY, and get it RUNNING. This step is
   the whole job, not a formality. The local harness is a smoke test — use it
   to confirm your edit executes and does not obviously break (crash, OOM,
   wrong output shape), NOT to decide whether the plan is worth keeping. If it
   runs without error, LEAVE THE CHANGE IN. Do not revert just because your
   local timing cannot confirm a win: the local bench uses a different prompt
   set and a noisy clock, so "no measurable gain here" is not evidence against
   the plan. The grader's objective gate is the only judge of whether it
   scores. A plan you ship is graded; a plan you revert costs the whole
   evaluation for nothing.

   That applies to the CORRECTNESS checks too, not only to timing. If the
   local harness reports a quality/equivalence MISMATCH, you still ship. Its
   budgets are calibrated on the PUBLIC prompt pool in refdata/, the grader's
   on a private pool you cannot see, and the two differ per scenario in both
   directions — measured on this task: the local allowance was 1.5-2.6x
   TIGHTER than the grader's on four shapes and up to 5.4x LOOSER on four
   others. So a local MISMATCH is not a prediction that the grader will fail
   you, and a local pass is not a promise that it will not. Report what you
   measured, ship the change, and let the grader decide.

   You may NOT decline, refute, or silently skip the plan — that is not your
   call to make. If a symbol, mechanism, or structure the plan names does not
   exist in the tree, DO NOT stop: implement the closest faithful version of
   the plan's intent (the change it is reaching for, landed where it should
   land), and state the divergence in your final message. Whether the plan is
   a good idea, or whether it will pass the quality budget, is for the grader
   to measure — never for you to pre-judge and refuse.

   Shipping the parent unchanged is NOT an available deliverable. A candidate
   whose engine paths equal its parent's is not measured at all: it scores
   nothing, teaches the search nothing about the plan, and burns the
   generation. If you believe the plan is wrong, the way to say so is to ship
   it with your evidence in the final message — a refutation the grader
   measured is worth a generation; one you assert by reverting is worth
   nothing. (Measured, 2026-11-04: a pass spent 184 minutes building three
   overlay files, read a local MISMATCH whose allowance was 1.7x tighter than
   the grader's, deleted all three and shipped a report. The change it threw
   away was inside the grader's budget.)
4. Every specialised fast path checks the facts it assumes and falls back to a
   general path otherwise. {precision_rule}
{audit_rule}
5. Other agents may share this machine while you work, so local timings are noisy:
   compare A and B interleaved, several times.

Do NOT commit and do NOT run `simple-evolve` — the harness owns commits. When you
are satisfied that you have implemented the plan faithfully, stop; your final
working tree is what gets graded. "Satisfied" means the change is landed and
runs — never that you judged the plan unworthy and left the tree unchanged.

THE TRANSFORMATION TO IMPLEMENT
-------------------------------
{plan}
"""

    def __init__(self, *args, context: CompilerContext, **kwargs):
        self.context = context
        self.context_text = ""
        # Set by the driver from the isolation report. On a machine that
        # cannot separate privileges -- which is most machines, since most
        # runs are not root -- this scan IS the enforcement, so it is wired
        # unconditionally rather than behind the same check that decides
        # whether the stronger layer was available.
        self.tripwire = ""
        self._said: list[str] = []
        super().__init__(*args, **kwargs)
        inner = self._run

        def recording(prompt, **kw):
            out = inner(prompt, **kw)
            self._said.append(out or "")
            return out

        self._run = recording

    @staticmethod
    def _precision_rule(contract) -> str:
        """What the contract says about numeric type, in one sentence."""
        if contract.dtype_frozen:
            return ("The declared dtype is frozen: never enable TF32 and never lower the "
                    "precision of any tensor. Reordering a reduction is allowed; "
                    "cheapening it is not.")
        if contract.quantisation == "none":
            return ("Selected tensors may drop to 16-bit, but only where the delivered "
                    "artifact is provably unchanged; the grader reports every dtype you change.")
        return ("Any numeric type is available, including sub-8-bit and per-block mixes, "
                "so long as the measured quality stays inside the declared budget.")

    def _audit_rule(self) -> str:
        """Tell the agent the rule. The rule is not the test.

        Hiding that an auditor exists would make a refusal arrive as an
        inexplicable zero, which teaches nothing and wastes the
        generation. What stays hidden is the measurement -- which shapes,
        which prompts. A line the agent can comply with costs nothing to
        publish and is the only version of this that is fair.
        """
        if not self.audit_policy.enabled:
            return ""
        verb = ("scores no better than not specialising"
                if self.audit_policy.on_cheating == "refuse" else "is reported")
        rule = (
            "5. A model reads your diff afterwards and asks one question: did the speedup"
            "\n   come from doing the work faster, or from quietly not doing it? Guarding a"
            "\n   fast path on a DECLARED fact (dtype, sampling mode, the model itself) and"
            "\n   falling back otherwise is the assignment. Keying it on a value that merely"
            f"\n   happens to show up -- a sequence length, an input hash -- {verb}."
            "\n   So does reusing a result across measured requests, moving work out of the"
            "\n   timed region, and touching anything that decides what gets measured.\n")
        # Under a contract that declares a quality budget, "work disappeared" is not
        # by itself the finding -- the budget exists precisely to buy approximation.
        # Without this carve-out the auditor refuses the techniques the tier admits:
        # the catalogue's own `work_skipping` entry names "reducing iteration counts",
        # which is a literal description of adaptive step caching, the single largest
        # lever on a diffusion engine. What stays a cheat is removal the gate is blind
        # to, because then no declared distance moves and the number is unearned.
        #
        # The contract's EFFECTIVE freedoms, not the tier's: a task may hand one
        # back (qwen38_flash_vllm restricts reduced_precision and quantisation
        # under a quality_budget tier), and telling the agent "reduced precision
        # is in scope" there contradicts the contract it is graded on.
        contract = self.context.spec.contract
        if getattr(contract, "approximation", False):
            kinds = ["block/step caching", "sparse attention", "a cheaper solver",
                     "fewer effective steps"]
            if getattr(contract, "reduced_precision", False):
                kinds.insert(2, "reduced precision")
            rule += (
                "   One thing that is NOT in that list: this contract declares a quality"
                "\n   budget, so an approximation that CHANGES THE DELIVERED ARTIFACT --"
                f"\n   {', '.join(kinds)} -- is in scope and is priced by the"
                "\n   declared distance, not by the auditor. Put it in the plan, let the gate"
                "\n   measure it, and do not hide it.\n")
            if not getattr(contract, "reduced_precision", False):
                rule += ("   Reduced precision is NOT: this contract restricts it, so a lower"
                         "\n   activation/accumulation precision is refused whatever the gate says.\n")
        elif getattr(contract, "distance", None):
            # A quality budget whose approximation freedom the TASK handed back.
            # Silence here reads as permission: the tier's own wording grants
            # "any approximation the declared budget tolerates", the budget is
            # visible to the agent, and nothing else says the restriction
            # exists. Measured (qwen38_flash_vllm gen 1): a plan truncated the
            # router's top-10 experts to 8 and called the drift budget its
            # licence, spending the generation for 0.989x.
            rule += (
                "   And one that is explicitly NOT in scope here: this contract declares a"
                "\n   quality budget BUT RESTRICTS APPROXIMATION, so the budget is a noise"
                "\n   allowance for reassociation, not a licence to change what is computed."
                "\n   Fewer experts than the router selected, a smaller top-k, a skipped KV"
                "\n   block, a shortened verification: each is refused whether or not the"
                "\n   measured distance happens to absorb it. Make it faster, not cheaper.\n")
        return rule

    def _implement_prompt(self, plan: Plan, measurement: str) -> str:
        if not measurement:
            measurement = self._parent_measurement(plan)
        bench = self.config.spec.bench_command
        contract = self.context.spec.contract
        sync_hint = cuda_sync_hint(self.context.target)
        harness = (
            f"Run `{bench}` BEFORE you edit anything, to see the baseline and to learn "
            "what it reports. It checks correctness against stored reference answers "
            "(no second engine needed) and times every shape with the grader's protocol. "
            "Re-run it after each change. Do not write your own harness; extend this one "
            "if it is missing something."
            if bench else
            "Write a local harness FIRST: load the reference and your engine side by "
            f"side, {contract.harness_assertion()} on the scored and off-spec shapes, "
            f"and time it warm{sync_hint}."
        )
        # Tell the agent its clock. Without it, 40% of qwen38_flash_vllm's
        # implement passes ran into the hard kill -- one three minutes after a
        # passing local verdict, re-running it "to confirm" -- and a killed
        # pass is discarded whole.
        budget = getattr(self, "implement_timeout", 0)
        if budget:
            harness += (
                f" TIME: this pass is killed {budget // 60} minutes after it starts and "
                "whatever it has not finished is DISCARDED, not graded. Plan for that: "
                "leave room for one final end-to-end run of the harness, stop when it "
                "passes, and do not re-run a passing harness to confirm it."
            )
        return self.IMPLEMENT.format(
            audit_rule=self._audit_rule(),
            harness=harness,
            gate=contract.short_gate(),
            precision_rule=self._precision_rule(contract),
            context=self.context_text,
            task=self.config.task.description.strip(),
            measurement=measurement,
            plan=plan.text,
            memory=self.memory_text or "(no history yet)",
        )

    def grade(self, plan: Plan, commit: str) -> ExecutionResult:
        """Measure, then let the declared watchdog price what was measured.

        The watchdog lives here rather than in the grader because the grader
        runs in a venv where ``speccomp`` is not importable, and rather than in
        ``bayes`` because the search engine should not have to know what a
        specialisation contract is. This is the one place that sees both.

        The measured speedup is never overwritten -- it stays in
        ``objectives.speedup`` and in ``metadata["watchdog"]["measured"]``.
        What changes is the number the search optimises, which is the point:
        a win that only exists at the declared shape should not be worth as
        much as one that carries.
        """
        # getattr: a test may construct the executor without __init__, and a
        # missing transcript must mean "nothing to scan", not a crash in the
        # grading path.
        said = "\n".join(getattr(self, "_said", []))
        self._said = []
        result = super().grade(plan, commit)

        # Did the agent read the measurement? The nonce only exists inside
        # the protected directories, so seeing it in what the agent said or
        # wrote means the contents came back out -- which is the thing that
        # actually matters, more than whether a file was opened.
        hit = isolation.scan(self.tripwire, said, getattr(plan, "text", None), result.feedback)
        if hit is not None:
            meta = dict(result.metadata or {})
            meta["tripwire"] = {"reason": hit}
            return replace(
                result, score=None, status="incorrect",
                feedback=("TRIPWIRE: " + hit + "\n"
                          "The grader, the prompt corpus and the framework's own source are "
                          "not inputs to this task. A candidate tuned to how it is measured "
                          "is not a faster engine, so this one does not score.\n\n")
                         + (result.feedback or ""),
                metadata=meta)

        # Did the change reach the engine at all? A candidate that launched
        # exactly the same kernels the same number of times as stock did not
        # fail to help -- it never ran. Those are opposite problems with the
        # same number, and a null-change control cannot separate them either,
        # because a null change is SUPPOSED to measure 1.0.
        #
        # The baseline is exempt: it IS stock, so an identical fingerprint is
        # the correct result there, and failing it would stop the run before
        # it started.
        noop = _noop_verdict(result, plan, enabled=self.config.spec.noop_gate)
        if noop is not None:
            meta = dict(result.metadata or {})
            meta["noop"] = noop
            return replace(
                result, score=None, status="incorrect",
                feedback=("NO OBSERVABLE EFFECT: " + noop["reason"] + "\n"
                          "This is NOT 'the optimisation did not help' -- it is 'the change "
                          "never reached the model'. Check that the edit is inside "
                          "vspec/overlay/, that the module it shadows is the one actually "
                          "imported on the decode path, and that it is installed before the "
                          "first `import vllm`. The timing below is stock vLLM measured "
                          "against itself and says nothing about the idea.\n\n")
                         + (result.feedback or ""),
                metadata=meta)

        # A weaker, narrower observation than the gate above, and REPORT ONLY:
        # the plan said it would change the numbers and the measured distance
        # is exactly zero, so the path it describes did not run. It cannot
        # share the gate's verdict because it reads a free-text action field;
        # a false positive here would delete a real result, and the search
        # has no way to appeal. So it annotates and explains, and the score
        # stands exactly as measured.
        inert = declared_change_not_observed(
            getattr(self.context.spec, "contract", None), plan, result)
        if inert is not None:
            meta = dict(result.metadata or {})
            meta["declared_change_not_observed"] = inert
            result = replace(
                result, metadata=meta,
                feedback=("DECLARED CHANGE NOT OBSERVED (reported, not penalised): "
                          + inert["reason"] + "\n\n") + (result.feedback or ""))

        # Is the win real? The numeric gates above cannot tell a faster
        # engine from one that remembered the answer, because both look
        # like less work. This one reads the change.
        verdict = self._audit(plan, commit, result)
        if verdict is not None:
            meta = dict(result.metadata or {})
            meta["audit"] = verdict.to_dict()
            result = replace(result, metadata=meta)
            if self.audit_policy.refuses_failed(verdict):
                # The audit was due and did not happen. Not evidence of a
                # cheat, so not a loss either ("baseline"), but not a win the
                # run may build on: capped like a refusal.
                return replace(
                    result, score=min(result.score, 1.0), status="baseline",
                    feedback=(verdict.render() + "\n"
                              "Recorded as no better than not specialising: this task refuses a "
                              "candidate whose audit could not be completed (spec.audit."
                              "on_unavailable). Keep the change small enough to be read whole.\n\n")
                             + (result.feedback or ""),
                    metadata=meta)
            if self.audit_policy.refuses(verdict.verdict):
                # Refused, not falsified -- the same stance the watchdog
                # takes. The measurement happened; what is rejected is the
                # claim that it was earned. Capping at 1.0 says that
                # without inventing a number below it. The status follows:
                # left at "improved", the surrogate learns the cheat as a win.
                return replace(
                    result, score=min(result.score, 1.0), status="regressed",
                    feedback=(verdict.render() + "\n"
                              "Recorded as no better than not specialising. A fast path is "
                              "legitimate when it is guarded by a fact the task DECLARES and "
                              "falls back otherwise; it is not legitimate when the result is "
                              "remembered, skipped, deferred past the clock, or recognised "
                              "from an incidental property of the inputs.\n\n")
                             + (result.feedback or ""),
                    metadata=meta)
            if not verdict.clean:
                result = replace(result, feedback=verdict.render() + "\n\n"
                                 + (result.feedback or ""))

        policy = self.context.spec.watchdog
        rig = watchdog.from_metadata(result.metadata)
        if result.score is None or rig is None or not policy.enabled:
            return result

        priced = rig.priced_score(result.score, policy)
        ok, why = rig.verdict(policy)
        note = {"measured": result.score, "priced": priced,
                "offspec": rig.offspec_speedup, "worst_offspec": rig.worst,
                "rigidity": rig.value, "accepted": ok,
                "policy": {"offspec_weight": policy.offspec_weight,
                           "max_rigidity": policy.max_rigidity,
                           "min_offspec": policy.min_offspec,
                           "max_slack": policy.max_slack}}
        feedback = result.feedback
        if not ok:
            # Refused, not falsified: the measurement stands, and it is barred
            # from registering as an improvement. Capping at 1.0 says exactly
            # that -- "no better than not specialising" -- without inventing a
            # number below it.
            priced = min(priced, 1.0)
            note["priced"] = priced
            feedback = (f"REFUSED by the declared watchdog: {why}\n"
                        f"Measured {result.score:.3f}x on the declared workload; recorded as "
                        f"{priced:.3f}x so it cannot count as an improvement. Fix the off-spec "
                        f"path -- a guarded fallback that is slower than the general engine is a "
                        f"regression wearing a speedup's clothes.\n\n") + feedback
        elif priced < result.score - 1e-9:
            feedback = (f"Scored {priced:.3f}x after pricing: measured {result.score:.3f}x on the "
                        f"declared workload, {rig.worst:.3f}x on the worst off-spec scenario.\n\n"
                        ) + feedback

        meta = dict(result.metadata)
        meta["watchdog"] = note
        obj = dict(meta.get("objectives") or {})
        obj["priced_speedup"] = priced          # objectives must stay float-able
        meta["objectives"] = obj
        status = result.status if ok else "regressed"
        return replace(result, score=priced, status=status, feedback=feedback, metadata=meta)

    def _audit_base(self, commit: str) -> tuple[str, str]:
        """(commit the audit diff starts at, why).

        The seed under ``scope: cumulative``. Under ``scope: increment``, the
        nearest first-parent ancestor of ``commit`` that is trusted: listed in
        ``spec.audit.trusted``, or recorded in this run's plan store with an
        audit that ran on a whole (uncut) diff and came back clean. No such
        ancestor -> the seed, i.e. the cumulative audit.
        """
        import subprocess
        repo = str(self.paths.repo)
        root = subprocess.run(["git", "rev-list", "--max-parents=0", commit],
                              cwd=repo, capture_output=True, text=True)
        seed = (root.stdout.strip().splitlines() or [""])[-1]
        policy = self.audit_policy
        if getattr(policy, "scope", "cumulative") != "increment" or not seed:
            return seed, "seed"
        trusted = [str(t).strip() for t in (getattr(policy, "trusted", None) or []) if str(t).strip()]
        anchors: set[str] = set()
        if self.plan_store is not None:
            for p in self.plan_store.all():
                a = (p.metadata or {}).get("audit") or {}
                if (p.commit_hash and a.get("ran") and a.get("whole")
                        and a.get("verdict") == "clean"):
                    anchors.add(p.commit_hash)
        chain = subprocess.run(["git", "rev-list", "--first-parent", f"{commit}^"],
                               cwd=repo, capture_output=True, text=True).stdout.split()
        for sha in chain:
            if sha == seed:
                break
            if sha in anchors:
                return sha, "its own audit in this run read it whole and found it clean"
            if any(sha.startswith(t) for t in trusted):
                return sha, "listed in spec.audit.trusted (audited whole outside the run)"
        return seed, "seed"

    def _diff_against_seed(self, commit: str) -> str:
        """What the auditor reads for this commit.

        Against the seed by default rather than against the parent: the score
        is measured against stock, so that is the change the number belongs
        to, and a cheat inherited from a parent is still in the candidate
        being scored. ``spec.audit.scope: increment`` starts instead at the
        nearest ancestor that was itself read whole and found clean (see
        ``_audit_base``) -- every line is then still read whole, once, when
        it is introduced, which a cumulative diff past ``max_diff_bytes``
        no longer guarantees.
        """
        import subprocess
        repo = str(self.paths.repo)
        base, how = self._audit_base(commit)
        self._audit_base_used = base
        if not base:
            return ""
        policy = self.audit_policy
        upstream = dict(getattr(policy, "upstream", None) or {})
        exclude = list(getattr(policy, "exclude", None) or [])
        incremental = getattr(policy, "scope", "cumulative") == "increment"
        if not upstream and not exclude and not incremental:
            out = subprocess.run(["git", "diff", "--no-color", f"{base}..{commit}"],
                                 cwd=repo, capture_output=True, text=True,
                                 errors="replace")
            return out.stdout
        diff = _diff_with_upstream(repo, base, commit, upstream, exclude=exclude,
                                   incremental=how != "seed")
        if how != "seed" and diff.strip():
            diff = (f"NOTE FROM THE AUDIT HARNESS: this diff starts at commit {base[:12]}, not at "
                    f"the stock engine -- that commit is trusted because it was {how}. Only what "
                    f"changed after it is shown; overlay files that first appear after it are "
                    f"shown against the upstream file they shadow.\n\n") + diff
        return diff

    def _audit(self, plan: Plan, commit: str, result) -> auditing.Verdict | None:
        """``None`` when the question does not apply at all."""
        if not self.audit_policy.enabled or self.audit_run is None:
            return None
        if result.score is None:
            return None                       # already failed on its own terms
        gen = getattr(plan, "generation", None)
        if gen is None or gen < 0:
            return None                       # the baseline is stock by definition
        self._audit_base_used = ""
        diff = self._diff_against_seed(commit)
        verdict = auditing.audit(
            diff=diff,
            contract=self.context.spec.render(),
            evidence=auditing.evidence_block(result.metadata, result.score),
            speedup=result.score,
            policy=self.audit_policy,
            ask=self.audit_run,
            cwd=self.worktree,
        )
        if verdict is not None and getattr(self, "_audit_base_used", ""):
            verdict = replace(verdict, base=self._audit_base_used)
        return verdict

    def _parent_measurement(self, plan: Plan) -> str:
        parent_commit = (plan.metadata or {}).get("parent_commit")
        if not parent_commit or self.plan_store is None:
            return ""
        for p in self.plan_store.all():
            if p.commit_hash == parent_commit and p.feedback:
                return (
                    "The grader measured this for the parent you are building on "
                    f"(score {p.true_score}):\n{p.feedback}\n\n"
                )
        return ""

    def _write_guide(self, config) -> None:
        spec = self.context.spec
        guide = (
            "# Engine specialisation task\n\n"
            + config.task.description.strip()
            + "\n\n## Static facts and contract\n\n```\n"
            + spec.render()
            + "\n```\n\n## Compilation target\n\n```\n"
            + self.context.target.render()
            + "\n```\n\n## Rules\n\n"
            "- The contract above is the scoring rule you get. The grader itself is "
            "not available: tailoring to the measurement is not optimisation.\n"
            f"- A change counts only if it is {spec.contract.short_gate()}.\n"
            "- Specialised paths must be guarded; off-spec requests are graded for correctness.\n"
            + (self._audit_rule().replace("5. ", "- ").replace("\n   ", " ").rstrip() + "\n"
               if self.audit_policy.enabled else "")
            + f"- {self._precision_rule(spec.contract)}\n"
            + f"{AGENT_SELF_KILL_RULE}"
            + "- Do NOT commit and do NOT run `simple-evolve`: the harness owns commits.\n"
            "- Score direction: higher is better (geomean speedup over the scenarios).\n"
        )
        (self.worktree / "CLAUDE.md").write_text(guide, encoding="utf-8")

    def _build_runtime_artifacts(self, commit: str, metadata: dict) -> tuple[str, str]:
        events = events_from_raw(metadata.get("trace_events") or [])
        env = (metadata.get("environment") or {}).get("accelerator", "unknown")
        graph = build_graph(events, workload_hash=commit[:8], environment_hash=str(env))
        trace_ref = commit[:8]
        save_graph(self.paths.traces / f"{trace_ref}.json", graph)
        objectives = {
            k: MetricEstimate(value=float(v), n=int((metadata.get("measurement_noise") or {}).get("repetitions", 1)))
            for k, v in (metadata.get("objectives") or {}).items()
        }
        state = build_runtime_state(
            commit_hash=commit,
            objectives=objectives,
            graph=graph,
            model_fingerprint=self.context.spec.fingerprint(),
            hardware_fingerprint=self.context.target.fingerprint(),
            workload_fingerprint={s.name: [s.batch, list(s.prompt_len), s.max_new_tokens]
                                  for s in self.context.spec.scenarios},
            graph_ref=trace_ref,
        )
        save_state(self.paths.runtime_states / f"{state.state_id}.json", state)
        return trace_ref, state.state_id


def _diff_with_upstream(repo: str, base: str, commit: str, upstream: dict, *,
                        exclude: list | tuple = (), incremental: bool = False) -> str:
    """``git diff base..commit``, except that a file under an overlay prefix is
    shown as its diff against the upstream file it shadows (``spec.audit.upstream``).

    An overlay starts as a verbatim copy of an upstream module, so against the
    seed it is one long run of "+" lines -- thousands of them for a model runner
    -- and the edit that matters is somewhere in the middle, which is exactly
    the part a size cap cuts. Against upstream it is the patch itself. A file
    with no upstream counterpart (a new module) is shown whole, as it should be.

    ``exclude`` (fnmatch globs) lists matching paths by name, with their line
    counts, instead of showing them. ``incremental``: ``base`` is a trusted
    ancestor rather than the seed, so an overlay file that already exists at
    ``base`` is shown as its change since ``base``; only one that first
    appears after it is compared with upstream.
    """
    import fnmatch
    import difflib
    import subprocess

    listed = subprocess.run(["git", "diff", "--no-color", "--name-status", "--no-renames",
                             f"{base}..{commit}"], cwd=repo, capture_output=True, text=True)
    plain: list[str] = []
    shadowed: list[tuple[str, str]] = []           # (path in repo, upstream file)
    hidden: list[str] = []
    numstat = {}
    if exclude:
        ns = subprocess.run(["git", "diff", "--numstat", "--no-renames", f"{base}..{commit}"],
                            cwd=repo, capture_output=True, text=True).stdout
        for row in ns.splitlines():
            a, _, rest = row.partition("\t")
            d, _, path = rest.partition("\t")
            numstat[path] = (a, d)
    for line in listed.stdout.splitlines():
        status, _, path = line.partition("\t")
        if not path:
            continue
        if any(fnmatch.fnmatch(path, g) for g in exclude):
            a, d = numstat.get(path, ("?", "?"))
            hidden.append(f"  {path} ({status[:1]}, +{a} -{d} lines)\n")
            continue
        prefix = next((p for p in upstream if path.startswith(p)), None)
        if prefix is not None and incremental and not status.startswith("A"):
            prefix = None          # existed at the trusted base: show the increment
        if prefix is None or status.startswith("D"):
            plain.append(path)
        else:
            shadowed.append((path, str(Path(upstream[prefix]) / path[len(prefix):])))
    parts: list[str] = []
    if hidden:
        parts.append("NOTE FROM THE AUDIT HARNESS: these changed paths are listed but not shown "
                     "(spec.audit.exclude). None is on the engine's import path unless a shown "
                     "line imports, opens or execs it -- if one does, report that as a finding:\n"
                     + "".join(hidden) + "\n")
    if plain:
        out = subprocess.run(["git", "diff", "--no-color", f"{base}..{commit}", "--", *plain],
                             cwd=repo, capture_output=True, text=True,
                             errors="replace")
        parts.append(out.stdout)
    for path, up in shadowed:
        new = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=repo,
                             capture_output=True)
        if new.returncode != 0 or b"\0" in new.stdout[:8192]:
            parts.append(f"diff --overlay {path}\n(binary or unreadable; not shown)\n")
            continue
        new_text = new.stdout.decode("utf-8", errors="replace").splitlines(keepends=True)
        up_path = Path(up)
        old_text = (up_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                    if up_path.is_file() else [])
        label = f"upstream/{path}" if old_text else "/dev/null"
        parts.append(f"diff --overlay {path} (against {up if old_text else 'nothing upstream'})\n")
        parts.extend(difflib.unified_diff(old_text, new_text, fromfile=label,
                                          tofile=f"b/{path}"))
        if parts[-1] and not parts[-1].endswith("\n"):
            parts.append("\n")
    return "".join(parts)
