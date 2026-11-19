#!/usr/bin/env python3
"""What each agent role is shown about where the time goes -- printed, not assumed.

    python3 tools/agent_views.py --task examples/qwen38_flash_vllm/task.yaml \
        [--metadata RUN/shared/attempts/<sha>.json | --run RUN] [--role hypothesis|implement|judge|brood|all]
    python3 tools/agent_views.py --survey            # every example: does its grader report a profile?

The texts are built by the same calls the driver makes: ``CompilerContext.render``
(hypothesis agent, every implement agent via ``ex.context_text``, and the judge
via ``judge.context_text``) and ``measured.render`` (the brood planner). Without
``--metadata`` the subject is an evaluation that reported nothing, which is
exactly what an agent would see before the baseline is graded.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speccomp import measured  # noqa: E402
from speccomp.context import CompilerContext  # noqa: E402
from speccomp.driver import load_config, mirror_contract  # noqa: E402
from speccomp.spec import SpecializationSpec  # noqa: E402
from speccomp.target import TargetProfile  # noqa: E402

# Keys a grader writes when it reports where the time goes (speccomp.measured).
PROFILE_KEYS = ("profile_by_scenario", "two_point", '"profile"')


def _metadata(path: str | None, run: str | None = None) -> dict | None:
    if run:
        # The baseline, found the way the driver finds it (generation -1).
        from bayes.plans import PlanStore
        base = next((p for p in PlanStore(Path(run) / "shared" / "bayes_plans").all()
                     if p.generation == -1 and p.metadata), None)
        if base is None:
            raise SystemExit(f"no graded baseline in {run} yet")
        return base.metadata
    if not path:
        return None
    raw = json.loads(Path(path).read_text())
    return raw.get("metadata", raw)


def views(task: Path, meta: dict | None) -> dict[str, str]:
    cfg, _ = load_config(task, [])
    mirror_contract(cfg)
    spec = SpecializationSpec.from_config(cfg)
    ctx = CompilerContext(spec=spec, target=TargetProfile(), recipes=None)
    text = ctx.render(meta, "THE BEST CANDIDATE")
    return {
        "hypothesis": text + ctx.hypothesis_rules(),
        "implement": text,
        "judge": "WHAT HAS BEEN MEASURED\n" + text,
        "brood": measured.render(meta, spec, "THE BEST CANDIDATE"),
    }


def verdict(text: str) -> str:
    live = "MEASURED TIME BREAKDOWN of" in text and ": NONE." not in text
    declared = "MEASURED PROFILE DECLARED BY THE TASK AUTHOR" in text
    kernels = "INSIDE THE DEVICE TIME" in text or "by kernel category" in text
    return (f"live breakdown {'YES' if live else 'no'}, per-kernel {'YES' if kernels else 'no'}, "
            f"author-declared profile {'YES' if declared else 'no'}")


def survey() -> int:
    print(f"{'example':28s} {'grader reports a profile':26s} {'declared':9s} {'categories':10s} "
          "require")
    for task in sorted(ROOT.glob("examples/*/task.yaml")):
        name = task.parent.name
        grader_src = " ".join(p.read_text(errors="replace")
                              for p in (task.parent / "grader").rglob("*.py")) \
            if (task.parent / "grader").is_dir() else ""
        hits = [k.strip('"') for k in PROFILE_KEYS if re.search(re.escape(k), grader_src)]
        try:
            cfg, _ = load_config(task, [])
            sp = cfg.spec
            declared = "yes" if sp.measured_profile.strip() else "-"
            cats = str(len(sp.kernel_categories)) if sp.kernel_categories else "-"
            req = "yes" if sp.require_profile else "-"
        except Exception as exc:                     # noqa: BLE001 -- a survey, not a gate
            declared = cats = req = f"(config: {type(exc).__name__})"
        print(f"{name:28s} {(', '.join(hits) or 'NO'):26s} {declared:9s} {cats:10s} {req}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", type=Path)
    ap.add_argument("--metadata", help="an attempt JSON (or its metadata dict)")
    ap.add_argument("--run", help="a run dir: show its graded baseline")
    ap.add_argument("--role", default="all", choices=["all", "hypothesis", "implement", "judge", "brood"])
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--summary", action="store_true", help="one verdict line per role, no texts")
    a = ap.parse_args()
    if a.survey:
        return survey()
    if not a.task:
        ap.error("--task is required (or --survey)")
    v = views(a.task, _metadata(a.metadata, a.run))
    for role, text in v.items():
        if a.role not in ("all", role):
            continue
        print(f"===== {role}: {verdict(text)}")
        if not a.summary:
            # The measured part is what this tool is for; the rest of the
            # context is long and unchanged by it.
            start = text.find("MEASURED TIME BREAKDOWN")
            end = text.find("LIMITS OF THE NUMBERS ABOVE", start)
            print(text[start:end if end > 0 else None].rstrip() if start >= 0 else text)
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
