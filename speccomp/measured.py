"""Where the time goes, as MEASURED -- rendered for every agent role.

The roofline attribution in ``roofline.attribute_gap`` needs a probed device
and a dense-model byte floor, and renders nothing without them. That left a
whole task (qwen38_flash_vllm: probe off, MoE checkpoint) with no time
breakdown in any agent's context for nine generations, while its grader
measured only end-to-end seconds -- and the planner spent those generations
on host-side edits against an engine whose GPU was busy 95-99% of the time.

This module renders what a grader measured, with no floor and no probe:

* per scenario: scored wall time, device time (union of kernel intervals, so
  concurrent streams are not double-counted), GPU idle share, decode cost per
  generated token and kernels per token;
* the host-side ceiling those idle shares imply (all host time removed);
* the reference decode step by task-declared kernel category;
* the heaviest kernels of each prefill-dominated scenario;
* and, when the task author declared one, the fixed ``spec.measured_profile``.

When nothing was measured it says so, in those words, so an agent does not
invent a breakdown to fill the silence.

Grader contract (``metadata["diagnostics"]["profile"]``, all optional)::

    {"tool": "torch.profiler",
     "reference": "chat_1k",                    # whose per_kernel rows these are
     "scenarios": {name: {"wall_s", "device_s",
                          # None when the grader could not measure one; it is
                          # never re-derived from device/wall here.
                          "idle_frac",
                          "decode_us_per_token", "kernels_per_token",
                          "prefill_heavy": bool, "prefill_device_us",
                          "prefill_top": [{"name", "us", "calls"}]}},
     "per_kernel": [{"name", "us_per_step", "calls_per_step", "us_per_call"}],
     "error": "..."}

Graders that predate it (``profile_by_scenario`` + ``diagnostics.two_point``)
are read too: a scenario's device time is then ``fixed_device_s +
max_new_tokens * device_s`` against the scored ``scenarios[name].cand_s``.
"""

from __future__ import annotations

import math
import re


def _scenario_rows(meta: dict, spec) -> dict[str, dict]:
    prof = ((meta.get("diagnostics") or {}).get("profile") or {})
    rows = {k: dict(v) for k, v in (prof.get("scenarios") or {}).items() if isinstance(v, dict)}
    if rows:
        return rows
    # Older graders: per-step device slope and its intercept per scenario.
    legacy = meta.get("profile_by_scenario") or {}
    scored = meta.get("scenarios") or {}
    for s in getattr(spec, "scenarios", []) or []:
        ps, sc = legacy.get(s.name) or {}, scored.get(s.name) or {}
        step = float(ps.get("device_s") or 0.0)
        wall = float(sc.get("cand_s") or 0.0)
        if step <= 0 or wall <= 0:
            continue
        device = min(wall, float(ps.get("fixed_device_s") or 0.0) + s.max_new_tokens * step)
        rows[s.name] = {"wall_s": wall, "device_s": device,
                        "idle_frac": max(0.0, 1.0 - device / wall),
                        "decode_us_per_token": step * 1e6,
                        "kernels_per_token": ps.get("launches")}
    return rows


def _per_kernel(meta: dict) -> list[dict]:
    diag = meta.get("diagnostics") or {}
    rows = (diag.get("profile") or {}).get("per_kernel") or (diag.get("two_point") or {}).get("per_kernel")
    return [r for r in (rows or []) if float(r.get("us_per_step") or 0) > 0]


def categorise(rows: list[dict], categories: list) -> dict[str, float]:
    """us per step by category; first matching regex wins, the rest is "other"."""
    compiled = []
    for item in categories or []:
        try:
            name, rx = item[0], item[1]
            compiled.append((str(name), re.compile(str(rx), re.I)))
        except (IndexError, TypeError, re.error):
            continue
    out: dict[str, float] = {}
    for r in rows:
        name = str(r.get("name", ""))
        cat = next((c for c, rx in compiled if rx.search(name)), "other")
        out[cat] = out.get(cat, 0.0) + float(r.get("us_per_step") or 0.0)
    return out


def has_profile(meta: dict | None, spec=None) -> bool:
    meta = meta or {}
    return bool(_scenario_rows(meta, spec) or _per_kernel(meta))


def render(meta: dict | None, spec=None, subject: str = "THE BEST CANDIDATE") -> str:
    meta = meta or {}
    rows = _scenario_rows(meta, spec)
    prof = (meta.get("diagnostics") or {}).get("profile") or {}
    kernels = _per_kernel(meta)
    out: list[str] = []
    if rows:
        out.append(f"MEASURED TIME BREAKDOWN of {subject} (profiled by the grader: device time "
                   "is the union of kernel intervals in the trace, wall is the scored run)")
        out.append(f"  {'scenario':14s} {'wall s':>8s} {'device s':>9s} {'GPU idle':>9s} "
                   f"{'decode us/token/row':>20s} {'kernels/token':>14s}")
        ceilings = []
        unknown: list[str] = []
        for name, r in rows.items():
            wall = float(r.get("wall_s") or 0.0)
            dev = float(r.get("device_s") or 0.0)
            # A grader that reports no idle share for a shape means it could
            # not measure one. Deriving it from device/wall here would put the
            # number back -- and "idle 0.0%" from a device time clamped AT the
            # wall is the one value that is certainly wrong.
            idle = r.get("idle_frac")
            idle = float(idle) if idle is not None else None
            if idle is None:
                unknown.append(name)
            elif idle < 1:
                ceilings.append(1.0 / (1.0 - idle))
            dec = r.get("decode_us_per_token")
            kpt = r.get("kernels_per_token")
            out.append(f"  {name:14s} {wall:8.3f} {dev:9.3f} "
                       f"{(f'{idle * 100:7.1f}%' if idle is not None else 'unknown'):>9s} "
                       f"{(f'{float(dec):.0f}' if dec else '-'):>20s} "
                       f"{(f'{float(kpt):.0f}' if kpt else '-'):>14s}")
        if ceilings:
            g = math.exp(sum(math.log(x) for x in ceilings) / len(ceilings))
            out.append(f"  -> removing EVERY microsecond of GPU idle time (all host-side work: "
                       f"scheduling, Python, launches outside graphs) would make these shapes "
                       f"{g:.3f}x faster (geomean"
                       + (f", over the {len(ceilings)} shapes with a measured idle share"
                          if unknown else "")
                       + "). Everything beyond that is device time.")
        if unknown:
            out.append(f"  -> GPU idle is UNKNOWN for {', '.join(unknown)}: the profiled decode "
                       "slope did not describe that shape's length (it extrapolated past the "
                       "scored wall clock), so no host/device split is reported for it rather "
                       "than a 0% that no measurement supports. Its device time above is a "
                       "lower bound; its kernel rows are unaffected (the slope cancels prefill).")
        for name, r in rows.items():
            top = r.get("prefill_top") or []
            if top and r.get("prefill_heavy"):
                tot = float(r.get("prefill_device_us") or 0) or sum(
                    float(t.get("us") or 0) for t in top) or 1.0
                out.append(f"  {name} heaviest kernels (prefill-dominated): " + ", ".join(
                    f"{str(t.get('name', ''))[:48]} {float(t.get('us') or 0) / tot * 100:.0f}%"
                    for t in top[:5]))
    if kernels:
        cats = categorise(kernels, getattr(spec, "kernel_categories", None) or [])
        tot = sum(cats.values()) or 1.0
        ref = prof.get("reference") or "the reference scenario"
        if len(cats) > 1 or "other" not in cats:
            out.append(f"  one decode token of {ref}, by kernel category: " + "  ".join(
                f"{c} {v / tot * 100:.1f}%" for c, v in sorted(cats.items(), key=lambda kv: -kv[1])))
    if prof.get("error"):
        out.append(f"  (the profile is partial: {str(prof['error'])[:200]})")
    if not out:
        out.append(f"MEASURED TIME BREAKDOWN of {subject}: NONE. The grader reported no profile "
                   "for this candidate -- no per-scenario device time, no kernel rows. Any claim "
                   "about where the time goes (host vs device, which kernels) is a guess until "
                   "something measures it.")
    declared = str(getattr(spec, "measured_profile", "") or "").strip()
    if declared:
        out.append("\nMEASURED PROFILE DECLARED BY THE TASK AUTHOR (a fixed measurement, of the "
                   "engine named in it; where a live breakdown is shown above, that one is the "
                   "current candidate's)\n" + "\n".join("  " + ln for ln in declared.splitlines()))
    return "\n".join(out)
