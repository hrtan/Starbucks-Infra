#!/usr/bin/env python3
"""Does this engine configuration agree with *itself* under the gate's rules?

Two questions, both asked of one frozen request repeated N times in one
process:

  * **column** -- teacher-force stock's continuation and compare, across the
    repeats, the logprob the engine gives the token stock actually put there.
    This is the gate's primary check; a configuration that cannot reproduce its
    own column cannot grade a candidate through one. (Argmax agreement is
    printed alongside as a diagnostic: it is not what the gate is stated on,
    because it flips at a near-tie whenever the numerics move.)
  * **stream** -- the free-running ids, printed with `_stream_verdict` and NOT
    failed on: on this checkpoint the decode path parts between processes even
    where stock was confident (measured with the seed against the shipped
    reference: 11 of 101 rows, at gaps up to 2.0 nats), which is why the graded
    contract does not gate on it either.

On this checkpoint the default configuration does NOT reproduce itself
bit-for-bit: greedy streams part within a few dozen tokens on most prompts.
That is why the gate is a budget rather than an equality -- and why the budget
is calibrated: a row is held to the contract's floor or `noise_factor` times
the wobble the reference measured on that row when stock repeated itself.
Rows the reference froze as non-witnesses are skipped, exactly as the grader
skips them -- a row where stock contradicts or cannot reproduce itself is not
this configuration's failure.

Every shape is warmed before its repeats count. The first request at a prompt
length an engine has not served yet picks different kernels and graphs, and it
can move the logprobs by more than the whole budget; that is the shape being
cold, not the engine contradicting itself.

    python probe_determinism.py --tag stock                 # baseline
    python probe_determinism.py --no-mtp --tag nomtp
    python probe_determinism.py --enforce-eager --tag eager
    python probe_determinism.py --no-mtp --enforce-eager --tag nomtp_eager
    python probe_determinism.py --set 'moe_backend="VLLM_CUTLASS"' --tag cutlass

It never writes reference data. Exit code is 0 only if every request stayed
inside the declared budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_refdata as mr  # noqa: E402  (Stock / spec_for / teacher_spec / row_limits)


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=str(HERE / "task.yaml"))
    ap.add_argument("--reps", type=int, default=3, help="calls per request (2 runs enough)")
    ap.add_argument("--keys", default="",
                    help="comma list vis:name:idx; default one private entry per scenario")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--set", action="append", default=[],
                    help="engine override, key=<json value>, e.g. moe_backend=\"VLLM_CUTLASS\"")
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()
    if args.reps < 2:
        ap.error("--reps must be at least 2: one call has nothing to compare against")

    task = yaml.safe_load(Path(args.task).read_text())
    g = task["grader"]["args"]
    taskdata = HERE / g.get("taskdata_dir", "taskdata")
    public_dir = HERE / g.get("public_refdata_dir", "seed/refdata")

    from qwen38_flash_grader.grader import (
        _logprob_drift, _stream_verdict, _witness_rows,
    )
    from qwen38_flash_grader.workload import Scenario, load_passages

    # The same numbers the gate uses, so "reproducible" here means exactly what it
    # means to the grader -- not a stricter standard that stock fails.
    drift_budget = float(g.get("logprob_drift_budget", 0.02))
    hard_nats = float(g.get("hard_drift_nats", 2.0))
    hard_frac = float(g.get("hard_drift_frac", 0.02))
    tie_eps = float(g.get("tie_eps", 0.01))
    teach_ctx = int(g.get("teach_ctx", 2048))
    noise = float(g.get("drift_noise_factor", 8.0))

    scenarios = [Scenario.from_dict(d) for d in g["scenarios"]]
    offspec = [Scenario.from_dict(d) for d in g.get("offspec", [])]
    by_name = {s.name: s for s in scenarios + offspec}
    passages = load_passages(taskdata / "passages.json")

    frozen = json.loads((taskdata / "reference.json").read_text())["entries"]
    jobs = []
    if args.keys:
        for key in args.keys.split(","):
            vis, name, idx = key.split(":")
            rows = json.loads((taskdata if vis == "private" else public_dir).joinpath(
                "reference.json").read_text())["entries"]
            jobs.append((by_name[name], vis, int(idx), rows[name][int(idx)],
                         (taskdata if vis == "private" else public_dir) / "images"))
    else:
        for name, rows in frozen.items():
            jobs.append((by_name[name], "private", 0, rows[0], taskdata / "images"))

    engine_cfg = dict(g.get("engine") or {})
    engine_cfg["model"] = g["model_dir"]
    if args.no_mtp:
        engine_cfg.pop("speculative_config", None)
    if args.enforce_eager:
        engine_cfg["enforce_eager"] = True
    for spec in args.set:
        k, _, v = spec.partition("=")
        try:
            engine_cfg[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            engine_cfg[k.strip()] = v

    python = g.get("worker_python") or sys.executable
    logs = HERE / "refdata_build"
    logs.mkdir(exist_ok=True)
    cfg_path = logs / f"engine_{args.tag}.json"
    cfg_path.write_text(json.dumps(engine_cfg, indent=2), encoding="utf-8")

    print(f"probe '{args.tag}': mtp={'off' if args.no_mtp else 'on'}, "
          f"eager={args.enforce_eager}, overrides={args.set or '-'}", flush=True)
    print(f"engine cfg: {cfg_path}", flush=True)

    print(f"budget: drift <= {drift_budget:g} nats mean and <= {hard_frac * 100:.0f}% of "
          f"positions past their cap, per row -- floors, raised to {noise:g}x the "
          f"reference's own measured wobble on that row where that is larger; tie_eps "
          f"{tie_eps:g} nats; rows the reference froze as non-witnesses are skipped",
          flush=True)

    stock = mr.Stock(python, cfg_path, logs / f"stock_{args.tag}_stderr.log")
    bad: list[str] = []
    try:
        for scen, vis, idx, entry, idir in jobs:
            key = f"{vis}:{scen.name}:{idx}"
            spec = mr.spec_for(scen, entry, passages, idir)
            tspec = mr.teacher_spec(scen, entry, passages, idir, teach_ctx)
            # Both prompts are shapes this process may not have served yet.
            stock.gen(spec)
            stock.gen(tspec)
            runs = [stock.gen(spec)["token_ids"] for _ in range(args.reps)]
            cols = [stock.gen(tspec) for _ in range(args.reps)]

            # Row-to-row, run n against run 1: the frozen gaps decide where a
            # divergence is a tie (legal) and where the engine contradicted
            # itself at a position it was sure about (not legal).
            margins = entry.get("margins") or []
            stream = {"same": 0, "tie": 0, "unjudged": 0, "wrong": 0}
            notes: list[str] = []
            for n in range(1, len(runs)):
                for row, (got, want) in enumerate(zip(runs[n], runs[0])):
                    v, at = _stream_verdict(
                        got, want, margins[row] if row < len(margins) else [], tie_eps)
                    stream[v] += 1
                    if v == "wrong":
                        notes.append(f"run{n + 1} row{row} pos{at} gap "
                                     f"{margins[row][at]:.3f} nats: got "
                                     f"{got[max(0, at - 2):at + 3]} want "
                                     f"{want[max(0, at - 2):at + 3]}")
            # Run n against run 1, per row, exactly as the grader does: the
            # row's allowance is the floor or `noise` times what the reference
            # measured against stock's own repeat, and positions are capped
            # the same way.
            want_col = cols[0].get("teacher_logp") or []
            if not want_col:
                bad.append(key)
                print(f"  FAILS   {key}  no forced column was recorded "
                      "(rebuild the reference)", flush=True)
                continue
            budgets, caps = mr.row_limits(
                want_col, entry.get("self_drift_nats") or [],
                entry.get("self_pos_nats") or [], drift_budget, hard_nats, noise)
            mask = _witness_rows(entry, len(want_col))
            drift = share = 0.0
            over = False
            for c in cols[1:]:
                got_col = c.get("teacher_logp") or []
                for row, w in enumerate(want_col):
                    if not mask[row]:
                        continue                    # stock did not certify the row
                    g = got_col[row] if row < len(got_col) else None
                    if g is None or len(g) != len(w):
                        mean, sh = float("inf"), 1.0
                    else:
                        mean, sh = _logprob_drift(g, w, caps[row])
                    drift = max(drift, mean)
                    share = max(share, sh)
                    if mean > budgets[row] or sh > hard_frac:
                        over = True
            # Diagnostic: how often the argmax column still reproduces.
            rate = min([min(mr.agreement(c.get("teacher_top1"),
                                         cols[0].get("teacher_top1")))
                        for c in cols[1:]] or [0.0])

            # The column decides. A parting stream is *expected* here -- it is what the
            # decode path does between processes -- so it is printed, not failed.
            if over:
                bad.append(key)
                print(f"  FAILS   {key}  drift {drift:.4f}n ({share * 100:.1f}% hard, "
                      f"argmax {rate * 100:.1f}%)  "
                      f"stream {stream['same']} same / {stream['tie']} near-tie / "
                      f"{stream['unjudged']} unjudgeable / {stream['wrong']} parted",
                      flush=True)
                for note in notes:
                    print(f"          {note}", flush=True)
            else:
                print(f"  agrees  {key}  drift {drift:.4f}n ({share * 100:.1f}% hard, "
                      f"argmax {rate * 100:.1f}%)  "
                      f"({args.reps}x, {sum(len(r[0]) for r in runs[:1])} tok/run; stream "
                      f"{stream['same']} same / {stream['tie']} near-tie / "
                      f"{stream['unjudged']} unjudgeable / {stream['wrong']} parted)",
                      flush=True)
    finally:
        stock.close()

    print()
    if bad:
        print(f"RESULT {args.tag}: NOT reproducible — {len(bad)}/{len(jobs)} request(s) fell "
              "outside the gate's budget when repeated in one process")
        return 1
    print(f"RESULT {args.tag}: reproducible — all {len(jobs)} request(s) stayed inside the "
          f"budget across {args.reps} calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())