#!/usr/bin/env python3
"""Freeze the tier-3 quality suite and its stock reference.

Tier 3 compares a candidate's quality against the reference's on a fixed set
of questions. Both halves of that have to be frozen before a run starts:

  * the questions, so "the same inputs" means something a month later;
  * what stock vLLM answers, so only the candidate has to run during the
    search. Phase 0 measured that two identically configured stock engines
    agree bit-for-bit on token ids, so the reference is a property of the
    model, not of the process -- which halves the cost of every evaluation.

Output lands in the task's PRIVATE data directory, under ``taskdata/quality``.
That directory already carries the isolation tripwire and is already the place
the grader reads its prompt corpus from, so the quality set inherits both
without a new mechanism.

    python3 tools/make_quality_refdata.py \
        --model /mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B

Re-running is safe and reproducible: datasets are pinned by commit AND content
hash, the few-shot sample and the holdout split are seeded, and the manifest
records everything needed to tell two builds apart.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# This image exports GLOO_SOCKET_IFNAME=bond1, which does not exist in the
# container; the grader forces eth0 for the same reason. Before torch.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["GLOO_SOCKET_IFNAME"] = "eth0"
os.environ["VLLM_HOST_IP"] = "127.0.0.1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASK = REPO / "examples" / "vllm_spec"
sys.path.insert(0, str(TASK / "grader" / "src"))

from vllm_spec_grader import quality as Q  # noqa: E402

# The engine the reference is produced on. The candidate is measured on an
# engine built the same way, because a reference taken under a different
# dtype or cudagraph regime is a reference to a different model.
ENGINE = dict(dtype="bfloat16", max_model_len=32768, enforce_eager=False,
              gpu_memory_utilization=0.45, kv_cache_memory_bytes=4 << 30,
              enable_prefix_caching=False, seed=0)


def fetch(raw: Path, key: str, force: bool) -> Path:
    """Download if absent, then verify the content hash either way."""
    spec = Q.DATASETS[key]
    dest = raw / f"{key}.parquet"
    if force or not dest.exists():
        raw.mkdir(parents=True, exist_ok=True)
        url = Q.url_of(key)
        print(f"  fetching {key} <- {url}", flush=True)
        subprocess.run(["curl", "-sSL", "--max-time", "600", "-o", str(dest), url],
                       check=True)
    got = Q.sha256_of(dest)
    if got != spec["sha256"]:
        raise SystemExit(
            f"{dest}: sha256 {got}\n  expected {spec['sha256']}\n"
            "The pinned commit resolved to different bytes. Refusing to build a "
            "reference from questions that are not the pinned ones.")
    return dest


# --------------------------------------------------------------------------
# running the reference
# --------------------------------------------------------------------------

def run_mc_letter(engine, items):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    outs = engine.generate([it["prompt"] for it in items], sp, use_tqdm=False)
    for it, o in zip(items, outs):
        table = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        by_letter: dict[str, float] = {}
        for info in table.values():
            tok = (info.decoded_token or "").strip()
            if tok in Q.LETTERS and (tok not in by_letter or info.logprob > by_letter[tok]):
                by_letter[tok] = info.logprob
        pred, ok = Q.grade_letter(by_letter, it["gold"])
        it["ref_pred"], it["ref_correct"] = pred, ok


def run_mc_loglik(engine, items):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    tok = engine.get_tokenizer()
    flat, owner = [], []
    for it in items:
        for ci, cont in enumerate(it["conts"]):
            flat.append(it["prompt"] + cont)
            owner.append((it["id"], ci))
    plen = {it["id"]: len(tok(it["prompt"])["input_ids"]) for it in items}
    outs = engine.generate(flat, sp, use_tqdm=False)
    acc: dict[str, dict[int, tuple[float, int]]] = {}
    for (qid, ci), o in zip(owner, outs):
        lps = o.prompt_logprobs or []
        total, n = 0.0, 0
        for pos in range(plen[qid], len(lps)):
            d = lps[pos]
            if not d:
                continue
            tid = o.prompt_token_ids[pos]
            if tid in d:
                total += d[tid].logprob
                n += 1
        acc.setdefault(qid, {})[ci] = (total, n)
    for it in items:
        scores = acc.get(it["id"])
        if not scores:
            it["ref_pred"], it["ref_correct"] = -1, False
            it["ref_pred_norm"], it["ref_correct_norm"] = -1, False
            continue
        raw, ok, norm, ok_norm = Q.grade_loglik(scores, it["gold"], it["conts"])
        it["ref_pred"], it["ref_correct"] = raw, ok
        it["ref_pred_norm"], it["ref_correct_norm"] = norm, ok_norm


def run_gen_num(engine, items, spec):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=spec["max_tokens"],
                        stop=spec["stops"])
    outs = engine.generate([it["prompt"] for it in items], sp, use_tqdm=False)
    for it, o in zip(items, outs):
        pred, ok = Q.grade_gen_num(o.outputs[0].text, it["gold"])
        it["ref_pred"], it["ref_correct"] = pred, ok


RUNNERS = {"mc_letter": run_mc_letter, "mc_loglik": run_mc_loglik}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the stock model the reference is taken on")
    ap.add_argument("--out", default=str(TASK / "taskdata" / "quality"))
    ap.add_argument("--raw", default=str(TASK / "taskdata" / "quality" / "_raw"),
                    help="where the pinned parquet files are cached")
    ap.add_argument("--benchmarks", default=",".join(Q.DEFAULT_BENCHMARKS))
    ap.add_argument("--seed", type=int, default=1234,
                    help="few-shot sampling and the gate/holdout split")
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and count the questions without starting an engine")
    ap.add_argument("--selfcheck-into", default=None, metavar="SEED_DIR",
                    help="also write a PUBLIC self-check set (MMLU validation, which no "
                         "gate or holdout draws from) into a seed tree, so an "
                         "implementing agent can measure quality locally without ever "
                         "seeing a graded question")
    args = ap.parse_args()

    out, raw = Path(args.out), Path(args.raw)
    benches = [b for b in args.benchmarks.split(",") if b]
    unknown = set(benches) - set(Q.BENCHMARKS)
    if unknown:
        raise SystemExit(f"unknown benchmark(s): {sorted(unknown)}; "
                         f"known: {sorted(Q.BENCHMARKS)}")

    print("1. datasets (pinned by commit and content hash)")
    needed = set()
    for b in benches:
        spec = Q.BENCHMARKS[b]
        needed.add(spec["source"])
        if spec.get("shots"):
            needed.add(spec["shots"])
    for key in sorted(needed):
        p = fetch(raw, key, args.refetch)
        print(f"  ok {key:22s} {p.stat().st_size:>9d} B")

    print("\n2. rendering questions")
    built = {}
    for b in benches:
        items = Q.build_items(b, raw, args.seed)
        built[b] = items
        print(f"  {b:16s} {len(items):6d} questions")

    if args.dry_run:
        print("\n--dry-run: stopping before the engine")
        return 0

    print(f"\n3. reference pass on stock {Path(args.model).name}")
    from vllm import LLM
    t0 = time.perf_counter()
    engine = LLM(model=args.model, disable_log_stats=True, **ENGINE)
    print(f"  engine up in {time.perf_counter() - t0:.1f}s", flush=True)

    timings = {}
    for b in benches:
        spec, items = Q.BENCHMARKS[b], built[b]
        t = time.perf_counter()
        if spec["kind"] == "gen_num":
            run_gen_num(engine, items, spec)
        else:
            RUNNERS[spec["kind"]](engine, items)
        dt = time.perf_counter() - t
        timings[b] = round(dt, 1)
        ncorr = sum(1 for it in items if it["ref_correct"])
        print(f"  {b:16s} acc={ncorr / len(items):.4f}  correct={ncorr:6d}  {dt:6.1f}s",
              flush=True)

    print("\n4. freezing")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    splits, summary = {}, {}
    for b in benches:
        items = built[b]
        spec = Q.BENCHMARKS[b]
        correct = [it["id"] for it in items if it["ref_correct"]]
        gate, hold = Q.split_ids(correct, args.holdout_frac, args.seed)
        splits[b] = {"stock_correct": correct, "gate": gate, "holdout": hold}
        meta = dict(benchmark=b, kind=spec["kind"], gated_by_default=spec["gated"],
                    model=args.model, built=stamp, seed=args.seed,
                    n_items=len(items), n_stock_correct=len(correct),
                    engine=ENGINE, reference_seconds=timings[b])
        Q.write_bench(out, b, meta, items)
        # On the stock-correct subset acc_ref is 1.0 by construction, so a
        # relative budget of 1% is exactly 1% of the questions in it.
        summary[b] = dict(n=len(items), stock_correct=len(correct),
                          gate=len(gate), holdout=len(hold),
                          budget_1pct_gate=round(0.01 * len(gate), 2),
                          gated_by_default=spec["gated"])
        print(f"  {b:16s} correct={len(correct):6d} -> gate={len(gate):6d} "
              f"holdout={len(hold):5d}  (1% of gate = {0.01 * len(gate):.1f} questions)")

    if args.selfcheck_into:
        seed = Path(args.selfcheck_into)
        if not seed.is_dir():
            raise SystemExit(f"--selfcheck-into {seed} is not a directory")
        fetch(raw, "mmlu_val", args.refetch)
        sc = Q.build_mmlu_selfcheck(raw)
        run_mc_letter(engine, sc)
        ncorr = sum(1 for it in sc if it["ref_correct"])
        # Only the questions stock gets right, to match how the gate is
        # built: there the reference accuracy is 1.0 by construction and the
        # number an agent watches is "how many of stock's right answers did
        # I keep". A self-check on a different basis would move for
        # different reasons than the gate does.
        keep = [{"id": it["id"], "prompt": it["prompt"], "gold": it["gold"],
                 "subject": it["subject"]} for it in sc if it["ref_correct"]]
        payload = {
            "schema": Q.SCHEMA_VERSION, "kind": "mc_letter",
            "source": "cais/mmlu all/validation", "model": args.model,
            "built": stamp, "n_seen": len(sc), "n": len(keep),
            "note": ("These are MMLU VALIDATION questions that stock answers "
                     "correctly. No graded question is in here: the gate and the "
                     "holdout are drawn from the test split only. Keeping all of "
                     "them right keeps this number at 1.0; the gate allows 1% of "
                     "its own, larger set to be lost."),
            "items": keep,
        }
        (seed / "quality_selfcheck.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"  self-check -> {seed}/quality_selfcheck.json  "
              f"({len(keep)} of {len(sc)} stock-correct, acc={ncorr / len(sc):.4f})")

    (out / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    manifest = dict(
        schema=Q.SCHEMA_VERSION, built=stamp, model=args.model, seed=args.seed,
        holdout_frac=args.holdout_frac, engine=ENGINE,
        benchmarks=summary,
        datasets={k: dict(Q.DATASETS[k]) for k in sorted(needed)},
        note=("Reference answers are stock's. The grader replays these exact "
              "prompts against a candidate; it never re-renders them."),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nwrote {out}/  (manifest.json, splits.json, "
          f"{', '.join(b + '.json' for b in benches)})")

    gated = [b for b in benches if Q.BENCHMARKS[b]["gated"]]
    thin = [b for b in gated if summary[b]["budget_1pct_gate"] < 5]
    if thin:
        print(f"\nWARNING: {thin} are marked gated but 1% of their gate split is "
              "under 5 questions, which cannot resolve a 1% budget.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
