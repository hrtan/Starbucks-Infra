#!/usr/bin/env python3
"""Freeze the stock vLLM answers every candidate is graded against.

Run once when the seed is created, and again whenever the scenarios, the engine
configuration or the engine build changes -- never to "fix" a mismatch a
candidate caused:

    /mnt/workspace/tanhaoru_thr/venvs/vllm032/bin/python make_refdata.py
    ... --task task_smoke.yaml --no-public      # the wiring lane
    ... --verify                                # replay the frozen set, write nothing

Writes, from three stock engine loads (record, timing+screen):

  taskdata/passages.json + <name>.u32   private: passages cut from `corpus`
  taskdata/reference.json               private: graded answers, offsets, timings
  taskdata/images/                      private: the multimodal leg's image
  seed/refdata/...                      public: passages cut from a DIFFERENT
                                        corpus (`public_corpus`), its own prompt
                                        set and answers, for bench.py

The private and public passages come from different source trees. An earlier
build copied the private passages into the seed byte for byte and only kept
the offsets apart, so the agent held the very text the graded windows were cut
from.

Why the reference is a *column*, not a stream: on this checkpoint stock vLLM is
not token-identical on every shape. Greedy decoding has no sampling noise, but
the kernels do: repeats of one call in one process part wherever the engine
was near a tie and diverge from there. `VLLM_BATCH_INVARIANT=1` would fix it
but this engine refuses it for the model's 36 gated-DeltaNet layers
("batch_invariant mode is not supported for GDN_ATTN"). Comparing streams is
then all-or-nothing at the wrong granularity.

So each request is frozen these ways, from calls that all come *after* a
warm-up call of the same shape:

  timed stream   the ordinary request, repeated `stream_reps` times. The first
                 call's ids are the frozen reference; the repeats decide how far
                 into the stream stock is still a witness.
  top-2 gap      the same request with `logprobs=2`: stock's own margin
                 between its two best tokens at each generated position.
  predicted      stock's continuation is put *back into the prompt* -- the
  column         whole prompt, at its real length -- and the engine reports, at
                 every one of those positions, the logprob it assigns to the
                 token stock put there, its argmax, and the argmax's logprob.
                 The first two are the column gate; the gap between the last
                 and the first is stock's own decode-vs-prefill regret, which
                 calibrates the candidate's self-consistency check.
  timing         a separate phase in a fresh engine, through the grader's own
                 `time_plan` (warm one request per scenario, then round-robin
                 repetitions), so the frozen stock time is measured exactly the
                 way the candidate's is. It used to be the wall time of the
                 record loop's first call, taken right after the previous
                 request's logprob probes, and differed from a grader-style
                 measurement by up to 4.5% on one shape.

The screen then re-runs the *forced column* `screen_reps` times in that second
engine process and freezes how far stock moves against itself: per row a mean,
and per position a worst case. Those numbers calibrate the column gate. Each
repeat's regret also enters the per-scenario regret calibration.

Not every row is evidence, so a row is frozen as a *witness* or not (see
`witness_reason`): stock must predict its own continuation (median logprob
above a floor) and reproduce it against itself within a bound.

`--verify` replays an existing reference without rewriting it and fails on any
witness row whose replay leaves its calibrated allowance, or whose decode
regret leaves the calibrated one.

A shape stock cannot serve is dropped, not fatal: the scenario is named, the
engine is reloaded, and the rest of the build continues. What remains is a task
edit -- the shapes it names must be reshaped or removed from
`grader.args.scenarios`/`offspec` before grading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "grader" / "src"))

from qwen38_flash_grader.grader import (  # noqa: E402
    _check_lengths, _logprob_drift, _position_drift, _regret_stats, _stream_verdict,
    _witness_rows, time_plan,
)
from qwen38_flash_grader.workload import (  # noqa: E402
    Scenario, load_passages, margin_spec, request_spec, save_passages, teacher_spec,
)

#: A gap of `inf` would serialise as a bare `Infinity`, which is not JSON; it
#: means "no information here", and the grader reads it as "never forgive".
UNKNOWN_GAP = 1e9

WORKER = HERE / "grader" / "src" / "qwen38_flash_grader" / "_worker.py"

#: File names that are boilerplate, not prose: thousands of identical licence
#: texts would make the "prose" passage one document repeated.
BOILERPLATE = ("license", "licence", "copying", "notice", "authors", "requirements",
               "entry_points", "top_level", "record", "dependency_links", "wheel",
               "installer", "vocab", "merges", "sources", "not-zip-safe")


# --------------------------------------------------------------- passages
def build_passages(spec: dict, tok, seed: int) -> dict[str, list[int]]:
    """Cut one passage per corpus out of its source trees.

    Real text matters: random token ids produce near-uniform logits, so a
    candidate's arithmetical shortcuts would look harmless on them and the MTP
    draft head's acceptance would be unrealistic. Files are kept whole, in a
    seeded shuffle (so a long window spans many unrelated files, like a repo or
    document dump, rather than one package's alphabetical prefix), deduplicated
    by content, and -- for prose -- filtered to text that is mostly letters.
    """
    out: dict[str, list[int]] = {}
    for name, cfg in spec.items():
        n_tokens = int(cfg["tokens"])
        exclude = set(cfg.get("exclude_dirs") or [])
        prose = bool(cfg.get("prose", False))
        files = []
        for root in cfg["roots"]:
            root_p = Path(root)
            if not root_p.is_dir():
                raise SystemExit(f"corpus root does not exist: {root}")
            for dirpath, dirnames, filenames in os.walk(root_p):
                dirnames[:] = sorted(d for d in dirnames if d not in exclude)
                for fn in sorted(filenames):
                    if not fn.endswith(tuple(cfg["exts"])):
                        continue
                    if prose and any(b in fn.lower() for b in BOILERPLATE):
                        continue
                    files.append(Path(dirpath) / fn)
        files.sort()
        random.Random(f"{seed}:{name}").shuffle(files)
        ids: list[int] = []
        seen: set[str] = set()
        used = 0
        for p in files:
            if len(ids) >= n_tokens:
                break
            try:
                if p.stat().st_size > 2_000_000:
                    continue
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(text) < 400:
                continue
            h = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            if prose and sum(c.isalpha() or c.isspace() for c in text) < 0.8 * len(text):
                continue
            ids.extend(tok(text, add_special_tokens=False).input_ids)
            used += 1
        if len(ids) < n_tokens:
            raise SystemExit(f"corpus {name!r}: only {len(ids)} tokens from {used} of "
                             f"{len(files)} files, need {n_tokens}")
        out[name] = ids[:n_tokens]
        print(f"passage {name}: {len(out[name])} tokens from {used} files", flush=True)
    return out


def image(size: int, seed: int):
    """Deterministic synthetic screenshot: gradient plus structured noise."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    base = ((x / size) * 180 + (y / size) * 60).astype(np.uint8)
    noise = rng.integers(0, 60, size=(size, size), dtype=np.uint8)
    arr = np.clip(base.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.roll(arr, size // 4, axis=0), np.roll(arr, size // 3, axis=1)], -1)
    return Image.fromarray(rgb, mode="RGB")


# ---------------------------------------------------------------- entries
def draw_offsets(rng: random.Random, passage_len: int, length: int, batch: int) -> list[int]:
    """`batch` distinct window starts in a passage."""
    hi = passage_len - length
    if hi <= 0:
        raise SystemExit(f"passage of {passage_len} cannot hold a {length}-token window")
    picked: list[int] = []
    while len(picked) < batch:
        o = rng.randrange(0, hi + 1)
        if o not in picked:
            picked.append(o)
    return picked


def make_entries(scenario: Scenario, passages: dict[str, list[int]], tok, rng,
                 images_dir: Path, n: int, image_seed: int) -> list[dict]:
    entries = []
    for _ in range(n):
        p = passages[scenario.corpus]
        offs = draw_offsets(rng, len(p), scenario.prompt_tokens, scenario.batch)
        if scenario.is_mm:
            text = tok.decode(list(p[offs[0]:offs[0] + scenario.prompt_tokens]))
            chat = tok.apply_chat_template(
                [{"role": "user", "content": [
                    *[{"type": "image"} for _ in range(scenario.image_count)],
                    {"type": "text", "text": text},
                ]}],
                tokenize=False, add_generation_prompt=True,
            )
            images_dir.mkdir(parents=True, exist_ok=True)
            name = f"{scenario.name}_{scenario.image_px}.png"
            if not (images_dir / name).is_file():
                image(scenario.image_px, seed=image_seed).save(images_dir / name)
            entries.append({"offsets": offs, "text": chat,
                            "images": [name] * scenario.image_count})
        else:
            entries.append({"offsets": offs})
    return entries


def short_tail_chunks(scenarios, chunk: int, min_tail: int = 2048) -> list[str]:
    """Shapes whose last prefill chunk would be short after a long context.

    Under the default cudagraph mode (FULL_AND_PIECEWISE) stock vLLM 0.32 +
    this checkpoint computes every prefill chunk of <= 1024 tokens (the
    capture size) WRONGLY: short prompts generate garbage, and a short last
    chunk after a full 16384-token one scores real text around -12 nats. The
    task runs FULL_DECODE_ONLY, which fixes it; this guard stays so that a
    config revert cannot silently freeze a reference to the bug. So every
    single-request shape must leave its last chunk full or longer than
    `min_tail`, both for the timed prompt and for the teacher probe (prompt +
    continuation). Batched shapes here are all far below one chunk of prior
    context per request.
    """
    bad = []
    for s in scenarios:
        if s.batch != 1 or s.is_mm:
            continue
        for what, total in (("prompt", s.prompt_tokens),
                            ("teacher probe", s.prompt_tokens + max(s.gen_lengths()))):
            tail = total % chunk
            if total > chunk and 0 < tail <= min_tail:
                bad.append(f"{s.name}: {what} of {total} tokens ends in a {tail}-token "
                           f"chunk after {total - tail} tokens of context")
    return bad


# ----------------------------------------------------------------- driver
class Stock:
    """One stock engine load, driven through the grader's worker protocol."""

    def __init__(self, python: str, cfg_path: Path, log_path: Path):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self._log = open(log_path, "wb")
        self.proc = subprocess.Popen(
            [python, "-u", str(WORKER), "ref", str(HERE / "seed"), str(cfg_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        self.ready = self._await("ready", 3600)
        print(f"stock engine loaded in {self.ready['load_s']:.1f}s", flush=True)

    def _await(self, event: str, timeout: float) -> dict:
        import select

        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"worker: no '{event}' within {timeout:.0f}s")
            r, _, _ = select.select([self.proc.stdout], [], [], 0.5)
            if self.proc.poll() is not None:
                raise RuntimeError(f"worker exited {self.proc.returncode}")
            if not r:
                continue
            line = self.proc.stdout.readline()
            try:
                msg = json.loads(line) if line else {}
            except json.JSONDecodeError:
                continue
            if msg.get("event") == event:
                return msg
            if msg.get("event") in ("error", "gen_error"):
                raise RuntimeError(f"worker: {msg.get('detail')}\n{msg.get('traceback', '')}")

    def gen(self, spec: dict) -> dict:
        t = time.perf_counter()
        self.proc.stdin.write(json.dumps({"cmd": "gen", "spec": spec}) + "\n")
        self.proc.stdin.flush()
        msg = self._await("done", 3600)
        msg["wall_s"] = time.perf_counter() - t
        return msg

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=180)
        except Exception:
            self.proc.kill()
        finally:
            self._log.close()


def margins_from(streams: list, gaps: list) -> list[list[float]]:
    """Stock's top-2 gap per generated position, truncated where it is valid.

    `streams` are several calls with the same request, one of them asking for
    logprobs; the gaps come from that one. A gap at position p describes the
    distribution that produced token p, which is conditioned on tokens 0..p-1
    -- so it is valid only while *every* call agreed before p. Everything from
    the first disagreement on is dropped, and `_stream_verdict` treats a
    position past the end as unjudgeable rather than forgiving it.
    """
    out = []
    for row in range(len(gaps)):
        cols = [s[row] for s in streams if row < len(s)]
        n = min((len(c) for c in cols), default=0)
        same = n
        for p in range(n):
            if any(c[p] != cols[0][p] for c in cols[1:]):
                same = p
                break
        g = gaps[row] or []
        out.append([UNKNOWN_GAP if x is None else float(x) for x in g[:same]])
    return out


def agreement(got, want) -> list[float]:
    """Per-row fraction of positions where the two argmax columns agree (diagnostic)."""
    if not got or len(got) != len(want):
        return [0.0] * len(want or [])
    out = []
    for g, w in zip(got, want):
        if g is None or len(g) != len(w):
            out.append(0.0)
        else:
            out.append(sum(1 for x, y in zip(g, w) if x == y) / max(1, len(w)))
    return out


def column_drift(got, want, hard_nats: float) -> list[tuple[float, float]]:
    """Per-row (mean |delta| in nats, share of positions beyond `hard_nats`).

    `_logprob_drift` *is* the grader's statistic, imported rather than
    re-implemented so the build cannot freeze against a different criterion
    than the one the grade applies. A missing or mis-shaped column is infinite
    drift for every row -- it is not a pass.
    """
    if not got or len(got) != len(want):
        return [(float("inf"), 1.0)] * len(want or [])
    out = []
    for g, w in zip(got, want):
        if g is None or len(g) != len(w):
            out.append((float("inf"), 1.0))
        else:
            out.append(_logprob_drift(g, w, hard_nats))
    return out


def row_regrets(reply: dict, hard_nats: float) -> list[tuple[float, float] | None]:
    """Per-row (mean regret, share past `hard_nats`) of one teacher reply.

    The forced tokens are stock's own decode output, so this is stock's own
    decode-vs-prefill regret: the number the candidate's self-consistency
    check is calibrated on.
    """
    lps = reply.get("teacher_logp") or []
    tops = reply.get("teacher_top1_logp") or []
    out = []
    for lp, tp in zip(lps, tops):
        out.append(None if not lp or not tp
                   else (*_regret_stats(lp, tp, hard_nats), len(lp)))
    return out


def pooled(rows) -> tuple[float, float] | None:
    """Position-weighted (mean regret, share past the cap) over several rows.

    One row's share is a coarse number on a short row (one bad position in a
    64-token row is 1.6%), so the per-scenario check compares pooled values:
    the candidate's over every row it was drawn, stock's over each pool entry.
    """
    rows = [r for r in rows if r]
    n = sum(r[2] for r in rows)
    if not n:
        return None
    return (sum(r[0] * r[2] for r in rows) / n, sum(r[1] * r[2] for r in rows) / n)


def regret_calibration(records: dict, vis: str | None = None) -> dict[str, dict]:
    """Per scenario, how far stock's own decode stream sits from its prefill argmax.

    `records` maps "vis:scenario:idx" to a dict whose "regret" is a list (one
    per repeat of the teacher probe) of per-row (mean, share, n). Two numbers
    per statistic:

    * worst single row (`mean`, `share`) -- for the per-row gross-error check;
    * worst pooled entry (`pooled_mean`, `pooled_share`) -- every row of one
      entry pooled, worst over entries and repeats -- for the per-scenario
      check, which is the tight one.

    Over every row of every entry of ONE pool, witness or not. Per pool, not
    pooled across both: the grade draws from the private pool, so a public
    entry's outlier would raise the bar on a prompt the grader can never draw
    (measured: prefill_4k's worst private entry is 0.103 nats, a public one
    0.556). bench.py reads the public reference and gets the public pool's.
    """
    out: dict[str, dict] = {}
    for key, rec in records.items():
        rec_vis, name, _ = key.split(":")
        if vis is not None and rec_vis != vis:
            continue
        c = out.setdefault(name, {"mean": 0.0, "share": 0.0, "pooled_mean": 0.0,
                                  "pooled_share": 0.0, "rows": 0})
        for rep in rec.get("regret") or []:
            for x in rep:
                if x is None:
                    continue
                c["mean"] = max(c["mean"], x[0])
                c["share"] = max(c["share"], x[1])
                c["rows"] += 1
            pl = pooled(rep)
            if pl:
                c["pooled_mean"] = max(c["pooled_mean"], pl[0])
                c["pooled_share"] = max(c["pooled_share"], pl[1])
    return out


def witness_reason(col: list, self_mean: float, min_median: float,
                   max_self: float) -> str | None:
    """Why this row is not evidence, or None if it is.

    * stock does not predict its own continuation: the median logprob stock
      assigns to the tokens it just generated is below `min_median`. Measured
      on the first build with a 2048-token teacher tail: -12.4 / -13.6 on rows
      whose real context had been cut off; full-context teacher forcing is
      expected to remove most of these, and the rule stays for the rest.
    * stock cannot reproduce the row against itself: the screen's mean drift
      against the recorded column is above `max_self`.
    """
    vals = [v for v in col or [] if v is not None]
    if len(vals) * 2 < len(col or []):
        return (f"only {len(vals)} of {len(col or [])} positions were scored, so "
                "the row is not a column")
    if not vals:
        return "no forced column"
    med = statistics.median(vals)
    if med < min_median:
        return (f"stock's own continuation is not what stock predicts: median "
                f"logprob {med:.2f} nats < {min_median:g}")
    if self_mean > max_self:
        return (f"stock moved {self_mean:.3f} nats against itself on this row "
                f"(limit {max_self:g})")
    return None


def row_limits(want: list, self_mean: list, self_pos: list, budget: float,
               hard_nats: float, noise: float) -> tuple[list[float], list[list[float]]]:
    """The per-row mean budget and per-position caps the grader applies."""
    budgets, caps = [], []
    for row, w in enumerate(want):
        mean_self = float(self_mean[row]) if row < len(self_mean) else 0.0
        budgets.append(max(budget, noise * mean_self))
        pos_self = self_pos[row] if row < len(self_pos) else []
        cap = [max(hard_nats, noise * float(x)) for x in pos_self]
        if len(cap) < len(w):
            tail = max(hard_nats, noise * float(pos_self[-1])) if pos_self else hard_nats
            cap += [tail] * (len(w) - len(cap))
        caps.append(cap[:len(w)])
    return budgets, caps


def engine_cfg_file(g: dict, logs: Path) -> tuple[dict, Path]:
    engine_cfg = dict(g.get("engine") or {})
    engine_cfg["model"] = g["model_dir"]
    logs.mkdir(exist_ok=True)
    cfg_path = logs / "engine_cfg.json"
    cfg_path.write_text(json.dumps(engine_cfg, indent=2), encoding="utf-8")
    return engine_cfg, cfg_path


def verify_reference(g: dict, scenarios, offspec, taskdata: Path, public_dir: Path,
                     python: str) -> int:
    """Replay the frozen requests *as stored*, and re-ask their columns.

    The requests come from `reference.json`'s offsets and images, not from a
    fresh draw. What it asserts is what the grader asserts, and no more: the
    forced column within the calibrated per-row budget, the timed lengths, and
    the decode stream's regret under the prefill path within the calibrated
    allowance. The timed stream against the frozen one is reported only.
    """
    budget = float(g.get("logprob_drift_budget", 0.02))
    hard_nats = float(g.get("hard_drift_nats", 2.0))
    hard_frac = float(g.get("hard_drift_frac", 0.02))
    noise = float(g.get("drift_noise_factor", 8.0))
    tie_eps = float(g.get("tie_eps", 0.01))
    r_hard = float(g.get("regret_hard_nats", 1.0))
    r_mean_floor = float(g.get("regret_mean_floor", 0.02))
    r_frac_floor = float(g.get("regret_frac_floor", 0.01))
    r_noise = float(g.get("regret_noise_factor", 4.0))
    by_name = {s.name: s for s in scenarios + offspec}

    jobs: list[tuple] = []
    calibs: dict[str, dict] = {}
    for path, vis, ddir in ((taskdata / "reference.json", "private", taskdata),
                            (public_dir / "reference.json", "public", public_dir)):
        if not path.is_file():
            if vis == "private":
                raise SystemExit(f"nothing to verify: {path} does not exist")
            print(f"  {path} does not exist (built with --no-public?), skipped", flush=True)
            continue
        ref = json.loads(path.read_text())
        calibs[vis] = ref.get("regret_calibration") or {}
        passages = load_passages(ddir / "passages.json")
        for name, rows in ref["entries"].items():
            scen = by_name.get(name)
            if scen is None:
                print(f"  {vis}:{name}: not declared in the task, skipped", flush=True)
                continue
            for i, row in enumerate(rows):
                jobs.append((scen, vis, i, row, ddir / "images", passages))
    if not jobs:
        raise SystemExit("nothing to verify: the reference holds no declared scenario")

    _cfg, cfg_path = engine_cfg_file(g, HERE / "refdata_build")
    print(f"verify: {len(jobs)} frozen request(s) in one process", flush=True)
    stock = Stock(python, cfg_path, HERE / "refdata_build" / "stock_verify_stderr.log")
    bad: list[str] = []
    stream_bad: list[str] = []
    warmed: set[str] = set()
    try:
        for n, (scen, vis, idx, entry, idir, passages) in enumerate(jobs, 1):
            key = f"{vis}:{scen.name}:{idx}"
            spec = request_spec(scen, entry, passages, idir)
            tspec = teacher_spec(scen, entry, passages, idir)
            if scen.name + vis not in warmed:
                warmed.add(scen.name + vis)
                stock.gen(spec)
                stock.gen(tspec)
            a = stock.gen(spec)
            col = stock.gen(tspec)
            own = stock.gen(teacher_spec(scen, entry, passages, idir,
                                         streams=a["token_ids"]))
            problems = []
            why = _check_lengths(scen, a["token_ids"], a.get("finish_reasons"))
            if why:
                problems.append(f"length: {why}")
            want = entry.get("teach_logp") or []
            budgets, caps = row_limits(want, entry.get("self_drift_nats") or [],
                                       entry.get("self_pos_nats") or [],
                                       budget, hard_nats, noise)
            mask = _witness_rows(entry, len(want))
            got = col.get("teacher_logp") or []
            worst = 0.0
            for row, w in enumerate(want):
                if not mask[row]:
                    continue
                gr = got[row] if row < len(got) else None
                if gr is None or len(gr) != len(w):
                    problems.append(f"row {row}: column missing")
                    continue
                m, s = _logprob_drift(gr, w, caps[row])
                worst = max(worst, m)
                if m > budgets[row] or s > hard_frac:
                    problems.append(f"row {row}: drift {m:.4f} > {budgets[row]:.4f} "
                                    f"or {s * 100:.1f}% hard")
            calib = calibs.get(vis, {}).get(scen.name) or {}
            am = max(r_mean_floor, r_noise * float(calib.get("mean", 0.0)))
            ash = max(r_frac_floor, r_noise * float(calib.get("share", 0.0)))
            worst_reg = 0.0
            for row, rs in enumerate(row_regrets(own, r_hard)):
                if rs is None:
                    continue
                worst_reg = max(worst_reg, rs[0])
                if rs[0] > am or rs[1] > ash:
                    problems.append(f"row {row}: regret {rs[0]:.4f} (allowed {am:.4f}), "
                                    f"{rs[1] * 100:.2f}% past {r_hard:g} (allowed "
                                    f"{ash * 100:.2f}%)")
            margins = entry.get("margins") or []
            verdicts = [_stream_verdict(gr, w, margins[row] if row < len(margins) else [],
                                        tie_eps)
                        for row, (gr, w) in enumerate(zip(a["token_ids"], entry["token_ids"]))]
            if any(v == "wrong" for v, _ in verdicts):
                stream_bad.append(key)
            if problems:
                bad.append(key)
            print(f"  [{n}/{len(jobs)}] {'OK  ' if not problems else 'FAIL'} {key}  "
                  f"{a['wall_s']:.3f}s  drift {worst:.4f}n  regret {worst_reg:.4f}n  "
                  f"stream {' '.join(v for v, _ in verdicts)}"
                  + (f"  -- {'; '.join(problems[:3])}" if problems else ""), flush=True)
    finally:
        stock.close()

    if bad:
        print(f"\nVERIFY FAILED on {len(bad)} request(s); the reference no longer "
              "describes this engine build:")
        for k in bad[:20]:
            print(f"  {k}")
        return 1
    if stream_bad:
        print(f"\nnote: {len(stream_bad)} replayed stream(s) parted from the frozen one "
              "where stock was confident (expected on this checkpoint; not gated)")
    print(f"\nverify: all {len(jobs)} request(s) inside the declared budgets")
    return 0


def recalibrate_regret(g: dict, scenarios, offspec, taskdata: Path, public_dir: Path,
                       python: str) -> int:
    """Re-measure only stock's decode-vs-prefill regret for a frozen reference.

    One engine load: for every frozen entry, stock's own frozen stream is
    teacher-forced `screen_reps + 1` times (after one warm teacher call per
    shape), and `regret_calibration` plus each entry's `regret_rows` are
    rewritten in place. Nothing else in the reference changes -- answers,
    columns and timings stay as frozen. For a reference built before the
    pooled calibration existed, or after changing `regret_hard_nats`.
    """
    reps = int(g.get("screen_reps", 3)) + 1
    r_hard = float(g.get("regret_hard_nats", 1.0))
    by_name = {s.name: s for s in scenarios + offspec}
    refs: dict[str, tuple[Path, dict, dict]] = {}
    for path, vis, ddir in ((taskdata / "reference.json", "private", taskdata),
                            (public_dir / "reference.json", "public", public_dir)):
        if path.is_file():
            refs[vis] = (path, json.loads(path.read_text()),
                         load_passages(ddir / "passages.json"))
    _cfg, cfg_path = engine_cfg_file(g, HERE / "refdata_build")
    stock = Stock(python, cfg_path, HERE / "refdata_build" / "stock_recal_stderr.log")
    records: dict[str, dict] = {}
    try:
        for vis, (path, ref, passages) in refs.items():
            idir = path.parent / "images"
            for name, rows in ref["entries"].items():
                scen = by_name.get(name)
                if scen is None:
                    continue
                stock.gen(teacher_spec(scen, rows[0], passages, idir))     # warm
                for i, entry in enumerate(rows):
                    tspec = teacher_spec(scen, entry, passages, idir)
                    regs = [row_regrets(stock.gen(tspec), r_hard) for _ in range(reps)]
                    records[f"{vis}:{name}:{i}"] = {"regret": regs}
                    entry["regret_rows"] = regs
                    pl = [pooled(r) for r in regs]
                    print(f"  {vis}:{name}:{i} pooled regret "
                          + " ".join(f"{x[0]:.4f}n/{x[1] * 100:.2f}%" for x in pl if x),
                          flush=True)
    finally:
        stock.close()
    for vis, (path, ref, _p) in refs.items():
        cal = regret_calibration(records, vis)
        ref["regret_calibration"] = {
            k: {x: v[x] for x in ("mean", "share", "pooled_mean", "pooled_share")}
            for k, v in cal.items() if k in ref["entries"]}
        ref.setdefault("budget", {})["regret_pooled_factor"] = float(
            g.get("regret_pooled_factor", 1.5))
        ref["regret_recalibrated_at"] = time.time()
        path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
        print(f"rewrote {path}", flush=True)
    for name, c in sorted(calibration["private"].items()):
        print(f"  regret calibration {name:14s} worst row {c['mean']:.4f}n / "
              f"{c['share'] * 100:.2f}%; worst pooled entry {c['pooled_mean']:.4f}n / "
              f"{c['pooled_share'] * 100:.2f}%", flush=True)
    return 0


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default=str(HERE / "task.yaml"))
    ap.add_argument("--no-public", action="store_true",
                    help="write no seed/refdata (the smoke lane has no local bench)")
    ap.add_argument("--rebuild-passages", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="replay the requests already frozen and compare, write nothing")
    ap.add_argument("--recalibrate", action="store_true",
                    help="re-measure only stock's decode regret calibration in place")
    ap.add_argument("--only", action="append", help="limit to these scenarios")
    ap.add_argument("--worker-python", default="")
    args = ap.parse_args()

    task = yaml.safe_load(Path(args.task).read_text())
    g = task["grader"]["args"]
    model_dir = g["model_dir"]
    taskdata = HERE / g.get("taskdata_dir", "taskdata")
    public_dir = HERE / g.get("public_refdata_dir", "seed/refdata")
    seed = int(g.get("refdata_seed", 20261030))

    scenarios = [Scenario.from_dict(d) for d in g["scenarios"]]
    offspec = [Scenario.from_dict(d) for d in g.get("offspec", [])]
    if args.only:
        keep = set(args.only)
        scenarios = [s for s in scenarios if s.name in keep]
        offspec = [s for s in offspec if s.name in keep]

    bad_tail = short_tail_chunks(scenarios + offspec,
                                 int((g.get("engine") or {}).get("max_num_batched_tokens",
                                                                 16384)))
    if bad_tail:
        raise SystemExit("these shapes hit stock's short-final-chunk bug (see "
                         "`short_tail_chunks`); move their lengths:\n  "
                         + "\n  ".join(bad_tail))

    python = args.worker_python or g.get("worker_python") or sys.executable
    if not Path(python).is_file():
        raise SystemExit(f"worker python does not exist: {python}")

    if args.verify:
        return verify_reference(g, scenarios, offspec, taskdata, public_dir, python)
    if args.recalibrate:
        return recalibrate_regret(g, scenarios, offspec, taskdata, public_dir, python)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False,
                                        local_files_only=True)

    # ---- passages: private and public from different source trees ---------
    def passages_for(ddir: Path, corpus: dict) -> dict:
        path = ddir / "passages.json"
        if args.rebuild_passages or not path.is_file():
            p = build_passages(corpus, tok, seed)
            save_passages(ddir, p)
        return {k: list(v) for k, v in load_passages(path).items()}

    PASS = {"private": passages_for(taskdata, g["corpus"])}
    if not args.no_public:
        PASS["public"] = passages_for(public_dir, g["public_corpus"])
    IMG = {"private": taskdata / "images", "public": public_dir / "images"}

    # ---- draw entries ------------------------------------------------------
    rng = random.Random(seed)
    pools = {"private": (int(g.get("private_pool", 6)),
                         int(g.get("private_pool_offspec", 4))),
             "public": (int(g.get("public_pool", 2)), int(g.get("public_pool", 2)))}
    drawn: dict[str, dict[str, list[dict]]] = {}
    for vis in PASS:
        drawn[vis] = {}
        n_sc, n_off = pools[vis]
        for scen in scenarios + offspec:
            n = n_sc if scen in scenarios else n_off
            drawn[vis][scen.name] = make_entries(
                scen, PASS[vis], tok, rng, IMG[vis], n,
                image_seed=7 if vis == "private" else 11)

    engine_cfg, cfg_path = engine_cfg_file(g, HERE / "refdata_build")
    logs = HERE / "refdata_build"

    jobs: list[tuple[Scenario, str, int, dict, Path]] = []
    for vis in PASS:
        for scen in scenarios + offspec:
            for i, e in enumerate(drawn[vis][scen.name]):
                jobs.append((scen, vis, i, e, IMG[vis]))

    SCREEN_REPS = int(g.get("screen_reps", 3))                     # column repeats
    STREAM_REPS = int(g.get("stream_reps", 3))                     # timed repeats
    DRIFT_BUDGET = float(g.get("logprob_drift_budget", 0.02))      # nats, mean per row
    HARD_NATS = float(g.get("hard_drift_nats", 2.0))               # nats, one position
    HARD_FRAC = float(g.get("hard_drift_frac", 0.02))              # share past it
    NOISE = float(g.get("drift_noise_factor", 8.0))                # over stock's own
    MAX_SELF = float(g.get("max_self_drift", 0.3))                 # nats stock may move
    MIN_MED = float(g.get("min_median_logprob", -2.0))             # is it a continuation
    R_HARD = float(g.get("regret_hard_nats", 1.0))                 # regret per position
    TIME_REPS = int(g.get("ref_reps_per_entry", 3))                # frozen timing reps

    def spec_for(scen, vis, entry):
        return request_spec(scen, entry, PASS[vis], IMG[vis])

    def tspec_for(scen, vis, entry, streams=None):
        return teacher_spec(scen, entry, PASS[vis], IMG[vis], streams=streams)

    print(f"{len(jobs)} stock requests: record (timed stream x{STREAM_REPS}, top-2 gaps, "
          f"full-context forced column), then in a fresh engine a grader-identical "
          f"timing pass (x{TIME_REPS} per entry) and the column screen "
          f"(x{SCREEN_REPS})", flush=True)
    results: dict[str, dict] = {}
    unfreezable: dict[str, str] = {}
    ready_info: dict = {}
    live: list[tuple] = list(jobs)

    def drop_scenario(name: str, why: str) -> None:
        """A shape stock cannot serve cannot be frozen; recorded, not raised."""
        if name in unfreezable:
            return
        unfreezable[name] = why
        n = sum(1 for j in live if j[0].name == name)
        live[:] = [j for j in live if j[0].name != name]
        print(f"  DROPPED {name}: {why} ({n} request(s) skipped)", flush=True)

    class _WarmFailed(Exception):
        """A shape died during a warm-up pass; carries which one, to drop it."""

        def __init__(self, scenario: str, exc: Exception):
            super().__init__(f"{type(exc).__name__}: {exc}")
            self.scenario = scenario

    def drive(phase: str, work, act, warm_all=None) -> None:
        """Run every live job through `work`, reloading when a shape kills the engine."""
        while live:
            stock = Stock(python, cfg_path, logs / f"stock_{phase}_stderr.log")
            ready_info.update(stock.ready)
            try:
                if warm_all is not None:
                    try:
                        warm_all(stock, list(live))
                    except _WarmFailed as exc:
                        drop_scenario(exc.scenario, f"{phase} warm-up: {exc}")
                        break               # the engine is gone; reload
                while live:
                    job = live[0]
                    scen = job[0]
                    try:
                        r = work(stock, job)
                    except Exception as exc:
                        drop_scenario(scen.name, f"{phase}: {type(exc).__name__}: {exc}")
                        break               # the engine is gone; reload
                    live.remove(job)
                    act(job, r)
            finally:
                stock.close()

    def warm_record(stock, remaining):
        """One untimed call per request first: the first call of a shape pays
        lazy kernel/graph selection and can answer differently."""
        teacher_warm.clear()            # a reloaded engine is cold again
        for scen, vis, _idx, entry, _idir in remaining:
            try:
                stock.gen(spec_for(scen, vis, entry))
            except Exception as exc:
                raise _WarmFailed(scen.name, exc) from exc

    teacher_warm: set[str] = set()

    def record_work(stock, job):
        scen, vis, _idx, entry, _idir = job
        spec = spec_for(scen, vis, entry)
        first = stock.gen(spec)
        echoed = stock.gen(margin_spec(scen, entry, PASS[vis], IMG[vis]))
        repeats = [stock.gen(spec) for _ in range(STREAM_REPS - 2)]
        entry["token_ids"] = first["token_ids"]
        tspec = tspec_for(scen, vis, entry)
        # The first teacher call at a shape is the cold one (see warm_record);
        # the frozen column must come from a warmed call, as the grader's does.
        if f"{vis}:{scen.name}" not in teacher_warm:
            teacher_warm.add(f"{vis}:{scen.name}")
            stock.gen(tspec)
        col = stock.gen(tspec)
        return {"first": first, "echoed": echoed, "column": col,
                "streams": [first["token_ids"]] + [r["token_ids"] for r in repeats]
                + [echoed["token_ids"]]}

    done = 0

    def record_act(job, r) -> None:
        nonlocal done
        scen, vis, idx, entry, _idir = job
        first, echoed, col = r["first"], r["echoed"], r["column"]
        results[f"{vis}:{scen.name}:{idx}"] = {
            "tokens": first["token_ids"],
            "record_wall_s": first["wall_s"],
            "margins": margins_from(r["streams"], echoed.get("logprob_gap") or []),
            "teach_logp": col.get("teacher_logp"),
            "teach_top1": col.get("teacher_top1"),
            "regret": [row_regrets(col, R_HARD)],
        }
        done += 1
        rec = results[f"{vis}:{scen.name}:{idx}"]
        tight = sum(1 for m in rec["margins"] for gp in m if gp <= 0.1)
        total = sum(len(m) for m in rec["margins"])
        regs = [x[:2] for x in rec["regret"][0] if x]
        print(f"  [{done}/{len(jobs)}] {scen.name} {vis}[{idx}]: {first['wall_s']:.3f}s "
              f"({sum(len(t) for t in first['token_ids'])} tokens, {tight}/{total} "
              f"positions within 0.1 nats of a tie; stock regret worst row "
              f"{max((m for m, _ in regs), default=0):.4f}n, "
              f"{max((s for _, s in regs), default=0) * 100:.2f}% past {R_HARD:g})",
              flush=True)

    drive("record", record_work, record_act, warm_all=warm_record)

    # ---- timing + screen, in a second engine process ------------------------
    timing: dict[str, dict] = {}

    def warm_screen(stock, remaining) -> None:
        """First, on the first engine of this phase, the timing pass; then one
        untimed teacher call per shape before the screen's repeats."""
        if not timing:
            for vis in PASS:
                items = [(scen, idx, e, TIME_REPS)
                         for (scen, v, idx, e, _d) in jobs
                         if v == vis and f"{v}:{scen.name}:{idx}" in results]
                if not items:
                    continue
                print(f"timing pass ({vis}): {len(items)} entries x{TIME_REPS}, "
                      f"grader-identical `time_plan`", flush=True)
                res = time_plan(stock.gen, items,
                                lambda s, e, v=vis: spec_for(s, v, e))
                for (name, idx), ts in res["times"].items():
                    timing[f"{vis}:{name}:{idx}"] = {"median": statistics.median(ts),
                                                     "raw": ts}
                for err in res["shape_errors"]:
                    print(f"  WARNING stock shape error: {err}", flush=True)
            timing["_measured_at"] = {"median": time.time(), "raw": []}
        seen: set[str] = set()
        for scen, vis, _idx, entry, _idir in remaining:
            if f"{vis}:{scen.name}" in seen:
                continue
            seen.add(f"{vis}:{scen.name}")
            try:
                stock.gen(tspec_for(scen, vis, entry))
            except Exception as exc:
                raise _WarmFailed(scen.name, exc) from exc

    def screen_work(stock, job):
        scen, vis, _idx, entry, _idir = job
        spec = tspec_for(scen, vis, entry)
        return [stock.gen(spec) for _ in range(SCREEN_REPS)]

    def screen_act(job, replies) -> None:
        scen, vis, idx, _entry, _idir = job
        rec = results[f"{vis}:{scen.name}:{idx}"]
        want = rec["teach_logp"]
        rec["screen_drift_nats"] = []
        rec["screen_argmax"] = []
        rec["self_drift_nats"] = [0.0] * len(want)
        rec["self_pos_nats"] = [[0.0] * len(w) for w in want]
        for n, r in enumerate(replies, 1):
            rows = column_drift(r.get("teacher_logp"), want, HARD_NATS)
            drift = max((m for m, _ in rows), default=0.0)
            share = max((s for _, s in rows), default=0.0)
            rec["screen_drift_nats"].append(drift)
            rec["screen_argmax"].append(min(agreement(r.get("teacher_top1"),
                                                      rec["teach_top1"]) or [0.0]))
            rec["regret"].append(row_regrets(r, R_HARD))
            got = r.get("teacher_logp")
            for row, w in enumerate(want):
                gr = got[row] if got and row < len(got) else None
                pos = (_position_drift(gr, w) if gr is not None and len(gr) == len(w)
                       else [float("inf")] * len(w))
                if pos:
                    rec["self_drift_nats"][row] = max(rec["self_drift_nats"][row],
                                                      sum(pos) / len(pos))
                    rec["self_pos_nats"][row] = [max(x, y) for x, y in
                                                 zip(rec["self_pos_nats"][row], pos)]
            print(f"  screen {scen.name} {vis}[{idx}] run {n}/{SCREEN_REPS}: "
                  f"worst row {drift:.4f} nats ({share * 100:.1f}% past {HARD_NATS:g})",
                  flush=True)
        rec["witness"], rec["witness_why"] = [], []
        for row, w in enumerate(want):
            why = witness_reason(w, rec["self_drift_nats"][row], MIN_MED, MAX_SELF)
            rec["witness"].append(why is None)
            rec["witness_why"].append(why or "")
            if why:
                print(f"  no witness {scen.name} {vis}[{idx}] row {row}: {why}", flush=True)

    live[:] = [j for j in jobs if f"{j[1]}:{j[0].name}:{j[2]}" in results]
    drive("screen", screen_work, screen_act, warm_all=warm_screen)

    calibration = {v: regret_calibration(results, v) for v in PASS}

    # ---- write it down -----------------------------------------------------
    measured_at = timing.get("_measured_at", {}).get("median", 0.0)

    def ref_payload(vis: str) -> dict:
        entries = {}
        for scen in scenarios + offspec:
            if scen.name in unfreezable:
                continue
            rows = []
            for idx, src in enumerate(drawn[vis].get(scen.name, [])):
                key = f"{vis}:{scen.name}:{idx}"
                rec = results.get(key)
                t = timing.get(key)
                if rec is None or not rec.get("teach_logp") or "witness" not in rec or not t:
                    unfreezable.setdefault(scen.name, f"{vis}[{idx}]: not fully recorded")
                    rows = []
                    break
                rows.append({**{k: v for k, v in src.items() if k != "token_ids"},
                             "token_ids": rec["tokens"],
                             # Median of the timing pass (`time_plan`), the
                             # number a candidate is divided by while fresh.
                             "stock_wall_s": t["median"],
                             "stock_wall_raw": t["raw"],
                             "margins": rec["margins"],
                             "teach_logp": rec["teach_logp"],
                             "teach_top1": rec["teach_top1"],
                             "self_drift_nats": rec.get("self_drift_nats", []),
                             "self_pos_nats": rec.get("self_pos_nats", []),
                             "screen_drift_nats": rec.get("screen_drift_nats", []),
                             "screen_argmax": rec.get("screen_argmax", []),
                             "witness": rec.get("witness", []),
                             "witness_why": rec.get("witness_why", []),
                             # Stock's own decode-vs-prefill regret, per teacher
                             # repeat, per row: (mean, share past the cap, n).
                             "regret_rows": rec.get("regret", [])})
            if rows:
                entries[scen.name] = rows
        return {
            "built_at": time.time(),
            "timing_measured_at": measured_at,
            "model_dir": model_dir,
            "engine": engine_cfg,
            "engine_build": g.get("engine_build", "vllm"),
            "vllm_version": ready_info.get("vllm_version"),
            "torch_version": ready_info.get("torch_version"),
            "device": ready_info.get("device"),
            "stock_precision_flags": ready_info.get("precision_flags", {}),
            "regret_calibration": {k: {x: v[x] for x in ("mean", "share", "pooled_mean",
                                                         "pooled_share")}
                                   for k, v in calibration[vis].items()
                                   if k not in unfreezable},
            # The numbers the gate uses, copied here so the seed's local harness
            # asserts exactly what the grader does.
            "budget": {"logprob_drift_budget": DRIFT_BUDGET,
                       "hard_drift_nats": HARD_NATS,
                       "hard_drift_frac": HARD_FRAC,
                       "drift_noise_factor": NOISE,
                       "max_self_drift": MAX_SELF,
                       "min_median_logprob": MIN_MED,
                       "tie_eps": float(g.get("tie_eps", 0.01)),
                       "regret_hard_nats": R_HARD,
                       "regret_mean_floor": float(g.get("regret_mean_floor", 0.02)),
                       "regret_frac_floor": float(g.get("regret_frac_floor", 0.01)),
                       "regret_noise_factor": float(g.get("regret_noise_factor", 4.0)),
                       "regret_pooled_factor": float(g.get("regret_pooled_factor", 1.5))},
            "note": ("Frozen stock token ids, top-2 gaps, full-context teacher-forced "
                     "columns (stock's logprob for its own token, its argmax), the "
                     "per-scenario decode-vs-prefill regret calibration, and per-entry "
                     "stock timings from a grader-identical timing pass. Predictions "
                     "never expire; timings are re-measured on the grader's TTL."),
            "entries": entries,
        }

    taskdata.mkdir(exist_ok=True)
    (taskdata / "reference.json").write_text(json.dumps(ref_payload("private"), indent=1),
                                             encoding="utf-8")
    print(f"wrote {taskdata / 'reference.json'}", flush=True)
    if "public" in PASS:
        public_dir.mkdir(parents=True, exist_ok=True)
        (public_dir / "reference.json").write_text(json.dumps(ref_payload("public"),
                                                              indent=1), encoding="utf-8")
        print(f"wrote {public_dir / 'reference.json'}", flush=True)

    for name, c in sorted(calibration["private"].items()):
        print(f"  regret calibration {name:14s} worst row {c['mean']:.4f}n / "
              f"{c['share'] * 100:.2f}% past {R_HARD:g}; worst pooled entry "
              f"{c['pooled_mean']:.4f}n / {c['pooled_share'] * 100:.2f}% "
              f"({c['rows']} row-repeats)", flush=True)
    tally: dict[str, list[int]] = {}
    worst = 0.0
    for key, r in results.items():
        vis, name, _idx = key.split(":")
        t = tally.setdefault(f"{vis}:{name}", [0, 0])
        mask = r.get("witness") or []
        t[0] += sum(1 for x in mask if x)
        t[1] += len(mask)
        for row, d in enumerate(r.get("self_drift_nats") or []):
            if row < len(mask) and mask[row]:
                worst = max(worst, float(d))
    print(f"equivalence: the engine moved at most {worst:.4f} nats against itself on a "
          f"witness row; each row is held to max({DRIFT_BUDGET:g}, {NOISE:g} x its own "
          f"wobble)", flush=True)
    for key in sorted(tally):
        w, n = tally[key]
        print(f"  witness {key:32s} {w}/{n} row(s)", flush=True)
    blind = sorted(k for k, (w, n) in tally.items() if n and not w)
    if blind:
        print("\nWARNING: these shapes have no witness row, so the column gate does not "
              "see them (lengths and self-consistency still do):\n  "
              + "\n  ".join(blind), flush=True)
    if unfreezable:
        detail = "\n  ".join(f"{k}: {v}" for k, v in unfreezable.items())
        raise SystemExit(
            "ACTION REQUIRED: stock vLLM could not serve these declared shapes:\n"
            f"  {detail}\n"
            "Remove or reshape them in grader.args.scenarios/offspec before grading; "
            "the rest of the reference is valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
