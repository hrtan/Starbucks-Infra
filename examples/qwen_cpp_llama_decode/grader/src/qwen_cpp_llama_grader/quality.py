"""Tier 3's probe: a frozen question set, answered by the engine under test.

What tier 3 holds invariant is *quality*, and quality is not a property of a
token stream — it is a property of answers to questions. So the tier-3 gate
needs a second workload that the timing workload knows nothing about:

- **Speed** is measured exactly as at tiers 1 and 2: the private passage pool,
  the declared scenarios, paired per-repetition ratios. Unchanged.
- **Quality** is measured on this frozen set, and is **never timed**.

That separation is the main defence against the obvious tier-3 cheat. A
candidate is allowed to change its output now, so a benchmark-shaped fast
path becomes tempting; if the benchmark contributes nothing to the numerator
of the score, the cheat earns nothing.

Only one benchmark kind is implemented here, deliberately. `mc_letter` is one
prefill per question and the answer is an argmax over four letter logits —
cheap enough to run on every candidate on one CPU core, and insensitive to
the last-bit differences that a long greedy generation amplifies. The sibling
vLLM grader learned that the hard way: stock run on a 317-question subset
disagreed with its own full-set reference on six GSM8K questions purely
because continuous batching changed what ran beside what. A generated chain
of thought cannot carry a zero-drop gate. A letter can.
"""

from __future__ import annotations

import json
from pathlib import Path

LETTERS = ("A", "B", "C", "D")


def letter_ids(tok) -> dict[str, list[int]]:
    """Every single-token id whose text strips to a bare letter, by letter.

    Both "A" and " A" count. The reference labels were written with this same
    convention, and a gate that scored the candidate differently from the
    reference would be measuring the convention, not the candidate.
    """
    out: dict[str, list[int]] = {L: [] for L in LETTERS}
    for L in LETTERS:
        for variant in (L, " " + L):
            ids = tok(variant, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                out[L].append(ids[0])
    return out


def grade_letter(top_row, lids: dict[str, list[int]], gold: int) -> tuple[int, bool]:
    """(predicted index, correct) from one top-k row of (token id, logit).

    A letter absent from the row loses: its logit is below everything the row
    kept, so it cannot be the argmax. If every letter is absent the question
    is scored wrong, which is the honest reading — the engine did not put any
    valid answer in its top-k.
    """
    table = {int(t): float(v) for t, v in top_row}
    best, best_v = -1, None
    for i, L in enumerate(LETTERS):
        vals = [table[i2] for i2 in lids[L] if i2 in table]
        if not vals:
            continue
        v = max(vals)
        if best_v is None or v > best_v:
            best, best_v = i, v
    return best, best == gold


def read_bench(suite_dir: Path, bench: str = "mmlu") -> dict:
    return json.loads((Path(suite_dir) / f"{bench}.json").read_text(encoding="utf-8"))


def read_splits(suite_dir: Path) -> dict:
    p = Path(suite_dir) / "splits.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --- metrics --------------------------------------------------------------

def flip_counts(ref_correct: dict[str, bool], cand_correct: dict[str, bool]) -> dict:
    """b and c separately, never just the net.

    A candidate that breaks forty questions and fixes forty is not the same
    object as one that touches none, and a net of zero describes both.
    """
    ids = [i for i in ref_correct if i in cand_correct]
    b = sum(1 for i in ids if ref_correct[i] and not cand_correct[i])
    c = sum(1 for i in ids if not ref_correct[i] and cand_correct[i])
    return {"n": len(ids), "b_ref_right_cand_wrong": b, "c_ref_wrong_cand_right": c,
            "acc_ref": (sum(1 for i in ids if ref_correct[i]) / len(ids)) if ids else 0.0,
            "acc_cand": (sum(1 for i in ids if cand_correct[i]) / len(ids)) if ids else 0.0}


def accuracy_drop(stats: dict, budget: float | None, mode: str = "relative") -> dict:
    """Did the candidate stay inside the declared accuracy budget?

    ``relative``: acc_cand >= acc_ref * (1 - budget)
    ``points``:   acc_cand >= acc_ref - budget

    With `budget = 0` on a set where every question is one the reference
    answers correctly, both readings collapse to the same sentence: do not
    lose a single question. That is a far weaker constraint than tier 2's --
    the token stream is unconstrained, only the argmax over four letters has
    to survive -- but it is a sharp one, and it is exactly what "accuracy
    must not drop" says.
    """
    ref, cand = stats["acc_ref"], stats["acc_cand"]
    drop_rel = (ref - cand) / ref if ref > 0 else 0.0
    drop_pts = ref - cand
    out = {"acc_ref": ref, "acc_cand": cand, "drop_relative": drop_rel,
           "drop_points": drop_pts, "mode": mode, "budget": budget,
           "lost": stats["b_ref_right_cand_wrong"], "gained": stats["c_ref_wrong_cand_right"],
           "n": stats["n"]}
    if budget is None:
        out["gated"] = False
        out["within"] = True
        return out
    out["gated"] = True
    out["within"] = (cand >= ref * (1 - budget)) if mode == "relative" else (cand >= ref - budget)
    return out
