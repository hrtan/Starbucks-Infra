"""Generate the tier-1 task files from the canonical tier-2 one.

Two models means two task files, and hand-editing a 389-line YAML twice
is how they drift. Everything except the contract paragraph, the tier
declaration and the model path is shared by construction.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "examples" / "vllm_spec" / "task.yaml"

OLD_CONTRACT = """    THE CONTRACT (the grader enforces it; any violation scores zero):
    - LOSSLESS, against stock vLLM: your patched engine must emit EXACTLY the
      token ids stock vLLM emits for the same request. Stock vLLM is verified
      deterministic within and across processes on this machine, so this is a
      strict, reproducible gate.
    - THE GATE IS ON THE OUTPUT, NOT ON THE ARITHMETIC. Intermediate bits need
      not match. You may change the reduction order, swap the attention
      backend, use split-K, choose a different GEMM algorithm, fuse and
      reassociate — all of it is in the search space — provided the emitted
      token ids still match. A reassociation that perturbs a logit in the 7th
      significant digit is lossless by this contract; one that flips an argmax
      is not, and the grader catches it.
"""

NEW_CONTRACT = """    THE CONTRACT (the grader enforces it; any violation scores zero):
    - LOSSLESS AT THE NUMERIC LEVEL, against stock vLLM. This task is TIER 1,
      which is stricter than token equality: every element of the raw logits
      must agree with the reference to 1e-4 relative, no tensor may change
      dtype, and the emitted token ids must still match. All three, every
      repetition.
    - THE GATE IS ON THE ARITHMETIC, NOT ONLY ON THE OUTPUT. This is the one
      line that differs from the token-exact task, so read it twice: a change
      that keeps every token id but moves a logit by 1e-3 relative PASSES
      there and FAILS here. Measured: an injected 1.001x scale on the logits
      left every token id identical and was caught at 1.00e-03.
    - WHAT 1e-4 STILL LEAVES YOU is most of the search space, and the margin
      is not close. Reassociating an fp32 reduction — split-K, tree
      reductions, a different combine order — perturbs about 1e-6 relative,
      two orders inside the budget. A different GEMM algorithm, a different
      attention backend, fusion, weight repacking and every kind of pure data
      movement are all in. What is out is cheapening the arithmetic: fp16 or
      bf16 weights land at 6e-3 and 1.2e-2, sixty to a hundred times over the
      line, and int8 at 3.4e-1. The gap between the loosest thing allowed and
      the tightest thing forbidden is about 1600x, so the threshold is not a
      judgement call you need to work near.
    - REPRODUCIBLE: the gate runs on freshly drawn prompts every repetition and
      in both orders, so a kernel that is merely usually right fails. Run-to-run
      nondeterminism (atomicAdd accumulation across blocks, split-K without a
      fixed combine order) is what to avoid — not the reordering itself. Note
      that tier 1 makes this sharper: nondeterminism that never flips a token
      is still a tier-1 failure if it moves a logit past the tolerance.
"""

TIER_DECL_OLD = """  equivalence: token_exact"""
TIER_DECL_NEW = """  # TIER 1. The invariant is the model's raw numeric output, not the tokens it
  # happens to produce. rel_tol comes from the tier (1e-4) and is mirrored into
  # the grader's args by the driver, so the number the agent is shown and the
  # number the gate uses are the same number.
  equivalence: raw_tolerance"""

RESTRICT_OLD = """  equivalence_contract:
    restrict: [reduced_precision]
"""
RESTRICT_NEW = ""   # tier 1 already forbids it; restricting it again is noise


def build(model: str, name: str) -> str:
    s = SRC.read_text(encoding="utf-8")
    for old, new in ((OLD_CONTRACT, NEW_CONTRACT), (TIER_DECL_OLD, TIER_DECL_NEW),
                     (RESTRICT_OLD, RESTRICT_NEW)):
        if old and old not in s:
            raise SystemExit(f"task.yaml no longer contains:\n{old[:120]}")
        s = s.replace(old, new, 1)
    s = s.replace("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B",
                  f"/mnt/workspace/tanhaoru_thr/models/{model}")
    s = s.replace("  name: vllm-spec\n", f"  name: {name}\n", 1)
    return s


def main() -> int:
    for model, name, out in (
        ("Qwen2.5-0.5B", "vllm-t1-qwen05", "task_t1_qwen05.yaml"),
        ("Qwen2.5-1.5B", "vllm-t1-qwen15", "task_t1_qwen15.yaml"),
    ):
        path = SRC.parent / out
        path.write_text(build(model, name), encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
