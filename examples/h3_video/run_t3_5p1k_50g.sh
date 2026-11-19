#!/bin/bash
# Tier-3 (quality budget) evolution for h3_video.
# 50 gens, 5 plans/generation -> top-2 implement (judge picks 1, one unbiased
# control slot per generation). control_slots=1 puts the control arm on every
# generation so the judge cannot monopolise the only implement slot; it is the
# fix for the no-op loop where the judge kept selecting the same undoable
# direction. All sub-sessions on claude-opus-5 (opus5 settings, xhigh).
#
# plateau_generations is raised so the run goes the full 50 generations
# (default 6 stopped the tier-1 run at gen 10). Frozen into config.yaml at
# creation, so a resume needs no override.
set -uo pipefail

ROOT=/mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler
RUN=${RUN:-examples/h3_video/results/t3-opus5-5p1k-50g}
GENS=${GENS:-50}
CHILDREN=${CHILDREN:-5}
TOPK=${TOPK:-2}
WORKERS=${WORKERS:-2}
LOG=${LOG:-/tmp/h3-t3-5p1k-50g.log}

cd "$ROOT" || exit 1

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tr -dc '0-9')
if [ -n "$used" ] && [ "$used" -gt 2048 ]; then
  echo "FATAL: GPU not free ($used MiB in use)" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  exit 1
fi

if [ ! -s examples/h3_video/taskdata/reference.json ]; then
  echo "FATAL: taskdata/reference.json missing — rebuild with make_refdata.py" >&2
  exit 1
fi

exec python3 -u -m speccomp.driver \
    --task examples/h3_video/task.yaml \
    --run-dir "$RUN" \
    --generations "$GENS" --n-children "$CHILDREN" --top-k "$TOPK" --workers "$WORKERS" \
    --implement-timeout 9000 \
    spec.control_slots=1 \
    spec.plateau_generations=1000 \
    >> "$LOG" 2>&1