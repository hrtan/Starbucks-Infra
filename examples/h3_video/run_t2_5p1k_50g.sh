#!/bin/bash
# Tier-2 (artifact-exact) evolution for h3_video.
# 50 gens, 5 plans/generation -> top-1 implement (matches the 5-brood mutations
# in task.yaml: 2 deepen, 1 broaden, 1 repair, 1 simplify).
# All sub-sessions on claude-opus-5 (settings_opus5.json, xhigh).
#
# spec.plateau_generations is raised so the run goes the full 50 generations:
# the default 6 stopped the tier-1 run at gen 10 because best only moved
# 0.987 -> 1.007 (below min_gain 0.04). It is frozen into the run's config.yaml
# at creation, so a resume needs no override.
set -uo pipefail

ROOT=/mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler
RUN=${RUN:-examples/h3_video/results/t2-opus5-5p1k-50g}
GENS=${GENS:-50}
CHILDREN=${CHILDREN:-5}
TOPK=${TOPK:-1}
WORKERS=${WORKERS:-2}
LOG=${LOG:-/tmp/h3-t2-5p1k-50g.log}

cd "$ROOT" || exit 1

# Refuse to start over a busy GPU; a leftover engine holds ~116 GiB and would
# corrupt every timing. We do NOT blanket-kill: reaping is by explicit PID.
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
    spec.plateau_generations=1000 \
    >> "$LOG" 2>&1