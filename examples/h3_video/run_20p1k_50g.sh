#!/bin/bash
# 50-gen tier-1 (bit-exact) evolution for h3_video.
# Per generation: 20 plans -> judge -> gates -> implement the SINGLE best (top-k 1).
# all sub-sessions on claude-opus-5 (settings_opus5.json; xhigh).
# Re-running the same --run-dir resumes from the last completed generation.
set -uo pipefail

ROOT=/mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler
RUN=${RUN:-examples/h3_video/results/t1-bitexact-opus5-20p1k-50g}
GENS=${GENS:-50}
CHILDREN=${CHILDREN:-20}
TOPK=${TOPK:-1}
WORKERS=${WORKERS:-2}
LOG=${LOG:-/tmp/h3-t1-20p1k-50g.log}

cd "$ROOT" || exit 1

# Only check that the device is free and the references exist. We do NOT
# blanket-kill GPU processes here; a leftover engine must be reaped by its
# own PID (see README "leaked engine child").
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tr -dc '0-9')
if [ -n "$used" ] && [ "$used" -gt 2048 ]; then
  echo "FATAL: GPU not free ($used MiB in use); clear it before starting" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  exit 1
fi

if [ ! -s examples/h3_video/taskdata/reference.json ]; then
  echo "FATAL: taskdata/reference.json missing — run make_refdata.py first" >&2
  exit 1
fi

exec python3 -u -m speccomp.driver \
    --task examples/h3_video/task.yaml \
    --run-dir "$RUN" \
    --generations "$GENS" --n-children "$CHILDREN" \
    --top-k "$TOPK" --workers "$WORKERS" \
    --implement-timeout 9000 \
    >> "$LOG" 2>&1