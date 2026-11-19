#!/bin/bash
# Tier-1 (bit-exact) evolution run, unattended.
#
# Validates the harness on the stock seed first, then evolves. Re-running the
# same --run-dir resumes from the last completed generation, so a crash costs
# one generation rather than the night; this wrapper restarts up to RETRIES
# times for that reason.
set -uo pipefail

ROOT=/mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler
TASK=examples/h3_video/task.yaml
RUN=${RUN:-examples/h3_video/results/t1-bitexact}
GENS=${GENS:-20}
CHILDREN=${CHILDREN:-5}
TOPK=${TOPK:-3}
WORKERS=${WORKERS:-2}
RETRIES=${RETRIES:-6}
LOG=${LOG:-/tmp/h3-t1.log}

cd "$ROOT" || exit 1

# A leftover engine holds ~116 GiB and would make every candidate fail to load.
free_gpu() {
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$pids" ] && { echo "freeing GPU, killing: $pids"; kill -9 $pids 2>/dev/null; sleep 10; }
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
}

echo "=== $(date -Is) preflight"
free_gpu

if [ ! -s examples/h3_video/taskdata/reference.json ]; then
  echo "FATAL: taskdata/reference.json missing — run make_refdata.py first" >&2
  exit 1
fi

if [ "${SKIP_CHECK:-0}" != "1" ]; then
  echo "=== $(date -Is) grading the stock seed (--check); expect ~1.00x"
  python3 -u -m speccomp.driver --task "$TASK" \
      --run-dir "${RUN}-check" --check >> "$LOG" 2>&1
  rc=$?
  echo "=== check exit $rc"
  if [ $rc -ne 0 ]; then
    echo "FATAL: --check failed; not starting the run. See $LOG" >&2
    exit 1
  fi
  free_gpu
fi

for attempt in $(seq 1 "$RETRIES"); do
  echo "=== $(date -Is) driver attempt $attempt/$RETRIES"
  python3 -u -m speccomp.driver \
      --task "$TASK" --run-dir "$RUN" \
      --generations "$GENS" --n-children "$CHILDREN" \
      --top-k "$TOPK" --workers "$WORKERS" >> "$LOG" 2>&1
  rc=$?
  echo "=== $(date -Is) driver exit $rc"
  [ $rc -eq 0 ] && { echo "run finished"; break; }
  free_gpu
  sleep 30
done

echo "=== $(date -Is) done; last status:"
tail -3 "$RUN/status.txt" 2>/dev/null
