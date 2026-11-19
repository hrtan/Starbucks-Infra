#!/bin/bash
# qwen-image GPU evolution on speccompiler-clean.
# brood_planner OFF (fixed 1/1/1/1/1 mix). Carries the _elements gate fix.
set -e
cd /mnt/workspace/tanhaoru_thr/speccompiler-clean
python3 -u -m speccomp.driver \
  --task examples/qwen_image/task_gpu.yaml \
  --run-dir /tmp/speccomp_runs/clean-gatefix \
  --generations 50 --n-children 5 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/clean_gatefix.log 2>&1
