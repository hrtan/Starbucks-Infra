#!/bin/bash
# 臂 F: qwen-image GPU 进化, speccompiler-clean.
# brood_planner OFF。每代 10 个 plan，broaden 加权：
#   broaden 4 / deepen 2 / simplify 2 / repair 1 / backtrack 1
# (多出的名额从 repair 和 backtrack 扣——E2 里这两个提出 19 次、被实现 0 次)
set -e
cd /mnt/workspace/tanhaoru_thr/speccompiler-clean
exec python3 -u -m speccomp.driver \
  --task examples/qwen_image/task_gpu.yaml \
  --run-dir /tmp/speccomp_runs/clean-broaden10-measfix \
  --generations 50 --n-children 10 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/clean_broaden10_measfix.log 2>&1
