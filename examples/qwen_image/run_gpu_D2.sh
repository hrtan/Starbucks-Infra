#!/bin/bash
# 臂 D2: 还原臂 D 的搜索配置，跑到底。
#   brood_planner OFF，5 个 plan，配比 deepen/broaden/repair/simplify/backtrack 各 1
#   top-k 1，workers 1，num-parents 1
# 与臂 D 的唯一差别：grader 用新测量协议（烧一个冷 block + 3 对取比值中位）。
set -e
cd /mnt/workspace/tanhaoru_thr/speccompiler-clean
exec python3 -u -m speccomp.driver \
  --task examples/qwen_image/task_gpu.yaml \
  --run-dir /tmp/speccomp_runs/clean-D2 \
  --generations 50 --n-children 5 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/clean_D2.log 2>&1
