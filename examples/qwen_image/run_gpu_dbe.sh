#!/bin/bash
# 臂 G: qwen-image GPU 进化, speccompiler-clean.
# brood_planner OFF。每代 10 个 plan，只用三个策略，比例 2:2:1：
#   deepen 4 / broaden 4 / explore 2
# 测量协议：烧一个冷 block + 3 对 cand/ref 取比值中位数（measure_pairs: 3）。
# 排序公式未改动（用户选择只改配比）。
set -e
cd /mnt/workspace/tanhaoru_thr/speccompiler-clean
exec python3 -u -m speccomp.driver \
  --task examples/qwen_image/task_gpu.yaml \
  --run-dir /tmp/speccomp_runs/clean-dbe \
  --generations 50 --n-children 10 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/clean_dbe.log 2>&1
