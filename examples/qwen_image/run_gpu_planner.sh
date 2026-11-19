#!/bin/bash
# 臂 E2: qwen-image GPU 进化, speccompiler-clean.
# brood_planner ON (claude-opus-5 / xhigh) —— 与臂 C 同配置。
# 相对 C 的两处差别:
#   1. bayes/interceptor.py 的 _elements gate 修复
#   2. CLAUDE.md 新增 AGENT_SELF_KILL_RULE (禁止 pkill -f 自匹配)
set -e
cd /mnt/workspace/tanhaoru_thr/speccompiler-clean
exec python3 -u -m speccomp.driver \
  --task examples/qwen_image/task_gpu.yaml \
  --run-dir /tmp/speccomp_runs/clean-planner-e2 \
  --generations 50 --n-children 5 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/clean_planner_e2.log 2>&1
