#!/bin/bash
# Tier-3 Qwen-Image-2.1 evolution: 50 generations, 5 plans -> 1 implement, opus.
# The user asked for: 5 plans per gen, pick 1 to implement, 50 gens, opus backend.
set -e
cd /mnt/workspace/tanhaoru_thr/agentcompiler/speccompiler

python3 -u -m speccomp.driver \
  --task examples/qwen_image/task.yaml \
  --run-dir /tmp/speccomp_runs/qwen-image-t3 \
  --generations 50 --n-children 5 --top-k 1 --workers 1 --num-parents 1 \
  >> /tmp/qwen_image_t3.log 2>&1