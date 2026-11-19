#!/usr/bin/env python3
"""量化 GPU 计时噪声: 决定 repetitions 和 min_gain 门槛该设多少。"""
import os, statistics, time
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
import torch, numpy as np
from diffusers import QwenImage21Pipeline
pipe = QwenImage21Pipeline.from_pretrained("/tmp/speccomp_models/Qwen-Image-2.1",
                                           dtype=torch.bfloat16).to("cuda")
P="a red apple on a wooden table, studio lighting"
def gen(w,h,s):
    g=torch.Generator(device="cpu").manual_seed(1000000)
    torch.cuda.synchronize(); t=time.perf_counter()
    pipe(prompt=P,height=h,width=w,num_inference_steps=s,generator=g,output_type="pil")
    torch.cuda.synchronize(); return time.perf_counter()-t
N=12
print(f"{'shape':<18}{'中位数':>9}{'最小':>8}{'最大':>8}{'标准差':>9}{'变异系数':>9}{'N=3中位数的抖动':>16}")
print('-'*80)
for w,h,s in [(768,768,8),(1024,1024,4),(1024,1024,8),(1024,1024,20),(512,512,20),(1312,1312,20)]:
    gen(w,h,s)                                  # warmup
    ts=[gen(w,h,s) for _ in range(N)]
    med=statistics.median(ts); sd=statistics.stdev(ts)
    # 模拟 reps=3 时"3 次取中位数"的抖动
    meds3=[statistics.median(ts[i:i+3]) for i in range(0,N-2,3)]
    jitter=(max(meds3)-min(meds3))/med*100
    print(f"{w}x{h}_s{s:<6}{med:>8.3f}s{min(ts):>7.3f}s{max(ts):>7.3f}s{sd:>8.4f}s{sd/med*100:>8.2f}%{jitter:>14.2f}%",flush=True)
