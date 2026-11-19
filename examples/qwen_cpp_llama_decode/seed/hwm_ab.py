#!/usr/bin/env python3
"""[TAG_WEIGHT_ARENA_READ] falsification probe: peak RSS (VmHWM) and leg wall, for
the arena-read arm vs the map-then-copy parent arm, in SEPARATE processes (one .so,
two arms via SPEC_WEIGHTS_ARENA_READ). Reports the two numbers the plan's falsify
clause asks for: HWM delta (>=500 MiB below parent expected) and b1/b4 wall within
+/-0.5%. Run one process per (arm, shape); this driver forks them so no two engine
processes overlap in time (memory: concurrent probes contaminate bandwidth legs)."""
import os, subprocess, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = r'''
import os, sys, json, time, resource
sys.path.insert(0, %r)
from engine import LLMEngine
e = LLMEngine("/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B")
shape = os.environ["HWM_SHAPE"]
if shape == "b1_chat":
    prompts = [[1000 + (37*i) %% 150000 + 1 for i in range(224)]]
    n = 16
else:
    prompts = [[1000 + 7919*b + (37*i) %% 150000 + 1 for i in range(128)] for b in range(4)]
    n = 8
# one untimed warm, then a timed leg
e.generate(prompts, n, {"temperature":0.0,"ignore_eos":True})
best = 1e9
for _ in range(3):
    t = time.perf_counter()
    e.generate(prompts, n, {"temperature":0.0,"ignore_eos":True})
    best = min(best, time.perf_counter()-t)
hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # MiB
vmhwm = 0.0
for line in open("/proc/self/status"):
    if line.startswith("VmHWM:"):
        vmhwm = int(line.split()[1]) / 1024.0
print("HWMJSON" + json.dumps(dict(arm=os.environ["SPEC_WEIGHTS_ARENA_READ"], shape=shape,
      arena=e._weights_arena_read, placed=e._numa_placed, ru_hwm=hwm, vmhwm=vmhwm,
      leg_ms=best*1000.0)))
''' % (HERE,)

def run(arm, shape):
    env = dict(os.environ)
    env["SPEC_WEIGHTS_ARENA_READ"] = arm
    env["HWM_SHAPE"] = shape
    env["SPEC_THREADS"] = "1"
    p = subprocess.run([sys.executable, "-c", CHILD], env=env,
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("HWMJSON"):
            return json.loads(line[len("HWMJSON"):])
    print("no result for arm=%s shape=%s rc=%s" % (arm, shape, p.returncode))
    print(p.stderr[-2000:])
    return None

rows = []
for shape in ("b1_chat", "b4_batch"):
    for arm in ("0", "1"):        # 0 = map-then-copy parent, 1 = arena-read
        r = run(arm, shape)
        if r: rows.append(r)

print("\n%-6s %-9s %-6s %-9s %-11s %-11s" % ("arm","shape","arena","placed","VmHWM_MiB","leg_ms"))
for r in sorted(rows, key=lambda x:(x["shape"], x["arm"])):
    print("%-6s %-9s %-6s %-9s %-11.1f %-11.1f" % (r["arm"], r["shape"], r["arena"],
          r["placed"], r["vmhwm"], r["leg_ms"]))

by = {(r["shape"], r["arm"]): r for r in rows}
for shape in ("b1_chat", "b4_batch"):
    par = by.get((shape, "0")); ar = by.get((shape, "1"))
    if par and ar:
        dhwm = par["vmhwm"] - ar["vmhwm"]
        dwall = 100.0*(ar["leg_ms"] - par["leg_ms"])/par["leg_ms"]
        print("\n%s: arena-read vs parent  VmHWM %.1f MiB lower   leg %+.2f%%"
              % (shape, dhwm, dwall))
