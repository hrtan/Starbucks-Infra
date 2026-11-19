# The seed: stock vLLM-Omni, nothing shadowed

`SCENARIOS` in `bench.py` mirrors the six scored shapes in `task.yaml`
(resolution, duration, aspect, and a STEP LADDER 6 -> 50); if you change the
shapes there, change them here too.

The step count is a resource you may spend, not a condition you must honour.
`FLOOR_STEPS` beside `SCENARIOS` is the declared quality budget for each
scenario: your output must be no further from the 50-step gold than stock at
that floor is. A 50-step scenario with floor 16 is asking for 16-step quality
delivered at whatever speed you can manage — adaptive step/block caching,
sparse attention, reduced precision and a cheaper solver are all in scope and
are priced by that gate, not refused for "skipping work".

`h3spec/overlay/` is empty, so every `vllm_omni.*` and `vllm.*` import resolves
to the installed package and this tree reproduces stock behaviour exactly.

To change something, copy the upstream file into `h3spec/overlay/` at the same
relative path and edit the copy:

    mkdir -p h3spec/overlay/vllm_omni/diffusion/models/minimax_h3
    cp /root/h3/.venv/lib/python3.12/site-packages/vllm_omni/diffusion/models/minimax_h3/denoise_loop.py \
       h3spec/overlay/vllm_omni/diffusion/models/minimax_h3/denoise_loop.py

Then check it:

    python3 bench.py                 # bit-exactness + timing vs stored stock answers
    python3 bench.py --scenario v448_4s_50step --reps 5   # one shape only

Use the engine interpreter, not the host python: the host's torch differs
from the engine's.

`bench.py` uses the local prompts in `refdata/prompts.json`. The grader uses a
private pool you cannot read, so tuning to these will not score.

## bench.py serialises on the GPU

One H3 is 115.6 GiB on a 185 GiB device, so only one process can hold the
model at a time. `bench.py` takes an exclusive flock on
`/tmp/h3_video_gpu.lock` — the same lock the grader takes — before it loads
anything, and prints `waiting for the GPU lock ...` while it waits. A wait of
several minutes is normal when another agent is benching or a candidate is
being graded; it is not a hang, and you do not need to build your own
free-memory poller.

`bench.py` also clears `PYTHONPATH` and forces `GLOO_SOCKET_IFNAME=lo` itself:
the host image points the first at a different torch and sets the second to
`bond1`, an interface this container does not have. You do not need to wrap it.
