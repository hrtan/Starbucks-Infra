# ENGINE_ENV — building an example's engine environment (generic runbook)

> Written for an agent harness with shell access. Each example that optimises
> an **external engine stack** (vLLM / vLLM-Omni / diffusers / llama.cpp …)
> ships an `ENV.md` spec card with its concrete versions and commands. This
> file is the shared process + the hard-won rules. Read the example's `ENV.md`
> for the values; follow the steps here.
>
> Scope: this covers the **engine** environment only. The framework venv
> (`uv sync` at repo root) and the per-case grader are separate; see the repo
> `SETUP.md`. Examples whose engine lives entirely in `seed/` (pure-Python or
> compiled-by-the-grader) need no engine venv — skip to their README.

## The four layers

| layer | who builds it | notes |
|---|---|---|
| framework venv | `uv sync --group dev` (repo root) | shared by all examples |
| grader venv | framework, from `grader/pyproject.toml` | never hand-build; declare every import it needs |
| **engine venv** | **you, per the example's ENV.md** | only when the optimised engine is an external stack |
| assets (weights, refs) | you, staged to local disk | too big to ship; ENV.md gives source + size |

**Decision rule:** engine written in `seed/` → no engine venv (grader venv +
`system_site_packages` suffices). Engine installed elsewhere (vLLM, etc.) →
build a dedicated engine venv, version-locked, and point
`grader.args.worker_python` / `bench_command` at it.

## The process (per example)

1. **Read the spec.** Open `examples/<case>/ENV.md` (and its README). Note the
   qualified version set, hardware gates, asset source, and the acceptance
   gate. Do not improvise versions.
2. **Check the hardware gates.** GPU arch / VRAM / driver / CUDA must match
   the ENV.md. A mismatch means re-qualification, not a forced install.
3. **Build the engine venv** on **local disk**, installing the example's
   pinned lock file where one is shipped (`uv pip install -r …lock.txt
   --torch-backend=auto`). Strip the host's `VIRTUAL_ENV`/`PYTHONPATH` first.
4. **Stage assets** (weights etc.) to local disk; parallel-copy off NAS.
5. **Wire `task.yaml`**: `worker_python`, `pipeline_dir`/`model_dir`,
   `spec.audit.upstream` (the engine site-packages the overlay diffs against).
6. **Warm runtime JIT caches** if the engine compiles/downloads kernels at
   runtime (flashinfer cubins, triton). The ENV.md says how. Cold caches
   masquerade as engine wedges.
7. **Verify with the acceptance gate** — usually `driver --check`, which must
   grade the stock seed at ~1.00x. This is the definition of "works". Do not
   proceed to evolution until it passes.
8. **Freeze.** If you changed any version, `pip freeze` the working engine
   venv back into the example's lock file and re-run the acceptance gate.

## Rules (each one was paid for)

- **Pin everything, and freeze the moment it works.** A version triple
  (vllm/vllm-omni/torch) is not enough — unpinned transitive deps drift between
  installs and can change behaviour. Ship a full `pip freeze` lock file; install
  from it. (h3's `janus` resolved to a 2-day-old release on a fresh install;
  the lock file removes that whole class of surprise.)
- **Engine venv ≠ grader venv ≠ framework venv.** The engine venv must carry
  its own ABI-matched torch; do not give it `--system-site-packages`. The
  grader venv is the opposite: it may inherit, but then **every** library it
  imports must be declared in `grader/pyproject.toml` or it will silently bind
  to an incompatible host copy (h3's torchaudio loaded `/opt/venv`'s, built for
  a different torch, and crashed the audio gate).
- **Strip `PYTHONPATH`/`VIRTUAL_ENV` for every engine/grader invocation.** The
  host image exports a `PYTHONPATH` at a different torch; it poisons imports
  and produces fake ABI errors. Prefix commands with
  `env -u VIRTUAL_ENV -u PYTHONPATH`.
- **Local disk for venv + weights.** Network-mounted imports and weight reads
  are 10–50× slower and can blow startup/request budgets.
- **The engine is readable, the answer key is not.** The engine site-packages
  are what agents optimise (open). `grader/`, `taskdata/`, `private/` are
  protected (deny rules + tripwire). Never install the engine into a protected
  path.
- **Grading needs an exclusive GPU.** Wall-clock scoring is only valid on an
  idle device; the framework serialises via `gpu_lock_path`. Don't co-run.
- **A "wedge" is not always a deadlock.** Before concluding the engine is
  broken, discriminate: cold JIT cache? gradual slowdown vs sudden hang?
  in-process vs subprocess? Use `py-spy dump` on the worker and watch GPU
  util+power (idle GPU + spinning thread = a blocked transfer, not compute).

## Measurements are hardware-specific — separate the gate from the numbers

**The reference hardware for every score in these docs is one GB200 (sm_100)
plus the reference CPU.** Anyone rebuilding elsewhere will get *different
timings and different achieved speedups*. Do not treat the numbers here as
portable guarantees. Keep two things strictly apart:

**Hardware-INDEPENDENT (the acceptance gate):**
- `--check` grades the **stock seed against itself** (candidate = reference =
  the same engine on the same box). It is a *relative* consistency check, so it
  should read **~1.00x on any hardware where the engine runs correctly**. This
  is the "does the env work" gate, and it transfers across machines.
- The quality *contract* (lossless tokens / RMSE-within-budget) is a property
  of the engine, not the hardware.

**Hardware-DEPENDENT (do not expect these to transfer):**
- **Absolute wall times** (e.g. "prefill_4k 0.41 s", "s256_8step 115 s") are
  specific to the reference GPU/CPU. A different device gives different times.
- **Achieved evolution speedups** (e.g. h3's 1.848x, qwen38's 1.106x) depend on
  where the bottleneck sits on *that* device. The same patch can yield a
  different ratio on different hardware — sometimes much smaller, sometimes
  the optimisation is irrelevant because the bottleneck moved.
- **Roofline floors / `min_gain` / noise margins** were tuned to the reference
  device's noise and headroom; re-check them on new hardware.

**Consequences when rebuilding on different hardware:**
1. **GPU arch is a hard gate, not a speed knob.** h3 / qwen38 use TRTLLM-gen
   attention cubins for **sm_100a** and `torch+cu130` wheels. On H100/A100
   (sm_90/sm_80) those kernels/wheels do not apply — you need a different
   attention backend / wheel set and must **re-qualify**, not just expect a
   slower number. The CPU examples (qwen_cpp_llama, qwen_image) are arch-
   portable but still time differently.
2. **Frozen quality references may need rebasing.** The reference tensors were
   generated on the reference hardware; a different device can produce
   numerically different stock output, so the RMSE gate can fail even for a
   correct engine. Verify reproducibility, then rebase with the example's
   `make_refdata.py` (see qwen_image ENV.md §4). This is expected, not a bug.
3. **Re-run `--check` after any hardware/version change.** ~1.00x confirms the
   env is self-consistent on *that* box; only then are evolution numbers from
   that box meaningful (and comparable only within that box).

## Pitfall catalog (cross-example)

| symptom | real cause | fix |
|---|---|---|
| first steps take tens of seconds, then `_EngineWedge` | cold flashinfer/triton JIT cache downloading kernels | warm once via the example's bench (ENV.md §warm) |
| worker hangs mid-schedule, GPU idle, orchestrator spins | engine postprocess D2H / stream bug (h3) | example-specific code fix, see its ENV.md/README |
| `ImportError`/`undefined symbol` on torch ops | host `PYTHONPATH` shadowing the venv torch | `env -u VIRTUAL_ENV -u PYTHONPATH` |
| grader dies on `import <lib>` after a long run | lib not declared in `grader/pyproject.toml`, inherited host copy incompatible | declare it so it pairs with the grader venv torch |
| `uv venv` refuses existing path | stale venv | add `--clear` |
| engine load ~45 min | weights read from NAS | stage to local disk |
| fresh install behaves differently from a known-good one | transitive version drift | install from the shipped lock file; re-freeze + re-qualify on any change |
| stock `--check` fails a quality/RMSE gate on a fresh rebuild, engine is reproducible | frozen references were made with a different engine build; tiny per-step drift accumulates with step count | verify reproducibility (same input → same sha256), then rebase references with the example's `make_refdata.py` (back up originals first). Don't guess transitive versions |
| a CPU example's `--check` takes ~an hour | each request spawns a fresh subprocess that reloads the weights (cgroup memory ceiling) | normal, not a wedge — check the worker child is actively computing (CPU%/RSS) before assuming a hang |

## What "reproducible" means here

An example is reproducible when, on a machine meeting its ENV.md hardware
gates, a fresh agent can: install the pinned engine set → stage assets → wire
task.yaml → warm caches → pass the acceptance gate (`--check` ~1.00x) **without
guessing any version or step**. The lock file + ENV.md + the in-repo code fixes
together are what make that true. If any step requires improvisation, the
ENV.md is incomplete — fix the doc, not just the machine.
