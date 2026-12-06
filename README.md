<h1 align="center">☕ Starbucks-Infra</h1>

<p align="center"><b>One coffee. Up to 400× faster inference.</b></p>
<p align="center"><sub>Your personal infra engineer — any model × any device × any inference framework</sub></p>

<p align="center"><sub>🎓 Built by a team from HKU · CUHK · Tsinghua · MIT and other institutions</sub></p>

<p align="center"><sub><a href="README.zh-CN.md">简体中文</a> · <b>English</b></sub></p>

<p align="center">
  <a href="#evolution-results">Results</a> ·
  <a href="#running-it-all-delegated-to-an-agent">Running it</a> ·
  <a href="#building-your-own-acceleration-example">Build your own example</a> ·
  <a href="#docs">Docs</a>
</p>

**Starbucks-Infra** is a **harness system built on top of
Claude Code**. Its mission: **systematically accelerate inference for any model ×
framework × device combination you run, at minimal cost** — vLLM, llama.cpp, diffusers, MLX, 
or a custom model inference package can all be the target. It organizes cheap LLM agents into a
generational evolution loop, scored solely on **measured wall-clock speedup**. The
mainline is **lossless** (output tokens unchanged); **lossy** evolution within a quality
budget is also supported (success rate / accuracy / perceptual metrics stay within budget).

**Our position differs from most infra work**: we don't focus on designing or accelerating
individual kernels or local components — we've found that pushing a local optimization to
its limit often yields almost no speedup once it's back in the full system, and can even
drag it down (the bottleneck simply isn't there, or the gain gets eaten by dispatch,
synchronization, and layout-conversion overhead). What we do is **system-level,
measurement-driven specialization**: first measure exactly where this machine, this model,
this workload spends its time, then attack only what sits on the critical path. The goal
is to give everyone **their own infra engineer** — for the cost of one Starbucks,
accelerate **any model + any device + any inference framework**. We don't rely on
expensive LLMs like Claude or OpenAI — the cheapest models at current pricing
(**qwen-3.8-flash / qwen4-35B-A3B / DeepSeek-v4.1-Flash**, etc.) are all you need. 

## Evolution results (with DeepSeek-v4.1-Flash as backend claude-code llm)

Split by domain; within each domain, **lossless/near-lossless** and **lossy (quality-budget)**
results are kept separate. Units in "Before → After" are unified: **Robotics = episode
inference time, LLM = tok/s, content generation = time per video/image** (stock → champion,
representative shape; the headline speedup is the geomean over all scored shapes; derived
values are marked ≈, see footnotes).

**The equivalence contract has three tiers** (the "lossless / near-lossless / lossy" labels
in the tables come from these):

- **tier-1 · bit-exact raw outputs**: raw outputs such as logits must match bit-for-bit —
  the strictest tier. In practice, even the same model on the same machine often disagrees
  with itself across two runs because of floating-point error, so the framework keeps a
  tiny tolerance (1e-4) and measures the engine's self-noise first.
- **tier-2 · decode-exact artifacts (the lossless mainline)**: only the delivered artifact
  matters — identical token IDs, identical pixel values, identical action bytes. As long as
  the output bits don't change, the underlying computation is free to change. This tier
  also requires **measuring the machine's inference noise up front** to confirm the stock
  engine is reproducible.
- **tier-3 · quality budget (lossy)**: outputs may change, but a set of **hard benchmark
  problems** guards quality — success rate / accuracy / perceptual metrics must not fall
  outside the budget (e.g., LIBERO success-rate drop ≤5 points, zero MMLU loss). The
  biggest speedups come from this tier.

### 🤖 Robotics

**Lossless (`token_exact`: bit-identical outputs)**

| Model | Device | Framework | Speedup | Before → After (measured) | Version | Trajectory / champion download |
|---|---|---|---|---|---|---|
| LingBot-VA (LIBERO-Long video-action world model) | GB200 | `wan_va` (PyTorch DiT) | **8.77×** (reached in 5 gens) | episode inference: ≈197 s → ≈22 s⁵ | v3 | TODO |
| FastWAM (LIBERO world-action model) | GB200 | `fastwam` (PyTorch MoT) | **2.57×** | episode inference: 1.82 s → ≈0.70 s⁵ | v3 | TODO |

**Lossy (tier-3: LIBERO success-rate budget, graded on real rollouts)**

| Model | Device | Framework | Speedup | Before → After (measured) | Version | Trajectory / champion download |
|---|---|---|---|---|---|---|
| LingBot-VA (LIBERO-Long) | GB200 | `wan_va` | **400.6×** (gen 48, 494 calls) | episode inference: 285.1 s → 0.71 s¹ | v3 | TODO |
| FastWAM (LIBERO-10) | GB200 | `fastwam` | **6.75×** (gated SR 100% → 100%⁶) | episode inference: 1.82 s → 0.27 s | v4 | TODO |

### 💬 LLM

**Lossless / near-lossless**

| Model | Device | Framework | Speedup | Before → After (measured) | Version | Trajectory / champion download |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | ARM CPU (NVIDIA Grace, 1 thread) | llama.cpp | **3.05×** | 4.6 → 16.0 tok/s (b1) | v2 | TODO |
| Qwen2.5-0.5B | ARM CPU (NVIDIA Grace, 1 thread) | llama.cpp | **2.45×**² | 10.7 → 38.3 tok/s (b1 long generation) | v2 | TODO |
| Ling-Tiny-3 (8B-MoE) | Macbook Air M5 | Metal + MLX | **3×** | 50 → 160 tok/s | v2 | TODO |
| Qwen3.8-Flash-Next (NVFP4) | GB200 | vLLM 0.32 | **1.13×** (fully lossless) | 4k prefill: ≈8.5k → 10.2k tok/s (1.20×)<br>16k decode: ≈343 → 397 tok/s (1.16×) | v3 | TODO |

**Lossy (accuracy budget)**

| Model | Device | Framework | Speedup | Before → After (measured) | Version | Trajectory / champion download |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | ARM CPU (NVIDIA Grace, 1 thread) | llama.cpp | **4.45×**³ (accuracy 100%) | 2.7 → 12.3 tok/s (b1) | v3 | TODO |
| Qwen2.5-0.5B | ARM CPU (NVIDIA Grace, 1 thread) | llama.cpp | **3.64×** (MMLU budget 0%, lossless in practice) | 3.1 → 10.7 tok/s (b1) | v2 | TODO |

### 🎬 Content generation

**Lossy (step-degradation / perceptual budget)**

| Model | Device | Framework | Speedup | Before → After (measured) | Version | Trajectory / champion download |
|---|---|---|---|---|---|---|
| MiniMax-H3 (SOTA 4-step deployment, video+audio) | GB200 | vLLM-Omni + FastH3-VSA | **22.2×** vs original stock⁴ | 1344×768 12s video: 566 s → 25.5 s | v3 | TODO |
| Qwen-Image-2.1 | GB200 | diffusers | **3.04×** (LPIPS + CLIP perceptual budget) | 1024² 20-step image: 1.67 s → 0.44 s | v3 | TODO |

<sub>
¹ Episode inference time (simulator excluded), equivalent to 12.5 s → 31 ms per chunk;
gate: LIBERO-Long success-rate drop ≤5 points (measured 85%→85%, 90%→100%).
Generalization: on libero_10 the 400× champion gains +1 pt; on libero_90 (partly OOD)
the 347× champion is best (−1.0 pt) while 400× drops 3.7 pt. Champion package:
`examples/lingbot_va_quality/champions/400x/`.<br>
² Decode-step geomean metric; end-to-end paired re-measurement ≈2.0×.<br>
³ Stacked evolution: seeded from the v2 lossless champion (2.45×); accuracy-gate budget 5%,
measured 100%.<br>
⁴ The seed already includes 4-step distillation + VSA (566 s → 39.9 s); evolution adds
another **1.56×** on top of the SOTA seed (39.9 s → 25.5 s), 22.2× vs the original stock
in total.<br>
⁵ Derived values: lossless runs are scored per generation request / action chunk; episode
times are converted from measured per-chunk times — LingBot-VA uses the LIBERO-Long average
of 22.85 chunks/ep (914 chunks / 40 ep); FastWAM scales the tier-3 measured stock episode
(1.82 s) by the chunk-time ratio (39/101).<br>
⁶ The gate only checks LIBERO-10 tasks {3,5} × 20 eps (100%/100% in-gate); full 40-task
LIBERO: 95.60% vs stock 96.70% (−1.10 pt), LIBERO-Pro2.0 −0.3 pt. A perfect in-gate score
does not imply out-of-gate performance — pick the champion for your deployment distribution.
</sub>

---

> **How to read these numbers**: everything was measured on the reference machine (one
> GB200 / NVIDIA Grace ARM CPU). Speedups are hardware-specific — on a different machine
> the bottleneck moves, and so does the achievable multiplier; the only thing that
> transfers is the acceptance gate (the stock engine graded against itself ≈ 1.00×).
> **Lossless** = tier-2 `token_exact` (bit-identical outputs); **near-lossless** = the
> tier-1 tolerance gate (1e-4) or a tight budget against the seed's own output; **lossy** =
> tier-3 `quality_budget` (outputs may change within success-rate / RMSE / accuracy budgets).

### 📈 Evolution ladders (with DeepSeek-v4.1-Flash as backend claude-code llm)

Best-so-far speedup per generation, plotted from each run's own `progress.csv`. Click any
chart to open the full report with sources and paths.

<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-lingbot.svg" width="49%" alt="LingBot-VA: 49 generations to 400.6×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-fastwam.svg" width="49%" alt="FastWAM: lossless 16 gens + quality 40 gens to 6.75×"/></a>
</p>
<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-arm-cpu.svg" width="49%" alt="ARM-CPU decode: lossless tier-1, then easy gate 4.45× / MATH gate 2.47×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-qwen-image.svg" width="49%" alt="Qwen-Image: 50 generations to 3.04× under the LPIPS+CLIP gate"/></a>
</p>
<p align="center"><sub>Top-left LingBot-VA (49 gens → 400.6×) · top-right FastWAM (tier-2 16 gens + tier-3 40 gens → 6.75×) · bottom-left ARM-CPU decode (easy gate 4.45× / MATH strict gate 2.47×) · bottom-right Qwen-Image (50 gens → 3.04×).</sub></p>

## Running it (all delegated to an agent)

You don't need to read the install docs yourself. Install an agent with shell access
(Claude Code recommended) and paste the prompts below to it in order.

> **Plan & model advice**: the Aliyun Bailian agent plan (personal Pro tier) is recommended;
> Zhipu is an option; Claude / OpenAI if your budget allows; ByteDance plans are not
> recommended (poor stability). Use **Qwen4-max-class models at the highest reasoning
> effort (xhigh/max) for environment building**; switch **evolution sub-sessions** to cheap
> models like DeepSeek-Flash (also at max effort).

### ① Build the framework environment

The framework environment = the framework itself (Python ≥3.11 + git + uv + Claude CLI +
framework venv), shared by all tasks. All install clues live in [`SETUP.md`](SETUP.md).
Tell your agent:

> There is an RSI system in `<repo path>`. First take a look at what it is. Then follow the
> clues in SETUP.md to configure the environment on this machine so the system runs
> correctly. Note: the original system was installed on a GB200 box, so you may need to
> adapt it to this machine.

### ② Build the example environment (and start evolving)

**Why does each task need its own example environment?** The framework only orchestrates
and grades; the engine being optimized (vLLM / diffusers / a custom package) and the model
weights don't live in the framework venv — they're too large to ship with the repo and are
hardware-specific (GPU arch / CUDA / torch ABI), so they must be rebuilt on your machine
per `examples/<case>/ENV.md`. More importantly, evolution needs **hot modification**: an
agent's changes must take effect inside the running engine, not through a reinstall.
That's what the example's two modification surfaces provide — a **Python overlay**
(import-time shadowing of upstream modules) + **CUDA kernels** (compiled by nvcc for the
local arch, loaded via ctypes). Building the example environment means wiring up this
interface and pointing the private grader at it.

Each example's `ENV.md` is its environment spec card (pinned versions, hardware gates,
asset sources, build/warm/verify commands); the generic process is in
[`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md). Tell your agent:

> This is the `<task, e.g. LingBot-VA>` task. Follow the clues in `examples/<case>/ENV.md`
> to set up the acceleration example for `<model>` on this machine's `<GPU model>`. Note:
> the original system was installed on a GB200, so some recorded timings may differ from
> this machine's results. Restore an example in which the RSI system can modify CUDA
> kernels + the Python overlay. Once it's built, start evolving: 20 generations in total,
> 5 plans and 2 implementations per generation, all early-stopping disabled, and the
> contract set to token-exact. Use `<xxx_deepseek.json>` — note: only the sub-sessions use
> this model (a local backend-LLM swap); leave the outer session's model configuration
> untouched.

Before evolution starts, the agent must pass the **acceptance gate**: `driver --check`
grades the stock engine against itself and must read ≈1.00× — that's what makes the
environment self-consistent (this step costs no tokens). Once running: watch progress with
`tail -f <run_dir>/status.txt`; stop = interrupt the process; resume = re-run against the
same `--run-dir`; extract champions with `examples/extract_champion.py`.

## Building your own acceleration example

Want to accelerate your own infra? An example is five things (copy the structure of
[`examples/lingbot_va/`](examples/lingbot_va/) or [`examples/fastwam/`](examples/fastwam/)):

1. **`seed/`** — the starting git repo: an overlay finder (shadows the target engine
   package) + an empty `overlay/` (Python/Triton surface) + `kernels/` (CUDA/C++ surface)
   + `bench.py`, a local A/B harness;
2. **`grader/`** — the private grader: random prompt draws, a token-level quality gate,
   A-B-A paired timing, geomean speedup (hidden from the agents);
3. **`taskdata/`** — the private prompt pool + frozen stock reference digests (generated
   by `make_refdata.py`);
4. **`task.yaml`** — the contract (`equivalence: token_exact`), scored/off-spec shapes,
   grader args, audit & watchdog, sentinels, sub-session model config;
5. **`ENV.md` + lock file** — the environment spec card, so anyone (or any agent) can
   rebuild it on any machine.

**Choosing a contract**: lossless `token_exact` has the hardest gate and the cheapest
grading (sha256 comparison) — good for getting started; lossy `quality_budget` needs a real
quality metric (LIBERO success rate, benchmark accuracy, …) and costs more to grade, but
unlocks the big levers — fewer steps / quantization / caching. The 400× above came from
lossy evolution within a success-rate budget. We recommend that the task data and grader test cases be sufficiently diverse and cover a wide range of input and output lengths. This will help prevent overfitting during speed optimization and accurately assess whether the Quality Gate has been compromised.

Tell your agent to build your own evolving example:

> I want to losslessly accelerate `<model>` on `<device>` running `<inference
> framework/engine>`. Following the structure of `examples/lingbot_va/`, build a new
> acceleration example under `examples/<my_case>/`: set up the engine environment per the
> ENV.md conventions and write its spec card; build the two hot-modification surfaces in
> seed/ (Python overlay + CUDA kernels; shapes they don't cover must fall back to the
> stock path); write the private grader (random prompts, token-exact quality gate, A-B-A
> paired timing); freeze the stock references with make_refdata.py; write task.yaml
> (token_exact contract, off-spec shapes, audit). Acceptance criterion: `driver --check`
> reads ≈1.00×. Once it passes, start evolving: 20 generations, 5 plans + 2 implementations
> per generation, all early-stopping disabled, sub-sessions on `<settings.json>`. We recommend
> that the task data and grader test cases be sufficiently diverse and cover a wide range
> of input and output lengths. This will help prevent overfitting during speed optimization
> and accurately assess whether the Quality Gate has been compromised.

## Docs

| Doc | Scope |
|---|---|
| [`SETUP.md`](SETUP.md) | Framework environment setup (written for agents) |
| [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md) | Generic engine-environment runbook + pitfall catalog |
| `examples/<case>/ENV.md` / `README.md` | Per-task environment card / workload & contract |
| [`报告/Bayesian-RSI-推理系统加速.html`](报告/Bayesian-RSI-推理系统加速.html) | Full report: measured results, evolution ladders, engineering design |
