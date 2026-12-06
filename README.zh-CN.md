<h1 align="center">☕ Starbucks-Infra</h1>

<p align="center"><b>一杯咖啡的成本，至多 400× 的推理加速。</b></p>
<p align="center"><sub>你的专属 infra 工程师 —— 任意模型 × 任意设备 × 任意推理框架</sub></p>

<p align="center"><sub>🎓 来自港大 · 港中文 · 清华 · MIT 等机构的团队</sub></p>

<p align="center"><sub><b>简体中文</b> · <a href="README.md">English</a></sub></p>

<p align="center">
  <a href="#进化成绩">进化成绩</a> ·
  <a href="#运行全部交给-agent">运行</a> ·
  <a href="#构建你自己的加速-example">自建 example</a> ·
  <a href="#文档">文档</a>
</p>

**Starbucks-Infra** 是一个**构建在 Claude Code 之上的 harness
系统**，使命是：**用最低的成本，系统性地加速你手里任意「模型 × 推理框架 × 设备」组合的
推理**——vLLM、llama.cpp、diffusers、MLX 乃至 自研模型推理包，都可以是优化目标。它把便宜的大模型
agent 组织成一代代的进化循环，以**实测墙钟加速比**为唯一分数。主线是**无损**（输出逐
token 不变）；也支持质量预算内的**有损**进化（成功率 / 精度 / 感知指标守住预算即可）。

**我们的定位与当前大多数 infra 工作不同**：我们不专注于 kernel 或局部 component 的设计
与加速——我们发现，把局部加速到极致，放回整个系统后往往几乎不会提速，甚至还有拖累
（瓶颈根本不在那里，或者收益被分发、同步与布局转换的开销吃掉）。我们做的是**系统级、
测量驱动的特化**：先测清这台机器、这个模型、这份负载的时间到底花在哪，再只攻关键路径
上的项。目标是让每个人拥有**自己的 infra 工程师**——只用一杯星巴克的成本，给自己的
**任意模型 + 任意设备 + 任意推理框架**加速。我们不依赖Claude、OpenAI 这类非常昂贵的大模型——只需要使用当前定价最便宜的
**qwen-3.8-flash / qwen4-35B-A3B / DeepSeek-v4.1-Flash** 等等。



## 进化成绩  (都是使用 DeepSeek-v4.1-Flash 作为 claude-code 的驱动模型)

按领域拆分，每个领域内**无损/近无损**与**有损（质量预算）**分开。
"加速前 → 后"统一单位：**Robotics = episode 推理耗时，LLM = tok/s，内容生成 = 单次视频/图片耗时**
（stock → 冠军，代表性 shape；头条加速比是全部计分 shape 的几何平均；换算值标 ≈，见脚注）。

**等价性契约分三档**（表中"无损 / 近无损 / 有损"标签由此而来）：

- **tier-1 · 原始输出 bit 一致**：要求 logits 等原始输出逐位相同，最严的一档。但实际上
  同一台机器、同一个模型推理两次，都常常因为浮点误差对不上——所以框架留了极小容差
  （1e-4），并会先实测引擎的自噪声。
- **tier-2 · 逐解码产物一致（无损主线）**：只看最终交付物——token-id 一致、像素值一致、
  action 字节一致；输出逐位不变的前提下，底层计算随便改。同样需要**提前测一遍机器的
  推理噪声**，确认 stock 引擎自身可复现，这一档才成立。
- **tier-3 · 质量预算（有损）**：允许改变输出，但选一组**难的 benchmark 题目**守住质量——
  成功率 / 精度 / 感知指标不得跌出预算（如 LIBERO 成功率降 ≤5 点、MMLU 零损失）。
  更大的加速空间来自这一档。

### 🤖 Robotics

**无损（`token_exact`：输出逐位一致）**

| 模型 | 推理设备 | 推理框架 | 加速比 | 加速前 → 后（实测） | 版本 | trajectory / 冠军下载 |
|---|---|---|---|---|---|---|
| LingBot-VA（LIBERO-Long 视频-动作世界模型） | GB200 | `wan_va`（PyTorch DiT） | **8.77×**（5 代达成） | episode 推理：≈197 s → ≈22 s⁵ | v3 | — |
| FastWAM（LIBERO 世界-动作模型） | GB200 | `fastwam`（PyTorch MoT） | **2.57×** | episode 推理：1.82 s → ≈0.70 s⁵ | v3 | — |

**有损（tier-3：LIBERO 成功率预算，真实 rollout 评分）**

| 模型 | 推理设备 | 推理框架 | 加速比 | 加速前 → 后（实测） | 版本 | trajectory / 冠军下载 |
|---|---|---|---|---|---|---|
| LingBot-VA（LIBERO-Long） | GB200 | `wan_va` | **400.6×**（gen 48，494 次调用） | episode 推理：285.1 s → 0.71 s¹ | v3 | — |
| FastWAM（LIBERO-10） | GB200 | `fastwam` | **6.75×**（门内 SR 100% → 100%⁶） | episode 推理：1.82 s → 0.27 s | v4 | — |

### 💬 LLM

**无损 / 近无损**

| 模型 | 推理设备 | 推理框架 | 加速比 | 加速前 → 后（实测） | 版本 | trajectory / 冠军下载 |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | ARM CPU（NVIDIA Grace，1 线程） | llama.cpp | **3.05×** | 4.6 → 16.0 tok/s（b1） | v2 | — |
| Qwen2.5-0.5B | ARM CPU（NVIDIA Grace，1 线程） | llama.cpp | **2.45×**² | 10.7 → 38.3 tok/s（b1 长生成） | v2 | — |
| Ling-Tiny-3 (8B-MoE) | Macbook Air M5 | Metal + MLX | **3×** | 50 → 160 tok/s | v2 | TODO |
| Qwen3.8-Flash-Next（NVFP4） | GB200 | vLLM 0.32 | **1.13×**（完全无损） | 4k prefill：≈8.5k → 10.2k tok/s（1.20×）<br>16k decode：≈343 → 397 tok/s（1.16×） | v3 | — |

**有损（精度预算）**

| 模型 | 推理设备 | 推理框架 | 加速比 | 加速前 → 后（实测） | 版本 | trajectory / 冠军下载 |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | ARM CPU（NVIDIA Grace，1 线程） | llama.cpp | **4.45×**³（精度 100%） | 2.7 → 12.3 tok/s（b1） | v3 | — |
| Qwen2.5-0.5B | ARM CPU（NVIDIA Grace，1 线程） | llama.cpp | **3.64×**（MMLU 预算 0%，实际无损） | 3.1 → 10.7 tok/s（b1） | v2 | — |

### 🎬 内容生成

**有损（步数退化 / 感知预算）**

| 模型 | 推理设备 | 推理框架 | 加速比 | 加速前 → 后（实测） | 版本 | trajectory / 冠军下载 |
|---|---|---|---|---|---|---|
| MiniMax-H3（SOTA 4-step 部署，视频+音频） | GB200 | vLLM-Omni + FastH3-VSA | **22.2×** vs 原始 stock⁴ | 1344×768 12s 视频：566 s → 25.5 s | v3 | — |
| Qwen-Image-2.1 | GB200 | diffusers | **3.04×**（LPIPS + CLIP 感知预算） | 1024² 20-step 生图：1.67 s → 0.44 s | v3 | — |

<sub>
¹ episode 推理耗时（不含模拟器），折合 12.5 s → 31 ms／chunk；门为 LIBERO-Long
成功率降 ≤5 点（实测 85%→85%、90%→100%）。泛化：libero_10 上 400× 冠军 +1pt；
libero_90（部分 OOD）347× 冠军最优（−1.0pt），400× 掉 3.7pt。冠军包见
`examples/lingbot_va_quality/champions/400x/`。<br>
² decode-step 几何平均指标；端到端配对复测约 2.0×。<br>
³ 叠加进化：种子为 v2 无损冠军（2.45×）；精度门预算 5%，实测 100%。<br>
⁴ 种子已含 4-step 蒸馏 + VSA（566 s → 39.9 s）；进化在 SOTA 种子之上再提 **1.56×**
（39.9 s → 25.5 s），合计对原始 stock 22.2×。<br>
⁵ 换算值：无损 run 按生成请求 / action chunk 计分，episode 耗时由实测每 chunk 耗时换算——
LingBot-VA 按 LIBERO-Long 平均 22.85 chunks/ep（914 chunks / 40 ep）；FastWAM 以 tier-3
实测 stock episode 1.82 s 按 chunk 耗时比（39/101）折算。<br>
⁶ 门只查 LIBERO-10 tasks{3,5}×20 eps（门内 100%/100%）；全量 40 任务 LIBERO：
95.60% vs stock 96.70%（−1.10pt），LIBERO-Pro2.0 −0.3pt。门内满分不代表门外表现，
冠军应按部署分布选（详见 `v4/examples/fastwam_quality/COMPARISON.md`）。
</sub>

> **怎么读这些数字**：全部为参考机（单卡 GB200 / NVIDIA Grace ARM CPU）实测。加速比是硬件特定的——
> 换一台机器，瓶颈位置变了，可达倍数也会变；可跨机器迁移的只有验收门（stock 引擎自测自
> ≈ 1.00×）。**无损** = tier-2 `token_exact`（输出逐位一致）；**近无损** = tier-1
> 容差门（1e-4）或对种子自身输出的紧预算；**有损** = tier-3 `quality_budget`
> （成功率 / RMSE / 精度等预算内允许改变输出）。

### 📈 进化阶梯 (都是使用 DeepSeek-v4.1-Flash 作为 claude-code 的驱动模型)

逐代 best-so-far 加速比，数据来自各 run 自己的 `progress.csv`。点击任意图打开完整报告
（含出处与路径）。

<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-lingbot.svg" width="49%" alt="LingBot-VA 49 代进化阶梯至 400.6×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-fastwam.svg" width="49%" alt="FastWAM 无损 16 代 + 质量 40 代至 6.75×"/></a>
</p>
<p align="center">
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-arm-cpu.svg" width="49%" alt="ARM-CPU 解码：无损 tier-1 → 易门 4.45× / MATH 严门 2.47×"/></a>
  <a href="报告/Bayesian-RSI-推理系统加速.html"><img src="assets/ladder-qwen-image.svg" width="49%" alt="Qwen-Image 50 代进化阶梯至 3.04×"/></a>
</p>
<p align="center"><sub>左上 LingBot-VA（49 代 → 400.6×）· 右上 FastWAM（tier-2 16 代 + tier-3 40 代 → 6.75×）· 左下 ARM-CPU 解码（易门 4.45× / MATH 严门 2.47×）· 右下 Qwen-Image（50 代 → 3.04×）。</sub></p>

## 运行（全部交给 agent）

你不需要亲手读安装文档。装好一个有 shell 权限的 agent（推荐 Claude Code），把下面的
提示词按顺序丢给它即可。

> **套餐与模型建议**：推荐阿里云百炼 agent plan（个人 Pro 档）；智谱可选；预算充足可上
> Claude / OpenAI；不推荐字节套餐（稳定性差）。**建环境**用 Qwen4-max 等 max 档模型
> （推理档位 xhigh/max）；**进化子会话**切 DeepSeek-Flash 等便宜模型（档位同样拉满）。

### ① 构建总环境

总环境 = 框架本身（Python ≥3.11 + git + uv + Claude CLI + 框架 venv），所有任务共享。
安装线索都在 [`SETUP.md`](SETUP.md) 里，对 agent 说：

> `<仓库路径>` 目录有一个 RSI 系统，你先看一下这是个什么玩意。现在我需要你按照
> SETUP.md 的线索在本机器配置相关环境，使得该系统能够正确运行。注意，原系统是在
> GB200 的环境中安装的，可能需要你进行一定程度上的适配。

### ② 构建 example 环境（并启动进化）

**为什么每个任务还要单独构建 example 环境？** 框架只负责编排和评分，被优化的引擎
（vLLM / diffusers / 自研包）和模型权重并不在框架 venv 里——它们太大，无法随仓库分发，
而且与硬件强相关（GPU 架构 / CUDA / torch ABI），必须在你的机器上按
`examples/<case>/ENV.md` 重建。更关键的是，进化需要**热修改**：agent 的改动要在引擎
运行中直接生效，而不是重装引擎。这靠 example 里的两个修改面实现——**Python overlay**
（import 影子覆盖上游模块）+ **CUDA kernels**（nvcc 按本机架构编译、ctypes 加载）。
构建 example 环境，就是搭好这套接口，并把私有评分器指向它。

每个 example 的 `ENV.md` 是环境卡（锁定版本、硬件门、权重来源、build/warm/verify 命令），
通用流程见 [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md)。对 agent 说：

> 这个是 `<任务名，如 LingBot-VA>` 任务。现在我需要你按照 `examples/<case>/ENV.md`
> 的线索配置针对 `<模型>` 在 `<本机 GPU 型号>` 本机设备上的加速 example。注意，原系统
> 是在 GB200 上安装的，因此原来的一些测速结果可能与现在本机上的结果不太一样。要求你
> 恢复出一个可以让 RSI 系统修改 CUDA 算子 + Python overlay 的 example。构建完成后，
> 你就开始进行进化：一共进化 20 gen，每代产生 5 个 plans 以及 2 个 implementations，
> 关闭一切早停机制。进化的契约选择逐 token 一致。请使用 `<xxx_deepseek.json>`——注意，
> 子 session 启动的时候才使用这个模型，局部修改 backend LLM。

进化启动前 agent 必须先过**验收门**：`driver --check` 让 stock 引擎自测自，读 ≈1.00×
才说明环境自洽（这一步不花 token）。跑起来之后：看进度 `tail -f <run_dir>/status.txt`；
停止 = 中断进程；续跑 = 对同一 `--run-dir` 重跑；冠军提取用
`examples/extract_champion.py`。

## 构建你自己的加速 example

想加速你自己的 infra？一个 example 就是五样东西（照
[`examples/lingbot_va/`](examples/lingbot_va/) 或 [`examples/fastwam/`](examples/fastwam/)
抄结构）：

1. **`seed/`** —— 进化起点的 git 仓库：overlay finder（影子覆盖目标引擎包）+ 空的
   `overlay/`（Python/Triton 修改面）+ `kernels/`（CUDA/C++ 修改面）+ `bench.py`
   本地 A/B 自测 harness；
2. **`grader/`** —— 私有评分器：随机抽题、token 级质量门、A-B-A 配对测速、几何平均
   加速比（对 agent 保密）；
3. **`taskdata/`** —— 私有题库 + 冻结的 stock 参考摘要（`make_refdata.py` 生成）；
4. **`task.yaml`** —— 契约（`equivalence: token_exact`）、计分/off-spec shapes、
   grader 参数、审计与看门狗、sentinels、子会话模型配置；
5. **`ENV.md` + 锁定文件** —— 引擎环境卡，让别人（或 agent）能在任何机器上重建。

**契约怎么选**：无损 `token_exact` 的门最硬、评分最快（sha256 比对），适合先跑通；
有损 `quality_budget` 需要真实质量指标（LIBERO 成功率、benchmark 精度等），评分更贵，
但解锁少步数 / 量化 / 缓存这类大杠杆——上表的 400× 就来自成功率预算内的有损进化。我们建议，任务数据（task data）与评分器测试用例（grader test cases）的选择应具备充分的多样性，并覆盖不同长度的输入与输出。此举旨在避免速度优化过程中的过拟合现象，并有效检验质量门（Quality Gate）是否被击穿。

例如，你可以把下面参考内容提交给 agent，让其帮你完成example构建：

> 我想无损加速 `<模型>` 在 `<设备>` 上基于 `<推理框架/引擎>` 的推理。请参考
> `examples/lingbot_va/` 的结构，在 `examples/<my_case>/` 下为我构建一个新的加速
> example：按 ENV.md 规范搭好引擎环境并写出环境卡；在 seed/ 里搭好 Python overlay +
> CUDA kernels 两个热修改面（未覆盖的形状必须回退 stock 路径）；写私有 grader（随机
> 抽题、逐 token 质量门、A-B-A 配对测速）；用 make_refdata.py 冻结 stock 参考；写好
> task.yaml（契约 token_exact、off-spec shapes、审计）。验收标准：`driver --check`
> 读 ≈1.00×。通过后开始进化：20 gen，每代 5 plans + 2 implementations，关闭一切早停，
> 子会话用 `<settings.json>`。任务数据（task data）与评分器测试用例（grader test cases）
> 的选择应具备充分的多样性，并覆盖不同长度的输入与输出。此举旨在避免速度优化过程中的过拟合现象，
> 并有效检验质量门（Quality Gate）是否被击穿。

## 文档

| 文档 | 内容 |
|---|---|
| [`SETUP.md`](SETUP.md) | 总环境安装（写给 agent） |
| [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md) | 引擎环境通用 runbook + 坑表 |
| `examples/<case>/ENV.md` / `README.md` | 每任务环境卡 / workload 与契约 |
| [`报告/Bayesian-RSI-推理系统加速.html`](报告/Bayesian-RSI-推理系统加速.html) | 完整报告：实测战绩 + 进化阶梯 + 工程设计 |
