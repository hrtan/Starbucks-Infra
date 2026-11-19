# 冠军 9fcc897 硬件专属性审计 —— 哪些改动"只适配 B200"

- 审计对象：`h3-video-v1-flash-1107` 冠军 commit `9fcc897`（1.8481x），9 个 overlay
  文件，153 KB 实际 diff（10,564 行 overlay 树）。
- 审计基准硬件：本机 `NVIDIA GB200`，189,471 MiB ≈ 185 GiB，compute capability 10.0
  （sm100）。用户口中的 "B200" 即这一档 Blackwell。
- 判定口径（三档）：
  - **A 代码分支**：源码是否有 `sm100/B200/设备名/capability.major==10` 之类只对
    B200 成立的路径；
  - **B 资源阈值**：默认配置是否只有在 B200 级显存上才放得下；
  - **C 标定偏差**：参数/质量结论是否只在本机内核数值与带宽下标定过。

---

## 1. 结论（TL;DR）

1. **代码层：0 处 B200/GB200/sm100 硬编码，0 条"架构 == 10"分支。** 整个 overlay
   是纯 Python 叠加层，不含自定义 kernel、编译扩展、`tcgen05/tma/cluster/
   warp_special` intrinsic，也不读 `sm_count/带宽/时钟`。
2. **唯一真正"只适配 B200 级设备"的是默认配置的显存占用**（实测 resident
   127.6 GiB，见 `NOTES.md:1030`；叠加 AdaLN 表与 tile 批处理后 ≈ 130 GiB），而
   本机可用 185 GiB。这是资源阈值问题，不是代码适配问题。
3. **三条路径依赖设备能力，但都安全退化**：FP8 MLP（`cutlass_fp8_supported`）、
   FlashInfer 新签名探测、CUDA-only 的 side stream / `mem_get_info`。换卡不会报错，
   只是收益消失或回退 stock 行为。
4. **一批质量旋钮只在本机内核数值下校准过**（rung profile 阈值、FP8 质量表）：
   换卡必须重跑质量闸，这是迁移时最容易踩的"软"适配。

---

## 2. 逐条硬件分支

| # | 位置（champion 树） | 内容 | 在非 B200 上的行为 |
|---|---|---|---|
| 1 | `pipeline_minimax_h3.py:459-460` | FP8 MLP 计划的 `if not cutlass_fp8_supported(): decline(...)` | sm89+（Ada/Hopper/Blackwell）为 True；sm80 及以下、非 CUDA、导入失败 → 退回 bf16，全部 FP8 代码不执行 |
| 2 | `pipeline_minimax_h3.py:442-443` | dtype 必须是 bf16/fp16 | 其它 dtype → decline |
| 3 | `pipeline_minimax_h3.py:453-459` | TP/ulysses/ring/allgather 任意 ≠1 → decline | 多卡部署 FP8 自动关闭（冠军只在单卡上验证） |
| 4 | `trtllm_attn.py:171-198` | `_ragged_supports_rows_active_hint()` / `_ragged_supports_out_buffer()` 用 `inspect.signature` 探测已装 FlashInfer | 签名不存在 → 返回 False，走 stock 每次分配/检查路径；不依赖架构，只依赖 flashinfer 版本 |
| 5 | `trtllm_attn.py:222,277-323` | `H3_PACKED_OUTPUT_BUFFER` 常驻输出缓冲（1.5 GiB 预算、2 GiB 最小余量，`mem_get_info` 不足则拒绝） | 非 CUDA 或余量不足 → `None`，stock 路径 |
| 6 | `vae.py:79-82` | `allow_tf32 = capability is None or capability.major != 9` | **Hopper 专属例外**：sm90 关闭 TF32，其余（含 sm100）开启。这不是"B200 专属"，而是"给 Hopper 打补丁"，但意味着 Hopper 上与 B200 行为不同 |
| 7 | `adaln_cache.py:284-301` | `math_identity()` 把 `capability` 数字记入缓存指纹 | 仅记录，不分支；不影响功能 |
| 8 | `denoise_loop.py:96-109,260-274` | `H3_MODULATION_MIN_FREE_GIB=6` 显存余量门槛 + `rows*features*2` 估算 | 任意 CUDA 设备；余量不足则不建表，走 stock 逐 step 路径 |
| 9 | `pipeline_minimax_h3.py:172-177,2427-2436` | 32 GiB 余量以下才在 stage 边界强制 `empty_cache` | 任意设备；余量足则跳过释放，余量报告失败则无条件释放（stock） |
| 10 | `pipeline_minimax_h3.py:2438-2458` | 音频解码 side stream（`torch.cuda.Stream`） | 非 CUDA / 建流失败 → `None`，串行 stock 顺序 |
| 11 | `vae.py:49-61,530-571` | tile 批处理 K≤4、16 GiB 估算预算、激活系数 1024 | 纯形状估算；无设备分支（只有内部测试开关，无 env kill switch） |

**补充事实**：全树 `get_device_capability` 只出现在
`adaln_cache.py:294`（记录指纹）与 `vae.py:81`（Hopper TF32 例外）；
`current_omni_platform.is_npu()` 的两处都在 stock 代码里（diff 未新增）。
`grep -rn 'B200|GB200|Blackwell|sm100|sm_100|H100|H200'` 在 champion 的
**新增行**中零命中。

---

## 3. 显存预算：真正卡住迁移的东西

| 项 | 大小 | 证据 |
|---|---|---|
| DiT + 组件常驻权重 | 115.6 GiB | `README.md:38` |
| FP8 双份 bf16 权重（fc1/fc2） | +10.9 GiB | `NOTES.md:1030`（实测 126.3 GiB after load / peak 127.6） |
| AdaLN 调制表常驻（≤256 行） | ≈0.46–2.3 GiB | 行宽 `(18*50+2)*5376*2 B ≈ 9.25 MiB`，50 步请求仅 50 行 |
| VAE tile 批处理额外峰值 | +1.8 GiB | `NOTES.md:433` |
| 解码阶段峰值（832×480） | ~20 GiB over resident | `pipeline_minimax_h3.py:174` 注释 |
| **默认组合峰值** | **≈130 GiB** | 127.6 + 表 + tile |

- 185 GiB 设备（GB200）：余量 ~55 GiB → 舒适。
- 180 GB B200：仍可，余量收窄。
- H200 141 GB（≈140.4 GiB）：峰值贴边 130 GiB，只剩 ~10 GiB 给激活/上下文，
  大 shape 有 OOM 风险；需要 `H3_DIT_MLP_FP8=0`（-10.9 GiB）才稳。
- 80 GB / 48 GB 单卡：**连 115.6 GiB 权重都放不下**，与本 overlay 无关。
- 多卡（TP>1）：FP8 自动 decline；其余优化可用，但 `_packed_batch_supported`
  对 ring 也会 disqualify。

---

## 4. 只在本机标定过的"软"适配（换卡必须重验）

1. **rung 质量表** `quality_policy.py:228-285`：`residual_diff_threshold`
   0.10（8/6 步）、0.15（20 步）、0.30（32 步）、0.20（50 步），以及
   warmup/coast、显式 bins、`floor_exact` —— 由本机 block-0
   residual-diff 轨迹与 lpips/hf 实测标定；FP8 打开后数值路径不同（sm100
   cutlass），这些阈值在新卡上可能"过松/过紧"。
2. **FP8 质量结论** `NOTES.md §10.3`：lp/hf 全部在 sm100 cutlass E4M3 内核上测量；
   Hopper/Ada 的 FP8 内核数值不同，需重跑 gate。
3. **AdaLN 表的性价比**：`min_steps=20` 的取舍来自"每步 51×520 MB 权重流量 vs
   一次 24.8 GiB 构建"，与 HBM 带宽相关（本机 5.26 TB/s，仅出现在 NOTES 表，
   未进入代码）。带宽更低的卡收益比例更大，更高带宽的卡更小；阈值本身不依赖架构。
4. **FP8 收益**：1.0907x 是 sm100 实测；Ada/Hopper 的 cutlass fp8 相对收益不同。
5. **tile 批处理系数 1024**：经验值，按本机 832×480 的 12 tile 实测 ~456 MiB/tile
   标定；换分辨率/卡可能偏差。

---

## 5. 架构中立、可直接搬的部分

- `cache/cachedit/backend.py:108-160`：`bins:` 显式 SCM 掩码解析（纯 host 逻辑）。
- `quality_policy.py`：声明式 rung 解析与 kill switch（逻辑本身中立，数值见 §4）。
- `scheduling_minimax_h3_euler_ancestral.py`：host 端 sigma 预计算，fp32 IEEE 等效。
- `denoise_loop.py`：step plan / text row hoist / modulation table 的流程骨架。
- `minimax_h3_transformer.py`：packed layout memo（默认关）、combined index 复用、
  RoPE 表复用。
- `vae.py`：tile 分组批处理（形状估算，无 device 分支）。
- `pipeline_minimax_h3.py`：gated flush、decode side stream（均有 stock 回退）。

这些改动在 diff 中占绝大多数，且都有结构守卫 + stock 回退路径。

---

## 6. 迁移到各类卡的预期

| 目标 | 默认能否跑 | FP8 | 其它优化 | 需做什么 |
|---|---|---|---|---|
| GB200 / B200 180-192 GB（sm100） | ✅ | ✅ | ✅ | 无（本机即此档） |
| H200 141 GB（sm90） | ⚠️ 贴边 | ✅ 可开 | ✅ | 首测大 shape；必要时 `H3_DIT_MLP_FP8=0`；VAE TF32 自动关闭 → 重测关键帧质量 |
| H100 80 GB（sm90） | ❌ 权重放不下 | — | — | 单卡不可行 |
| Ada L40S 48 GB / A100 80 GB | ❌ | 否/收益小 | — | 单卡不可行 |
| 多卡 TP>1（任意） | ⚠️ | 自动关闭 | 部分 | 重新验证 packed batch 与缓存路径 |
| 非 CUDA（NPU/XPU） | ❌ 权重放不下 | 否 | stock 分支 | 不适用 |

---

## 7. 换卡 checklist

1. 先算显存：`115.6 + FP8 10.9 + 表 ≤2.3 + tile 1.8 + decode ~20` ≈ 130 GiB 峰值；
   小于 ~150 GiB 的卡先关 `H3_DIT_MLP_FP8=0`。
2. 在目标卡上跑 `bench.py --reps` 六个 scored shape，确认 bit-exact/digest 与耗时。
3. 重跑质量闸（lpips/hf_energy/audio_energy），必要时重标 `residual_diff_threshold`
   与 rung bins —— 尤其 FP8 内核不同的架构。
4. 确认 flashinfer 版本：`trtllm_ragged_attention_deepseek` 是否带 `out=` 与
   `skip_all_rows_active_check`；没有则自动回退，无风险但少两块收益。
5. Hopper 额外注意 `vae.py:79-82` 会让关键帧编码走 FP32 conv（行为与 B200 不同）。
6. 多卡部署前先确认 `H3_DIT_MLP_FP8` 已自动 decline（并行度 ≠1 的守卫）。

---

## 8. 复现审计的命令

```bash
C=/mnt/workspace/tanhaoru_thr/h3_v1_champion_run1107/champion-9fcc897-clean
grep -rn 'B200\|GB200\|Blackwell\|sm100\|sm_100\|H100\|H200' $C/h3spec      # 0 hit
grep -rn 'get_device_capability\|capability\.' $C/h3spec                   # 2 files
grep -rn 'cutlass_fp8_supported\|mem_get_info\|cuda.Stream' $C/h3spec      # guarded sites
grep -rn 'tcgen05\|tma\|cluster\|warp_special\|sm_count' $C/h3spec          # 0 hit
```