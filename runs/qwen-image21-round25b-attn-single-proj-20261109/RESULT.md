---
slug: qwen-image21-round25b-attn-single-proj-20261109
title: Round 25b（#245）— 单一 attention 投影（to_v 收缩轴 2048/4096 列）上 ANE：parity FAIL（PSNR 36.76 dB）且速度为 wash（denoise −0.3%），双支全灭 → STOP，方向关闭
verdict: STOP（首个子项证伪：parity 支 PSNR 36.76 dB < 40 dB 阈；速度支 −0.3%/+1.2% 远低于 KEEP 阈 ≥2%。按 owner 规则记录机制、停止方向、不连续试错，q/k 同类不再跑）
summary: 第 25 轮重起（issue #245）：复用旧 ticket 的切分方案与实现（apxinf-metal#70），to_v 收缩轴切分 2048/4096 列上 ANE，ABBA 六臂（fresh process、同窗口、反序复跑、逐臂 swap 红线、双 Metal 锁串行）。回滚臂与 base 二进制 byte-identical，b 臂确定性可复现。结果：on/off 同种子渲染 PSNR 36.76 dB（mean|Δ| 1.5678/255、0.1825% 像素 Δ≥32），parity FAIL；denoise 域 −0.3%（trace 墙 89.33→89.05 s），e2e +1.2%（b 臂 text_cache 噪声 +1.4-1.9 s），速度同为 wash。机制与 round 25 一致（host 串行 Engine 段 ≈ 释放的 GPU 算力 + 第二程序争用税），parity  FAIL 为新增独立死因：v 误差无 norm/残差稀释直进 SDPA，沿 30 步轨迹放大。shipped 6656 配置仍为最优。
issue: https://github.com/qhy991/EngineTailor/issues/245
---

# Round 25b — 单一 attention 投影上 ANE：to_v 收缩轴切分 parity FAIL + 速度 wash → STOP

Issue: https://github.com/qhy991/EngineTailor/issues/245（owner 要求与 #242 2026-11-09T09:00Z 批准一致）
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
Engine：`apxinf-metal` 分支 `agent/attn-v-split-open-cake`（[PR #70](https://github.com/qhy991/apxinf-metal/pull/70)，CI 绿；判定二进制 = 该分支 83fe82e1 build）; base 二进制 = `base-r25`（未修改引擎）
切分方案：`experiments/qwen-image21-round25b-attn-single-proj-20261109/PLAN.md`（旧 ticket 遗产，本线复用未重做）+ apxinf-metal `doc/qwen-image-ane-offload/attn-v-split-design.md`

**状态：round 完成。** 首个（且唯一一个）子项证伪，机制记录完毕，方向关闭。shipped 配置未动（开关默认 0，回滚 byte-identical 已证）。

---

## 0. 总结论

| 判据支 | 结果 | 阈 | 判定 |
|---|---|---|---|
| parity（on vs off，同种子同窗口） | **PSNR 36.76 dB**，mean\|Δ\| 1.5678/255，max 154，0.1825% 像素 Δ≥32 | PSNR ≥ 40 dB、mean ≤ 0.5、0 像素 ≥32 | **FAIL** |
| 速度（denoise 域，trace 墙） | 89.33 → 89.05 s（**−0.3%**） | ≥2% 改善 | FAIL（wash） |
| 速度（e2e Generated） | a 93.14 / b 94.24 / base 92.28 s 均值 | ≥2% 改善 | FAIL（+1.2%，噪声主导） |
| 回滚 | off 臂 == base 二进制 **byte-identical**（a1==base1、a2==base2） | 必须 | PASS |
| 红线 | 逐臂 swap used ≤ 1.37 GB < 8 GB；双锁串行；fresh process ABBA | 必须 | PASS |

**双线全灭 → STOP。** 按 owner 规则（#245：「若首个子项证伪，记录机制并停下，不要连续试错」）不跑第二子项；PLAN §1 已声明 to_v 证伪则 q/k 同类不另跑。

## 1. 切分方案（交付物一，复用旧 ticket 方案）

候选空间中 round 25 已证伪三类（to_out 头组 +8.6%、token 切 +4.0%、整头 +11.1%）；唯一未测且数学上可求和的单投影 = **to_v 收缩轴切分**（输出列切必须拼接不能相加；q/k 的部分积须赶在 norm/RoPE 前返回，多一个消费者；to_out 的输入在 SDPA 后才存在，无重叠窗口——Phase A 死因）。

- **ANE 侧**：每块一个 FP16 1×1 conv，输入 `[1, 2048, 1, 1152]`（attn_input 尾部收缩列）、权重 `[4096, 2048, 1, 1]`（16.8 MB/块，32 块 537 MB，远低于 7.12–7.88 GB 实测悬崖）；无 INT8、无 r/s 缩放（权重与输入本为 FP16，复刻 GPU 算术）。
- **与 softmax/KV 的边界**：ANE 程序在 softmax **之前**结束，只算部分积 `x[:, 2048:] × W_v[:, 2048:]ᵀ`；GPU 算前导 2048 列，两部分积相加后 head reshape、文本前缀 concat、SDPA 全留 GPU。同步点唯一：SDPA 等 ANE 的 v 部分积。
- **可编译性**：同类形状在 round 25 Phase A 已编译运行过；本轮 install receipt 实证 `v_programs=32 source=compile`（首试）/ `source=cache hits=64`（判定窗口），编译路径成立。
- **结构修复**：v feed 在 GPU 的 q/k 工作**之前**提交（`async_eval`），让 ANE predict 藏进 q/k 窗口——这是与 Phase A（ANE 调用无处可藏，+8.6%）的唯一结构差异。

## 2. 测量协议与有效性（红线逐项）

ABBA 六臂：`a1 b1 base1 b2 a2 base2`（a = 候选二进制 vcols=0，b = vcols=2048，base = 未修改二进制），fresh process、同窗口（2026-11-09 18:14–18:34 +0800）、反序复跑、臂间 45 s 冷却、双 Metal 锁串行（`orchestrate.lock_run`）、逐臂开跑前查 swap used < 8192 MB。

- **swap/抖动**：六臂 swap used 1.03–1.37 GB；swapouts Δ 24K–93K（base 臂同样非零 = 宿主背景分页）；30 个 compute step 中位 2978–3028 ms、max ≤ 3505 ms——**无 thrash 签名**（对照 17:58 首试：step 4.5→8.3 s 递增、跑死）。六臂全部有效（`arms/swap.md`）。
- **首试作废声明**：17:54–17:58 的 a1（160.91 s、+207K swapouts）与 b1（机器 thrash、中断）不作证据；机器恢复（swap 19.2 GB → 0.85 GB）后重跑上表六臂。
- **确定性**：base1==base2、b1==b2、a1==a2 全部 byte-identical。

## 3. 结果（判定窗口）

| 臂 | Generated | denoise_loop | trace 墙（960 call） | attn_wait | attn_predict | wait | predict |
|---|---:|---:|---:|---:|---:|---:|---:|
| a1（off） | 93.78 | 87.193 | 89.51 | 0 | 0 | 61.20 | 25.59 |
| a2（off） | 92.49 | 86.813 | 89.14 | 0 | 0 | 60.69 | 25.68 |
| base1 | 92.66 | 86.168 | — | — | — | 59.90 | 25.81 |
| base2 | 91.89 | 86.345 | — | — | — | 60.05 | 25.80 |
| b1（on） | 95.00 | 87.005 | 89.46 | 11.06 | 5.37 | 39.69 | 27.68 |
| b2（on） | 93.48 | 86.202 | 88.64 | 12.31 | 4.98 | 39.30 | 26.55 |

- **denoise 域（本杠杆作用范围）**：b 均值 −0.28 s（−0.31%）vs a；±0.4% 内 wash。
- **e2e**：b − a = +1.10 s（+1.2%）；b − base = +1.96 s。b 臂 `text_cache` 2.54/2.09 s vs a 0.65/0.86 s（+1.4-1.9 s）——out-of-scope 噪声（round 25 教训：e2e 读数会被 split 之外的腿污染），denoise 域才是杠杆读数。
- **parity**（`arms/parity.md`）：a1↔b1 与 a1↔b2 同一结果——PSNR **36.76 dB**、mean|Δ| 1.5678、max 154、0.1825% Δ≥32，**FAIL**。

## 4. 机制（两支的死因，均与 round 25 机制表一致/扩展）

**速度支（wash）**：v 份额新增 host 串行段 = attn_wait 11.5–12.8 ms/call（等 v feed）+ attn_predict 5.2–5.6 ms/call ≈ **17–18 ms/call**；`wait` 的 −21.4 s 里约 11.7 s 只是同一排队排空挪进 attn_wait（recipe 警示的「单腿读数高估 2×」复现），~4.6 s 是 GPU 被摘走的 to_v 算力（9.66 GMAC @ ~2 TMAC/s），其余 ~5 s 长成 gpu_async（v 路 slice/pad/transpose/cast/concat 逐元素链）。MLP `predict` +1.0–2.1 s（+3.8–8.2%）= 块内第二程序争用税（round 25 §6e 在第四种切法上复现）。净额：释放的 GPU 算力 ≈ ANE 往返 + 争用税，**recipe 的边际交易式逐项应验**（设计稿预测 −1..+1%，实测 −0.3%）。

**parity 支（FAIL，新增独立死因）**：FP16 conv 部分积（2048 列）+ BF16 求和的逐算子舍入与 Phase A 同形，但 **v 的误差没有任何 norm/残差稀释、直进 SDPA softmax**，沿 30 个 compute step 的轨迹放大到 PSNR 36.76 dB；Phase A 的 to_out 误差经残差相加稀释，同算术拿了 51.09 dB。b1==b2 byte-identical 排除竞态；mean|Δ| 1.57/255、同构图排除接线错误——是舍入放大，不是 bug。

**结论性表述**：即使 parity 支放行，速度支也是 wash；即使速度达标，parity 支已判死。两个方向独立关闭。

## 5. before/after 双轴 timeline（交付物二）

![dual-axis timeline](../../experiments/qwen-image21-round25b-attn-single-proj-20261109/timeline-gantt-ab.png)

读法（重建自 per-call 计数器，非 xctrace 硬件轴）：上排 before（份额关）、下排 after（2048/4096 列）；每排上道 GPU、下道 ANE。before：GPU 全程 busy（瓶颈确认），ANE 只有 MLP predict（紫）。after：ANE 道上新增 attn_predict（红）嵌在 GPU busy 内——设计要的重叠**确实发生了**；但 GPU 道总长不变（89.5 s vs 89.5 s），重叠换来的一切被 ANE 往返的串行 host 段吃光。bubble（灰，convert 段）两臂均 <1%。生成器：`experiments/qwen-image21-round25b-attn-single-proj-20261109/timeline_gantt.py`（修正了 PR #70 自带 timeline.py 的崩溃与车道语义；原始 trace：`arms/{a1,b1}.trace.json`）。

## 6. parity 口径的诚实声明（请 owner 指正）

owner 的「42/42、max\|Δp\| ≤ 0.035」是 Clef 文本线 teacher-forced 概率差门，本图像目标没有该 harness。本轮映射到本目标既定 reviewed-tolerance 协议：off 臂对未修改二进制 byte-identical + on/off 同种子渲染 PSNR ≥ 40 dB、mean\|Δ\| ≤ 0.5/255、零像素 Δ≥32（round 25 Phase A 同口径拿过 51.09 dB）。**STOP 对该映射稳健**：速度 wash 单独已低于 KEEP 阈；若 owner 本意是另一道门，结论不变。

## 7. 证据与复现

- 六臂 receipt：`experiments/qwen-image21-round25b-attn-single-proj-20261109/arms/`（`*.run.md` = 逐臂完整时序日志，`driver.md` = 驱动日志，`swap.md` / `parity.md` = 红线与 parity 台账，`{a1,b1}.trace.json` = timeline 源数据）。
- 工具同档：`run_ab.sh`、`compare_ppm.py`、`timeline_gantt.py`。
- 实现与设计：apxinf-metal PR #70（`agent/attn-v-split-open-cake`）；环境 `DYLD_LIBRARY_PATH=$HOME/mlx-sdk/lib`，缓存 `~/.cache/apxinf/ane`（v 程序键 `qwen-image21/attn-v-contracted/v1`）。
- recipe 更新：`recipes/ane-offload-marginal-trade-and-engine-contention.md`（transfer/通过表追加本轮实测；新教训：offload 的 parity 风险与投影位置强相关——直进 SDPA 的 v 路径无稀释，轨迹放大可在速度之前就判死）。

## 8. 过程与诚实边界

1. **双线交接**：旧 ticket（#242 线）写出方案/实现/工具并首试（机器 thrash 卡死）；owner 开 #245 重起；本线（#245）盘点复用后，旧会话复活并于 18:12 在双锁下重跑六臂——为避免违反「测量串行」，本线未并行测量，转核验 + timeline + 归档。全部判定数字来自该判定窗口的六臂 receipt。
2. e2e +1.2% 与 denoise −0.3% 的差异已归因（text_cache 噪声），两臂配对读数均未达 KEEP 阈，不做第二次测量（方向已判死，再测无决策价值）。
3. timeline 是计数器重建（GPU busy = wall − host 串行 Engine/拷贝段），不是 xctrace 硬件轴；方向已 STOP，不值得为其再占锁开一轮 xctrace。
4. PR #70 自带的 `exp/timeline.py` 有崩溃 bug（`bottom` kwarg）与车道语义错误；本归档内的 `timeline_gantt.py` 是修正替代，未改动 #70 分支（留给其 owner 会话处置）。
