---
slug: tts-admission-gap-20261117
title: 第 106-B 轮：Qwen3-TTS/M1 Pro 准入缺口清点（#498）
verdict: ARCHIVE — read-only; no qualified change
device_runs: 0
measurement_only: true
archive_only: true
summary: 10 条 EXPERIENCE / 2 条 ADMITTED_RESEARCH；15 行 ledger 减去 2 行非实验 = 13 次实测尝试；M1 Pro target 6 行。仅 #15（M1 Pro，+13.56%，无 A/A）与 #12（M4，+1.66%，有 A/A）有请求级 e2e；M1 Pro N=0 / M=1，缺 A/A、听音、负对照与 owner 注册。
---

# RESULT — 第 106-B 轮：Qwen3-TTS/M1 Pro 准入缺口清点（#498）

- kind: **read-only inventory / archive_only**（`device_runs: 0`）
- 原始答复：issue #498 评论
  [6947952002](https://github.com/qhy991/EngineTailor-internal/issues/498#issuecomment-6947952002)
- 起点 `10f4bd01`；唯一改动是 `runs/tts-admission-gap-20261117/{META.md,RESULT.md}`
  与 regenerated `runs/INDEX.md`
- 判据与口径见 [META.md](META.md)；不注册 gate、不改阈值、不评音频质量

## 0. 结论先行

1. **口径纠正**：`EXPERIENCE.md` 里 qwen3-tts 是 **10 条**，其中
   `ADMITTED_RESEARCH` **2 条**；`LEDGER.md` 15 行去掉 docs-only 与 never-started
   得 **13 次实测尝试**（跨 M1 Pro + M4 两台）；本 M1 Pro target 只有 **6 行**。
   “13 条全是 `ADMITTED_RESEARCH`”不成立，“零合格变更”成立。
2. **13 次尝试里只有 2 条有请求级 e2e 前后对照**：#15（M1 Pro，+13.56% 中位，
   5/5 正，**无 A/A**）和 #12（M4，+1.66%，p=0.013，**有 A/A**）。#1 的 e2e
   数字因基线含 codec FP32 promotion 作废；#5 是基线、#14 是 gate/相位；其余
   8 条是 op/层/数值/设计。
3. **三选一（原样保留）**：不是“全是 component 级”，也不是“13 条只差注册”；
   **M1 Pro N=0 / M=1，#12 在 M4 侧**。M1 Pro 唯一可谈的 #15 已有完整 e2e 对照，
   但缺 A/A 校准、听音 verdict、负对照执行与 owner 注册。
4. **缺什么与成本**：A/A 1–1.5 h；听音 30–60 min 人工；负对照从未跑；
   owner 注册/authority 未做；#14/#15 receipts 未入库。

## 1. 口径纠正（逐项证据）

| 项 | 数字 | 证据 |
|---|---:|---|
| `EXPERIENCE.md` qwen3-tts 条目 | 10 | `10f4bd01` 的 10 条日期条目 |
| 其中 `ADMITTED_RESEARCH` | 2 | #15（2026-10-22）、#12（2026-10-15） |
| `LEDGER.md` 行数 | 15 | M1 Pro 6 行 + M4 9 行 |
| 减去非实验 | −2 | #4 docs-only；#6 never-started |
| = 实测尝试 | **13** | 跨两台机器 |
| 本 M1 Pro target 行数 | **6** | #1、#2、#3、#4、#14、#15 |

## 2. 13 次尝试逐条（层级 / e2e / 缺什么）

| # | lane | 实验 | 声称收益 | 指标层级 | 请求级 e2e 前后对比 | 缺什么 |
|---|---|---|---|---|---|---|
| 1 | M1 | 10-07 Metal 18 h，全热帧编译 / 仅 predictor 编译 | 全热帧中位 +5.78%、+7.48%（各 5/5）；predictor-only +8.07%（4/5） | e2e 延迟（整套 5 对） | 有，但**作废**：基线后来发现含 codec FP32 promotion | 干净基线重测 + A/A + 听音 + 注册 |
| 2 | M1 | 10-08→09 Astra 10→24 h | codec 编译 −0.449%、FP32 投影 −0.372%、MSL 投影 +1.435%（组件）、小 cache +3.51%（组件） | op / 组件 | 没有（全请求被顺序效应/外压破坏） | 这些本来就不能算 e2e；无候选 |
| 3 | M1 | 10-09 Astra 12 h | 数值修复：MPS 参考修复、8 条原始冻结；native BF16 predictor 94.9% < 98% | 数值正确性 | 无性能声明 | 这是 gate 的前置，不是收益 |
| 4 | M1 | 10-10 checkpoint 发布 | — | docs | — | — |
| 14 | M1 | 10-18 proposed MLX gate + 相位 profile | 无加速声明；stock 过 proposed gate；944fd18d 数值过、codes 变 | gate/正确性 + 相位 | 8/8 EOS 输出有效，但没有候选对照 | A/A、听音、注册；这是 #15 的前置 |
| 15 | M1 | 10-22 frame + 944fd18d + q/k norm-RoPE | 中位 **+13.56%**，5/5 正；suite 47.56 → 41.29 s | **请求级 e2e** | **有，5 对 AB/BA** | A/A（无）、听音 verdict（无）、干净 host、注册、归档 |
| 5 | M4 | 10-13 bounded transfer | 无候选；stock RTF 1.048，相位份额 | e2e 基线 | 基线，无候选 | — |
| 6 | M4 | 10-14 hmz2 Ralph | — | 未启动 | — | — |
| 7 | M4 | 10-14 Predictor MLP 4 h | ×1.068–1.101（layer 0，合成激活） | op / 层 | 无 | operator，不映射 e2e |
| 8 | M4 | 10-14 Predictor MLP v1 10 h | 无新收益，owner-stopped | op / 层 | 无 | — |
| 9 | M4 | 10-14 Predictor MLP v2 10 h | 累计 **+11.8%/帧**（60 real + 12 synthetic） | op / 层（per-frame） | 无 | operator 收益，不是 e2e |
| 10 | M4 | 10-14 e2e trial 1 | exact audio；0 个有效 A/A 或 A/B（swap） | e2e 尝试 | 无结论 | 干净 host |
| 11 | M4 | 10-15 post-reboot A/A | 1 个 A/A 块，swap 污染 | e2e 校准尝试 | 无 | 干净 host |
| 12 | M4 | 10-15 final frontier e2e | 12/12 valid；A/A −0.04%；**+1.66%** p=0.013；8/8 byte-exact | **请求级 e2e + A/A** | **有** | 只差 owner 注册（M4 target；无 MPS 参考，靠 byte-exact） |
| 13 | M4 | 10-16 megakernel 设计 | 仅估算 | 设计 | 无 | — |

**e2e 总账**：有请求级候选前后对比的只有 3 条——#1（作废）、#12（M4）、#15（M1 Pro）；
#5 是基线、#14 是输出/相位；其余 8 条是 op/层/数值/设计。

## 3. 两条 `ADMITTED_RESEARCH` 的判定

### #15 — M1 Pro（本 target 唯一一条）

- **收益**：5 对 AB/BA，全正，中位 **+13.56%**，suite 47.56 → 41.29 s；R1/R2
  每 case、每 stage 过，R3 8/8 natural EOS，R4（16-seed 分布 + Qwen3-ASR
  CER/WER）按 ledger 记录通过。方向与 Graft 独立 +14.28%（0.878x）一致。
- **但**：contended host（load ~4.8）、**这次没有 A/A**、codes 从第 1-2 帧分叉、
  16-clip 听音包有包无 verdict、receipts 只在笔记本。
- **判定**：延迟差在那个 session 里是真的，但**不是 admission 级**；机器语义判据
  （R4/ASR）已构出并跑过，人工听音没有。缺的不是“度量”本身——8-case complete
  latency 与 R1-R4 都能从现有证据构出来；缺的是 A/A、听音、负对照、owner 注册、
  归档。
- **成本**：A/A 12 块约 30 min 纯计时，含重启/装载 1–1.5 h；R4 已跑过（receipt
  可复用则 0，否则约 45 min）；听音 30–60 min 人工（非设备）。

### #12 — M4（不是本 target）

12/12 valid，A/A −0.04%，+1.66% p=0.013，8/8 byte-exact。离“合格”只差 owner
注册判据；但它在 M4 target 上，不能给 M1 Pro 记合格。它的价值是证明同一套度量链
在 M4 上能闭合；M1 Pro 缺的就是 A/A + 听音这两块。

## 4. 缺什么与成本

| 成分 | M1 Pro 现状 | 缺 / 成本 |
|---|---|---|
| 正确的度量 | 8-case complete latency 已定义并实测过 | 只差注册 |
| A/A 校准 | 没有 | 需跑，1–1.5 h |
| 负对照 | `gate.py` 有实现；TTS 从未执行；`qualify_mlx.py` 无 | 需在注册路径上跑一次 |
| 语义/音频质量 | R4 分布 + ASR 可懂度（#15 按记录通过）；16-clip 听音包无 verdict | 人工听音 30–60 min |
| owner 注册 | 无 authority receipt | owner 决定 |

## 5. 三选一结论

- 不是“全部只有 component 级，零 e2e”。
- 也不是“13 条只差注册”。
- 准确的是：**M1 Pro 本 target：N=0 条只差注册；M=1 条（#15）有完整 e2e 对比但缺
  A/A + 听音 + 负对照 + 注册。跨 lane 另有 1 条（#12，M4）是 e2e + A/A + exact，
  只差 owner 注册，属于另一个 target。** 其余 11 条是 op/层/数值/设计；#1 的 e2e
  数字因基线含 codec FP32 promotion 作废。

## 6. owner 决定点

1. 是否把 proposed R1-R4 + 8-case complete latency 注册为 M1 Pro 判据
   （`qualify_mlx.py` 2026-10-18 proposed；按 #14 记录 stock 在 M1 Pro 已 pass）。
2. 非 exact 候选的音频判据：R4 的 16-seed 分布 + Qwen3-ASR 是否足够，还是仍要
   `gate.py` 的完整听音对（16-clip 包已存在）。
3. 是否授权一次约 1–1.5 h 的 M1 Pro A/A 校准 + 听音 verdict；这是 #15 从研究证据
   变成合格变更所需的最小设备/人力。

## 7. 归档缺口与限制

- #14/#15 receipts 只在笔记本（`Agent4Kernel/qwen3-tts-m1pro-gate-20261018`、
  `qwen3-tts-m1pro-et-promoted-20261022`），不在 git；本机是 M4 mini，读不到。
- #1-#3 原始证据也在笔记本；仓库只有 RESULT 摘要；`runs/` 此前没有 Qwen3-TTS 归档。
- M1 Pro research venv 原在 `/tmp`，已不存在（`tasks/qwen3-tts.md` 1d）。
- 本轮零设备；M1 Pro 数字是记录值，未独立复跑。仓库现有证据不足以独立复核
  +13.56% 与 R4。
