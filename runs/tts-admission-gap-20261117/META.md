---
run: tts-admission-gap-20261117
issue: 498
round: 106-B
device_runs: 0
lock_held: none
verdict: ARCHIVE — read-only; no qualified change
date: 2026-11-17
---

# META — 第 106-B 轮：Qwen3-TTS/M1 Pro 准入缺口清点（#498）

> 零设备：不加载模型、不取 Metal 锁、不跑 gate/bench、不改源码或阈值。唯一写入是
> 本目录与 `runs/INDEX.md`。本文件记录口径/判据；结论、逐条表与成本在
> [RESULT.md](RESULT.md)。

## 0. 请求与范围

owner 在 [#498](https://github.com/qhy991/EngineTailor-internal/issues/498) 问：
Qwen3-TTS/M1 Pro 的 13 条记录是否全是 `ADMITTED_RESEARCH`、收益是否真实、缺什么
才能成为合格引擎变更。后续评论要求把分析归档成 `runs/` 产物，并保留口径纠正。

范围：只清点已有记录（`EXPERIENCE.md` + `docs/research/qwen3-tts/LEDGER.md` +
仓库内 RESULT），按记录分级并列出缺口。不做设备运行，不注册 gate，不改阈值，
不判断音频质量。

原始答复：issue #498 评论
[6947952002](https://github.com/qhy991/EngineTailor-internal/issues/498#issuecomment-6947952002)；
本目录是它的仓库归档。

## 1. 证据源与基线

- `EXPERIENCE.md` @ `10f4bd01`（本轮清点基线）。
- `docs/research/qwen3-tts/LEDGER.md`（15 行，跨 M1 Pro 与 M4）。
- `tasks/qwen3-tts.md` 1b/1c/1d（gate 状态、相位、readiness）。
- `enginetailor/models/qwen3_tts/`：`gate.py`、`gate_mlx.py`、`qualify_mlx.py`、
  `contract.py`。
- 仓库内 `campaigns/qwen3-tts-*`、`experiments/qwen-tts-*`、
  `experiments/qwen3_tts_m4_e2e` 的 RESULT/README。
- M1 Pro 的 receipts 在笔记本、不在 git；本机是 M4 mini，M1 Pro 数字是已记录结果，
  不是本轮复跑。

## 2. 口径（本轮判定用，不是新判据）

### 2.1 记录计数

- `EXPERIENCE.md` 里 qwen3-tts 条目 **10 条**；其中 `ADMITTED_RESEARCH` **2 条**：
  #15（M1 Pro 10-22）、#12（M4 10-15）。
- `LEDGER.md` **15 行**；去掉 #4（docs-only）与 #6（never-started）得
  **13 次实测尝试**（跨 M1 Pro + M4）。
- 本 M1 Pro target 只有 **6 行**：#1-#4、#14、#15。

### 2.2 指标层级

| 层级 | 定义 | 可作 e2e 收益？ |
|---|---|---|
| op/组件 | 单 kernel、层或子模块的时延或数值 | 否 |
| operator/layer | 算子或层收益；需 frame share 才能映射到 e2e | 否（只是候选） |
| e2e（请求级） | 固定 8 条 utterance 的完整请求 wall time（含 codec 波形解码与 host 回传，warmup 排除），且同请求前后对照 | 是（仍需注册判据） |
| gate/正确性 | teacher-forced、分布、ASR、负对照等准入证据 | 不是加速数字 |
| 设计 | 只有纸面或估算 | 否 |

### 2.3 “合格”的计数口径

本轮“合格” = 有注册判据 + 该判据下的 e2e 证据 + owner admission。未注册的
research trial 一律不计；“记录里有数字”不等于“合格”。

### 2.4 gate 成分清单（只清点有无）

正确度量、A/A 校准、负对照、语义/音频质量、owner 注册/authority。某项“存在”不等于
“已注册”，“跑过”不等于“已入库”。

### 2.5 结论模板

三选一必须落成三个数：N（已有完整 e2e、只差 owner 注册的条数）、M（e2e 有但 A/A
未校准的条数）、其余（component/operator/numeric/design）。不得把 component 级
升格为 e2e。

## 3. 约束

- 零设备；不取锁、不加载模型、不跑 gate/bench。
- 不改 `EXPERIENCE.md`、`LEDGER.md`、`tasks/`、gate 代码或阈值。
- 不替 owner 定义 gate、听音判据或注册决定；只列决定点和成本。
- `runs/INDEX.md` 由 `scripts/build_run_index.py` 生成，不手改。
