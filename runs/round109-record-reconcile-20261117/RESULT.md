---
slug: round109-record-reconcile-20261117
verdict: RECONCILE
device_runs: 0
summary: 106-C §4.4.1 的三处归档缺口补了两处（seams v2 WIN、KV 实质抽签），补全被截断的台账行，并加了一条台账/归档一致性门（263 行 / 154 条可比数值 / 0 违规）；campaigns 目录与原始收据不可恢复，如实登记；本机在现行判据下没有可准入的新测量方向，不硬做设备轮。
---

# RESULT — 第 109 轮：继续推进（#506）

- kind: **record repair / archive_only**（`device_runs: 0`；不取锁、不加载模型、不跑 gate/bench）
- 起点 `9b7b6478`；唯一改动是本 run 目录、两份重构归档、`EXPERIENCE.md` 一行、
  `docs/ARCHIVE.md` 一节、`scripts/check_ledger_archive.py` 与
  `tests/test_ledger_archive.py`
- 判据见 [META.md](META.md)；不改 oracle、gate、bench、suite、判据或任何既有 run 的证据

## 0. 结论先行

1. **第 107 轮的未完成项（ASR/M2 40-quartet A/A）仍然只能等主机。** owner
   2026-11-17 已把 `haiyan-air` 排除；预登记 §8 的“可中断小批次”也要求 owner 对
   具体窗口单独点头。本轮没有可用的 M2 窗口，**不测**。
2. **本机（M4 mini）在现行判据下没有可准入的新测量方向**（§2 逐条列出出处）。
   因此本轮按 106-C §4.4.1 的“下一步 #1”做**零设备归档修复**，不为了产出硬跑设备。
3. **修了两处归档缺口 + 一处台账截断：**
   - `runs/m1pro-requalify-seams-v2/`：M1 Pro seams v2 WIN（集成提交 `37dfe776`，
     suite TPOT 64.2358→59.5992 ms、+7.8%、TTFT +2.9%、gate 218/218）以前只有
     一个集成提交，现在有归档；
   - `runs/m1pro-kv-fp8-or-int8-r2/`：2026-10-27T18:01:24Z 的实质抽签
     （45.594→41.985，TTFT 1.35x/2.03x/1.91x，STOP）以前完全没归档，现在补上，
     并由旧归档的 `later-substantive-run` 指针指向；
   - `EXPERIENCE.md:718` 被截断的行补齐尾部，**带可见的 `⟨restored 2026-11-17⟩`
     标记**，没有改写成“原始记录”。
4. **加了一条机器门**：`scripts/check_ledger_archive.py` 现在检查 263 条
   `campaign-merge` 行、257 个 slug、154 条可比数值对，**0 违规**；
   `tests/test_ledger_archive.py` 9 条测试全绿，含 3 条“修前会漏”的阴性/阳性对照。
5. **不可恢复的部分如实登记**：三个 campaign 目录（`qwen3-m1pro-ctx-20261024`、
   `qwen3-m1pro-ctx-20261025`、`minicpm5-m1pro-ctx-20261028b`）与全部 M1 Pro 原始
   收据都不在本仓库，本轮**没有**伪造它们。

## 1. 本轮做了什么（逐项）

### 1.1 `runs/m1pro-requalify-seams-v2/`（106-C §4.4.1 第 2 项）

事实来源全部在仓内：

| 事实 | 来源 |
|---|---|
| 集成提交 `37dfe776`、日期、cherry-pick 源 `83275551`（本 clone 无） | `git show -s 37dfe776` |
| suite TPOT 64.2358→59.5992、+7.8%、gate 218/218（同源 v1 抽签） | `runs/m1pro-seams-blocksoff/RESULT.md` front matter |
| v2 bench（未计时 warm-up）TPOT +7.8%、TTFT +2.9%、gate 218/218 | `tasks/qwen3-m4-ctx.md:18`、`targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md` |
| “seams v2 merged as `37dfe776` with +7.8 % TPOT and a 218/218 gate” | `runs/round106c-m1pro-stop-audit-20261117/RESULT.md` §4.4.1 |

**没有**补造 `campaign-merge` 行：那会把 2026-10-25 的 supervisor 事件写成
2026-11-17，属于伪造时间线。补的是归档 + 台账注记。

### 1.2 `runs/m1pro-kv-fp8-or-int8-r2/`（106-C §4.4.1 第 1 项 / §5.1）

同一个 slug 有三次抽签：前两次是 `Humanize execution inconclusive`（已归档），
第三次（18:01:24Z，`gate=PASS suite_tpot_ms 45.594->41.985`）**从未归档**。
本轮补的是第三次的**记录**，不是它的原始收据：

| 事实 | 来源 |
|---|---|
| TPOT 45.594→41.985、`gate=PASS` | `EXPERIENCE.md` 该行（本轮补齐） |
| TTFT 1.35x/2.03x/1.91x（1K/4K/16K；16K 18.14→34.63 s） | `recipes/mlx-quantized-kv-cache-is-dequant-bound.md` |
| TPOT `p=0.25`、2/14 有效块；gate 191/193（g32）、187/193（g64） | 同上 |
| “decode −11%、prefill 2×” | `runs/m1pro-int8-attention-projections/RESULT.md:55-60` |
| 方向分类（真实 16K prefill 代价，不是 decode 无收益） | `runs/round106c-m1pro-stop-audit-20261117/RESULT.md:113,176-177` |

旧归档 `runs/m1pro-kv-fp8-or-int8/META.md` 增加
`later-substantive-run: m1pro-kv-fp8-or-int8-r2` 与一段 addendum；**旧 RESULT
一字未改**。

### 1.3 台账截断行（106-C §5.5）

`EXPERIENCE.md:718` 在 `16K prefill d` 处截断。本轮补成
`…16K prefill doubles (registered TTFT 1.35x/2.03x/1.91x…; TPOT p=0.25 on 2/14
valid blocks; KV group 32 191/193, group 64 187/193)`，并附
`⟨truncated at write time; tail restored 2026-11-17 from …⟩`。读者能一眼分开
“原始文字”与“本轮补的尾部”。

### 1.4 机器门 `scripts/check_ledger_archive.py` + `tests/test_ledger_archive.py`

检查内容与判据见 [META.md](META.md) §判据。当前实跑：

```
$ python3 scripts/check_ledger_archive.py
263 campaign-merge rows / 257 slugs / 154 metric rows: 154 verified,
0 unverified (archive predates the metric-pair convention), 0 violation(s)
$ python3 -m unittest tests.test_ledger_archive -v
Ran 9 tests — OK
```

**阳性对照**（在 `/tmp` 的仓副本上做，不动工作树）：删掉
`runs/m1pro-kv-fp8-or-int8-r2/` 后，检查器报 3 条违规并退出 1
（三次抽签都指向缺失的实质抽签）。这说明它不是“永远绿”的门。

### 1.5 `docs/ARCHIVE.md` 新增“Reconstructed records (2026-11-17)”一节

写死重构归档的四个条件（独立目录、`reconstructed: true`、逐条来源表、
不得作为准入证据）与 `substantive_run` 指针约定。**没有改 “What Git keeps”
表**，也没有放宽任何归档规则。

## 2. 为什么本轮没有设备测量

owner 的问题是“接着做未完成项或挑下一条最有价值的”。逐条核对当前 OPEN 的
lana 与可用主机后，**没有**一个同时满足“可测 + 可准入 + 有资源”：

| lane | 状态 | 缺什么 |
|---|---|---|
| `qwen3-asr-m2-offline-v1` | 40-quartet A/A 已预登记（#504） | 专用 M2 窗口；owner 已排除 `haiyan-air`；§8 小批次需 owner 单独授权 |
| Qwen3 M1 Pro ctx | 21 条 STOP 已审计（#503） | 完成的 M1 Pro A/A 校准需要 M1 Pro 主机；本机不是 |
| Qwen3 TTS M1 Pro | #15 有完整 e2e、缺 A/A + 听音 | M1 Pro 主机 + 人工听音（30–60 min） |
| Qwen3-0.6B M4 ctx | 已到 MLX 平价（`runs/m4ctx-surround-r3`：1K candidate/MLX 1.00097，4K/16K < 1） | 无剩余可准入杠杆；更高 TTFT 杠杆要 owner 加准入规则 |
| Qwen3-0.6B M4 realQA | 校准 PASS、无 source gain | device-feedback 方向被 reopen 触发器挡住；本轮无新候选 |
| MiniCPM-OCR-Jev M4 | C3 已关（SDPA 22.97 lane、`gated_delta` 已定价、op 利用率 60.8–104.9% peak） | 无 |
| clef-flash9b M4 | gate 缺 `DATA_ROOT`；8 例 A/B 需 32 GiB 内存 | owner 数据根恢复 / 32 GiB 主机 |
| qwen-image21 M4 | 已收敛，owner 关闭提案在 CAMPAIGNS.md | owner 决定 |
| MiniCPM5 / dlite | stopped_incomplete / PARKED（reopen 条件明确） | 新候选或新算法 |

也就是说：**本轮最诚实的“下一件最有价值的事”是修记录，而不是再交一个
测不出结论的设备轮。** 这也与 owner 在 #499 的指示一致：“若你判断做不了或会落到
CLOSE，直接说清并关掉本单——不许为产出而硬做。”

## 3. 剩余缺口（不可恢复，如实登记）

1. **三个 campaign 目录不在 main**：`qwen3-m1pro-ctx-20261024`、
   `qwen3-m1pro-ctx-20261025`、`minicpm5-m1pro-ctx-20261028b`。它们的
   OBJECTIVE/manager 决策/events/原始冻结语料都不可从本仓库恢复；本轮**没有**
   伪造。需要 owner 从 M1 Pro 主机或快照 bundle 恢复。
2. **M1 Pro 原始收据**（bench log、gate 输出、A/A twin、语义评审）全部只在那台
   主机上；两份重构归档已经写明 `primary_evidence: unavailable`。
3. **106-C §4.4.2 / §4.4.3 仍未做**：完成的 M1 Pro A/A 校准需要主机与 owner
   授权；0.3% twin 规则与代码的对齐是 owner 的 dated amendment，worker 不得自行改。

## 4. 验证与复现

```
python3 scripts/check_ledger_archive.py
python3 scripts/build_run_index.py --check
python3 -m unittest tests.test_ledger_archive -v
python3 -m unittest tests.test_experiment_records_untracked -v
```

`runs/INDEX.md` 已重新生成（`scripts/build_run_index.py`，406 → **409** 个
tracked runs）。`tests/test_experiment_records_untracked.py` 确认新增的
`RESULT.md`/`META.md` 是唯一被跟踪的记录。

`python3 -m enginetailor.smoke` 在本机**跑不完**，且与本次改动无关：本机
`MacOSX27.0.sdk` 的 `libSystem`/`libc++` `.tbd` 是 malformed，torchinductor 的
C++ 链接步骤以 `unknown architecture` 失败（已知主机缺陷，见 `EXPERIENCE.md`
2026-11-04 条目）。**阳性对照**：在未改动的起点 `9b7b6478` 上跑同一条命令，
`/tmp/smoke-base.log` 与本次输出在 582–604 行逐行相同（同一 linker 错误）。
本轮没有改 `enginetailor/`，所以这既不阻塞也不构成本轮的证据。

## 5. 边界

- **零设备**：不取 Metal 锁、不加载模型、不跑 gate/bench、不建缓存。
- **不改判据**：oracle、gate、bench、suite、rank_stats、任何阈值一字未动。
- **不伪造**：两份重构归档逐条引来源；没有重测数字、没有补造历史台账行。
- 本轮的 `verdict: RECONCILE` 不是任何 source 收益，也不改变任何 cell 状态。
