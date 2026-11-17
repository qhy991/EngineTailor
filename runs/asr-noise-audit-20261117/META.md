---
run: asr-noise-audit-20261117
issue: 497
round: 106-A
kind: 零设备归档审计（只读 EXPERIENCE.md 与 62 个 runs/ 归档；无模型加载、无设备命令、无锁、无源码改动）
device_runs: 0
device_time: 0 s（本轮没有任何设备命令）
lock_held: 未取（零设备）
base: 10f4bd01
verdict: 主因是「测不出」而不是「没收益」——19 次真正做了候选性能对比的 STOP 里 14 次 UNRESOLVED；另 9 次 A/A 标定自己 FAIL、19 次没做性能判定、2 次测量坏了；只有 5 次 NO-GAIN
date: 2026-11-17
---

# META — 第 106-A 轮：ASR/M2 零收益真因

## Scope

issue #497 要求把 `qwen3-asr-17b-m2-bf16-offline-v1` 的 49 次 STOP 逐条归因，
分清「确实没收益（NO-GAIN）」与「测量分辨不出（UNRESOLVED）」，并回答三个问题：

1. 49 次 STOP 的分类计数 + 代表条目；
2. A/A 差值的分布（中位/最大）、效应量上限、试过哪几种 A/A 设计、还有哪些降噪手段；
3. 二选一结论：关 lane，还是修度量。

纪律：零设备、只读归档、不改判据/gate/阈值；若结论涉及换指标，只说「需要 owner 决定」。

## Inputs（全部是仓内已合并记录，没有一件是本轮测的）

| 用途 | 路径 |
|---|---|
| 62 次尝试的台账（13 FAIL + 49 STOP） | `EXPERIENCE.md:144-274`（按 `campaign-merge **asr-m2-*` 逐条解析） |
| 每次尝试的归档报告与统计量 | `runs/asr-m2-*/RESULT.md`（62 个目录，1:1 对应台账） |
| 每次尝试的归档元数据 | `runs/asr-m2-*/META.md` |
| A/A 设计协议名与背景 | 各 `RESULT.md` 引用的 `AA-*-PROTOCOL-20261007.md`、`SHARED-VIEW-AA-PROTOCOL.md` |
| 负载/内存压力观察 | 各 A/A / source-pair `RESULT.md` 的 host-summary（load、swap、free-memory） |
| 阶段份额 | `runs/asr-m2-aa-calibration/RESULT.md`、`runs/asr-m2-op-final-qualification/RESULT.md` |

**没有读到的**：raw 证据目录（`analysis.json`、`raw.jsonl`、`arm-*.json`、`evidence/`）不在
Git 里（`.gitignore:24-27` 只保留 `RESULT.md`/`META.md`），本机也没有
`/Users/haiyan-infiniai/Agent4Kernel` 归档盘。因此本轮的所有区间、SD、per-case 比值
都是**从归档报告里抄录**的，不是从原始样本重算的；由中位数能反推的量（如聚合 B/A）
当场复核过算术。这个限制写在 RESULT §3.4。

## Method

- 用脚本解析 `EXPERIENCE.md` 的 `campaign-merge` 行，得到 62 条（49 STOP / 13 FAIL），
  与 `runs/asr-m2-*` 的 62 个目录一一对上；
- 对 49 个 STOP 逐个读 `RESULT.md` 的 front matter（`verdict`、`calibration_status`、
  `metric_before/after`、`direction_reason_code`）与正文的 Judge/Decision 段；
- 按四个标签归类：**NO-GAIN**（候选更慢或相同，有配对区间支持）、**UNRESOLVED**
  （效应量小于噪声，测不出）、**BROKEN**（测量本身坏了：0 臂、0/224 replay、超时）、
  **OTHER**（能力/诊断/资格化轮，合同规定 STOP，没有做性能判定）；
- 9 个 A/A 标定任务单独成组（它们不是候选结论，而是「这台机器测不准」的直接证据），
  在计数表里并入 UNRESOLVED 但单列；
- A/A 差值分布：取 9 组端到端 A/A 的聚合 B/A 偏差、90% 区间、per-quartet log SD、
  54 个 per-case 比值；局部 op 级 AA 用 state-band 失败数补充；
- 效应量上限：取 19 次候选对比的 e2e/局部点估计与区间，和 A/A 的零分布并排比较；
- n 的投影：用观测到的 per-quartet log SD 中位数 5.8% 做 `1.833·SD/√n` 的算术投影，
  标明是投影不是承诺。

## Counts

| 标签 | 条数 | 其中 |
|---|---:|---|
| NO-GAIN | 5 | 3 条 AB 区间整段在更慢侧；2 条 AA 过、点估计更慢但 CI 只能排除 >1-2% 的收益 |
| UNRESOLVED | 23 | 14 条候选对比 + 9 条 A/A 标定 FAIL |
| BROKEN | 2 | `shared-weights-aa-r2`（0/40 臂）、`kv-growth-consumer`（0/224 replay） |
| OTHER | 19 | 5 条 astra 能力轮、4 条 10h 能力轮、3 条资格化、5 条诊断、2 条 custody |
| **合计** | **49** | |

另有 13 次 FAIL 不在 49 内：11 次启动器/超时（0 臂、12/40、29/40）、1 次 pipeline 896
上限、1 次语义交付失败——它们同样不能当作「没收益」的证据。

## Limits

- 归档只有报告，没有 raw 样本；区间和 SD 是抄录，未独立重算。
- host load/swap 是各报告里的关联观察，不是因果隔离；「噪声源」写的是最可能项。
- 本轮零设备，没有新增任何测量；所有「投影」都标明是算术投影。
- 台账 62 条与 62 个归档目录一致；标题写 47、正文与台账是 49，按 49 计（RESULT §3.4）。
