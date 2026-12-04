---
run: clef-gate-census-20261115
issue: 389
round: 67
device_runs: 0  # 纯静态普查，不占设备、不起模型、不取 Metal 锁
lock_held: none（本轮不需要）
verdict: 待 RESULT.md
date: 2026-11-15
---

# #389 第 67 轮：注册 gate 的多重阻拦普查 —— 判据先落盘

> 本文件在跑普查**之前**落盘。判据一经落盘不改。
> 这份普查是**给 owner 做「78.125% 能否从 opt-in 变正式验收」决定的输入，不代替决定**。
> 本文件不写 KEEP/STOP，不对 78.125% 本身表态。

## 1. 要回答什么

#300 的 RESULT 只记了 `DATA_ROOT` 一个拦路虎（另有 2/11 份 RESULT 补记了 deadline）。
owner 要的是**完整阻拦清单**，一次给全，而不是一轮发现一个。

五个子 gate 各自独立列：

| 子 gate | 入口 |
|---|---|
| `qualify` | `enginetailor/models/clef_flash/qualify.py:218` |
| `gate.faithful` | `enginetailor/models/clef_flash/gate.py:163` |
| `controls` | `enginetailor/models/clef_flash/gate.py:105` |
| `explore_gate` | `enginetailor/models/clef_flash/explore_gate.py:250` |
| `bench.paired` | `enginetailor/models/clef_flash/bench.py:124`（含 `measure_current:197`） |

## 2. 判据（落盘后不改）

**C1 —— 不是硬编码清单。** 普查脚本**不得**内含任何 `DATA_ROOT` 具体路径、
任何受信文件的字面路径、或「DATA_ROOT 缺失」这类预设结论。
前置项必须由**读源码**得出（AST 解析五个入口及其在包内递归调用到的函数），
路径必须由**导入真实模块常量**解析（`protocol_contract.DATA_ROOT` / `BINDINGS` /
`PROTOCOLS` / `CAMPAIGN_PATH` / `EXECUTION_CAMPAIGN_PATH` / `DEADLINE`）。
验收方式：`grep` 脚本源码，不得出现 `clef-m4-phase0` / `Agent4Kernel` 等字面路径。

**C2 —— 现场检测，不猜。** 每个前置项必须有一次真实的
`Path.exists()` / `sha256` 比对 / `os.environ` 读取 / deadline 求值，
并在 JSON 里带上它检测到的**实际证据**（路径、存在与否、哈希是否相符）。

**C3 —— 输出形状。** JSON 每个子 gate 一条记录，含
`{gate, requires, present, blocked}`，`blocked ⊆ requires`，
`present ∩ blocked = ∅`，`present ∪ blocked = requires`。

**C4 —— 可重复。** 同一台主机连跑两次，除时间戳外 JSON 必须逐字节相同。

**C5 —— 与 #300 对账（owner 的验收条件）。**
- 本机被拦的**子项数 ≥ 5** → 与 #300 §5 的记录一致；
- **< 5** → 判为 **#300 记录有误**，在 RESULT 里明确报给 owner，不替 owner 改 #300；
- 发现 #300 **没记过**的阻拦项 → 在 JSON 里 `novel: true`，并在 RESULT 单列一节。

**C6 —— 两条路径都要给。**
- **重建**：要造哪些数据、量级、谁能造；
- **修订验收**：若接受「仓内冻结 suite + probability drift」替代，
  改**哪个文件**、能让**哪几个** gate 跑起来、**换来什么代价**。
两条都只陈述可行性与代价，**不建议选哪条**。

**C7 —— 零设备、不改判据。** 不跑模型、不取锁、不新建 ANE 包；
不改 `oracle` / 已有判据 / 任何已有 run 的证据。
本轮只新增 `experiments/` 下的只读脚本与 `runs/` 下的 META/RESULT。

## 3. 不在本轮范围

- 不恢复 `DATA_ROOT`，不重建任何受信证据；
- 不改 `protocol_contract.py` 的 `DEADLINE`（那是 owner 的契约决定）；
- 不对 78.125% 是否该转正式验收表态。
