---
slug: round129-direction-audit-20261119
issue: 564
round: 129
kind: 方向审计（零设备；只读既有收据、锁状态与 GitHub）
device_runs: 0
gate: NOT_RUN（无候选）
cell: qwen35-dlite-m4
verdict: DECISION（下一步 w8 target 投影 #525；#524 ctx4096 补测不值得设备窗）
summary: 下一步选 w8 target 投影（#525，上界 1.41× decode，已预登记，风险是 zh 只有 4 个 mismatch 余量）；#524 ctx4096 补测不值得 75 min——D1 用注册估计量在 ctx512 已 PARK_CONFIRMED（2.954，CI 2.937–2.979 vs 1.3869），ctx4096 逐行边际只会更高；VAE 0.06%、qwen3 prefill 0.66% 均 reject；restarter 的 19:54 restart 不是恢复证据（#565：wrapper proxy env 破坏 poller，本单是 owner 手动直连 node 重启后才到的）。
date: 2026-11-19
---

# RESULT — 第 129 轮：方向审计

- Issue: [#564](https://github.com/qhy991/EngineTailor-internal/issues/564)
- 日期: 2026-11-19
- `device_runs: 0`：两把 Metal 锁由 ane-weave EF3 扫描持有（PID 79338，
  `run_qwen_anew.py --stage scan`）；未加载模型、未做性能测量、未改 `enginetailor/`。
- 本轮不新开测量任务；交付是方向决策、上界论证与预登记引用。

## 0. 结论

1. **下一步选 w8 target 投影（#525）**：decode 上界 **1.41×**
   （120.124 → 85.33 ms/轮，34.68 → 24.64 ms/token）；S3 的通过线 0.80 对应至少
   **1.20×**。`runs/dlite-target-w8-screen-20261118/META.md`（`9faf2f1d`，
   `device_runs: 0`）就是预登记；设备空出后 ≤60 min 筛查。**风险是 zh 数值余量只有
   4 个 mismatch**（§3.2）。
2. **不补 #524 的 ctx 4096 格**：D1 用注册估计量在 ctx 512 已 **PARK_CONFIRMED**
   （m=2.954，CI [2.937, 2.979] vs 1.3869）；ctx 4096 的逐行边际只会更高
   （只有 SDPA 的逐行成本随 ctx 增长），单进程复测 3.107 与之一致。REOPEN 要求比
   测量值低 53%，单调性下不可能。D2 超出 target scope，D3 只是归因，D4 已由
   ctx 512 解。补测只能打印已知标签。
3. **VAE `ChannelNorm+SiLU`**：e2e 上界 **≈0.06%**（89 ms / 150 s）；op 级 7.9% 是
   融合/会计口径缺口，不是内存墙。**REJECT**。
4. **qwen3 prefill 局部缺口**：qkv/down/sdpa 三项合计 13.4 ms / 2.045 s = **0.66%**
   e2e；单看 qkv 0.27%，且 78.0% 本身是边际。**REJECT**。
5. **restarter 的 19:54 `action=restart` 不是恢复证据**：按 [#565](https://github.com/qhy991/EngineTailor-internal/issues/565)
   的对照，wrapper 的 proxy env 破坏 GitHub poller；本单的 trigger 是 owner 手动
   直连 node 重启后才到的。见 §1。
6. **不造任务**：没有新的零设备测量值得开；#525 的 probe 实现是下一轮的零设备前置
   （`probe/dlite_target_w8_screen.py` 目前不存在），实现后设备窗 ≤60 min。

## 1. 通道验证（本单的附带要求）

| UTC | 证据 | 读法 |
|---|---|---|
| 19:54:22 | `actions.log`: `rowid=542 age=20m armed=0 action=restart` | restarter 执行了重启命令 |
| 19:59–20:19 | 5 个 tick：`rowid=542 age=25..45m armed=0 action=skip` | 29 min 没有新 trigger；#565 的对照说 wrapper 重启后的进程不取 trigger |
| ~20:26–20:27 | owner 手动 `node .../lib/bin.js --profile multi-sa`（无 proxy env）；trigger `rowid=543`（#564）源时间 20:23:26Z，20:27:27Z 被接 | 工作的是直连 node 路径；issue 在通道死时创建，poller 在手动重启后才取到 |
| 20:29:23 | `rowid=543 age=0 armed=1 action=skip` | 通道现在接单；restarter 因新 rowid 重新 arm |

**结论**：`action=restart` 只证明命令跑了，不证明通道活了。#565 的对照实验
（wrapper 有 proxy env → 29 min 无 trigger；直连 node 无 proxy env → 立刻有 trigger）
给出了根因；本单被接是**手动路径**的证据，不是 restarter 的。`dispatch_health.sh`
现在报 `alive`（最后接单 20:27:27Z），与这条一致。

另：123/124/125/128 四个 ticket 在 11:02–19:02 之间停在 `pending`（128 的 prepare
在 19:23:06 被中止，报 `git fetch ... was stopped`），restarter 重启不会重试它们。
#565 的 proxy 根因是这几条的共同候选解释；修复归 #565，不在本单。

## 2. 方向表（上界口径）

| 方向 | 预期收益上界 | 依据 | 判定 |
|---|---:|---|---|
| **w8 target 投影（#525）** | **1.41× decode**（S3 通过线 ≥1.20×） | 7.14 GB 投影 → int8 g64 3.79 GB；verify 101.8 → 67 ms | **选它**；设备空出后 ≤60 min |
| #524 ctx4096 补测 | 0 ms 直接；只决定树形/并发标签 | D1 已可判 PARK；D2 超 scope；D4 已解 | **DROP**（除非要正式标签） |
| VAE `norm_silu` | **≈0.06%** e2e（89 ms / 150 s） | `runs/lane-utilization-20261118` §6 | REJECT |
| qwen3 prefill 局部 | **0.66%** e2e（13.4 ms / 2.045 s） | 同上；qkv M512 78.0% 是边际 | REJECT |
| dlite 树形投机 | 3.3–5.2% e2e，且需 D1 REOPEN | `BACKLOG` 轮成本轴 + 树形定价（覆盖率=1 也不回本） | CLOSED |
| dlite 并发/batching | T(4) ≤ 3.0× 吞吐，但每请求延迟变差 | #524 META D2；target README:70 明确 out of scope | 新 cell，owner 决定 |
| ASR/M2、TTS/M1 Pro | 未测 | #521 §7：无目标硬件 | BLOCKED |

## 3. 为什么是 w8（1.41× 的上界）

### 3.1 账

- 生产 decode 每轮 **120.124 ms**：draft 17.365 + verify 101.794 + select 0.965；
  加权接受 **3.4638 token/轮** → **34.68 ms/token**
  （`runs/dlite-decode-p0-20261113` §3、`runs/dlite-decode-accept-20261113`）。
- 每轮权重字节 **9.748 GB**（verify 86.3% = 8.412 GB）；32 层投影 **7.14 GB**。
  int8 g64 每权重 8 + 2×16/64 = 8.5 bit → **0.53125×** = 3.793 GB，
  省 **3.347 GB = 每轮字节的 34.3%**、verify 字节的 39.8%。
- w8 的 verify 字节下界 = (8.412 − 3.347) / 97.5 = **51.9 ms**；bf16 实测 verify
  比它的字节下界 86.3 ms 高 15.5 ms，按同一非字节开销，w8 预测 **≈67 ms**
  （#525 META §2 的 0.66 比值）。
- 新每轮 = 17.365 + 67 + 0.965 = **85.33 ms** → **24.64 ms/token**，
  **上界 1.408×**。S3 的通过线 w8/bf16 ≤ 0.80 → verify 81.4 ms → 28.8 ms/token →
  **至少 1.204×**。o256 的 e2e 还会被未变的 prefill 摊薄，所以上界按 decode 读。

### 3.2 数值余量

| 语言 | 位置数 | bf16 基线 | 阈值 matched | 允许 mismatch | 基线 mismatch | 余量 |
|---|---:|---:|---:|---:|---:|---:|
| zh | 450 | 0.98889 | 441 | 9 | 5 | **4** |
| en | 2533 | 0.99171 | 2483 | 50 | 21 | 29 |
| 总体 | 2983 | 0.99128 | 2924 | 59 | 26 | 33 |

**zh 是约束项：w8 最多再加 4 个 mismatch 就要 STOP**。#525 的预测本身就是
“zh 贴线 0.978–0.988、低把握”，所以筛查很可能 STOP——但这正是它的价值：
60 min 的筛查替代一个候选任务的全部成本。

### 3.3 预登记与依赖

- `runs/dlite-target-w8-screen-20261118/META.md` 已冻结（`9faf2f1d`，
  `device_runs: 0`，测前一字不改）：S1 teacher-forced（总体/zh/en ≥0.98）、
  S1 控制（+1 mod V 必须 FAIL）、S2 投机自洽（≥0.98，EOS/预算）、S3 verify(1,8)
  w8/bf16 ≤0.80（ctx 512 与 4096），全过才 DISPATCH，设备 ≤60 min。
- #525 的 “Blocked by #524” 是**计时方法验证**。ctx 512 半边已满足：四段和与
  整前向在 (1,1)/(1,8) 差 +1.1%/+0.7%，投影 76.1 ms 高于字节下界 73.2 ms
  （D4 的缺陷线是 0.95×73.2 = 69.5 ms）。所以不需要 ctx4096 重跑来解锁 S3。
- 筛查不准入：候选还要引擎开关 + `gate_final` + bench ABBA + 完整答案语义评审。

## 4. 为什么 #524 ctx4096 不值得 75 min

D1 的规则（#524 META §4）是对 R ∈ {8,12,16,24,32} 的 v(1,R) 做 OLS，盈亏平衡
**1.3869 ms/行**（树定价的 draft-免费读法；`runs/dlite-decode-tree-pricing-20261113`）。

用 #524 自己的 `judge_d1()` 和归档收据重算 ctx 512（两进程、G1/G2/G3 全过、
swapout 增量 0）：

```text
ctx512:  m_hi = 2.9541,  bootstrap 95% CI [2.9368, 2.9789],  PARK_CONFIRMED
ctx4096: 单进程 m = 3.1074, 窗内 bootstrap [3.0623, 3.1441]（描述，不判）
```

**单调性**：verify 的逐行边际 = 投影（与 ctx 无关）+ GDN（与 ctx 无关）+
SDPA（随 ctx 增长）+ lm_head（与 ctx 无关），所以 m(4096) ≥ m(512)。即使取
ctx512 的 CI 下界 2.937，也高于 1.3869 一倍以上；REOPEN 要求 CI 上界 < 1.3869，
即比测量值低 53%，在单调性下不可能。ctx4096 单进程的 3.107 与这个预测一致。

其余三项：**D2** 的 batching 被 target README:70 明确划出候选引擎范围，
要开新 cell 是 owner 决定；**D3** 只是归因；**D4** 已被 ctx512 的 76.1 ms /
73.2 ms 对账解掉。**ctx4096 补测只剩“打印正式标签”这一个作用**；若 owner
只需要记录完整，可以跑，但它不会改变任何方向。

复算（归档收据 sha256 见 #524 RESULT）：
`ctx512-fwd-rerun.json` `888a8846…`、`ctx512-rev-rerun.json` `bde27ee4…`、
`ctx4096-fwd-rerun.json` `3af74500…`；脚本用
`probe/dlite_verify_shape_grid.py` 的 `point_table()` / `judge_d1()`。

## 5. 其余方向的价格

- **VAE `ChannelNorm+SiLU`**：op 级 7.9% 是 5 个逻辑 pass 的融合/会计缺口
  （干净窗口 51–71% 真实流量），改到 80% 也只省 89 ms / 150 s = **0.06%**。
  实现成本换不回可见收益；owner 已把 e2e 0.06% 写在方向上。
- **qwen3 prefill**：qkv M512 47.0→41.5 ms、down 33.5→31.1、sdpa T512 15.9→10.4，
  合计 13.4 ms / 2.045 s = **0.66%**；qkv 78.0% 的 5.8% 跨度跨 80 线，属边际。
- **树形**：树定价已证明 `4^7` 形状里能回本的是 **0/16384**（覆盖率=1 也不够）；
  新 m=2.95–3.11 只会更稳。不重开。
- **batching/并发**：吞吐上界 T(4) ≤ 3.0×，但每请求延迟变差，且要新 target、
  改 README:70 的 scope——owner 的事，不是本轮候选。
- **ASR/M2、TTS/M1 Pro**：无目标硬件；#521 §7 已注明。
- **CI/测试覆盖（#526/#530/#534）**：不是模型方向；workflow 编辑仍被 token 的
  `workflow` scope 挡住（#529），不在本轮。

## 6. 决定、下一步与限制

**下一步（设备空出后）**：#525 的 S1/S2/S3，干净窗口（无 ane-weave 常驻；
preflight swap used <3 GB、磁盘 ≥15 GB、load1 <4）。当前实测：锁被 PID 79338 持有、
swap 903 MB、盘 20 GiB、load1 4.03 —— 不满足，等。

**下一轮零设备**：实现 `probe/dlite_target_w8_screen.py` + CPU 单测（按 META §4），
再用一次 ≤60 min 窗口跑 S1/S2/S3。本轮不实现，因为本单要求是方向 + 上界 +
预登记，且盲写设备 probe 的验证成本应单独成轮。

**不要做**：为 D1 重跑 #524 ctx4096；实现 VAE norm_silu；开 qwen3 prefill 轮；
改 #524/#525 已冻结的 META。

**限制**：D1 的 ctx512 结果是描述性的（META 只在 ctx4096 判），ctx4096 单进程 CI
是窗内 bootstrap；本轮无设备、无 gate、无 e2e；1.41× 是接受数不变时的纸面上界，
实际由 #525 S1–S3 判定。
