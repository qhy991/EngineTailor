# DLite 第一阶段回归清单（KEEP / swap·RSS 上限 / 中止条件）

适用 target：`qwen35-4b-dlite-m4-bf16-v1`（Qwen3.5-4B + DLite，M4 16 GiB，BF16 B1）。
机器可读版本：[`regression.json`](regression.json)；它与 `workload.json` 的 26 个 id、
权重与 timing 标志逐一对齐（`tests/test_dlite_regression_checklist.py` 检查）。

> 状态：本清单是**预注册口径**，落盘于本批任何测量之前；本批（#328）不加载模型、
> 不跑 gate/bench、不碰 Metal 锁。dlite-prefill-ane 的 P0a/P0b/P1/S0 已按
> [#327](https://github.com/qhy991/EngineTailor/pull/327) 收档 STOP + PARK；本清单不重开方向，
> 只作为下一次 owner 批准窗口的执行/验收口径。第一阶段 = P0a / P0b / P1。

## 1. 26 例清单

### 1.1 10 个 timing case（权重合计 1.0）

| id | group | lang | prompt tokens | weight |
|---|---|---|---:|---:|
| `tool-zh-search` | short | zh | 407 | 0.075 |
| `tool-en-route` | short | en | 85 | 0.075 |
| `code-zh-fix` | short | zh | 78 | 0.075 |
| `code-en-test` | short | en | 89 | 0.075 |
| `retrieve-en-summary` | short | en | 133 | 0.10 |
| `history-zh-plan` | short | zh | 172 | 0.10 |
| `qwen35_4b-agent-4096` | long | en | 4096 | 0.15 |
| `qwen35_4b-agent-8192` | long | en | 8192 | 0.15 |
| `qwen35_4b-documents-2048` | long | en | 2048 | 0.10 |
| `qwen35_4b-documents-8192` | long | en | 8192 | 0.10 |

### 1.2 16 个零权重 guard case（final qualification 必须全跑）

| id | group | lang | prompt tokens |
|---|---|---|---:|
| `tool-en-read` | short | en | 401 |
| `tool-zh-json` | short | zh | 89 |
| `code-en-fix` | short | en | 85 |
| `code-zh-review` | short | zh | 78 |
| `retrieve-en-exception` | short | en | 2110 |
| `retrieve-zh-exception` | short | zh | 2115 |
| `retrieve-zh-table` | short | zh | 103 |
| `history-zh-correction` | short | zh | 174 |
| `history-en-plan` | short | en | 158 |
| `history-en-correction` | short | en | 158 |
| `qwen35_4b-agent-16384` | long | en | 16384 |
| `qwen35_4b-agent-32768` | long | en | 32768 |
| `qwen35_4b-documents-1024` | long | en | 1024 |
| `qwen35_4b-documents-16384` | long | en | 16384 |
| `qwen35_4b-documents-32768` | long | en | 32768 |
| `qwen35_4b-documents-4096` | long | en | 4096 |

逐例规则：timing 10 例进加权主指标；guard 16 例零权重但不许出现 **>3%** 的时延或语义回退。
26 例全部进 `gate_final`；完整答案语义评审也是 26 例，不得只挑 timing 例。
**子集不能冒充注册覆盖**：4K/8K 子集的 gate 或 bench 结果不是 P2a/P4 的完整证据。

## 2. KEEP 判据（第一阶段）

### 2.1 P0a — prefill 只读分解

| # | KEEP | 不满足 |
|---|---|---|
| ① | 10 个 timing 例加权 prefill ≥ **25%**（short 组单独只有 20.2%，不能扛线） | <20% → **STOP**；20–25% 默认 STOP 写收据，只有 owner 明确要求才做 12.5% 探针 |
| ② | 8K 非 MLP GPU 窗口 ≥ **1.0 s**（25% ANE 腿需 0.76 s；≥2.0 s 才给 50% 机会） | <0.8 s → **STOP**；0.8–1.0 s 默认 STOP 写收据 |
| ③ | `agent-8192` 的 prefill 与 18.83 s GPU-only 模型差 ≤ **15%** | 先解释口径，再决定，不得直接 GO |
| ④ | RSS/swap 在下方 caps 内 | 超帽按硬中止 |

测法要求：production pass 与 sectioned pass 分开；sectioned pass 的段边界 `mx.eval`
只用于拆窗口，不混进 production 数。

### 2.2 P0b — 16K/32K TTFT（条件阶段）

| # | KEEP | 不满足 |
|---|---|---|
| ① | 32K TTFT 在 RSS ≤10 GB、swap 增长 ≤0.5 GB/visit 下测得 | RSS >10 GB 或 swap >4 GB → 32 GB 门控；标 hardware-gated，**不**因此停 P2a |

### 2.3 P1 — ANE fit（只读但占设备）

| # | KEEP | 不满足 |
|---|---|---|
| ① | `all_on_neural_engine` 放置成立 | 出现 CPU/GPU 回退 → STOP |
| ② | rate ≥ **4.5 TMAC/s** | <4.0 → STOP |
| ③ | isfinite 且 corr ≥ **0.99**（真实激活） | <0.99 → STOP |
| ④ | 25% 程序 + 模型 device peak ≤ **15 GiB** 且 RSS ≤10 GB | 超驻留 → STOP |
| ⑤ | 预测 prefill ≥ **10%** | <10% → STOP |
| ⑥ | async trailing eval ≤10% ANE 时间；同序 GPU-only 臂的 schedule 税 ≤2% | 超线 → 不建该路径 |

P0/P1 的 KEEP 只表示**进入下一阶段**；源码准入仍要看 `gate_final`、`bench.py`、
语义评审和 26 例逐例回退。

## 3. 资源上限

| 阶段 | RSS 上限（判定） | device peak（只报告） | 启动 swap used | 窗口 swap 增长 | 磁盘 | 锁 / 单次硬帽 | 窗口 |
|---|---:|---:|---:|---:|---:|---|---:|
| P0a | 10 GB | ~10.8 GB MLX（8K bench） | <3 GB | ≤0.5 GB/visit | ≥15 GB | 双锁独占；15 min/visit | 6 h |
| P0b | 10 GB | gate all-26 ~12.5–12.6 GB | <3 GB | ≤0.5 GB/visit | ≥15 GB | 双锁独占；25 min/visit | 3 h |
| P1 | 10 GB | 25% 程序 + 模型 ≤15 GiB | <3 GB | ≤0.5 GB/point | ≥15 GB | 双锁独占；10 min/point | 8 h |

- **RSS 是 owner 2026-11-08 的判定口径**（`ru_maxrss`，由 `window.py` 的单一子进程
  `getrusage` 记录）；MLX/device peak 只报告，不单独作否决。
- **RSS 与 MLX peak 不能相加**：一个是进程真实常驻，一个是 allocator 高水位；
  `runs/minicpm5-wf-probe-3` 的教训是不要把「程序 wired 4.9 GB」与「engine 10.13 GiB」相加。
- P2a/P2b/P3 的上限见 #326 阶段表；本批只落第一阶段，不提前放宽 P2 的 10 GB。
- 磁盘预检 **≥15 GB**；free <8 GB 硬停。Core ML 临时目录（`$TMPDIR` 的旧
  `mlpackage`/`mlmodelc`）在开窗前清理，编译缓存放命名目录。

## 4. 中止条件

### 4.1 硬中止（立即 kill 进程组、标 VOID、释放锁、写收据）

- RSS 超过该阶段上限**一次**；
- swap used >4 GB（16 GiB 阶段；32 GB 阶段 >2 GB），或单 block swap 增长 >1 GB；
- free disk <8 GB；
- thermal pressure ≥2；
- 另一个测量 lane 启动或抢锁；
- 连续 **2 次** visit 超过硬超时；
- 等外层锁 >10 min（不启动，记录后释放）；
- 子进程 CPU 增量连续 **3 个心跳（90 s）为 0**，且 phase 不是 load/compile。

### 4.2 软停（结束本阶段、保留收据、不自动重启）

- 单次 visit 超时：**只允许 1 次重试**；第 2 次按硬停；
- `GATE FAIL` / `CONTROL FAIL`；
- 完整答案语义评审缺失、不确定或回退；
- 26 例中任一例回退 **>3%**；
- 预测增益低于该阶段 STOP 线（P1 的 10%，P0a 的 20%/0.8 s）；
- Core ML 编译 >5 min/程序，或程序集驻留超帽。

### 4.3 心跳与超时

- 每 **30 s** 一行：`ts, stage, block, visit, phase, parent_pid, child_pid,
  child_cputime_s, child_cpu_delta_s, rss_mb, swap_used_mb, swapouts, disk_free_gb, elapsed_s`。
- 看的是**子进程 CPU 增量**，不是 supervisor 的 0% CPU；#209 的三次误判就来自看错对象。
- 超时顺序：`sample <child_pid> 3 -file <stack>` → `kill -TERM -<pgid>` → 等 10 s →
  `kill -KILL -<pgid>` → 保存 stdout/stderr。kill 的是**进程组**，只杀 wrapper 会把
  刚抢到锁的子进程孤儿化。
- 锁只由窗口最外层的一层 `orchestrate/lock_run.py` 持有；**绝不在 `lock_run` 里再套
  `lock_run`**，也不 per-visit 抢锁（#209 的 flock 饥饿与 #244 的 ABBA 死锁）。
- 窗口开始前显式告知监控方：supervisor 0% CPU 是正常 wait，不是挂起；失败不自动重启。

### 4.4 Block 的 VOID（与上面的 runaway guard 不同）

一个 block 在 `rank_stats.contaminated` 下作废：swap-outs >1 GiB、swap used 增长
>256 MB、或 block 两端任一 thermal >0。16 GiB 主机上空闲桌面内存每个 block 都会被
换出一点，所以不能用「任何 swapout」作废整块（owner 2026-10-30 amendment）。
另外，同一 arm 两次 visit 的答案不一致 → unstable block，不进 verdict。

## 5. 回滚与收据

- baseline = **安装的回滚路径**，resolve 成 commit 记录；不是固定旧锚。
- gate/control/语义/逐例回退任一失败 → 回到该 commit；不合并、不部分应用、
  不在看到数字后改阈值。
- 一个窗口内完成该窗口的 gate + 完整 paired block 集（≥5 个有效 block）；
  **不跨窗口持锁**，也不把上一窗口的 block 与下一窗口混成一个 verdict。
- 收据：`gate_receipt.json`、`baseline.json`、`plan.json`、`pins.json`、
  `visits/*.stdout.log`、`visits/*.stderr.log`、`visits/*.heartbeat.jsonl`；
  超时/中止时另存 `*.stack.txt`。

## 6. 本批（#328）的 CPU-only 验收

- `python3 -m unittest tests.test_qwen35_dlite_baseline tests.test_qwen35_dlite_window
  tests.test_dlite_gate_path tests.test_dlite_regression_checklist` 全绿；
- `python3 -m enginetailor.models.qwen35_dlite.baseline --plan` 与
  `python3 experiments/dlite-prefill-ane-20261113/run_gate.py --dry-run` 只打印，不建输出、
  不加载模型；
- 没有 `Engine` 加载、没有 `lock_run`、没有 Core ML 编译产物；
- `regression.json` 与 `workload.json` 的 26 个 id / 权重 / timing 标志逐一对齐。
