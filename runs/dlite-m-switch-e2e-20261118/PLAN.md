---
slug: dlite-m-switch-e2e-20261118
title: 第 124 轮：把 M 开关的 −20.5% 推到 e2e——先查真实解码 M（#551）
kind: 预注册 + 只读设备形状审计；只加载生产引擎与注册权重（加载调度见附记 B），不改 `enginetailor/`、oracle、gate、workload、判据，不产生候选
device_runs: 0
gate: 条件式——仅当 Part A 触发 M≥16 时跑 `gate_final`；TRIGGER-FREE 时无候选，引用同一 `engine.py`（sha256 7874b298…）的既有 GATE PASS
cell: qwen35-dlite-m4
issue: '#551'
related: '#540 / PR #542（M 开关：M=16 119.39→94.88 ms，−20.5%）；#533（跳变 = `gemv_wide` 的 `passes=(M+4)/5≤3`）；#524（verify 形状网格）；#508/#510（本度量链的分辨极限）；target README（serial B1；batching/concurrency out of scope）'
---

# PLAN：真实解码 M 的形状审计与 e2e 决策（预注册）

**本文件在任何设备运行之前 commit + push，`device_runs: 0`；测量之后一字不改。**
探针 `probe/dlite_decode_m.py` 与 CPU 测试 `tests/test_dlite_decode_m.py` 与本文同一次 commit 推送；
设备上跑的就是这一版（`plan()` 可见两例、32 token、阈值 16）。

## 0. 缺口与已付费事实

第 122 轮（#540 / PR #542）确认：MLX 0.32.3 没有 matmul kernel 选择；`gemv_wide` 只在
`passes=(M+4)/5≤3`（M≤15）启用；M≥16 落到 47–61 GB/s 的 steel GEMM。可控旋钮是调用方按 M 切换：
M≤15 用生产 `a`，M≥16 用转置方向 `c4`。实测 M=16 加权投影 119.39→**94.88 ms（−20.5%）**、
M=32 125.55→103.26（−17.8%）、M≤8 0.98×（仍走 `a`）。

**但那只是单层算子。** 要让这 −20.5% 进 e2e，生产解码步的 verify 投影必须真的出现 M≥16。
本轮 Part A 先用真实权重、真实注册 case 把 `nn.Linear` 的输入形状逐调用读出来，再决定要不要实施。

已知但**不算测过**的事实：`contract.BLOCK = 8`（anchor+7 proposals）；`Target.forward` 收到
`verify = [anchor] + props`；`PREFILL_STEP = 512`；target README 声明 serial B1。这些是常量与代码，
本轮要的是运行时 shape。

## 1. 测什么（写死）

- 权重：`~/Agent4Kernel/models/Qwen3.5-4B-851bf6e`、`~/Agent4Kernel/models/Qwen3.5-4B-DLite-bf98d74`，
  `contract.model_identity(..., full=True)` 绑定（模型/草稿文件哈希）。
- workload：`targets/qwen35-4b-dlite-m4-bf16-v1/workload.json`（26 例注册集）中的两例真实 timing case：
  - `code-zh-fix`（78 prompt tokens，最短）
  - `qwen35_4b-documents-2048`（2048 prompt tokens，覆盖多块 prefill）
  两例各跑 `Engine.generate(prompt_ids, 32, contract.EOS)`。生成长度取 32 只为控制窗口时间；
  verify 的 M 由 `block=8` 和结构决定，与生成长度无关。
- 仪器：引擎建好后包装 `mlx.nn.Linear.__call__`，逐调用记录
  `M = prod(x.shape[:-1])`（MLX 把共享权重的 batch 折进 M 后 matmul 实际看到的行数）、
  `batch = prod(x.shape[:-2])`、以及 phase。phase 由包装 `Target.prefill` / `Engine.generate` /
  `Draft.propose` 标记：
  - `prefill`：`Target.prefill` 及其内部的 `Target.forward`；
  - `verify`：`Engine.generate` 里的 `Target.forward(verify, cache, capture=True)`；
  - `draft`：`Draft.propose` 内的投影（旁证，不是本开关的作用域）。
  同时记录每个 `Target.forward` 的 token 行数与该 forward 内的 Linear 调用数（交叉校验；
  预期 248 次 = 7.138 GB 的 32 层投影）。
- 不改 MLX、不改 `enginetailor/`、不写候选；探针只读权重、只调生产 `Engine.generate`。

## 2. 判据（写死，此后不改）

- **TRIGGERED**：`verify` 相位存在任一 target Linear 调用 `M≥16`。此时报
  `rows≥16` 的 verify 调用占比、触发的 verify forward 占比，然后按 §3 实施开关并做有界 e2e。
- **TRIGGER-FREE**：`verify` 相位所有 target Linear 调用 `M≤15`。此时 `ms` 开关在注册 workload 的
  decode 路径里两臂是**同一实现**（都走 `a`），e2e 收益恒为 **0 ms / 0%**；这不是"测不出"，
  而是"开关不被选中"。#542 的 −20.5% 是相对 M=16 的慢路径，生产从不发 M=16。
  prefill 的 M=512/511 **不改变**该判定：#542 只测过 M≤32 的 verify 投影；把开关全局应用到 prefill
  是另一条未经测量的杠杆，不在本单范围，**不做**。
- **UNRESOLVED** 只用于窗口无效（preflight/guard 失败、receipt 缺失），不得用来描述"无触发"。
- 报告内容（写死）：每个 phase 的 M 直方图、verify forward 数、每 forward 的 Linear 调用数、
  verify 的 max M、`M≥16` 占比；两例的 prompt tokens / rounds / 生成 tokens；峰值内存；
  窗口前后 host facts 与 guard 结论。

## 3. 如果 TRIGGERED：有界 e2e（预注册）

- 实施：caller-side，仅作用于 decode verify（`Target.forward(capture=True)` 期间），不改 MLX；
  prefill 不切换（未测）。目标 README 把 batching/concurrency 列为 out of scope，**不通过改 batch
  制造 M≥16**。
- 赢判据：`enginetailor.models.qwen35_dlite.bench` 对 `origin/main` 的 ABBA/BAAB 配对，
  `rank_stats.timing_verdict` 的 `admitted: true`（含 per-cell 回归 guard）**且** `gate_final`
  GATE PASS；A/A 用 `--twin` 标定。
- 预算：设备 **≤ 45 min**。若窗口内凑不满 5 个有效块，只报 bound/partial，**不主张 e2e 准入**；
  这种情况下结论仍是"未验证"，不是"无收益"。

## 4. 设备卫生与预算（写死）

- 两把 Metal 锁由外层 `orchestrate/lock_run.py` 一次持有
  （`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`），
  `--acquire-order argument --acquire-timeout 600`；探针 `--window` 内部不再加锁。
- 预检：swap used < 3000 MB、磁盘 ≥ 15 GB、thermal 0、1-min load < 4；失败则本窗口不测。
- 守卫：`window.run_guarded`，进程 timeout 480 s、RSS cap 12 GiB、swap growth cap 512 MB、
  heartbeat 30 s；记录窗口前后 host facts。**附记 A 后改为 1200 s（见文末），判定式不变。**
- 预算：形状审计 ≤ 8 min（模型加载约 1 min + 两例生成）；gate 只在 TRIGGERED 时跑。
  TRIGGER-FREE 时不重跑 23 min 的 gate：当前 `engine.py` sha256
  `7874b298e3d6df269022a7631da558e30b78f7ea47d15fcf5d826aa0eeba7e74` 与 `runs/dlite-compose`
  在 `1ae648b8` gate 过的文件逐字节相同，引用其 **GATE PASS 0.99128 / 自洽 2917/2917**。
- 归档：`runs/dlite-m-switch-e2e-20261118/`，原始 receipt 留本盘（不入库），RESULT 里写全判定所需的数字。

## 附记 A（2026-11-18，先于确认测量）：窗口 1 在加载阶段被 GPU 超时打断，只放宽机械 guard

窗口 1（14:01:44–14:06:36Z）预检全过（load 2.03、swap 640.69 MB、disk 17.44 GiB、thermal 0），
但 `Engine(...)` 的 `mx.eval(model.parameters())` 在冷读 `/Volumes/T7`（实测 ~45 MB/s，9.9 GB 权重）
时抛 `RuntimeError: [METAL] Command buffer execution failed: Caused GPU Timeout Error`，进程退出 1，
没有 `process.json`，**没有产生任何形状测量**（`device_runs` 仍为 0；窗口收据保留在
`runs/dlite-m-switch-e2e-20261118/shape/window.json`）。这与 #540 附记 A 同类：是机械/环境失败，
不是判据失败。只改两处 guard 常数（`PROCESS_TIMEOUT_S` 480→1200 s、`WINDOW_BUDGET_S` 900→1800 s），
让冷读 + 加载 + 两例生成能在同一窗口内完成；cases、threshold=16、TRIGGERED/TRIGGER-FREE 判定式、
`M = prod(x.shape[:-1])` 定义、phase 划分**一字未改**。新常数随本附记先 commit + push，再做确认测量。

## 附记 B（2026-11-18，先于确认测量）：生产 eager load 在本机 T7 上确定性地触发 GPU watchdog；审计改用 lazy + 逐张量驻留

窗口 2（14:07:39–14:11:50Z，guard 已放宽到 1200 s）在同一个位置再次失败：`mx.eval(model.parameters())`
抛同一个 `[METAL] ... GPU Timeout Error`，进程退出 1，`elapsed_s 216.6`、`max RSS 2.72 GB`，
没有 `process.json`。两次同点失败说明不是偶发。机制与盘速一致：模型权重自 2026-11-16/17 起经
`/Users/haiyan-mini/models/...` 符号链接指向 `/Volumes/T7`（实测 ~45–60 MB/s）；mlx-lm 默认的
`lazy=False` 把全部 8.4 GB 参数的驻留放进**一个** `mx.eval`，Metal command buffer 在等磁盘页时
撞上 GPU watchdog（~30 s），与量的多少无关。历史 gate/bench 在权重搬到 T7 之前，故不矛盾。

**只改审计的加载调度，不改判定、不改 forward。** 探针现在：
1) 用 `lazy=True` 让 mlx-lm 跳过一次性大 `mx.eval`；
2) 先按 8192 行分块预读 tied embedding（`model.language_model.embed_tokens.weight`，1.27 GB）的页；
3) 构造 `Engine` 后**逐张量** `mx.eval` 所有参数（每个 command buffer 只等一个张量，最大 47 MB；
   embedding 已预热），再跑一字未改的生产 `Engine.generate`。
受审对象仍是生产 `Engine` 与注册权重；**只有"权重何时驻留"不同**，`M` 是前向张量形状，与加载调度无关。
`--eager-load` 保留生产加载，供权重在本地快盘的机器复跑。receipt 记录 `load.mode` / `leaves` /
`materialize_s`；窗口 1–2 仍不计入 `device_runs`。

## 附记 C（2026-11-18，先于确认测量）：APFS 的 `._*` 伴生文件被 `*.safetensors` 匹配；只修过滤

窗口 3（14:13:54–14:17:19Z）在 `prewarm_embedding` 的第一步失败：
`Path(model_dir).glob("*.safetensors")` 同时匹配了 APFS 的 AppleDouble 伴生文件
`._model.safetensors-0000{1,2}-of-00002.safetensors`（4 KB，不是 safetensors），
`safe_open` 抛 `SafetensorError: Error while deserializing header: header too large`。
失败发生在读 embedding 之前，**没有读任何权重、没有形状测量**（`device_runs` 仍为 0）。
修法只有过滤：`tensor_files()` 排除 `._` 前缀，CPU 测试覆盖该过滤；cases、threshold、
判定式、加载调度均未改。新过滤先 commit + push，再做确认测量。

## 附记 D（2026-11-18，先于确认测量）：bf16 不是 numpy dtype，prewarm 改读原始字节 span

窗口 4（14:18:04–14:21:24Z）在 `prewarm_embedding` 的 `safe_open(..., framework="numpy")`
切块读取时失败：`TypeError: data type 'bfloat16' not understood`——safetensors 的 numpy
后端无法解释 bf16。失败发生在任何权重驻留与生成之前，**没有形状测量**（`device_runs` 仍为 0）。
修法：直接从 safetensors 文件头读 `data_offsets`，按字节 span 分块预读（不经过 numpy，
不做 dtype 解释）；CPU 测试用伪 bf16 shard 覆盖 offset/长度/形状。cases、threshold、判定式、
逐张量驻留调度均未改。新实现先 commit + push，再做确认测量。

## 附记 E（2026-11-18，测量之后，不改判定）：窗口 5 在逐张量驻留中途被 swap-growth guard 中止

窗口 5（14:22:34–14:31:53Z，commit `535f441c`）用 lazy + 逐张量驻留跑到了 400/738 个张量
（`materialized 100/200/300/400`，load elapsed 214.9 s），随后 window guard 在 14:31:06 读到
`swap used 1720.31 MB`，相对窗口起点 619.25 MB 增长 **1101.1 MB > 512 MB**，按登记规则 SIGTERM；
没有进入 `Engine.generate`，**没有任何 Linear 调用被记录**。这不是探针 bug，是 16 GB 主机 +
T7 慢盘 + 10 GB 驻留的确定性内存压力；重开需要一个资源决定（见 RESULT §3）。

## 附记 F（2026-11-18 15:00，owner 授权，先于确认测量）：唯一一次放宽窗口

Owner 选择 **(b)**：不复制 9.9 GB 权重；授权一次「swap-growth cap ≈2048 MB + 更长 guard」的窗口。
执行约束（owner 原话）：

1. 独占窗口：开跑前确认无其它测量、Metal 锁空闲、swap 已用 <2 GB；
2. 单窗口只跑这一个探针，硬超时 + 30 s 心跳；
3. 中止条件：swap 增长 >2048 MB 或总已用 >6 GB 立即停并保留现场；
4. 若仍无 `process.json` 产出，记录为 **host-limit** 并停止该方向，不连续重试。

探针常数改为 `PROCESS_TIMEOUT_S 1800`、`WINDOW_BUDGET_S 2700`、`WINDOW_SWAP_GROWTH_MB 2048`、
`WINDOW_SWAP_USED_MB 6144`、`HEARTBEAT_S 30`；cases、threshold=16、判定式、lazy + 逐张量驻留调度
不变。开跑前复核（15:05:14Z）：`lfm3-tiera3` 已释放两把 Metal 锁，无 MLX/bench/probe 进程，
swap used 578.38 MB < 2 GB，disk 18.7 GiB，thermal 0。**本窗口（`shape6`）是唯一一次；无论结果，
之后不再重试。**
