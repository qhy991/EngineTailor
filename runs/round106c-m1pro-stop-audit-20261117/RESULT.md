---
run: round106c-m1pro-stop-audit-20261117
issue: 499
round: 106-C
kind: 判据审计（零设备；只读账本、归档、注册文档与 bench 代码）
device_runs: 0
lock_held: 未取（零设备）
base: 10f4bd01
verdict: AUDIT —— 21 条 STOP 中 6 条在"变快"的情况下被判掉；4 条是判据/量测误伤（已修复），1 条是真实 16K prefill 代价，1 条无有效块；M1 Pro 只有部分 A/A 记录；未发现 M4 判据移植证据
date: 2026-11-17
---

# RESULT — 第 106-C 轮：M1 Pro 的 21 次 STOP 判据审计

**零设备。** 本轮没有加载模型、没有取 Metal 锁、没有跑 gate/bench、没有改判据、bench、
gate、oracle、runner、`rank_stats.py` 或任何生产代码。产物是一个只读计数脚本
（`experiments/round106c-m1pro-stop-audit-20261117/stop_census.py`）和这份报告。

## 0. 结论

> **① 21 条 STOP 的分类：6 条"变快"、4 条"变慢"、7 条"相同/噪声"、4 条"无候选/未测"
> （§1 的计数口径、§2.1 的逐条表）。**
>
> **② 6 条"变快但 STOP"里，4 条不是"没有收益"，而是被规则或量测挡住的真实收益：**
> `qwen3-m1pro-ctx`（只差 MLX floor）1 条，`m1pro-requalify-seams` /
> `m1pro-seams-only` / `m1pro-seams-blocksoff`（只差 1K TTFT guard）3 条。**这 4 条后来
> 都被解决了**：owner 在 2026-10-24 当天把 MLX floor 改成"只报告、不否决"；2026-10-25
> 的 bench 修复（每次访问先发一个不计时的 warm-up 请求）加上 v2 重测后，seams 以
> `37dfe776 campaign(qwen3-m1pro-ctx-20261025): integrate m1pro-requalify-seams-v2 [WIN]`
> 合入（+7.8 % TPOT / +2.9 % TTFT / gate 218/218，见 `tasks/qwen3-m4-ctx.md:18`）。
> 剩下 2 条：`m1pro-kv-fp8-or-int8` 的 decode 收益是真的，但 16K prefill 约 2×，是真实
> 取舍；`m1p-minicpm-compose` 只有描述性数字，0 个有效块（热压），不能算收益。
>
> **③ 判据来源：ctx lane 的两个 target 确实共用一套判据，但它是 M1 Pro 先写的
> （`4640029c`，2026-10-24），M4 ctx target 随后原样继承（`6bc3fb81`，2026-10-25；
> `tasks/qwen3-m4-ctx.md` 的 `win_bar` / `noise_budget` 与 M1 Pro 版逐字相同），不是
> "M4 判据套到 M1 Pro"。老的 M4 `512→128` target 是另一条 lane、另一套判据（≥1 %
> ENABLE / ≥5 % WIN），没有套到 M1 Pro。**
>
> **④ 没有"M4 上校准的 A/A 地板"这回事。** A/A 是每次 run 内的 twin 显著性检查
> （`rank_stats.timing_verdict(..., calibration=True)`：8 个方向性检验，
> Bonferroni `0.05/8 = 0.00625`，**没有 effect-size waiver**），不是一个数值地板。
> M4 的一手记录反而证明了这条规则的脆弱：`m4ctx-parity-seams-r2` 的配对增益
> **6.41 %**，因为 4096 的 A/A twin 漂移 **0.212 %**、`p_faster=0.00488 < 0.00625`
> 而 `tpot_twin.usable=false`，整条 STOP（`runs/m4ctx-parity-seams-r2/RESULT.md:63`）。
> M1 Pro 观测到的 A/A 噪声更大（Qwen3 paired 0.02–0.14 %；MiniCPM5 最坏单块 0.32 %），
> 所以在 M1 Pro 上这条规则**更松**，不是更严。**21 条 STOP 里没有一条是因为 A/A twin
> unusable 被判掉的。**
>
> **⑤ M1 Pro 有 A/A 记录，但没有"完成的注册校准"。** Qwen3 M1 Pro 有 10 有效块的 A/A
> 锚点（twin usable；paired A/A 增益 +0.00021 rel，p=0.46；另一轮 +0.001044，p=0.348；
> `hostsync-carry` 的 twin 漂移 +0.139 %）。MiniCPM5 M1 Pro 有唯一的专项 A/A 校准：
> 8/8 有效块，`|HL| ≤ 0.07 %`、最坏单块 0.32 %、无方向信号，但只跑到 8/10 块（90 分钟
> 前台上限），bench 自己的 `usable` 判定从未计算（`runs/m1p-minicpm-calibration/RESULT.md:123-139`）。
> **没有 `host_check.py`、没有 `admission_power.py`、没有假准入率；raw A/A blocks 也不
> 在 main（按归档规则原始证据本来就不入库）。所以"做过 A/A 观测"是真的，"完成过注册
> A/A 校准"是假的。**
>
> **⑥ 这不会让 21 条全部打问号。** 与 A/A 校准有关的只有 5 条：3 条 TTFT guard STOP（它们
> 的判决已被独立的主机伪影证据和 v2 重测推翻，不是被 A/A 校准救回来的）和 2 条效应量
> 只有 0.1–0.2 % 的 no-gain 判决（本来就在噪声带内；owner rule 1 要求"有正的 admitted
> gain"，不显著本来也不该合并）。其余 16 条靠方向、正确性、工具阻塞或真实的 tier 取舍
> 成立，与 A/A 地板无关（§4.3）。

## 1. 计数口径：为什么是"21 条 STOP / 3 条 ENABLE / 1 条 WIN"

`stop_census.py` 的输出（可复现）：

```
rows=28 unique_tasks=25
rows by verdict: {'ENABLE': 3, 'FAIL': 1, 'STOP': 23, 'WIN': 1}
unique tasks by verdict: {'ENABLE': 2, 'FAIL': 1, 'STOP': 21, 'WIN': 1}
duplicate rows: ['m1pro-int8-weights-r1', 'm1pro-kv-fp8-or-int8']
```

- **21 条唯一 STOP 任务**：18 条 Qwen3-0.6B（`qwen3-m1pro-ctx` + 17 条 `m1pro-*`）+ 3 条
  MiniCPM5-2B（`m1p-minicpm-*`）。与 issue 给的 21 一致。
- **23 条 `[STOP]` 行**：`m1pro-kv-fp8-or-int8` 有 3 行（2 条 inconclusive + 1 条实测），
  `m1pro-int8-weights-r1` 有 2 条重复的 ENABLE 行；按 task 去重后是 21 STOP / 2 ENABLE。
- **3 条 `[ENABLE]` 行 / 2 个唯一任务**：`m1pro-int8-weights-r1`（重复 1 行）、
  `m1pro-int8-attention-projections`。
- **1 条 `[WIN]`**：`m1pro-starting-source-r8a6df469`（只读 A/A 锚点，不是候选合并）。
- **1 条 M1 Pro `[FAIL]` 不在 21 条里**：`m1p-minicpm-int8-decode`（§2.4）。
- 另有本次口径之外、但同机的 M1 Pro 工程（qwen3-tts、clef、jev 等）不在
  `EXPERIENCE.md` 的 `campaign-merge` 行里，未纳入 21 条；本审计只回答 issue 的
  "21 次 STOP"。

## 2. Part A — 21 条 STOP 的分类

### 2.1 总表

列说明：**方向**按每个 run 自己记录的 primary metric 的 before → after 判断（lower is
better；`±0.3 %` 以内记为"相同/噪声"，这是注册 contract 里 `noise_budget` 引用的
M1 Pro 干跑量级）；**类型**区分"候选"（有源改动、对 dispatch base）、"只读"（诊断/归因/
A/A/探针，无可合并候选）、"未执行"（worker 没产出结论）。

| # | 任务 | 赛道 | before → after | 方向 | 类型 | STOP 的确切理由（判据层） |
|---:|---|---|---|---|---|---|
| 1 | `qwen3-m1pro-ctx` | Qwen3 | suite_tpot 64.237 → 57.228 ms | **快 −10.9%** | 候选 | **MLX floor**：每档 candidate/MLX TPOT ratio 1.0969/1.0736/1.0692，全部 > 1.00；TPOT/gate(218/218)/A-A/semantic 全过 |
| 2 | `m1pro-residual-gap-16k` | Qwen3 | suite_tpot 53.119 → 57.177 ms | 慢 +7.6% | 只读 | 归因门槛：没有单一 consumer ≥ 50 %；且完全回收 1.87 ms 也只到 MLX 平价 |
| 3 | `m1pro-requalify-seams` | Qwen3 | suite_tpot 64.3715 → 57.2034 ms | **快 −11.1%** | 候选 | **1K TTFT guard**：492.6 → 550.8 ms（HL −9.62 %，p=0.00195，Bonferroni 显著），A/A twin usable |
| 4 | `m1pro-seams-only` | Qwen3 | suite_tpot 64.3282 → 59.1223 ms | **快 −8.1%** | 候选 | **1K TTFT guard**：493.26 → 554.19 ms（HL −11.26 %，p=0.0098）；去掉 lookahead 仍不过 |
| 5 | `m1pro-seams-blocksoff` | Qwen3 | suite_tpot 64.2358 → 59.5992 ms | **快 −7.2%** | 候选 | **1K TTFT guard**：539.44 → 555.74 ms（HL −10.11 %，p=0.0098）；同 commit 的 1K-only 对照反而快 5.90 %、0/20 slow visit |
| 6 | `m1pro-ttft-slowmode` | Qwen3 | ttft_1024 487.65 → 701.31 ms | 慢 +43.8% | 只读 | 诊断门槛未达：17 次调度访问里 1 次（6 %），低于 25–50 % 的预注册率；0/17 在 1K-only 复现 |
| 7 | `m1pro-starting-source-measure` | Qwen3 | 52.667 → 52.705 ms（A/A） | 相同 +0.07% | 只读 | `tokens_ok=false`：未改源 fusion generator 的 greedy token 与 trusted session loop 在 1K/4K/16K 首次分叉于 16/59/5；引擎本身每档都快于 MLX（ratio 0.9893/0.9864/0.9846） |
| 8 | `m1pro-hostsync-cleanup` | Qwen3 | 52.8291 → 52.7247 ms（paired） | 相同 −0.2% | 候选 | TPOT 不显著（p_faster=0.080，不 admitted）+ **TTFT guard**：强制 token-equal 的 512-token prefill 让 TTFT +10.9/13.1/9.7 % |
| 9 | `m1pro-decode-bw-profile` | Qwen3 | — | — | 未执行 | Humanize 无有效结论，inconclusive |
| 10 | `m1pro-decode-bw-profile-r2` | Qwen3 | 53.847 → 52.541 ms | 相同（跨 run A/A） | 只读 | 工具阻塞：Xcode 无 Metal System Trace 模板、`gpudebug` 打不开 1.4 GB `.gputrace`、`metalperftrace` 拒绝 |
| 11 | `m1pro-decode-bw-capture` | Qwen3 | 52.541 → 52.541 ms | 相同 | 只读 | 同上：worker 的 launchd 域拿不到 capture，0/3 档有 dispatch rows |
| 12 | `m1pro-custom-metal-gemv` | Qwen3 | 52.541 → 52.541 ms | 相同 | 只读 | 微基准证伪：自定义 GEMV 只有 0.89–1.01×，fused QKV 只值 +0.4 % e2e；未进注册 bench |
| 13 | `m1pro-decode-sdpa-16k` | Qwen3 | — | — | 未执行 | Humanize 无有效结论，inconclusive |
| 14 | `m1pro-hostsync-carry` | Qwen3 | 45.8779 → 45.9267 ms | 相同 +0.1% | 候选 | 无可合并的正增益：+0.107 %，p_faster=0.6875，小于同 run 的 A/A twin 漂移 +0.139 % |
| 15 | `m1pro-kv-fp8-or-int8` | Qwen3 | 45.594 → 41.985 ms | **快 −7.9%** | 候选 | **真实的 16K prefill 代价**：8-bit KV 的 decode −11 %，但量化 attention 分解 dequant-bound，16K prefill 约 2×；**归档缺失**（§5） |
| 16 | `m1pro-exact-speculation` | Qwen3 | — | — | 只读 | 方向自身的 S1 先被证伪：有效 token/forward 1.085/1.103/1.280 < 1.3，且 int8 lane 的 M≤1 使 batched verify 回退 BF16 |
| 17 | `m1pro-decode-dispatch-count` | Qwen3 | — | — | 未执行 | Humanize 无有效结论，inconclusive |
| 18 | `m1pro-prefill-cpu-gpu-split` | Qwen3 | suite_ttft 1568.8 → 1780.9 ms | 慢 +13.5% | 候选 | 预注册 S1 触发：4K 1.392×、16K 1.139× 更慢；固定 cross-device join 约 2.1 ms > 最好情况省 0.8 ms |
| 19 | `m1p-minicpm-calibration` | MiniCPM5 | 50791.65 → 50791.16 ms（A/A） | 相同 −0.00% | 只读 | 校准不完整：8/8 块干净，但 ~10.6 min/块 × 10 块 + 3 个 MLX floor 块需 ~118 min，超过 90 min 前台上限 |
| 20 | `m1p-minicpm-ane-prefill` | MiniCPM5 | 23132.9 → 25696.8 ms | 慢 +11.1% | 候选 | 端到端变慢：TTFT +10–14 %、TPOT +39–60 %，10/10 配对访问同向；单层 ANE 2.05–2.18× 不转移 |
| 21 | `m1p-minicpm-compose` | MiniCPM5 | 50888.37 → 50231.58 ms | **快 −1.3%**（描述性） | 只读/组合 | **0 个有效块**：11 个 admission 块 + 3 个 MLX-floor 块全被 OS 热压 level 1 void；无 admitted 统计量 |

统计：**快 6 / 慢 4 / 相同 7 / 无候选或未执行 4**（6+4+7+4=21）。其中"慢"的 4 条里
有 2 条是只读（#2、#6，before → after 不是候选对 base）；"相同"的 7 条里候选只有
#8、#14，其余 5 条是只读/探针/校准（#7、#10、#11、#12、#19）。

### 2.2 6 条"变快但 STOP"逐条理由

**(1) `qwen3-m1pro-ctx`（−10.9 %，本条就是 issue 问的那条）**

- 数字：suite TPOT **64.237 → 57.228 ms**（−10.91 %，HL 0.1217，one-sided exact
  Wilcoxon p=0.00098），gate **218/218**，semantic clean，A/A twin usable。
- 唯一没过的是 **注册时的 MLX floor**：三档 candidate/MLX TPOT ratio
  **1.0969 / 1.0736 / 1.0692**，没有任何一档 ≤ 1.00。STOP 理由原文见
  `runs/qwen3-m1pro-ctx/RESULT.md:23`。
- 这不是"M4 的判据"：MLX floor 是 M1 Pro 自己的第一版注册规则
  （`4640029c` "Add the Qwen3-0.6B M1 Pro context-tier target: paired TTFT/TPOT bench
  with an MLX floor arm"，2026-10-24），owner 当天 16:00 CST 就以
  "我觉得这个快了，就应该采纳"把它改成"只报告、不否决"（
  `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md:32-64`，commit `e9a88882`）。
- **后续**：重测任务 `m1pro-requalify-seams` 复现了 −11.1 % TPOT 和 218/218，但被
  1K TTFT guard 挡住（见下）；bench 修复后 v2 以 `37dfe776` 合入，+7.8 % TPOT /
  +2.9 % TTFT / gate 218/218。**这条收益没有被丢掉，只是被规则 + 主机伪影延迟了约一天。**

**(3) `m1pro-requalify-seams`（−11.1 %）**

- 数字：64.3715 → 57.2034 ms，HL 0.1256，p=0.000977，每档 p=0.000977，gate 218/218。
- STOP 的唯一理由是 **1K TTFT 档显著变慢**：492.6 → 550.8 ms，HL −9.62 %，
  `p_slower=0.00195`，Bonferroni 显著；A/A twin **usable**（
  `runs/m1pro-requalify-seams/RESULT.md:23,118`）。注意：不是配对 CI 失败，也不是
  A/A 失败。
- 后来 `m1pro-ttft-slowmode` 把这个 1K 慢模式归因为 **macOS memory-compressor 解压**
  的调度/主机状态伪影：在未改动的 base 上也能复现（701.31 vs 487.65 ms，1K-only
  0/17），事件集中在该次访问的第一块 prefill（+207.7 ms / +213.7 ms），伴随
  1.29 GiB / 163–177× 解压尖峰、0 major faults、0 swapins
  （`runs/m1pro-ttft-slowmode/RESULT.md:23`；`EXPERIENCE.md:606`）。**这不是候选的性质。**

**(4) `m1pro-seams-only`（−8.1 %）**

- 数字：64.3282 → 59.1223 ms（HL +8.81 %，p=0.000977），gate 218/218。
- STOP 理由仍是 **1K TTFT guard**：493.26 → 554.19 ms，HL −11.26 %，p=0.0098。这个
  任务还证伪了"lookahead 是 TTFT 成本"的假设（去掉 lookahead 回归仍在），并把
  blocks-off 诊断为 1K 慢模式的载体；但 **guard 本身没有被清除**，所以不能 admitted
  （`runs/m1pro-seams-only/RESULT.md:23`）。

**(5) `m1pro-seams-blocksoff`（−7.2 %）**

- 数字：64.2358 → 59.5992 ms（HL +7.81 %，p=0.000977），每档都更快，gate 218/218。
- STOP 理由：注册的三档 bench 仍判 **1K TTFT −10.11 %**（539.44 → 555.74 ms，
  p=0.0098）；但**同一个 commit 的 1K-only 10 块 bench 反而快 +5.90 %**
  （461.87 vs 488.11 ms，p=0.000977，0/20 slow visit）。这是"三档调度触发主机伪影、
  不是候选属性"的最直接反证（`runs/m1pro-seams-blocksoff/RESULT.md:8,23,26`）。

**(15) `m1pro-kv-fp8-or-int8`（−7.9 %）**

- 数字：suite TPOT 45.594 → 41.985 ms；decode −11 %（`runs/m1pro-int8-attention-projections/RESULT.md:55`
  的交叉引用）。
- STOP 理由不是 decode 无收益，而是 **16K prefill 约 2×**：MLX 的 quantized-attention
  分解是 dequant-bound，decode 只在 BF16 带宽饥饿时赢，16K prefill 反而更慢
  （`EXPERIENCE.md:718`，但该行被截断，见 §5）。这是**真实的端到端取舍**，不是
  "判据误伤"；decode 的收益是真的，但不能免费拿到。

**(21) `m1p-minicpm-compose`（−1.3 %，描述性）**

- 数字：equal-cell TTFT sum 50888.37 → 50231.58 ms；描述性 11 个 ABBA/BAAB 块里
  每块都更快（TTFT −1.29 %，TPOT −5.63 %），gate PASS、semantic 16/16 identical。
- **0 个有效块**：所有 admission 块和 MLX-floor 块都被 OS 热压 level 1 void，bench
  输出 `BENCH REJECT`，没有 admitted 统计量（`runs/m1p-minicpm-compose/RESULT.md:23`）。
  所以它是"看起来快但没测成"，不能算"M 条判据误伤"里的收益。

### 2.3 只读 / 未执行行为什么不能简单读成"变快/变慢"

- **#2 `m1pro-residual-gap-16k`**：53.119 → 57.177 是 **stock MLX → fusion**，不是
  候选对 base。它是把既有的 fusion-vs-MLX 差距拆成 42 % padded-KV masked SDPA +
  49 % session/seam host path + 9 % `state()`；归因 STOP 的原因是"没有单一 consumer
  ≥ 50 %，且全回收也只到平价"，不是候选变慢。
- **#6 `m1pro-ttft-slowmode`**：487.65 → 701.31 是 **1K-only 中位数 → 三档调度里的
  一次慢访问**，是主机伪影诊断，不是候选。
- **#7 `m1pro-starting-source-measure`**：52.667 → 52.705 是**同一份未改源**的 A/A
  两臂；差值 +0.07 % 是噪声，不是候选。它的 STOP 理由是 `tokens_ok=false`
  （fusion generator 与 trusted session loop 的 token 首次分叉于 16/59/5）——**这是
  量测/工具链问题，不是收益问题**：同一份源的引擎每档都快于 MLX
  （0.9893/0.9864/0.9846），但注册 bench 的 token-equal 条款过不了。
- **#10/#11**：同一份未改源的 A/A / capture；`53.847 → 52.541` 是跨 run 漂移，
  `52.541 → 52.541` 是同一测量；STOP 是 Metal capture 工具阻塞。
- **#12**：微基准证伪（自定义 GEMV 0.89–1.01×，fused QKV +0.4 % e2e），没有候选进入
  注册 bench；52.541 → 52.541 只是同一个 base。
- **#19 `m1p-minicpm-calibration`**：50791.65 → 50791.16 是 A/A 两臂（−0.001 %），
  是校准 run；STOP 是 8/10 块不完整。

### 2.4 附：不在 21 条内的 M1 Pro `[FAIL]`——"快 37 % 但正确性不过"

`m1p-minicpm-int8-decode`（`EXPERIENCE.md:744`）的 1K decode TPOT 37.75 → 23.79 ms
（−37 %），但 gate v2 的冻结 rel-RMSE 预算不过：BF16 0.01989/0.02034 通过，最小单
role（output head）已经 0.02173/0.02203，full lane 0.02879/0.02899
（`runs/m1p-minicpm-int8-decode/RESULT.md:23`）。**这是"快但错"的正确拒绝**，与本轮
"快但被规则挡住"的 4 条性质不同，单独列出以免混淆。

## 3. Part B — 判据来源审查

### 3.1 两个 target 的注册判据是同一份还是各自的？

**ctx lane 是同一套协议、各自的 target 文档；而且方向是 M1 Pro → M4，不是 M4 → M1 Pro。**

| 项 | `qwen3-06b-m1pro-bf16-ctx` | `qwen3-06b-m4-bf16-ctx` |
|---|---|---|
| 注册时间 / 首次 bench | **2026-10-24**（`4640029c`） | 2026-10-25（`6bc3fb81`） |
| `benchmark_command` | `bench_context ... --twin --blocks 10 --max-blocks 14` | **逐字相同**（`tasks/qwen3-m4-ctx.md:13`） |
| `win_bar` | p≤0.05、HL>0、每档 >1 % 回退即拒、TTFT 无档回退、twin usable、tokens_ok、gate PASS、MLX floor 只报告 | **逐字相同**（`tasks/qwen3-m4-ctx.md:17`） |
| `noise_budget` | "twin usable under rank_stats calibration；2026-10-24 1K dry run … within 0.3 %" | **逐字相同**（含 M1 Pro 的 0.3 % 干跑值，`tasks/qwen3-m4-ctx.md:15`） |
| workload | `context-tiers.json`（sha256 `264b449a…`），1K/4K/16K×128 | 同一文件、同一 tiers |
| semantic 题面 | `targets/qwen3-06b-m4-bf16/optimization-qa.json` | 同一文件（题面共享；**冻结答案按 campaign 各自生成**，但这些 campaign 目录不在 main，§5） |
| gate | `gate_questions`（≥98 % top-1 / 语言） | 同一模块、同一阈值 |
| 硬件 / adapter / intake / OBJECTIVE 历史 | 1× M1 Pro，`mlx_qwen3_ctx` | 1× M4，`mlx_qwen3_m4_ctx` |

M4 ctx 的 OBJECTIVE 自己写得很清楚：**"Same lane as `targets/qwen3-06b-m1pro-bf16-ctx`,
other chip: metrics, tiers, gate, bench (v2, ...), semantic review and the MLX-floor rule
(reported, not a veto) are unchanged"**（`targets/qwen3-06b-m4-bf16-ctx/OBJECTIVE.md:10-13`）。
所以"两边用同一份判据"是对的，但**它不是从 M4 搬到 M1 Pro 的**；M4 是后来者，继承的是
M1 Pro 已修正过的版本（MLX floor 已经"只报告"）。

**老的 M4 target（`qwen3-06b-m4-bf16`，512→128）是另一条 lane**：它的 every-round
acceptance 是"同 session 配对 A/B、每块正、中位 ≥1 % 才 ENABLE、≥5 % 才 WIN"，
**没有 MLX floor**（`targets/qwen3-06b-m4-bf16/OBJECTIVE.md:77-95`），也没有套到 M1 Pro。
把"qwen3-06b-m4-*"笼统当成一个判据来源会混淆这两条 lane。

### 3.2 "M4 上校准的 A/A 地板"存在吗？

**不存在一个数值 A/A 地板。** bench 的 A/A 是**每次 run 内的 twin 显著性检查**：

- `bench_context.judge` 用 `stats.timing_verdict(..., calibration=True)` 判
  `tpot_twin.usable` / `ttft_twin.usable`（`enginetailor/models/mlx/bench_context.py:469-500`）。
- `rank_stats.timing_verdict(calibration=True)` 对 workload 双向 + 每个 cell 双向共
  **8 个方向性检验**做 Bonferroni，`usable = min(p) > 0.05/8 = 0.00625`
  （`skills/enginetailor-measurement-design/scripts/rank_stats.py:100-104`）。
- **它只测"有没有方向性差异"，没有 effect-size waiver，也没有"漂移 < 0.3 % 就算
  可用"的规则。** 同样的 `ALPHA=0.05`、`MAX_CELL_SLOWDOWN=0.01` 对两个 target 一视
  同仁。

因此"M4 上校准的 A/A 地板搬到 M1 Pro 还成立吗"这个问法要拆成两半：

1. **没有搬过一个 M4 数值地板**。contract 里唯一的数值噪声参考 **0.3 %** 来自
   **M1 Pro 2026-10-24 的 1K 干跑**，后来被原样抄进 M4 的 `noise_budget`
   （`tasks/qwen3-m1pro-ctx.md:15`、`tasks/qwen3-m4-ctx.md:15`），不是反过来。
2. **这条显著性规则本身对主机噪声敏感，但方向与 issue 的担心相反**：
   - M4 很安静：`m4ctx-final-tip` 的 twin TPOT gain **0.020131 %**（p=0.5）、TTFT
     **0.030522 %**，twin usable（`runs/m4ctx-final-tip/RESULT.md:73`）。
   - 所以 M4 上 **0.212 %** 的 twin 漂移就已经统计显著：`m4ctx-parity-seams-r2` 的
     6.41 % 配对增益因 4096 twin `p_faster=0.00488 < 0.00625`、`tpot_twin.usable=false`
     被整条 STOP（`runs/m4ctx-parity-seams-r2/RESULT.md:63`）。**这是"规则太严"的
     一手证据，而且发生在 M4，不是 M1 Pro。**
   - M1 Pro 的 A/A 噪声更大（Qwen3 paired 0.02–0.14 %；MiniCPM5 最坏单块 0.32 %），
     同样的 0.212 % 漂移在 M1 Pro 上**更可能**落在噪声里。所以把规则原样拿到 M1 Pro
     不会更严；**21 条 STOP 里没有一条是 twin unusable 判掉的**。

### 3.3 时间线：M4 校准的 bench 常量晚于 21 条 STOP

这一点能直接排除"M4 常量误伤 21 条"的因果：

| M4 一手校准的常量 | 进入 bench 的时间 | 21 条 STOP 的时间 |
|---|---|---|
| swap 污染阈值（1024 MB swapout / 256 MB growth，M4 DLite 实测） | `rank_stats.py` 注释记 **2026-10-30** owner amendment | 最后一条 **2026-10-28**（`m1p-minicpm-compose`） |
| 单臂驻留（M4 16K 三臂 14.5 GB 会 paging） | `cb1fa807` **2026-11-03** | 全部早于它 |
| footprint 1.25× + 256 MiB（M4 qwen3 wavefront 3.59 vs 7.84 GiB） | `3732d5f7` **2026-11-03** | 全部早于它 |
| 12 GiB/进程、40 min/run、10 块 | M1 Pro 第一版 bench（`4640029c`，2026-10-24） | 同期 |

**结论：M4 实测校准的资源/污染常量都晚于这 21 条 STOP，不可能解释它们。** 21 条里确实
有工具阻塞（Metal capture）、热压（MiniCPM compose）、90 分钟上限（MiniCPM
calibration），但这些是主机/工具状态，不是 M4 判据。

### 3.4 M1 Pro 自己的 A/A 校准记录

**有 A/A 观测；没有完成的注册校准。** 分 lane 列数：

**Qwen3-0.6B / M1 Pro**

| run | 块数 | A/A 结果 | 说明 |
|---|---:|---|---|
| `m1pro-starting-source-measure` | 10 valid（3/13 void，contended） | `tpot_twin.usable=true`、`ttft_twin.usable=true`；A/A workload gain **+0.00021 rel**（p=0.46） | 未改源锚点；52.667 / 52.705 / twin 52.657 ms（`RESULT.md:77-99`） |
| `m1pro-starting-source-r8a6df469` | 10 valid | 两个 twin 都 usable；A/A **+0.001044 rel**（p=0.348）/ TTFT **−0.000489**（p=0.784） | 未改源锚点；`RESULT.md:97-106` |
| `m1pro-hostsync-carry` | 10 valid | 两个 twin 都 usable；twin 的 suite TPOT 漂移 **+0.139 %** | 候选只有 +0.107 %，小于 twin 漂移（`RESULT.md:8,23`） |
| `m1pro-requalify-seams` / `seams-only` / `seams-blocksoff` | 10 valid | twin usable | TTFT 判决不是 A/A 失败（`requalify RESULT.md:118`） |
| `m1pro-decode-bw-profile-r2` | 10 valid | 两个 twin 都 usable；A/A cells 在噪声带内 | 只读基线（`RESULT.md:71`） |

**MiniCPM5-2B / M1 Pro（`m1p-minicpm-calibration`，唯一专项校准）**

- 8/8 有效块，六 cell 等权，fresh KV，128 token：
  - equal-cell TTFT sum 每块 **50.79 s**（baseline 中位），**CV 0.08–0.14 %**；
  - 两组独立 A/A 对的 **|HL| ≤ 0.07 %**，**最坏单块 0.32 %**，无方向信号
    （`p_faster ≥ 0.63`、`p_slower ≥ 0.27`）；
  - **但只有 8/10 块**（每块 ~10.6 min，10 块 + 3 个 MLX-floor 块 ~118 min > 90 min
    前台上限），所以模块自己的 `usable` 从未计算；报告明确写"这是 block-level
    统计，不是模块的 calibration test"（`RESULT.md:123-139`）。
- 结论：**M1 Pro 有一个 ±0.32 % 量级的 A/A 噪声带证据，但不是一个完成的 10 块注册
  校准，也没有 admission power / 假准入率。**

**没有的东西（明说）**：这两个 lane 都没有 `host_check.py` 的落盘、没有
`admission_power.py` 的 `AA_RECEIPT.json`、没有"在目标效应上的准入概率 / A/A 假准入率"
（`skills/enginetailor-measurement-design/SKILL.md:98-151` 要求的准备项）。raw A/A
blocks 也不在 main（按 `docs/ARCHIVE.md`，原始证据本来就不入库），所以**不能在 main
重算 power**。

## 4. Part C — 结论与下一步

### 4.1 "变快但 STOP 的 N 条里，M 条是因为判据未过而非无收益"

- **N = 6**（§2.1：6 条 measured faster）。
- **M = 4** 是纯粹的"判据/量测误伤、收益真实"：
  1. `qwen3-m1pro-ctx` — 缺**每档 TPOT/MLX ≤ 1.00**；TPOT/gate/twin/semantic 全过。
     判据本身被 owner 在当天改成"只报告"，候选随后以 v2 合入。
  2. `m1pro-requalify-seams` — 缺**1K TTFT 在 1 % 内**；TPOT/gate/twin/semantic 全过。
     缺的原因是主机伪影，不是候选。
  3. `m1pro-seams-only` — 同上；并且它已经证明"lookahead 不是 TTFT 成本"。
  4. `m1pro-seams-blocksoff` — 同上；1K-only 对照 +5.90 %、0/20 slow visit 直接反证
     候选因果。
- **另外 2 条"快"不算误伤**：
  5. `m1pro-kv-fp8-or-int8` — decode −7.9 % 是真的，但 16K prefill ~2× 也是真的；
     这是取舍，不是"无收益"，也不是"判据无理"。缺的是一个不牺牲 16K prefill 的
     量化 attention 形式。
  6. `m1p-minicpm-compose` — 描述性 −1.3 %，但 0 个有效块（热压）；缺的是**一次干净
     的 10 块 admission run**，不是判据。
- **所以"判据没问题、确实无收益"这个结论不成立**：21 条里至少 4 条有真实的正收益，
  被规则或量测挡住；这 4 条全部已经在 2026-10-24/25 解决。

### 4.2 那条 −10.9 % 的完整因果链

```
10-24 07:53Z  qwen3-m1pro-ctx    STOP：TPOT −10.9 %、gate 218/218、
                                 但 candidate/MLX 1.0969/1.0736/1.0692 > 1.00
                                  → 当时注册的 MLX floor 是 veto
10-24 16:00 CST（08:00Z）  owner amendment  "快了就应该采纳" → MLX floor 改成只报告
                                 （e9a88882；OBJECTIVE.md:32-64）
10-24 10:32Z  m1pro-requalify-seams  STOP：TPOT −11.1 %、218/218，但 1K TTFT −9.62 %
                                  （p=0.00195），twin usable
10-24 11:37Z / 14:21Z  m1pro-seams-only / seams-blocksoff  同一 1K TTFT guard；
             blocks-off 的 1K-only 对照反而 +5.90 %，0/20 slow visit
10-25 04:14Z m1pro-ttft-slowmode  归因：macOS compressor 解压伪影，
             不是候选；诊断率只有 6 %，但 1K-only 0/17
10-25 13:42 +0800（05:42Z） bench fix（a0cb469f）：每次访问先发一个不计时 warm-up 请求
10-25 14:49 +0800（06:49Z） 37dfe776 integrate m1pro-requalify-seams-v2 [WIN]
             v2：+7.8 % TPOT / +2.9 % TTFT / gate 218/218
             （数字见 tasks/qwen3-m4-ctx.md:18；v2 自己的归档缺失，§5）
```

**所以"快 10.9 % 却 STOP"的答案是两层**：(a) 当时注册的 MLX floor 是 veto——这是
判据选择，不是无收益；(b) floor 改掉后，挡住它的是 1K TTFT guard，而那个 1K 慢模式
是主机的 compressor 解压伪影，不是候选的性质。**两层都在 24 小时内被 owner/协议
修复，收益最终合入。** 不是"M4 的结论"。

### 4.3 "M1 Pro 从未做过 A/A 校准"——对 21 条置信度的影响范围

严格说：**没有完成过注册 A/A 校准（10 块 + twin usable + admission power），但做过
A/A 观测，并且有一个 ±0.32 % 的 8 块噪声带。** 这不会让 21 条全部作废：

| STOP 类别 | 条数 | 缺 A/A 校准会怎样 |
|---|---:|---|
| 1K TTFT guard（#3/#4/#5） | 3 | 判决已被**独立的主机伪影证据 + v2 重测**推翻，不依赖 A/A 校准；A/A twin 当时就是 usable |
| ±0.1–0.2 % 的 no-gain（#8/#14） | 2 | 效应量本来就在 0.3 % 噪声带内；缺 power 只能量化"假阴性率"，但 owner rule 1 要求正 admitted gain，不显著本来也不该合并 |
| MLX floor（#1） | 1 | 规则选择问题，不是噪声问题；owner 当天已改 |
| 真实 tier 取舍（#15） | 1 | 不依赖 A/A 阈值：decode 快、16K prefill ~2× 是方向性代价 |
| 无有效块/热压（#21） | 1 | 缺的是一次干净的 block，不是 A/A 校准 |
| 校准不完整（#19） | 1 | 它本身就是校准；缺的是 10 块完成态 |
| token-equal 量测（#7） | 1 | 是工具链条款，不是噪声阈值 |
| 工具/执行阻塞（#9/#10/#11/#13/#17） | 5 | 无结论或 capture 工具缺失，与 A/A 无关 |
| 方向/微基准证伪（#12/#16） | 2 | 预注册 S1 或微基准先证伪，与 A/A 无关 |
| 只读归因/诊断（#2/#6） | 2 | 结论是"无单一 consumer / 诊断率不够"，不是"没测出差异" |
| 候选变慢（#18/#20） | 2 | 方向性变慢，与 A/A 无关 |

合计 3+2+1+1+1+1+1+5+2+2+2 = 21。**与 A/A 校准有关的只有 5 条（3 条 TTFT +
2 条 no-gain）；其中 3 条 TTFT 的判决已被独立证据推翻，2 条 no-gain 本来就是小效应。
其余 16 条不受影响。** 所以正确的置信度表述是：**3 条的 STOP 理由已被
证伪（TTFT），2 条的 no-gain 是"效应小、不显著"而不是"确定为零"，其余 16 条不因缺
A/A 校准而动摇。** 真正该打问号的是"没有 power，就无法量化这条 1 % guard 的假拒绝率"
这一**方法学**缺口，不是每一条的具体判决。

### 4.4 下一步（按优先级；本轮不执行、不改判据）

1. **补归档**（纯文档，零设备）：`m1pro-kv-fp8-or-int8` 的真实 RESULT（45.594 →
   41.985，gate=PASS）只存在于被截断的 `EXPERIENCE.md:718` 和一个交叉引用里；
   `m1pro-requalify-seams-v2` 的 [WIN] 只有集成 commit `37dfe776`，没有 RESULT /
   EXPERIENCE 行；两个 M1 Pro ctx campaign 和 MiniCPM5 M1 Pro campaign 的
   `campaigns/` 目录不在 main。**这三件不补，下一次审计还会踩同样的坑。**
2. **做一次完成的 M1 Pro A/A 校准**（需 owner 授权的新 bounded task）：10 块、
   raw A/A blocks 入库、跑 `host_check.py` 和 `admission_power.py`，把
   "噪声带 / 目标效应上的准入概率 / 假准入率"写进 target 文档。先在 Qwen3 M1 Pro 上
   做（它的负载最接近 21 条 STOP），MiniCPM5 的 8 块 ±0.32 % 可以作为先验但不是完成态。
3. **把 0.3 % 的 noise budget 和实际规则对齐**：当前 contract 写"twin 在 0.3 % 内"，
   但代码只做显著性、没有 effect-size waiver。M4 的 `m4ctx-parity-seams-r2` 已经证明
   0.212 % 的 twin 漂移可以拒掉 6.41 % 的收益。**这是跨芯片的规则脆弱性，不是 M1 Pro
   独有。** 若要改，走 owner 的 dated amendment + 新 bounded task；本轮不碰。
4. **不要重跑这 21 条。** 它们的结论要么已修复、要么是真实取舍、要么是工具/执行阻塞；
   重跑不会产生新的准入证据。若要做，只做 4.4.1/4.4.2 的归档与校准。
5. **保留 1K warm-up 修复**（`a0cb469f`）和 `m1pro-ttft-slowmode` 的主机伪影证据；
   如果后续要再加"compressor/解压"护栏，仍是 owner 权限下的 bench 协议变更，不能由
   worker 自行放宽（`EXPERIENCE.md:606` 的建议至今未落地）。

## 5. 归档缺口（"归档不全就明说"）

1. **`m1pro-kv-fp8-or-int8` 的真实 RESULT 缺失。** 账本 `EXPERIENCE.md:718` 记
   `gate=PASS suite_tpot_ms 45.594->41.985`，但该行**在 271 个字符处被截断**（"16K
   prefill d" 后面没有了）；`runs/m1pro-kv-fp8-or-int8/RESULT.md` 是**更早的一次
   `Humanize execution inconclusive` 归档**（verdict STOP，无 metric），META 的
   `archived-at: 2026-10-27T16:22:25Z` 早于账本行的 `18:01:24Z`。今天能看到的唯一
   细节是 `runs/m1pro-int8-attention-projections/RESULT.md:55` 的交叉引用
   （"KV8: decode −11 %, prefill 2×"）。`stop_census.py` 会把它标成
   `MISMATCH ... ledger suite_tpot_ms 45.594->41.985 != archive (None, None, None)`。
2. **`m1pro-requalify-seams-v2` 的 [WIN] 归档缺失。** 集成 commit `37dfe776`
   （2026-10-25）存在，但 `runs/` 里没有 v2 的 RESULT/META，`EXPERIENCE.md` 也没有
   对应的 WIN 行；v2 的数字只能从 `tasks/qwen3-m4-ctx.md:18`（M4 contract 的
   headroom_citation）读到（+7.8 % TPOT / +2.9 % TTFT / gate 218/218）。这使
   "10.9 % 那条后来合入了"这一结论依赖**跨文档引用**，不是一手 RESULT。
3. **`campaigns/` 目录缺失。** `qwen3-m1pro-ctx-20261024`、
   `qwen3-m1pro-ctx-20261025`、`minicpm5-m1pro-ctx-20261028b` 都不在 main；因此
   campaign 的 manager 决策、events、`original-output` 冻结语料和独立验证记录无法
   在 main 复核。`runs/` 只保留了 RESULT/META（按 `docs/ARCHIVE.md` 这是设计）。
4. **raw A/A blocks 缺失。** 所有 run 的 `bench-context.json` 都不在 git，只有
   RESULT 的摘要；因此 `admission_power.py` 无法在 main 复算，A/A 校准的
   "假准入率"不可重建。这是归档规则（原始证据留本盘）的直接后果，不是某个 run 的
   违规，但它确实限制了本轮 Part B 的可验证深度。
5. **`EXPERIENCE.md:718` 的截断**是账本数据缺陷：它让一条 gate-green 的 STOP 失去
   了完整理由；建议按 4.4.1 用可找到的交叉引用补齐，**不要**把截断行当成完整记录引用。

## 6. 复现、验证与边界

- 计数脚本：`python3 experiments/round106c-m1pro-stop-audit-20261117/stop_census.py`
  （纯 stdlib；只读 `EXPERIENCE.md` 和 `runs/*/RESULT.md`；不 import MLX、不取锁、
  不写文件）。它复现：28 行 / 25 唯一任务；21 STOP / 2 ENABLE / 1 WIN / 1 FAIL；
  以及 KV 的账本-归档不一致。脚本只按数值打印 faster/slower；#2、#6、#7、#10、#11、
  #12、#19 是只读/校准行，方向列以本报告的语义说明为准。
- **device_runs: 0。** 没有加载模型、没有 gate/bench、没有 Metal 锁、没有改生产代码。
- 本轮**没有**改判据、没有放宽任何阈值、没有改 bench/gate/oracle、没有把 M4 的数字
  当 M1 Pro 的准入证据；所有判断都标注了证据路径。
- 不能从本轮得到的东西：(a) 任何新的 timing 数；(b) 一次完成的 A/A 校准或 power；
  (c) KV 16K prefill 的精确数（归档缺失，只有 "~2×" 的交叉引用）；(d) campaign
  管理层的"为什么"（campaigns 目录缺失）。这些都在 §5 明说。
