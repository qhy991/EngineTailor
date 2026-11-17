# 第 107 轮 #500 — ASR/M2 40-quartet 同源 A/A 预登记

**本文件在任何测量之前写定并提交。** 判据、设计、同源边界、主机前提、统计量、结论句式
全部在这里固定；测量之后只允许补观测，不允许改规则。若某条规则执行中被证明不可用，
RESULT 必须写明「规则 X 在测量后被改动，原因 Y」，而不是悄悄改。

本 commit 的 `device_runs` = 0。**本轮不测量**：owner 在 2026-11-17 决定
**暂缓 40-quartet A/A**，不把 `haiyan-air` 当作测量机（它是常驻工作机、在用电池，
不能保证接电+空闲 2 h）。本预登记 + collector 模板先整理成可评审状态，供未来**专用/
可保证 AC + 空闲的 M2 窗口**使用；未来若确实需要 M2 测量，按 §8 的「可中断小批次」
方案与资源门槛执行，仍须先得到该窗口的授权。

---

## 0. 为什么是这一轮

`runs/asr-noise-audit-20261117/RESULT.md`（第 106-A 轮，#497）的结论是：
`qwen3-asr-17b-m2-bf16-offline-v1` 的 19 次真正候选对比里 **14 次是 UNRESOLVED**
（4.5% 级点估计与 4.05% 级同源 A/A 零点不可分），不是「没收益」。它的下一步建议
（§3「建议顺序」）第一条是：

> 要一个**独占 M2 窗口**，跑一次 **40-quartet 同源 A/A**（~2 h）——同时检验
> 「噪声源是外部负载」和「n=40 够不够」。

第 106-A 的 9 组 A/A 全是 **n=10**，聚合 90% 半宽中位 3.4%、最宽 9.5%；per-case
±3% 带落在逐 case 噪声的 1 个 SD 以内。最直接的一次（`24h-shared-view-aa`）用
**完全相同源码**跑出 **−4.05%**，并挂 3 个 case 带。因此：

- **本轮的 n=40 是一组新的、预登记的 A/A set，不是旧失败 set 的重画。**
  旧 set（40 arms）必须保持不可变；本轮 160 arms 不与它 pool、不 append、不重采样。
- **判据不变**：仍是注册的 A/A calibration 判据（90% CI 含 0、|geomean dev| ≤3%、
  逐 case 中位比 ∈[1/1.03, 1.03]、全部数值 PASS）。本轮只改 n 和采样窗口，
  不改阈值、不改 gate、不改 oracle、不改 bench、不改 suite、不改估计量。

## 1. 同源边界与设计

| 项 | 值 |
|---|---|
| 目标 | `qwen3-asr-17b-m2-bf16-offline-v1` |
| 源 | stock `b63d5d6f236303834d81efe21fad8ef46ecc9a3a`（24h campaign），A/B 都是 `variant=public` |
| 两个 source namespace | `asr_shared_view_aa_a` / `..._b`，各自从 dispatch Git blob 加载 `engine.py`/`mlx_model.py`；只 alias 字节相同的 `reference`/`contract` |
| 权重 backing | 一份 immutable checkpoint，707 个 BF16 parameter 对全部要求 same-storage + bit-equal（沿用 `24h-shared-view-aa` 的 corrected observer；`bf16-observer/probe.json` 必须 `all_passed`） |
| 模型 | Qwen/Qwen3-ASR-1.7B, revision `d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec` |
| 语料 | 注册的 6 条真实语音（zh3/en3），`targets/qwen3-asr-17b-m2-bf16-offline-v1/suite.json` |
| 生成 | greedy，max_new_tokens=256，EOS 151643/151645，fresh request KV，空 context，语言提示固定 |
| 环境 | 注册 `environment.lock`（Python 3.12.14，MLX 0.31.2） |
| 主机 | 未来专用/可保证 AC+空闲的 Apple M2，applegpu_g14g，17179869184 B，macOS 15.7.3；**`haiyan-air` 已被 owner 2026-11-17 排除**（常驻工作机、电池、不能保证 2 h 窗口） |

### 1.1 40-quartet 采样方案（写死）

**case 集与选择。** 用注册 suite 的全部 6 条真实语音，固定顺序
`Z1=qwen-zh, Z2=funasr-zh, Z3=wenet-aishell-zh, E1=qwen-en, E2=whisper-jfk-en,
E3=wenet-librispeech-en`（与 `suite.json` 的 cases 顺序一致）。**不做任何数据依赖的
case 选择、丢弃或子集**：每个 arm 都跑全部 6 条；40 个 quartet 覆盖同一组 case 80 次/标签。
106-A 观察到 per-case 噪声最大，本设计不用“挑最稳 case”来降噪（那会改注册 workload，
是 owner 红线）。

**quartet / label / position。** q=0..39；偶数 q 用 `ABBA`，奇数 q 用 `BAAB`；
每 quartet 2 A + 2 B，共 **160 arms**。对 quartet q：

- 旋转 `r = q mod 6`；`forward = canonical[r:] + canonical[:r]`。
- 物理位置 0/1 用 `forward`，位置 2/3 用 `forward[::-1]`。
- 对每个 case，A 和 B 在 4 个物理 slot 中的计数完全相同（`plan()` 逐 quartet
  assert `sorted(counts['A'][cid]) == sorted(counts['B'][cid])`）；因此 label 不偏向
  任何 case 位置，也不偏向 quartet 的开头/结尾。
- 40 个 quartet 中 r=0..5 各出现 6 或 7 次（40 = 6×6 + 4），所有 case 的首/中/末
  位置机会均等；没有事后调整。

**每个 arm 的执行。** 先在 canonical 顺序跑一次完整 6-case warmup（不计时、不进统计），
再按该 arm 的 `case_order` 跑一次 measured pass；fresh request KV；串行；单进程；
一个全局 Metal lock；不许并发 load。

**前 6 个 quartet 的具体顺序（可复核；pos0/1 正序，pos2/3 反序）：**

| q | labels | r | pos0/pos1（正序） | pos2/pos3（反序） |
|---:|---|---:|---|---|
| 0 | ABBA | 0 | Z1 Z2 Z3 E1 E2 E3 | E3 E2 E1 Z3 Z2 Z1 |
| 1 | BAAB | 1 | Z2 Z3 E1 E2 E3 Z1 | Z1 E3 E2 E1 Z3 Z2 |
| 2 | ABBA | 2 | Z3 E1 E2 E3 Z1 Z2 | Z2 Z1 E3 E2 E1 Z3 |
| 3 | BAAB | 3 | E1 E2 E3 Z1 Z2 Z3 | Z3 Z2 Z1 E3 E2 E1 |
| 4 | ABBA | 4 | E2 E3 Z1 Z2 Z3 E1 | E1 Z3 Z2 Z1 E3 E2 |
| 5 | BAAB | 5 | E3 Z1 Z2 Z3 E1 E2 | E2 E1 Z3 Z2 Z1 E3 |

q=6..39 重复同一算法（r=q mod 6，ABBA/BAAB 交替），collector 的 `plan()` 逐 quartet
写出 `arms`、`case_order`、`rotation`、`label_order` 与 `per_quartet_proofs`。

**统计配对。** 每个 quartet 的两 A 两 B 各跑一次 measured pass；`log_ratio_q =
mean(log B_primary, 2 arms) − mean(log A_primary, 2 arms)`。primaries 是
`bench.summarize` 的 equal-language geomean fixed-trajectory request latency（ms）。

**终止。** 160 arms 固定；失败 arm 使整组失败；不许 redraw / trim / 归一化 /
optional stopping / resume；不完整 set 不能做任何推断。

### 1.2 统计量

对 quartet q：

```
log_ratio_q = mean(log B_primary of the two B arms) - mean(log A_primary of the two A arms)
primary = equal-language geomean fixed-trajectory request latency (ms)
```

- 40 个 log_ratio 的均值 `mu`、样本 SD、`SE = SD/sqrt(40)`。
- 90% two-sided Student-t：df=39，**critical t = 1.6849**。
- 聚合比 `ratio = exp(mu)`；判据 `|ratio - 1| <= 0.03`。
- 逐 case：每个 label 80 个观测（160 arms 中每 label 80 arms，每 arm 每 case 一个
  measured row），中位比 `B/A ∈ [1/1.03, 1.03]`。
- 全部 160 个 `measured_score.passed` 与 warmup score 必须为真。

> 判据与 `24h-shared-view-aa` 的 `noise_budget` 逐字同义；唯一区别是 n=10→40、
> df=9→39、critical 1.8331129→1.6849、逐 case n=20→80、rows 240→960。

### 1.3 `usable` 的计算方式（写死；#499 的同一个坑）

`usable` 不是 A/A 中性判据的别名，也不是“跑完就算”；它回答两件事：
**这台机器/这个窗口的 A/A 有没有方向性信号**，以及**分辨率够不够**。按注册的
calibration family 原样计算，**不完整 set 不算 `usable`**。

**(a) 方向性检验（与 `rank_stats.timing_verdict(calibration=True)` 同一定义）。**
对 40 个 quartet：

- 聚合：`d_q = log(B/A)`（positive = B 慢），得到 40 个值。
- 逐 case：`d_{q,c} = mean(log B 两臂的 case c) − mean(log A 两臂的 case c)`，
  每个 case 40 个值。
- 14 个 exact one-sided Wilcoxon signed-rank tests：
  `p_B_slower`, `p_B_faster`（聚合）+ 6 个 case × {p_B_slower, p_B_faster}。
- `directional_neutral = min(14 个 p) > 0.05/14 = 0.0035714285714285713`。
- 实现：`collect_n40.py` 内嵌 `wilcoxon_greater`/`_null_counts`，逐字复制 pinned
  `skills/enginetailor-measurement-design/scripts/rank_stats.py`
  （SHA256 `f355f307ede4602ebfd8e25343ac0833e19775eea8e149d7314feae974006257`）；
  已用 synthetic CPU 数据验证 neutral→true、aggregate signal→false、per-case
  signal→false（`device_runs: 0`，见 README §验证）。

**(b) 分辨率。**
- `H_log = t_{0.95,39} · SE = 1.684875 · SD/sqrt(40)`；
  `H_ratio = exp(H_log) − 1`。
- `resolution_ok = H_ratio <= 0.02`。
- 2% 是**预登记**的（不看本轮数据）：106-A 最小的 e2e source-pair 点估计是
  prefill **−4.21%**；H≤2% 时一个 4.2% 的效应对 n=40 的 paired CI 仍留 >2.2%
  余量；106-A 从旧 per-quartet SD 5.82% 投影 n=40 的 H≈1.55%。2% 是“不比旧噪声
  更差”的宽松上界，**不是**候选准入判据，也不改注册的 stable-gain 规则。

**(c) 判定。**
- `usable = directional_neutral AND resolution_ok`。
- 只在 **160 arms 完整**时计算；不完整时 `usable = NOT_COMPUTED`（不是 false，
  也不是 true），`terminal.json` 记 `status=incomplete`。
- 写入 `analysis.json`：`usable`, `directional_neutral`, `usable_alpha`,
  `usable_tests`（14 个 p 值）, `resolution`（H_log/H_ratio/target/ok）。
- `usable` 与 A/A 中性 PASS 必须**分别**报告；不允许用 PASS 代替 usable，也不允许
  用 usable 代替 PASS。


## 2. 主机前提（不满足就不许开跑）

106-A 的整改前提是「独占安静窗口」。本轮把它写成可核对的开门条件。**owner
2026-11-17 已明确：`haiyan-air` 不能保证接电+空闲 2 h，不作为测量机；下表用于未来
专用/可保证窗口。**

1. **AC 供电**：`pmset -g batt` 必须显示 `AC Power`，且 `ExternalConnected=Yes`。
   电池供电不做本轮测量（会引入电源/降频漂移，且 2 h 有掉电风险）。
2. **无其它 GPU/Metal 工作**：`ps` 中无其它 MLX/Metal 训练、bench、ANE 或 ef3 lane；
   全局 `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock` 未被占用。
3. **主机负载**：preflight 时 1-min load 记录为观测值；若 preflight 前后 5 min 有
   明显外部负载尖峰，必须记录并暂停开跑，不得把尖峰归因给候选。
4. **swap**：记录 `sysctl vm.swapusage`；若 swap 在 preflight 窗口持续增长，记录并
   暂缓（106-A 的旧 set 是 8.4–13.2 GiB swap、load 4–131，本轮要求明显更安静）。
5. **磁盘**：≥ 8 GiB 可用（160 arms 的 JSON/日志很小，主要给 uv/模型缓存留余量）。
6. **环境**：注册 venv 可导入 `mlx==0.31.2, torch, transformers, qwen-asr`；
   `mlx.device_info()` 必须报 `Apple M2 / applegpu_g14g`。

**不满足 1–2 时不得开跑。** 只写「未测」并保留现场；不把电池/繁忙窗口的数字
当成 quiet-window 结论。

## 3. 预算

| 项 | 值 |
|---|---|
| dispatch → collection cutoff | **165 min** |
| 准备（validate/precheck/review） | ≤ 20 min |
| 采集（160 arms） | ≤ 140 min（旧 40 arms = 28.9 min；160 arms ≈ 116 min） |
| 质量/收尾 | 剩余时间 |
| 截止 | 到达 cutoff 立即停，保留不完整 set；**不 resume** |

## 4. 结论规则（预登记）

**A/A 中性 PASS**（注册判据，全部满足）：
- 160 arms 完整、960 measured rows、160 个 measured score PASS；
- 90% log CI 含 0；
- `|geomean ratio − 1| ≤ 3%`；
- 6 个 case 的中位比全部在 [1/1.03, 1.03]；
- 共享 backing / exact source / 12 个完整输出 precheck PASS。

**usable**（§1.3，独立计算，不能由 PASS 代替）：
- `directional_neutral`：14 个 exact one-sided Wilcoxon p 的最小值 > 0.05/14；
- `resolution_ok`：90% 聚合半宽 `H_ratio ≤ 2%`；
- `usable = directional_neutral AND resolution_ok`，且只在 160 arms 完整时计算。

**本轮成功 = A/A 中性 PASS AND `usable == true`。** 两者必须分别报告、分别成立。

- **成功**：quiet-window n=40 A/A 可用。这**不是**任何 source 收益；下一步才按 106-A
  在同一窗口重跑 `prefill`（−4.21%）与 `attention`（−4.53%）两个 source pair，且那一步
  要另写一份候选预登记、判据仍用注册的 stable-gain 规则。**不重跑 19 个候选。**
- **A/A PASS 但 usable=false**（方向性信号或 H>2%）：这个窗口/分辨率仍不可用。
  记录精确的 14 个 p 值和 H；不要重跑 19 个候选；下一步按 106-A §3 预登记
  **n=100 + 按 host load 分层**，或请 owner 决定是否改指标/套件/估计量
  （红线：不许自己改）。
- **A/A 中性 FAIL**（无论 usable 是否为 true）：同上，记录每个失败判据的精确数值，
  不重跑候选，按 106-A 的 n=100/owner 决定路径。
- **BROKEN**（未完成 160 arms，如掉电/中断/超时）：不计算 A/A PASS，也不计算 usable；
  保留已完成 arms 与现场，报告缺多少、缺在哪一步；不得用部分 set 做推断。

判读只由 `analysis.json` 的机械字段给出；RESULT 必须逐项引用数值，不允许事后改判据、
改估计量或挑子集。

## 5. 红线

- 不改 `enginetailor/models/qwen3_asr/{engine,mlx_model,bench,gate,contract}.py`、
  `targets/.../suite.json`、frozen originals、注册阈值或判据。
- 不 pool/append/重采样旧的 `24h-shared-view-aa` 40 arms；不覆盖旧证据。
- 不用 M4/M1 Pro 的结果代替 M2；不在电池/共享窗口上跑。
- 不绕过全局 Metal lock；不与其他 worker 并发。
- 不把「A/A 通过」写成「有收益」；不把「A/A 失败」写成「方向没空间」。

## 6. 产物

- `runs/asr-m2-aa-n40-20261117/evidence/`：`plan.json`、160 个 `arm-*.json`、
  `raw.jsonl`、`ownership.json`、`source-view-precheck.json`、`analysis.json`、
  `terminal.json`、host/power/thermal 采样。
- `runs/asr-m2-aa-n40-20261117/RESULT.md` + `META.md`，在 mini 的
  `agent/after-prepare-fix-f7e219b7692d` 分支提交；结论回写 issue #500。
- 旧 40-arm set 保持不可变。

## 7. 复用与引用

- `runs/asr-m2-24h-shared-view-aa/{TASK.md,RESULT.md}`：同源 shared-view 设计、
  707-parameter observer、collector、判据原文。
- `runs/asr-noise-audit-20261117/RESULT.md` §2.3–§3：9 组 A/A 的分布、n 投影、
  9 种设计各自失败方式。
- `campaigns/qwen3-asr-m2-astra-msl-24h-20261008/SHARED-VIEW-AA-PROTOCOL.md`：
  共享权重 observer 的协议边界（如可用）。
- `skills/enginetailor-measurement-design/SKILL.md`：测量设计/准入功率。
- `recipes/growing-window-ramp-cost-is-first-touch.md`（如存在）：首次触达的
  warmup 成本；本轮每 arm 的完整 warmup 保留。

## 8. 可中断小批次方案（conditional；本预登记**未启用**）

owner 2026-11-17：`haiyan-air` 不能保证接电+空闲 2 h，**40-quartet A/A 暂缓**。
如果未来确实需要 M2 侧测量、但只有短/不确定的接电窗口，按本节执行；**本节不是本轮
授权**，需要 owner 对具体窗口单独点头。**主预登记仍是 §1–§4 的单窗口 n=40 set；
小批次只改“什么时候跑”，不改“跑哪些 arm”。**

### 8.1 批次划分

| 项 | 值 |
|---|---|
| 1 batch | **8 quartets = 32 arms**（q = 8b .. 8b+7，固定顺序） |
| full set | 5 batches = 40 quartets = 160 arms = 960 measured rows |
| 单 batch 预算 | ≤ 30 min（旧 40 arms = 28.9 min；8 quartets ≈ 23 min + 准备） |
| 总预算 | 5 batches ≤ 150 min |
| 批次边界 | quartet 边界；collector 每个 arm 已增量写 `arm-*.json` / `raw.jsonl`，batch runner 在 q=8b+7 的最后一个 arm 后退出 |
| 分析 | 仍用 §1.2 的 40-quartet 估计量；**不**对单个 batch 下结论 |

### 8.2 中断语义（写死）

- **batch 是单位**：batch 内 32 arms 必须全部完成且资源门槛全程成立；中途中断 →
  该 batch **void**，不得 resume、不得用部分 arms。
- 默认**不设替换 batch**：任何一个 void batch 使 160-arm set 不完整 → `BROKEN`，
  不计算 PASS/usable。替换 batch 需要新的、单独的预登记，不能在这里“重画”。
- **首选**：5 个 batch 在**同一个 AC 连接 session** 内跑完，允许 batch 之间暂停
  （可中断性在 batch 边界，不在跨天）。session 结束即 `BROKEN`。
- **备选（需 owner 批准，且是另一个估计量）**：跨最多 5 个独立 AC 窗口，预登记
  batch-stratified 估计量（每个 batch 等权，CI 用 between-batch 方差）；这不是
  注册的单窗口估计量，**不得**悄悄套用。

### 8.3 资源门槛（每 batch 开始 + 全程）

1. **AC**：`pmset -g batt` 显示 `AC Power` 且 `ExternalConnected=Yes`；batch 开始时
   battery ≥ 30% 作为掉电缓冲。AC 丢失 → 在下一个 arm 边界停止，batch void。
2. **独占**：全局 `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`
   未被占用；`ps` 中无其它 MLX/Metal/ANE/ef3 工作。
3. **swap**（沿用 pinned `rank_stats` 的 `contaminated()` 阈值）：batch 内 swapouts
   ≤ **1024 MB**、swap used 增长 ≤ **256 MB**；超出 → batch void。
4. **thermal**：`pmset -g therm` 无 performance warning；有 → 在 batch 边界停止。
5. **磁盘**：≥ 8 GiB 可用。
6. **时间**：单 batch ≤ 30 min；用户需要机器时在 quartet 边界停，batch 标
   interrupted/void。
7. **环境**：注册 venv（Python 3.12.14 / MLX 0.31.2）可导入；`applegpu_g14g`。

### 8.4 报告

- 每个 batch：`batch-XX.json`（quartets、arms、start/end、host/power/thermal、
  swapouts/growth、status=complete|void|interrupted）。
- `terminal.json` 记 batch 并集、void batch 列表；任何 void → `status=incomplete`，
  无 PASS/usable。
- 完整 5 batches 才进入 §1.2 的 40-quartet 分析和 §1.3 的 usable。
