---
slug: round133-direction-closeout-20261119
title: 第 133 轮：四条方向的收敛与重开条件（#578）
issue: 578
round: 133
kind: 方向收敛台账（零设备；只记录已合入 main 的来源，不新增测量）
device_runs: 0
verdict: DONE（收敛台账；M 开关 CLOSE；chunk≠step 归因完成、需内核项目；w8 速度未决；#574 规则入 skill）
summary: 四条方向按证据收敛并写死重开条件：M 开关生产 verify 固定 M=8、开关不触发（e2e 0 ms），prefill c4 慢 5.44%；chunk≠step 的 2 BF16 ulp 归因 M=1 gemv vs M>1 steel GEMM 内核分裂，容差/top-2-gap 救不了，重开需共享多行 kernel；w8 target 投影 S1 三线 ≥0.98、S2 1.0、control 0/2983，但 2/臂 R95 6.6–6.9% > 余量 0.6–1.4%，速度不可判定，重开需更大 RAM/更快磁盘/更多进程或配对降 CV；#574 分辨率规则已入 measurement-design。另记 restarter 验证：重启后 120s 看 kv[github-since] 前进，才记 restart-ok；armed=0 期间通道死不会动作。
date: 2026-11-19
---

# RESULT — 第 133 轮：四条方向的收敛与重开条件

- Issue: [#578](https://github.com/qhy991/EngineTailor-internal/issues/578)
- 日期: 2026-11-19
- `device_runs: 0`：未取 Metal/CUDA 锁、未加载模型、未跑 gate/bench/profile；没有新源码、没有新方向。
- 本轮只把四条已合入 main 的方向收敛写进 `EXPERIENCE.md`，并把每条的重开条件写死；另补一条
  restarter 验证的运维经验。所有数字都引用既有归档，不重新测量。

## 0. 结论

| 方向 | 判定 | 一句话 | 重开条件 |
|---|---|---|---|
| **M 开关 −20.5%** | ❌ CLOSE | 生产 verify 前向固定 `M=8`，开关两臂是同一实现，e2e 收益 0 ms/0%；prefill 处 c4 慢 5.44% | 只有生产形状变到 verify `M≥16`（B≥2 或新 target）才可能有用，需新的预注册 e2e |
| **chunk≠step 2 BF16 ulp** | ✅ 归因完成 | 唯一来源是 `M=1 gemv` vs `M>1` steel GEMM 内核分裂；容差/top-2-gap 不能恢复逐 token 相同 | **kernel 项目**：共享多行 kernel + 每行归约顺序与 `M=1` 相同；step/chunk 共用 + 验证 attention 逐行 SDPA |
| **w8 target 投影** | ⚠️ 速度未决 | S1 三线 ≥0.98、S2 1.0、control 0/2983；S3 `S3_INCOMPLETE`，2/臂 R95 6.6–6.9% > 余量 0.6–1.4% | 更大 RAM（全 staging 装得下）或更快磁盘，或 4+ 进程/臂；按 #574，4/臂仍只有 R95≈4.9%，真正判定还需配对设计把 CV 压到 ≤0.5–1.2% |
| **#574 分辨率规则** | ✅ 已入 skill | 定通过线前必须算 `R95`；`δ ≤ R95` 只能写“未决” | 这是规则本身；无重开条件，适用于新预注册，不追溯历史判决 |

## 1. M 开关（#540/#542 → #551/#554）：CLOSE，生产形状不触发

**来源**：`runs/dlite-m-switch-e2e-20261118/RESULT.md`（#551）、
`runs/dlite-prefill-m512-20261118/RESULT.md`（#554）、
`runs/dlite-proj-gemm-knobs-20261118/RESULT.md`（#542）。

真实注册 workload 的 verify 前向固定 **M=8**：

| 相位 | Linear 调用 | M 直方图 | max M | M≥16 |
|---|---:|---|---:|---:|
| prefill | 1736 | M=1×496、M=511×248、M=512×744、M=77×248 | 512 | 1240 |
| verify | 2728 | M=8×2728 | 8 | **0** |

- verify：11 个 forward，每 forward 248 次 target `nn.Linear`（248 = 32 层 × 7 种投影），
  **2728 次调用全部 M=8，0 次 ≥16**。
- 生产 decode 的 M=8 已经走 `a` 的快路径（约 75.48 ms，94–95 GB/s，接近 73.82 ms 的带宽下限）。
  开关在 M=8 两臂是**同一实现**，e2e 收益恒为 **0 ms / 0%**——不是噪声盖过，而是两臂相同。
- #542 的 **−20.5%** 是 M=16 的 119.39→94.88 ms，只相对于生产**从不发起**的 M=16 慢路径；
  M=8 若误用 c4 反而 **+23.1%**（92.95 对 75.48）。
- prefill 确有 M=511/512，但 #554 实测 c4 在 timing 加权 prefill 上慢 **5.44%**
  （selected c4/a 1074.01/1018.56 ms；fwd −7.76%、rev −3.23%），M=511/512 分别慢
  6.22%/5.69%；c4 只在 M=77/84/88/132 快 9–10%，即使只在这些 M 使用也只省 **0.147%**。
  M=8 的 c4 +24.4% 由 `ms` 的 M≤15 边界挡住（`ms/a` 1.004）。

**重开条件**：只有生产 forward 形状变到 verify **M≥16**（例如 B≥2 的 verify 使 M=16/24/32，
或新 target/README 范围）才可能有用；那是一个新 target/新预注册 e2e，不是本轮结论的延伸。
prefill 侧已被 #554 测成负收益，不是重开理由。

## 2. chunk≠step 的 2 BF16 ulp（#557）：归因完成，重开=内核项目

**来源**：`runs/chunk-step-ulp-20261119/RESULT.md`（#557）。

相同输入下逐 op 对照（MLX 0.31.2，LFM3 bf16 引擎）：

- **唯一来源是 bf16 矩阵乘的 `M=1` vs `M>1` 内核分裂**：`M=1` 直接走 `gemv`；
  `M>1` 走 steel GEMM（regular 或 split-K，按形状再分）。
  `rms_norm`、QK-norm、`conv1d` vs 7-tap、`_conv_shift_add`、短上下文 SDPA 全部逐位相同。
- CPU 上 10 条投影 + tied `lm_head` 有 **21–31%** 的 bf16 输出不同；GPU 上只有 **0.02–0.11%**
  不同（两路都正确舍入，只在舍入边界偶发翻转）。但级联后仍得到同样量级的状态漂移：
  logits `max|Δ|` **4.38e-1 / 3.91e-1**（CPU/GPU）、k/v 状态全局相对 **6.7e-3 / 5.4e-3**、
  argmax **8/8**；首处分歧是第 0 层 conv 的 `in_proj` 矩阵乘（`x_in` 与 normed 逐位相同）。
- **容差 / top-2-gap 救不了**：ε 无法在不做 step 的情况下评估；实测 max 只是样本上界；
  即使每行 argmax 都判对，提交的仍是 chunk 状态，下一步的参考状态已经偏离。
  逐 token 精确只有“用 step 验证”一条路，而那没有收益。

**重开条件**：内核项目——写一个多行 kernel，使每个输出元素对每一行保持与 `M=1` 内核相同的
归约顺序，并让 **step 与 chunk 共用它**；再把验证 attention 改成逐行 SDPA（对每行自己的 key
切片调用与 step 相同的形状）。这是内核工程，不是配置项；需要独立立项与 spike。
除非 owner 明确把“与 step 流逐 token 相同”改成更弱的契约，换验证规则不成立。

## 3. w8 target 投影（#525）：数值两关 PASS，速度不可判定

**来源**：`runs/dlite-target-w8-screen-20261118/RESULT.md`（#525）、
`runs/round129-direction-audit-20261119/RESULT.md`、`#574` 的分辨率规则。

### 3.1 数值关（S1/S2）与字节账

| 口径 | bf16 基线（注册 receipt） | w8 | 差 |
|---|---:|---:|---:|
| overall | 2957/2983 = 0.99128 | **2948/2983 = 0.98827** | −9 |
| zh | 445/450 = 0.98889 | **447/450 = 0.99333** | **+2** |
| en | 2512/2533 = 0.99171 | **2501/2533 = 0.98737** | −11 |

- 三条注册线都 ≥0.98；control 全部预测 token 移位 `(t+1) % VOCAB` 后判 FAIL（**0/2983**）。
- S2 投机自洽 **2939/2939 = 1.00000**（阈值 0.98；bf16 基线 2947/2958 = 0.99628），
  逐例 `mean_accept` 按计时权重加权 **3.3907**（bf16 3.4638，**−2.11%**）。
- 量化字节 **7,138,181,120 → 3,792,158,720**，比值 **0.53125**（每 64 个权重带 4 字节 scale+bias）。

### 3.2 S3 与“速度不可判定”

- 冷 S3：7 个进程（4 有效、3 void）。w8 第二进程两次被 anchor drift 作废
  （ctx4096 **4.56% / 7.07%**），凑不齐“同臂两个进程中位数取均值” → `s3.json` decision
  **`S3_INCOMPLETE`**（不是 PASS，也不是 FAIL）。
- 有效对指示值 bf16 s3-1 vs w8 s3-2r：ctx512 **0.786**、ctx4096 **0.794**（都 <0.80），
  但**不接受为 PASS**。
- §12 零设备分辨率：bf16 A/A twin 两进程 92.876 / 97.605 ms（ctx512，CV **3.5%**）、
  96.916 / 102.189 ms（ctx4096，CV **3.7%**）。2 进程/臂的比值 95% CI 半宽
  **R95 ≈ 6.6–6.9%**（0.79 处约 ±0.05 绝对），而判定余量只有 **0.6–1.4%**（0.006–0.014 绝对）；
  **CI 是余量的 4–9 倍**。即使 host 清到 #524 的 A/A 校准（~0.3–0.5%），0.6–1.4% 的余量
  仍要求 CV ≲0.5–1.2%（2/臂）才能 95% 分辨。
- 这不是“主机不安静”一个因素：bf16 的两个进程（92.876 vs 97.605，5.1%）本身就是
  同臂 A/A twin 的分散，是协议自身的过程噪声。

### 3.3 重开条件

目标是**把 R95 压到余量以下**。可行路径：

1. **更大 RAM**：全 staging 装得下（全 staged 加载 4.45 s 热 / 8–12 s 冷估计，对比 T7
   冷加载 **216 s**），从而在窗口内跑足够多进程/臂。当前 16 GiB 机器上 staged S3 的 swap
   守卫失败过（“staging 解决了 I/O，但没有解决内存”），所以 RAM 是闸。
2. **更快磁盘**：把 T7 的 216 s 冷加载降下来，让更多进程/臂装进窗口。
3. **4+ 进程/臂的窗口**：但按 #574 的公式，`c=3.5%` 时 4/臂仍只有 **R95≈4.9%**，
   仍大于 1.4% 的余量；所以 4/臂是**必要条件，不是充分条件**。要正式分辨 1% 量级需要
   ~50–100/臂（不现实），或者用配对同进程设计把 CV 压到 **≤0.5–1.2%**。
   S3 协议的改动属于 owner 的 dated amendment，worker 不能自行改。

**语义边界**：S1/S2 是注册的数值/自洽关，不等于完整语义 PASS。w8 的自由生成答案长度已经变化
（`code-zh-review` 231→209、`retrieve-en-summary` 75→61、`history-en-plan` 44→57），
并且 `qwen35_4b-documents-32768` 第 15 个答案位置有一个 oracle margin **1.4423** 的 confident
位置翻了。任何候选任务都必须做完整自由生成答案语义评审，不能只看 S1/S2 数字。
**速度未决 ≠ DISPATCH 成立。**

## 4. #574 分辨率规则：已入 skill

**来源**：`skills/enginetailor-measurement-design/SKILL.md` §3（PR #575，提交 `6e5cc67a`，
已镜像到 `.claude/skills/` 与 `.agents/skills/`）、`runs/dlite-target-w8-screen-20261118/RESULT.md` §12。

规则：

- `c` = 每臂进程级 CV（同源 A/A 进程的 SD/mean）；`k` = 每臂独立进程数。
- 比值均值的 95% CI 半宽：`R95 = 1.96 · sqrt(c_A²/k_A + c_B²/k_B)`；
  等臂 `R95 = 1.96 · c · sqrt(2/k)`。
- 观测余量 `δ` 只有 `δ > R95` 才能把通过线放到 CI 外；等价地
  `k ≥ 2 · (1.96 · c / δ)²`。
- `δ ≤ R95` 时结果只能是**“未决”**，不是 PASS/FAIL。处理方式：加进程/臂、换更安静主机、
  降低估计量方差（同进程 ABBA/BAAB 配对、fwd/rev quartet、更多 reps、median），或把
  “本设计只能分辨 δ ≥ X”写进预注册。**不降低任何阈值、不缩用例、不改 α、不追溯历史判决。**
- 这不是放松：它不能把 FAIL 变成 PASS，只能阻止没有分辨力的 PASS/FAIL。

**重开条件**：无——这就是规则本身；适用于新的预注册。

## 5. 运维经验：restarter 的验证只能由“重启后的新局面”证明

**来源**：`runs/round131-restarter-restart-verify-20261119/RESULT.md`（#568）、
`docs/DISPATCH-RESTARTER.md`、`runs/round127-channel-restarter-20261119/RESULT.md`、
`runs/round128-restarter-defects-20261119/RESULT.md`。

**改前**：只看“进程起来了” → 假成功。TMUX bug 那次：`pkill -INT` 杀掉了 dsh，但脚本把调用
tmux 的变量也叫 `TMUX`，从带 `TMUX` 的 tmux pane 启动时覆盖了客户端 socket，
`kill-session`/`new-session` 报 `error connecting to /opt/homebrew/bin/tmux
(Socket operation on non-socket)`——进程确实起来了（宿主 guard 在 +192 s 拉起），但
restarter 自己的重启动作失败了，通道一度真的断了。

**改后**：重启命令返回后等 **120 s**，读 poller 自己的游标 `kv['github-since']`：

| 重启后 120 s 的游标 | 记录 | 是否重新武装 |
|---|---|---|
| 比 T0 前进 | `restart-ok` | `armed=0` |
| 没前进 | `restart-ineffective` | `armed=1`，下个 tick 还能再试 |
| 启动命令失败 | `restart-failed` | `armed=1` |
| 游标读不到 | `restart-unverified` | 不重新武装（避免无依据循环） |

旁证用 `dispatch_health.sh = alive` 与工单 assignment 增加（恢复为 assignment 2 / 3），
但**不能用“进程存在”替代游标前进**。两次真实重启验证：第一次 `restart-failed`，宿主 guard
在 +192 s 拉起新 dsh、游标前进到 23:18:13.769Z；修 `TMUX` → `TMUX_BIN` 后第二次
`restart-ok`，新 pid 48032、游标 +1 s、120 s 窗口内、工单恢复为 assignment 3。

**已知边界**：`armed=0` 期间通道若死，restarter 不动作——这是“一次安静期最多一次重启”的取舍。
`restart-ineffective` / `restart-failed` 会重新武装，`restart-unverified` 不会。

## 6. 证据与限制

- 本轮没有新增设备测量；所有数字来自上述已合入 main 的 run archive 与 skill 文档。
- 没有改 `enginetailor/`、oracle、gate、workload、注册阈值或历史判决。
- 没有为了“有产出”开新方向；四条都是被证据关掉/归因/标为未决的。
- w8 的 S3 仍是 `S3_INCOMPLETE`，不是 PASS；指示值 0.786/0.794 只作参考。
- 冷 S3 的主机漂移是时间方差，不是固定偏差；但 §12 说明即使安静窗口，2/臂也分辨不了
  0.80，这是设计分辨率问题，不是执行问题。
- #574 规则适用于新预注册，不追溯改变 #525 的 `S3_INCOMPLETE`。

## 7. 验证

- `git diff --check` 干净。
- `python3 scripts/build_run_index.py --check` → `runs/INDEX.md is current`。
- `python3 scripts/check_ledger_archive.py` → 263 campaign-merge rows / 257 slugs / 154 metric rows，
  154 verified、0 violation；本轮不改 `campaign-merge` 行。
- `python3 -m unittest tests.test_ledger_archive tests.test_experiment_records_untracked` →
  **12 tests OK**。
- `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ~/Agent4Kernel/enginetailor-mac-venv/bin/python -m enginetailor.smoke`
  → **SMOKE PASS**（系统 Python 3.9 缺 `torch`，是本机环境；venv 里 torch 2.12.1 跑通）。
- 零设备：未取 Metal/CUDA 锁、未加载模型、未跑 gate/bench/profile。
