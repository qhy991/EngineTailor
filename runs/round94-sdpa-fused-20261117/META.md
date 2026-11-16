---
run: round94-sdpa-fused-20261117
issue: 455
round: 94
kind: measurement / light (model-free zeros arms, no ANE, no gate)
device_runs: 3   # 1 pre-registered probe + 2 interleaved controls (all model-free zeros arms)
lock_held: both Metal locks via orchestrate/lock_run.py
base: 392344cf17657fb3ee20b92e6ad52f1011d5bd3b
date: 2026-11-17
---

# #455 第 94 轮：forced-fused SDPA 同几何实测（轻量、无模型）

> 第 93 轮把 C3 的下一枪定为一次 10 秒级、无模型的 `force_fused=True` 对照，
> 但当时 swap 5898 MiB，超过了第 93 轮 owner 设的 3072 MiB 测量门（device_runs: 0）。
> 本轮 owner 的原文允许“轻量测量或纸面”，并给出本轮红线：**swap > 8 GiB 停、独占窗口**。
> 本轮据此只运行 **zeros arm（无模型、无 ANE）**，在 `orchestrate.lock_run` 的双 Metal 锁内
> 用 `--swap-limit-mib 8192` 跑一次；`--real`（要加载 4.1 GB 模型）仍受 3072 MiB 门限制，
> 本轮不运行。
>
> 正式 receipt 之后又跑了两轮 **default/fused 交错对照**（同样双锁、无模型），因为正式
> receipt 的第一个 arm（atlas）与最后一个 arm（stock）的 default−fused 差明显不一致
> （0.393 vs 0.036 ms）。对照证实 atlas 的差是冷启动/时钟爬升（warm 后 default 2.819 /
> fused 2.860），不是派发差异；c0/c1 的节省在 warm 状态下是 2.610 / 2.448 ms
> （正式 receipt 是 2.891 / 2.600）。判定仍按预登记 receipt 数，量级以 warm 对照为准。

## 0. 本轮要回答什么

第 93 轮（#453 / PR #454）的结论是：

1. MLX 0.32.4 对 `head_dim == 256`、`q_len > 8` 的 prefill **主动选择** unfused fallback；
2. stock 的 T=2786 满足 fused 派发条件，波前的 chunk（1393/1393、1393/2786）落到 fallback；
3. 因此 13.38 ms 里可能含一项“切分改变派发”的代价，决定性测量就是
   **同几何下 `default` vs `force_fused=True`**，判据预登记为
   `saved_raw = 6 × (c0_saving + c1_saving)`；
4. 判据：≥65.6 lane → CANDIDATE；30–65.6 → MARGINAL；<30 或更慢 → CLOSE。

本轮只做“把预登记的 zeros arm 跑出来、按预登记判据判”，不改判据、不改源码。

## 1. 本轮新增/改动的文件

| 文件 | 变化 | 作用 |
|---|---|---|
| `probe/jev_sdpa_dispatch.py` | `+ --swap-limit-mib`（默认仍 3072）、`swap_allows()`、receipt 记 `swap_limit_mib` / `swap_red_line_mib` / `swap_gate_source` | 让 owner 第 94 轮允许的“轻量测量”可执行，同时**不允许把红线抬到 8 GiB 以上**；`--real` 仍强制 3072 |
| `tests/test_jev_sdpa_dispatch_probe.py` | +1 个 CPU 测试 | 锁住“默认 3072 / 红线 8192 / 不得抬高” |
| `runs/round94-sdpa-fused-20261117/RESULT.md` | 新增 | 本轮结论 |
| `runs/round94-sdpa-fused-20261117/receipt.json` | 新增，**gitignored**（`runs/*/**`） | 预登记探针的原始 receipt；按 SHA-256 引用 |
| `runs/round94-sdpa-fused-20261117/evidence/interleaved.txt`、`interleaved2.txt` | 新增，**gitignored** | 两次交错对照的原始输出（warm 数出自 `interleaved2.txt`） |

不改 `enginetailor/` 源码、不改 oracle/gate、不写 KEEP/STOP、不声称任何候选成立。

## 2. 判定规则（沿用第 93 轮预登记，运行前已落盘）

1. **R0 环境对照**：atlas bd128（16×128，T=1408）的 default 与 fused 中位都要落在
   **[1.8, 4.0] ms**，否则版本/派发漂移，A1–A3 的解释作废。
2. **R1 stock 阈值**：`stock_full`（2786×2786）的 default 与 fused 应接近（两者都走 fused）；
   若 default 明显慢，说明本机走了另一条分支，§2.2 的 stock 对照不能引用。
3. **R2 chunk 节省**：`c0_saving = A1.default − A1.fused`、
   `c1_saving = A2.default − A2.fused`，`saved_raw = 6 × (c0_saving + c1_saving)`。
4. **R3 C3 判定**：`saved_lane = saved_raw × 0.69732`；
   ≥65.6 lane → CANDIDATE；30–65.6 → MARGINAL；<30 或负 → CLOSE。
5. **VOID**：任一窗口 swapouts 增长或 thermal>0 → 该窗口 VOID，不进判定。
6. **R4 数值**：real arm 未运行，本轮不报任何数值差、不判 gate。

## 3. 本轮明确不做

- 不加载模型、不建 ANE 程序、不跑 gate/bench；
- 不跑 `--real`（4.1 GB 模型，需 3072 MiB 门）；
- 不改 `enginetailor/` 源码，不写候选；
- 不判 C3 最终关闭（那是 owner 的决定），只按预登记给出 CLOSE 判定与其稳健性。
