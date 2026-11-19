---
slug: dlite-target-w8-screen-20261118
title: dlite target w8 筛查（#525，int8-g64 投影）
verdict: S1 PASS / S2 PASS / S3 BLOCKED_ON_HOST_QUIET（冷 S3 的 anchor drift 是主机时间方差；当前 host 有 ane-weave lane、桌面 CPU、load 2.43、free 11.4 GiB）
device_runs: S1/S2 4 次启动（1 有效）+ 7 次加载/staging 测试 + 3 次 staged S3 尝试（全部 void）+ 冷 S3 7 个进程（4 有效、3 void）
gate: NOT_RUN（无候选；S1/S2 复用注册 gate 函数，不是 gate_final 的注册运行）
cell: qwen35-dlite-m4
issue: '#525'
summary: int8-g64 量化 target 32 层投影后，注册 teacher-forced 门槛 PASS（overall 2948/2983 = 0.98827，zh 447/450 = 0.99333，en 2501/2533 = 0.98737；zh 比 bf16 多 2 个），负控制 PASS，投机自洽 2939/2939 = 1.0、加权接受数 -2.11%；量化字节 7.138→3.792 GB（0.53125）。S3 冷路径 7 进程（4 有效）跑完但 w8 第二进程被 anchor drift 作废（S3_INCOMPLETE）；诊断证明漂移是主机时间方差（load1 2.35、桌面 CPU 25–60%、进程间 5–6%，>0.6–1.4% 余量），当前 host 有 ane-weave lane + free 11.4 GiB，安静 preflight 判 S3 BLOCKED_ON_HOST_QUIET。有效对指示值 0.786/0.794 只作参考，不接受为 PASS。另有一个 32K confident 位置翻转和多例自由生成答案长度变化，留给候选任务的语义评审。
---

# RESULT：dlite target w8 筛查

预注册：`runs/dlite-target-w8-screen-20261118/META.md`（`9faf2f1d`，`device_runs: 0`，先于设备推送）。
探针：`probe/dlite_target_w8_screen.py`（sha256 `9058ce75…`，结果前提交 `e7deecb2`）；
CPU 单元测试：`tests/test_dlite_target_w8_screen.py`（4 tests PASS）。
不改 `enginetailor/`，不产生候选，不主张任何 e2e 收益。

> 本轮只回答 owner 2026-11-19 的问题：zh teacher-forced 还有多少余量、w8 会吃掉几个、
> 值不值得派候选任务。S1/S2 复用注册 gate 的数值函数与投机自洽函数；阈值 0.98 一字未改。

## 0. 判定

1. **S1 数值：PASS。** overall **2948/2983 = 0.98827**，zh **447/450 = 0.99333**，
   en **2501/2533 = 0.98737**；三条线都 ≥ 0.98。控制同时 PASS：把所有预测 token
   移位 `(t + 1) % VOCAB` 后 `gate.score` 判 FAIL（0/2983）。
2. **对 bf16 基线的差：zh +2，en −11，overall −9。** zh 的 4 个 mismatch 余量没有被吃掉，
   反而少了 2 个：`code-zh-review` 252→253、`retrieve-zh-exception` 34→35。
   绝大多数新增失配落在低 margin 位置（见 §3），**但有一个 confident 位置（margin 1.44）
   在 32K 文档 case 翻了**，这是候选任务语义评审必须重点看的一处（§3.3）。
3. **S2 投机自洽：PASS。** 2939/2939 = **1.00000**（阈值 0.98；bf16 基线 2947/2958 = 0.99628），
   EOS 与 256-token 预算未违约；逐例 `mean_accept` 按计时权重加权 **3.3907**，bf16 3.4638，
   **-2.11%**（META 预测 ±3% 内）。
4. **S3：`BLOCKED_ON_HOST_QUIET`（正式判定仍未成立）。** 冷 S3 因 w8 第二进程 anchor drift
   作废（S3_INCOMPLETE，§6）；零设备/主机侧诊断证明漂移是**主机时间方差**：S3 预检 load1 2.35、
   桌面/常驻进程 CPU 25–60%、进程间 5–6%、within-point 3–7%，都大于 0.6–1.4% 的判定余量。
   当前 host 有 ane-weave clean-boot lane（`--no-locks`，26%+11%+ANECompiler 30%）、
   load 2.43、free 11.4 GiB <15；安静 preflight 判 BLOCKED（§11）。
   有效对指示值 0.786/0.794 只作参考，**不接受为 PASS**。
5. **结论：数值门槛 PASS；S3 不能判，当前 `BLOCKED_ON_HOST_QUIET`。** 需要 owner 安排安静时段
   （§11 的前置条件）再跑冷 S3；不降 preflight、不放宽 anchor、不用 staged。
   若 S3 正式 PASS → DISPATCH；当前 DISPATCH 不成立。
6. **一个必须先说的语义风险：** S1 是沿 oracle 轨迹的 teacher-forced 口径，S2 只查自洽；
   w8 的自由生成答案长度已经明显变了（`code-zh-review` 231→209、`retrieve-en-summary`
   75→61、`history-en-plan` 44→57），并且 §3.3 的 32K confident 位置翻了。
   数值门槛 PASS 不等于语义 PASS；候选任务（T3）的完整答案语义评审必须覆盖这些 case。

## 1. 零设备推导：zh 还有多少余量，w8 会吃掉几个

Owner 在开窗之前要求先算这笔账（#525 comment 2026-11-19）。这一节全部用仓内冻结件
（`reference/oracle.json` sha256 `0322d573…`）和目标权重，未跑 target 前向。

**现有 zh 数字。** 注册 gate receipt（`reference/gate-receipt.log`，`c0b972ef`）：
zh **445/450 = 0.98889**，5 个 mismatch；0.98 的线是 441/450，即最多 **9** 个，
所以只允许再加 **4** 个。5 个 mismatch 全在两个 case：`code-zh-review` 4 个（252/256）、
`retrieve-zh-exception` 1 个（34/35），其余 6 个 zh case 全对。
en 2533 位里 21 个（0.99171），线是 2483（+29）；总体 2957/2983（0.99128），线是 2924（+33）。
**binding 的只有 zh。**

**bf16 的扰动尺度。** oracle 在 `code-zh-review` 的最小 margin 依次是
0.001 / 0.0493 / 0.062 / 0.078 / 0.082 / 0.0882 / 0.09 / …；该 case 恰好翻掉前 4 个、不翻
0.082/0.0882/0.09。`retrieve-zh-exception` 翻掉 0.0387、不翻 0.182。
把 26 个注册 mismatch（zh 5 + en 21）拟合成逐位独立的高斯扰动
P(flip) = Φ(−margin/σ)，得 **σ_bf16 = 0.0941**（zh 预测 3.9 对实测 5，en 22.1 对 21），
即 bf16 在本 suite 上的 logit 扰动尺度约 0.09。

**w8g64 的权重量化误差（实测，非估计）。** 在注册 MLX 0.32.3 下，对目标 checkpoint 的
20 个 2-D 投影张量（layers 1/8/16/24 的 GDN `in_proj_qkv`、`out_proj` 与 MLP
`gate/up/down`，均为 bf16）做 `mx.quantize(bits=8, group_size=64)` 再反量化，
相对 L2 误差中位数 **0.00543**（范围 0.00539–0.00563）。
同环境的 bf16 激活舍入：8 位有效位、half-ULP 相对 2^-8、在 [1,2) 尾数上均匀舍入，
单次相对 RMS ≈ 0.0019；一个 matmul 的输入与输出各舍入一次，合计 ≈ 0.0027。
**w8 的权重噪声约为 bf16 单 matmul 噪声的 2.0 倍。**

**会吃掉几个。** 把 w8 的新增噪声记成 k 倍 σ_bf16（总噪声 = 原 bf16 噪声 ⊕ w8 权重噪声，
k = sqrt(1 + 2.0² × 基线里 matmul 项的方差占比)），在 zh 的 margin 分布上重算：

| k | zh 期望 mismatch | 过 9 个的线 |
|---:|---:|---|
| 1.6 | 6.8 | 过 |
| 1.8 | 7.8 | 过（贴线） |
| 2.0 | 8.7 | 贴线 |
| 2.1 | 9.2 | 不过 |
| 2.2 | 9.7 | 不过 |
| 2.4 | 10.6 | 不过 |
| 2.6 | 11.5 | 不过 |

2.0² 乘上 matmul 在 bf16 误差里的方差占比：占比 1.0 → k=2.24；0.7 → k=1.95；0.5 → k=1.73。
**结论：零设备推导落在门槛上（k≈1.7–2.2，zh 期望 7.3–9.9 个，线是 9），
既不能判“过不了”，也不能判“稳过”，所以必须用一次真实 S1 来定。**
（旁证，非本 target：同 recipe 的 draft body w8g64 在 5 层 0.6B 上 proposal 一致率
850/875 = 0.9714，首位置 0.992；本 target 是 32 层，只会更多。）

**为什么不放宽阈值。** 0.98 与“zh 最多 9 个”是注册规则（owner 2026-10-29）；
本轮不改阈值、不改 oracle、不改 workload。

## 2. 执行与卫生

### 2.1 四次启动

| # | label | 结果 | 原因 |
|---:|---|---|---|
| 1 | `w8-screen` | VOID | `mlx_lm.load` 的 `mx.eval` 报 Metal command-buffer timeout（T7 exFAT 上加载的已知问题） |
| 2 | `w8-screen-r1` | VOID | 同上，重试仍超时 |
| 3 | `w8-screen-r2` | VOID | 加载成功（114 s），探针在量化时对无 bias 的 `Linear` 取 `.bias` 崩溃；未进入任何测量 |
| 4 | `w8-screen-r3` | **有效** | 加载改为 `mx.stream(mx.cpu)`（#524 §4 的办法），量化、S1、S1 控制、S2 正常 |

前两次 VOID 与 #524 的启动 2 完全同因；修复不是放宽任何规则，而是 #524 已记录的加载
workaround：把 `Engine` 构造包在 `mx.stream(mx.cpu)` 里，文件的读与 sanitize 在 CPU 上做，
加载后的数组在统一内存里，前向仍用 GPU stream。第 3 次是探针 bug（`getattr(module, "bias", None)`），
在有效运行前修掉；量化谓词、S1/S2 规则、阈值都未改。
探针源码 sha256 `9058ce7559358d85ddadad7e1bc8d94f76074970487402ca32c9319cc4aa4fb3`，
在结果前提交 `e7deecb2`。

主机：Apple M4 16 GB，macOS 27.0.0，Python 3.12.10，**MLX 0.32.3 / mlx-lm 0.32.0**
（target 的注册环境）。一次外层 `orchestrate/lock_run.py` 持两把 Metal 锁。

预检（`receipt.preflight`）：disk 15.714 GiB ≥ 15、load1 2.11 < 4、swap used 701.44 MB < 3000、
thermal 0；**通过**。S1 的 swapout 增量 **0**（META §4 的点级卫生），峰值 RSS 4568 MB、
MLX 峰值 8221 MB，均 < 12 GiB。加载/量化阶段各有 1164 / 3692 页 swapout 增量，属准备阶段，
不是测量点；S1/S2 的读数不受影响。

### 2.2 量化账（与 META 的字节预测逐位对账）

- 选中 **248** 个 `nn.Linear`（32 层，路径 `language_model.model.layers.*`）；
  embedding、tied lm_head、draft、norms 未动。
- 权重字节 **7,138,181,120 → 3,792,158,720**，比值 **0.53125**，
  即每 64 个权重带 4 字节 bf16 scale+bias（META 预测的 1.0625 因子）。
- 量化 0.95 s，逐层 `mx.eval` + `mx.clear_cache()`；峰值 MLX 8221 MB。

## 3. S1 数值（注册 gate.teacher_forced + gate.score）

S1 用 **419.1 s**（与 bf16 的 415 s 同量级），逐位比对 2983 个答案位置。

| 口径 | bf16 基线（注册 receipt） | w8 | 差 |
|---|---:|---:|---:|
| overall | 2957/2983 = 0.99128 | **2948/2983 = 0.98827** | −9 |
| zh | 445/450 = 0.98889 | **447/450 = 0.99333** | **+2** |
| en | 2512/2533 = 0.99171 | **2501/2533 = 0.98737** | −11 |
| confident (margin ≥ 1.0) | 2449/2449 | 2448/2449 = 0.99959 | −1 |

三条注册线都过（overall/zh/en ≥ 0.98）。

### 3.1 zh：余量没有被吃掉

| case | bf16 | w8 | w8 mismatch 位置（oracle margin） |
|---|---:|---:|---|
| tool-zh-search | 39/39 | 39/39 | — |
| tool-zh-json | 21/21 | 21/21 | — |
| code-zh-fix | 18/18 | 18/18 | — |
| code-zh-review | 252/256 | **253/256** | 114 (0.1606), 127 (0.0780), 204 (0.0010) |
| retrieve-zh-exception | 34/35 | **35/35** | — |
| retrieve-zh-table | 22/22 | 22/22 | — |
| history-zh-plan | 50/50 | 50/50 | — |
| history-zh-correction | 9/9 | 9/9 | — |
| **zh 合计** | **445/450** | **447/450** | 3 个 |

w8 把 `code-zh-review` 的两个近 tie（0.0493、0.062）和 `retrieve-zh-exception` 的
0.0387 推回了 FP32 的 argmax，同时在 `code-zh-review` 新增一个 margin 0.1606 的失配。
净结果是 **+2**，没有用掉 4 个余量。

### 3.2 en：−11，全部在低 margin

新增失配分布在 `documents-1024`（−2）、`documents-4096`（−3）、`agent-8192`（−2）、
`documents-8192`（−1）等；`documents-16384` 反而 +1。除 §3.3 的那一个以外，
新增失配的 oracle margin 都 < 0.23，和 bf16 一样是近 tie 位置。

### 3.3 一个 confident 位置翻了（候选任务必须看）

`qwen35_4b-documents-32768` 第 15 个答案位置：oracle margin **1.4423**，
bf16 对、w8 错；该 case 的匹配数仍是 251/256（5 个 mismatch）（另一个低 margin 位置被推回，净 0）。
confident 口径不是注册 gate 的必过项（README 写明“报告，不要求”），gate 仍 PASS；
但这说明 32K 预填充后的 w8 扰动可以超过 1.4 个 logit，候选任务（T3）的完整答案
语义评审必须专门看这个 case。S1 只判 top-1，不判语义。

## 4. S1 控制

把 w8 的每个预测 token 换成 `(t + 1) % VOCAB`（与 `gate_final --negative-control` 同一变换），
喂回 `gate.score`：**0/2983，passed False → CONTROL PASS**。筛查用的打分路径能拒绝错误输入。

## 5. S2 投机自洽

`gate_final.speculative_consistency(engine, data["cases"])`（同一 engine、同一 26 case）：
**2939/2939 = 1.00000**，passed（阈值 0.98）；EOS 与 256-token 预算未违约（函数违约会抛错）。
bf16 基线是 2947/2958 = 0.99628。逐例 `mean_accept` 按计时权重加权 **3.3907**，
bf16 3.4638，**-2.11%**（META 预测 ±3% 内）。

S2 用时 944.4 s；swapout 增量 0；峰值 RSS 4568 MB；MLX 峰值 9452 MB（<12 GiB）。

**自由生成的 token 数已经变了**（不是 S1 的 teacher-forced 口径；S1 仍沿 oracle 轨迹）：

| case | bf16 tokens | w8 tokens | w8 mean_accept |
|---|---:|---:|---:|
| code-zh-review | 231 | **209** | 2.811 |
| retrieve-en-summary | 75 | **61** | 2.727 |
| retrieve-en-exception | 53 | **59** | 4.615 |
| history-en-plan | 44 | **57** | 2.800 |
| retrieve-zh-exception | 35 | **33** | 2.000 |
| documents-16384 / 2048 / 32768 / 4096 / 8192 | 253/254/255/255/254 | 256/256/256/256/256 | 2.677/2.793/2.753/2.656/2.656 |

其余 case token 数相同。长度变化本身不是 S2 的失败项（S2 只查自洽），但它是语义评审的
直接输入：`code-zh-review` 少了 22 个 token、`retrieve-en-summary` 少了 14 个、
`history-en-plan` 多了 13 个。候选任务的语义评审必须逐对读这些答案，不能只看一致率。

## 6. S3 verify 字节账：冷路径跑完，但 w8 第二进程被 anchor drift 作废 → S3_INCOMPLETE

Owner 2026-11-19 决定走冷路径、删 staged dir、恢复 15 GiB preflight（#525 comment 6999646079）。
本轮冷路径 4 个进程 + 3 次按规则重跑（w8×2、bf16×1），preflight **28.43 GiB** free，
全程 **27.5 min**；每个进程从 T7 加载 **215.7–216.0 s**，再跑 B=1-only 的 v(1,8)
（#524 方法：5 warm + 30 timed、median、anchor start/end、点级 swapout）。

| # | 臂 | load | ctx512 v(1,8) | ctx4096 v(1,8) | 判定 |
|---|---|---:|---:|---:|---|
| 1 | bf16 | 216.0 | **92.876 ms**（drift 0.80%） | **96.916 ms**（0.45%） | 有效 |
| 2 | w8 | 216.0 | 74.067（**7.14%**） | 82.301（1.66%） | void |
| 2r | w8 | 215.7 | **73.021**（0.34%） | **76.989**（0.05%） | 有效 |
| 3 | w8 | 215.8 | 77.277（1.57%） | 81.443（**4.56%**） | void |
| 3r | w8 | 216.0 | 73.044（0.54%） | 77.004（**7.07%**） | void |
| 4 | bf16 | 215.9 | 92.611（**3.01%**） | 96.728（0.75%） | void |
| 4r | bf16 | 216.0 | **97.605**（1.37%） | **102.189**（0.33%） | 有效 |

有效：**bf16 2 个**（s3-1、s3-4r）、**w8 1 个**（s3-2r）。META §4 的 anchor drift ≤3%
是硬规则；w8 的第二进程两次都作废（ctx4096 4.56% / 7.07%），所以 META 要求的
“同臂两个进程中位数取均值”凑不齐 → `s3.json` decision **`S3_INCOMPLETE`**
（不是 PASS，也不是 FAIL）。**S3 不能判，DISPATCH 不能据此声称。**

指示值（不是注册判定）：
- 有效对 bf16 s3-1 vs w8 s3-2r：ctx512 **0.786**、ctx4096 **0.794**（两 ctx 都 <0.80）。
- bf16 双进程均值 95.24 / 99.55 vs w8 单进程 73.021 / 76.989：**0.767 / 0.773**。
- w8 的作废点也在 73.0–77.3（ctx512）/ 77.0–81.4（ctx4096）；bf16 的作废点 92.6/96.7；
  点到点约 5% 波动，所以 anchor drift 作废的是**计时稳定性**，不是比值的符号。
- **方向的速度信号是好的（0.77–0.79 < 0.80），但正式判定要一个干净窗口，
  或者 owner 明确接受这组指示值。** staged 路径不再使用（内存闸已经证明会抓假）。

## 7. 与 META §5 预测的对账

| # | META 预测 | 实测 | 评价 |
|---:|---|---|---|
| 1 | S1 总体与 en 过线，zh 贴线 0.978–0.988 | 总体 0.98827、en 0.98737、**zh 0.99333** | 过线判断对；zh 的保守方向错（实测比预测好 0.5–1.5 个点） |
| 2 | S2 自洽率 ≥0.99，接受数变化 ±3% | 1.00000；**-2.11%** | 命中 |
| 3 | S3 比值 0.64–0.72 | 指示值 0.767–0.794（有效对 0.786/0.794）；正式 S3_INCOMPLETE | 方向对，数值高于预测 |
| — | 量化字节 7.14→3.79 GB（1.0625 因子） | 7,138,181,120→3,792,158,720（0.53125） | 精确命中 |

## 8. 限制

1. 这是**筛查**，不是准入：S1/S2 复用注册 gate 的数值函数，没有跑 `gate_final`，
   没有候选、没有开关、没有完整答案语义评审。
2. 加载走 `mx.stream(mx.cpu)`（#524 §4），与生产 `Engine` 的加载路径只在 sanitize 的
   几个逐元素算子（conv1d 换轴、norm +1）的 CPU/GPU 上有差别；#524 已注明这两条路径
   是否逐位相同没有验证。w8 臂与 oracle 的比对仍用同一冻结 oracle。
3. S3 未测，不能从 S1 推速度。
4. 一个 confident 位置在 32K case 翻了（§3.3）；top-1 一致率不覆盖语义。
5. 自由生成答案长度明显变化（§5）；数值门槛 PASS 不构成语义 PASS，语义评审仍是候选任务的门。
6. 冷 S3 的 anchor drift 作废了 w8 的第二进程（4.56% / 7.07% at ctx4096）和 bf16 的一个点
   （3.01%）；这是计时稳定性，不是比值。正式判定需要干净窗口；staged 路径已删，不再用。
7. staged S3 用过的 8.5 GiB preflight 是历史；本轮已删 staged dir，冷 S3 的 preflight 是
   28.43 GiB，满足 META §4 的 15 GiB。

## 9. 证据

- 预注册：`runs/dlite-target-w8-screen-20261118/META.md`（`9faf2f1d`）。
- 探针：`probe/dlite_target_w8_screen.py`，测试：`tests/test_dlite_target_w8_screen.py`。
- 原始 receipt/logs：`~/Agent4Kernel/EngineTailor-research-archive/dlite-target-w8-screen-20261118/`
  （`receipt.json` sha256 `eb8ab1fd84d71479dd40a6199ea911cd1dc736617cd29d02b9d8f42758b7ed48`，`guard/w8-screen-r3.*`；前三次 VOID 的 guard 日志同目录）。
- 探针源码 sha256 `9058ce7559358d85ddadad7e1bc8d94f76074970487402ca32c9319cc4aa4fb3`，
  测试 `7381b2d085f9edd7624a56fbf61bb4ddb86c7608f19542a64638a1bd1044f133`。
- 加载/staging 测试：`/tmp/load_test*.log`、`/tmp/stage_load*.log`、`/tmp/loadtest-guard/`；
  staged 目录 `~/Agent4Kernel/stage-w8-s3`（六个文件 sha256 已对 `contract.MODEL_FILES` 核过）。
- 冷 S3：`.../s3.json`（sha256 `cea146195ff81209689d4eb147d1d0440b9f8fcc8ab26665bd39b76ef563a951`）、`.../s3-cold.log`（sha256 `0fbd0ab3d13b02195ea05ab273225f3d937b0e42b7175c85b659b4de71793d32`）、`.../guard/s3-*`。
- 安静 preflight 实测：`.../quiet-host-check.json`（当前 host 的 BLOCKED reasons）。
- 冻结输入：`workload.json` sha256 `3f44660a…`，`oracle.json` sha256 `0322d573…`。

## 10. 220 s 加载：T7 exFAT、staging 与 staged S3 的内存代价

Owner 2026-11-19 要求先判断加载开销（#525 comment 6998427315）。全部在 CPU stream 上量
（`mx.stream(mx.cpu)`，#524 §4）；不是 S3 的计时。

| 读法 | 目标权重位置 | load |
|---|---|---:|
| 冷加载 1 | T7 exFAT（`~/models/...` 是 `/Volumes/T7/...` 的软链） | **216.02 s** |
| 冷加载 2（紧接其后，同脚本） | 同上（页缓存没有复用） | **215.83 s** |
| 部分 staging（shard1 5.33 GB 本地，shard2 3.99 GB T7） | 本地 APFS + T7 | **82.69 s** |
| 全 staging（两个 shard 本地；页缓存热） | 本地 APFS | **4.45 s** |
| 全 staging（冷盘估计） | 本地 APFS | ~8–12 s（未单独测） |

- 两次冷加载逐秒相同（216.02 / 215.83），CPU 时间只有 4.7 s：**220 s 是 T7 exFAT 的 I/O**，
  不是 MLX eval，也不是一次性的页缓存未命中——第二个进程同样 216 s。
- T7 吞吐约 43 MB/s（9.32 GB / 216 s）；本地 copy 5.33 GB 用 99.3 s（53.6 MB/s，T7 读）。
- staged 目录：`/Users/haiyan-mini/Agent4Kernel/stage-w8-s3`（已按 owner 决定删除）。六个 pinned 文件的 sha256
  全部与 `contract.MODEL_FILES` 相同（config / tokenizer / tokenizer_config / chat_template /
  两个 shard）；源仍在 T7，staged 是副本。
- 空间：target 9,319,828,096 B = **8.68 GiB**；全 staged 后 `df` 报 13.8 GiB free（APFS
  purgeable；高于 `window.HARD_DISK_MIN_GB = 8.0`）。**META §4 的 preflight 是 15 GiB**，
  staged 目录使 free < 15；本轮 staged S3 用 `--preflight-disk-gb 8.5` 跑，逐进程硬底线
  仍是 8.0。这是对预注册卫生规则的一处显式偏离，原因是 staging 改变了磁盘占用；
  数值/阈值未改。要常态化 staged，下一份 META 需要写 staged 的 preflight。
- 可安全清掉的缓存：`~/.cache/uv` 611 MB、`~/Library/Caches/pip` 332 MB、
  `~/Library/Caches/com.apple.python` 107 MB；`~/Library/Caches/apxinf` 1.1 GB 属于别的项目，
  未动。清缓存不是必须的（8.5/8.0 的底线已满足）。
- **staging 解决了 I/O，但没有解决内存**：staged S3 的 swap 守卫失败见 §6 的历史记录。
  Owner 已决定走冷路径并删除 staged dir；本轮冷 S3 的 preflight 是 28.43 GiB。

## 11. 为什么主机在漂，以及 S3 的安静 preflight

Owner 2026-11-19 拒绝用指示值判 PASS（漂移 4.56–7.07% > 余量 0.6–1.4%），要求干净窗口并问根因。
零设备/主机侧证据：

**S3 窗口（12:31–12:59）不安静。** 预检 load1 **2.3545**；swap 1015 MB；thermal 0；
12:31 的进程扫描没有 ane-weave lane，但桌面/常驻进程在跑：11:10 的 `ps` 里
LogiOptionsPlus 63.6%、trustd 29.6%、LogiVoice 24%（近期 CPU 均值），13:31 仍 25–30%/13%/10%；
DSH harness 12%。物理 HID idle 38 h（人远程操作，LogiOptionsPlus/ToDesk 这些远程桌面代理本身耗 CPU）。

**漂移是主机时间方差，不是固定偏差。**
- within-point：s3-2 的 ctx512 30 rep 从 73.05 → 77.73 ms（+6.4%），warm 72.4–72.7；
  s3-3r 的 ctx4096 point 76.87 → 77.08（稳定），但 end anchor 82.47（+7.1%）。
- anchor vs point：多个进程的 anchor 比 point 慢 2–3%（5-rep anchor 对短突发更敏感）。
- 进程间：bf16 92.876 vs 97.605（5.1%）；w8 73.021 vs 77.277（5.8%）。
- **余量 0.6–1.4% < 主机方差 5–7%** → 指示值不能区分 0.80；owner 的拒绝成立。

**当前 host（13:38）更忙，S3 标 `BLOCKED_ON_HOST_QUIET`。**
ane-weave 的 `clean-20261119b`（13:24+，`--no-locks`）在跑：apxinf-latency-worker 26%、
powermetrics 11%、ANECompilerService 29.6%；LogiOptionsPlus 18.5–29.6%；load1 2.43；
free **11.4 GiB < 15**（lane 的 cache）。静默 preflight 实测 reasons：
`load1 2.43 > 2.00`、`free disk 11.4 < 15`、`top process CPU 29.6% > 15%`、
`forbidden lanes apxinf/powermetrics/ANECompiler/ane-weave/ef3_/mt-m4-bin`。

**安静 preflight（已实现，`--s3-window` 先查）：** load1 ≤2.0、top 非自身进程 CPU ≤15%、
free ≥15、swap <3000、thermal 0、禁止 apxinf/powermetrics/ANECompiler/ane-weave/ef3_/mt-m4-bin/
gate_final/bench/mlx；不安静就写 `BLOCKED_ON_HOST_QUIET` 并在加载模型前退出。
**Owner 2026-11-19 决定：S3 冷启动暂缓，保留 `BLOCKED_ON_HOST_QUIET`，不要 kill 用户桌面进程。**

**干净窗口的前置条件（全部满足才开）：**
1. **没有其它测量 lane**（ane-weave clean-boot 等；它 `--no-locks`，Metal 锁不挡它，必须用
   quiet preflight 的进程扫描确认）；
2. **load1 ≤2.0**；
3. **free ≥15 GiB**（当前 11.4，ane-weave lane 的 cache 占了）；
4. **LogiOptionsPlus / LogiVoice 等桌面远程代理 CPU <15%**（或用户自己关掉；不 kill）；
5. swap <3000 MB、thermal 0；
6. 然后 30 min 冷 S3（4×216 s + B=1-only 计时，约 17 min）；anchor >3% 继续 void。

**S3 仍未判；DISPATCH 不成立。** 下一窗口按注册的 2 进程/臂跑；不降 preflight、不放宽 anchor、不用 staged。

## 12. S3 的分辨率：2 进程/臂在 0.80 线附近够不够（零设备）

Owner 暂缓 S3、要求换一项不依赖安静窗口的工作。这一节用已归档的冷 S3 数据回答一个会决定
窗口怎么用的问题：**预注册的 2 进程/臂 S3，在 0.80 线附近到底能不能分辨？**

| 臂/ctx | 进程值（ms；r=重跑，其余含作废点） | 均值 | 处理间 SD (CV) |
|---|---|---:|---:|
| bf16 512 | 92.876, 97.605 | 95.24 | 3.34 (3.5%) |
| bf16 4096 | 96.916, 102.189 | 99.55 | 3.73 (3.7%) |
| w8 512 | 73.021(r), 73.044(r), 74.067, 77.277 | 74.35 | 1.94 (2.6%) |
| w8 4096 | 76.989(r), 77.004(r), 81.443, 82.301 | 79.43 | 2.55 (3.2%) |

- 比值 = mean(w8) / mean(bf16)；2/臂的比值相对 SE ≈ sqrt(CV_bf²/2 + CV_w8²/2) ≈ **3.4%**，
  95% CI 半宽 ≈ **6.6%**；在 0.79 上约 **±0.05 绝对**。
- 判定余量：0.786 / 0.794 到 0.80 是 **0.006–0.014 绝对**（0.6–1.4%）。
  **CI 是余量的 4–9 倍** → 当前 2/臂的 S3 在 0.80 线附近**分辨不了**；owner 拒绝用指示值
  判 PASS 是对的。
- 这不是“主机不安静”一个因素：bf16 的两个进程（92.876 vs 97.605，5.1%）就是同臂的
  **A/A twin**，它的分散是协议自身的过程噪声。即使 host 清到 #524 的 A/A 校准（~0.3–0.5%），
  0.6–1.4% 的余量仍要求 CV ≲0.5–1.2%（2/臂）才能 95% 分辨。
- 干净窗口里能做的（不改阈值、不降标准）：
  1. 把 bf16 的两个进程当 **A/A twin**，在 S3 收据里报 CV；若 CV >2%，S3 的 PASS/FAIL
     在其余量上不具分辨力，应按“未决”而不是“过/不过”解读。
  2. 若要正式分辨 1% 量级，2/臂不够；需要更多进程/臂或配对设计（同一进程内的
     bf16→w8 量化配对，或更多 A/B/B/A block）。这会改动预注册的 S3 协议，属于 owner 的
     dated amendment，不是 worker 能自行改的。
  3. 当前 META 的 PASS/FAIL 仍是 2 进程均值；本节只把**不确定度**写清楚，不改变判定规则。
- 结论：**0.786/0.794 既不能判 PASS，也不能判 FAIL**；干净窗口里先按注册的 2/臂跑，
  并报 A/A twin 的 CV。如果 CV 仍 >1–2%，S3 只能到“未决”，需要 owner 决定是否加
  进程/配对重测。**没有降低任何阈值。**
