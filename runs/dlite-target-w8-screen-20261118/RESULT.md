---
slug: dlite-target-w8-screen-20261118
title: dlite target w8 筛查（#525，int8-g64 投影）
verdict: S1 PASS / S2 PASS / S3 NOT COMPLETED（staged 尝试被内存守卫中止；冷加载窗口待开，不能判 DISPATCH）
device_runs: S1/S2 4 次启动（1 有效）+ 7 次加载/staging 测试 + 3 次 staged S3 尝试（全部 void）
gate: NOT_RUN（无候选；S1/S2 复用注册 gate 函数，不是 gate_final 的注册运行）
cell: qwen35-dlite-m4
issue: '#525'
summary: int8-g64 量化 target 32 层投影后，注册 teacher-forced 门槛 PASS（overall 2948/2983 = 0.98827，zh 447/450 = 0.99333，en 2501/2533 = 0.98737；zh 比 bf16 多 2 个），负控制 PASS，投机自洽 2939/2939 = 1.0、加权接受数 -2.11%；量化字节 7.138→3.792 GB（0.53125）。S3 未完成：staged 模型（8.68 GiB，六个 pinned 文件逐位相同）把加载从 216 s 降到 4.45 s，但 staged S3 的 9.32 GB 页缓存 + 旧 Probe 的 batch setup 触发 swap 守卫；下一窗口用冷加载 + B=1-only 计时（约 16–17 min）或修好 staged 内存。另有一个 32K confident 位置翻转和多例自由生成答案长度变化，留给候选任务的语义评审。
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
4. **S3 verify 字节账：未完成。** META 的 S3 要 4 个新进程；本轮在 staged 模型上试跑，
   第一个 bf16 进程就被 `window` 的 swap 守卫中止（594.5 MB > 512 MB），重跑 5.8 GB；
   第三个 w8 进程虽计时完成，但 ctx512 swapouts 增量 159076、anchor drift 4.73%，点作废。
   **没有有效的 w8/bf16 比值，不能判 S3。** I/O 已解决（staged 4.45 s），内存需要
   B=1-only 计时；冷加载的 4×216 s + 计时 ≈ 16–17 min，第二个窗口可行（§6/§10）。
5. **结论：w8 的数值门槛风险已解除，方向值得继续；但筛查尚未完成，不能判 DISPATCH。**
   S1/S2 都过了；S3 需要第二个窗口（冷加载 4×216 s + B=1-only 计时约 16–17 min），
   或者按 §10 把 staged S3 的内存修好后用 ~4 分钟窗口。S3 的通过线仍是
   w8/bf16 v(1,8) ≤ 0.80（ctx 512 和 4096 都成立）。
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

## 6. S3 verify 字节账：staged 尝试被内存守卫中止，冷加载的第二个窗口待开

META §2 的 S3：4 个新进程（bf16/w8/w8/bf16），每臂 v(1,8) 在 ctx ∈ {512, 4096}，
用 #524 的 5 warm + 30 timed / median / anchor 方法。本轮在 **staged** 模型上试跑，
被 `window` 守卫中止：

| 进程 | 结果 | void 原因 |
|---|---|---|
| s3-1-bf16 | ctx512 后中止 | swap growth **594.5 MB > 512 MB** |
| s3-1-bf16-rerun | 同上 | swap used **7352 MB > 4096**；growth 5833 MB |
| s3-2-w8 | 计时完成，但点作废 | ctx512 swapouts 增量 **159076**、anchor drift 4.73% |

`s3.json` 的最终 decision 没有写出（驱动在第三个进程后被停）；三个进程条目全部 void。**本轮没有有效的 w8/bf16 比值，不能判 S3。**
原因不是 I/O：staged 加载实测 **4.45 s**（页缓存热）/ 82.7 s（shard2 仍在 T7）/
216 s（T7 冷，§10）。原因是 **内存**：9.32 GB staged 文件页缓存 + #524 Probe 的
B=2/4 batch setup（它连 batch cache 与 refs 一起建）把 16 GB 机器推进 swap。
**B=1-only 的轻量计时已实现**（只建 `v(1,8)` 需要的 B=1 cache，不建 batch/refs；见 `probe/...` 的 `--s3-process`）：
冷加载 4×216 s + 4×~30–40 s ≈ **16–17 min < 30 min**；staged 路径在轻量计时下可能更快，
但下一窗口必须先复测 swap growth 是否回到守卫内。

## 7. 与 META §5 预测的对账

| # | META 预测 | 实测 | 评价 |
|---:|---|---|---|
| 1 | S1 总体与 en 过线，zh 贴线 0.978–0.988 | 总体 0.98827、en 0.98737、**zh 0.99333** | 过线判断对；zh 的保守方向错（实测比预测好 0.5–1.5 个点） |
| 2 | S2 自洽率 ≥0.99，接受数变化 ±3% | 1.00000；**-2.11%** | 命中 |
| 3 | S3 比值 0.64–0.72 | 未判（staged 尝试被内存守卫中止，§6） | — |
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
6. S3 未完成；staged 的 I/O 已解决（4.45 s），但 staged S3 的内存（页缓存 + 旧 Probe 的
   batch setup）触发 swap 守卫，且本轮对 staged preflight 用了 8.5 GiB（硬底线仍是 8.0）。
   冷加载 + B=1-only 计时的第二个窗口约 16–17 min；修好 staged 内存则 ~4 min。

## 9. 证据

- 预注册：`runs/dlite-target-w8-screen-20261118/META.md`（`9faf2f1d`）。
- 探针：`probe/dlite_target_w8_screen.py`，测试：`tests/test_dlite_target_w8_screen.py`。
- 原始 receipt/logs：`~/Agent4Kernel/EngineTailor-research-archive/dlite-target-w8-screen-20261118/`
  （`receipt.json` sha256 `eb8ab1fd84d71479dd40a6199ea911cd1dc736617cd29d02b9d8f42758b7ed48`，`guard/w8-screen-r3.*`；前三次 VOID 的 guard 日志同目录）。
- 探针源码 sha256 `9058ce7559358d85ddadad7e1bc8d94f76074970487402ca32c9319cc4aa4fb3`，
  测试 `7381b2d085f9edd7624a56fbf61bb4ddb86c7608f19542a64638a1bd1044f133`。
- 加载/staging 测试：`/tmp/load_test*.log`、`/tmp/stage_load*.log`、`/tmp/loadtest-guard/`；
  staged 目录 `~/Agent4Kernel/stage-w8-s3`（六个文件 sha256 已对 `contract.MODEL_FILES` 核过）。
- staged S3 尝试：`.../s3.json`、`.../guard/s3-*.{stdout,stderr,heartbeat,stack}*`。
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
- staged 目录：`/Users/haiyan-mini/Agent4Kernel/stage-w8-s3`。六个 pinned 文件的 sha256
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
- **staging 解决了 I/O，但没有解决内存**：staged S3 的 swap 守卫失败见 §6。B=1-only 计时已实现；
  下一窗口先用它复测 staged 的 swap growth，若仍超守卫则走冷加载（16–17 min）。
