# 第 104 轮 #488 — MLX 常见算子算力利用率普查：预登记

**本文件在任何测量之前写定并提交。** 判据、分母口径、指标选择规则、平台定义
全部在这里固定；测量之后只允许**补**观测，不允许改规则。若规则在执行中被证明
不可用，必须在 RESULT 里写明「规则 X 在测量后被改动，原因 Y」，而不是悄悄改。

提交锚点见本文件所在 commit；RESULT.md 会引用它。

---

## 0. 本机与软件（测量前采集）

| 项 | 值 | 来源 |
|---|---|---|
| 机器 | Apple **M4**，16 GiB 统一内存 | `sysctl machdep.cpu.brand_string hw.memsize` |
| OS | macOS **27.0.1** (26A434) | `sw_vers` |
| GPU 代 | `applegpu_g16g`（gen 16 < 17 → **NAX 不可达**） | 仓内实测，`runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md:95-99` |
| MLX | **0.32.3**（venv `clef-m4-env`） | `mlx-0.32.3.dist-info` |
| 空闲磁盘 | 17 GiB | `df -h /` |
| 起始 swap | used 4.66 GiB / 6.0 GiB | `sysctl vm.swapusage` |

**为什么是 0.32.3**：本机四个目标里三个在 M4 上，其中
`qwen-image21-…-t2i-dual-v1` 与 `clef-flash9b-…-m4-text-b1-4k-v1` **都钉 0.32.3**
（`fc25/requirements.txt:26`、`delivery/requirements.lock.txt:23,26`），
是 M4 侧的多数 pin。`minicpm5-2b` 钉 0.31.2、`minicpm-ocr-jev` 钉 0.32.4，
**本轮不测这两个版本**，结论的适用范围只到 0.32.3 —— 这一条写进 RESULT 的边界。
（按 `recipes/resolve-the-call-site-before-the-kernel-whitelist.md`：pin 是
per-target 的事实，不是 per-machine 的。）

**内存约束改变了设计**：16 GiB 机器上 swap 已用 4.66 GiB，`vm_stat` 的
free + inactive 约 5.9 GiB。所以带宽天花板**不用 issue 建议的 1 GB 缓冲**，
改为 4/16/64/256 MB 的尺寸扫描，由实测曲线证明带宽在哪一档进入平台，
再用平台档作天花板。**这不是降低标准，是把「1 GB」这个凭印象的常数换成实测依据**；
若 256 MB 档仍未进入平台，RESULT 必须明说天花板是下界。

---

## 1. 分母：只用本机实测可达峰，不用 datasheet

**明说：Apple 不公布 M4 GPU 的 BF16 TFLOPS，本报告不使用任何 datasheet 数字。**
全部表述统一为「**达到本机可实测峰值的 X%**」。

### 1.1 计算天花板 `C_compute`

- `mx.matmul` BF16，`(M,K,N)` = 4096³ 与 8192³，**各 ≥9 次**（8192³ ≥5 次）
- 取**中位数**；同时报 min / max / 相对离散度 `(max-min)/median`
- `C_compute` = 两个形状中**较高**的那个 TFLOP/s
- 另测 FP16 4096³ 作交叉核对（只报，不作分母）

**测量条件（必须随数字一起报）**：fresh process；两把 Metal 锁独占；
每个形状先 `mx.eval` 一次编译预热，预热**不计入**样本；`time_fn` 每次调用后
`mx.eval` 同步（即每个样本含一次提交+完成）；不锁线程、不改 QoS、不改 wired limit。

**先验核对**：仓内 M4 历史实测 MLX 4096³ 为 **3.335–3.497 TFLOP/s**
（`runs/qwen-image21-round24-gemm-20261108/RESULT.md:24`、
`runs/minicpm-prefill-small-m-gemm/RESULT.md:148`、
`runs/minicpm-prefill-gemm-efficiency/RESULT.md:58`）。
**若本轮落在该区间外 >10%，视为本轮机器状态异常，必须在 RESULT 里追因，不得直接采用。**

### 1.2 带宽天花板 `C_bw_rw` 与 `C_bw_read`

本轮绝大多数带宽 op 是**读+写**，所以**分母必须也是读+写**，
否则会拿纯读天花板去压 R+W 的 op、系统性低估利用率。故测两个：

- `C_bw_rw` = 1 读 1 写的流式 kernel（`mx.negative`）在平台尺寸的 GB/s
  —— **这是所有 R+W 带宽 op 的分母**
- `C_bw_read` = 纯读归约（`mx.sum`）的 GB/s —— 只作诊断，**不作分母**

尺寸扫描 4 / 16 / 64 / 256 MB（每缓冲），≥9 次取中位。
字节口径：`negative` = `2 × nbytes`（1R+1W），`sum` = `1 × nbytes`。

### 1.3 厂商参考（MPP）

`mx.matmul` 之外的 Apple MPP 基准**本轮不测**：调用它需要写 Obj-C/Metal 宿主程序，
不在本轮的脚本-可复跑范围内，且会吃掉设备预算。
仓内已有一个历史外部参考 **MPP 8192³ = 3.468 TFLOP/s**
（`runs/qwen-image21-round24-gemm-20261108/RESULT.md:25`），
RESULT 会**引用但标注「本轮未复测」**，不作为分母。

---

## 2. 指标选择规则（roofline，机械执行，测量前固定）

**不允许按数字好看与否选指标。** 规则是：

1. 对每个 cell 算**算术强度** `AI = FLOP / bytes`（FLOP 与 bytes 的口径见 §4）
2. 算**交叉点** `AI* = C_compute / C_bw_rw`（TFLOP/s ÷ TB/s，单位 FLOP/byte）
3. `AI >= AI*` → 该 cell 报 **TFLOPS**，分母 `C_compute`
4. `AI <  AI*` → 该 cell 报 **GB/s**，分母 `C_bw_rw`

`AI*` 本身由本轮实测的两个天花板决定，所以规则是**自洽的**而不是外部拍的。

**防止「悄悄换指标」的机制**：脚本对**每一个 cell 都同时算出 TFLOPS 和 GB/s
以及两个利用率**，全部写进 JSON。主表只按上面的规则显示其中一个，
**另一个在 JSON 里随时可查**。规则是机械的，任何人可以用同一份 JSON 复算。

**不许**拿带宽 op 的 GB/s 去和计算天花板比 —— 规则第 4 条已经从结构上排除了这件事。

---

## 3. 平台（plateau）与「小 shape」的定义

单点数字会被误读，所以每个 op ≥4 个 shape 档，并按下面的定义报两个值：

- **平台值** = 该 op 所有档中**最高**的利用率；
- **平台起点** = 利用率首次进入「最高值的 95% 以内」的**最小**那一档；
- **小 shape 值** = 该 op **最小**那一档的利用率。

RESULT 的主表必须**同时**出现平台值和小 shape 值两列，
结论句只允许用平台值，且必须紧跟一句小 shape 值。

### 3.1 把「小 shape 低」归因到提交开销，而不是断言它

测一个**提交地板** `t_floor`：对一个 1 元素的 op 做同样的
「调用 + `mx.eval`」计时，≥99 次取中位。它度量的是
（主机提交 + 入队 + 完成同步 + 极小 kernel）的每次固定成本。

然后对每个 cell 额外报一个**扣地板利用率**
`util_floor_sub = 工作量 / (t_measured - t_floor)` 对天花板的比。

- 若某个小 shape 档的 `util_floor_sub` 回到平台附近 → **证明**它是提交开销主导，
  不是内核差；
- 若扣掉地板仍然低 → 是内核本身的事，必须给机制。

`t_floor` 在不同 trivial 形状上各测一次，**证明它与形状无关**才允许用来相减。
`util_floor_sub` 是**上界**（地板里也含一点真实 kernel 时间），
RESULT 必须这样标注，不得当成「真实内核利用率」。

---

## 4. FLOP / bytes 口径（逐 op 写死，测量前）

bytes 一律按**理想流量**（每个输入读一次、每个输出写一次）计。
真实 kernel 若多读一遍（例如两趟 norm），真实流量更大、
**真实利用率只会比本报告更高** —— 即本报告的带宽利用率是**下界**。这一条写进 RESULT。

| op | FLOP | bytes（理想） |
|---|---|---|
| `matmul` M×K×N | `2·M·K·N` | `(M·K + K·N + M·N)·esize` |
| `quantized_matmul` q_b g_g | `2·M·K·N` | `M·K·esize + K·N·b/8 + 2·(K·N/g)·esize + M·N·esize` |
| `sdpa` prefill | `4·B·H·Tq·Tkv·D`（QK^T + PV） | `(B·H·Tq·D + 2·B·Hkv·Tkv·D + B·H·Tq·D)·esize` |
| `sdpa` decode (q_len=1) | 同上，Tq=1 | 同上（K/V 读主导） |
| `rms_norm` / `layer_norm` (T,D) | — | `(2·T·D + D)·esize` |
| `rope` | — | `2·T·H·D·esize` |
| `softmax` (…,N) | — | `2·size·esize` |
| elementwise 一元 (silu/gelu/neg) | — | `2·size·esize` |
| elementwise 二元 (add/mul) | — | `3·size·esize` |
| `take` (embedding gather) | — | `2·L·D·esize`（读选中行 + 写出） |
| `cross_entropy` (L,V) | — | `(L·V + L)·esize` |
| `conv1d` 因果深度可分离 k=4 | `2·T·C·k` | `(T·C + C·k + T·C)·esize` |
| `transpose` / `astype` | — | `(in + out) bytes` |

**量化 GEMM 的 dequant 占比**：按 issue 要求单列一行，
用 `mx.dequantize(w) 然后 matmul` 的两段式与融合 `quantized_matmul` 对比，
给出融合相对两段式的时间比；**这不是利用率，是分解**，单独成表。

---

## 5. 生产 shape 及其出处（不自己编）

每个 shape 标注目标与阶段。非生产的「很小」档只用于画曲线，**明确标为 synthetic-small**。

| 来源目标 | 芯片 / MLX pin | 取到的 shape | 出处 |
|---|---|---|---|
| `qwen-image21-…-t2i-dual-v1` | M4 / 0.32.3 | GEMM `(K,N)=(4096,4096)`、`(12288,4096)`；affine **q4 g64**；`T∈64..4096 step 64` | `engine.py:491,529,474,512` |
| | | SDPA `B=1,H=32,D=128`，`Tq/Tkv = 1024/1079`、`2304/2359`、`55/55(causal)` | `experiments/qwen-image21-sdpa-20261106/probe_sdpa.py:48-51` |
| | | LayerNorm 行宽 **4096** | `engine.py:340,351` |
| `minicpm5-2b-m4-bf16-agent-v1` | M4 / 0.31.2 | `hidden 2048 / 42 层 / 16 q / 2 kv → head_dim 128 / vocab 130560` | `enginetailor/models/minicpm/contract.py:34-36` |
| | | 量化 **q8 g64**，GEMV 恒 `M=1`，`K=2048` | `candidate.py:64-65,107-109` |
| `minicpm-ocr-jev-m1pro-bf16-v1` | **M1 Pro** / 0.32.4 | 文本 `hidden 2048 / 24 层`；`8 q / 2 kv / head_dim 256`；GDN `(Hk,Hv,Dk,Dv)=(16,16,128,128)`；`T 266..2786` | `enginetailor/models/jev/contract.py:77-78`、`runs/jev-profile-r3/RESULT.md:211,215-221` |
| `clef-flash9b-4bit-m4-text-b1-4k-v1` | M4 / 0.32.3 | `hidden 4096 / inter 12288 / head_dim 256 / 16 q / 4 kv / 32 层(8 full + 24 GDN) / vocab 248320`；**q4 g64** | 快照 `config.json`（`contract.py:10-12`、`snapshot_contract.py` 钉 blob） |
| | | GDN `linear_key_head_dim 128 / key heads 16 / value heads 32 / conv k=4` | 同上 |
| | | 注册 8 例 `T = 367/400/405/434/448/853/1873/3514` | `runs/clef-attention-direction-20261112/RESULT.md:66` |

**jev 的边界**：它的目标主机是 M1 Pro，本轮在 **M4** 上测它的 shape。
所以 jev 行给出的是「**这些形状在 M4 上的利用率**」，**不是 jev lane 的利用率**。
RESULT 必须这样标注。

---

## 6. 预登记的判定线（测量前写下，含依据）

对**平台利用率**（§3 定义）：

| 线 | 判定 |
|---|---|
| **≥ 60%** | **「MLX 在该 op 上已接近本机可实测极限」** |
| 40 – 60% | MARGINAL —— 必须给机制，不得直接算作「好」 |
| **< 40%** | **明显低于线** —— 必须逐条给机制解释 |

**60% 这条线的依据**（三条仓内已合并的实测，全部是 M4 或同族）：

1. `#237` / `runs/qwen-image21-round24-gemm-20261108/RESULT.md:24-25`：
   生产融合 GEMM 达 MLX matmul 的 **95–103%**；MLX qmm 三族达 BF16 GEMM 天花板的 **89–92%**。
2. `runs/qwen-image21-round8-sdpa-m4-20261106`（经
   `recipes/attention-effective-tflops-prices-the-kernel-route` 固化）：
   stock SDPA 达实测可达 BF16 GEMM 峰的 **87.1% / 90.0%**。
3. `runs/clef-gdn-inspection-20261112/RESULT.md:113-114`：
   GDN 投影实测 **3.419–3.573 TFLOP/s**，即同机峰的 **~90%**。

这三条说明：**计算类 op 在本机的实际水平线在 85–95%**，
所以把「好」定在 **60%** 是一条**明显宽松**的线 —— 它存在的意义不是给计算 op 发奖，
而是**让带宽类 op 有一条公平的线**（流式 R+W kernel 很难超过 copy 天花板的 ~80%，
且本轮用的是理想流量口径，会系统性低估）。
**宽松的线使「推翻」更有力**：若某个 op 连 60% 都到不了，那是真的低。

### 6.1 结论句的形式（二选一，测量前固定措辞）

- **「N 个 op 类在平台的利用率是 X–Y%（占本机可实测峰），因此 MLX 在这些算子上已接近本机极限」**
- **「有 M 个 op 类明显低于 60% 线，机制是 ……」**

两句可以同时出现（部分 op 好、部分不好），但**不允许只报其中一半**。

---

## 7. 设备纪律

- **锁**：`orchestrate.lock_run --lock /tmp/enginetailor-metal.lock
  --lock ~/.cache/enginetailor/metal-measure.lock`，默认 sorted+blocking 排队。
  （起始时刻两把锁都被 PID 33321 持有 → 本轮会排队，等待时间**不计入** 40 分钟设备预算，
  但会记录在 META。）
- **swapouts**：每个 op 段前后各采一次 `vm_stat` 的 `Swapouts`，写进 JSON。
  **若任一段内 swapouts 增量 > 2000 页，该段作废并在 RESULT 标 VOID**，不得当作有效测量。
- **thermal**：每段记 `notifyutil -g com.apple.system.thermalpressurelevel`；
  非 0 的段标注。
- **设备时间 ≤ 40 分钟**：脚本带硬性 wall-clock 守卫，到点停止并落盘已完成的部分。
  按重要性排序执行：天花板 → 提交地板 → 计算类 op → 带宽类 op → 分解表。
  超时就分批，并在 RESULT 报进度（**不补写未测的格子**）。
- **零模型加载、零落盘张量**：全部随机张量，产物只有 1 份 JSON + 1 份 md。
- **不改** runtime / gate / 判据；本轮不产生任何内核实现。

## 8. 已知的、测量前就承认的局限

1. 只测 **0.32.3**；0.31.2 / 0.32.4 的目标结论不适用。
2. **jev 的 shape 在 M4 上测**，不是它的目标主机。
3. bytes 用**理想流量**，所以带宽利用率是**下界**。
4. `util_floor_sub` 是**上界**（地板含少量真实 kernel 时间）。
5. **MPP 未复测**，仓内历史值只作引用。
6. 本机 swap 已用 4.66/6.0 GiB，大缓冲档可能受影响 —— 由 swapouts 守卫兜底。
7. 这是**内核效率**普查，不是 e2e 收益：任何 op 的利用率都**不能**直接换算成端到端空间。

---

## 附录 A — 测量前的一处规则修订（2026-11-17，第一次测量之前）

PLAN §0 规定规则改动必须写明而不得悄悄改。本附录记录一处：**改的是分母的取法，
改的时间在任何测量发生之前**（队列里的作业被主动终止、`census.json` 尚不存在、
`run.log` 为空字节）。

### A.1 被修订的内容

§1.1 原文把 `C_compute` 定为「BF16 matmul 4096³ 与 8192³ 两个形状中较高的那个」，
并给出先验核对区间 **3.335–3.497 TFLOP/s**（三条引用）。两处都不对：

1. **先验区间引漏了本机已记录的最高值。** 复核时在
   `runs/qwen-image21-round8-sdpa-m4-20261106/RESULT.md:218-226` 找到同机同 MLX
   的 BF16 GEMM 峰表：4096³ 两次 run 是 **3.6070 / 3.6003**，
   2304×4096×4096 是 3.5999 / **3.6099**，该轮取**三个形状的最好值**作分母，
   两 run 均值 3.6085。另外 `runs/qwen-image21-timeline-m4-512-20261105/RESULT.md:181`
   记的是 **3.2949664**。所以本机历史区间实际是 **3.295 – 3.610**，
   而且**同一个 4096³ 形状跨轮次就差 9.5%**（3.295 vs 3.607）。
   一条 3.335–3.497 的窄区间是错的，单一历史值也不足以当守卫。

2. **只测立方形状会把分母压低。** 本机记录的最高值出自
   **2304×4096×4096**，不是立方形状。只测 4096³/8192³ 会让 `C_compute` 偏低约 4%，
   而分母偏低会让**下面每一个利用率都偏高** —— 这与 #488「分母必须诚实」直接冲突。

### A.2 修订后的规则

- `C_compute` = **{4096³, 2304×4096×4096, 1024×4096×4096, 8192³}** 四个形状中
  实测最高的 TFLOP/s。前三个形状与 round 8 §6.1 的集合一致，取「最好值」的规则
  也与 round 8 一致。
- 先验核对区间改为 **3.295 – 3.610 TFLOP/s**，六条引用全部写进 JSON 的
  `ceilings.prior_band_this_machine_tflops`。落在该整体区间之外才算机器状态异常、
  必须在 RESULT 追因。

### A.3 为什么这是修订而不是放宽

这条修订**抬高分母、压低所有利用率**，即让本轮的结论更难达到 §6 的 60% 线，
不是让它更容易。代价是多测两个形状，约 0.3 秒设备时间。

附带的好处是可比性：round 8 已合并的「stock SDPA 达实测可达峰的 **87.1% / 90.0%**」
正是用这个取法算出来的。本轮若换一种取法，数字就无法与那条已入档的结论并列。

先验区间从 3.335–3.497 放宽到 3.295–3.610 确实是放宽，但放宽的理由是**原区间
与仓内记录不符**，不是因为测量结果不好看 —— 本附录写定时测量尚未发生。
