# run: dlite-ane-share-p1-20261113

- branch:      task/dlite-prefill-p0-20261112
- base:        fd19a00a（P0 收档后的 HEAD；P0 的 META/RESULT 自此只读）
- worktree:    /Users/haiyan-mini/src/EngineTailor/dlite-prefill-p0-20261112
- host:        Apple M4 (10 cores), 16 GiB unified memory
- target:      qwen35-4b-dlite-m4-bf16-v1 (Qwen3.5-4B + DLite)
- issue:       #324/#325 的 dlite campaign；P0 的 ④ FAIL 后 owner 选了「修正判据后续做」
- device_runs: **0 at the time of this commit.** 本文件在本轮任何设备运行之前落盘并提交；
               阈值此后不改。测量写入同目录 RESULT.md，不回头改本文件。

这是**第二份预注册，不是对第一份的修订**。
`runs/dlite-prefill-p0-20261112/META.md` 与其 `RESULT.md` **一字不动、继续有效**：
它的 ④ 判了 STOP，那个 STOP 不被本文件撤销。本文件问的是**另一个问题**。

---

## 0. 为什么会有这份文件

P0 实测（`runs/dlite-prefill-p0-20261112/RESULT.md`）：

| 判据 | 结果 |
|---|---|
| ① prefill 占加权 suite ≥25% | **PASS** —— 10/10 例实测 **62.06%**（256 预算归一化 42.42%） |
| ② 8K 非 MLP GPU 窗口 ≥1.0 s | **PASS** —— 12.707 s |
| ③ 口径自洽 ≤15% | **PASS** —— +8.1% |
| ④ 最大连续可隐藏窗口 ≥0.76 s | **FAIL —— 0.000 s → STOP** |

④ 是结构性的：`mlx_lm/models/qwen3_5.py` 的 `DecoderLayer.__call__` 里
`out = h + mlp(ln2(h))`，第 i 层 MLP 吃**同层** mixer 的输出，第 i+1 层吃第 i 层的
`out`。**对「第 i 层 MLP 的 ANE 调用」而言，既不在它上游、也不在它下游的非 MLP GPU 段，
数量为零。** 这否掉的是 **#325 为 ② 写下的机制**（「非 MLP 窗口可以藏住 ANE 腿」），
不是「dlite 的 ANE 份额没有空间」。

P0 §B.7 已指出正确的重叠伙伴是**同层 GPU 自留的那部分 MLP 列**，并把改判据明确留给
owner。**owner 选了选项 2。** 本文件就是那份新预注册。

---

## 1. 先回答：GPU 自留 MLP 这条路径成立吗

**成立，但不是在当前调用图里成立。这个区别决定了本轮能测什么、不能测什么。**

### 1.1 当前调用图里它不存在

```python
# mlx_lm/models/qwen3_5.py, DecoderLayer.__call__
r   = linear_attn/self_attn(input_layernorm(x))
h   = x + r
out = h + mlp(post_attention_layernorm(h))
```

`mlp` 是**一次调用**，没有被切。所以「GPU 自留的 MLP 份额」在 stock 引擎里
**数量为零**——和 ④ 测到的非 MLP 窗口一样是零。

**如果本文件到此为止，结论就是 STOP。** 它没有到此为止，理由见 1.2。

### 1.2 切开之后它由构造产生，与 ④ 的零有本质区别

`MLP(x) = down(silu(gate(x)) * up(x))`，中间维 9216。按中间神经元下标 `[0:k)` / `[k:9216)`
切：`gate/up` 切**列**，`down` 切对应的**行**，两侧各得一个部分和，最后相加。

```
x ──┬── gate[:, 0:k]  · up[:, 0:k]  → silu·mul → down[0:k, :]  ──┐
    │                                                            ├─ (+) → mlp_out
    └── gate[:, k:]   · up[:, k:]   → silu·mul → down[k:, :]   ──┘
```

**两半只依赖同一个 `x`，彼此之间没有任何数据依赖。** 这是**构造上的独立**。
④ 测到的零是**数据依赖封死**的零——两者不是同一回事，所以 ④ 的 0.000 s
**不能**照搬到这条路径上。

### 1.3 代价：这是 P2 的源码改动，而且切本身要花钱

- 切开 MLP 要改 `enginetailor/` 的执行路径 → **P2，需要 §2 的两个 owner 前置**。
- 切开会**凭空多出**：一次 9216 维部分和相加、一次 MLX↔Core ML 拷贝、额外的 kernel 启动。
  **这笔钱必须单独定价**（§4 的 B 臂），不许记到 ANE 头上。
- **P1 可以在不改引擎的前提下把这条路径测掉**：在引擎外用真实激活搭同样的切分，
  三条臂对比。这就是本轮的全部内容。

**结论：不写 STOP 预注册。但新判据比旧的难，见 §3.1 的逐条对照。**

---

## 2. 前置：owner 待办，不在我的范围内

| # | 前置 | 现状 | 谁关 |
|---|---|---|---|
| 1 | `targets/qwen35-4b-dlite-m4-bf16-v1/README.md:63-64` 写着 `Out of scope: … and the ANE.` | **未关**。P1 要建 Core ML 程序、要把权重送上 ANE，已越过 P0 的「只读 GPU 剖面」 | **owner**：一次 scope amendment（只扩 ANE share，不动 gate / bench / workload / oracle） |
| 2 | `CAMPAIGNS.md` 的 cell 表里没有 dlite 的行 | **未关**。按 EXPERIMENT §5c A4，没有 OPEN cell 不得 dispatch source 任务 | **owner**：补 cell 行或 `campaign init`（target 仍用 `qwen35-4b-dlite-m4-bf16-v1`） |

**在两条都确认关闭之前，本轮一次设备运行都不发起**，本文件保持 `device_runs: 0`。
确认方式：**仓内可见的 README 修订 + CAMPAIGNS 行**，不接受口头转述。
这两条**不计入本轮判据**，它们是闸门不是指标。

---

## 3. 判据

### 3.1 这不是放宽判据 —— 逐条对照

| | 旧（P0，继续有效） | 新（本文件） | 关系 |
|---|---|---|---|
| ② | 8K **非 MLP** GPU 窗口 ≥1.0 s | ②′ 同层 **GPU 自留 MLP 列**足以盖住 ANE 腿，且 handoff+merge 不吃掉收益 | **换了重叠伙伴**。旧 ② 已 PASS，作废**不是**因为它难，是因为它的机制被 ④ 证伪 |
| ④ | 最大连续**非 MLP** 可隐藏窗口 ≥0.76 s | ④′ 三臂实测并行；且必须打赢**同序 GPU-only 臂**，不是打赢 stock | **更难**。旧 ④ 读源码就能判；④′ 要三条臂、轮转臂序、尾部等待实测 |
| — | 无 | ⑤ 驻留 footprint（L50：这才是真正的拦路虎） | **新增，只加不减** |

**旧 ④ 的 STOP 不因本文件消失。** 它停掉的那条机制论证永久作废：本轮**不得**再用
「非 MLP 窗口有 12.707 s」为任何结论背书。

### 3.2 判据 A：#325 §3.8 的 P1 四条，一字不改、不放宽

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| R1 | ANE 速率（dlite 自己的 gate/up/down 程序形状） | **≥ 4.5 TMAC/s** | **STOP** |
| R2 | `isfinite` 且与 FP32 oracle 的 `corr` | **≥ 0.99** | **STOP** |
| R3 | 25% 程序 + 模型 peak | **≤ 15 GiB** | **STOP** |
| R4 | 预测 prefill 增益 | **≥ 10%** | **STOP** |

R4 的「预测」**必须由本轮 ④′ 的实测复合单元给出**，不得用 §6 的纸面算术充数。

### 3.3 判据 B：②′ 重叠伙伴存在、连续、且够大

杠杆要赚钱，两个条件必须同时成立。由 `max(ANE, GPU_ret) + merge < GPU_full` 推出，
不是拍的（`GPU_ret = (1−f)·GPU_full`，f = ANE 份额）：

- (a) `ANE_leg ≤ (1−f) · GPU_full` —— ANE 被完全盖住；
- (b) `handoff + merge < f · GPU_full` —— 调度自己的开销不把收益吃光。

写死阈值（**绝对下限与相对余量同时要满足**，留出余量）：

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| **②′a** | GPU 自留 MLP 段的**绝对**长度 | **≥ 60 ms / 层**，且**连续**（该段提交后到 `predict` 返回之间不含任何 `mx.eval` / `mx.synchronize`） | 该 (case, f) **STOP** |
| **②′b** | ANE 腿 | **≤ 0.80 × (1−f) × GPU_full_per_layer** | 该 f **STOP** |
| **②′c** | handoff + merge | **≤ 0.30 × f × GPU_full_per_layer**（理想收益至少活下来 70%） | 该 f **STOP** |

**60 ms 哪来的**：#325 纸面 ANE 腿在 f=0.25 是 23.8 ms/层，Clef 实测 ANE 每调用固定开销
2.70 ms（五点拟合 R² 0.9996）。`60 ≈ 2.3 × (23.8 + 2.70)`。即**自留段要能盖住 2.3 倍的
纸面 ANE 腿**才算数。

**②′a 会预先杀掉短例，这是故意的。** P0 实测每层 MLP：8K 427.7 ms、4K 199.2 ms
（f=0.25 自留 320.8 / 149.4 ms，均过；f=0.50 自留 213.9 / 99.6 ms，均过）。
但 6 个 short 例（78–407 token）的每层 MLP 远低于此，`documents-2048` 未测。
**P1 必须按例测出每层 MLP，低于 60 ms 的 (case, f) 在算加权收益时一律记 0**，
不许用长例的比例去外推短例。这条让 §6 的纸面数**变小**，不是变大。

**口径锁死（防 Clef §10.1 重演）**：`GPU_full_per_layer`、`ANE_leg`、`merge`
**必须在同一基准上测**——P1 探针自己的串行臂。**不得**拿 P0 的 S 基准数
（8K 427.7 ms / 4K 199.2 ms）当分母去配 P1 的分子；那两个数在本文件里只作 §6 的纸面
预判，不进判定。

### 3.4 判据 B：④′ 并行是实测的，不是构造出来的

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| **④′a** | 尾部 `mx.eval` 等待 ÷ `predict` 时长 | **≤ 10%** | **STOP**（没有真重叠，只是快一点的串行） |
| **④′b** | **C 对 B** 的复合单元 | **C ≤ 0.90 × B** | **STOP** |
| **④′c** | C 对 A | 一并报告 | **只报告，不作判据** |

**④′b 判的是 C 对 B，不是 C 对 A。** L50 的原话：不拿同序 GPU-only 臂定价，调度自己的
开销就被悄悄记到 ANE 头上（那一轮 34%/32% 的表头 like-for-like 实际只值 36%/33%，
方向相反也一样可能）。**C 打赢 A 但打不赢 B，判 STOP。**

### 3.5 判据 B：⑤ 驻留 footprint（本轮新增；L50 说这才是拦路虎）

L50 实测：M4 上 MiniCPM5 的每层 ANE MLP 要**每层一个编译程序**，42 个 = 2.95 GiB，
压垮了 16 GiB 机器的 12 GiB 进程上限。dlite 32 层同构，同一风险。

| # | 判据 | 阈值 | 不满足 |
|---|---|---|---|
| **⑤a** | **实测**单程序编译字节 + wired（f=0.25 与 f=0.50 各一次） | 记录，无阈值 | — |
| **⑤b** | `32 × 实测 wired` | f=0.25 **≤ 3.0 GiB**；f=0.50 **≤ 4.2 GiB** | 该 f **STOP** |
| **⑤c** | 单进程共驻（模型 + 32 程序）实测峰 | **≤ 12 GiB** | **STOP** |

⑤c 若在本机做不了（要真的同时驻留 32 个程序），**写「本机测不了」并把它作为 P2a 的
入口判据**，不得用 ⑤b 的算术台账代替——`runs/minicpm5-wf-probe-3` 的教训是两套台账
不能相加。**⑤b 是上界，不是实测共驻。**

**本轮只测 FP16。** L5：per-block int8/int4 会掉下 ANE；L4：只有 FP16 过了精度预算。
int8 不在本轮。

---

## 4. 怎么测（阈值与测法同时落盘，不事后补）

### 4.1 激活素材（real-question 协议，与 P0 同源）

`targets/qwen35-4b-dlite-m4-bf16-v1/workload.json` 的 26 例冻结用例，
`prompt_token_ids` + `prompt_ids_sha256` 钉死。
**P1 的激活一律取自真实用例的真实前向**，不使用随机张量、不使用重复文本
（`ane_probe.py --tokens N` 的合成路径**本轮不用**：L3 说 ANE FP16 乘积在小输入尺度下
会下溢，合成尺度会把 R2 判错）。

取样点**在测量前写死于此**：`agent-4096`、`agent-8192`、`documents-2048`、
`documents-8192` 四例的真实 prefill，在第 **0 / 15 / 31** 层 `post_attention_layernorm`
之后截取 `x`，落盘为固定输入文件，三条臂共用同一份。

### 4.2 三条臂（L49/L50 协议）

同一组真实激活，**轮转臂序**，每臂 **≥6 轮**，一臂一个新进程：

| 臂 | 内容 | 给出 |
|---|---|---|
| **A** | GPU 整层 MLP，单次 `mx.eval` | 生产形态基线 `GPU_full` |
| **B** | **同序 GPU-only**：同样切成 `[0:k)` / `[k:9216)` 两半、同样的 eval 结构、同样的部分和相加，但**两半都在 GPU** | **给切分本身定价**；④′b 的分母 |
| **C** | ANE `[0:k)` + GPU `[k:9216)`：`mx.async_eval(gpu_half)` → 阻塞 `predict(ane_half)` → 尾部 `mx.eval(gpu_half)` 并单独计时 | ④′a 的尾部等待、④′b 的分子 |

**提交顺序是判据的一部分**：GPU 腿必须用 `mx.async_eval` 提交在阻塞 `predict`
**之前**；任何一臂里先 `mx.eval` 再 `predict`，按构造就是串行和（L49 的
`minicpm5-wf-probe-1` 就是这么把 M4 误判成 NO-GO 的），**该臂作废**。

### 4.3 每条判据对应的量

| 判据 | 怎么算 |
|---|---|
| ②′a | A 臂的 `GPU_full_per_layer`（中位数，6 轮）× (1−f)；连续性 = C 臂 GPU 腿提交到 `predict` 返回之间的同步调用计数，必须为 **0** |
| ②′b | `ANE_leg` = C 臂 Core ML 内部时间 `last_predict_duration_in_nano_seconds`（**不是** Python 墙钟） |
| ②′c | `handoff + merge` = C 臂 Python 墙钟 − Core ML 内部时间 − 尾部 `mx.eval` 等待；即拷贝 + 部分和相加 + 调用开销 |
| ④′a | 尾部 `mx.eval` 墙钟 ÷ Core ML 内部时间 |
| ④′b | `median(C) ÷ median(B)`，同轮配对 |
| R1 | `2 × k × 2560 × 3` MAC ÷ Core ML 内部时间 |
| R2 | 与**部署权重本身**的 FP32 oracle 比 `isfinite` + `corr`；输入用 4.1 的真实激活 |
| ⑤a | 编译包字节数（`du -b`）+ `footprint_vm_region` / K 预算实测 |

### 4.4 placement 必检

每次计时前验 `all_on_neural_engine == true`；除 `const` / `constexpr_*` 外，
**任何一个 op 不在 ANE 上，该次计时就不是 ANE 数，整窗作废**，并记在 RESULT 的
VOID 账本里。

### 4.5 账本与护栏

- 双 Metal 锁（`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`），
  经 `orchestrate/lock_run.py` 跨 exec 持有；
- 每个 run 用**新的 `--out`** 目录；一个窗口一个新进程；
- **warmup**：照搬注册 bench 的做法（`bench.py:71-72`，`generate(最短 timing 例, 32, EOS)`）。
  P0 §B.11 吃过漏 warmup 的亏（短例 prefill 虚高 62%），**不重犯，也不自己发明一个**；
- swapout 账本：计时窗口内 swapout 增长 ≠ 0 → 该窗口 **VOID，整窗丢弃**，不进任何表；
- 峰值 guard **12 GB**（P1 档，沿用 #325 §3.8）；swap > 8 GB 或磁盘 < 8 GiB **立即停**；
- 收据 / 编译包 / 缓存不进 Git（`.gitignore:24` 只放行 `RESULT.md` 与 `META.md`）；
- 不用私有 API（`_ANEInMemoryModel` / `_ANEClient`），它们只是研究天花板；
- **不改源码、不改 suite、不改 bench、不改判据、不改 oracle**；P1 全程不碰 `enginetailor/`；
- **判据不放宽。** 测不了就写「本机测不了」，不写「测了不好」。

---

## 5. P2 的准入规则（现在写死，防事后挑口径）

进 P2 后，收益**只能**按 Clef 的恒等式判
（`runs/clef-decompose-20261112/RESULT.md` §10.3）：

```
P = S − overlap          ΔP = ΔS − Δoverlap
```

- **禁止**用「MLP 时间 × 份额」当收益主张。P0 已量到 8K `overlap = 6.041 s (22.9% of S)`；
  把 S 基准的 MLP 节省直接记成墙钟节省，正是 Clef R6 被实测否掉 **4.3 倍**的那个错。
- 验收仍是注册 gate + 注册 bench 的 ABBA，**判据沿用 #325 §3.8 的 P2a/P2b 原文**：
  P2a `GATE PASS` + 无 case 回退 >3% + 5 个 paired block 稳定正增益 → **ENABLE**；
  加权 ≥5% → **WIN**。**不改 suite、不改 bench、不改 oracle、不改 timing 权重。**

---

## 6. 纸面预判（测之前写死，逐条对账）

### 6.1 份额天花板（用 P0 的**实测** suite 重算，替掉 #325 的纸面 28–31%）

P0 实测：加权 request **11.752 s** / 加权 prefill **7.294 s**（bench 的 EOS 口径）；
256 预算归一化后加权 request 17.192 s。8K 实测 `MLP_S/S = 51.9%`、`S/P = 1.297`。

| 份额 f | prefill | 加权 request（bench EOS 口径） | 加权 request（256 预算口径） |
|---|---|---|---|
| 0.25 中位 | −13.0% | **−8.05%** | **−5.50%** |
| 0.25 上界（`ΔP ≤ ΔS`） | −16.8% | −10.44% | −7.14% |
| 0.50 中位 | −25.9% | **−16.10%** | **−11.01%** |
| 0.50 上界 | −33.7% | −20.89% | −14.28% |

- 「中位」把 MLP 的**生产**占比当作等于它的**串行**占比（51.9%）。这**既不是上界也不是
  下界**——MLP 若比平均更能重叠，生产占比更低、收益更小；反之更大。P0 明确拒绝把
  6.041 s 的 overlap 归因到具体段，这里也不归因。**真上界**只有 `ΔP ≤ ΔS` 那一行。
- **比 #325 的 −2.5…−2.9%（25% 档）高 2–3 倍**，因为 #325 用的 prefill 占比 28–31%
  是纸面低估，实测 62.06%。**但这是纸面数；R4 要的是 ④′ 的实测复合单元。**
- **三个减项上表都还没扣**：②′a 对短例记 0、②′c 的 merge 成本、④′b 的 B 臂定价。
  **实测必然低于上表。**
- **非均匀，必须同时说**：short 组（权重 0.500）自己 prefill 只占 20.2%，f=0.25 中位
  收益只有该组 request 的 **2.62%**；long 组 67.1% / **8.71%**。
  **这是一个只对 suite 一半权重有效的杠杆。**

### 6.2 腿平衡（P0 的 S 基准，仅供对照，不进判定）

| 8K | f=0.25 | f=0.50 |
|---|---:|---:|
| `GPU_full`/层（S 基准） | 427.7 ms | 427.7 ms |
| GPU 自留/层 | **320.8 ms** | **213.9 ms** |
| ②′a 绝对下限 60 ms | 过 | 过 |
| ②′b 的 ANE 预算（0.80×） | 256.6 ms | 171.1 ms |
| ANE 腿/层（#325 纸面曲线） | 23.8 ms | 54.1 ms |
| 余量 | **10.8×** | **3.2×** |
| ②′c 的 merge 预算（0.30×） | 32.1 ms | 64.2 ms |

4K 对应：`GPU_full` 199.2 ms，自留 149.4 / 99.6 ms，两档都过 60 ms 线。

Clef 实测 ANE 每调用固定开销 **2.70 ms**；32 层 = 86.4 ms，对 20.352 s 的 8K prefill 墙
是 **0.42%**。**腿平衡在纸面上非常宽** —— 与 Clef 相反（Clef 是候选把 ANE 推过 GPU 才
出现 exposed tail，这里推不过去）。**所以本轮真正的闸门预期在 R1（程序形状不同，速率
必须重测）、②′c（merge 成本 P0 完全没有数据约束）与 ⑤（驻留）。**

### 6.3 驻留（K 预算法 `wired ≈ 0.994×MB + 44.7 MB`，`runs/minicpm5-wf-aney-kbudget-20261110`）

| f | 参数/层 | FP16/程序 | wired/程序 | ×32 | 其中固定开销占比 |
|---|---:|---:|---:|---:|---:|
| 0.25 | 17.7 M | 35.4 MB | 79.9 MB | **2.50 GiB** | **56%** |
| 0.50 | 35.4 M | 70.8 MB | 115.1 MB | **3.60 GiB** | 39% |

复算与 #325 的 2.50 / 3.60 GiB 逐位吻合。**44.7 MB/程序的固定开销在 f=0.25 时占一多半**
—— 小份额并不按比例省驻留，这正是 ⑤b 给 f=0.25 设 3.0 GiB 而不是按比例设 1.25 GiB 的
原因。**该公式来自 MiniCPM5，不是 dlite 的实测，⑤a 必须重测。**

## 7. 事前预测（#322 的做法：先写，后对）

1. **②′a、②′b 在 4K/8K 两档都过**（余量 10.8× / 3.2×），**在 short 组全部不过**
   （按设计，记 0）。
2. **④′a 过**：L49/L50 已在 M4 上证实 `async_eval` + `predict` 是真重叠
   （83 次 predict 累计只多等 2.85 / 1.96 ms）。
3. **最可能的 STOP 点是 R1**：6.13 TMAC/s 那条曲线来自 Clef / qwen-image 的 Core ML
   **conv** 程序，dlite 的 gate/up/down 形状（2560→9216→2560）不同；若落到 4.5 以下，
   f=0.50 先死。
4. **第二可能是 ②′c / ④′b**：merge 是一次 9216 维部分和相加 + 一次 MLX↔Core ML 拷贝，
   **P0 没有任何数据约束它**；纸面预算 32.1 ms/层（f=0.25）看着宽，但拷贝不在纸面曲线里。
5. **⑤c 我预计在本机做不了**，会写成「本机测不了」并推给 P2a。
6. 整线最可能的终局：**f=0.25 走到 ENABLE 档，f=0.50 卡在 R1 或驻留。**

预测写在此处，**测完逐条对账，对错都记**。

## 8. 本轮不主张

- 不主张 dlite 会拿到任何收益；§6 全是纸面，且中位那一行**不是上界**。
- 不主张 P0 的 ④ 判错了。④ 在它自己的问题上判对了，那条机制永久作废。
- 不主张「GPU 自留 MLP」在**当前**调用图里存在——它不存在（§1.1），要靠 P2 的切分产生。
- 不主张 §2 的两个前置已关闭；两条都由 owner 关，**仓内可见为准**。
- 不主张 cell 状态变化，不跑 gate，不跑 A/B，不做语义评审。

---

## 9. 修订记录 — 2026-11-13（范围授权，非阈值修改）

**§2 的原文不动。** 本段是追加的 amendment，不是对上文任何一句的改写。

### 9.1 核验：两个前置确实没进仓

2026-11-13，按 §2 写死的「仓内可见为准」逐项查：

| ref | `README.md:63-64` 的 ANE scope amendment | `CAMPAIGNS.md` 的 dlite cell 行 |
|---|---|---|
| `origin/main` (`d12c6d96`) | **无**，`Out of scope: … and the ANE.` 原文仍在 | **无**，全文 0 处 "dlite" |
| 本地 `main` (`5353a28b`) | 无 | 无 |
| 本 worktree | 无 | 无 |
| 其余 ~120 个本地分支 | — | **全部 0 处** |

主 checkout `/Users/haiyan-mini/src/EngineTailor` 的 `git status` 也没有相关未提交改动。
**→ 两个前置均未关闭。** Lead 独立核验 `origin/main` 得到同一结论，判断为
owner 本地改动未推送。

### 9.2 授权内容

**授权人**：Lead（代 owner）。**日期**：2026-11-13。

| | 状态 |
|---|---|
| **A 臂**（GPU 整层 MLP） | **授权放行** |
| **B 臂**（同序 GPU-only 切分，两半都在 GPU） | **授权放行** |
| **C 臂**（ANE `[0:k)` + GPU `[k:)`） | **仍被挡住**，等两个前置进仓 |

**授权的是 §2 那一句「两条都确认关闭之前，本轮一次设备运行都不发起」，
仅对 A/B 两臂放宽。**

### 9.3 为什么 A/B 不碰 `Out of scope: the ANE`

`targets/qwen35-4b-dlite-m4-bf16-v1/README.md:61-64` 的 Scope 条款约束的是
**候选引擎可以使用的硬件**，不是只读剖面可以测量的对象。A/B 两臂：

- **不加载 Core ML**，不 `import coremltools`，不构造任何 ANE 程序；
- **不改一行 `enginetailor/` 源码**——切分在探针进程内用权重切片搭出来，引擎本身不动；
- 跑的全是**现有 GPU 路径**上的算子，与 P0 同类。

这与 P0 §A.0 的 scope 复核是同一条推理，P0 据此判定只读剖面在界内。
**scope amendment 是 P2（源码改动 + ANE 程序）才需要的。**

### 9.4 这不是阈值修改

**R1–R4、②′a / ②′b / ②′c、④′a / ④′b / ④′c、⑤a / ⑤b / ⑤c —— 一个都不动。**
本段只改「什么时候可以开机」，不改「达到什么才算过」。

**A/B 两臂能结掉的**：

| 产出 | 对应判据 |
|---|---|
| `GPU_full_per_layer`（落在 P1 自己的基准上，补掉 §3.3 点名的口径缺口） | ②′a / ②′b / ②′c 的分母 |
| **②′a 的绝对部分**（≥60 ms，含短例按该线记 0） | ②′a |
| **切分本身的成本**（B 对 A） | ④′b 的分母 |

**A/B 两臂不能结掉的**，不得在本轮主张：②′b、②′c（都要 ANE 腿的实测）、
④′a（要真 `predict`）、④′b 的**判定**（要 C 臂）、R1、R2、⑤a/⑤b/⑤c。
②′a 的**连续性**部分在 B 臂里只是构造上成立，**实测要等 C 臂**。

`device_runs` 自本段起按臂记账：**A/B 有设备运行；C 臂 0。**
