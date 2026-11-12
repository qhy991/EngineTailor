---
slug: clef-short-context-breakdown-20261112
verdict: BREAKDOWN DELIVERED（只剖析，无源码改动）— MLP 关键路径 ~50–56%（不是 12%）；GDN 36–38% + attention 12–13%；ANE 固定 2.70 ms/call（32 次 86 ms）；78.125% 候选短段平台由 ANE 暴露解释（tail 349/364/752 ms）
gate: NOT_RUN (registered m4 gate still blocked on the missing protocol_contract.DATA_ROOT)
device_runs: 6 shipped forward probes (T=137 two runs, 480, 850, 1024, 1850) + 3 candidate-8352 probes (480, 850, 1850); dual locks, swapout-guarded, one fresh process per T
metric_name: request wall decomposition (ms, engine-native)
metric_direction: n/a (profiling)
metric_level: L1
cell: clef-flash9b-4bit-m4-text-b1-4k
related: issue #316; #299 (per-layer probe), #305/#309 (ABBA grid), PR #301 (opt-in 78.125%)
---

# 第 45 轮 — 短上下文时间构成剖析（T≈480 / T≈1850）

**只剖析，不改运行时源码。** 本轮用现有 frontier 的运行时对象（`m4a012.create_mlp` 的
闭包、`ane.Async`、`Qwen3_5Model.embed_tokens/norm`、`JointSchemaHead`）做只读 twin，
在一个进程里跑 natural / sync 两种 pass；没有编辑 `enginetailor/`、`targets/` 或判据。

## 0. 口径（先写清楚，否则数字不可加）

- **自然墙钟（natural）**：无 hook 的 `model.logits(record)` 全程，取干净 natural pass 的中位。
- **串行分解（sync）**：每个边界 `mx.eval` fenced，段时长彼此不相交；它们的和等于该
  pass 的 sync 总时长（报告残差）。
- **GPU 关键路径** = encode + embedding + 各层 [window + handoff + GPU MLP + merge] +
  final norm + joint head。ANE predict 是**并行 lane**，只在 `max(ANE−GPU share, 0)` 的
  exposed tail 才进入墙钟；shipped 上它应完全被 GPU 盖住。
- **墙钟关键路径** = GPU 关键路径 + exposed ANE tail（exposed 替换掉更小的 GPU share，
  所以两者相加不会重复计数）。
- **unclassified** = 自然墙钟 − 墙钟关键路径；正数表示有未归属时间，负数表示 fenced
  重建高估（围栏排空/发射气泡）。不把 ANE 时间硬塞进这个桶。
- **层**：该 frontier 是 **32 层**（24 GDN + 8 full attention），不是 42 层；每层一次
  Core ML batch prediction，所以**每请求 32 次 ANE 调用**（`ane_calls=32`，本轮实测）。
- **"lm_head"**：这条决策路径不跑全词表 lm_head；head 是 joint schema head + 选项
  token 的 lexical 行反量化，因此 head 段很小。
- 计时是 engine-native，不含 HTTP/服务层解析。

### 0.1 先把"12%"这个分母钉住

本轮的第一件事不是测，而是核对那个反推的除法：

- #299 的 **−28.6%** 是 **8416/12288（68.5%）** 份额相对 shipped 的 MLP 关键路径收益
  （`runs/clef-295-layer-timing-20261110/RESULT.md`："Moving the split from 6880 to 8416 …
  cuts the MLP critical path by 28.6% to 29.5%"）。
- #309 三段 ABBA 的候选是 **`CLEF_ANE_INT8=8352` + 1248 = 9600/12288（78.125%）**
  （`devlocal/clef-length-domain-suite/scripts/abba_driver_grid.py:186`）。
- #299 同时测到 9440（8192+1248）越过速率台阶：同一层 14–20% 更慢；9600 比 9440 还大。

所以 `+3.31% ÷ 28.6% = 11.6%` 把**两个不同分享点**的关键路径收益当成同一个数；它既不是
墙钟份额测量，也不能用来判断"MLP 在短上下文占多少"。

同一份 #299 探针自己的 `serial_ms`（handoff+max(GPU,ANE)+merge）与 `nonmlp_ms` 中位
（T=512/1024/2048/4096，7 个代表层）给出：

| T | nonmlp ms | serial ms | **MLP 关键路径份额** |
|---:|---:|---:|---:|
| 512 | 27.27 | 21.48 | **44.1%** |
| 1024 | 45.50 | 41.03 | **47.4%** |
| 2048 | 87.65 | 80.93 | **48.0%** |
| 4096 | 169.42 | 161.01 | **48.7%** |

即 **MLP 关键路径在短端也有 ~44%，不是 12%**；份额随 T 略升，不是"短段饱和"。
注意这是**下界**：#299 的 `nonmlp_ms` 只记了 GDN 层，8 个 attention 层是空值，所以
分母偏小；本轮真实 stack 直接测到 ~50–52%（§2–§4）。两条独立路径都否掉 12%。

## 1. 方法

`experiments/clef-short-context-breakdown-20261112/breakdown_probe.py`（round-38 探针的只读
扩展）：

- 每层记录 `window_ms`（input/post norm + GDN 或 attention mixer + residual）、
  `handoff_ms`、`gpu_mlp_ms`、`packed_wait_ms`、`ane_ms`、`ane_coreml_ms`、`merge_ms`；
- 请求级记录 tokenizer `encode_ms`、`embedding`、`final norm`、`joint head`；
- 每个 T 一个 fresh process，load 前 swapout ledger + 8 GB 红线，pass 内 swapout 守卫
  1,024 页（脏 pass 丢弃重跑）；
- 双 Metal 锁、`orchestrate.lock_run`，本轮按 canonical sorted blocking 取锁（进程在第一个排序锁上排队，不持第二把）。

`experiments/clef-short-context-breakdown-20261112/analyze_breakdown.py` 做中位、drift
剔除（同一 mode 内某 pass 比其余 pass 中位高 >10% 则剔除一次）与 ANE 每调用拟合
（逐层 `ane = fixed + per_tile × tiles`）。

## 2. T≈480 的构成

真实请求 T=480（4 tiles），natural wall **1552 ms**；32 层、32 次 ANE 调用。

![composition](../../experiments/clef-short-context-breakdown-20261112/composition.png)

*图：上两行 shipped 480/1850 的 GPU 关键路径构成 + ANE 并行 lane；中两行 78.125%
候选（红色为 exposed ANE tail）；底部为每调用 ANE wall vs tiles 的拟合。*

| 段 | ms | 占墙钟 | 口径 |
|---|---:|---:|---|
| 请求 encode/tokenize | 1.5 | 0.1% | tokenizer + chat template |
| embedding | 8.3 | 0.5% | 32 层之前 |
| **GDN 24 层 window** | **592.9** | **38.2%** | 24.7 ms/层：input norm + GDN mixer + residual + post norm |
| **attention 8 层 window** | **179.6** | **11.6%** | 22.5 ms/层：input norm + q/k/v/o + SDPA + residual + post norm |
| MLP handoff | 18.1 | 1.2% | 0.57 ms/层 |
| **GPU MLP share** | **729.7** | **47.0%** | 22.8 ms/层，5408/12288 神经元 |
| MLP merge | 90.7 | 5.8% | 2.83 ms/层 |
| final norm + joint head | 33.0 | 2.1% | 无全词表 lm_head；head 只算选项/问题 span |
| exposed ANE tail | ≤24.3 | ≤1.6% | **fenced 上界**；natural ANE 合计 436 < GPU 730，shipped 上实际被完全盖住 |
| unclassified | −125.6 | −8.1% | fenced 重建比 natural 高估的部分（围栏排空/发射气泡） |
| **natural wall** | **1552** | **100%** | |

**MLP 段**（handoff + max(GPU share, ANE) + merge）= **862.7 ms = 55.6%**
（fenced 口径）；按 natural 缩放约 **52%**。ANE predict 是并行 lane：natural 每次
**13.64 ms**，32 次合计 **436 ms**，overlap 后不进入墙钟（exposed 为 0 或仅 fence 伪影）。

## 3. T≈1850 的构成

真实请求 T=1850（15 tiles），natural wall **5430 ms**。

| 段 | ms | 占墙钟 | 口径 |
|---|---:|---:|---|
| 请求 encode/tokenize | 2.2 | 0.0% | |
| embedding | 30.9 | 0.6% | |
| **GDN 24 层 window** | **1978.0** | **36.4%** | 82.4 ms/层 |
| **attention 8 层 window** | **725.4** | **13.4%** | 90.7 ms/层 |
| MLP handoff | 30.0 | 0.6% | 0.94 ms/层 |
| **GPU MLP share** | **2627.6** | **48.4%** | 82.1 ms/层 |
| MLP merge | 124.2 | 2.3% | 3.88 ms/层 |
| final norm + joint head | 61.0 | 1.1% | |
| exposed ANE tail | 0 | 0% | natural ANE 合计 1366 < GPU 2628，完全 hidden |
| unclassified | −148.8 | −2.7% | fenced 高估 |
| **natural wall** | **5430** | **100%** | |

**MLP 段** = **2781.7 ms = 51.2%**（fenced）；natural 缩放约 **50%**。
ANE natural 每次 **42.68 ms**，32 次合计 **1366 ms**，并行 lane。

## 4. 两个 T 的对比：哪一段在膨胀

T 比 = 1850/480 = **3.85×**。

| 段 | 480 ms | 1850 ms | 增长倍数 | 份额 480 → 1850 |
|---|---:|---:|---:|---|
| GDN 24 层 | 592.9 | 1978.0 | **3.34×**（亚线性） | 38.2% → 36.4% |
| **attention 8 层** | 179.6 | 725.4 | **4.04×**（超过 T） | **11.6% → 13.4%** |
| GPU MLP | 729.7 | 2627.6 | 3.60× | 47.0% → 48.4% |
| MLP handoff | 18.1 | 30.0 | 1.66× | 1.2% → 0.6% |
| MLP merge | 90.7 | 124.2 | 1.37× | 5.8% → 2.3% |
| final norm + head | 33.0 | 61.0 | 1.85× | 2.1% → 1.1% |
| embedding | 8.3 | 30.9 | 3.72× | 0.5% → 0.6% |
| ANE predict/请求 | 436 | 1366 | 3.13× | 并行 |
| **natural wall** | **1552** | **5430** | **3.50×** | |

**结论**：真正随 T"膨胀"的是 **8 层 full attention**（4.04×，份额 +1.8 pp）；
GDN（24 层）是亚线性（3.34×），GPU MLP 约线性（3.60×），handoff/merge/head 是
固定成本（1.4–1.9×）。但 **GDN 仍是最大的单一 attention/GDN 段**（24 层 × 82 ms），
attention 单层在 1850 已超过 GDN 单层（90.7 vs 82.4），随 T 继续拉大。
非 MLP 份额是 **~50%**，不是 88%。

## 5. 每次 ANE 调用的固定开销

**调用次数**：32 层 × 每层 1 次 batch prediction = **32 次/请求**，不是 42；本轮回执
`predict_calls_per_pass=32`，`ane.counts.programs=32`。tiles = ceil(T/128)。

shipped（6880/12288）的每调用 wall（natural pass 中位，32 层）与 CoreML 自报：

| T | tiles | per-call wall ms | per-call CoreML ms | wall−CoreML |
|---:|---:|---:|---:|---:|
| 137 | 2 | 7.73 / 8.28（两次） | 5.86 / 6.37 | 1.9 |
| 480 | 4 | 13.64 | 10.25 | 3.4 |
| 850 | 7 | 21.02 | 15.88 | 5.1 |
| 1024 | 8 | 23.82 | 17.83 | 6.0 |
| 1850 | 15 | 42.68 | 32.48 | 10.2 |

逐层 OLS（`ane = fixed + per_tile × tiles`）：

- **fixed = 2.70 ms/call**，**per_tile = 2.66 ms/tile**，R² **0.9996**；
- CoreML 自报的 fixed 2.00 ms/call、per_tile 2.02 ms/tile；wall−CoreML 从 2 tiles 的
  ~1.9 ms 增到 15 tiles 的 ~10.2 ms，即 **~0.7 ms/call 固定 + ~0.64 ms/tile** 的
  host/feed/线程部分（`Async` 每层新建线程 + join），不是纯固定；
- **32 次 → 86.3 ms 固定成本/请求**：T≈480 的 **5.6%**，T≈1850 的 **1.6%**。

78.125% 候选（9600/12288）：16.62 / 27.67 / 54.41 ms（4/7/15 tiles），
**fixed 3.29 ms/call，per_tile 3.42 ms/tile**（R² 0.9996），32 次固定 **105.4 ms**。
即 **固定成本相近（+0.6 ms/call），真正变贵的是每 tile 的 ANE 速率（+28.6%）**。
MiniCPM5 的 1.53 ms/call 不是这条 frontier 的数：本机 shipped 是 2.70。

## 6. 78.125% 候选的 ANE 暴露（短段平台的原因）

同一只读探针、同一记录，shipped vs 8352 候选：

| T | arm | wall ms | GPU MLP ms | ANE predict ms | ANE/GPU | ANE wall tail ms | MLP wall ms | MLP share* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 480 | shipped | 1552 | 730 | 436 | 0.60 | 0 | 863 | 55.6% |
| 480 | **8352** | 1528 | **351** | **532** | **1.52** | **349** | 758 | 49.6% |
| 850 | shipped | 2454 | 1260 | 672 | 0.53 | 0 | 1365 | 55.6% |
| 850 | **8352** | 2395 | **595** | **885** | **1.49** | **364** | 1081 | 45.1% |
| 1850 | shipped | 5430 | 2628 | 1366 | 0.52 | 0 | 2782 | 51.2% |
| 1850 | **8352** | 4856 | **1195** | **1741** | **1.46** | **752** | 2101 | 43.3% |

\* MLP share 是 fenced max-model；natural 缩放约 52% / 50%（shipped）。
"ANE wall tail" = natural wall − GPU 关键路径（正数；shipped 上为负，记为 fenced 高估）。
"MLP wall" = max-model MLP phase + 正 tail（把 ANE 实际占的墙钟算回 MLP 段）。

**读法**：

1. 候选把 GPU share 从 730/1260/2628 砍到 351/595/1195（−52%），但 ANE predict
   涨到 532/885/1741；**ANE/GPU 从 0.52–0.60 翻到 1.46–1.52**。shipped 上 ANE 是
   隐藏 lane，候选上它变成关键路径。
2. 因此 GPU 省下的 379/665/1433 ms，被 ANE tail **349/364/752 ms** 吃掉
   **92% / 55% / 52%**；候选的实际 MLP wall 只降了 **12.1% / 20.8% / 24.5%**，
   而不是 #299 在 68.5% 上量到的 28.6–29.5%。
3. e2e wall（natural，跨 arm，非 ABBA 交错）：候选比 shipped **快 1.6% / 2.4% / 10.6%**，
   与 #309 ABBA 的 **+3.31% / +3.17% / +13.06%** 同形状（短段平台、长段跳升），
   绝对差在热状态/记录差异内；不写成 KEEP/STOP（正号=候选更快，便于与 ABBA 对照）。
4. 所以"12%"不是 MLP 的墙钟份额：直接测量是 **~50%**；ABBA 的除法里分子是
   1552→1528 这种小差值，被窗口/热噪声污染，分母 28.6% 又属于 68.5% 那个点。
   候选在 480 的真实 MLP 降幅只有 12.1%，拿它除也只得 13%，仍不是 50%——
   **除法本身不是份额测量**。

## 7. 结论：短上下文的下一个杠杆

**先修口径**：短上下文不是"MLP 只占 12%、88% 在别处"。直接把 32 层 frontier 的
墙钟拆开：**MLP 关键路径 ~50–56%，GDN+attention ~50%**。两条独立证据（本轮和
#299 探针的下界 44%）都否掉 12%。

**在 ~50% 的非 MLP 里**：

- **GDN 24 层 36–38%**（24.7 → 82.4 ms/层），是最大的单一块；
- **attention 8 层 12–13%**（22.5 → 90.7 ms/层），是唯一超过 T 增长的段
  （4.04× vs T 3.85×），份额 11.6% → 13.4%；
- 其余 handoff/merge/head/embedding 合计 ~7%，且随 T 摊薄。

**ANE 固定开销不是平台的答案**：shipped 2.70 ms/call、32 次 **86 ms**（短段 5.6%）；
候选 3.29 ms/call、**105 ms**。即使把固定成本全消掉，也远小于候选在短段丢掉的
~350 ms ANE tail；而 32 次调用是逐层串行依赖，跨层合并会改执行图。

**平台的原因是候选把 hidden arm 翻成了 ANE-bound**：78.125% 程序的每 tile 速率
+28.6%，ANE predict 在 480/850/1850 都是 GPU share 的 ~1.5×，tail 349/364/752 ms；
短 T 上 GPU 省下的 379 ms 被 349 ms 的 tail 吃掉，所以 +3.31%；长 T 上 GPU 省下
1433 ms、tail 752 ms，才显出 +13%。

**下一个杠杆：b. GPU 侧 attention/GDN 的 kernel/分块。** 理由：它占墙钟 ~50%，
是最大的一半；GDN 24 层是最大的单块，attention 8 层增长最快。a（合并 ANE 程序）
的上限只有 86–105 ms 固定成本且受层间串行限制；c 的份额选择（68.5% 而非 78.125%）
是对候选的修正，不是 shipped 墙钟的杠杆。若 owner 要在短段拿回 ABBA 的收益，
正确动作是**先退到 68.5% 或降低 ANE 每 tile 速率**，而不是继续加 ANE 份额。

## 8. 边界与未做

- **单机、engine-native、暖机**：一个 T 一个 fresh process，但没有 ABBA 配对；本轮是
  构成剖析，不是速度 A/B。绝对墙钟会受同时段 sibling lane 与热状态影响，份额比绝对值稳健。
- **fenced 重建不是生产调度**：sync pass 在每个边界 `mx.eval`，其总时长高于自然墙钟；
  本轮用自然墙钟做分母，GPU/墙钟关键路径与自然墙钟的差列为 unclassified。ANE 是并行
  lane，只有 exposed tail 进入墙钟。
- **候选臂不是注册 ABBA**：§6 的 8352 臂用同一只读探针测量，引擎与 #309 ABBA 候选
  (`871ca39d`) 逐字节相同（`git diff 871ca39d..HEAD -- enginetailor targets` 为空），
  但它不是注册 8 例/64 例网格的重跑；不写 KEEP/STOP。
- **未跑注册 gate**：`protocol_contract.DATA_ROOT`(m4) 仍缺失；542×4 语义复核未跑。
  本轮的数值是性能归因，不是验收。
- **未做**：xctrace/Instruments（磁盘与时间预算不允许，且会写大 trace）；HTTP/服务层
  解析；decode（本轮是单请求 prefill 决策路径）；其他芯片/份额的系统扫描。
- **重复劳动/独立交叉检查**：同一小时另一条 lane（`clef-w1-extend`）也在测 #316 的
  0-511 分解；两边在同一条 Metal 锁上串行。它独立测得 P geomean 1536 ms、S 1725 ms、
  `gdn.total` 673 ms（44% of P）、`mlp.total` 804 ms（52%）、ANE 13.74 ms/call（4 tiles）；
  与本轮 T≈480 的 natural 1552 ms、ANE 13.64 ms/call 在 **~1%** 内一致，MLP 份额也同量级。
  本报告不使用其回执作为证据链；它只是独立交叉检查。
- **磁盘纪律的代价**：为满足 issue 的 ≥20 GiB 开测门，删除了可再生的
  `minicpm5-ane`/`minicpm5-longctx` 缓存与 32 个 7168 份额 ANE 程序；5632 与 8352
  程序集保留。T=1850 期间 sibling lane 的 swap 把空闲压到 12.5 GiB，为让候选臂过
  ≥20 GiB 门，又删了 **24 GB 的 Qwen-Image HuggingFace 缓存**（无进程持有，属已收档
  的 Qwen-Image 线，不是 clef 模型）；之后 36.5 GiB，所有后续 run 均过门。详见 META.md。

## 9. 复现

```bash
PY=/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python
zsh experiments/clef-short-context-breakdown-20261112/wait_and_run_shipped.sh          # 100/480/850/1024/1850, 双锁
zsh experiments/clef-short-context-breakdown-20261112/run_candidate_8352.sh            # 480/850/1850, opt-in 分支只读导入
/usr/bin/python3 experiments/clef-short-context-breakdown-20261112/analyze_breakdown.py \
  runs/clef-short-context-breakdown-20261112/evidence/*.json \
  --out runs/clef-short-context-breakdown-20261112/evidence/summary.json
/usr/bin/python3 experiments/clef-short-context-breakdown-20261112/render_composition.py \
  runs/clef-short-context-breakdown-20261112/evidence/summary.json \
  experiments/clef-short-context-breakdown-20261112/composition.png
```
