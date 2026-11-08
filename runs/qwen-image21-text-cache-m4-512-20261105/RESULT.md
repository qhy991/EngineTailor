---
summary: "#178 自选方向执行：按 #175 §11 排序清单选第 4 位「text-cache host 批处理/编译」，实现 candidate 模式 `compile-whole`（`mx.compile` 整个 32-block text forward，eval 提到 wrapper）。结论 **STOP**：falsifier 1、2 触发。text_cache 窗口 6,151.2 → 6,152.7 ms（+1.5 ms，+0.02%），fresh-process latency 199.571 → 200.188 s（+0.617 s，+0.31%），预期 −2～−4 s 未出现；falsifier 3 未触发（RGB SHA-256 与冻结基线逐字节一致）。rusage 把窗口拆开：utime 0.0599 → 0.0551 s（compile 确实省下约 5 ms 用户态），stime 2.74 → 2.22 s、ru_minflt 386,747 → 386,690（+0.01%）——真正成本是 mx.eval 物化约 6 GB 页（权重+激活）的内核态缺页，不是 host 图构建/提交，mx.compile 无可融合。fault probe 进一步定位：单块 qkv 权重 1,729 minflt、单块 text forward 10,456，而首个 32-block 完整图 eval 一次性缺页 232,343（3.81 GB）。候选同时把 MLX peak 从 5.81 GB 抬到 8.64–9.96 GB。draft recipe `mlx-first-eval-window-rusage-before-compile`（ANTI）：编译长窗口前先用 rusage 分开 utime/stime/minflt。"
verdict: STOP
hypothesis: "Qwen-Image-2.1 text-cache 的 ~5.07 s GPU 空泡是 32 个 text block 在 Python 侧逐个构图/提交造成的 host-bound；用 mx.compile 把整段 32-block text forward 编译成一个图，压掉 host 构建与提交，窗口应收窄 ~2–4 s。"
falsifier: "falsifier-1（窗口不收窄且 GPU idle 不降）/ falsifier-2（process_seconds 不降）/ falsifier-3（RGB 非逐字节一致）三者任一成立即 STOP。"
numbers: "text_cache 6151.2→6152.7 ms (+0.02%)；generate 196.127→197.646 s (+0.77%)；process 199.571→200.188 s (+0.31%)；window utime 0.0599→0.0551 s、stime 2.7439→2.2153 s、minflt 386,747→386,690；compiled fn call 4.02 ms；MLX peak 5.810→9.963 GB；RGB SHA-256 dc515400…28487 不变。"
---

# RESULT — Qwen-Image-2.1 text-cache `mx.compile` 批处理（#178 自选方向 #4）

| | |
|--- | --- |
| target | Qwen-Image-2.1 / mflux 0.22.0 / MLX 0.32.3，Mac mini M4，16 GB unified memory |
| workload | 512×512，40 步，guidance 1，linear，low-ram，seed 42，prompt `composition-en` |
| metric | fresh-process latency（`process_seconds`），trace-OFF 为主；质量 = RGB SHA-256 逐字节 |
| dispatch | [#180](https://github.com/qhy991/EngineTailor/issues/180) → [#178](https://github.com/qhy991/EngineTailor/issues/178)（choice comment [#6658966082](https://github.com/qhy991/EngineTailor/issues/178#issuecomment-6658966082)） |
| verdict | **STOP**（falsifier 1、2 触发；falsifier 3 未触发） |

## 1. 选择（按 #175 §11 排序清单）

#175 §11 排序「现实整图收益 × 证据强度 × 门禁风险」的第 4 位是
**「text-cache host 批处理/编译」**：text_cache 窗口 6,713.909 ms、GPU busy
仅 1,639.572 ms（24.42%），idle 5,074.337 ms = generate 的 2.504% = 全部 GPU
idle 的 78.8%。证据强度高（同一 recorder 上窗口与 busy 已量化），门禁风险低
（重排同算子，不改归约顺序 → 预期数值不变，A/A 复核即可）。上界 ~5.1 s。

第 1 位 step-cache（默认 off，需上游裁决）、第 2 位 GPU+ANE MLP 分列（#164 已在
跑，本 ticket 不重复）、第 3 位 step 漂移排查——均不由本 ticket 承担。

## 2. 机制假设（写于测量之前）

- 假设：32 个 text block 在 Python 循环里逐个构建 graph，每次构建有 host 开销
  与提交间隙；GPU 在 6.7 s 窗口里只有 1.64 s 在跑 → host-bound。
- 杠杆：`mx.compile` 把 `_build_text_cache` 的整段 32-block forward 编译成一个
  图；closure 里的 encoder_hidden_states / rope_cos / rope_sin 按 MLX compile
  规则成为**编译期常量**（本 workload 单请求一次性，恰好安全）。
- 预期收益：窗口收窄 **~2–4 s**；fresh-process latency 同步下降；数值不变。

## 3. Falsifier（冻结在看到数字之前）

见 front matter。任一成立 → STOP + receipt，不合并源码。

## 4. 方法与已查资料

**Recipes（consulted, verdict 注明是否成立）**

| id | 判定 |
| --- | --- |
| `mlx-explicit-state-compile-boundaries` | 成立：compile 需要显式 state，closure 常量是其边界 |
| `mlx-lazy-node-construction-is-not-submission` | 成立：构图 ≠ 提交；transfer 注记 #174 强制 `mx.eval(chunk_logits)` +1,906.80 ms |
| `macos-compressor-first-touch-voids-cross-process-ttft` | 成立：明确禁止 engine-side keep-warm 线程 → 未采用 prefetch 方案 |
| `compile-fusion-of-parity-mandated-seams` | **前置条件不成立**：其 WIN 前提是「decode step dispatch-bound 且已测 elementwise 份额」；本窗口不是 dispatch-bound（见 §6 rusage）→ 该 WIN 不迁移 |
| `growing-window-ramp-cost-is-first-touch` | 相关但不同 flavor（shape-ladder 首触 vs 单次完整图首触） |

**Skills**：`enginetailor-hillclimb`（选向）、`enginetailor-engine-design`（改执行图范围）、
`enginetailor-profiling`（timeline/瓶颈证据）、`metal-profile-report`（xctrace 采集与导出）。
**Knowledge library**：`qhy991/engine-optimization-recipes`（CPU-only 查询）。

**Apparatus（trace-OFF 为主）**：fresh-process 单次，两把 Metal lock
（`/tmp/enginetailor-metal.lock`、`~/.cache/enginetailor/metal-measure.lock`），
trace-ON 不计入性能数字。timeline 前后各 1 次（见 §7，separate budget）。

## 5. 实现

- `experiments/.../candidate_text_cache.py`：candidate 模式 `compile-whole`。
  `install()` 把 `_ORIGINAL_BUILD` 保存、`patched_build` class-assign 到
  `Qwen21Transformer._build_text_cache`，并在 `inference_projections` clear 上挂
  `patched_clear`。`_make_body()` 是原 `_build_text_cache` 函数体去掉末尾
  `mx.eval`，返回 `(hidden_states, text_kvs)`；wrapper 做
  `fn(...) → mx.eval(hidden, *32 K, *32 V)`。
- **install 顺序**（measurement-integrity 修复 1）：model 创建 → candidate install
  → harness `install_patches` → `install_model_wraps`。`install_patches`
  保存 `original_text_cache = Qwen21Transformer._build_text_cache`，因此拿到的正是
  candidate 的 `patched_build`；harness 的 `timed_text_cache` 调用它 → 窗口与
  signpost 不变、口径与 baseline 一致。
- **证据持久化**（measurement-integrity 修复 2）：`inference_projections().__exit__`
  会在循环后调 `_clear_inference_projections()`（mflux `qwen_image_21.py:124`），
  原 `_STATE.pop()` 把执行证据在 receipt 写入前抹掉。改为 durable `_HISTORY`
  （永不弹出）+ `_TEXT_CACHE_CALLS`（永不归零），receipt 里 `compiled_transformers`
  与 `text_cache_calls` 因此自证 patched_build 确实执行。
- receipt 新增 `candidate_stats`、`stage_rusage`、`eval_rusage`；
  `--candidate {none,compile-whole}`；
  `run_hardware.sh` 增加第 5 参数 `[candidate]`。

## 6. 结果（trace-OFF，fresh-process）

### 6.1 主数字

| run | arm | text_cache (s) | generate (s) | **process (s)** | swap in→out (MB) | MLX peak (GB) | RGB |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `ab-before-1` | baseline (`none`) | **6.1512** | 196.1267 | **199.5711** | 564.8 → 564.8 | **5.810** | ✓ |
| `ab-after-1-noop-install-bug` | candidate（install 顺序 bug，见 §5.2） | 6.5187 | 197.6816 | 200.1587 | 564.8 → 2292.0 | 8.641 | ✓ |
| `ab-after-1` | candidate（证据被抹，见 §5.3） | 6.2101 | 198.0150 | 200.5057 | 1673.4 → 1569.8 | 8.641 | ✓ |
| **`ab-after-2`** | **candidate（自证 receipt）** | **6.1527** | 197.6456 | **200.1878** | 1529.8 → 1822.0 | **9.963** | ✓ |

`ab-after-2` receipt 证明候选确实执行：
`compiled_transformers=1`、`text_cache_calls=1`、`fn_calls=1`、
`cleared_by_inference_projections=true`、`first_fn_call_seconds=0.004023`。

**Δ（baseline → 自证候选）**

| 指标 | before | after | Δ | 预期 |
| --- | ---: | ---: | ---: | ---: |
| text_cache 窗口 | 6,151.2 ms | 6,152.7 ms | **+1.5 ms (+0.02%)** | −2,000～−4,000 ms |
| generate | 196.127 s | 197.646 s | +1.519 s (+0.77%) | 下降 |
| **process（主指标）** | **199.571 s** | **200.188 s** | **+0.617 s (+0.31%)** | **−2～−4 s** |
| MLX peak | 5.810 GB | 9.963 GB | **+4.15 GB (+71%)** | — |

### 6.2 Falsifier 判定

| # | 条件 | 观测 | 判定 |
| --- | --- | --- | --- |
| 1 | 窗口 ≈6.7 s 且 GPU idle 不降 | 窗口 6,151.2 → 6,152.7 ms；同 phase `ru_minflt` 386,747 → 386,690（+0.01%）；`ru_stime` 2.74 → 2.22 s | **触发 → STOP** |
| 2 | process_seconds 不降 | 199.571 → 200.188 s（**+0.617 s**） | **触发 → STOP** |
| 3 | RGB 非逐字节一致 | `dc5154007255f58eb7670fb7ec42068c5c2dcfbe10f61e3d3cdccd23c3d28487` 与冻结基线逐字节一致 | 未触发 |

### 6.3 机制：窗口里到底是什么

| | baseline | compiled | 含义 |
| --- | ---: | ---: | --- |
| 窗口 wall | 6.151 s | 6.153 s | 不动 |
| `ru_utime`（用户态/构图） | 0.0599 s | 0.0551 s | compile **确实省了约 5 ms**，量级与预期一致 |
| `ru_stime`（内核态） | 2.7439 s | 2.2153 s | 内核态，compile 不可达 |
| `ru_minflt` | 386,747 | 386,690 | **完全相同的缺页量**（+0.01%） |
| `ru_nivcsw` | 77,384 | 70,886 | 仍在被抢占（见 §9） |
| compiled fn call | — | **4.02 ms**（utime 3.55 ms，minflt 487） | 构图本就只有毫秒级；剩余全是 eval |

**结论**：窗口的成本是 `mx.eval` 物化权重与激活缓冲（约 6 GB 页）的**内核态缺页**，
不是 Python 构图或提交。`mx.compile` 攻击的那部分只有约 5 ms，所以窗口不动。

**Fault probe（秒级，不计性能）** `runs/probe-faults.json`：

| step | wall (s) | ru_stime (s) | minflt | 峰值 RSS (GB) |
| --- | ---: | ---: | ---: | ---: |
| model_construct | 1.584 | 0.764 | 46,436 | 0.76 |
| A `eval(img_in.weight)` | — | — | 22 | — |
| B block0 qkv 权重 | — | — | 1,729 | 0.03 |
| C 单 block `text_forward` | 0.147 | 0.030 | 10,456 | 0.17 |
| **D 完整 32-block `_build_text_cache`** | **1.175** | **0.561** | **232,343** | **3.81** |

→ 首次完整图 eval 在**所有 32 个 block 的权重**上一次性缺页（3.81 GB，L=64 探针）。
L=512 实测 386k minflt ≈ 6 GB = 权重 + ~1.9 GB 激活。这些是数据页，不是图结构
→ compile 不可移动。

## 7. Timeline before/after（同 recorder）

**取证说明（资源约束，如实记录）**：单次 240 s Metal System Trace 产生
ktrace ≈12.6 GB + `xrgpu_aps_*` ≈17 GB 临时文件，且 `xctrace export --toc`
需要 **≈48 GB** `xrtmp__<pid>.*` 临时 store（#178 实测；#175 记录的 ~2.8 GB 是
低负载值）。在本机 82 GB 可用盘上，「完整 before + 完整 after + 两次完整导出」
不可同时成立（实测一次 record+export 探试把可用盘压到 18 GB）。因此：

- **Before = #175 的 `runs/structure-512-trace/`**（240 s，baseline revision
  main@3adc720，同 template、同 dylib、同主机/快照/workload，已含导出 XML、
  crosscheck 与 PNG）；这是 #4 排序的原始证据。
- **Apparatus 等价性**由本 ticket in-ticket `runs/tl-before/receipt.json` 佐证：
  改动后 measure.py 在 trace-ON 下仍发 **566 signpost / 287 trace event / RGB 逐字节一致**，
  与 #175 完全相同 → recorder 未变，#175 的硬件导出对本候选可比。
- **After = 本 ticket `runs/tl-after/`**，`TIME_LIMIT=60s`、candidate
  `compile-whole`。60 s 覆盖 attach+imports+load+**text_cache（约 9–16 s）**+约 9 个
  稳态 step → **text_cache 相位前后同 recorder 完整可比**；request 级硬件窗口
  **只覆盖前 60 s**（磁盘上限），request 级 after 主指标以 trace-OFF receipt 为准。

### 7.1 Before（完整 request，#175 `structure-512-trace`）

| 指标 | 值 |
| --- | --- |
| request 窗口（trace 轴） | 205,001.952 ms |
| generate 窗口 | 202,621.098 ms |
| generate 内 GPU busy | 196,179.988 ms = **96.821%**（idle 6,441.110 ms） |
| **true bubble** | **3.179%**（6,441.110 ms） |
| 10 ms 桶四分类（20,263 桶） | `gpu_only` 19,613（196,179.988 ms）/ `gpu_only_partial` 525 / `none` 125（6,441.110 ms）/ `engine_only` 0 / `both` 0 |
| two-engine overlap | **N/A**（本基线无 ANE span；纯 GPU mflux，不是"0% overlap 的双引擎"） |
| phase 合计（signpost） | text_cache **6,713.909**；eval 200,077.295；step enqueue 6,809.160；to_image 2,027.515；prompt_encode 8.907；projection_pack 7.009 ms |
| **text_cache 相位** | 窗口 **6,713.909**；GPU busy **1,639.572 = 24.421%**；**idle 5,074.337 = 75.579%** |
| depth-0 包络 request busy | 196,314.657 ms = 95.762% |
| memory | MLX peak **5,809,544,906 B (5.810 GB)**；max RSS 3,912,597,504 B；swap delta +29.63 MB |
| integrity | **PASS**；signpost rows 566；GPU rows 122,797；rgb ✓ |

### 7.2 After（`runs/tl-after/`，candidate `compile-whole`，58 s 覆盖窗口）

同 recorder、同 template、同 dylib；窗口 = **自 anchor 起的前 58 s**
（`crosscheck.py --window-trace-ns` / `render_timeline.py --capture-secs 58`）。
取 58 s 的理由：after 录制的 depth-0 GPU 数据止于 anchor+58.47 s，故 58 s
在两臂都被 GPU 数据完整覆盖；before 的同切片由 #175 的完整导出以相同
override 重算（`crosscheck-before-58s.json`），两图同为 1800×834、同一时间标尺。

| 指标 | BEFORE（#175 baseline，同 58 s 切片） | AFTER（candidate，58 s） |
| --- | ---: | ---: |
| window（override，request 轴） | 58,000.0 ms | 58,000.0 ms |
| generate 窗口（Chrome，截到 window） | 55,570.241 ms | 54,299.646 ms |
| **generate 内 GPU busy（system）** | 50,078.762 = **90.118%** | 47,723.544 = **87.889%** |
| generate 内 GPU idle（system） | 5,491.479 ms | **6,576.102 ms**（+1,084.6） |
| **bubble%（system，exact 4 桶）** | gpu_only 50,078.762 / none 5,491.479 / engine_only 0 / both 0 | gpu_only 47,723.544 / **none 6,576.102** / engine_only 0 / both 0 |
| 10 ms 桶 dominant 计数 | gpu_only 4,988 / partial 461 / none 109 | gpu_only 4,772 / partial 522 / **none 136** |
| **overlap%（two-engine）** | **N/A**（ANE spans 0，纯 GPU） | **N/A**（ANE spans 0，纯 GPU） |
| generate 内 target busy | 49,347.409 ms | 47,192.230 ms |
| generate 内 other-process busy | 20,284.504 ms | 14,577.110 ms |
| gaps >1 ms | 573 个，sum 5,210.787，max 16.98 ms | 612 个，sum **5,856.332**，max 16.22 ms |
| **target depth-0 dispatches（58 s 窗）** | **8,397** | **3,559（−57.6%）** |
| **text_cache 相位 window** | 6,713.909 ms | 7,200.504 ms |
| **text_cache GPU busy（system）** | 1,639.572 = 24.421% | 1,456.200 = 20.224% |
| **text_cache GPU idle（system）** | 5,074.338 = **75.579%** | 5,744.304 = **79.776%** |
| text_cache target busy / idle | 1,288.764（19.195%）/ 5,425.145（80.805%） | 1,212.691（16.842%）/ **5,987.814（83.158%）** |
| text_cache target dispatches | 895 | 779（−12.9%） |
| memory | MLX peak 5,809,544,906 B（5.810 GB）；max RSS 3,912,597,504 B | MLX peak **9,963,391,052 B（9.963 GB，+71%）**；max RSS 4,667,768,832 B |
| swap delta | +29.63 MB | **+4,289 MB**（见下方环境说明） |
| coupling | trace_events 287，dropped 0 | trace_events 287，dropped 0 |
| integrity | FAIL（1 项 coverage） | FAIL（2 项 coverage） |
| signpost rows / GPU rows | 566 / 122,797（全 request） | 442 / 168,299（部分；GPU rows 含大量后台） |
| RGB | ✓ 逐字节 | ✓ 逐字节 |

**phase 合计（软件轴，signpost 区间和，ms）**：

| phase | BEFORE（全 request） | AFTER（部分相位被窗口截断） |
| --- | ---: | ---: |
| prompt_encode | 8.907 | 14.060 |
| projection_pack | 7.009 | 0.110 |
| text_cache | 6,713.909 | 7,200.504 |
| eval | 200,077.295 | 52,784.049\* |
| step enqueue | 6,809.160 | 7,240.838\* |
| to_image / vae_decode | 2,027.515 / 0.701 | 未落入窗口 |

\* 仅捕获部分；after 窗口内捕获 **11 个 `denoise_step`（t=0..10），
与 before 同切片完全相同**（`mx_eval` 12 vs 11），`request` End 在窗口外
故无 request 区间（`unmatched_begins: 2`）。

**integrity 如实记录**：两臂均 `FAIL`，failures **恰为** window-override
必然触发的 coverage 项（before：`request window <95% of generate`；
after：再加 `request signpost absent`）；apparatus 检查——xctrace exit=0、
target exit=0、receipt complete、RGB ✓、subsystem mismatch 0、GPU rows>0、
depth-0 rows>0——全部通过，artifact 内 `integrity.coverage_note` 已标注。
before 的完整 request crosscheck（#175 原件）为 `integrity: PASS`。

**PNG（按 docs/ARCHIVE.md 属 record，留本地 run archive、不进 git；此处给
path + SHA-256）**：

- before 同 58 s 切片：`experiments/qwen-image21-timeline-m4-20261105/runs/tl-after/timeline-before-58s.png`
  sha256 `7698ee2bf31e1e2e6ea04a75514f71a3df3442f8f0eaa900c779a4953f0bf83d`
- after：`…/runs/tl-after/timeline.png`
  sha256 `9061fff7fae6737225c6cd40c84390021a2773ff24877f6e6979b854fe08b415`
- before 完整 request 图（#175）：`structure-512-trace/timeline.png`
  sha256 `d20d1e44773fffae37a634780dbb7b267643c2fd7aa2b381a589065d4a9cdd32`
- crosscheck：after `runs/tl-after/crosscheck.json` 125,498 B sha256
  `302e8cfacf02bfb96b9cfef74bbfe201853fdd5b402abe8cbdd9f5ec3de90121`；
  before 同切片 `runs/tl-after/crosscheck-before-58s.json` 125,354 B sha256
  `c2f76c46e2460cad91632374558fbd304af0313897706446a07ddcc07c1ad0b1`

**环境说明（不掩盖）**：after 的 trace-ON run 期间 swap 由 1,333 → 5,622 MB
（+4.3 GB，`coupling.swap_mb_delta` 同值），因 xctrace 的并行后处理与
denoise 重叠、且录制前磁盘水位紧张；这会**拉长** after 窗口（text_cache
7,200 vs trace-OFF 6,153 ms）并抬高 idle，方向对候选**不利**——即便如此
候选仍未收窄气泡，故 falsifier #1 的结论保守成立。后台 GPU 负载亦不同
（58 s 窗内 other-process rows 12,821 → 143,722，主要为 WindowServer/WebKit），
故上表同时给出 **system**（crosscheck 口径）与 **target**（仅本进程）两套
busy/idle；**before/after 判定以 target 口径为准**，system 口径仅作对照。

### 7.3 一句话机制

`mx.compile` 确实折叠了图——58 s 窗内 target depth-0 dispatch **8,397 → 3,559
（−57.6%）**，compiled fn call 仅 **4.02 ms**，窗口内 `ru_utime` 59.9 → 55.1 ms
（省下约 5 ms 用户态）；但 text_cache 相位的 target GPU **idle 反而
5,425.1 → 5,987.8 ms（+10.4%）**，`ru_minflt` 386,747 → 386,690（不变）、
`ru_stime` 2.74 → 2.22 s —— 气泡来自 `mx.eval` 物化约 6 GB 页的内核态缺页，
不是 host 提交/构图，编译不可达该成本，且把 MLX peak 抬高 4.15 GB。

## 8. 质量判定（real-question protocol 简化适用）

本 ticket 只重排同算子、不改归约顺序 → 预期数值不变，A/A 以 RGB 逐字节为 bar
（数值不变的 algebraically-identical 变更适用 `--strict` 口径）。三次候选 run 的
`rgb_sha256` 全部为 `dc5154007255f58eb7670fb7ec42068c5c2dcfbe10f61e3d3cdccd23c3d28487`，
与 #175 冻结基线逐字节一致 → **quality PASS**。STOP 纯属性能 falsification，
不是正确性失败。未做语义 review（图像无 token 级答案；PNG 逐字节一致已覆盖）。

## 9. Peak memory / swap / twin-contention

- **Peak memory**（per-case 上报）：baseline **5.810 GB** → candidate **8.64–9.96 GB**
  （3/3 候选 run ≥8.64 GB，2/2 无候选 run = 5.810 GB）。compile 融合使 32 block
  的中间结果同时存活（buffer 复用边界被融合推迟），在 16 GB 盒上是实付成本。
- **Swap**：baseline arm 564.8 MB；candidate arm 1,529–1,673 MB（+1.0 GB）。
  这是**环境差异**，方向上**对候选不利**——因此「预期 −2～−4 s 未出现」是一个
  保守的 falsification；也无法把 +0.6 s 的小回退干净归因于候选本身。
- **Twin / contention**（`contention-before.json`，standalone，run 之前）：

  | run | twins | Metal locks | memory free | loadavg |
  | --- | --- | --- | ---: | --- |
  | ab-before-1 | 无 | 两把均 FREE | 75% | 1.50/1.66/1.71 |
  | ab-after-1 | 无 | 两把均 FREE | 84% | 1.78/1.85/1.80 |
  | ab-after-2 | 无 | 两把均 FREE | 83% | 1.52/1.65/1.69 |

  无 twin，无锁竞争；loadavg 差异 ≤0.3。twin/contention falsifier 未触发。

## 10. Receipts（local path + SHA-256）

| evidence | path | sha256 |
| --- | --- | --- |
| baseline receipt | `experiments/.../runs/ab-before-1/receipt.json` | `6e17e6c3a5e56a5843b85114733adf7c6d2f2eb08728c58b5d0b366cd1e8507e` |
| 自证候选 receipt | `experiments/.../runs/ab-after-2/receipt.json` | `9c91d83e270aafa20f9c7896d4e9edb6d1ccc21fa8a808154c8e2ab6e42bc9f3` |
| 候选 pilot receipt | `experiments/.../runs/ab-after-1/receipt.json` | `cd1cca713cbd70848cdd530a3dec37ac96c93a61f9ad2162f97db2848bd31a08` |
| install-bug run receipt | `experiments/.../runs/ab-after-1-noop-install-bug/receipt.json` | `29804555cb48b5bd6e6d60bda53d725b1984f4bfbbd4ab9212cae153d9929c4b` |
| fault probe | `experiments/.../runs/probe-faults.json` | `f73d295ac4b930439094c78f715a84dc8fb97cf01289c13546193857cae9855b` |
| candidate source | `experiments/.../candidate_text_cache.py` | `87ca79bbbec8b2856333f2fa0458ea8864f540eecdaa38c16abfb4301c9bf36f` |
| measure.py（含 rusage + candidate 通道） | `experiments/.../measure.py` | `d4e0e1559b5c2ef7f2c2ee9d2d025898aa65d72a20928a87a1e01391315a2f20` |
| after trace-ON receipt（58 s 覆盖） | `experiments/.../runs/tl-after/receipt.json`（159,836 B） | `d30c51c03837cd2d13410ad5d01bbf3055a33dea3c1b258e3f372497fdf82992` |
| after crosscheck（override） | `experiments/.../runs/tl-after/crosscheck.json`（125,498 B） | `302e8cfacf02bfb96b9cfef74bbfe201853fdd5b402abe8cbdd9f5ec3de90121` |
| before 同切片 crosscheck | `experiments/.../runs/tl-after/crosscheck-before-58s.json`（125,354 B） | `c2f76c46e2460cad91632374558fbd304af0313897706446a07ddcc07c1ad0b1` |
| after signpost 导出 | `experiments/.../runs/tl-after/signposts.xml`（162,721 B） | `f18c2e4659a8b449a7b88ecfb9629b97f2cd791ebee05ffd93cddd04ea8b7f1d` |
| after GPU 导出 | `experiments/.../runs/tl-after/gpu.xml`（161,465,762 B） | `4fbba64a63fb9e90859cd10d7e725a46d76d1c11fc456fa078b7bcafb7853731` |
| after timeline PNG | `experiments/.../runs/tl-after/timeline.png`（61,236 B） | `9061fff7fae6737225c6cd40c84390021a2773ff24877f6e6979b854fe08b415` |
| before 同切片 PNG | `experiments/.../runs/tl-after/timeline-before-58s.png`（59,970 B） | `7698ee2bf31e1e2e6ea04a75514f71a3df3442f8f0eaa900c779a4953f0bf83d` |
| before baseline receipt（#175 原件） | `#175 structure-512-trace/receipt.json` | `e1657345b0fff517a7071c09226aec758512fe8f3e70cd39c57ba517b0f15448` |
| before baseline crosscheck（#175 原件，PASS） | `#175 structure-512-trace/crosscheck.json` | `681cbedbb4f5d01d2b7cb9dd8bc418a18e5cd58ce52cc103c0609f68ee6d738f` |
| contention snapshots | `experiments/.../runs/{ab-before-1,ab-after-1,ab-after-2}/contention-before.json` | 同目录，run 前 standalone 采集 |

`experiments/` 下的 `runs/`、`*.dylib`、`*.trace`、`*.png` 均 gitignored；原始
Chrome/signpost/GPU 导出、receipt、日志、PNG 留在本地实验目录，按 `docs/ARCHIVE.md`
只把 RESULT/META/INDEX 提交。

## 11. 结论与可复开条件

**STOP。** `compile-whole` 未实现预期收益，falsifier 1、2 触发；质量 PASS；
源码不合并（candidate 是 monkey-patch 实验，非 campaign engine 候选）。

**机制结论（可迁移）**：在 lazy 图框架 + unified memory 上，一个首次 `mx.eval`
的长窗口若 `ru_stime`/`ru_minflt` 主导而 `ru_utime` 只有几十 ms，则它是**页物化**
而非 host 图构建/提交；`mx.compile` 无可融合，收益上界就是那几十 ms。编译前先用
rusage 拆窗口。draft recipe：`recipes/mlx-first-eval-window-rusage-before-compile`（ANTI）。

**复开条件**（任一）：
1. 该 6 GB 缺页能被**证明与去噪重叠**地提前物化（不是仅搬家，按
   `mlx-lazy-node-construction-is-not-submission` 判据）——但
   `macos-compressor-first-touch-voids-cross-process-ttft` 禁止 engine-side
   keep-warm 线程，须另找合法载体（如上游预热 hook 或 warm reuse workload）；
2. workload 改为**多请求 warm cache**，text-cache 只付一次 → 该 5.1 s 上界按
   请求数摊销后归零，方向自然关闭；
3. 上游 `step-cache` 落地（#175 §11 第 1 位），text-cache 语义改变后重测。

## 12. Unmeasured（如实列出）

- **1024×576**：未测（falsifier 已触发，无 KEEP 路径需要 no-regression 覆盖）。
- **ABBA / 多对 paired**：未做（falsifier 触发后按协议不应继续配对承认）。
- **1024×576 preference/语义 review**：不适用（无收益需 quality-weighted 判定）。
- **after 的完整 240 s hardware stats**（全 request GPU busy%/bubble/相位
  和）：**不可测**。本机盘位约束：一次 240 s Metal System Trace 录制需约
  78 GB 瞬时空间（ktrace ~12.6 GB + xrgpu ~17 GB + record store ~47 GB），
  `xctrace export --toc` 再需约 48 GB temp（实测 #178 期间 `xrtmp__*` 写到
  48 GB 才被停），而当时仅 ~78 GB 可用 → after 只能录 58 s（实测 60 s 录制
  自身留 12 GB temp）。故 §7.2 的 after 硬件数只覆盖 anchor+0..58 s（含完整
  text_cache 相位与 11 个 step，与 before 同切片 step 数相同）；**request 级
  after 硬件数以 trace-OFF receipt 为准**，不从 58 s 窗外推。
- **after 相位 `eval`/`step` 的全量合计**：仅窗口内部分（§7.2 已标注 `*`）；
  窗口外步数的 signpost 未被录制。
- **target engine gate**（`enginetailor/models/qwen_image21/gate.py`）：不适用——
  本 ticket 走 DSH ticket branch + experiment harness，非 `task/<slug>` 合同，
  且 STOP 不产生 engine 候选。
- **ANE 侧**：本 workload 纯 GPU mflux 路径，无 ANE span → two-engine overlap = N/A。
- **trace-OFF baseline 多次重复**：仅 1 次；swap 环境差异见 §9，已按保守方向解读。
