---
slug: qwen-image21-round9-modulate-hoist-20261106
round: 9
issue: "#194"
pr: https://github.com/qhy991/EngineTailor/pull/196
branch: agent/elementwise-fusion-cef461deb204
base_commit: 09eaaec
candidate_commit: 6bf7a7cd0ea49e0ce30bae0f6125612804406c1d
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Apple Mac mini M4 16 GB unified, Xcode 27 SDK, MLX 0.32.3 / mflux 0.22.0
workload: 512x512 seed 42 composition-en 40 steps (perf ABBA); 12 steps (structure pair); 1024x576 + poster-zh unmeasured
lever: elementwise fusion — hoist the 4 block-shared modulation terms ((1+scale1/2), tanh(gate1/2)) out of the 32-block loop
verdict: STOP
effect: 512 paired ABBA process geomean +0.378% (candidate slower); pairs +0.755% / +0.003%; no gain distinguishable within the ±1% noise band
archive_only: true
started_utc: 2026-11-06T04:55Z
finished_utc: 2026-11-06T07:30:00Z
skills: enginetailor-engine-design, metal-profile-report, enginetailor-acceptance, dsh-superagent-github
recipes: residual-add-norm-fusion (transfer appended, not duplicated)
raw_evidence: local experiments/qwen-image21-modulate-hoist-20261106/runs/ (gitignored, docs/ARCHIVE.md)
project_checkpoint: unavailable (token lacks read:project)
smoke: FAIL pre-existing (mlx_lm dead import, identical to #187/#189)
---

# Qwen-Image 2.1 M4 — round 9：elementwise fusion（共享 modulation 元素级复用）

- **Target**：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（512×512 + 1024×576，40 steps，guidance 1，linear，low_ram，weights `c78c0880…a118d`）
- **Issue**：[#194](https://github.com/qhy991/EngineTailor/issues/194) 第 9 轮（选择+机制+falsifier 已于测量前写入 issue 评论）
- **Branch / base**：`agent/elementwise-fusion-cef461deb204` @ `09eaaec`（= main tip）
- **结论**：**STOP** — 512×512 配对 ABBA process geomean **+0.378%（候选更慢）**，两对 +0.755% / +0.003%，F2（两对皆正且 geomean ≥ +1.0%）**未触发通过条件**；位级等价改写 RGB 全臂冻结一致，资源无膨胀。机制结论：**整步 `mx.compile` 已把共享 modulation 的重复元素级运算消解（A/A，处于 ±1% 噪声带内）**，源级 hoist 无可回收成本。

## 1. 背景与本轮范围

第 9 轮为 issue 自选方向。候选池：elementwise/norm fusion（2–4 s）、CB/kernel 间隙（0.7–0.9 s）、VAE/to_image 尾（≤0.25 s）、step-cache/TeaCache（需 owner 质量裁定，已由 #195 承接）、新机制。规则：一次一测量、前台、双 Metal 锁、trace-ON 不计性能、候选附同 recorder 的 before/after timeline；KEEP 需 gate+control+配对 AB/BA+twin/contention+否则 STOP+回执+recipe。

**第 10 轮碰撞与方向修正**（见 §2）：本票测量期间发现 [#195](https://github.com/qhy991/EngineTailor/issues/195)（05:08Z 创建）已是 step-cache/TeaCache 专轮且对方 worker 正在出数；本票停止 step-cache 后续测量，把已得 512 试点作为独立早期交叉验证移交 #195，重选候选池 #1（elementwise fusion）。

## 2. 候选选择（测量前冻结）

预登记两步：

1. 原选 step-cache（[#194](https://github.com/qhy991/EngineTailor/issues/194) 评论 [`6677590841`](https://github.com/qhy991/EngineTailor/issues/194#issuecomment-6677590841)，05:18:14Z）——未见 #195，与专轮重叠。
2. **重选 elementwise fusion —— 共享 modulation 元素级复用**（[#194](https://github.com/qhy991/EngineTailor/issues/194) 评论 [`6678595557`](https://github.com/qhy991/EngineTailor/issues/194#issuecomment-6678595557)，06:23Z，**任何 elementwise 测量之前**），冻结内容：

- **选择**：候选池 #1 / #175 排序第 7（norm+modulate、residual 族，现实 2.0–4.0 s）。#195 不覆盖。
- **机制**：`_image_forward` 把同一 `mod1/mod2` 广播给 32 个 block，每 block 重算 `(1+scale)` 与 `tanh(gate)`（每步 4×32=128 次同输入元素级运算；单张 `(1,4096,3072)` bf16 = 25 MB）。把这 4 项提到 block 循环外、以新增 `image_forward_hoisted(...)` 调用，为**位级等价改写**（同输入同运算顺序）。若 MLX 整步 `mx.compile` 已做 CSE，则计算图不变 → A/A。
- **机制探针**：2 步 canary（RGB 必须与 stock 一致）+ `--candidate modulate-hoist` 12 步结构臂。
- **falsifier**：F1 卫生（candidate 臂计数生效、off 臂 = 上游 rollback）；F2 性能（512×512 trace-OFF fresh-process 配对 AB/BA **两对皆正且 geomean ≥ +1.0%（≈2 s，超 ±1% 噪声带）**，否则 STOP）；F3 质量/资源（位级等价 → RGB 必须与 stock 一致；peak RSS/device peak/swap 不劣化；twin/contention 干净）。
- **预算**：trace-OFF 40 步 ≤4 臂（512 ABBA）+ 结构臂 1（12 步）；若 F2 过 → 再 1024 配对 2 臂 + A007 四例。STOP reserve ≤6 臂。

> 本票沿用 round 6 的 stable-paired-positive 预注册门槛；未在观测到输掉结果后放宽 bar（`enginetailor-acceptance` §3：校准是 owner 动作，worker 不得为自己的候选放宽标尺）。

## 3. Hypothesis 与预期经济

**观测（源码，已读 mflux 0.22.0）**：`Qwen21Transformer.__call__` 编译**整个 denoise step**（`self._step_fn = mx.compile(self._forward)` / `_image_step_fn = mx.compile(self._image_forward)`，`qwen21_transformer.py:98,113`）；`_image_forward`（209–234）广播一次 `mod1/mod2` 后循环 32 blocks；`Qwen21TransformerBlock.image_forward`（74–95）每个 block 内 `mx.split(mod1/mod2)` 并计算 `(1+scale)` / `nn.tanh(gate)`。故每个 step 有 4×32=128 个**同输入**元素级评估（含 32 次重复 `mx.split`）。

**预测**：若编译器不做 CSE，去掉 124 个冗余节点/step ≈ 6.2 GB/step 激活流量（124×50 MB）→ M4 ~200 GB/s ≈ **31 ms/step ≈ 1.2 s/40 步 ≈ 0.6%**（= 我方机制的自价上限）；若编译器已 CSE → 图不变 → A/A。两种结局均可证伪并给出机制结论（预登记 F2 的两种 STOP 分支）。

**对照既有知识**：`recipes/residual-add-norm-fusion`（CONDITIONAL）"graph already hides inter-kernel gaps；exact launch cut…do not authorize an e2e WIN"，其 M4 Qwen3 transfer 记录 0.34/−0.60/−1.05% 中位配对、均未过 admission；`recipes/qk-norm-rope-fusion-under-graph`（CONDITIONAL）M4 transfer 记录 −0.23/−0.10/−0.73%、"no trial met the all-positive ≥1% prospective admission rule"。二者预测本方向大概率不过 F2。`recipes/adarms-modulation-table-precompute`（WIN）支持"under a graph you recover EXEC time"机制，但其被 hoist 量是 370 个 tiny GEMM 的 weight 重载（2.33 GB），不是元素级项；本 target 的**跨 step** modulation 表预价 ≤15 ms（单点 40 次小 GEMM），故未选。

## 4. 实验装置（Apparatus）

| 组件 | 内容 |
| --- | --- |
| Candidate | `experiments/qwen-image21-timeline-m4-20261105/candidate_modulate_hoist.py` — class-level monkey patch：`Qwen21Transformer._image_forward = hoisted_image_forward`（计算 4 项后调用新增 `Qwen21TransformerBlock.image_forward_hoisted`）。**不修改 site-packages**；`none` 臂 = unmodified rollback（仅 recorder 包裹）。 |
| Harness | `experiments/qwen-image21-timeline-m4-20261105/measure.py` — 新增 `--candidate modulate-hoist` 分发、exercise gate（`trace_calls ≥ 1`）、receipt `candidate_stats`；并让 recorder 对 `image_forward_hoisted` 施加与 `image_forward` **相同的** per-block `stage("block")` + signpost（同 recorder 前提）。 |
| Perf runner | `experiments/qwen-image21-modulate-hoist-20261106/run_perf.sh` — contention snapshot + `orchestrate.lock_run`（双锁）+ fresh `measure.py`。 |
| Structure runner | `…/run_structure.sh` → round-6 `qmm-tiles/run_hardware.sh`（`lock_measure.py` 双锁 + xctrace attach + GPU/signpost 导出 + `$OUT.outer.log` 完整性门）。 |
| Signpost shim | `experiments/qwen-image21-timeline-m4-20261105/libqwenimg_signpost.dylib`（51,880 B，Xcode SDK clang，gitignored）。 |
| Integrity | `crosscheck.py --expected-rgb`（本票修复：parser 缺该 flag 导致 `analyze_all.sh` 的 EXPECTED_RGB 管道失效；输出 `rgb_matches_expected` + `expected_rgb`）+ foreign-row 审计补齐（#189 parse_signposts 跳过修复的另一半：系统 signpost 审计计数不再当 integrity failure，own 行仍强制）；`scripts/analyze_all.sh` 7 步链。 |

**注意**：本票 measure.py 中另有 `--step-cache-ratio` StepCache 观测器（试点所用，默认不生效、不影响 `none`/`modulate-hoist` 路径）；**权威 step-cache 轮为 #195**，其等价观测器在其 PR。本票 PR 保留该观测器仅为复现 §7 的移交试点；与 #195 冲突时以 #195 版本为准。

## 5. 测量协议（Protocol）

- **Perf**：512×512 / 40 steps / seed 42 / `composition-en` / fresh process / trace-OFF / **ABBA**（none→hoist→hoist→none）；主 metric `process_seconds`（含 text_cache、generate、eval、to_image、哈希），辅 `generate`/`eval`。双锁整臂持有；臂间 `contention-before.json`。
- **Structure**：同 recorder、12 steps（≥ `StepCache.MIN_STEPS=10`，保持 32 blocks 真实 step shape）、trace-ON `Metal System Trace` + `Points of Interest`、`TIME_LIMIT=110s` / `HOLD=15`；两臂各用 `EXPECTED_RGB=<自身 rgb_sha256>` 过完整性门。**trace-ON 不作性能声明。**
- **质量**：F3 位级等价 → 全臂 RGB 必须等于冻结 stock `dc515400…d28487`；若不一致才进 reviewed-tolerance-v1。本票实际全部一致 → 无语义复核需求。
- **共享设备**：全程与 #195 worker 交替持锁；Core AI 禁用；不杀/不改对方进程。

## 6. 机制探针（canary，测量前）

2 步 fresh-process 一 off 一 on：

| arm | status | process (s) | rgb | candidate_stats |
| --- | --- | --- | --- | --- |
| `mh-canary-2step-off` | complete | 20.015 | `dcf1b00893c7d472…` | `mode=none, installed=False` |
| `mh-canary-2step-on` | complete | 20.037 | `dcf1b00893c7d472…`（**逐字节相同**） | `installed=True, patched_transformers=1, trace_calls=1, terms_traced=4` |

F1 卫生：candidate 臂被真实 exercise（`trace_calls=1`，trace 期计数），off 臂零补丁；F3 位级等价在 2 步即成立。Hygiene gate 证实：exercise 不足时 `measure.py` 拒绝写 `status=complete`。

## 7. Step-cache 试点（移交 #195，非本票性能结论）

本票在发现 #195 前已得的 512×512 / 40 steps / `step_cache_ratio=0.25` 同 recorder ABBA（独立早期交叉验证，**权威轮次 #195**）：

| metric | pair1 | pair2 | geomean |
| --- | --- | --- | --- |
| process | 203.871→158.732（**−22.14%**） | 208.363→158.306（**−24.02%**） | **−23.09%** |
| generate | — | — | −23.38% |

- 卫生：`skip_steps=[8,9,15,16,17,18,20,21,22,27]`（40 步 25% → 10 skips，protected window 内最小信号变化步）、`reuse_hits=10`、`denoise_step_calls=30`；两候选臂 rgb 与 skip 集合完全一致（确定性）。
- 资源：off 4.37/4.93 GB RSS vs on 5.00/5.35 GB；swap 平（1687.1 MB）。
- **质量**（reviewed-tolerance-v1，A007 四例中已完成 1 例 `composition-en-512x512`）：PSNR **45.2858** / SSIM **0.997164** / max\|Δ\| **50** / relerr **0.007264** / changed **0.54195** / \|Δ\|≥32 fraction **0.000195** → 数值四门全过（PSNR≥45、SSIM≥0.99、changed≤0.6、≥32 ≤0.01）。
- **语义复核**（本会话模型无图像输入，无 VLM/人审；以 Apple Vision 框架代理）：OCR parity **true**（`[]` vs `[]`）、分类标签 Jaccard **1.000**（30/30）、feature-print distance **0.027036**；负对照 blur-1 = **0.582925**（jaccard 0.765）、1px-shift = 0.029188 → probe 有分辨力；top labels 完全一致 → 一票否决五维 **pass**。**局限已披露**：非人审/VLM，#195 的 `vision_semantics` 复核为权威。
- 本地回执：`experiments/qwen-image21-step-cache-20261106/runs/{p1-512-off,p1-512-on,p2-512-on,p2-512-off}/`、`quality-composition-en-512x512.json`、`semantic-composition-en-512x512.json`、`semantic-control-blur1.json`、`semantic-control-shift1.json`（SHA-256 见 §14）。

## 8. End-to-End 结果（trace-OFF，fresh process，512×512 ABBA）

| arm | candidate | process (s) | generate (s) | eval (s) | text_cache (s) | to_image (s) | RSS max | device peak | swap (MB) | rgb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mh-p1-512-off` | none | 205.508 | 202.998 | 200.818 | 6.13 | 1.806 | 5.12 GB | 5.81 GB | 1639→1631 | `dc5154007255f58e…` |
| `mh-p1-512-on` | hoist | 207.059 | 204.492 | 202.261 | 6.19 | 1.851 | 4.92 GB | 5.81 GB | 1631→1631 | `dc5154007255f58e…` |
| `mh-p2-512-off` | none | 207.586 | 205.028 | 202.811 | 6.13 | 1.846 | 5.14 GB | 5.81 GB | 1631→1631 | `dc5154007255f58e…` |
| `mh-p2-512-on` | hoist | 207.593 | 205.022 | 202.808 | 6.18 | 1.815 | 5.15 GB | 5.81 GB | 1631→1631 | `dc5154007255f58e…` |

**配对 delta（candidate − baseline；正 = 更慢）与 geomean**：

| metric | pair1 | pair2 | geomean |
| --- | --- | --- | --- |
| process | **+0.755%** | **+0.003%** | **+0.378%** |
| generate | +0.736% | −0.003% | +0.366% |
| eval | +0.718% | −0.002% | +0.358% |
| to_image | +2.497% | −1.658% | +0.398%（host 尾噪声） |

- **F2 判定：未过**（要求两对皆正且 geomean ≥ +1.0% 更快；实测两对一负一零、geomean +0.378% 更慢）→ **STOP**。
- **Host drift 记录**：baseline 自身在 14 min 内 205.508→207.586（**+0.963%**，#183 DVFS/热漂移），故只用**配对内** delta 判定；pair2 两臂相差 7 ms（+0.003%）是本次最紧的 A/A。
- **资源**：device peak 两臂完全相同（5.81 GB）；RSS 4.92–5.15 GB 无膨胀；swap 平（1631 MB）；twins=0、load1 1.5–1.9。
- **1024×576 / poster-zh（seed 43）**：F2 未过 → 按预算不测（见 §15）。

## 9. Timeline 交付（trace-ON，同 recorder）

Same-recorder before/after：`mh-struct-off` vs `mh-struct-on`（均 `QWENIMG_SIGNPOST=1` + xctrace `Metal System Trace` + `Points of Interest`，12 steps）。数据源 `crosscheck.json` + `sw.json`：

| 指标 | baseline (`none`) | candidate (hoist) | Δ |
| --- | --- | --- | --- |
| generate window (ms) | 66,846.749 | 66,813.220 | −33.529（−0.050%） |
| GPU busy (ms / %) | 61,049.098 / **91.327%** | 60,963.034 / **91.244%** | **−86.064 / −0.083 pp** |
| GPU idle (ms) | 5,797.651 | 5,850.186 | +52.535 |
| true bubble（10 ms 桶 %） | **8.673%** | **8.756%** | +0.083 pp |
| dominant buckets (gpu_only / partial / none) | 6,078 / 483 / 124（共 6,685） | 6,066 / 479 / 137（共 6,682） | |
| exact_time: gpu_only / engine_only / both / none (ms) | 61,049.098 / 0 / 0 / 5,797.651 | 60,963.034 / 0 / 0 / 5,850.186 | |
| 阶段 window / GPU busy：text_cache | 6,799.364 / 1,639.852 ms (24.118%) | 6,868.139 / 1,702.092 ms (24.782%) | +68.775 / +62.240 |
| 阶段 window / GPU busy：eval（13 段） | 64,542.560 / 59,225.373 ms (**91.762%**) | 64,493.465 / 59,152.597 ms (**91.719%**) | −49.095 / −72.776 |
| 阶段 window / GPU busy：to_image | 1,901.570 / 1,804.671 ms (94.904%) | 1,887.577 / 1,789.034 ms (94.779%) | −13.993 / −15.637 |
| 两引擎 overlap（ane_spans / overlap_pct） | 0 / N/A（gpu_only 91.327%） | 0 / N/A（gpu_only 91.244%） | 纯 GPU 路径，overlap 不适用 |
| gaps >1ms（generate 窗）：count / sum / max | 589 / 5,534.297 / 16.1847 ms | 592 / 5,580.600 / 17.3127 ms | +3 / +46.303 |
| 每步 eval（uniformity）：window / GPU busy 均值 | 5,384.06 / 4,935.45 ms（busy 95.888%） | 5,380.47 / 4,929.45 ms（95.878%） | −3.59 / −6.00 ms/step |
| GPU rows / signpost rows（own） | 43,311 / 46,862（own 908） | 43,276 / 46,963（own 908） | −35 / own 相同 |
| PNG | `timeline.png` 1800×834（gpu_depth0 30,789 行） | `timeline.png` 1800×834（gpu_depth0 32,338 行） | |

- **一句话机制（写在 SVG 与 PR 里）**：block 循环外 hoist 4 项共享 modulation 元素级运算（128→4 次/step）后，12 步结构臂 GPU busy 仅 **−86 ms（−0.14%）**、per-step eval busy **−6.0 ms/step（−0.12%）**，窗口 −34 ms；若 124 个冗余节点/step 被作为独立 device work 移除，应见秒级变化 → **执行图不变：整步 `mx.compile` 已把共享 modulation 的重复同输入项消解（或 eager 层已并入邻接 kernel），源级 hoist 无可回收 device 时间**。位级等价（RGB 两臂逐像素一致）。
- **Recorder parity**：两臂 signpost 计数完全一致（`denoise_step` 12、`block` 32、`attention` 32、`mlp` 64、`text_block` 32、`anchor`/`request`/`text_cache`/`vae`/`to_image` 各 1；own 行 908/908）→ **同 recorder 前提成立**；`image_forward_hoisted` 被 recorder 以相同 `stage("block")` + signpost 包裹（§4）。
- **Integrity**：两臂 `crosscheck.integrity.verdict = PASS`（`failures=[]`，`rgb_matches_expected=true`，两臂 RGB = `10333236…3df1a4` 逐像素一致；`signpost_subsystem_rows_skipped` = 45,954 / 46,055 仅作审计）。**装置修复**：main 的 `crosscheck.py` 仍把该审计计数当 integrity failure，与 #189 已合入的 parse_signposts foreign-row 跳过修复不一致 → 本票补齐（跳过行不再计 failure，own 行仍由 request-signpost/GPU 检查强制），两臂重跑 `analyze_all.sh` 后 PASS（round-6 的 PASS 口径对齐）。
- **Host-state caveat**：struct-on 臂前 host swap 已升至 2,851 MB（struct-off 起点 1,631 MB；外部 host 活动，该臂 `Swapins` 8,026 vs 412），text_cache window +68.8 ms 等 host 噪声随之；GPU busy（内核时长）与阶段 busy 不受 host paging 影响，故**结构结论以 GPU busy 为准**；host 侧 wall 以 trace-OFF §8 为准（round-6 同口径）。
- **SVG Before/After**（两张真实 PNG base64-identical 内嵌，157,175 B，SHA-256 `90b0f9f9…5bb6c`，local `/tmp/round9_structure_pair.svg`）：[gist](https://gist.github.com/Open-Cake/608508fc9bbd88f322dc4286bdd796f4)，raw `https://gist.githubusercontent.com/Open-Cake/608508fc9bbd88f322dc4286bdd796f4/raw/`。

> trace-ON 请求只描述结构，**不作为性能声明**；性能数字一律来自 §8/§10。

## 10. 结论判定（KEEP gate / falsifiers）

| Gate | 要求 | 结果 |
| --- | --- | --- |
| falsifier F1 卫生 | candidate 臂计数生效、off 臂 = 上游 rollback | **PASS**（canary + 4 perf 臂 + 2 结构臂：`installed=True, patched_transformers=1, trace_calls=1, terms_traced=4`；off 臂 `installed=False, stats={}`；hygiene gate 拒绝 no-op receipt） |
| falsifier F2 性能 | 512 配对两对 process 均正且 geomean ≥ +1.0% | **FAIL**（+0.755% / +0.003%，geomean **+0.378%**）→ STOP |
| falsifier F3 质量/资源 | RGB 与冻结 stock 位级一致；peak RSS/device peak/swap 不劣化；twin 干净 | **PASS**（全 4 perf 臂 RGB = `dc515400…d28487`；device peak 5.81 GB 恒定；RSS 4.92–5.15 GB；swap 1631 MB 平；twins=0） |
| gate（rollback 路径） | baseline 臂 = installed rollback | **PASS**（`none` = 未打补丁的 upstream `_image_forward`） |
| control（数值） | 位级 A/A | **PASS**（2 步 + 40 步 + 12 步结构臂 RGB 全臂一致） |
| 配对 AB/BA | 稳定为正，非点估计 | **FAIL**（同 F2） |
| twin/contention | 无孪生、臂间锁空闲 | **PASS**（contention snapshots：twins=0，load1 1.5–1.9） |
| 每用例无回退 | 512 + 1024 | **部分**（512 A/A 不回退；1024 未测，见 §15） |

**VERDICT：STOP。** 效果（512 geomean）process **+0.378%**、generate **+0.366%**（候选更慢，幅度 < 噪声带）→ 未达 F2，未达 ENABLE 条件；按预登记 STOP，不放宽 bar、不标 major-WIN。机制结论（**推断，非直接证明**）：整步 `mx.compile` 已对同输入重复元素级项做去重，故源级 hoist 后 traced/executed 图无净差异 → A/A；pair2 +0.003% 的极紧 A/A 与该解释一致，但 ±1% 分辨率下不能排除 ≤1% 的残差。**回开条件**：MLX 编译器/flags 变化、shape 越出已编译 scope、或出现更细分辨率协议（多对 ABAB / launch 计数直接观测）时重测。

## 11. Gate / control / contention / 回执

- **Perf 回执**：`experiments/qwen-image21-modulate-hoist-20261106/runs/mh-{p1,p2}-512-{off,on}/receipt.json`（SHA-256 §14）；`status=complete` 全部。
- **Canary 回执**：`…/runs/mh-canary-2step-{off,on}/receipt.json`；RGB 逐字节相同。
- **结构回执**：`…/runs/mh-struct-{off,on}/`（`receipt.json`、`trace.json`、`gpu.xml`、`signposts.xml`、`hw.trace` 795 MB 本地、`outer.log` xctrace exit=0 / target exit=0 / gpu export=0 / signpost export=0）；两臂 `crosscheck.json` 于 crosscheck 修复后重跑，`integrity.verdict = PASS`（`failures=[]`，§9）。
- **Contention snapshots**：4 perf 臂 `contention-before.json`：`twins=0`，load1 = 1.79/1.65/1.52/1.74；臂间双锁由 `lock_run` 串行持有。
- **失败臂**：本轮无 failed/perf 中断臂；一次 1024 预检因 #195 持锁 exit 2（见 §15），未计入测量。
- **Host-state caveat（结构臂）**：struct-on 臂前 host swap 由 1631 MB 升至 2851 MB（外部 host 活动），其 `swap 2851→2738`；两臂 device peak 仍相同（5.81 GB）。**结构结论以 GPU busy 为准**，host wall 以 trace-OFF §8 为准（round-6 同口径）。

## 12. 正确性与真实性检查

- **Real-input 协议**：沿用本实验冻结语料（#175 `composition-en` prompt、seed 42、40 steps），冻结参考 RGB `dc515400…d28487`；本轮全部 perf 臂与结构臂（自身 12 步 hash）逐像素一致。Bit-exact 数学 → 无语义回归空间；agent 语义 review 不适用于图像 A/A 协议。
- **Peak memory / swap**：每臂上报（§8、§11）；`vm_stat`/rusage 计数在 receipt。
- **`python -m enginetailor.smoke`**：**FAIL（pre-existing）** — `/tmp/qwenane313`（torch 2.14.1 + MLX）环境唯一 live failure = `enginetailor.models.qwen35_dlite.engine: ModuleNotFoundError: No module named 'mlx_lm'`，与 #187/#189 完全一致，recipe 全部 OK；系统 `python3`（无 torch）则大面积 import FAIL（环境选择，非本轮引入），未修复、不声称 PASS。
- **recipe INDEX structural check**：`python3 -m enginetailor.recipe_browser --check` = **13 pre-existing errors / 3 warnings / changed=0**（与 round-6 同计数；本票 transfer 追加与 INDEX hook 更新后无新增 drift）。
- **`validate_trace.py`**：两结构臂 lane / request window 检查（`analyze_all.sh` 1/7）**PASS**。
- **GitHub Project checkpoint**：**unavailable** — `read:project` scope 缺失（token scopes `gist, read:org, repo`；本环境审批提示禁用）→ 未做 Project checkpoint 更新，不声称已更新。
- **源码 / 证据绑定**：RESULT 数字全部来自本分支被测 commit 的 receipt；raw 对象 SHA-256 见 §14。

## 13. Recipes 与技能

**Consulted**（`recipes/INDEX.md` grep 检索后逐条对照）：

- **Held（机制同向，预测本方向不过 F2）**：`residual-add-norm-fusion`（CONDITIONAL）"launch-cut…SUB-LINEAR under a graph；…do not expect super-linear post-graph"，其 M4 Qwen3 transfer（0.34/−0.60/−1.05%、failed E2E admission）与本票 +0.378% 同量级；`qk-norm-rope-fusion-under-graph`（CONDITIONAL）M4 transfer（"no trial met all-positive ≥1%"）同规则同结论；`geglu-frontend-fusion-sm87-compute-floor`（ANTI）"measure the ceiling before writing the kernel" → 本票先做机制自价（≤0.6%）再测量。
- **Scope-checked / not applicable**：`adarms-modulation-table-precompute`（WIN）机制支持"under a graph recover EXEC time"，但被 hoist 量是 GEMM weight 重载；本 target 跨 step modulation 表预价 ≤15 ms → 未选（未触发其 failure-mode）；`mlx-first-eval-window-rusage-before-compile`（ANTI）text-cache 编译教训，与本票无关（#181 已 STOP，不重复）；`semantic-review-catches-what-numeric-gate-passes`（CONDITIONAL）→ §7 试点语义复核口径依据。
- **知识库缺口（如实记录）**：`eor`（`qhy991/engine-optimization-recipes`）不在 PATH、`ENGINETAILOR_METAL_KERNELWIKI` 未设置 → Metal KernelWiki / EOR 检索**本机不可用**，未做；记录为 missing capability（AGENTS：不得假装读过）。
- **Written**：本票**不新建 recipe**；按 SCHEMA "re-verify → append, don't duplicate"，向 `recipes/residual-add-norm-fusion.md` 的 `transfer:` 追加本 target 一行（qwen-image21 M4、512、shared-modulation elementwise hoist、配对 +0.755%/+0.003%、geomean +0.378%、FAIL admission、位级一致）。MLX-CSE 为**推断**，标注为 interpretation，不作为 recipe 主张。
- **Skills**：`enginetailor-engine-design`（fusion boundary、work removed/added costs、falsifier）、`enginetailor-profiling`（"never claim a WIN without naming the measured share" — 攻击份额 = #175 other 族 3.8%；"under a graph prefer GPU-time over naive wall for launch-count stories" — 支撑 §9 以 GPU busy 判读）、`metal-profile-report`（xctrace schema / 同 recorder / GPU busy 不等于 wall）、`enginetailor-acceptance`（change class = algebraically identical、FAIL 判读、不放宽 bar）、`dsh-superagent-github`（gh 操作与 PR 契约）。

## 14. 证据路径与 SHA-256（local；`docs/ARCHIVE.md`）

| object | path | sha256 |
| --- | --- | --- |
| perf receipt baseline A | `…/modulate-hoist-20261106/runs/mh-p1-512-off/receipt.json` | `e8faf102…fad48` |
| perf receipt candidate A | `…/runs/mh-p1-512-on/receipt.json` | `691acb65…4bb08` |
| perf receipt candidate B | `…/runs/mh-p2-512-on/receipt.json` | `0362f95f…5a051` |
| perf receipt baseline B | `…/runs/mh-p2-512-off/receipt.json` | `9f488d25…80a36` |
| canary off receipt | `…/runs/mh-canary-2step-off/receipt.json` | `d470d3e5…28ad9` |
| canary on receipt | `…/runs/mh-canary-2step-on/receipt.json` | `2751f0ca…942c6` |
| structure receipt baseline | `…/runs/mh-struct-off/receipt.json` | `67ced69b…0aa99` |
| structure receipt candidate | `…/runs/mh-struct-on/receipt.json` | `2fc74cdd…9635d` |
| structure crosscheck baseline | `…/runs/mh-struct-off/crosscheck.json` | `0d567c27…2cfde` |
| structure crosscheck candidate | `…/runs/mh-struct-on/crosscheck.json` | `3024fa0c…3bde2` |
| structure PNG baseline | `…/runs/mh-struct-off/timeline.png` | `ed988e5c…a3401` |
| structure PNG candidate | `…/runs/mh-struct-on/timeline.png` | `384ad19b…7a701` |
| SVG Before/After pair | gist [`608508fc`](https://gist.github.com/Open-Cake/608508fc9bbd88f322dc4286bdd796f4)（local `/tmp/round9_structure_pair.svg`，157,175 B） | `90b0f9f9…5bb6c` |
| pilot quality json | `…/step-cache-20261106/runs/quality-composition-en-512x512.json` | `ac353e32…aa07b` |
| pilot semantic json | `…/runs/semantic-composition-en-512x512.json` | `49bca81b…bc2f9` |

## 15. 未测项与风险（诚实边界）

- **未测**：1024×576 配对（F2 未过 → 按预算不执行）；poster-zh seed 43 四例质量（同上；位级等价已在 3 种 workload 上证实）；A007 四例中未测 3 例；`guidance≠1`（target 声明 guidance=1）；跨 step modulation 表（预价 ≤15 ms，未选）；CB 间隙 / VAE 尾方向（候选池未选，留作后续轮）。
- **A/A 分辨率**：本机 round 约定 2×2 fresh-process 配对，经验噪声带 ±1%（#175/#183）；未做 `admission_power.py` 校准（非 block 判据任务）；结构臂为 analysis-only，无统计判据。**这是已知的方法学边界**——故 F2 门槛设为 ≥1.0%（≈2 s）以越过噪声；pair2 +0.003% 说明分辨率在该时刻更好，但不能外推。
- **CI 状态（交付环境）**：`smoke` 与 `issue-contract` workflow 在近期 round 分支于 **0 steps** 即失败（runner infra，#189/#187/#185/#183 同模式）；PR `mergeStateStatus=UNSTABLE`、`mergeable=MERGEABLE`（无 required-check 阻断；#175 在同模式下已合并）。**本轮 PR #196 实跑**：[`smoke` run 42181212479](https://github.com/qhy991/EngineTailor/actions/runs/42181212479) fail 3 s、[`issue-contract` run 42181210412](https://github.com/qhy991/EngineTailor/actions/runs/42181210412) fail 2 s，两 run 的 `jobs[].steps = []`（**0 steps，无任何 step 执行**），与上述 runner infra 模式一致。**#194 为 owner 自选轮 issue，未含 CONTRIBUTING 的 Blocks/Blocked by 段**（#188/#190/#191/#195 同）→ `issue-contract` 若能运行将因该段缺失失败；非本 PR 引入，如实记录，PR body 照惯例只声明 `Issue: #194`。
- **Risk**：本票 measure.py 含 step-cache 观测器（与 #195 等价代码并存）→ 合并顺序冲突时以 #195 版本为准；host 与 #195 交替持锁，perf 臂间 baseline 漂移 +0.963% 已记录。
- **Rollback**：`--candidate none`（默认）即回 upstream `_image_forward`；候选无持久源码面（monkey patch，仅装在进程内）。

---

**Conclusion**：e2e — 512×512 paired AB/BA process geomean **+0.378%**（候选更慢；两对 +0.755% / +0.003%，均未为正且远低于 +1.0% 门槛）；generate geomean +0.366%；RGB 全臂位级一致、device peak 5.81 GB 恒定、twins=0。F1/F3 通过、F2 **FAIL** → **STOP**（机制：整步 `mx.compile` 已消解共享 modulation 重复元素级运算 → A/A，推断；pair2 极紧 A/A 支持该解释）。Step-cache 512 试点（process geomean −23.09%、reviewed-tolerance-v1 数值四门过、Vision 语义代理 pass）作为独立早期交叉验证移交 #195。源码标注 `archive_only`；结论与 recipe transfer 随 PR 归档到 `main`，原始 trace / receipts / PNG 留在本地 run archive（`docs/ARCHIVE.md`）。
