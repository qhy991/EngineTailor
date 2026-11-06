---
slug: qwen-image21-round10-step-cache-teacache-20261106
round: 10
issue: https://github.com/qhy991/EngineTailor/issues/195
pr: https://github.com/qhy991/EngineTailor/pull/197
branch: agent/step-cache-teacache-20b3a71e1ad2
base_commit: 09eaaec
candidate_commit: 624476e11774b19d53d3e8f43605227b1a3a7e50
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 + 1024x576, 40 steps, guidance 1, linear, low_ram, seeds 42/43 (composition-en/poster-zh)
lever: mflux --step-cache-ratio (TeaCache-style step reuse; ratio ladder 0.25 / 0.5 + 0.01 control); runtime default --step-cache-ratio 0.25 with QWENIMG_STEP_CACHE_RATIO=0 rollback to stock (owner override)
verdict: KEEP
effect: KEEP (owner override, default r=0.25): paired AB/BA process -24.39% geomean @512x512 / -24.36% @1024x576; runtime default --step-cache-ratio 0.25 with QWENIMG_STEP_CACHE_RATIO=0 rollback to stock; four-case five-dim review 3/4 with a documented known limitation (poster-zh-1024x576 localized artifacts hottest 12.74>8, top1% diff-energy 0.856, baseline-validated) accepted by owner override; r=0.5 upper-bound only -47.11% / -48.28% but 0/4, never the default; r=0.01 zero-skip control +0.03%
archive_only: false
summary: Owner override (issue #195 comment 6681781739) makes TeaCache-style step-cache r=0.25 the Qwen-Image 2.1 / M4 runtime default with QWENIMG_STEP_CACHE_RATIO=0 rollback to stock; paired AB/BA trace-OFF process -24.39% @512x512 / -24.36% @1024x576 (r=0.5 upper bound -47.11% / -48.28%, 0/4, never default); four-case five-dim review 3/4 at 0.25 with poster-zh-1024x576 localized artifact (hottest 12.74>8, top1% diff-energy 0.856, baseline-validated) recorded as known limitation; 0.01 zero-skip control +0.03%; device peak flat; same-recorder 10-step structure window -14.86% / GPU busy -17.69% with reused:true on exactly 2 steps (integrity strict item FAIL on foreign-subsystem signpost rows, disclosed); trusted exact-only collector/gate untouched; tests 13/13, smoke FAIL pre-existing mlx_lm dead import
started_utc: 2026-11-06T05:50:54Z
finished_utc: 2026-11-06T10:03:57Z
skills:
  - enginetailor-acceptance
  - enginetailor-measurement-design
  - enginetailor-profiling
  - metal-profile-report
  - enginetailor-engine-design
recipes:
  - written: step-reuse-skips-transformer-forwards-with-near-linear-latency-gain (WIN); step-reuse-ratio-needs-per-tier-semantic-review (CONDITIONAL)
  - consulted:
      - semantic-review-catches-what-numeric-gate-passes (held: full-output semantic review + off-switch control)
      - chunked-prefill-bf16-tiling-breaks-bit-exactness (held: pre-register tolerance protocol)
      - mlx-lazy-node-construction-is-not-submission (held: mx.eval boundary)
      - mlx-first-eval-window-rusage-before-compile (held: first-eval page faults)
      - qmm-bm64-doubles-weight-tile-reuse (scope: same target, separate branch, not in baseline)
raw_evidence: local (experiments/qwen-image21-step-cache-20261106/runs/, gitignored)
---

# Round 10 — step-cache / TeaCache ratio scan（A007 reviewed-tolerance-v1）

> 状态：**终态 `KEEP`**（owner override 默认 `r=0.25`；F1–F5 完成）。本文件的
> 静态部分（机制、协议、装置、判据）在首个有效候选臂之前冻结；所有数字表已回填。
> 已知限制（poster-zh-1024x576 局域化伪影）按 owner 要求完整记录于 §5.3 / §10 与 PR。

## 1. 结论

**`KEEP`（owner override，默认 `r=0.25`，运行时集成，PR 非 `archive_only`）**

- **Owner override（质量口径，issue #195 comment 6681781739，2026-11-06）**：
  接受 0.25 档并**默认启用**，**覆盖本轮 STOP 判定**。依据：两分辨率配对收益
  稳定（512×512 −24.39%、1024×576 −24.36%）；A007 四例 3/4 PASS 且 owner 已
  独立接受 512 视觉质量；0.01 零跳步对照 +0.03%（检测器无假阳性）；poster-1024
  stock 臂与冻结 PNG 逐像素一致（失败确由 lever 引起，非基线漂移）。
- **已知限制（owner 要求不得隐去）**：`poster-zh-1024x576` 存在**局域化伪影**——
  hottest 32×32 **12.74 > 8** 阈值、top1% 差异能量 **0.856**；文字 / 主体 /
  构图 / 崩坏四维均过，SSIM 0.9975、PSNR 41.94 "看起来 fine" 但被伪影检测器
  抓到。这是**已记录的已知风险**（非"未测"）；1024 文字密集图若出现质量投诉，
  **先用回滚开关关闭**：`QWENIMG_STEP_CACHE_RATIO=0`（或 `--step-cache-ratio 0`）。
- **性能（`F2` PASS）**：40 步 fresh process，trace-OFF 配对 AB/BA（双 Metal 锁）：
  - `r=0.25`（跳 10/40）：process **−24.39%** geomean @512×512、
    **−24.36%** @1024×576（`gen` −24.80% / −24.58%）。
  - `r=0.5`（跳 20/40，仅对照/上界，**从不设默认**）：**−47.11%** @512、
    **−48.28%** @1024（`gen` −47.72% / −48.55%）。
  - `r=0.01` control（0 步）：**+0.03%** → 固定 setup 可忽略（`F4` PASS）。
- **质量（`F1`，rubric FAIL → owner override 接受 0.25 档）**：`r=0.25` → 3/4
  PASS，唯一失败为 poster-zh-1024x576 伪影（见上"已知限制"）；`r=0.5` → 0/4
  PASS（伪影 hottest 24.75–116.55）→ 该档不作默认。详见 §5。
- **资源（`F3` PASS）**：device peak Δ <0.6%；候选 maxRSS 落在 off 组方差内。
- **结构（`F5`，机制读出成立）**：10 步 trace-ON before/after（§8）——request
  window **59.10 → 50.32 s（−14.86%）**、GPU busy **50.89 → 41.89 s
  （−17.69%）**、eval 阶段 **−18.45%**，Chrome trace `denoise_step_04/05`
  带 `reused:true`（= `round(0.25×10)`）；残余空泡绝对值持平（~5.8 s）→
  占比 10.3 → 12.1% 上升。共享 harness integrity 严格项 FAIL（外进程
  signpost 行，唯一失败项，已披露）。
- **集成与回滚**：装置保留 `generate.py` 作为运行时入口——默认 0.25（env
  未设）、`--step-cache-ratio` / `$QWENIMG_STEP_CACHE_RATIO` 覆盖、
  `0`/`off`/`none` → stock，**两通道均经 fresh-process 实证 RGB**
  （默认 `33cf2be0` == 测量候选；env=0 `dc515400` == 冻结 stock）。trusted
  exact-only `collector.py`/`gate.py` 未改动（`SETTINGS` 仍
  `step_cache_ratio: None`，bit-exact 参考路径不变）。

## 2. 目标、工作负载与候选

| 项 | 值 |
| --- | --- |
| Target | `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` |
| Host | Mac mini M4 16 GB；MLX 0.32.3 / mflux 0.22.0；`/tmp/qwenane313/bin/python` |
| Snapshot | `.../models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880...` |
| Baseline / rollback | `--step-cache-ratio` omitted (`None`) — 未改动的 upstream denoise 循环 |
| Candidate | `--step-cache-ratio 0.25` 与 `0.5`（独立评估）；`0.01` 为 no-op control |
| Quality suite | A007 四例：composition-en / poster-zh × 512×512 / 1024×576（prompt/seed 与 `fc25/protocol.json` 逐字节核对一致） |
| Policy | owner 裁定 **reviewed-tolerance-v1**（#167/#169/#170）：bit-exact 门禁不适用；任一例语义回退或不确定 → STOP。**最终口径**：owner override（comment 6681781739）接受 0.25 档并默认启用，覆盖本轮 STOP；`0.5` 档仍按原规则不作默认 |

装置位于 `experiments/qwen-image21-step-cache-20261106/`（README 为复现入口）；
`measure.py` 的 StepCache 观测与 `crosscheck.py --expected-rgb` 修复位于
`experiments/qwen-image21-timeline-m4-20261105/`。

## 3. 机制（测量前冻结，源码：mflux 0.22.0）

`StepCache.for_run` 在 run 开始时用 `transformer.time_text_embed` 对全部 sigma
**一次批量评估**得到 per-step 信号，按相邻步信号变化升序，在首末
`PROTECTED_FRACTION=0.1` 保护区之外选 `round(ratio × steps)` 个变化最小的步
（`MIN_STEPS=10`，短 run 不跳）。被选中的步不调用 transformer，复用上一步
guidance 后的 `noise`；scheduler 仍走一步，`mx.eval(latents)` 仍执行。

被删的是 transformer 前向。#175 实测 transformer = generate 的 **95.4%**
（40 步、每步 4,834 ms），故节省上界 ≈ `ratio × 95.4% × generate`，成本为每进程
一次批量信号评估（control 实测 **7.1 ms**）与复用 bookkeeping。

40 步时：`round(0.25×40)=10` 跳过（25%）、`round(0.5×40)=20`（50%）；
10 步结构臂：`round(0.25×10)=2`（banker's rounding）、`round(0.5×10)=5`。
跳过集由 (steps, ratio) 确定且与分辨率无关（信号只依赖 schedule），回执中
逐 t 记录 `skip_steps` / `reuse_hits` 可复算。

## 4. 协议与判据（测量前冻结）

### 4.1 质量（F1，reviewed-tolerance-v1）

四例 stock vs 候选逐例报 `max|Δpixel|`、`relerr L2`，附 SSIM/PSNR/changed%/
`|Δ|≥32` fraction（SSIM per owner 为可选证据，不作独立硬门；用于语义判断）。
逐例语义复核五维：**文字 / 主体 / 构图 / 伪影 / 崩坏**，verdict + 理由。

**本 session 的 worker 模型无 image input**（`read_image` 报
`model "naive-n0.5-flash" does not declare image input`，子代理同样失败），故
视觉复核以 macOS Vision 的客观语义证据 + diff 结构分析代替直接目视：
`vision_semantics.py` 驱动 Swift 工具产出 OCR（中英）、ImageNet 分类 top-10、
**图像 feature print（768-d 深度嵌入，官方 `computeDistance`）**、前景实例掩码、
attention 显著图与 salient boxes、美学分数（含 utility 标签），两臂对比；
`compare_quality.py` 给出像素度量与标注 side-by-side / 检查 crop。这一限制在
结论中如实标注；任何维度证据不足且像素证据亦不明确 → **不确定 → 不通过**。

**冻结判据（semantic-five-dim-v1，首个有效候选臂之前冻结）**
——`vision_semantics.py:evaluate_rubric` 实现，阈值在
`evidence/SEMANTIC_CALIBRATION.json`（8 控制全中）：

| 维度 | 规则 | 校准依据（frozen comp-512 stock vs 扰动控制） |
| --- | --- | --- |
| 文字 | OCR 全文归一化相等 **且** 逐行相等 **且** 候选含 prompt 要求文字（poster: `今日咖啡`+`COFFEE`；composition 无要求、不得新增文字） | A/A=PASS；poster stock OCR 恰好读出两处要求文字 |
| 主体 | feature print 官方距离 **≤ 0.25** | 干净簇 0.029–0.091（1-px shift / mild blur）vs 退化簇 0.533–0.593（blur-1 / JPEG-q70 / downsample-2），6× 缺口取中 |
| 构图 | 前景掩码 IoU **≥ 0.85** 且 显著图 Pearson **≥ 0.90** | 非主体变化控制 ≥0.985/0.993；语义负控制 0.183/0.684 |
| 伪影 | 最热 32×32 窗口 mean\|Δ\| **≤ 8** 且 HF 能量比 **∈ [0.60, 1.40]** | 干净 0.98 / 1.026、mild blur 4.35 / 0.702；退化 shift 40.2、blur-1 20.4、JPEG 16.3、downsample 26.2；HF blur-1 0.123、downsample 0.077 |
| 崩坏 | SSIM **≥ 0.90** 且 无 utility False→True 翻转 且 美学分差 **≥ −0.08** | 校准最小 SSIM 为 1-px shift 0.942；JPEG 美学 −0.100 |

决策：五维全过 → 该例 PASS；任一维不过 → FAIL；缺失证据且其余证据无法
裁定 → UNCERTAIN → FAIL（owner 裁定）。**四例全 PASS 才 F1 PASS**。
`diff_energy_top1pct_share` 仅作描述：mild blur（PSNR 48.4 / SSIM 0.9993）
该值已 0.56（diff 集中于边缘），不能分离通过/失败，故未入选硬规则。

### 4.2 性能（F2）

trace-OFF、fresh process、40 步配对 **AB/BA**（`off-a → cand-a` 为 pair A、
`cand-b → off-b` 为 pair B）。512×512 两对 `process_seconds` 必须**都为正**；
1024×576 至少一对且逐例无回退。每臂报实测跳过率（hits / selected）。

### 4.3 资源（F3）

peak RSS、MLX device peak、swap 增量相对 baseline 不恶化（16 GB guard）。

### 4.4 门控（F4）

control（ratio 0.01）与 baseline 差异须落在噪声内，否则装置有偏 → STOP。
每臂前取 twin/contention 快照；本 host 另一 ticket checkout
（`.../elementwise-fusion-cef461deb204`）使用**同一对 Metal 锁**跑自己的
测量，故快照会记到排队中的对方进程。判定口径：锁串行保证**无 GPU 时间重叠**
（两侧均经 `orchestrate.lock_run` / `lock_measure.py` 持锁；pair 内
between-arms 快照在本 session 持锁期间采样，若出现对方 *active* measure.py
即为锁旁路 → 该臂作废）。pair 作为原子单位运行，使 AB/BA 的 A/B 相邻、
不受对方臂插入影响；pair 之间允许交错，由 AB/BA 双序吸收漂移。

### 4.5 结构（F5）

同一 recorder 的 trace-ON before/after，10 步（`MIN_STEPS=10` ⇒ 8 步会跳 0 步），
各配一个 trace-OFF 10 步 A/A 臂，`analyze_all.sh` 用该臂自身 RGB 作
`EXPECTED_RGB`。须读出：被删 transformer 窗口、对应 eval 缩短、GPU busy 下降、
window / 阶段和 / GPU busy% / bubble、PNG、一句机制。

## 5. 质量结果（A007，`analyze_quality.py` 驱动，八格回填）

判据（owner 裁定 `reviewed-tolerance-v1` + 随附边界）：`semantic-five-dim-v1`
五维逐例（文字/主体/构图/伪影/崩坏），**4/4 PASS 才算该档 F1 PASS**；
数字列（max|Δ|/relerr/SSIM/PSNR/changed%/|Δ|≥32）为**参考列**，不替代五维判定；
`不确定 = 不通过`。基线先验：poster-1024 stock 臂复现冻结 PNG，RGB
`7e81a6fd…` 逐像素一致（max|Δ|=0，changed 0.00%）→ 失败归因于 lever 而非基线漂移。
复核者限制：worker 模型无图像输入，五维判定基于 Vision 客观证据 + 校准后的
diff 结构（见 §11 / `reviewer_limitation`），非直读像素。

### 5.1 参考列（像素指标）

| case | ratio | max\|Δpix\| | relerr | SSIM | PSNR | changed% | \|Δ\|≥32% | 语义总verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `composition-en-512x512` | 0.25 | 50 | 0.00726 | 0.9972 | 45.29 | 54.20% | 0.0195% | **PASS** |
| `composition-en-512x512` | 0.5 | 123 | 0.02472 | 0.9818 | 34.65 | 84.12% | 0.584% | **FAIL** |
| `poster-zh-512x512` | 0.25 | 56 | 0.00526 | 0.9976 | 46.29 | 48.25% | 0.013% | **PASS** |
| `poster-zh-512x512` | 0.5 | 176 | 0.02306 | 0.9872 | 33.45 | 82.41% | 0.623% | **FAIL** |
| `composition-en-1024x576` | 0.25 | 37 | 0.00490 | 0.9972 | 48.83 | 59.42% | 0.000% | **PASS** |
| `composition-en-1024x576` | 0.5 | 140 | 0.02557 | 0.9825 | 34.48 | 96.79% | 0.465% | **FAIL** |
| `poster-zh-1024x576` | 0.25 | 182 | 0.00878 | 0.9975 | 41.94 | 34.66% | 0.092% | **FAIL** |
| `poster-zh-1024x576` | 0.5 | 251 | 0.05800 | 0.9655 | 25.54 | 95.43% | 1.714% | **FAIL** |

### 5.2 五维逐例 verdict + 理由

`✓`=PASS，`✗`=FAIL（列序：文字 / 主体 / 构图 / 伪影 / 崩坏）：

| case | ratio | 文字 | 主体 | 构图 | 伪影 | 崩坏 | 总verdict | 五维理由（失败维优先） |
| --- | ---: | :-: | :-: | :-: | :-: | :-: | --- | --- |
| `composition-en-512x512` | 0.25 | ✓ | ✓ | ✓ | ✓ | ✓ | **PASS** | 全维过：OCR 全等；fp 0.027≤0.25；fgIoU 0.9986≥0.85、saliency 0.9998≥0.90；hottest 7.97≤8（**裕量 0.03**）、HF 0.952∈[0.6,1.4]；SSIM 0.9972≥0.90、美学 Δ−0.002≥−0.08、无 utility flip。owner 已独立接受该档 512 视觉质量 |
| `composition-en-512x512` | 0.5 | ✓ | ✓ | ✓ | **✗** | ✓ | **FAIL** | 伪影 FAIL：hottest 28.51>8（≈1-px-shift 控制 16.31 的 1.75×）；HF 0.788 仍合格。其余四维过（fp 0.083、fgIoU 0.995、saliency 0.999、SSIM 0.9818、美学 Δ+0.058） |
| `poster-zh-512x512` | 0.25 | ✓ | ✓ | ✓ | ✓ | ✓ | **PASS** | 全维过：OCR 全等且「今日咖啡」「COFFEE」均在；fp 0.030；fgIoU 0.9991、saliency 0.9994；hottest 5.57≤8、HF 0.984；SSIM 0.9976、美学 Δ−0.002 |
| `poster-zh-512x512` | 0.5 | ✓ | ✓ | ✓ | **✗** | ✓ | **FAIL** | 伪影 FAIL：hottest 24.75>8；文字（含两段必现文本）/主体（fp 0.102）/构图（fgIoU 0.995、saliency 0.995）/崩坏（SSIM 0.987、美学 Δ+0.023）均过 |
| `composition-en-1024x576` | 0.25 | ✓ | ✓ | ✓ | ✓ | ✓ | **PASS** | 全维过：OCR 全等；fp 0.021；fgIoU 0.9991、saliency 0.9999；hottest 5.27≤8、HF 0.964、top1% 能量 0.324（弥散）；SSIM 0.9972、美学 Δ+0.008 |
| `composition-en-1024x576` | 0.5 | ✓ | ✓ | ✓ | **✗** | ✓ | **FAIL** | 伪影 FAIL：hottest 27.87>8；其余四维过（fp 0.116、fgIoU 0.992、saliency 0.998、SSIM 0.9825、美学 Δ−0.024） |
| `poster-zh-1024x576` | 0.25 | ✓ | ✓ | ✓ | **✗** | ✓ | **FAIL** | **伪影 FAIL：hottest 12.74>8**（校准 gap 4.35 mild-blur – 16.31 1-px-shift 之内，`不确定=不通过`）；top1% diff-energy share 0.856 → 高度局域化；**SSIM 0.9975 / PSNR 41.94 / relerr 0.0088 全部「fine」仍漏报**；基线已验证（stock==冻结，max\|Δ\|=0）。文字（OCR 全等、两段必现文本在）/主体（fp 0.063）/构图（fgIoU 0.998、saliency 0.999）/崩坏（SSIM 0.997、美学 Δ+0.021）均过 |
| `poster-zh-1024x576` | 0.5 | ✓ | ✓ | ✓ | **✗** | ✓ | **FAIL** | 伪影 FAIL：hottest 116.55≫8（14.6×阈值）；且主体 fp 0.205、构图 fgIoU 0.943 已贴近各自阈值（0.25 / 0.85），SSIM 0.9655；文字仍全等 |

### 5.3 F1 结论（rubric 判定 → owner override 最终口径）

- **`r=0.25`：3/4 PASS，1 FAIL（poster-zh-1024x576 伪影）→ rubric F1 FAIL。**
- **`r=0.5`：0/4 PASS → rubric F1 FAIL。**
- **Owner override（最终口径）**：owner 于 issue #195 comment 6681781739 接受
  0.25 档并**默认启用**，**覆盖本轮 STOP 判定**；唯一失败例的局域化伪影
  （hottest 12.74>8、top1% 能量 0.856，其余四维全过）记为**已知限制**写入
  RESULT §1 / §10 与 PR，回滚开关为该风险的处置路径。Worker 未放宽标尺、未改
  校准（`semantic-five-dim-v1` 8/8 控制的 admission power 不变；recalibration
  仍是 owner 行为）；override 的依据见 §1。
- `r=0.5` 按边界规则**从不设默认**（0/4 PASS），仅作对照/上界。
- 完整逐格证据（`fp_distance`/`foreground_iou`/`saliency_pearson`/`hottest_window`/
  `hf_ratio`/`diff_energy_top1pct_share`/`ssim`/`aesthetics_delta` + OCR 明细）
  见 `evidence/QUALITY_SUMMARY.json` 与 `evidence/vision-*.json`。

## 6. 性能结果（`r=0.25` 默认档 + `r=0.5` 对照/上界档）

### 6.1 512×512 AB/BA（`r=0.25`，已完成，`VERIFY PASS`）

| pair | order | arm | gen s | Δ gen | process s | Δ process | skip/hits | RGB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| AB (A) | 1 baseline | `perf-off-40-512-a` | 202.587 | — | 205.087 | — | 0/0 | `dc515400…` |
| AB (A) | 2 candidate | `perf-sc025-40-512-a` | 154.965 | **−23.51%** | 157.495 | **−23.21%** | 10/10 | `33cf2be0…` |
| BA (B) | 1 baseline | `perf-off-40-512-b` | 206.031 | — | 208.603 | — | 0/0 | `dc515400…` |
| BA (B) | 2 candidate | `perf-sc025-40-512-b` | 152.319 | **−26.07%** | 155.285 | **−25.56%** | 10/10 | `33cf2be0…` |

- **几何均值：`gen −24.80%`，`process −24.39%`**；两个顺序差值均为负、无方向反转。
- **`F2` → PASS@512**。两臂 `skip set` 两次独立进程一致
  （`[8,9,15,16,17,18,20,21,22,27]`，保护区 4 步内未选），`hits==selected==10`；
  skipped `eval 0.2–1.0 ms` vs computed `4,575–4,960 ms`。
- **确定性**：`sc025-a` 与 `sc025-b` RGB 逐位相同；两支 off 均等于冻结 stock RGB
  （`dc515400…`）。`off` 四臂 process 极差 3.5 s（1.7%，`205.1–208.6`），候选
  落在该噪声带之外（margin ≈ 12σ）。

### 6.2 1024×576 AB/BA（已完成，`VERIFY PASS`）

Δ 一律 = 候选 ÷ 同 pair baseline − 1（与运行顺序无关）。

| pair | order | arm | gen s | Δ gen | process s | Δ process | skip/hits | RGB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| AB (E) | 1 baseline | `perf-off-40-1024-e` | 477.583 | — | 480.215 | — | 0/0 | `eeefde9f…`（=冻结 stock） |
| AB (E) | 2 candidate | `perf-sc025-40-1024-e` | 361.140 | **−24.38%** | 363.748 | **−24.25%** | 10/10 | `d9534f86…` |
| BA (F) | 1 candidate | `perf-sc025-40-1024-f` | 359.077 | **−24.78%** | 362.552 | **−24.47%** | 10/10 | `d9534f86…` |
| BA (F) | 2 baseline | `perf-off-40-1024-f` | 477.395 | — | 480.033 | — | 0/0 | `eeefde9f…` |

- **几何均值：`gen −24.58%`，`process −24.36%`**；两个顺序差值均为负、无方向反转
  → **`F2` → PASS@1024**，与 512×512（−24.39%）同量级。
- **确定性**：两支候选 RGB 逐位相同（`d9534f86…`），两支 off 均等于冻结
  `eeefde9f…`；候选 process 极差 1.2 s（0.3%），off 极差 0.2 s（<0.1%）。
- 跳步集与 512 相同（`[8,9,15,16,17,18,20,21,22,27]`，resolution-independent），
  `hits==selected==10`，`setup=10.4 ms`。
- **锁串行实证（twin/contention）**：pair F 启动（15:43:14）时另一会话的
  1024×1024 `r=0.25` 40 步生成（`/tmp/gen_uni.py`，同样经
  `orchestrate.lock_run` 双锁）先抢到锁；pair F 的 `lock_run` **阻塞等待约 17 min**
  （`lsof`：外部树持两锁 fd，我方 lock_run 无锁 fd），随后两臂**背靠背**运行。
  即不同测量之间被锁严格串行、同一 AB/BA bracket 内无第三方插入；
  `off-f/contention-before` 与 `contention-after` 两份快照括住该 pair。
  E 的两臂在外部 arm 启动前已完成，无测量污染。

### 6.3 control 与噪声

已完成（valid control，ratio=0.01，skip=0，RGB=frozen）：

| arm | generate s | process s | setup ms | note |
| --- | --- | --- | --- | --- |
| control (valid) | 202.8441 | 205.3261 | 7.139 | skip=0，RGB=`dc515400`（位级一致） |
| off baseline2 | 202.7898 | 205.381 | 0.006 | ratio=None 短路 |
| off pilot | 204.9385 | 207.4848 | — | 同上 |

control − baseline2 = generate **+0.0543 s (+0.027%)** / process **−0.055 s**，
落在噪声内（三支 off-equivalent run process 极差 2.7 s ≈ 1.3%）→ **F4 PASS**。

装置插曲（已修）：首个 sc025 臂因 `generate_image(step_cache_ratio=None)`
硬编码未把 CLI ratio 传入 mflux，StepCache 实际 inactive，被 step-cache
hygiene gate 拒收（`skip_count=0` < 1，无 receipt）；改为
`step_cache_ratio=args.step_cache_ratio` 后重测。control 曾同样失效（pre-plumb
臂重命名为 `perf-control-40-512-preplumb` 仅作历史）。该 gate 正是为防
“no-op 候选被记成测量”而设，此处证明其生效。

### 6.4 `r=0.5` 对照/上界档（trace-OFF AB/BA）

按边界：**0.5 从不设为默认**；其质量结论独立于 0.25，
只影响「是否作为可选档位上报并请 owner 二次确认」。

| pair | order | arm | gen s | Δ gen | process s | Δ process | skip/hits | RGB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| AB (C) | 1 baseline | `perf-off-40-512-c` | 201.632 | — | 204.112 | — | 0/0 | `dc515400…` |
| AB (C) | 2 candidate | `perf-sc050-40-512-c` | 106.184 | **−47.34%** | 108.741 | **−46.72%** | 20/20 | `79afb9d5…` |
| BA (D) | 1 candidate | `perf-sc050-40-512-d` | 106.560 | **−48.09%** | 109.129 | **−47.49%** | 20/20 | `79afb9d5…` |
| BA (D) | 2 baseline | `perf-off-40-512-d` | 205.293 | — | 207.834 | — | 0/0 | `dc515400…` |

**512×512 `r=0.5` geomean：`gen −47.72%`，`process −47.11%`**；两序差值均为负，
候选 RGB 逐位相同（`79afb9d5…`）→ 性能 `F2` PASS@512@0.5。

| pair | order | arm | gen s | Δ gen | process s | Δ process | skip/hits | RGB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| AB (G) | 1 baseline | `perf-off-40-1024-g` | 474.367 | — | 476.975 | — | 0/0 | `eeefde9f…` |
| AB (G) | 2 candidate | `perf-sc050-40-1024-g` | 244.342 | **−48.49%** | 246.995 | **−48.22%** | 20/20 | `1779b05d…` |
| BA (H) | 1 candidate | `perf-sc050-40-1024-h` | 245.229 | **−48.60%** | 247.833 | **−48.34%** | 20/20 | `1779b05d…` |
| BA (H) | 2 baseline | `perf-off-40-1024-h` | 477.101 | — | 479.736 | — | 0/0 | `eeefde9f…` |

**1024×576 `r=0.5` geomean：`gen −48.55%`，`process −48.28%`**；两序差值均为负，
`off-h` 逐像素复现冻结 stock（`eeefde9f…`）→ `F2` PASS@1024@0.5。
两分辨率候选 RGB 均在组内逐位相同（`1779b05d…` @1024、`79afb9d5…` @512），
skip 均 `20/20`。**两档性能结论：0.25 → −24.4%；0.5 → −47~−48%
（约为 0.25 的两倍，与「跳步数翻倍」线性一致）。**两分辨率候选 RGB 均在组内逐位相同
（`1779b05d…` @1024、`79afb9d5…` @512），skip 均 `20/20`。

## 7. 资源（`r=0.25` / `r=0.5`，512×512 + 1024×576）

512×512 `r=0.25` 逐臂：

| arm | `mlx_peak_bytes` | `max_rss_bytes` | per-step RSS (denoise) | swap Δ MB |
| --- | ---: | ---: | ---: | ---: |
| `off-a` | 5.810e9 | 4.628e9 | ~3.97–4.00e9 | 0 |
| `sc025-a` | 5.845e9 | 5.105e9 | ~4.06–4.10e9 | 0 |
| `off-b` | 5.845e9 | 5.455e9 | ~3.97–4.02e9 | −56 |
| `sc025-b` | 5.810e9 | 5.105e9 | ~4.06–4.10e9 | −24 |

- **device peak（`mlx_peak_bytes`）**：
  - 512×512：off / `r=0.25` / `r=0.5` 全部落在
    `{5.810e9, 5.845e9}`（组内 spread 0.61%，与档位无关）。
  - 1024×576：**全部 16 臂恒为 5.988e9**（0.00% spread）。
  → 跳步复用只重用既有张量、不新增分配，**device 峰值与档位、分辨率内均无回退**。
- **`max_rss_bytes`（`getrusage().ru_maxrss`，authoritative）**：512 off 自身
  4.628→5.455e9（+17.9%），候选 `r=0.25` 5.105e9、`r=0.5` 5.40–5.45e9
  （均落在 off 区间内）；1024 各臂 5.36–5.46e9。即 RSS 波动由 OS/环境主导，
  **不能归因于候选**；device peak 占 16 GB ≈ 37%，余量充足。
- **swap**：512 各臂 Δ ∈ {0, −24, −56} MB（无候选引发的增长，系统在回收）；
  例外 `sc025-f`（1024）Δ = **−10.9 GB**，系该臂启动时系统回收了此前
  `/tmp/gen_uni.py` 外部臂留下的 swap 压力（§6.2 同一锁等待事件），
  该臂耗时仍与 `sc025-e` 差 0.3%，无可观测拖慢。
- **`F3` → PASS**（两分辨率 × 两档：device 峰值持平，RSS 差在 baseline 方差内）。
- per-step `rss` 采样：t=0 记为 `4294967295`（`vm_size_t` 边界，采样早于首次
  eval），denoise 段数值有效。

## 8. 结构（timeline）（F5，trace-ON 10 步 before/after）

同一 recorder、同 snapshot、同 signer、10 步、同一 lock 会话序列；`EXPECTED_RGB`
各取自身 trace-OFF 10 步 A/A 臂（`struct-*-10-traceoff`）的 RGB，两臂
`rgb_matches_expected: true`。GPU 口径 = xctrace Metal System Trace
**depth-0 合并包络**（不叠加 depth-1）；signpost 窗口 = 按本实验
subsystem 过滤后的 request 区间。

| 指标（request 包络） | Before baseline（`struct-off-10-traceon`） | After candidate（`struct-sc025-10-traceon`） |
| --- | --- | --- |
| window (ms，GPU 行口径 / signpost request) | 59,098.330 / 59,174.978 | 50,318.838 / 50,404.007（Δ −8,779.5 ms，**−14.86%**） |
| GPU busy (ms / %) | 50,891.849 / 86.114% | 41,890.632 / 83.250%（Δ −9,001.2 ms，**−17.69%**） |
| true bubble（10 ms 桶 %） | 10.316% | 12.107%（+1.79 pp；`none` 绝对值 5,838.5 → 5,750.5 ms 持平） |
| exact: gpu_only / engine_only / both / none (ms) | 50,760.651 / 0 / 0 / 5,838.491 | 41,746.845 / 0 / 0 / 5,750.517 |
| eval 阶段 GPU busy (ms / %) | 48,956.632 / 90.123%（window 54,321.931） | 39,924.910 / 88.329%（window 45,200.404；Δ −9,031.7 ms，**−18.45%**） |
| step 阶段（scheduler + `mx.eval`）window | 6,953.0 ms | 6,921.0 ms（持平：跳步仍付 scheduler 代价） |
| text_cache 阶段 window / GPU busy (ms) | 6,901.807 / 1,670.811 | 6,879.926 / 1,721.956（持平：一次性 signal eval setup） |
| 两引擎 overlap | N/A（`ane_spans` 0，纯 GPU） | N/A（同） |
| skipped-step 读出（`reused`） | 0 | **2**：Chrome trace `denoise_step_04/05` args `reused:true` = `round(0.25×10)`；os_signpost 侧无独立 `reused` kind，跳步集另见 receipt `step_cache.skip_steps=[4,5]` / `reuse_hits=2` |
| PNG | `evidence/round10_structure_pair.svg`（gist wrapper） | 同一 wrapper |
| integrity（共享 harness gate） | **FAIL**：唯一失败项 = 34,225 行其他 subsystem 的系统 signpost（`com.apple.coreanimation` / `com.apple.Metal.AGXSignposts`）；`xctrace exit=0`、`target exit=0`、receipt `complete`、window ≥95% `generate`（104.415%）、RGB A/A、depth-0 GPU rows、request signpost 均 PASS | **FAIL**：唯一失败项 = 29,810 行同类系统 signpost；其余检查同 PASS（window 105.940%） |

一句机制：被选中的 `round(0.25×10)=2` 步（`denoise_step_04/05`，
`reused:true`）不调用 transformer → eval 阶段 GPU busy 48.96 → 39.92 s
（−18.45%）、其 window 54.32 → 45.20 s，request 包络 59.10 → 50.32 s
（−14.86%）；跳步的 scheduler + `mx.eval(latents)` 仍跑（step 阶段
6,953 → 6,921 ms 持平），signal 的一次性 batched eval + `.tolist()` 是
固定 setup（text_cache 6.90 → 6.88 s 持平）。因此残余 GPU 空泡的**绝对值**
不变（`none` 5,838.5 → 5,750.5 ms），在更短的窗口里占比反而上升
（10.32 → 12.11%）——window 缩短来自被删除的 transformer forward，
不是来自填补 bubble。trace-ON 只作结构/机制读出；延迟数字一律取 §6 的
trace-OFF 配对。共享 harness 的严格 integrity gate 因系统导出捕获到
其他 subsystem 的 signpost 行判 FAIL（`parse_signposts.py` 在计算前已按
subsystem 过滤，本节所有数字只来自本实验 subsystem；GPU composition
亦显示记录窗内 other-process GPU busy ~20 s）——该失败项如实记录，未改
gate、未改标尺。

## 9. Falsifier 处置（终态）

| falsifier | ratio 0.25（默认集成档） | ratio 0.5（对照/上界，非默认） |
| --- | --- | --- |
| F1 质量（A007 语义） | **rubric FAIL 3/4 → owner override 接受**：poster-zh-1024x576 伪影 hottest 12.74>8、top1% 能量 0.856（基线已验证）→ 记为**已知限制**（§1 / §5.3），默认 0.25 + 回滚开关 | **rubric FAIL 0/4**（伪影 hottest 24.75–116.55）→ 该档 STOP，**从不设默认** |
| F2 性能（AB/BA 正） | **PASS**：512×512 process **−24.39%** geomean、1024×576 **−24.36%**，两分辨率双序均负 | **PASS**：512 **−47.11%**、1024 **−48.28%** geomean，两分辨率双序均负 |
| F3 资源（不恶化） | **PASS**：device peak 512 ∈ {5.810, 5.845}e9、1024 恒 5.988e9（与档位无关）；RSS 差在 off 方差内 | **PASS**：device peak 与 off 逐臂一致；maxRSS 落在 off 区间内（§7） |
| F4 control/noise | **PASS**：control（r=0.01）process 205.326 vs off 205.381（−0.03%），skip=0，RGB=frozen | 同一 control，按 §6.3 |
| F5 结构读出机制 | **读出成立（PASS）**：window −14.86%、GPU busy −17.69%、eval 阶段 −18.45%，Chrome trace `reused:true` 恰在跳步 04/05；共享 harness integrity 严格项 FAIL（外进程 signpost 行，唯一失败项，已披露 §8） | 不适用（结构以 0.25 为准） |

## 10. 判定与下一步

**`KEEP`（owner override，默认 `r=0.25`，运行时集成，PR 非 `archive_only`）**

| falsifier | 结论 |
| --- | --- |
| `F1` 质量 | **rubric FAIL → owner override 接受 0.25 档**：3/4 PASS，poster-1024 伪影 hottest 12.74>8（基线已验证）记为**已知限制**；`r=0.5` 0/4 → 该档 STOP，从不设默认 |
| `F2` 性能配对 | **PASS**：512/1024 × 两档，两序差值均负；geomean `r=0.25` −24.4%、`r=0.5` −47~48% |
| `F3` 资源 | **PASS**：device peak Δ <0.6%；候选 maxRSS 落在 off 组方差内 |
| `F4` 零跳步对照 | **PASS**：`+0.03%`，skip=0，RGB 冻结一致，setup 7.1 ms |
| `F5` 结构 | **机制读出成立**：10 步 trace-ON before/after，window 59.10→50.32 s（−14.86%）、GPU busy −17.69%、eval 阶段 −18.45%，`reused:true` 恰 2 步；共享 harness integrity 严格项 FAIL（外进程 signpost 行，唯一失败项，已披露 §8） |

- **Owner override 依据（must 写清）**：见 §1 与 issue #195 comment 6681781739。
  Rubric（`semantic-five-dim-v1`，测前 8/8 控制校准）判定 0.25 档 3/4 FAIL、
  0.5 档 0/4 FAIL；owner 以"两分辨率配对收益稳定 + 3/4 PASS + 512 视觉已独立
  接受 + control 无假阳性 + 基线逐像素一致"为据，接受 0.25 档并默认启用，
  **覆盖本轮 STOP 判定**。Worker 未放宽标尺、未改校准（recalibration 仍是
  owner 行为），override 如实记录为 owner 的验收决定。
- **已知限制（不得隐去）**：`poster-zh-1024x576` 局域化伪影——hottest
  **12.74 > 8**、top1% 差异能量 **0.856**；SSIM 0.9975 / PSNR 41.94 漏报，
  文字/主体/构图/崩坏四维均过。**处置**：1024 文字密集图出现质量投诉时先回滚
  （`QWENIMG_STEP_CACHE_RATIO=0` 或 `--step-cache-ratio 0`）。
- **集成与回滚（已实证）**：运行时默认 `--step-cache-ratio 0.25`；覆盖
  `--step-cache-ratio <(0,1)>` 或 `$QWENIMG_STEP_CACHE_RATIO`；env 未设 =
  0.25（`source: default-tier`，实证 RGB `33cf2be0` == 测量候选），
  `0`/`off`/`none` = `None` → 未改动上游 denoise loop（`source: env`、
  `rollback: true`，实证 RGB `dc515400` == 冻结 stock）。trusted exact-only
  `collector.py`/`gate.py` 未改动（`SETTINGS` 仍 `step_cache_ratio: None`）。
- **适用 / 不适用**：**适用** = Qwen-Image 2.1 / Apple M4 (Mac mini, 16 GB) /
  t2i 512×512 + 1024×576 / 40 steps / guidance 1 / linear / low_ram /
  A007 composition-en + poster-zh（seed 42/43）的运行时默认档位与回滚。
  **不适用** = `r=0.5` 作默认（质量 0/4）；<0.25 新档位（需新预注册矩阵）；
  其它 prompt/seed/分辨率/模型/硬件；trusted exact-only 参考生成路径；
  部署 SLA/并发服务。
- **`0.5` 档**：对照/上界，质量 0/4 → 该档 STOP（边界规则：0.5 从不作默认）。
- **重开触发条件**：若需 <0.25 档位，owner 指定新 ratio 并**预先**冻结该档的
  四例五维矩阵 + AB/BA 配对 + 新档位 trace-ON 时间线；或 owner 以带新分离
  证据的 recalibration 案例裁定标尺（worker 不自行改标尺）。
- **未测项**：<0.25 档位的任何质量/性能数据；A007 两 prompt 之外的 prompt；
  多 seed；真实部署 SLA。见 §11。

## 11. 证据索引

- Apparatus + raw runs: `experiments/qwen-image21-step-cache-20261106/`（README 为入口）
- Frozen A007 stock：`runs/frozen-reference/`（本地，取自 PR #170 分支）与
  `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/reference/`
- Measurement harness: `experiments/qwen-image21-timeline-m4-20261105/measure.py`
  （`--step-cache-ratio` / `--step-cache-control` / StepCache observer）
  与 `crosscheck.py --expected-rgb`
- Quality driver + rubric: `analyze_quality.py` → `evidence/QUALITY_SUMMARY.json`
  （八格五维 verdict + reasons + `reviewer_limitation`）、
  `evidence/SEMANTIC_CALIBRATION.json`（8/8 controls）
- **Visual evidence (public gists)**:
  - A007 四例 stock / r=0.25 / r=0.5 contact sheet（SVG wrapper 内嵌 PNG 字节）：
    https://gist.github.com/Open-Cake/a89fb46f4d5e396100e3b13223a54be0
  - 结构 before/after timeline pair（同 recorder，window/GPU busy/bubble）：
    https://gist.github.com/Open-Cake/a70144df98e5993ce772ffc2ebc7a96a
- Frozen selection comment: #195 issue comment（测量前发布）
- Owner override: #195 issue comment 6681781739（2026-11-06，默认 0.25 + 已知限制）

## 12. Skills / recipes consulted

**Skills**（`skills/`）：

- `enginetailor-measurement-design` — 派单/判据设计；本 round 的配对 AB/BA、control、
  admission rule（含 ratio 阶梯与 falsifier）按其规则预注册。**Held**（512 双序
  稳定为正、control 在噪声内、admission 能分开通用/退化控制）。
- `enginetailor-acceptance` — 数值不同候选能否接受、标尺是否被误用；reviewed-tolerance-v1
  的五维判据与"bit-exact 不适用 + 语义回退即 STOP"据此落。**Held**（calibration
  8/8 控制命中；A/A 过、负控制挂）。
- `enginetailor-profiling` — 先定瓶颈再编码；#175 已证 transformer = generate 95.4%，
  故 lever 选在 transformer 前向。**Held**（skipped-step eval 0.2–1.0 ms vs computed
  4.6–5.0 s，与 95.4% 上界一致）。
- `metal-profile-report` + `enginetailor-engine-design` — Metal System Trace 采集/解读
  与执行路径设计（F5 结构臂、signpost recorder、`mx.eval` 边界）。**Scope**：F5 的
  trace-ON before/after 待 10 步臂完成后回填。

**Recipes**（`recipes/`）：

- `semantic-review-catches-what-numeric-gate-passes` (CONDITIONAL) — **Held/scope**：
  本 round 完全按其执行：先做逐例完整输出语义复核（图像版"complete-answer review"）
  再谈 benchmark，并跑 off-switch control。owner 的 reviewed-tolerance-v1 裁定正是
  "numeric gate 通过 ≠ 可接受"在图像方向的实例。
- `chunked-prefill-bf16-tiling-breaks-bit-exactness` (CONDITIONAL, numerics-acceptance) —
  **Held**：其处方"pre-register the exactness bar or get a tolerance protocol
  independently reviewed before admission"= 本 round 在首个候选臂前冻结五维判据、
  且 tolerance protocol 由 owner 事前裁定（reviewed-tolerance-v1）。
- `mlx-lazy-node-construction-is-not-submission` (CONDITIONAL, queue-submission) —
  **Held/scope**：解释被删工作的边界——skip 的步不构造 transformer 图、复用已 eval
  的 noise 数组，scheduler/mx.eval 仍在；skipped-step eval 0.2–1.0 ms 即证。
- `mlx-first-eval-window-rusage-before-compile` (ANTI, host-graph-construction) —
  **Held**：本 round 未走 compile；且首 eval 窗口（t0 ~10.8 s、386k minor faults）
  在 off 与两档候选中一致，证明收益不在首窗、与该 ANTI 的适用面一致。
- `qmm-bm64-doubles-weight-tile-reuse` (round 6 同 target) — **Scope**：baseline 为
  upstream stock；qmm BM64 在独立 integration 分支、**不在本 baseline**，故本 round
  的 −24.4% 与 round 6 的 −5.9% 是相对同一 stock 的可叠加项（未做联合测量）。
