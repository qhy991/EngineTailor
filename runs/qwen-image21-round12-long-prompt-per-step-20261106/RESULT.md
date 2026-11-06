---
slug: qwen-image21-round12-long-prompt-per-step-20261106
round: 12
issue: https://github.com/qhy991/EngineTailor/issues/200
branch: agent/long-prompt-attention-27679be0496f
base_commit: ff70f07
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 1024x1024 (primary), 10-step mechanism + diagnostic arms; token-cap lever 10-step paired + A007 four-case 40-step quality; composition-en / medium-zh / long-zh; BM64, step-cache OFF for mechanism, stock 2048 cap
lever: 机制探针（text_len → per-step → attention/MLP 落点）+ token-cap 文本 token 压缩（max_length 2048→512）
verdict: STOP (lever L2 quality) + mechanism KEEP (measurement, archive_only)
summary: 长 prompt 每步开销机制探针 + token-cap 杠杆（STOP）。token 轴 text_len 55/917/2,034 → mean per-step 20.75/21.45/22.31 s（long−short +1.57 s/step，+7.5%；每 token 边际 0.83→1.75 ms，非严格线性），text_cache 6.13→20.68 s，generate +14.0%；forced-eval 落点 = attention（attn +1.45 s/step，mlp 恒 12.58 s，attn 占比 40.4%→44.2%）→ +1.1 s/step 落在 attention 而非 qmm/MLP。token-cap=512：text_len 2,034→498，per-step −5.2%、text_cache −64%、generate −10.1%，A007 四例 bit-exact PASS（四例均 <512 tokens，无回归对照），但 long-zh 4,278 字信息图 Vision 五维 rubric FAIL 5/5（PSNR 11.685 dB，OCR 行级不等）→ falsifier L2 触发 STOP；适用仅单次长 prompt 请求（重复同 prompt 进程内已缓存）。
effect: 机制：text_len 55/917/2,034 三点 mean per-step 20.75/21.45/22.31 s（long−short +1.57 s/step，+7.5%；+0.83/+1.75 ms/token 非严格线性），text_cache 6.13→20.68 s（O(L²) 项），generate +31.5 s（+14.0%）；forced-eval 落点 = attention（attn 8.53→9.97 s/step +1.45 s，mlp 恒 12.58 s，attn 占比 40.4%→44.2%，attn 占 per-step 差的 93%）→ M1/M2 成立，落点为 attention。token-cap=512：text_len 2,034→498，mean per-step 22.31→21.14 s（−1.17 s，−5.2%），text_cache 20.68→7.39 s（−64%），generate 255.68→229.91 s（−10.1%），peak 6.00 GB/swap 平——性能有效；但 long-zh 语义 falsifier L2 触发：A007 四例 bit-exact PASS（短 prompt 未截断，无回归对照），而 long-zh stock vs cap512 Vision rubric FAIL 5/5 维（PSNR 11.685 dB，SSIM 0.71765，OCR 全文与行级均不等，正文/版式改变）→ STOP。适用条件：mflux 同进程已缓存 prompt embeddings 与 text K/V，重复同 prompt 请求本杠杆无效（面向单次长 prompt 请求）。
archive_only: true
started_utc: 2026-11-06T14:00:00Z
finished_utc: 2026-11-06T15:10:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - metal-profile-report
recipes:
  - written: token-truncation-speeds-attention-but-fails-long-infographic-semantic-review
  - consulted:
      - mlx-lazy-node-construction-is-not-submission
      - ane-resident-mlp-gain-needs-unified-memory-headroom
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/round12/, gitignored)
---

# Round 12 — 长 prompt 的每步开销：机制 + 有界杠杆

> **状态：完成**。静态部分（选择/机制/falsifier）已预注册于 issue #200
> comment 6686828658，本文件为数字回填。
> 判定 = **机制 KEEP（测量，archive_only）+ token-cap 杠杆 STOP（falsifier L2 语义）**。

## 1. 结论

- **机制（M1/M2 成立，落点 = attention）**：text_len 55 → 917 → 2,034 时
  同 recorder mean per-step **20.75 → 21.45 → 22.31 s**（long−short
  **+1.57 s/step**，+7.5%），text_cache **6.13 → 20.68 s**，generate
  **+31.5 s（+14.0%）**；三点每 token 边际 0.83 → 1.75 ms/token（≈2.1×）
  → **非严格线性**，attention 的 O(L)（image SDPA）+ O(L²)（text-cache
  文本流）合成。forced-eval 双臂把差全部归因到 attention：attn
  **8.53 → 9.97 s/step（+1.45 s）**、mlp **恒 12.58 s**、attn 占比
  40.4% → 44.2%，**attn 占 per-step 差的 93%**。issue 假设的
  "+1.1 s/step" 在同热态同 recorder 下实测为 **+1.57 s/step**（旧值为
  跨热态下界）。
- **杠杆（token-cap=512）性能有效、语义不合格 → STOP**：text_len
  2,034 → 498，mean per-step −1.17 s（−5.2%，回到 +1.9% of short）、
  text_cache −13.29 s（−64%）、generate −25.8 s（−10.1%），peak
  6.00 GB / swap 平。质量：A007 四例（composition-en/poster-zh ×
  512²/1024×576）**bit-exact PASS**——因四例 prompt 均 <512 tokens 未被
  截断，是"无回归对照"而非 long-zh 语义证据；long-zh stock vs cap512
  **Vision 五维 rubric FAIL 5/5**（PSNR 11.685 dB，SSIM 0.71765，
  OCR 全文与行级均不等，正文/版式改变）→ **falsifier L2 触发，STOP**。
- **适用条件（Lead 要求）**：embedding 预计算/缓存对单次请求无效——
  mflux 同进程已缓存 prompt embeddings（`prompt_cache`）与 text K/V
  （`_text_caches`），重复同 prompt 出图 text_cache 近零。本杠杆只面向
  **单次长 prompt 请求**。
- **交付限制见 §7**（diag 臂非生产执行模式、long-zh 语义依赖 Vision
  代理、单向配对）。

## 2. 机制——text token 数 vs 每步时间（已测）

trace-OFF、fresh process、1024×1024、10 步、BM64、**step-cache 关**
（保证 40/10 步全部为计算步，便于每步口径一致），三臂只变 prompt：

| 臂 | prompt | prompt 字符 | text_len（transformer 实见） | mean per-step ms（步 1–9） | cv% | text_cache s | denoise+other s | generate s | peak GB | swap Δ MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mech-short | composition-en | 210 | 55 | **20,746.5** | 2.21 | 6.13 | 218.06 | 224.19 | 5.99 | 0 |
| mech-medium | medium-zh（long 前 1200 字） | 1,200 | 917 | **21,452.9** | 0.10 | 9.66 | 226.41 | 236.07 | 6.00 | 0 |
| mech-long | long-zh | 4,278 | 2,034 | **22,312.2** | 0.21 | 20.68 | 235.00 | 255.68 | 6.00 | 0 |

- **Falsifier M1（线性/斜率为正）**：三点 mean per-step 随 text_len 单调上升
  （55 → 917 → 2,034 时 20.75 → 21.45 → 22.31 s），**斜率为正成立**；
  但**非严格线性**——每 token 边际成本 short→medium **0.83 ms/token**、
  medium→long **1.75 ms/token**（≈2.1×），提示长段还有二次项
  （text_cache 的 32-block 文本流 attention 为 O(L²)，与 +14.5 s 文本
  缓存一致）。**分段线性，主导项为 attention 类 O(L)（image SDPA）+
  O(L²)（text-cache 文本流）**。
- **一步的构成差（long − short）**：mean per-step **+1.57 s**（+7.5%）；
  text_cache 一次性 **+14.5 s**；denoise+other +16.9 s；generate +31.5 s
  （+14.0%）。→ issue 假设的 "+1.1 s/step" 在同 recorder、同热态下实测
  **+1.57 s/step**（旧估计来自两臂热态不同，为下界）。
- 三臂 MLX peak 5.99–6.00 GB、swap 全平；medium/long steady-state cv
  ≤0.21%（short 前几步有 21.0 s → 19.6 s 的热身爬坡，故 cv 2.21%）。
- step 0 含 JIT/首步 trace：short 25.66 s、medium 31.15 s、long 43.03 s
  （JIT 成本亦随 text_len 增长，+17.4 s long−short），故 mean 取步 1–9。

**token 数来源**：receipt `text_len`（`encoder_hidden_states.shape[1]`，
已扣 14-token system prefix；stock tokenizer `max_length=2048,truncation=True`
将 long 的 3,178 raw tokens 截到 2,048 → text_len 2,034）。`text_tokens`
来自 `Qwen21PromptEncoder.encode_prompt` 实测 shape。

## 3. 落点——forced-eval 阶段拆分（diag 臂）

机制：`candidate_longprompt_diag` 绕过 `mx.compile`（identity），在
`Qwen21TransformerBlock.image_forward` 内 attention 输出与 MLP 输出后
各插一次 `mx.eval`，按 (step, block) 记录 GPU 墙钟。step-cache 关，
每步 32 次 image_forward 对齐 step 推断（receipt `calls=320`，exercise
gate PASS）。

| 臂 | text_kv | image_tok | attn ms/step | mlp ms/step | other ms/step | total ms/step | attn 占比 | mlp 占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| diag-short | 55 | 4,096 | 8,527.5 | 12,583.8 | 0.3 | 21,111.6 | 40.4% | 59.6% |
| diag-long | 2,034 | 4,096 | 9,973.3 | 12,608.9 | 0.3 | 22,582.5 | 44.2% | 55.8% |
| Δ (long−short) | +1,979 | 0 | **+1,445.8** | **+25.1** | 0 | +1,470.9 | +3.8pp | −3.8pp |

- **Falsifier M2（落点）→ 成立：落点 = attention**。attn ms/step 随
  text_len 上升 **+1.45 s**，mlp 基本不变（+25 ms，0.2%，在噪声内）；
  attn 占比 40.4% → 44.2%。attn 的 +1.45 s 占 diag total 差（+1.47 s）
  的 **98%**、占机制臂 per-step 差（+1.57 s）的 **92%**。
- **装置保真度**：diag total ms/step 与机制臂 steady mean per-step 分别
  21.11 vs 20.75（short，+1.7%）与 22.58 vs 22.31（long，+1.2%），
  说明强制 eval 序列未显著改变 GPU 工作量分布；两臂同装置，相对差可信。
- diag 双臂 MLX peak 5.99/6.00 GB、swap Δ −8/0 MB；diag 臂 generate
  227.75 / 258.53 s（含 eager 开销，**不代表生产 compiled 路径绝对值**，
  见 §7.1）。

**结论**：+1.1 s/step（实测 +1.57 s/step）**落在 attention**，不在
qmm/MLP；MLP 与 text_len 无关。这与 qmm 已近 BF16 compute ceiling
（~3.06 TFLOP/s，92.85%）一致——text 长度敏感的可动部分是
attention 的 key 长度（text+image）。

## 4. 有界杠杆——token-cap（文本 token 压缩，max_length 2048→512）

- **选择**：stock `LanguageTokenizer.max_length=2048` + `truncation=True`；
  long 3,178 raw tokens 已被截到 2,048。候选只改 `tokenizer.max_length`
  属性（`candidate_token_cap.py`），文本编码器/transformer 数学/sampler
  不变。
- **机制**：text_len 2,034 → ~498，text_cache 一次性（O(L)+O(L²)）与
  每步 image-attention key 长度同步下降。
- **适用条件（Lead 要求）**：embedding 预计算/缓存对**单次请求无效**；
  mflux 已在同进程内缓存 prompt embeddings（`prompt_cache`）与 text K/V
  （`_text_caches`，按 embedding id 键），重复同 prompt 出图时 text_cache
  近零。本杠杆面向**单次长 prompt 请求**。
- **质量**：改语义 → `reviewed-tolerance-v1` + A007 四例语义复核
  （`analyze_token_cap_quality.py`）。A007 四例 prompt 均 <512 tokens，
  预期 bit-exact（无回归对照，非 long-zh 语义证明）；long-zh 单独做
  before/after 语义审阅（信息图正文是否丢失）。
- **falsifier L1（性能）**：long-zh 10 步配对 mean per-step / text_cache
  未显著下降或点估计不稳 → STOP。
- **falsifier L2（质量）**：A007 任一例语义回退，或 long-zh 信息图正文
  明显缺失 → STOP。

### 4.1 10 步配对（long-zh，falsifier L1 = 性能）

| 指标 | 基线 mech-long | token-cap512 | Δ |
| --- | ---: | ---: | ---: |
| text_len（transformer 实见） | 2,034 | 498 | **−1,536（−75.5%）** |
| mean per-step ms（步 1–9） | 22,312.2 | 21,144.7 | **−1,167.5（−5.2%）** |
| cv% | 0.21 | 0.23 | — |
| text_cache s | 20.68 | 7.39 | **−13.29（−64.3%）** |
| generate s | 255.68 | 229.91 | **−25.77（−10.1%）** |
| process s | 258.38 | 232.30 | −26.08 |
| step 0（JIT）ms | 43,026.8 | 27,737.9 | −15.29 s |
| peak GB / swap Δ MB | 6.00 / 0 | 5.99 / 0 | 持平 |
| candidate installed / calls | — / — | True / 100 | exercise gate PASS |
| RGB sha256 | 05614fc8… | 9e3f02bb… | **非 bit-exact（语义已变）** |

- **falsifier L1（性能）→ 不触发**：mean per-step −5.2%、text_cache
  −64%、generate −10.1%，点估计稳（cv 0.23%，9 步极差 ~1.2 s）。
- 注意 cap 只降低 **一次性** text_cache 的绝对量最大（−13.3 s），每步
  只回收 attention 的 text-key 部分（−1.17 s/step ≈ diag attn 差
  +1.45 s 的 81%）；40 步口径下 per-step 收益会放大到 ~−47 s，但语义
  不合格（§4.3）故未做 40 步性能臂。

### 4.2 A007 四例质量（40 步，falsifier L2 的短套件对照）

`analyze_token_cap_quality.py`（同一 `compare_quality.py` +
`vision_semantics.py` 冻结装置，rubric `semantic-five-dim-v1`）：

| case | cap512 RGB | 冻结 stock RGB | max\|d\| | relerr | SSIM | PSNR | verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| composition-en-512x512 | dc515400… | dc515400… | 0 | 0.00000 | 1.0000 | inf（bit-exact） | **PASS** |
| composition-en-1024x576 | eeefde9f… | eeefde9f… | 0 | 0.00000 | 1.0000 | inf（bit-exact） | **PASS** |
| poster-zh-512x512 | 53c1e40e… | 53c1e40e… | 0 | 0.00000 | 1.0000 | inf（bit-exact） | **PASS** |
| poster-zh-1024x576 | 7e81a6fd… | 7e81a6fd… | 0 | 0.00000 | 1.0000 | inf（bit-exact） | **PASS** |

- `all_pass: true`，`failures: []`；四例 receipt `text_len` 55/55/60/60
  均 < cap 512 → tokenizer **未截断**，输出逐字节匹配冻结 stock。
- **这证明 token-cap 在短 prompt 上无回归（对照），但不构成 long-zh
  语义证据**——A007 prompt 全部低于 cap，杠杆在四例上等于 no-op。
- 证据：`experiments/qwen-image21-timeline-m4-20261105/runs/round12/
  token-cap-QUALITY.json` + 同目录 `panel-*cap512.png` 四张
  side-by-side。

### 4.3 long-zh 语义审阅（falsifier L2 的决定性一例）

同装置对 `mech-long-10step/image.png`（stock，seed 44，10 步）与
`cap512-long-10step/image.png`（cap512，同 seed 同步数）：

| 维度 | 值 |
| --- | --- |
| pixel：max\|d\| / relerr / SSIM / PSNR | 255 / 0.29322 / 0.71765 / **11.685 dB** |
| pixel：changed% / large(≥32)% | 99.9977 / **70.40** |
| Vision rubric verdict / failed dims | **FAIL** / text, subject, composition, artifacts, collapse（**5/5**） |
| OCR：full_equal / lines_equal | false / false |
| required_text_candidate（信息图正文仍在） | true |
| keywords_preserved / top5_jaccard | true / 0.6667 |
| fp_official_distance / aesthetics_delta | 0.5448 / 0 |
| saliency_pearson / hottest_window / hf_ratio | 0.5772 / **226.39（>8 阈值）** / 1.1659（0.60–1.40 内） |

- **判定**：cap=512 截断 4,278 字信息图 prompt 后，模型生成的图文
  内容与版式发生实质性改变（OCR 全文不等、正文重排、hottest window
  226 与 SSIM 0.72），**falsifier L2 触发 → token-cap 杠杆 STOP**。
- 诚实边界：Vision 五维中 "required_text_candidate=true" 说明关键
  required text 仍在，但 full/lines OCR 不等与 subject/composition
  维失败表明**正文完整性与版式未保持**；hottest window 226 为局部
  强差异。"未明显缺失"不等于"等价"——按预注册 L2（语义回退即 STOP）
  与 AGENTS.md real-question 协议（改变/遗漏即回退），判 FAIL。
- 证据：`runs/round12/pixel-long-zh-cap512.json`、
  `vision-long-zh-cap512.json`、`panel-long-zh-cap512.png`（本地）。
- **能力缺口**：agent 无法直接看图（本模型无 image input），long-zh
  结论依赖 Vision 代理 + OCR 数值；若需人工终审，四张 panel 见上。

## 5. 测量协议

- Harness：`experiments/qwen-image21-timeline-m4-20261105/measure.py`
  （trace-OFF 性能；`--trace` 未传 → 无 Chrome trace，per_step 的
  `eval_ms` 来自 `mx.eval` 采样，`host_ms` 为 None 属预期）。BM64 经
  `mlx_affine_qmm.install_from_env()`（receipt tiled 224/fallback 235）。
- 双锁 `orchestrate.lock_run --acquire-order argument --acquire-timeout 600`
  （`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`）；
  runner 顺序执行、一次一测量、fresh process、前台语义。
- trace-OFF 不开 signpost（`QWENIMG_SIGNPOST` 未设）；diag 臂仅绕过
  compile + 强制 eval，非 trace。
- 1328² 跳过（Lead 规则）；Core AI 禁用（未开 xctrace）。

## 6. 验证清单

| 项 | 结果 |
| --- | --- |
| 双锁串行（一次一测量） | PASS（runner 每臂经 lock_run，locks free 检查；9 个臂顺序执行、fresh process） |
| BM64 install | PASS（全部 receipt tiled=224, fallback=235, tiles [64,32,32]） |
| token 捕获与 prompt 对应 | PASS（text_len 55/917/2034；prompt_chars 210/1200/4278；cap 观测 498） |
| diag candidate exercise gate | PASS（`compile_bypassed=True`，`calls=320`，两臂 status=complete） |
| token-cap candidate exercise gate | PASS（`installed=True`，`calls=100`，cap 512/orig 2048，status=complete） |
| BM64 retile 透传（非 None） | PASS（`qmm_bm64.installed=True` 每臂） |
| py_compile / bash -n | PASS（measure.py、candidates、runner、analyze 脚本） |
| smoke（enginetailor） | **环境缺失**（/tmp/qwenane313 缺 mlx_lm；系统 py3 缺 torch）——**非本轮改动引入**（未改 enginetailor 包；仅 experiments/ 测量装置与 runs/ 记录） |
| peak / swap 每臂 | PASS（全部臂 5.81–6.00 GB，swap Δ −8…0 MB） |
| A007 四例 bit-exact 对照 | PASS（四例 RGB 匹配冻结 stock，Vision all_pass=true） |
| long-zh 语义 falsifier L2 | **FAIL（触发）→ 杠杆 STOP**（Vision 5/5 维 FAIL，PSNR 11.685 dB） |
| 1328² / Core AI | SKIPPED（Lead 规则 / 禁用，未开 xctrace） |

## 7. 交付限制（必须披露）

1. **diag 臂非生产执行模式**：绕过 `mx.compile` 且每 block 2 次强制
   eval，绝对 per-step（21.1/22.6 s）不代表生产 compiled 路径；**仅用于
   同 recorder 下 short vs long 的阶段相对比较**（两臂同装置，装置保真度
   +1.2…+1.7% of mech arms）。
2. **diag 未在 512² 交叉验证**（issue Task 3 要求 512² cross-check；
   本轮预算内未做，机制/落点结论限 1024²）。
3. **token-cap 改语义，agent 无图能力**：A007 四例 bit-exact 仅是短套件
   无回归对照；long-zh 结论依赖 Vision 代理 + OCR 数值（本模型无 image
   input，无法亲自看 panel）。人工终审需打开
   `runs/round12/panel-long-zh-cap512.png`（本地）。
4. **单向配对**（baseline→candidate）；AB/BA 反向未补（每臂 cv ≤0.23%，
   方向由锁内串行+fresh process 控制）。
5. **512² 未作为机制/杠杆主口径**（issue Task 3 要求 512² cross-check，
   本轮集中在 1024²；A007 质量含 512² 但那是质量不是机制）。
6. **40 步 token-cap 性能臂未跑**：语义已 FAIL，按预注册不为其定价
   （避免为不合格候选追加预算）；40 步口径的 per-step 收益外推为
   ~−47 s，仅供重开估算，**不是测量值**。

## 8. 复现

```bash
PY=/tmp/qwenane313/bin/python
D=experiments/qwen-image21-timeline-m4-20261105
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# 机制三臂（10 步、trace-OFF、step-cache 关）
bash $D/scripts/run_round12.sh 10 mech-short,mech-medium,mech-long
# 诊断双臂
bash $D/scripts/run_round12.sh 10 diag-short,diag-long
# token-cap 配对 + A007 质量（A007 为 512²/1024×576）
bash $D/scripts/run_round12.sh 10 cap512-long
bash $D/scripts/run_round12.sh 40 cap512-comp512,cap512-comp1024,cap512-poster512,cap512-poster1024
$PY $D/scripts/analyze_round12.py
$PY $D/scripts/analyze_token_cap_quality.py   # needs vision_semantics --bin (worktree)
```

## 9. 重开条件

- **token-cap（当前 STOP，L2 触发）**：若未来要在长 prompt 上再试 token
  压缩，必须换**不改语义的压缩**或**结构化保留**：
  - cap 1024/1536 的 quality-latency 曲线（需新预注册；cap 1024 时
    text_len ~1010，可能仍截断但较少）——**先估**：long 3,178 raw
    tokens，cap 1024 截 ~2/3，语义风险仍在；
  - 按 prompt 结构选择性保留（信息图的各 section 头部 + 关键数字），
    需要新的语义 probe 与 reviewed-tolerance-v1；
  - 或换 Long-Context attention 优化（不改输入），见下。
- **attention 落点（M2 成立）→ 下一轮首选**：长 key 的 image SDPA 变体。
  Round 8 对短 text_len（55）关闭同数学调用层的 SDPA 替换——**precondition
  flip 是 text_kv 2,034 而非 55**，且本 round 已证 +1.45 s/step 在
  attention；重开须新 falsifier（A/A bit-level 对同数学，e2e 非回归）。
  注意 round-8 STOP 的 shape 记录（512² Tq=1024 Tkv=1079；1024×576
  Tq=2304 Tkv=2359）——1024² long-zh 的 Tkv=6130 是新 shape 区间。
- **embedding 缓存跨进程**：若多进程重复同 prompt，可评估磁盘级
  text-cache 复用（当前同进程已缓存，本杠杆对此无效）。
