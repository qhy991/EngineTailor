# Round 18 — 重新基线 + 归因（上游功能 vs 我们的改动；相对 L1 重述）

Issue: https://github.com/qhy991/EngineTailor/issues/220
本线 ticket：`rebaseline-attribution-61d7a76f6ee5`；分支 `agent/rebaseline-attribution-61d7a76f6ee5`。
硬件：Mac mini M4 16 GB；双 Metal 锁、fresh process、trace OFF、同 recorder；composition-en / seed 42 / 40 步 / low_ram。

## 0. 本轮基线声明（任务 1：冻结 baseline_pin）

**本轮基线 = 以下 pin**（已写入 `targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25/protocol.json` 的 `settings.baseline_pin`）：

| 组件 | pin |
|---|---|
| mflux | pip `mflux==0.22.0`（参考语义 revision `f0bf9cf0506a2ae15115af1c72e3dc0093e41597`） |
| MLX | `0.32.3`（venv `/tmp/qwenane313`，CPython 3.13） |
| apxinf-metal | `qhy991/apxinf-metal` @ **`6c6407ed99b8fee227a6f0901ffe56da1d60fef4`**（origin/main tip；含 upstream fused DiT blocks #152、tokenizer 修复 37f9f65d、我们的 #36 causal SDPA、#44 text prefetch；已验证 round-14 基 `0b4fd318` 与 round-17 基 `abb623c4` 均为其祖先） |
| 权重快照 | `c78c0880dfa969d42a406e6abfadc2375bfa118d`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit） |
| apxinf 构建 | `cargo build --release --features mlx --bin apxinf`（专用 worktree，非测品分支） |

**臂定义**（同一 base、同 prompt/seed/步数、双锁、fresh process、trace OFF）：

- **L0**（上游可选特性全关）：
  - mflux 线：`QWENIMG_QMM_BM64=0` + 不带 `--step-cache-ratio`（stock 语义）；
  - ApxInf 线：`--model-variant reference`（MPP GEMM 与 fused DiT blocks 同时关）+ `--step-cache-ratio 0`（ApxInf 家族默认是 0.25，必须显式关）+ `APXINF_QWEN_IMAGE_TEXT_PREFETCH=0`；
- **L1**（上游默认推荐全开 = 公平基线）：
  - mflux 线：BM64(+ragged) 默认开 + `--step-cache-ratio 0.25`；
  - ApxInf 线：`--model-variant auto` + `--step-cache-ratio 0.25` + prefetch 默认门控（image_tokens ≤2304：512²/1024×576 开、1024² 关）。

已知成分说明：ApxInf 的 causal SDPA（#36，我们的，bit-exact）无 env 开关，**两臂内均开**；它在 L0→L1 的 δ 中不可分离，单独以 round-14 配对数入账（§4 附注）。

## 0.1 双派发处置记录（owner 要求入账）

本轮被**双派发**到两个 ticket（`rebaseline-attribution-61d7a76f6ee5` 与 `rebaseline-attribution-f2619d312d6b`，同 scope 十二臂）。owner 于 2026-11-07T16:23Z 裁定：保留本线 runner，kill 另线（pid 3038/3039），**另线已测臂全部作废**。交叠窗口（23:55–00:23）内本线 4 臂的 wall 含对另线的锁排队（排队在测量窗外），页账干净（pageouts +84/+117/+208/+106，阈值 500k），RGB 锚逐字节命中冻结参照（§2），**本线无臂作废**。

## 0.2 环境台账（owner 门控规则执行记录）

- 22:43–23:23 DLite 合租线造成 swap 冲至 20.3 GB；owner kill 全线并独占设备。污染窗口内**本线未测任何臂**。
- owner 门控判据（16:53Z 修正）：(1) swap used ≤3.0 GB 且 60 s 不增长，或 (2) vm_stat free+inactive ≥8 GB 且 used 不增长；每臂记录起止 `vm.swapusage` 与 `vm_stat` Pageouts 增量；**臂窗口 Pageouts 增量 >500,000 → 置旁重测一次，再犯打标**。
- 已完成的 8 臂窗口 Pageouts 增量 +84 ~ +208，Swapouts 全 +0，swapusage 起止持平（见 §2 表）——全部干净，无重测。
- **01:03 DLite campaign loop 自行重启**（kill 进程挡不住 loop：multi-sa PID 42277 重拉 lock_run/bench 链，wired 10.7 GB）：门控按判据拒测；owner 于 01:23:48 从 supervisor 层停掉 DLite，设备独占。
- **owner 终裁（17:53Z）**：每臂标注 swapouts/pageouts Δ，**Δ>5000 → 判污染重测**。命中：apxinf-L0-1024×576（swapouts +16,836，窗口含 DLite 存活期）→ 作废重测；apxinf 512² 对一并补测。**重测结果（干净设备，02:05–02:23）**：三臂全部 swapouts +0、pageouts +114~+209；**三臂 PPM 与原值逐字节一致**（`1dfc10d1…`、`dbede24a…`、`bd9b8a37…`）——作废臂的图像其实未受污染，但计时作废按规则执行；重测 Generated 478.46 s vs 作废值 476.83 s（+0.3%，计时口径亦无显著漂移，窗口污染主要打在 wall/排队段）。其余臂 Δ 全 ≤+327，有效。
- **口径澄清（owner 核对）**：runner 日志的 wall 含锁排队（双派发 sibling 持锁段：mflux-L1-1024×576 wall 496.1 含 ~150 s、mflux-L0-1024×576 wall 570.4 含 ~91 s）；测量口径一律进程内 process/generate。mflux-L0-1024×576 process **479.16 s** vs 历史 stock 477.58 s（+0.3%，口径一致，非配置变化：low_ram=true、seed 42、steps 40 见 §1 调用行）。

## 1. 臂调用行（owner 核对项）

mflux 线 L1（其余臂同构，L0 差异：env `QWENIMG_QMM_BM64=0` 且不带 `--step-cache-ratio`）：

```bash
/tmp/qwenane313/bin/python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /tmp/qwenane313/bin/python experiments/qwen-image21-timeline-m4-20261105/measure.py \
  --snapshot <c78c0880> --output /tmp/r18/mflux-L1-1024x576 \
  --width 1024 --height 576 --steps 40 --prompt-id composition-en --step-cache-ratio 0.25
```

环境：无 `QWENIMG_QMM_BM64`（→ BM64 默认开，receipt `qmm_bm64.installed=true`）；`QWENIMG_STEP_CACHE_RATIO` 未设（measure.py 只认 CLI flag，0.25 显式传入）；`--low-ram` 由 measure.py 固定加入（receipt `args.low_ram=true`）；seed 42。

ApxInf 线 L1（L0 差异：`--model-variant reference`、`--step-cache-ratio 0`、`APXINF_QWEN_IMAGE_TEXT_PREFETCH=0`）：

```bash
apxinf generate-image --model <c78c0880> --model-variant auto \
  --step-cache-ratio 0.25 --prompt <composition-en> \
  --width 512 --height 512 --seed 42 --steps 40 --output image.ppm
# env: APXINF_QWEN_IMAGE_TIMING=1, DYLD_LIBRARY_PATH=<venv mlx/lib>
```

## 2. 测量结果（任务 2；口径 = process/generate 进程内秒数，非 wall）

### mflux 线（measure.py；generate 列 = `generate_seconds`，process 含模型加载）

| 档 | 臂 | process s | generate s | per-step 中位 s（计算步） | sc reused | qmm | peak GB | maxRSS GB | swapouts+ | pageouts+ | RGB sha256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512² | L0 | 204.78 | 201.26 | 4.916 (n=39) | 0 | off | 5.411 | 4.185 | +0 | +84 | `dc5154007255…` |
| 512² | L1 | 149.64 | 147.07 | 4.659 (n=29) | 10 | on | 5.411 | 4.466 | +0 | +117 | `33cf2be0823b…` |
| 1024×576 | L0 | 479.16 | 476.52 | 11.585 (n=39) | 0 | off | 5.577 | 4.663 | +0 | +208 | `eeefde9f9e6e…` |
| 1024×576 | L1 | 345.80 | 343.02 | 11.044 (n=29) | 10 | on | 5.577 | 4.681 | +0 | +106 | `d9534f866633…` |
| 1024² | L0 | 873.87 | 870.64 | 21.214 (n=39) | 0 | off | 5.577 | 4.533 | +0 | +129 | `535ad91623d1…` |
| 1024² | L1 | 641.24 | 638.56 | 20.806 (n=29) | 10 | on | 5.577 | 4.313 | +0 | +101 | `fe3449ceed7c…` |

### ApxInf 线（apxinf generate-image；Generated 列 = 进程内 "Generated in …s"）

| 档 | 臂 | Generated s | per-step 中位 s（计算步） | text_encode s | sc reused | peak GB | swapouts+ | pageouts+ | PPM sha256 |
|---|---|---|---|---|---|---|---|---|---|
| 512² | L0（补测） | 208.10 | 4.920 (n=39) | 5.856 | 0 | 5.83 | +0 | +209 | `1dfc10d156f8…` |
| 512² | L1（补测） | 142.20 | 4.404 (n=29) | 5.462 | 10 | 5.83 | +0 | +133 | `dbede24ae85b…` |
| 1024×576 | L0（重测） | 478.46 | 11.310 (n=39) | 5.813 | 0 | 5.83 | +0 | +114 | `bd9b8a379209…` |
| 1024×576 | L1 | 329.99 | 10.389 (n=29) | 5.431 | 10 | 5.83 | +0 | +81 | `fb7234ffd461…` |
| 1024² | L0 | 894.32 | 21.312 (n=39) | 5.874 | 0 | 5.83 | +0 | +137 | `b364f293410a…` |
| 1024² | L1 | 623.24 | 19.666 (n=29) | 5.815 | 10 | 5.92 | +0 | +327 | `5b86812c46ab…` |

1328² 按 issue 约定跳过（可选档、内存风险大）。

### 锚校验（跨基线漂移的位级证据）

| 臂 | 哈希 | 命中 |
|---|---|---|
| mflux-L0-512² | `dc515400…` | = round-6 冻结 **stock**（逐字节）→ L0 ≡ stock 语义在新 pin 上成立 |
| mflux-L1-512² | `33cf2be0…` | = round-11 冻结**组合基线**（BM64+sc0.25） |
| mflux-L1-1024×576 | `d9534f86…` | = round-10/11 冻结组合基线 |
| mflux-L0-1024² | `535ad916…` | = round-15 before（stock） |
| mflux-L1-1024² | `fe3449ce…` | = round-11/15 冻结组合基线 |
| apxinf-L1-512² | `dbede24a…` | = round-17 canary 冻结哈希（补测复现） |
| apxinf-L1-1024×576 | `fb7234ff…` | = round-17 冻结哈希 |
| apxinf-L0-512² / L0-1024×576 | `1dfc10d1…` / `bd9b8a37…` | 重测（干净设备）与初测值逐字节一致 → 初测图像未受污染，计时按规则以重测为准 |

process 口径与历史冻结值一致：L1@1024×576 process 345.80 vs round-11 的 346.00（−0.06%）；L0@1024×576 479.16 vs 历史 stock 477.58（+0.3%）；1024² L0 873.87/L1 641.24 vs round-15 的 875.36/645.13（−0.2%/−0.6%）。

## 3. 归因分解（任务 3：δ 全部相对 L1）

分解约定（预注册于 analyzer）：denoise 加速收益 = 40×(m_L0−m_L1)（m = 计算步 per-step 中位数）；步数收益 = r×m_L1（r = L1 复用步数）；encode 段收益（ApxInf）= encode_L0−encode_L1；residual = ΔT−各项（VAE/加载/测量噪声）。机制归属：mflux 的 denoise 加速 = **我们的 BM64 retile**；ApxInf 的 denoise 加速 = **上游 MPP GEMM + fused DiT blocks**（`--model-variant` 单开关不可再分；MPP-only 在三档均不被选中——fused 覆盖 1024..=4096 tokens）；步数收益 = **上游 step-cache**；encode 收益 = **我们的 text-encoder prefetch**。

| 线 | 档 | T_L0 → T_L1 (generate, s) | 总 δ（相对 L1） | 上游 step-cache | 上游 MPP+fused | 我们 BM64 | 我们 prefetch | residual |
|---|---|---|---|---|---|---|---|---|
| mflux | 512² | 201.26 → 147.07 | −54.18 s（−36.8%） | −46.59 s（31.7%） | — | −10.25 s（7.0%） | — | −2.67 s |
| mflux | 1024×576 | 476.52 → 343.02 | −133.50 s（−38.9%） | −110.44 s（32.2%） | — | −21.62 s（6.3%） | — | +1.43 s |
| mflux | 1024² | 870.64 → 638.56 | −232.08 s（−36.3%） | −208.06 s（32.6%） | — | −16.31 s（2.6%） | — | +7.71 s |
| apxinf | 512² | 208.10 → 142.20 | −65.90 s（−46.3%） | −44.04 s（31.0%） | −20.66 s（14.5%） | — | −0.39 s（0.3%） | +0.81 s |
| apxinf | 1024×576 | 478.46 → 329.99 | −148.47 s（−45.0%） | −103.89 s（31.5%） | −36.84 s（11.2%） | — | −0.38 s（0.1%） | +7.35 s* |
| apxinf | 1024² | 894.32 → 623.24 | −271.08 s（−43.5%） | −196.66 s（31.6%） | −65.86 s（10.6%） | — | −0.06 s（0.0%，门控关） | +8.50 s* |

\* ApxInf 两档 residual +7.4/+8.5 s（Δ 的 5–6%）：ApxInf t=0 对 image forward 双求值（prepare 语义），朴素分解模型（40×Δm + r×m1）不含该项，方向与量级吻合；分解为近似约定，residual 如实入账。

（ragged-M（#216，我们）在本轮三档 M%64==0，恒 no-op，收益 0；其 1328² −3.2% 仅在跳过档成立。）

## 4. 重述结论（相对 L1 的真实增益）

**owner 的怀疑成立**：此前"stock→ours −26%"类表述中，**约 4/5 来自上游 step-cache**。

- **上游功能贡献（L0→L1 内）**：step-cache 每档 −31.0% ~ −32.6%（相对 L1，两线一致）——mflux 社区 PR #778/#779 的 TeaCache 语义（我们的工作仅为选比例 r=0.25 + 质量门控 + 默认开启）；ApxInf 的 MPP+fused blocks（上游 PR #140/#152 自带变体）另贡献 −10.6% ~ −14.5%（ApxInf 线三档）。
- **我们的引擎改动贡献（相对 L1）**：mflux BM64 retile −2.6% ~ −7.0%（随档缩小：512² −7.0%、1024×576 −6.3%、1024² −2.6%）；apxinf text prefetch −0.3%（512² 短 prompt；长 prompt ABBA 为 −2.0% e2e，round-17 配对值，base 漂移注意）；ragged-M 本轮三档 0（仅 1328² 有效）。
- **附注（不可分离项）**：causal SDPA（#36）在 ApxInf L0/L1 两臂内均开，round-14 配对值 text_encode −0.84 s（long@512²，base 0b4fd318）——属"我们"，但不参与本轮 L0→L1 分解。
- **跨轮对照作废声明**：round-14（0b4fd318）与 round-17（abb623c4）之间 382 个提交造成的基线漂移使旧 RESULT 的跨轮 stock→ours 对照不可相加；**自本轮起，一切以 baseline_pin 的 L1 为基线，后续杠杆的 δ 均相对 L1 测量**。

## 5. Falsifier 台账

- 门控：全部臂 owner 门控（16:53Z 修正判据）通过后才起跑（gate 日志在 runner.log）。
- 污染判据（owner 17:53Z 终裁 Δ>5000 重测）：12/12 有效臂 + 3/3 重测臂全部 Δ ≤ +327（swapouts 全 +0）；唯一命中臂 apxinf-L0-1024×576 初测（+16,836，DLite 窗口）已作废重测，重测与原值**逐字节一致**。
- 双派发交叠：见 §0.1，本线无臂作废。
- DLite 两次干扰（22:43 合租、01:03 loop 自行重启）均按门控/作废规则处置，owner 从 supervisor 层终停。

## 6. 验证清单

- [x] baseline_pin 写入 protocol.json（mflux/MLX/apxinf-metal 精确版本与 commit）
- [x] L0/L1 双臂同 base、同 prompt/seed/步数、双锁、fresh process、trace OFF
- [x] 每臂起止 swapusage + Pageouts/Swapouts 增量记录；owner 门控逐臂执行
- [x] 位级锚：7 组哈希命中历史冻结参照（含 L0≡stock 证明）+ 3 臂重测与原值逐字节一致
- [x] 双派发事件入账（§0.1）
- [x] 12/12 臂 + 3/3 重测臂完成，污染台账闭合（§0.2/§5）
- [x] EXPERIENCE.md 作废声明行（随本提交）

## 7. 复现

```bash
PY=/tmp/qwenane313/bin/python
$PY experiments/qwen-image21-baseline-attribution-20261107/run_round18.py all   # 12 臂（可断点续跑）
$PY experiments/qwen-image21-baseline-attribution-20261107/analyze_round18.py /tmp/r18
```
