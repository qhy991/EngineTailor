---
slug: qwen-image21-round11-highres-path-baseline-20261106
round: 11
issue: https://github.com/qhy991/EngineTailor/issues/198
branch: agent/highres-path-baseline-970aae57553e
base_commit: 4aadb6c
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 1024x1024 (primary), 1024x576, 512x512, 40 steps, composition-en/poster-zh/long-zh, BM64 + step-cache 0.25
lever: 高分辨率路径组合基线测量（无新候选）+ VAE decode tiling lever 实验
verdict: KEEP (baseline) + STOP (vae-untiled candidate)
effect: 组合基线 BM64+step-cache：512² process 149.98s / 1024×576 346.00s / 1024² 645.80s；1024² 各阶段 attention 32.9% / MLP 65.0%（transformer 内）；vae-untiled 候选 VAE decode 单段 −43.7%（11.41→6.40s）但 generate 仅 −0.98%、peak 16.44 GB、swap +227 MB → STOP
archive_only: true
started_utc: 2026-11-06T11:24:51Z
finished_utc: 2026-11-06T13:30:00Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
  - enginetailor-engine-design
  - metal-profile-report
recipes:
  - written: vae-tile-removal-saves-little-at-image-scale-while-tripling-peak (ANTI)
  - consulted:
      - ane-resident-mlp-gain-needs-unified-memory-headroom (held: peak/swap guards)
      - mlx-lazy-node-construction-is-not-submission (held: mx.eval boundary)
      - semantic-review-catches-what-numeric-gate-passes (held: RGB comparison)
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/, gitignored)
---

# Round 11 — 高分辨率路径组合基线 + VAE decode tiling lever

> **状态：测量型任务，终态 `KEEP`（组合基线）+ `STOP`（vae-untiled 候选）**
> 本文件静态部分（选择、机制、协议、判据）在首个候选臂前已冻结于 issue
> #198 comment 6683090674；数字表为回填。

## 1. 结论

**组合基线 KEEP（测量）；vae-untiled 候选 STOP（预注册 falsifier 命中）**

- **组合基线（BM64 retile + step-cache r=0.25，latest main 4aadb6c）**：
  - 512×512：process **149.98 s**（generate 147.44 s），MLX peak 5.81 GB，
    swap 1758.56→1758.56 MB（平），RGB 33cf2be0… 与冻结候选 RGB 逐字节一致，
    step-cache skip 10/hit 10，BM64 tiled 224 calls。
  - 1024×576：process **346.00 s**（generate 343.34 s），VAE decode 6.38 s，
    RGB d9534f86… 与 round 10 frozen 一致，swap 平。
  - 1024×1024：process **645.80 s**（generate 643.10 s），VAE decode **11.41 s**
    （占 generate **1.77%**），MLX peak 5.99 GB，swap 平，BM64 tiled 224 /
    fallback 237，RGB fe3449ce…。
- **1024² 各阶段占比**（10-step trace-OFF 结构参考 + 512² timeline 外推）：
  attention **32.9%** / MLP **65.0%** / 其他 2.1%（transformer 内）；
  text encoder 3.37% / VAE decode 6.15% / host 0.11%（generate 内）。
- **vae-untiled 候选 STOP**：
  - VAE decode 单段 **11.41 → 6.40 s（−43.7%）**，但 generate 仅
    **643.10 → 636.77 s（−0.98%）**（VAE 仅占 generate 1.77%）。
  - **命中预注册 memory falsifier**：MLX peak **5.99 → 16.44 GB**（> 16 GB 物理
    内存），swap **+227 MB**（tiled 臂为 0）。
  - **命中 bit-exact falsifier**：RGB 与 tiled 基线不一致
    （PSNR 53.81 dB，rel-L2 0.00253，max diff 17/255，1.56% 像素 |diff|>1）。
  - hygiene 自证通过：`MemorySaver.__init__` wrapped=True，original
    tiles_per_dim=8 → candidate tiles_per_dim=None。
- **长 prompt text encoder（Lead 要求）**：4278 字中文信息图 prompt，
  text encoder **6.21 → 20.49 s（+14.28 s，占 generate 2.04%）**，
  generate **643.10 → 701.64 s（+9.1%）**，denoise per-step 同步升高
  （20.8 → 22.3 s，两臂热状态不同，为上界估计）。
- **1328² 跳过**（Lead budget 调整，trigger 11995ad8：非实际需求，可选）。

## 2. 选择 / 机制 / falsifier（已预注册，issue #198 comment 6683090674）

- **选择**：先测 BM64+step-cache 组合基线，再从候选池自选方向。
  自选 = **VAE decode tiling lever**（备选：step drift +7.41%）。
- **机制**：`--low-ram` → `MemorySaver.__init__` 安装 `TilingConfig()`
  （vae_decode_tile_size=512, overlap=8 latent）→ `VAETiler.decode_image_tiled`
  Python 双层循环、每 tile 一次 `np.array(mx)` host sync + float32 blend。
  1024²=4 tiles，1328²=9 tiles，overlap 区域解码两次。
- **候选**：`vae-untiled` 用 `TilingConfig(vae_decode_tiles_per_dim=None)`
  使 `VAEUtil.decode` 走单次 `vae.decode(latent)` fallback；其余管线不变。
- **falsifier（预注册）**：
  1. VAE < 5% of 1024² generate → **未命中**（1.77%，但效应因此极小）；
  2. peak 超 16 GB guard（RSS>13.96 GB 或 swap>2 GB） → **命中**
     （MLX peak 16.44 GB，swap +227 MB）；
  3. untiled 不比 tiled 快 → **未命中**（VAE 单段快 43.7%，但 e2e 仅 −0.98%）；
  4. RGB 非 bit-exact → **命中**（PSNR 53.81 dB）。

## 3. 测量协议

- **Harness**：`experiments/qwen-image21-timeline-m4-20261105/measure.py`
  （trace-OFF 40 步 perf / trace-ON 结构）。BM64 经
  `mlx_affine_qmm.install_from_env()` 默认安装（本轮修复：origin/main 的
  measure.py 从未调用它，receipt 缺字段）。
- **双锁**：`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`
  经 `orchestrate.lock_run`；结构跑经 `lock_measure.py` exec（xctrace attach
  落在真实 pid）。
- **一次一测量、前台、fresh process、trace-OFF 不用于性能数字**。
- **Kept 档**：RGB hash + step-cache skip/hit 自证 + candidate hygiene。
- **Dropped 档**：falsifier 命中 → STOP + receipt + recipe。

## 4. 组合基线结果

### 4.1 三分辨率组合基线（BM64 + step-cache 0.25，trace-OFF 40 步）

| 分辨率 | generate (s) | process (s) | VAE decode (s) | text encoder (s) | MLX peak (GB) | swap Δ (MB) | RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512×512 | 147.44 | 149.98 | 0.00* | 6.21 | 5.81 | 0 | 33cf2be0… |
| 1024×576 | 343.34 | 346.00 | 6.38 | 6.22 | 5.99 | 0 | d9534f86… |
| 1024×1024 | 643.10 | 645.80 | 11.41 | 6.21 | 5.99 | 0 | fe3449ce… |

\* 512² latent 64×64 恰好等于单 tile，`VAETiler` 短路为单次 decode，与
1024² 的 4-tile Python 循环开销不同；512² 的实际 VAE GPU 工作记在
`to_image`（1.84 s）。

所有臂：BM64 tiled 224 / fallback 237（M_not_divisible 226、below floor 11），
step-cache skip 10 / reuse 10（r=0.25）。

### 4.2 长 prompt text encoder（Lead 优先级 #2）

| 配置 | generate (s) | text encoder (s) | denoise/step (s) | swap Δ (MB) |
| --- | ---: | ---: | ---: | ---: |
| composition-en (210 字) | 643.10 | 6.21 | 20.8 | 0 |
| long-zh (4278 字) | 701.64 | 20.49 | 22.3 | −152 |

- text encoder **+14.28 s（+230%）**，占 generate **2.04%**。
- generate **+58.54 s（+9.1%）**；denoise per-step +1.5 s（两臂热状态不同，
  为上界估计——参考臂首步含 JIT 26.4 s，长 prompt 臂 per-step cv 更低）。
- 长 prompt 臂 swap 净降 152 MB（系统回收），MLX peak 6.00 GB（+0.01 GB）。

## 5. vae-untiled 候选实验（STOP）

### 5.1 1024² 配对（baseline → candidate，同 harness、同锁、同 seed 42）

| 指标 | tiled 基线 | vae-untiled 候选 | Δ |
| --- | ---: | ---: | ---: |
| generate (s) | 643.10 | 636.77 | **−0.98%** |
| process (s) | 645.80 | 639.75 | −0.94% |
| VAE decode 段 (s) | 11.41 | 6.40 | **−43.7%** |
| MLX peak (GB) | 5.99 | **16.44** | **+174%** |
| swap Δ (MB) | 0 | **+227** | falsifier |
| RGB bit-exact | yes | **no** | falsifier |

- **机制验证**：candidate_stats 证明 `MemorySaver.__init__` wrapped，
  original tiles_per_dim=8 → candidate None（hygiene PASS）。
- **为什么 e2e 只有 −0.98%**：VAE decode 仅占 1024² generate 的 1.77%；
  节省的 5.01 s 被 625 s denoise 稀释。
- **为什么 peak 爆**：untiled 单次 decode 需同时持有完整 128×128 latent
  激活（tiled 每次只物化 64×64），MLX peak 16.44 GB > 16 GB 物理内存，
  触发 swap +227 MB。
- **为什么非 bit-exact**：untiled 走不同累加顺序，浮点结果漂移
  （PSNR 53.81 dB，rel-L2 0.00253）；1.56% 像素 |diff|>1，0.03% >4。

### 5.2 判定

**STOP**——命中预注册 memory + bit-exact 两条 falsifier，且 e2e 收益
（−0.98%）低于稳定正配对门槛。VAE decode 在 1024² 不是值得动的瓶颈；
若未来 1328²+（9 tiles）VAE 占比升至 >5%，可重开（见 recipe）。

## 6. 1024² 结构 / 阶段分解

### 6.1 阶段占比（10-step trace-OFF 参考，generate 184.07 s）

| 阶段 | 时长 (s) | 占 generate |
| --- | ---: | ---: |
| text encoder (text_cache) | 6.21 | 3.37% |
| transformer denoise（32 block × 10 step，含 host loop） | 166.34 | 90.47% |
| VAE decode | 11.32 | 6.15% |
| prompt_encode + to_image + save | 0.20 | 0.11% |

- 10-step 参考 RGB d6e2ea2a… 与 trace-ON 结构臂逐字节一致（A/A PASS）。
- **attention / MLP 划分**（transformer 内）：attention **32.9%**、
  MLP **65.0%**、其他 2.1%——来自 512² timeline 的隔离同步分阶段诊断
  （`runs/qwen-image21-timeline-m4-512-20261105/RESULT.md` §7.2）。
  1024² per-block 实测 482 ms vs 512² 136 ms（×3.54），与线性 GEMM 缩放
  （×4）+ sdpa 子项（仅 3.86% of block）一致，故占比方向可信；**精确值
  为外推，未在 1024² 重做隔离诊断**（结构跑 layer host span 仅 10.5 ms，
  是图构建时间、非 GPU 时间）。
- 对应绝对值（transformer 166.34 s）：attention ≈ 54.7 s、MLP ≈ 108.1 s、
  其他 ≈ 3.5 s。

### 6.2 结构装置与已知限制

- 结构跑用 `experiments/qwen-image21-qmm-tiles-20261106/run_hardware.sh`
  （本轮修复：新增 `STEP_CACHE_RATIO` env 透传，否则结构臂漏装 step-cache
  而与 perf 基线不可比；第一跑 round11-struct-1024x1024 因此废弃）。
- **240 s 全窗 capture 的 xctrace save 被 SIGKILL**（exit 137，3.1 GB
  hw.trace 未完成保存，ktrace 峰值 4.2 GB、磁盘 −25 GB）；Chrome trace /
  receipt 完整，gpu.xml / signposts.xml 缺失 → GPU busy 交叉校验未完成。
- 75 s 短窗 capture（round11-struct-1024x1024）成功导出 gpu.xml（37.7 MB）
  / signposts.xml（17.9 MB），但因 step-cache 未透传而废弃；其 GPU 窗口
  112.5 s 仅覆盖前 ~5 步，不足以代表全程。
- **交付限制**：1024² 的 GPU-busy% 与 shader 级 attention/MLP 交叉校验
  未完成；阶段占比基于 host span 外推，非 GPU kernel 时间。

## 7. 验证清单

| 项 | 结果 |
| --- | --- |
| 双锁串行（一次一测量） | PASS |
| BM64 install in measure.py | PASS（receipt qmm_bm64.installed=true, tiles [64,32,32]） |
| step-cache hygiene（skip/hit ≥1） | PASS（所有 40 步臂 skip 10/hit 10；10 步臂 2/2） |
| RGB bit-exact vs frozen（512²） | PASS（33cf2be0…） |
| RGB bit-exact vs round10 frozen（1024×576） | PASS（d9534f86…） |
| trace-ON vs trace-OFF A/A（10 步 1024²） | PASS（d6e2ea2a… 逐字节） |
| candidate hygiene（vae-untiled） | PASS（wrapped, 8→None） |
| pre-registered falsifiers | 2/4 命中 → STOP |
| py_compile（measure.py, candidate_vae_decode.py） | PASS |
| run_hardware.sh STEP_CACHE_RATIO fix | PASS（bash -n + receipt ratio=0.25） |
| smoke / pytest | 未运行（测量型任务；本轮无生产代码语义变更，仅 harness） |

## 8. 交付限制（必须披露）

1. **VAE 候选未做 AB/BA 双向配对**：只跑了 baseline→candidate 单向
   （Lead budget 约束 + falsifier 已命中，反向确认不改变 STOP 结论）。
2. **1024² GPU-busy% / shader 级阶段占比未测**：240 s 全窗 capture 的
   xctrace save 失败；阶段占比为 host span 外推。
3. **1328² 跳过**（Lead 明确降为可选）。
4. **long-zh 臂与 composition-en 臂非同一热状态**：text encoder +14.28 s
   是纯软件段（与热无关），可信；generate +9.1% 含 denoise 漂移，为上界。
5. **512² arm-a（BM64 补丁前）仅作 A/A 参照**，不参与组合基线主张。

## 9. 复现

```bash
PY=/tmp/qwenane313/bin/python
D=experiments/qwen-image21-timeline-m4-20261105
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# 组合基线 1024²（trace-OFF）
$PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  $PY $D/measure.py --snapshot $SNAP --output /tmp/r11-base \
    --width 1024 --height 1024 --steps 40 --step-cache-ratio 0.25

# vae-untiled 候选
$PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  $PY $D/measure.py --snapshot $SNAP --output /tmp/r11-cand \
    --width 1024 --height 1024 --steps 40 --step-cache-ratio 0.25 \
    --candidate vae-untiled

# 结构跑（需先修 STEP_CACHE_RATIO 透传，本轮已修）
WIDTH=1024 HEIGHT=1024 STEP_CACHE_RATIO=0.25 TIME_LIMIT=240s \
  bash experiments/qwen-image21-qmm-tiles-20261106/run_hardware.sh \
    $PY $D $SNAP /tmp/r11-struct none 10
```

## 10. 重开条件

- **vae-untiled**：1328²+（≥9 tiles）且 VAE 占 generate >5%；
  或找到不增 peak 的 untiled 实现（如分块 host 暂存 + 无 overlap blend）。
  需新预注册 + AB/BA + 新结构对。
- **1024² GPU 交叉校验**：单进程 150 s 短窗 capture（避开 240 s save 失败）
  或分段 capture，补 GPU-busy% 与 shader attention/MLP。
- **长 prompt text encoder**：若要优化，需新候选（如长 prompt 的 text
  encoder 分块 / 缓存）+ 四例五维 review。
