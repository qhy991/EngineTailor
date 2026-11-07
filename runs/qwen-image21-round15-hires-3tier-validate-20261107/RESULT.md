---
slug: qwen-image21-round15-hires-3tier-validate-20261107
round: 15
issue: https://github.com/qhy991/EngineTailor/issues/210
branch: agent/qwen-image-highres-resume-247c9ad1e967
base_commit: 0d18928
target: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
hardware: Mac mini M4 16 GB
workload: 512x512 / 1024x1024 / 1328x1328, 40 steps, guidance 1, linear, low_ram, seed 42, prompt composition-en; fresh-process before/after per tier
lever: 高分辨率 + 长 prompt 方向的收敛判定：三档 fresh-process before/after（before = stock 路径 QWENIMG_QMM_BM64=0 + step-cache 关；after = 当前 tip BM64 默认开 + step-cache r=0.25）；1328² 首次进测量
verdict: KEEP（三档验证数据，archive_only）+ 方向收敛判定 NOT-WORTH
effect: process −26.2% / −26.3% / −24.6%，generate −26.4% / −26.4% / −24.6%（512² / 1024² / 1328²）；1328² 首次测量：before 1610.17 s → after 1214.46 s，peak 5.58 GB（与 1024² 持平）、臂内 Swapouts +0、VAE 占比 1.3%；1328² BM64 全回退（tiled 0/461）→ 该档增益纯 step-cache；after-512²/1024² RGB 与 round-11 冻结组合基线逐字节一致，before-512² 与 round-6 冻结 stock 逐字节一致
archive_only: true
started_utc: 2026-11-07T02:03:01Z
finished_utc: 2026-11-07T05:43:44Z
skills:
  - enginetailor-measurement-design
  - enginetailor-profiling
recipes:
  - consulted:
      - attention-effective-tflops-prices-the-kernel-route (round 8 ANTI, 本判定沿用)
      - vae-tile-removal-saves-little-at-image-scale-while-tripling-peak (round 11 ANTI)
raw_evidence: local (experiments/qwen-image21-timeline-m4-20261105/runs/r15-combined-3tier/, gitignored; 实测工作树 src/EngineTailor/qwen-image-hires-a7e320efc19d @ 0d18928)
---

# Round 15（#210，Multi-SA 第二棒）— 三档 fresh-process before/after + 方向收敛判定

> 测量在 `qwen-image-hires-a7e320efc19d` 工作树（同 commit 0d18928）执行，
> 接续停在 10:49 的前一棒 worker（runner 脚本带断点续跑，已完成臂按 receipt 跳过）；
> 归档与 PR 落在本分支。六臂全部 `status=complete`。

## 1. 任务（issue #210）

1. 确认工作树/分支状态与最近一次 KEEP 提交（main 09eaaec）——见 §2。
2. 接续「高分辨率 1024²/1328² 路径 + 长 prompt encoder + 组合」方向，
   跑一次 fresh-process 的 before/after（1024²、1328²、512² 各一档），
   给出每档 median ms 与相对基线变化——见 §3 协议、§4 结果。
3. 若该方向已收敛（NOT-WORTH），从 backlog 选下一个候选并说明依据——见 §5。

## 2. 状态确认（任务 1）

- 实测工作树：`src/EngineTailor/qwen-image-hires-a7e320efc19d`，分支
  `agent/qwen-image-hires-a7e320efc19d` @ **0d18928**（dlite 线 tip）；
  本 ticket 工作树分支 `agent/qwen-image-highres-resume-247c9ad1e967` 同 @ 0d18928。
- `main` @ **09eaaec**（#188 round 6 qmm BM64 KEEP）= 指定 KEEP 提交；
  分支领先 7 提交、0 落后（含 #191 BM64 默认开、#197 step-cache 默认开、
  #199 round-11 组合基线、#202 round-12 机制、#206 round-14 归档）。
- 冻结参照（round 11，同机同 harness）：组合基线 process
  512² **149.98 s** / 1024×576 346.00 s / 1024² **645.80 s**；
  1328² 从未测过（round 11/12 按 Lead 规则跳过）。

## 3. 测量协议（任务 2，预注册）

- **Harness**：`experiments/qwen-image21-timeline-m4-20261105/measure.py`，
  trace-OFF（性能口径）、40 步、guidance 1、linear、seed 42、
  prompt composition-en、`--low-ram`。
- **双臂定义**（每档一对，背靠背，锁内串行 + fresh process）：
  - `before` = stock 路径：`QWENIMG_QMM_BM64=0`（receipt qmm installed=false）
    且不带 `--step-cache-ratio`（step-cache 关）。
  - `after` = 当前 tip：BM64 默认开（install_from_env）+
    `--step-cache-ratio 0.25`。
- **纪律**：双 Metal 锁（`/tmp/enginetailor-metal.lock` +
  `~/.cache/enginetailor/metal-measure.lock`，`--acquire-order argument`）；
  一次一臂、前台、fresh process；每臂记录 vm_stat swap 前后；
  Core AI 禁用（未开 xctrace）。
- **runner**：`experiments/qwen-image21-timeline-m4-20261105/scripts/run_round15_3tier.sh`
  （6 臂顺序：512² 对 → 1024² 对 → 1328² 对；带断点续跑）。
- **分析**：`scripts/analyze_round15.py`（读 receipt.json，出 per-tier 表 +
  `analysis_round15.json`）。per-step median 口径：剔 t=0（JIT 首步）与
  step-cache 复用步（receipt `step_cache.reused_steps`），对计算步取中位数。
- **收敛判定标准（预注册）**：方向内候选（VAE 杠杆 / SDPA 内核 /
  token 截断 / text-encoder 数学改动）若 (a) 已有同数学 A/A 或 reviewed
  falsifier 命中记录，且 (b) 本轮三档数据不引入新触发条件（如 1328²
  VAE 占比 >5%、peak 触 swap），则判 **NOT-WORTH（方向收敛）**；
  1328² 首次数据若出现新触发条件则按重开条件路由。

## 4. 结果（任务 2）

六臂全部完成（fresh-process、双锁、trace-OFF、seed 42、composition-en、40 步）。
每档 before→after：

| 档 | 指标 | before（stock） | after（tip） | Δ |
| --- | --- | --- | --- | --- |
| 512² | process s | 204.04 | 150.49 | **−53.55（−26.2%）** |
| 512² | generate s | 200.55 | 147.63 | **−52.92（−26.4%）** |
| 512² | per-step median ms | 4,912.7（n=39） | 4,666.7（n=29，reuse 10） | −5.0% |
| 512² | mlx peak GB / max RSS GB | 5.41 / 4.17 | 5.41 / 5.11 | 持平 / +0.93 |
| 512² | 臂内 Swapouts | +0 | +0 | 干净 |
| 512² | RGB | `dc515400…`＝round-6 冻结 stock 逐字节一致 | `33cf2be0…`＝round-11 冻结组合基线逐字节一致 | step-cache 轨迹差（预期内，质量裁定 #197） |
| 1024² | process s | 875.36 | 645.13 | **−230.23（−26.3%）** |
| 1024² | generate s | 871.95 | 641.88 | **−230.07（−26.4%）** |
| 1024² | per-step median ms | 21,219.6（n=39） | 20,816.5（n=29，reuse 10） | −1.9% |
| 1024² | mlx peak GB / max RSS GB | 5.58 / 5.08 | 5.58 / 5.11 | 持平 |
| 1024² | 臂内 Swapouts | +0 | +0 | 干净 |
| 1024² | RGB | `535ad916…` | `fe3449ce…`＝round-11 冻结组合基线逐字节一致 | 同上 |
| 1328²（首测） | process s | 1,610.17 | 1,214.46 | **−395.71（−24.6%）** |
| 1328²（首测） | generate s | 1,606.80 | 1,211.07 | **−395.73（−24.6%）** |
| 1328²（首测） | per-step median ms | 39,357.4（n=39） | 39,360.8（n=29，reuse 10） | +0.01%（持平） |
| 1328²（首测） | mlx peak GB / max RSS GB | 5.58 / 5.08 | 5.58 / 5.08 | 持平 |
| 1328²（首测） | 臂内 Swapouts | +0 | +0 | 干净 |
| 1328²（首测） | RGB | `d12fc370…` | `0ef686a1…` | 无冻结参照（首测建档） |

加速比（before/after）：512² **1.356×**、1024² **1.357×**、1328² **1.326×**。

**hygiene 自证**：before 臂 `qmm_bm64.installed=false`、step-cache
`active=false`；after 臂 BM64 安装 + step-cache `skip_count=10 /
reuse_hits=10`（reused_steps 各档 receipt 在案）。after-512² BM64
tiled 224 / fallback 237，after-1024² 同 224/237。

**与 mflux 的对照**：before 臂即仓内 stock 路径（mflux 0.22.0 语义：
BM64 回退、step-cache 关，仅叠加测量仪器）；before-512² RGB 与 round-6
冻结 stock 逐字节一致，证明 before ≡ stock。故上表 Δ 即「当前 tip 相对
mflux stock」的端到端收益：三档 generate 均 −24.6% ~ −26.4%。
（未另装上游 mflux 进程做独立对照，见 §7。）

**1328² 首测三个新事实**：

1. **BM64 在 1328² 全回退**：after 臂 tiled 0 / fallback 461（512²/1024²
   为 224/237）。per-step median 39357.4 → 39360.8 ms（+0.01%，持平），
   该档 −24.6% 全部来自 step-cache（reuse 10/40 步）。
2. **peak 不随分辨率涨**：1328² mlx peak 5.578 GB = 1024² 的 5.577 GB，
   max RSS 5.08 GB 持平，臂内 Swapouts +0 —— 16 GB 机内存余量充足，
   round-11 的 peak 触发条件（VAE untiled 16.44 GB）与本路径无关。
3. **VAE 占比 1.3%**（20.45/1606.80 s；after 1.7%），远低于预注册 5%
   触发线；per-step 缩放 21.2 s（1024²）→ 39.4 s（1328²）= ×1.85，
   对像素比 ×1.68 略超线性，与 attention 占比随分辨率上升一致
   （round-8 已定价内核上限，非新杠杆）。

**跨日复测一致性**：after-1024² 645.13 s vs round-11 冻结值 645.80 s
（差 0.1%）；after-512² 150.49 s vs 149.98 s（差 0.3%）；RGB 均逐字节一致。

**串联记录**：after-1024² 臂排队 ~10 min、after-1328² 臂排队 ~33 min
等 DLite 线释放双 Metal 锁（runner.log 时间戳在案）；排队不计入测量窗，
各臂窗内 Swapouts +0。

## 5. 方向收敛判定 + 下一候选（任务 3）

### 5.1 方向内候选的既有处置（判定依据汇总）

「高分辨率 1024²/1328² 路径 + 长 prompt encoder + 组合」方向内已试
候选与机制证据（同一 (model,hardware) 线，近 48 h 内）：

| 候选 | 轮次 | 处置 | 关键证据 |
| --- | --- | --- | --- |
| qmm BM64 retile | r6/r7 | KEEP（已默认开） | 512² −5.93% / 1024×576 −4.97% geomean，bit-exact |
| step-cache r=0.25 | r10 | KEEP（owner override 默认开） | 512² −24.39% / 1024×576 −24.36% AB/BA；质量 3/4 + poster-zh-1024 已知限制 |
| SDPA/attention 内核变体（8 个位级安全变体） | r8 | STOP | stock 有效 TFLOPS = 可测峰 87.1%/90.0%；完美内核上限 0.47%/0.74% e2e，低于协议可重复性 1.6–2.7pp 3–5×（recipe: attention-effective-tflops-prices-the-kernel-route） |
| elementwise fusion（modulate hoist） | r9 | STOP | bit-exact A/A 但 512² 配对 geomean +0.378% 变慢 |
| VAE untiled | r11 | STOP | VAE 单段 −43.7% 但 e2e 仅 −0.98%；peak 5.99→16.44 GB + swap +227 MB + 非 bit-exact（双 falsifier） |
| 长 prompt 机制（text_len 轴 + forced-eval 落点） | r12 | KEEP（机制，archive_only） | +1.57 s/step 落在 attention（占差 93%），MLP 恒定 |
| token-cap 512（文本截断） | r12 | STOP | 性能 −10.1% 有效但 long-zh Vision rubric FAIL 5/5（语义 falsifier） |
| 长 prompt joint attention 内核 | r14 (ApxInf) | 无头可挖 | kv=1079→3058 边际 ~3.1 TFLOPS ≈ 全引擎 ~3.5 TFLOPS（已在吞吐）；concat 拷贝 ~40 ms/step 小项 |
| text-encoder causal SDPA 快路径 | r14 (ApxInf) | ENABLE | 三例 A/A bit-exact，text_encode −0.84 s 配对 |
| text-prefix K/V 每步重算核查 | r14 (ApxInf) | 无免费收益 | calls=1/请求，循环内不重算 |

### 5.2 本轮三档数据引入的新触发条件检查

按 §3 预注册标准逐项核对 1328² 首测数据：

| 触发条件 | 实测 | 判定 |
| --- | --- | --- |
| 1328² VAE 占比 >5% | 1.27%（before）/ 1.70%（after） | 未触发 |
| peak 触 swap / 超 16 GB 余量 | mlx peak 5.578 GB（=1024²），max RSS 5.08 GB，臂内 Swapouts +0 | 未触发 |
| per-step 缩放异常 | ×1.85 vs 像素 ×1.68，略超线性，与 attention 占比上升一致（r8 已定价） | 未触发 |
| BM64 1328² 全回退 | tiled 0/461，per-step 持平 —— 是 BM64 杠杆的**适用边界**（tile 合法性），不产生新杠杆，但作为 backlog 条目记录（见 §5.4 备选） | 记录在案 |

### 5.3 判定

**NOT-WORTH（方向收敛）**。依据：方向内候选全部已有终局处置
（KEEP 两项已进默认路径，其余 STOP/无头可挖，见 §5.1），且本轮三档
数据未引入任何预注册新触发条件（§5.2）。组合栈（BM64 + step-cache
r=0.25）在三档分辨率上稳定交付 −24.6% ~ −26.4% generate，跨日与
round-11 冻结值复测一致（≤0.3%），该方向作为优化前沿关闭；
已 KEEP 项的既有结论不受影响（1328² 无回归、peak/swap 干净）。

### 5.4 下一候选（backlog 选择）

**选定：text-encoder 权重磁盘 I/O 与 GPU 计算的 prefetch 重叠**
（round-14 标价：encode 段内 ~5.8 s 串行磁盘 I/O）。

选择依据：

1. **剩余最大单项**：长 prompt 开销的 52% 在一次性段（round-14：
   一次性 +20.2 s = encode +9.33 / text_cache +9.58 / prepare +1.34），
   其中 5.8 s 串行 I/O 是已标价的最大可重叠段；fresh-process 每请求
   都付，三档通吃（512² 口径 ≈ process 的 3.9%）。
2. **位级安全类**：调度/重叠杠杆，不改数学，A/A 验证成本低，
   falsifier 明确（encode 窗口不缩或 peak/RSS 通胀即 STOP）。
3. 备选按序：text_cache Q4→MPP（~0.8 s，需 padded-M 复核）；**本轮新增
   backlog 条目**——BM64 padded-M 扩展到 1328²（1328² 现全回退，按
   1024² 类比 per-step ~−1.9% ≈ generate −23 s，与 Q4→MPP 同一个
   padded-M 问题可并案探测）；token 合并（语义杠杆，缺
   reviewed-tolerance + long-zh Vision 质量通道，与 r12 token-cap 同一
   阻塞，不选）。

## 6. 验证清单

- [x] 6/6 臂 `status=complete`（receipt 在案，原始路径见 raw_evidence）
- [x] 每臂 fresh process + 双 Metal 锁，一次一臂（runner.log 起止时间戳）
- [x] trace-OFF 性能口径；seed 42 / composition-en / 40 步 / low_ram 固定
- [x] 每臂 vm_stat 前后记录：六臂 Swapouts 全部 +0（swap 干净窗口成立）
- [x] 每臂 peak 记录：mlx_peak 与 max_rss 均入 receipt
- [x] 双臂 hygiene 自证（qmm installed false/true、step-cache active、
      skip/hit 计数、tiled/fallback 分解）
- [x] RGB 对照：before-512²＝round-6 冻结 stock、after-512²/1024²＝
      round-11 冻结组合基线，逐字节一致；1328² 首测建档无参照（§7）
- [x] 与 DLite 线串联排队记录（after-1024² ~10 min、after-1328² ~33 min，
      排队在测量窗外）
- [x] 收敛判定按 §3 预注册标准执行（§5.2 逐项核对）

## 7. 交付限制

- 1328² 为首次测量，无冻结 RGB 参照；before/after 轨迹差由 step-cache
  预期内引入（r=0.25 质量裁定见 #197），1328² 质量未单独走 Vision 评审。
- 每档每臂单样本（协议为 fresh-process 单臂配对，非重复 AB/BA）；
  可复现性由 after-512²/1024² 与 round-11 冻结值跨日一致（≤0.3%）支撑。
- 「与 mflux 对照」口径 = 仓内 stock 路径（mflux 0.22.0 语义 + 测量仪器），
  非独立安装的上游 mflux 进程；等价性证据 = before-512² RGB 与 round-6
  冻结 stock 逐字节一致。
- 原始 receipts / runner.log / 图像本地保留（gitignored）；归档含
  runner/analysis 脚本与本文件数字。

## 8. 复现

```bash
PY=/tmp/qwenane313/bin/python
D=experiments/qwen-image21-timeline-m4-20261105
bash $D/scripts/run_round15_3tier.sh     # 6 臂顺序执行（runner 自带双锁 + 断点续跑）
$PY $D/scripts/analyze_round15.py        # 汇总表 + analysis_round15.json
```
