# 第 117 轮 #521 — 两条未普查 M4 lane 的利用率普查：预登记

**本文件在任何测量之前写定并提交。** 测量之后只允许**补**观测；判据、分母口径、
指标选择规则、shape 菜单和结论句式不得修改。若发现规则不可用，必须在 RESULT 里
写明「规则 X 在测量后被改动，原因 Y」，并保留旧结果。

本轮的预登记 commit 就是本文件所在 commit；RESULT.md 会引用它。probe 脚本与本
文件同 commit 固定，测量后只允许修 bug（必须逐条记录），不得改判据。

---

## 0. 范围决定：为什么只测 2 条 lane

issue 列了 4 条未普查 lane。按 issue 纪律「不许把 M4 的结论外推到 M1 Pro / M2」
和 #508：

| lane | 目标硬件 | 本机 | 本轮处理 |
|---|---|---|---|
| `qwen3-06b-m4-bf16` / `-ctx` / `-realqa-v1` | **Apple M4** | Apple M4 | **测**（本轮主对象） |
| `qwen-image21` 的 **VAE decode** 段 | **Apple M4** | Apple M4 | **测**（本轮主对象） |
| `qwen3-asr-17b-m2-bf16-offline-v1` | **Apple M2** | Apple M4 | **不测**：目标硬件不在本机。M4 上的 shape 数字不是该 lane 的利用率，不外推。 |
| `qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1` | **Apple M1 Pro** | Apple M4 | **不测**：同上。 |

这两条被排除的 lane 不是「权重不在本机」——权重在 `Agent4Kernel/models/` 下——但
**目标硬件不在本机**。#508 已经证明不同机器的平台曲线不同，所以在 M4 上测 M2/M1 Pro
的 shape 只能得到「这些 shape 在 M4 上的利用率」，不能回答 issue 问的「该 lane 是否
有真缺口」。本轮不把这种数字冒充 lane 结论；若后续有 M2 / M1 Pro 窗口，应按同一
PLAN 补测。

**不重跑 #488 已测的 4 个 target**（qwen-image21 整体、minicpm5、minicpm-ocr-jev、
clef）。本轮 VAE 只测 **decode 段**，不测 denoise transformer / text encoder；
qwen3-06b 是 #488 没覆盖的新 lane。

---

## 1. 机器与分母：复用 #488 的实测天花板，不重测

本机身份（测量前采集）：

| 项 | 本轮值 | #488 测量时 | 是否同一台 |
|---|---|---|---|
| CPU | Apple M4 | Apple M4 | 是 |
| 内存 | 16 GiB | 16 GiB | 是 |
| OS | macOS 27.0.1 (26A434) | macOS 27.0.1 (26A434) | 是 |
| MLX | 0.32.3（`clef-m4-env`） | 0.32.3（`clef-m4-env`） | 是 |
| GPU 代 | `applegpu_g16g` | `applegpu_g16g` | 是 |

因此按 issue 要求**复用** #488 已实测的分母，不重测天花板：

| 量 | 值 | 出处 |
|---|---|---|
| `C_compute` | **3.6266 TFLOP/s** | `runs/mlx-op-utilization-20261117/RESULT.md` §1.2 |
| `C_bw_rw` | **96.7 GB/s** | 同上 |
| `C_bw_read`（仅诊断） | 101.7 GB/s | 同上 |
| `t_floor` | **0.1007 ms** | 同上 |
| `AI*` | **37.49 FLOP/byte** | 3.6266e12 / 96.7e9 |

同尺寸基复用 #488 的 R+W 尺寸扫描（`mx.negative`，2×nbytes）：

| 缓冲 | GB/s |
|---:|---:|
| 4 MB | 32.1 |
| 16 MB | 56.7 |
| 64 MB | 81.3 |
| 256 MB | 91.4 |
| 512 MB | 93.6 |
| 1024 MB | 96.7 |

**方向性随数字读**（照抄 #488，不重新解释）：

- `C_bw_rw` 未进平台（512 MB → 1 GiB 仍涨 3.2%），所以它是**下界**，所有带宽
  利用率是**上界**；
- bytes 按**理想流量**（每输入读一次、每输出写一次），真实流量更大，所以带宽
  利用率同时又是**下界**；
- 两个方向独立成立，不互相抵消；
- `util_floor_sub` 是上界（地板含少量真实 kernel 时间）。

若机器身份、MLX 版本或 GPU 代与上表不符，**停止测量**，不把 #488 的分母套上来。

---

## 2. 测量前预检（不通过就不测）

在 `orchestrate.lock_run` 持两把锁启动 probe 后、第一个 cell 之前，脚本检查并写入
JSON `precheck`：

1. **两把 Metal 锁真实继承**：`/tmp/enginetailor-metal.lock` 与
   `~/.cache/enginetailor/metal-measure.lock` 的 inode 在本进程 fd 3..255 中都能
   找到（`orchestrate.lock_run.inherited_lock_fds`），且两个都找到；否则 abort。
2. **1-min load average < 4.0**（`os.getloadavg()[0]`）。
3. **无竞争 GPU 客户端**：`pgrep -fl 'metal_text_probe|lfm3-bucket-window|ef3_round|probe_ops.py'`
   为空（本脚本名是 `probe_utilization.py`，不匹配自己）。检查在测量开始时做一次；
   若测量中途出现，只记录，不追溯 void 已完成段。
4. **磁盘**：随机张量不落盘，只写 JSON；`df -h /` 记录可用空间。
5. **swap / thermal**：随每段记录；段内 swapouts Δ>2000 页判该段 VOID。

任何 1–3 失败：打印 `PRECHECK FAIL`，退出码 3，不产生 cell。等窗口恢复后再跑；
**不放松阈值**。

---

## 3. 本轮测什么：shape 从 target spec / 模型 config 读，不自己编

### 3.1 lane A — qwen3-06b family（M4）

模型：`Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`，
BF16。config：`hidden 1024 / inter 3072 / 28 layers / 16 q / 8 kv / head_dim 128 /
vocab 151936 / rms_eps 1e-6 / rope_theta 1e6`。

workload 出处：

- `targets/qwen3-06b-m4-bf16/experiment.json`：standard 512/128、short 128/128、
  long-input 1024/128、long-output 128/256、max_context 2048；
- `targets/qwen3-06b-m4-bf16-ctx/experiment.json`：ctx-1k 1024、ctx-4k 4096、
  ctx-16k 16384，各 128 steps；
- `targets/qwen3-06b-m4-bf16-realqa-v1`：prompt 512 / steps 128 / max_context 2048。

| op 曲线 | 固定形状 | 档（rung） | 生产 rung | 指标 |
|---|---|---|---|---|
| `gemm.bf16.qkv` | K1024 N4096 | M 64/128/256/512/1024 | 512（prompt 512） | TFLOPS |
| `gemm.bf16.gate_up` | K1024 N6144 | M 64/128/256/512/1024 | 512 | TFLOPS |
| `gemm.bf16.down` | K3072 N1024 | M 64/128/256/512/1024 | 512 | TFLOPS |
| `gemv.bf16.proj` | N6144 | K 512/1024/2048/3072/4096 | 1024 | GB/s |
| `gemv.bf16.lm_head` | N151936 | K 512/1024/2048/4096 | 1024 | GB/s |
| `sdpa.prefill.d128.gqa` | H16/kv8 D128 causal | T 512/1024/2048/4096/16384 | 512/1024/4096/16384 | TFLOPS |
| `sdpa.decode.d128.gqa` | H16/kv8 D128 Tq=1 | Tkv 512/1024/2048/4096 | 512/1024/16384 | GB/s |
| `rms_norm.hidden` | D1024 | T 1/8/64/512/2048/16384 | 1（decode）/512/16384 | GB/s |
| `rms_norm.qk` | H16 D128 | T 1/64/512/2048/16384 | 1/512/16384 | GB/s |
| `rope.d128` | H16 D128 | T 1/64/512/2048/16384 | 1/512/16384 | GB/s |
| `elem.silu` | D3072 | T 1/64/512/2048/16384 | 1/512/16384 | GB/s |
| `elem.add` | D1024 | T 1/64/512/2048/16384 | 1/512/16384 | GB/s |
| `embed.gather` | V151936 D1024 | L 1/8/64/512/2048 | 1/512 | GB/s |
| `transpose.bhtd` | H16 D128 | T 512/1024/4096/16384 | 512/16384 | GB/s |

计时：默认 31 reps；M=1024 GEMM、T=16384 SDPA 用 9 reps；T=16384 的 SDPA 若单次
>0.5 s 用 5 reps。所有 rung 的 reps 写进 JSON。

### 3.2 lane B — qwen-image21 VAE decode（M4）

目标：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`，输出 512×512 或
1024×576。VAE 源码锚定 mflux commit
`f0bf9cf0506a2ae15115af1c72e3dc0093e41597`，`Qwen-Image-2.1` 的
`Qwen21VAE.decode`（`qwen21_vae.py` → `qwen21_decoder.py` → `blocks.py`）。

架构常量（从源码读）：`z_dim=64`、`decoder_base_dim=144`、`dim_mult=[1,2,4,8,8]`、
`num_res_blocks=2`、`spatial_scale=16`、单帧、NCHW 输入在每次 conv 前后转 NHWC。
512×512 的 latent 是 **32×32×64**；1024×576 的 latent 是 **64×36×64**。

解码器阶段（`Decoder.__call__` 的 dims 顺序）：

| 阶段 | 空间 | 通道 | 主要 op |
|---|---|---|---|
| conv_in | 32×32（或 64×36） | 64 → 1152 | 3×3 conv |
| mid | 32×32 | 1152 → 1152 | 2×res + 1×attention |
| up1 | 32→64 | 1152 → 1152 | 3×res + 3×3 conv + DupUp |
| up2 | 64→128 | 1152 → 576 | 3×res + 3×3 conv + DupUp |
| up3 | 128→256 | 576 → 288 | 3×res + 3×3 conv + DupUp |
| up4 | 256→512 | 288 → 144 | 3×res（无 upsample） |
| conv_out | 512×512 | 144 → 4 | 3×3 conv |

| op 曲线 | 档（rung） | 生产 rung | 指标 |
|---|---|---|---|
| `vae.conv3x3` | 11 个 stage shape（见 §3.2.1） | 全部 | TFLOPS（AI<37.49 时按规则转 GB/s） |
| `vae.conv1x1` | 7 个 stage shape | 全部 | TFLOPS/GB/s |
| `vae.norm_silu` | 6 个 NCHW shape | 全部 | GB/s |
| `vae.attention` | T 256/576/1024/2304，C1152 | 1024（512²）、2304（1024×576） | TFLOPS |
| `vae.add` | 6 个 NCHW shape | 全部 | GB/s |
| `vae.dup_up` | 4 个 NCHW shape | 全部 | GB/s |
| `vae.transpose` | 4 个 NCHW↔NHWC shape | 全部 | GB/s |
| `vae.norm_only` / `vae.silu_only` | (1,1152,32,32) 各 1 档 | 诊断用 | GB/s |

3.2.1 conv3x3 的 11 个 stage shape（NHWC，weight `(C_out,KH,KW,C_in)`）：

512×512：
1. (1,32,32,64) × (1152,64,3,3)
2. (1,32,32,1152) × (1152,1152,3,3)
3. (1,64,64,1152) × (1152,1152,3,3)
4. (1,64,64,1152) × (576,1152,3,3)
5. (1,128,128,576) × (288,576,3,3)
6. (1,256,256,288) × (144,288,3,3)
7. (1,512,512,144) × (4,144,3,3)

1024×576：
8. (1,64,36,1152) × (1152,1152,3,3)
9. (1,128,72,576) × (288,576,3,3)
10. (1,256,144,288) × (144,288,3,3)
11. (1,1024,576,144) × (4,144,3,3)

conv1x1 的 7 个 stage shape：post_quant (1,32,32,64)×(64,64,1,1)；attention
to_qkv (1,32,32,1152)×(3456,1152,1,1)；proj (1,32,32,1152)×(1152,1152,1,1)；
shortcut (1,64,64,1152)×(576,1152,1,1)；shortcut (1,128,128,576)×(288,576,1,1)；
shortcut (1,256,256,288)×(144,288,1,1)；(1,1024,576,144)×(4,144,1,1)。

**VAE 范围限制**：只测 decode 的 op，不测 VAE encoder、不跑完整模型、不加载权重；
`vae.attention` 是 mflux `AttentionBlock` 的精确复合（1×1 qkv → matmul → softmax →
matmul → 1×1 proj），不是单 kernel；`vae.norm_silu` 是 ChannelNorm+SiLU 复合。
复合 op 的低利用率可能来自复合，不自动等于「MLX 内核差」，机制必须另给。

### 3.3 lane C/D — ASR、TTS

按 §0，**本轮不测**。RESULT 明说：目标硬件（M2 / M1 Pro）不在本机，无法给出该
lane 的利用率；不拿 M4 的 shape 数字替代。若本机有模型权重也不改变这一点。

---

## 4. 指标选择：机械 roofline，照抄 #488 规则

1. 每个 cell 算 `AI = FLOP / bytes`；
2. `AI* = C_compute / C_bw_rw = 37.49`；
3. `AI >= AI*` → 报 **TFLOPS**，分母 `C_compute`；
4. `AI < AI*` → 报 **GB/s**，分母 `C_bw_rw`。

脚本对每个 cell **同时**算 TFLOPS 和 GB/s、两个利用率，全部写进 JSON；主表只显示
规则选中的那个，另一个随时可复算。**不允许按数字好看与否换指标。**

FLOP / bytes 口径（与 #488 一致）：

| op | FLOP | bytes（理想） |
|---|---|---|
| dense GEMM/GEMV M×K×N | `2·M·K·N` | `(M·K + K·N + M·N)·esize` |
| SDPA prefill causal | `4·B·H·Tq·Tkv·D·0.5` | `(2·B·H·Tq·D + 2·B·Hkv·Tkv·D)·esize` |
| SDPA decode Tq=1 | `4·B·H·1·Tkv·D` | 同上 |
| RMSNorm (T,D) | — | `(2·T·D + D)·esize` |
| RoPE | — | `2·T·H·D·esize` |
| elementwise 一元 | — | `2·size·esize` |
| elementwise 二元 | — | `3·size·esize` |
| embedding gather | — | `2·L·D·esize` |
| transpose | — | `2·size·esize`（in + out） |
| conv2d 3×3/1×1 (N,H,W,C→N,H',W',Co) | `2·N·H'·W'·Co·Cin·KH·KW` | `(N·H·W·Cin + Co·Cin·KH·KW + N·H'·W'·Co)·esize` |
| ChannelNorm+SiLU (N,C,H,W) | — | `2·size·esize`（理想 1R+1W） |
| attention composite (T,C) | `8·T·C² + 4·T²·C` | 权重+输入+输出+中间 qkv/scores 一次，全部列在 JSON `note` |
| DupUp (N,C,H,W) | — | `(in_size + out_size)·esize` |

`esize` 按实际 dtype：BF16=2，F32=4。

---

## 5. 平台 / 小 shape / 同尺寸基的定义（测量前固定）

对每个 op 曲线（`op` + 固定形状组）：

- **平台值** = 该曲线所有 rung 中**最高**的利用率；
- **平台起点** = 利用率首次进入「最高值 95% 以内」的**最小** rung；
- **小 shape 值** = 最小 rung 的利用率；
- **同尺寸基** = 对带宽侧 cell，用 §1 的尺寸扫描中**不超过该 cell 字节数**的最大
  一档作参照；小于 4 MB 的 cell 用 4 MB 档。`util_bw_size_matched = gbs / 参照`。

主分母仍是平台 `C_bw_rw` / `C_compute`；同尺寸基只是诊断，不替换主分母。

---

## 6. 判定式：什么算「真缺口」

issue 要求「同尺寸基下 <80% 才叫真缺口——小 shape 低是 launch 开销，不算」。

对**生产 rung**（每个 op 表里标出的生产 rung；多值时逐个判断）：

| 条件 | 判定 |
|---|---|
| 计算侧（`metric=tflops`）且 `util_compute >= 80%` | GOOD |
| 计算侧且 `util_compute < 80%` | **GAP**（给机制；曲线是否已平台化要一起看） |
| 带宽侧且 `util_bw >= 80%` | GOOD |
| 带宽侧且 `util_bw < 80%` 但 `util_bw_size_matched >= 80%` | SIZE-LIMITED（不是真缺口） |
| 带宽侧且 `util_bw < 80%` 且 `util_bw_size_matched < 80%` | **GAP**（给机制） |
| rung 数 < 4 | 不称平台值；单点只作观测 |

补充：

- 60% 线仍作为 #488 的可比口径列出（GOOD/MARGINAL/LOW），但本轮「真缺口」用
  **80%**。
- 小 shape 的 `util_floor_sub` 若回到平台附近，用来证明它是提交开销主导，不是内核差；
  该列是**上界**，不单独作为 GAP 依据。
- 任何 `>100%` 的 cell 按 #488 的方式解释（流量类别/离散度/分母下界），不改分母。

---

## 7. 结论句式（测量前固定，二选一）

把 §6 的 GAP 按 op 类去重后：

**句式 A（有真缺口）：**

> **「M 个 op 在同尺寸基/计算平台下 <80%，Top-1 是 X（lane/op/份额/上界）」**
> → 下一轮针对性做；份额只用 op 级实测时间 × 生产出现次数算出的**纸面份额**，
> 不冒充 e2e profile。

**句式 B（全部 ≥80%）：**

> **「两条 M4 lane 的全部生产 op 均 ≥80%，零收益在这两条 lane 上被坐实」**
> → 这条线可关，转向「支持更多模型」。

若出现「部分 lane 无法测」：结论必须同时写：

> **「ASR（M2）与 TTS（M1 Pro）本轮无目标硬件，未测；本结论不覆盖它们。」**

**不允许**把「小 shape 低」或「同尺寸基高」算进 M；**不允许**把 ASR/TTS 的
M4 shape 数字写成 lane 结论。

---

## 8. 设备预算与纪律

| 项 | 值 |
|---|---|
| 设备预算 | **≤30 min**（从 lock_run 启动到退出；probe 硬预算 25 min，留 5 min 收尾） |
| 锁 | `/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`，`orchestrate.lock_run` 独占 |
| 测量 pass | 允许 1 次试跑 + 1 次正式跑；两次都记 `device_runs` 与 wall |
| reps | 默认 31；大 shape 按 §3.1/§3.2 降到 9/5，逐 cell 记录 |
| 落盘 | 零张量落盘；只写 `census.json`（gitignored） |
| 改动 | 不改 oracle/gate/判据/MLX/生产代码；只新增 `experiments/lane-utilization-20261118/` 与 `runs/lane-utilization-20261118/` |
| 中途 load >4.0 | 记 `precheck`/section 观测；已开始段照常完成，但结论里标明；不放松阈值 |
| 段 VOID | swapouts Δ>2000 页；该段 cell 标 `void=true`，不进平台值 |

磁盘：`df -h /` 记录；随机张量最大单块 `151936×1024 bf16 ≈ 311 MB`，不经过 f32。

---

## 9. 输出

- `experiments/lane-utilization-20261118/probe_utilization.py`：测量脚本；
- `experiments/lane-utilization-20261118/make_report.py`：从 JSON 机械生成表；
- `runs/lane-utilization-20261118/RESULT.md`：结论 + 表 + 机制 + 限制；
- `runs/lane-utilization-20261118/META.md`：范围、方法、设备账、判据引用；
- `census.json` 不跟踪。

**判据（issue 的四条）**：① PLAN 在测量前 commit；② 每个 op 有正确指标 + ≥4 档；
③ 同尺寸基与小 shape 值分开报；④ 二选一结论。
