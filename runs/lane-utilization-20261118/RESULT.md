---
run: lane-utilization-20261118
issue: 521
round: 117
kind: 利用率普查（只测不改；零模型加载、零生产代码改动、零张量落盘）
device_runs: 3（1 次主普查 + 2 次机制观测；第 2 次机制观测因外部 `apxinf_model` 竞争判 VOID）
device_time: 主普查 9.2 s；机制观测合计 < 20 s（预算 30 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: af7418c4（预登记 `69c340da`；测量脚本修订 `7c74e748`、`af7418c4`）
verdict: 两条 M4 lane 的 26 条 op×metric 曲线中 6 条点估计 <80%（2 条稳健、2 条条件、1 条边际、1 条两档观测）；最大 op 缺口是 VAE `ChannelNorm+SiLU` 7.9%，但按纸面 e2e 上界 ≈0.06%；qwen3 `qkv` GEMM 78.0% 是边际；ASR（M2）/TTS（M1 Pro）无目标硬件，未测
date: 2026-11-18
---

# RESULT — 第 117 轮：qwen3-06b 与 qwen-image21 VAE decode 的利用率普查

**预登记**：[`experiments/lane-utilization-20261118/PLAN.md`](../../experiments/lane-utilization-20261118/PLAN.md)
（commit `69c340da`，在首次测量之前）。probe 脚本同 commit 固定；测量后只补观测，
未改判据、分母口径或指标选择规则。

---

## 0. 结论（issue ④ 的二选一）

**不是「四条 lane 全部 ≥80%，零收益被坐实」**：本轮能测的两条 M4 lane 里有点估计
<80% 的 op。但也不是「找到一个大到值得马上做的 e2e 杠杆」：把缺口按生产 shape 和
出现次数折成纸面 e2e 上界后，最大也只有 **≈0.3–0.7%**。

### 0.1 按 issue 的 80% 线计数

26 条 op×metric 曲线中，**5 条有 ≥4 档的曲线生产 shape 点估计 <80%**，另有
**1 条只有 2 档的观测**（`vae.conv3x3` 终层，27.0/27.9%）也 <80%；按 issue ②
「≥4 档才称平台」，后者不称平台值，只作观测：

| # | lane | op×metric | 平台值 | 生产 shape | 判定 |
|---|---|---|---|---:|---|
| 1 | qwen-image21 VAE | `vae.norm_silu` (GB/s) | **7.9%** | 512² C144 / 256² C288 等 | **稳健 GAP** |
| 2 | qwen-image21 VAE | `vae.conv3x3` 终层 (GB/s) | **27.9%** | 512² 144→4 / 1024×576 144→4 | **2 档观测**（非平台；小 op） |
| 3 | qwen-image21 VAE | `vae.attention` (TFLOPS) | **77.4%** | 512² T=1024 / 1024×576 T=2304 | **GAP（小，2.6 pt）** |
| 4 | qwen-image21 VAE | `vae.dup_up` (GB/s) | **15.7%** | 3 个 up 阶段 | **GAP（条件）** |
| 5 | qwen-image21 VAE | `vae.transpose` (GB/s) | **61.6%** | NCHW→NHWC 生产 shape | **GAP（条件）** |
| 6 | qwen3-06b | `gemm.bf16.qkv` (TFLOPS) | **78.0%** | M512 / M1024 | **边际**（跨度跨 80%） |

- 「条件」= 测的是 standalone 调用；真实图里 `mx.repeat/transpose` 可能被融合进相邻
  add/conv，实际代价可能低于 standalone。
- `vae.conv3x3` 终层与 `vae.conv1x1` 终层是 **2 档带宽观测**（512² 与 1024×576），
  不满足 issue ② 的 ≥4 档，不称「平台」；两点一致时只作观测引用。
- 「边际」= 点估计低于 80，但本 run 的 min/max 跨度跨过 80 线。
- `elem.silu` **不计入**：stock `x*sigmoid(x)` 是 40.6%，但目标路径用
  `mlx_lm.models.activations.swiglu`（`@mx.compile(shapeless=True)`）；本轮的机制
  观测显示编译后 **T16384 = 98.7%**（见 §5.2）。它不是目标路径的缺口。
- `vae.conv3x3` 的计算侧平台值是 **208.6%**，>100% 是算法/分母不匹配（见 §5.3），
  **不作平台缺口**；它的带宽侧终层单独计为 #2。

### 0.2 Top-1（按缺口严重度）

> **`qwen-image21` / VAE decode / `ChannelNorm+SiLU`：平台 7.9%、同尺寸基 9.4%。**
> 这是本轮唯一一个低于 10% 的 op：5 个生产 shape 全部 6.9–7.9%（另有 synthetic C64 1.2%），机制是
> fp32 提升 + 多个未融合 kernel（§5.1）。按 warm op 时间估算约占 VAE 段 20–25%；
> 但按冷启动 VAE 段（512² ≈1.8 s）约 **5%**，按 generate e2e（≈150 s）约 **0.06%**。

### 0.3 Top-1（按纸面 e2e 上界）

> **`qwen3-06b` / prefill / `qkv` GEMM（M512 70.5%、平台 78.0%）+ `down` GEMM
> （M512 74.3%）+ `sdpa.prefill`（T512 52.2%、T1024 71.1%）：合计纸面 e2e 上界
> ≈0.66%**（decode 127×16.1 ms = 2.045 s 作分母；见 §6）。单看 `qkv` 是 **0.27%**。

### 0.4 不能测的两条 lane

> **`qwen3-asr-17b-m2-bf16-offline-v1`（Apple M2）与
> `qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1`（Apple M1 Pro）本轮没有目标硬件，
> 未测；本结论不覆盖它们。** 不拿 M4 上的 shape 数字替代（issue 纪律 + #508）。
> 权重在本机（`Agent4Kernel/models/`）不改变这一点：硬件不是 M2 / M1 Pro。

---

## 1. 范围与目标形状出处

### 1.1 本轮测的两条 lane

| lane | 目标硬件 | 模型/config 出处 | 本轮 shape 出处 |
|---|---|---|---|
| `qwen3-06b-m4-bf16` / `-ctx` / `-realqa-v1` | M4 | `Qwen/Qwen3-0.6B` rev `c1899de2…`：hidden 1024 / inter 3072 / 28 层 / 16 q / 8 kv / D128 / vocab 151936 | `targets/qwen3-06b-m4-bf16/experiment.json`、`…-ctx/experiment.json`、`…-realqa-v1` |
| `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` **VAE decode 段** | M4 | mflux commit `f0bf9cf…`，`Qwen21VAE.decode` / `qwen21_decoder.py` / `blocks.py`：`z_dim=64`、`decoder_base_dim=144`、`dim_mult=[1,2,4,8,8]`、`num_res_blocks=2`、`spatial_scale=16` | 512×512 latent 32×32×64；1024×576 latent 64×36×64 |

### 1.2 VAE 的实际路径：low-RAM 默认 tiling

目标固定 `low_ram: true`（`targets/qwen-image21-…/fc25/collector.py:36`），mflux
`TilingConfig` 默认 `vae_decode_tiles_per_dim=8`、`tile_size=512`、
`vae_decode_overlap=8`（output px；进入 tiler 后换算为 8 latent）。因此：

- **512×512**：latent 32×32，`latent_tile=32` → **单 tile，不切**；
- **1024×576**：latent 64×36，`latent_tile=32×32`、overlap **8 latent**（=128
  output px）、stride 24 → **6 个 tile**（2 个 32×32 全 tile + 2 个 32×12 + 1 个
  16×32 + 1 个 16×12）。

所以 1024×576 的真实 VAE 解码主要重复 **512² 的 32×32 解码 stage**；本报告的
`64×36 / 128×72 / 256×144 / 1024×576` 四档是 **untiled 诊断**，不是目标路径。
RESULT 的判定只把 32×32→512×512 的 stage 当作生产 shape；untiled 四档只作参照。

### 1.3 不重跑 #488 的 4 个 target

不测 qwen-image21 的 denoise/text encoder、minicpm5、minicpm-ocr-jev、clef；
VAE 只测 decode 段。qwen3-06b 是 #488 没覆盖的新 lane。

---

## 2. 分母、预检与设备账

### 2.1 复用 #488 的实测天花板（不重测）

机器身份与 #488 一致：Apple M4 / 16 GiB / macOS 27.0.1 (26A434) / MLX 0.32.3 /
`applegpu_g16g`。按 issue 与 PLAN §1，**不重测**：

| 量 | 值 |
|---|---:|
| `C_compute` | 3.6266 TFLOP/s |
| `C_bw_rw` | 96.7 GB/s（下界；带宽利用率是上界） |
| `C_bw_read`（诊断） | 101.7 GB/s |
| `t_floor` | 0.1007 ms |
| `AI*` | 37.49 FLOP/byte |
| 同尺寸基 | 4 MB 32.1 / 16 MB 56.7 / 64 MB 81.3 / 256 MB 91.4 / 512 MB 93.6 / 1 GiB 96.7 GB/s |

> **读法**：`C_bw_rw` 未进平台 → 带宽利用率是**上界**；bytes 按理想流量 →
> 带宽利用率同时是**下界**；两个方向独立成立。`util_floor_sub` 是上界。

### 2.2 测量前预检（脚本执行并写入 JSON）

主普查 `precheck`（2026-11-18T06:47:03Z）：

- 两把 Metal 锁真实继承：`lock_fds=[3,4]`、`locks_held=true`；
- 1-min load **2.40 < 4.0**；swap used 665 MB；磁盘 12 GiB 可用；
- 竞争 GPU 客户端 `[]`；CPU/M4、16 GiB、build 26A434、MLX 0.32.3 全部匹配；
- `failures=[]`、`passed=true`。

**测量后修订（必须记录）**：第二次机制观测时外部 `apxinf_model … metal_lfm3`
cargo test 正在跑，读数慢了约 3×（`vae.norm_silu` 57.1 ms vs 主普查 19.8 ms；
`stock.silu T16384` 14.9 ms vs 主普查 5.13 ms）→ **该次 VOID，不采用**。随后把
`probe_utilization.py` 的竞争检查扩展到 `apxinf_model|metal_lfm3|cargo test`，
并在干净窗口重跑机制观测。主普查的 precheck 当时是干净的，数字与第一次机制观测
（`stock.silu T16384` 5.19 ms）一致，不受影响。

### 2.3 设备账

| 项 | 值 |
|---|---|
| 预算 | 30 min |
| 主普查 wall | **9.2 s**（118 cells；16 段 swapouts Δ 全 0、thermal 0、无 VOID） |
| 机制观测 | 3 次（第 2 次 VOID；干净的第 3 次见 §5） |
| 合计设备 | **< 30 s**（预算的 <2%） |
| `device_runs` | 3 |
| 锁 | `orchestrate.lock_run` 持两把锁；主普查段前后 `vm_stat` |

---

## 3. 主表：lane × op × 平台利用率 × 同尺寸基 × 判定

「平台值」= 该 op×metric 曲线所有 rung 的最高利用率；「小 shape」= 最小 rung。
判定按 PLAN §6：**GAP** = 平台 <80 且（计算侧或同尺寸基 <80）；**SIZE** = 主分母
<80 但同尺寸基 ≥80（搬运尺寸限制，不是真缺口）；**GOOD** = ≥80；**MARGINAL** =
点估计 <80 但本 run 跨度跨线；**STOCK-ONLY** = stock op 缺口被目标编译路径替代；
**N/A** = >100% 的算法/分母不匹配。

### 3.1 qwen3-06b（M4，BF16）

| op | 指标 | 档数 | 平台值 | 平台档 | 同尺寸基@平台 | 小 shape | 小 shape 档 | 生产 shape 观测 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `gemm.bf16.qkv` | TFLOPS | 5 | **78.0%** | M1024 | n/a | 39.2% | M64 | M512 70.5%、M1024 78.0% | **MARGINAL** |
| `gemm.bf16.gate_up` | TFLOPS | 5 | 89.3% | M1024 | n/a | 46.4% | M64 | M512 80.7%、M1024 89.3% | GOOD |
| `gemm.bf16.down` | TFLOPS | 5 | 85.2% | M1024 | n/a | 31.1% | M64 | M512 74.3%、M1024 85.2% | GOOD（M512 局部 74.3%） |
| `gemv.bf16.proj` | GB/s | 5 | 72.9% | K4096 | 124.3% | 28.6% | K512 | K1024 40.5% | SIZE |
| `gemv.bf16.lm_head` | GB/s | 4 | 98.8% | K2048 | 104.5% | 88.0% | K256 | K1024 93.6% | GOOD |
| `sdpa.prefill.d128.gqa` | TFLOPS | 5 | 89.6% | T4096 | n/a | 52.2% | T512 | T512 52.2%、T1024 71.1%、T4096 89.6%、T16384 86.9% | GOOD（短 T 局部低） |
| `sdpa.decode.d128.gqa` | GB/s | 5 | 79.2% | Tkv16384 | 135.0% | 12.4% | Tkv512 | Tkv512 12.4%、Tkv1024 18.1%、Tkv16384 79.2% | SIZE |
| `rms_norm.hidden` | GB/s | 6 | 80.5% | T16384 | 137.2% | 0.0% | T1 | T512 13.0%、T16384 80.5% | GOOD |
| `rms_norm.qk.h16` | GB/s | 5 | 86.0% | T16384 | 102.3% | 0.1% | T1 | T512 20.9%、T16384 86.0% | GOOD |
| `rms_norm.qk.h8` | GB/s | 5 | 73.4% | T16384 | 125.2% | 0.0% | T1 | T512 12.8%、T16384 73.4% | SIZE |
| `rope.d128` | GB/s | 5 | 74.1% | T16384 | 88.1% | 0.0% | T1 | T512 17.1%、T16384 74.1% | SIZE |
| `elem.silu` | GB/s | 5 | 40.6% | T16384 | 48.2% | 0.1% | T1 | stock `x*sigmoid(x)` | **STOCK-ONLY** |
| `elem.add` | GB/s | 5 | 75.6% | T16384 | 129.0% | 0.1% | T1 | T512 22.3% | SIZE |
| `embed.gather` | GB/s | 5 | 34.0% | L2048 | 102.5% | 0.0% | L1 | L512 11.2% | SIZE |
| `transpose.bhtd` | GB/s | 4 | 76.5% | T16384 | 91.0% | 23.0% | T512 | T512 23.0%、T16384 76.5% | SIZE |

**qwen3 读法**：decode 的主 op 已接近平台——`lm_head` 98.8%、`sdpa.decode` 大
context 79.2%（同尺寸基 135%）、`rms_norm`/`rope` 在 16k 上 73–86%。真正的
compute 侧低值集中在 **prefill 的短 M**：`qkv` M512 70.5%、`down` M512 74.3%、
`sdpa.prefill` T512 52.2%。这些是「M/T 小 → 权重复用/并行度不足」，不是小 shape
被 launch 地板主导（M512 的 `util_floor_sub` 仍有 75.0%）。

### 3.2 qwen-image21 VAE decode（M4）

| op | 指标 | 档数 | 平台值 | 平台档 | 同尺寸基@平台 | 小 shape | 小 shape 档 | 生产 shape 观测 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `vae.conv3x3` | TFLOPS | 9 | **208.6%** | 128² 576→288 | n/a | 67.9% | 32² 64→1152 | 32² 64→1152 67.9%、32² 1152→1152 83.2%、64² 1152→1152 102.6%、256² 288→144 74.9% | **N/A**（>100% 算法/分母） |
| `vae.conv3x3` 终层 | GB/s | 2 | **27.9%** | 1024×576 144→4 | 33.2% | 27.0% | 512² 144→4 | 512² 144→4 27.0%、1024×576 144→4 27.9% | **LOW / 2 档观测**（非平台） |
| `vae.conv1x1` | TFLOPS | 5 | 87.5% | 32² 1152→3456 | n/a | 87.5% | 32² 1152→3456 | 32² 1152→1152 76.4%、128² 576→288 78.6%、256² 288→144 65.4% | GOOD（局部低） |
| `vae.conv1x1` 终层 | GB/s | 2 | 90.1% | 1024×576 144→4 | 107.1% | 1.8% | 32² 64→64 | 1024×576 144→4 90.1% | GOOD（2 档观测） |
| `vae.norm_silu` | GB/s | 6 | **7.9%** | 512² C144 | 9.4% | 1.2% | 32² C64（synthetic） | 5 个生产档 6.9–7.9% | **GAP（稳健）** |
| `vae.norm_only` | GB/s | 1 | 7.4% | 32² C1152 | 22.3% | 7.4% | 32² C1152 | 机制诊断 | curve-only |
| `vae.silu_only` | GB/s | 1 | 22.5% | 32² C1152 | 67.7% | 22.5% | 32² C1152 | 机制诊断 | curve-only |
| `vae.attention` | TFLOPS | 4 | **77.4%** | T2304 | n/a | 57.2% | T256 | T1024 74.3%、T2304 77.4% | **GAP（小）** |
| `vae.add` | GB/s | 6 | 91.8% | 512² C144 | 109.2% | 3.0% | 32² C64 | 512² C144 91.8% | GOOD |
| `vae.dup_up` | GB/s | 4 | **15.7%** | 128² C576→C288 | 26.7% | 11.5% | 32² C1152 | 3 个 up 阶段 11.5–15.7% | **GAP（条件）** |
| `vae.transpose` | GB/s | 4 | **61.6%** | 512² C144 | 73.3% | 1.6% | 32² C64 | 512² C144 61.6% | **GAP（条件）** |

**VAE 读法**：

- **conv3x3 计算侧不是缺口**：`mx.conv2d` 在 128² 576→288 上给出 7.57 TF/s，超过
  `C_compute` 的 2.09 倍；这只可能是 Winograd/变换算法，直接卷积 FLOP 分母不适用
  （§5.3）。因此**不把 conv3x3 计算侧算作平台缺口**，也不把 >100% 当作收益。
- **norm_silu 是最大缺口**：5 个生产 shape 全部 6.9–7.9%，远低于 80。机制是
  ChannelNorm 的 fp32 提升 + 多 kernel + 未融合 SiLU（§5.1）。
- **终层 144→4 是带宽侧小缺口（2 档观测，非平台）**：27.0–27.9%，同尺寸基
  33.2%；这个 op 只有 ~3 ms/tile，份额小。
- **dup_up / transpose 是条件缺口**：standalone 测到 15.7% / 61.6%，但真实图里
  `mx.repeat/reshape/transpose` 可能被融合进相邻的 add/conv；没有 e2e 图证明它们
  一定 materialize。
- **attention 77.4%** 是小的、稳定的缺口（2.6 pt），但只有 ~5.8 ms/tile。

**synthetic 档标注**：`vae.norm_silu` / `vae.add` / `vae.transpose` 的
`32² C64` 档是 curve-only synthetic（decoder 输入侧没有该 norm/add）；它们的生产最小
档是 `32² C1152`。平台值都不来自 synthetic 档。

---

## 4. 低于线的生产 cell：逐条

| cell | cell 利用率 | 同尺寸基 | 扣地板 | 机制/读法 |
|---|---:|---:|---:|---|
| qwen3 `gemm.qkv` M512 | 70.5% | n/a | 75.0% | 短 M（512）权重复用不足；M1024 回到 78.0%，仍低于 80 但跨度跨线 |
| qwen3 `gemm.qkv` M1024 | 78.0% | n/a | 80.7% | 曲线最高点；5.8% 跨度跨 80，算边际 |
| qwen3 `gemm.down` M512 | 74.3% | n/a | 81.2% | 短 M；M1024 85.2%，平台过线，属局部 |
| qwen3 `sdpa.prefill` T512 | 52.2% | n/a | 63.4% | 短 T，并行度/launch；T4096 89.6% |
| qwen3 `sdpa.prefill` T1024 | 71.1% | n/a | 75.7% | 同上，T4096 后过线 |
| qwen3 `sdpa.decode` Tkv512/1024 | 12.4/18.1% | 37.4/54.5% | 29.1/31.1% | 2–4 MB KV，搬运尺寸限制（SIZE） |
| qwen3 `rms_norm`/`rope` T512 | 13–21% | 39–63% | 28–40% | 2–4 MB，launch/尺寸限制（SIZE） |
| qwen3 `elem.add` T512 | 22.3% | 67.1% | 71.7% | 3 MB，尺寸限制；T16384 75.6%（同尺寸基 129%） |
| qwen3 `elem.silu` T16384 | 40.6% | 48.2% | 41.4% | stock 未融合；目标路径编译 swiglu 98.7%，不计 |
| VAE `norm_silu` 6 档 | 6.9–7.9% | 3.5–22.4% | 7.7–8.1% | fp32 + 多 kernel；platform 7.9%（见 §5.1） |
| VAE `conv3x3` 32² 64→1152 | 67.9% | n/a | 83.1% | 小输出通道/小空间；扣地板后 83.1% 过 80 线，但计算侧 metric 未定（§5.3） |
| VAE `conv3x3` 256² 288→144 | 74.9% | n/a | 75.3% | 直接 FLOP 口径下的局部低；算法可能是 Winograd，metric 未定 |
| VAE `conv1x1` 256² 288→144 | 65.4% | n/a | 68.4% | 输出通道少、带宽侧临界；曲线平台 87.5% |
| VAE `conv3x3` 终层 512²/1024×576 | 27.0/27.9% | 33.2–46.0% | 27.9/28.3% | 4 输出通道，读写比高；真实带宽缺口 |
| VAE `dup_up` 3 档 | 11.5–15.7% | 26.7–45.5% | 12.7–16.1% | repeat/reshape/transpose/slice；条件；platform 15.7% |
| VAE `transpose` 512² C144 | 61.6% | 73.3% | 64.2% | 显式 contiguous；真实图可能融合；条件；platform 61.6% |

**不在表里的「小 shape」**：T1、L1、32² C64 等档的 0.0–3% 是 `t_floor` 主导
（0.1007 ms）；`util_floor_sub` 已把它和内核效率分开。

---

## 5. 机制

### 5.1 VAE `ChannelNorm+SiLU`：fp32 提升 + 多 kernel，不是「MLX 内核差」

`blocks.py` 的 `ChannelNorm.__call__`（text_mode）：

```python
value = x.astype(mx.float32)
norm = mx.maximum(mx.sqrt(mx.sum(value * value, axis=1, keepdims=True)), 1e-12)
value = value / norm
return (value * scale * gamma[None, :, None, None]).astype(x.dtype)
```

随后 `nn.silu(...)`。这是 **cast f32 → 平方和 → sqrt/div → scale/cast → SiLU** 的
复合，至少 5 个逻辑 pass；主普查按理想 1R+1W（4 bytes/elem）计，得到 7.9%。

干净窗口的机制分解（第 3 次 run，`/tmp/lane117/mechanism.json`）在 512² C144：

| piece | 时间 | 按该 piece 字节计的 GB/s |
|---|---:|---:|
| `cast_f32` | 2.475 ms | 91.5（94.6%） |
| `sq_sum` | 4.665 ms | 64.7（66.9%） |
| `sqrt_div` | 7.756 ms | 58.4（60.4%） |
| `scale_cast` | 8.481 ms | 26.7（27.6%） |
| `silu` | 3.892 ms | 38.8（40.1%） |
| **composite** | **19.789 ms** | **7.6（7.9% 理想流量）** |

五段之和 27.27 ms > composite 19.79 ms，说明 MLX 确实融合了一部分。按代码里
**最多会 materialize** 的 36 bytes/elem 计，composite 对应约 **68.7 GB/s = 71.0%**；
按五段实际字节/时间加总则是 **49.8 GB/s = 51.5%**。所以真实流量口径下是
**51–71%**，仍低于 80，但已不是「12× 慢」。**这是融合/会计口径缺口，不是内存墙
或内核质量缺口。** VAE 解码里有约 29 次这样的 composite（每层 resnet 2 次 +
final 1 次），所以它在 warm op 时间里约占 20–25%。

### 5.2 qwen3 `elem.silu`：target 的编译 `swiglu` 不是这个缺口

主普查的 `elem.silu` 是 stock `x*sigmoid(x)`，平台 40.6%。但目标 MLP 用
`mlx_lm.models.activations.swiglu`：

```python
@partial(mx.compile, shapeless=True)
def swiglu(gate, x):
    return nn.silu(gate) * x
```

干净窗口的机制观测（第 3 次 run；与主普查的 `stock.silu T16384` 5.13 ms 一致；
T512 两臂都在 0.1–0.25 ms 的地板/噪声带，不单独解读）：

| T | stock `x*sigmoid(x)` | compiled `swiglu` |
|---:|---:|---:|
| 1 | 0.1518 ms | 0.1007 ms |
| 64 | 0.1300 ms | 0.1174 ms |
| 512 | 0.2327 ms | 0.2483 ms |
| 2048 | 0.8206 ms | 0.5823 ms |
| 16384 | 5.1329 ms | **3.1641 ms（98.7% of `C_bw_rw`）** |

所以 `elem.silu` 在 **大 T** 已被编译路径替代；T=1 两者都被 0.1 ms 提交地板主导。
**不把 `elem.silu` 算作 qwen3 lane 的缺口。** 这同时说明 #488 的 stock-silu 结论
不能直接搬到这个 target。

### 5.3 VAE `conv3x3` >100%：Winograd/变换算法，分母不匹配

`mx.conv2d` 在若干 3×3 形状给出 3.7–7.6 TF/s，超过 `C_compute` 3.6266（最高
208.6%）。直接卷积 FLOP 分母假设每个输出做 9×Cin 次乘加；一个 Winograd/变换实现
会少做乘法，所以「对直接 FLOP 峰的比」可以 >100%。这不是测错，也不是 MLX 比
matmul 快 2 倍：

- **不把 >100% 当收益**；
- **不把 conv3x3 计算侧的平台值当缺口**；
- 低值（32² 64→1152 67.9%、256² 288→144 74.9%）因此也带 **metric 未定** 标记，
  只有扣地板后 83.1%/75.3% 作参考；下一轮若要做 conv，必须先建立 algorithm-matched
  的 conv 分母（本轮的 `C_compute` 不是它）。

### 5.4 `dup_up` / `transpose` 是条件缺口

`Qwen21DupUp` 是 `repeat → reshape → transpose → slice`，`Resample` 的输入前后各
一次 NCHW↔NHWC。standalone 测到 15.7% / 61.6%，但真实 decoder 把它们和相邻
`+`/`conv` 放在同一 lazy graph；MLX 可能把 repeat/reshape 融合进 add，conv 也可能
直接吃 non-contiguous 输入。**没有 e2e 图证明它们一定 materialize**，所以标
「条件」，不计入稳健缺口。

### 5.5 为什么 qwen3 decode 看起来「没有大缺口」

`lm_head` 98.8%（311 MB 权重）、`sdpa.decode` 大 context 79.2%（同尺寸基 135%）、
`rms_norm`/`rope` 73–86%；decode 的 16.1 ms/token 已接近 DRAM 流式墙（#293 记录
~13.7–14 ms @87 GB/s，~88%）。所以这条 lane 的 decode 没有「平台 40%」的 op；
低值集中在 prefill 短 M/T 和搬运尺寸小的 op。

---

## 6. 纸面 e2e 上界（不是 e2e 实测）

**分母**：qwen3 标准 p512/o128 用 decode 127×16.1 ms = **2.045 s**（不含 prefill，
所以算出的份额是上界）；VAE 用 round11 的 generate 150 s（512²）/ 343 s
（1024×576），VAE 段 1.8 s / 6.38 s。所有「saving」= 当前 op 时间 × (1 − 当前% / 80%)。

| lane / op | 当前 | 到 80% 后 | 省 | 分母 | e2e 上界 |
|---|---:|---:|---:|---:|---:|
| qwen3 `gemm.qkv` M512 | 47.0 ms | 41.5 ms | 5.5 ms | 2.045 s | **0.27%** |
| qwen3 `gemm.down` M512 | 33.5 ms | 31.1 ms | 2.4 ms | 2.045 s | 0.12% |
| qwen3 `sdpa.prefill` T512 | 15.9 ms | 10.4 ms | 5.5 ms | 2.045 s | 0.27% |
| qwen3 三项合计 | — | — | **13.4 ms** | 2.045 s | **0.66%** |
| VAE `norm_silu` / tile | 99 ms | 9.8 ms | 89 ms | 150 s / 343 s | **0.06% / 0.05%** |
| VAE `dup_up` / tile | 6.7 ms | 1.3 ms | 5.4 ms | 150 s | 0.004% |
| VAE `transpose` / tile（条件） | ~40 ms | ~31 ms | ~9 ms | 150 s | 0.006% |
| VAE `attention` / tile | 5.8 ms | 5.6 ms | 0.2 ms | 150 s | 0.0001% |
| VAE 终层 / tile | 3.0 ms | 1.0 ms | 2.0 ms | 150 s | 0.001% |

**读法**：VAE 的 op 缺口在 **VAE 段**里很大（norm_silu 约占 warm op 20–25%、
冷启动 5%），但 VAE 只占 generate 1.2–1.8%，所以折到 e2e 只有 0.05–0.06%。
qwen3 的 prefill 局部缺口合计 ~0.66% e2e；单看 `qkv` 0.27%。**没有一条达到
「值得为 e2e 单独开一轮」的量级**，除非目标改成 VAE 段延迟或 prefill TTFT。

---

## 7. 限制

1. **ASR（M2）与 TTS（M1 Pro）未测**；本结论不覆盖它们。
2. **VAE 1024×576 真实路径是 low-RAM tiling**：本报告只把 32×32 单 tile 的
   stage 当生产 shape；`64×36 / 128×72 / 256×144 / 1024×576` 四档是 untiled 诊断。
   tiled path 还有 32×12 / 16×32 / 16×12 边缘 tile，未单独测；它们份额小。
3. **conv3x3 的 TFLOPS 口径在 >100% 时失效**（Winograd/变换算法）；本轮不建立
   conv-specific 分母，所以 conv 计算侧的「缺口」不判定。
4. **2 档带宽组**：`vae.conv3x3` 终层与 `vae.conv1x1` 终层只有 512²/1024×576
   两档，不满足 issue ② 的 ≥4 档；只作观测，不称平台值。
5. **VAE cold vs warm**：主普查是 warm（每 shape 先 eval 一次）。目标每图 fresh
   process，VAE 段 1.8 s 里可能有相当部分是首调用编译/lazy 调度；本报告没有测
   cold/warm 拆分，所以 §6 的 VAE 份额是 op 时间的纸面上界，不是 e2e 预测。
6. **`dup_up`/`transpose` 是 standalone**，真实图可能融合。
7. **单 run、无跨 run 复现**；min/max 和 `spread_rel` 随每个 cell 写入 JSON。
   部分小/中 shape 的跨度到 20–38%，所以 80% 线附近的 `qkv` 标 MARGINAL。
8. **没有测 `mx.compile` 的整体 decoder block**；qwen3 的 target 用 block compile，
   `elem.silu` 的机制观测只证明 `swiglu` 这一小段，不证明整块。
9. **没有加载模型权重**，没有改 oracle/gate/判据/生产代码；`census.json` 不跟踪。
10. **`C_bw_rw` 是下界**（#488 未进平台），所以所有带宽利用率是上界；`bytes` 按
   理想流量，所以同时是下界。两个方向不互相抵消。

---

## 8. 复跑

```bash
# 主普查（必须持两把 Metal 锁；预检会自动拒绝 load>=4/竞争进程/锁未继承）
python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/lane-utilization-20261118/probe_utilization.py \
  --out /tmp/lane117/census.json --budget-s 1500

# 机制观测（编译 swiglu + VAE ChannelNorm 分解；自带 precheck）
python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/lane-utilization-20261118/probe_mechanism.py \
  /tmp/lane117/mechanism.json

# 表格由 JSON 机械生成
/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/lane-utilization-20261118/make_report.py /tmp/lane117/census.json
```

环境：MLX **0.32.3**，`/Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python`，
device `Device(gpu, 0)`，118 cells，主普查 wall 9.2 s。
