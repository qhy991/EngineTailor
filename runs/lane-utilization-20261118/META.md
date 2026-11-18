---
run: lane-utilization-20261118
issue: 521
round: 117
kind: 利用率普查（只测不改；零模型加载、零生产代码改动）
device_runs: 3（1 主普查 + 2 机制观测；第 2 次机制观测 VOID）
device_time: 主普查 9.2 s；机制观测合计 < 20 s（预算 30 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: af7418c4
verdict: 26 条 op×metric 曲线中 6 条点估计 <80%（2 稳健 + 2 条件 + 1 边际 + 1 两档观测）；最大 op 缺口 VAE ChannelNorm+SiLU 7.9%，e2e 纸面上界 ≈0.06%；ASR（M2）/TTS（M1 Pro）无目标硬件未测
date: 2026-11-18
---

# META — 第 117 轮：两条 M4 lane 的利用率普查

## Scope

本轮只测两条目标硬件在本机的 lane：

1. `qwen3-06b-m4-bf16` / `-ctx` / `-realqa-v1`（Apple M4，BF16）；
2. `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1` 的 **VAE decode 段**
   （Apple M4）。

**不测** `qwen3-asr-17b-m2-bf16-offline-v1`（Apple M2）与
`qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1`（Apple M1 Pro）：目标硬件不在本机，
#508 已证明不同机器的平台曲线不同；不拿 M4 的 shape 数字冒充 lane 结论。权重在
`Agent4Kernel/models/` 不改变这一点。

**不重跑** #488 已测的 4 个 target（qwen-image21 整体、minicpm5、minicpm-ocr-jev、
clef）；VAE 只测 decode 段。

## 预登记

`experiments/lane-utilization-20261118/PLAN.md` 在任何测量之前写定并提交
（`69c340da`）。固定了：两条 M4 lane 的 op/shape 菜单、分母复用规则、roofline
指标选择、平台/小 shape/同尺寸基定义、80% 判定线、二选一句式、30 min 设备预算、
预检（两把锁/load<4/无竞争 GPU 客户端/机器身份）。

测量之后只补观测，未改判据：

- `7c74e748` 在**首次测量之前**修 conv 权重布局 `(C_out,KH,KW,C_in)`、section
  过滤、自身进程过滤；`af7418c4` 修报表的同尺寸基显示。
- 测量后把主 probe 的竞争检查扩展到 `apxinf_model|metal_lfm3|cargo test`：第二次
  机制观测撞上外部 `metal_lfm3` cargo test，读数慢约 3×，判 **VOID**；主普查的
  precheck 当时干净，数字与第一次机制观测一致，不受影响。
- `probe_mechanism.py` 是测量后的**机制观测**（编译 swiglu + VAE ChannelNorm 分解），
  不是新分母/新曲线；PLAN §"只允许补观测"允许。

## Method

- **分母**：复用 #488 的 M4 实测值（`C_compute` 3.6266 TFLOP/s、`C_bw_rw`
  96.7 GB/s、`t_floor` 0.1007 ms、同尺寸基扫描）。机器身份一致（M4 / 16 GiB /
  macOS 27.0.1 build 26A434 / MLX 0.32.3），按 issue 要求不重测。
- **指标**：机械 roofline，`AI = FLOP/bytes` 对 `AI* = 37.49`；`AI≥AI*` 报
  TFLOPS，否则报 GB/s。每个 cell 同时写 TFLOPS/GB/s/两个利用率，主表只显示规则
  选中的那个。
- **计时**：沿用 #488 `time_fn`（一次调用 + 一次 `mx.eval`，含提交+完成同步）；
  每个 cell 先 warm 一次不计入；默认 31 reps，大 shape 9/5；中位数 + min/max +
  `spread_rel`。
- **曲线**：每个 op≥4 档；平台=最高利用率；平台起点=首次进入最高值 95% 的最小档；
  小 shape=最小档。`metric` 并入分组键，一条曲线内不混两个天花板。
- **诊断**：`t_floor` 扣减利用率（上界）+ 同尺寸基（带宽侧）。两者不替换主分母。
- **段纪律**：每段前后 `vm_stat`；swapouts Δ>2000 页判 VOID；超预算
  `stopped_early_at`。主普查 16 段全部 Δ=0、thermal 0、无 VOID。
- **VAE 真实路径**：目标 `low_ram: true` → mflux 默认 tiled decode（tile_size=512,
  spatial_scale=16, overlap 8 latent）。512² 是单 tile（不切）；1024×576 是 6 个
  tile（2 个 32×32 全 tile + 边缘）。报告只把 32×32→512×512 的 stage 当生产 shape；
  `64×36/128×72/256×144/1024×576` 四档是 untiled 诊断。
- **模型加载**：零。全部随机张量直接按目标 dtype 生成，不落盘；只写
  `census.json` / `mechanism.json`（`/tmp`，gitignored）。
- **改动**：零生产代码、零 oracle/gate/判据改动；只新增
  `experiments/lane-utilization-20261118/{PLAN.md,probe_utilization.py,probe_mechanism.py,make_report.py}`
  与 `runs/lane-utilization-20261118/{RESULT.md,META.md}`。

## Counts

| 口径 | 数量 |
|---|---:|
| 主普查 cells | 118 |
| op×metric 曲线 | 26 |
| 生产 shape 点估计 <80% | **6**（稳健 2：`vae.norm_silu`、`vae.attention`；条件 2：`vae.dup_up`、`vae.transpose`；边际 1：`gemm.qkv`；两档观测 1：`vae.conv3x3` 终层带宽） |
| 稳健 GAP（≥4 档） | 2 条曲线 / 2 个 op（norm_silu、attention）；conv3x3 终层是 2 档观测 |
| SIZE（同尺寸基 ≥80，不是缺口） | `gemv.proj`、`sdpa.decode`、`rms_norm.qk.h8`、`rope`、`elem.add`、`embed.gather`、`transpose.bhtd` |
| STOCK-ONLY（target 编译路径替代） | `elem.silu` |

GOOD 组平台区间：qwen3 80.5–98.8%（`gemm.qkv` 78.0 是边际，不算 GOOD）；
VAE 87.5–91.8%（旁路 `vae.attention` 77.4、>100% 的 conv3x3 计算侧和缺口项）。

## Caveats

- ASR/TTS 未测；本结论不覆盖。
- VAE cold/warm 未拆：主普查是 warm；目标每图 fresh process，VAE 段 1.8 s 含首调用
  编译/调度的比例未测。§6 的 VAE 份额是 op 时间纸面上界，不是 e2e 预测。
- conv3x3 的 TFLOPS 口径在 >100% 时失效（Winograd/变换算法）；本轮不建立
  conv-specific 分母，所以 conv 计算侧缺口不判定。
- `dup_up` / `transpose` 是 standalone；真实 lazy graph 可能融合，标「条件」。
- 单 run、无跨 run 复现；小/中 shape 的跨度到 20–38%，80% 线附近的 `qkv` 标 MARGINAL。
- 没有测 `mx.compile` 的整体 decoder block；`elem.silu` 的机制只证明 `swiglu`
  小段，不证明整块。
- `C_bw_rw` 是下界、bytes 是理想流量；两个方向独立成立，不互相抵消。
- 没有把 >100% 当收益；没有为了「有产出」放宽 80% 或 4.0 load 阈值。

## Validation

- `probe_utilization.py` / `probe_mechanism.py` / `make_report.py` `py_compile` PASS。
- 主普查实际跑完 118 cells / 16 段，`census.json` 与 `mechanism.json` 生成；
  precheck 通过（锁 fd 3,4、load 2.40、无竞争、机器身份匹配），无 VOID、无早停。
- `python -m enginetailor.smoke` 在 `enginetailor-mac-venv` 尝试过，但在一个与本次
  改动无关的原生扩展链接处失败（`libSystem.tbd` / macOS 27 SDK 的
  `arm64e.x1-macos` unknown architecture）。本轮零生产代码改动，脚本只新增在
  `experiments/` 下；该失败不是由本轮引入的，也不能用 smoke 替代设备测量。

## Repro

见 `RESULT.md` §8。主普查：

```bash
python -m orchestrate.lock_run \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
  experiments/lane-utilization-20261118/probe_utilization.py \
  --out /tmp/lane117/census.json --budget-s 1500
```

环境：MLX 0.32.3，`clef-m4-env`，`Device(gpu, 0)`；主普查 wall 9.2 s。
