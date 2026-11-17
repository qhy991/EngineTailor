---
run: mlx-op-utilization-20261117
issue: 488
round: 104
kind: 利用率普查（只测不改）
device_runs: 2
device_time: 51.5 s（预算 40 min；第一遍 8.4 s + 第二遍 43.06 s）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: 104cd1de
verdict: 23 个 op 类中 20 个平台 60.8–104.9%；3 个低于线，机制全部测出
date: 2026-11-17
---

# META — 第 104 轮 MLX 算子利用率普查

## Scope

四个 target（`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`、
`minicpm5-2b-m4-bf16-agent-v1`、`clef-flash9b-4bit-m4-text-b1-4k-v1`、
`minicpm-ocr-jev-m1pro-bf16-v1`）生产形状下的 16 类 MLX 算子，173 个 cell，
32 条「利用率 vs shape」曲线。

**只测不改**：没有实现任何内核、没有改 MLX、没有改仓内任何生产代码。
新增的跟踪文件是 `experiments/mlx-op-utilization-20261117/{PLAN.md,probe_ops.py,make_report.py}`
与 `runs/mlx-op-utilization-20261117/{RESULT.md,META.md}`。`census.json` 不跟踪。

## 预登记

**PLAN.md 在任何测量之前写定并提交**（`2e857fc7`）。固定了：分母口径、roofline
指标选择规则、平台/小 shape/地板的定义、60%–40% 判定线及其三条仓内引用、
两种结论句式、设备纪律、八条已知限制。

测量之后只**补**观测，未改规则。两次修订都有记录：

- `d6a97790` **在首次测量之前**：`C_compute` 的取法由单形状 4096³ 改为四形状取最好，
  并把先验带从 3.335–3.497 修正为 3.295–3.610（round 8 记录的 2304×4096×4096 达
  3.6099，原带下沿偏低）。发现后先杀掉排队中的 run，确认空日志 + 无 census.json
  即未发生任何测量，才改。
- `06ddb879` / `a3046263` **在第一遍之后**：补 512/1024 MB 扫描档、补同尺寸基诊断、
  补 silu 分解、reps 9→31；修「跨 roofline 的曲线被混指标汇总」的报表缺陷。
  **判据线、分母口径、指标规则一条未动。**

## Method

- 分母：同进程实测。compute = MLX bf16 matmul 四形状取最好；bandwidth = `mx.negative`
  的 R+W 扫描 4/16/64/256/512/1024 MB；另测 `mx.sum` 纯读仅作诊断。
  **不用 datasheet。** 对照：1 GiB R+W 96.7 GB/s 与仓内已合并的
  `runs/minicpm-prefill-gemm-efficiency/RESULT.md:59` 的 96.67 GB/s 吻合 0.03%。
- 指标：机械 roofline，`AI = FLOP/bytes` 对 `AI* = C_compute/C_bw_rw` 逐 cell 判定。
  脚本对每个 cell **同时**算 TFLOPS 与 GB/s 并全部写进 JSON，主表只显示规则选中的
  那个，另一个随时可复算 —— 这是防「悄悄换指标」的机制。
- 计时：沿用 `experiments/qwen-image21-sdpa-20261106/probe_sdpa.py:172` 的 `time_fn`。
  预热一次不计入；31 reps 取中位；同报 min/max/离散度。
- 曲线：每个 op 扫 4–10 档。`metric` 并入曲线分组键，一条曲线内不可能混两个天花板。
  <4 档的曲线单独列出并写明其平台值不得引用。
- 诊断：提交地板 `t_floor`（先证形状无关才允许相减）+ 同尺寸基带宽参照。
  **两者都是诊断列，不替换预登记的主分母。**
- 段纪律：每段前后 `vm_stat`，swapouts Δ>2000 页即判 VOID；逐段异常隔离；
  超预算即 `stopped_early_at`。本轮全部 +0，无 VOID，未早停。

## Counts

| 口径 | GOOD (≥60%) | MARGINAL (40–60%) | LOW (<40%) | 合计 |
|---|---:|---:|---:|---:|
| 曲线 | 27 | 2 | 3 | 32 |
| op 类（仅 ≥4 档） | 20 | 2 | 1 | 23 |

GOOD 组平台区间 **60.8% – 104.9%**。

低于线的三类及其实测机制：

| op 类 | 平台 | 同尺寸基 | 机制 |
|---|---|---|---|
| `elem.silu` | 36.4% / 40.2% | 47.9% | 未融合的两个 kernel；各自 91.9% / 94.3%，按真实流量 100.1% |
| `embed.gather` | 47.6% | **143.4%** | 生产流量仅 18.9 MB，受搬运尺寸限制 |
| `sdpa.decode.d256` | 39.2% | **118.1%** | 生产流量仅 14.4 MB，同上 |

**32 条曲线中只有 `elem.silu` 在同尺寸基下仍低于 100%。**

## Caveats

- **`C_bw_rw` 未进平台**（512 MB→1 GiB 仍涨 3.2%），脚本自动置
  `stream_rw_plateaued=False`。真实峰 ≥96.7 GB/s，**所有带宽利用率是上界**。
  没有外推分母 —— 那会是一个没测过的数字。
- **bytes 按理想流量计**，所以带宽利用率同时又是**下界**。两个方向独立成立，
  不互相抵消。唯一被实质影响的结论（`elem.silu`）已单独用真实流量测过。
- `util_floor_sub` 是上界（地板里含少量真实 kernel 时间）。
- **单 run，无跨 run 复现。** 离散度随每个数字报出。
- `conv1d` 的 C4096 形状来自 M1 Pro 的 target，但在 M4 上测，只算形状覆盖。
- `sdpa.prefill.d128` 的带宽 regime 只有 1 档，其 8.6% 不作平台值引用。
- **全程 eager，没测 `mx.compile`。** 本轮回答的是「单个 op 的内核离本机峰多远」，
  不是「端到端还剩多少」—— 后者是 #476。
- `elem.silu` 的融合收益只有纸面外推（5.17→~2.2 ms），**没有端到端份额数字**。
  MLX 是否已在某些路径下融合它、生产图里是否与相邻 mul 一起被融，本轮都未查未测。
- `sdpa.prefill.d256` 在 T1873→T3514 之间从 35.1% 跳到 68.7%，**成因未测**。
- 另有一个 Claude session 在 `mlx-utilization-dc10636d138e`（分支
  `agent/mlx-utilization-dc10636d138e`，预登记 `7557ac67`）并行做 #488，
  与本轮竞争同两把 Metal 锁。两边未互相干扰（锁是公平排队的）。
