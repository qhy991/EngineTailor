---
run: round105a-silu-fusion-20261117
issue: 491
round: 105-A
kind: 源码审计 + 有界机制核对（只测不改；无内核实现、无模型加载、无落盘张量）
device_runs: 3
device_time: probe 内部合计 13 s（预算 30 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: 354a5ec0 / 9a703f9d
verdict: CLOSE —— 两 kernel 只存在于裸 eager 表达式；生产 API 与三个目标均已是一 kernel
date: 2026-11-17
---

# META — 第 105-A 轮 SiLU 融合（`sigmoid × mul`）

## Scope

第 104 轮普查（#488）唯一"同尺寸基仍低于 100%"的 op 是 `elem.silu`，机制登记为
"未融合的两个 kernel，是融合缺口"。本轮判定这个两 kernel 结构**在真实生产调用链上
是否还存在**，对象是 issue 点名的三个目标（qwen-image21 / minicpm5 / clef）。

**只测不改**：没有实现内核、没有改 MLX、没有改任何生产代码或 oracle/gate。
新增/跟踪的文件：`experiments/silu-fusion-20261117/{PLAN.md,probe_silu.py}`、
`runs/round105a-silu-fusion-20261117/{RESULT.md,META.md}`、重生成的 `runs/INDEX.md`。
原始 JSON 在 `/tmp`，不跟踪。

## 预登记

`PLAN.md` 在任何测量之前提交（`354a5ec0`）。固定了：

- 结构判据 C1（全部生产站点 1 kernel → CLOSE；存在 2 kernel 站点 → 实现分支）；
- 实现分支的数值判据 C2（首选 bit-exact；不成立才退注册 gate 容差 + 语义复核）；
- e2e 判据 C3（candidate+ON vs candidate+OFF，不得用 public-vs-candidate）；
- 纸面 e2e 上界 C4（minicpm5 42 层 × 24,576 B/token = 1.032 MB/token）；
- 设备协议（两把锁、31 reps、中间量 `.nbytes` 实测、swapouts/thermal 判据、30 min 预算）。

测量之后只**补观测**：`9a703f9d` 增加两个"外层 compile 内联"诊断 cell（对应
candidate 的大 compile 形态）。**判据线、CLOSE 条件一条未动**；T4096×D12288 的关键
cell（裸表达式 / `nn.silu` / `lib_swiglu`）三遍在 ±5% 内复现，T4096×D4096 的 compiled
小尺寸 cell 离散更大（`lib_swiglu` 1.196–1.366 ms，约 ±7%），已在 RESULT 报出。

## Method

- 环境按目标钉版本：minicpm5 = `enginetailor-mac-venv`（Python 3.14.3 / MLX **0.31.2** /
  mlx_lm 0.31.3）；qwen-image21、clef 与普查 = `clef-m4-env`（Python 3.12.10 /
  MLX **0.32.3** / mlx_lm 0.32.0）。两套都跑同一脚本、同一 shape。
- shape：普查的 T4096×D4096 与 T4096×D12288，BF16；输入在目标 dtype 直接生成。
- cell：裸表达式 `x*sigmoid(x)`（2 kernel）、`sigmoid`/`mul` 单独、`nn.silu`（生产
  API）、裸 `silu(g)*u`（3 kernel）、`nn.silu(g)*u`（2 kernel）、安装版
  `mlx_lm.swiglu`、扁平 `mx.compile` SwiGLU、外层 `mx.compile` 的 compiled helper。
- 计时：5 预热 + 31 样本取中位；`mx.eval` 计入区间；报 min/max 与三遍范围。
- 流量：每个 cell 显式写"该路径实际移动的 HBM 字节"（不是统一理想口径），并报
  GB/s；中间张量字节用 `.nbytes` 实测。
- 数值：四条（末遍六条）`mx.array_equal` + `max|Δ|`，覆盖"融合 vs 两/三 kernel 序列"。
- 证据链：源码级核对 MLX 融合资格、tracer 内联、dtype 临时量（v0.31.2 与 v0.32.3
  的行号都写进 RESULT）；三个目标的调用点逐条审计（file:line）。

## Counts

| 判定 | 结果 |
|---|---|
| 生产站点总数（三个目标） | 5 |
| 已是 1 kernel / 一次融合 | **5** |
| 仍是 2 kernel 的**默认 lane** 站点 | **0** |
| 裸 eager 表达式（普查基线） | 2 kernel：5.30 ms vs 生产 API 2.27 ms @T4096×D12288 |
| bit-exact 检查 | 6/6 条比较（前两遍 4 条 + 末遍新增 2 条），两环境全 True，max|Δ| = 0 |
| 可回收 e2e | **0**（CLOSE）；纸面若为两 kernel 则 43.7 ms @4K TTFT 上界 |

## Caveats

- kernel 数是"流量匹配计时 + 源码"推断，**无 GPU trace 硬计数**（同普查方法）。
- 只测 BF16、两个普查 shape；未测 FP16/F32、非连续/广播、NaN/Inf、反向。
- **未跑 e2e、未加载模型**（CLOSE 的设计结果）：结论依赖源码审计 + 外层 compile
  内联实测，而不是模型级 trace 或 gate。
- 43.7 ms 是纸面上界（实测 96.7 GB/s × config 的 I=6144/42 层）；该 lane 的 prefill
  时间未测，因此没有折算成 e2e 百分比。
- 残余站点（DSpark draft 的 2 kernel、clef conv→silu、qwen35_dlite proposal 的裸
  三表达式）只登记，未测 e2e、未改。
- 主机共享；设备段在锁内，swapouts/pageouts 平、thermal 0，但未暂停同机其他进程。
- 本 run 的 JSON 未跟踪（`/tmp` 内），复跑命令见 RESULT §1 的脚本与两个解释器路径。
