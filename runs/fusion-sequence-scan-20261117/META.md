---
run: fusion-sequence-scan-20261117
issue: 492
round: 105-B
kind: 未融合多 kernel 序列普查（只测不改）
device_runs: 3（1 GPU smoke + 2 正式；run 1 因汇总单位缺陷作废）
device_time: ~83 s（smoke 3.4 s + run 1 40.3 s + run 2 39.6 s；预算 20 min）
lock_held: /tmp/enginetailor-metal.lock + ~/.cache/enginetailor/metal-measure.lock
base: 29ec6d66
verdict: 6 条候选中没有额外的可实施融合缺口；SiLU 是孤例（且 compiled 生产块已融合 silu×proj）
date: 2026-11-17
---

# META — 第 105-B 轮未融合多 kernel 序列普查

## Scope

按 #492 的六个候选（全做，allow 4–6），在 qwen-image21 的 1024×576 image step
（M2304）与 minicpm5 的 T=1 decode 上，测「相邻 op 串起来」的理想/实际流量与
同尺寸基；**只测不改**：没有实现任何融合、没有改 MLX、没有改 oracle/gate、没有改
任何 target 源码。

新增跟踪文件：

- `experiments/fusion-sequence-scan-20261117/{PLAN.md,probe_sequences.py,make_report.py}`
- `runs/fusion-sequence-scan-20261117/{RESULT.md,META.md}`

`census.json` 不跟踪；随机张量不落盘。

## 预登记

- `86eb4545`：PLAN 在任何测量之前落地（device_runs: 0）。
- `95aea60c`：测量前修订，把「值得做」的步进份额阈值写成 1%。
- `7def034b`：探针 + 报表；step_ms 明确为完整一步（qwen 11170 ms = 32×349 ms/block）。
- `69201395`：**第一遍正式测量之后、最终 run 之前**的分析修订：
  1. 汇总的 `W/B_base` 是秒，写进 `*_ms` 漏乘 1000；第一遍 cells 保留但汇总作废。
  2. 预登记的 `2×max-min spread` 被单个冷样本放大；最终融合判定改为
     median/steady/min 三个稳健估计都 ≥5%（收紧，不是放宽）。
  3. MLX 0.32.3 没有 `mx.log_softmax`；F 的手写分解改为 logsumexp+subtract+gather。

判据线、流量口径、分母规则、指标选择一条未动。

## Method

- 分母：本机实测（BF16 matmul 4 形状取最好；R+W 4/16/64/256/512/1024 MB 扫描；
  纯读诊断；提交地板），不用 datasheet。
- 同尺寸基 = 不超过该字节数的最大 R+W 扫描档；主判据仍按 #488 的平台值/同尺寸基口径。
- 理想流量 = 只保留序列边界的读写 + 权重一次；实际流量 = 每个 op 各读各写；
  差额 = 可融合空间。
- roofline 护栏：compute-bound 序列的 `ΔW` 不当成可回收时间；5% / 1% 是报告阈值。
- `mx.compile` 融合用子链时间判（eager vs compiled，三个稳健估计），不用 kernel 计数。
- 段纪律：每段前后 `vm_stat`，swapouts Δ>2000 页判 VOID；逐段 thermal；预算硬停。
- 计时：一次调用 + 一次 `mx.eval` 为一个样本；中位 + min/max/spread；预热不计入；
  默认 31 reps（天花板 9/5，地板 99）。

## Counts

- 31 个 cells；8 个 section；7 条序列行（A/B/B2/C/D/E/F）。
- 3 条带宽序列在编译后仍 <100% 同尺寸基：B 73.4%、C 75.2%、D 96.5%。
- 其中 C/D 已融合（单 kernel / geometry 缓存 / SDPA 内 softmax），**只有 B 未融合**。
- B：space 0.3280 ms/block，26.63% of sequence，**0.09% of step**（<1% 门槛）→ 不做。
- A/E compute-bound；F eval-only 已融合。
- **`elem.silu` 的 eager 缺口在 compiled 块里被融合**：3.0780 → 1.9540 ms（−36.52%）。

## Device

| 项 | 值 |
|---|---|
| GPU smoke（preflight，`--smoke`） | 3.4 s；只用于脚本校验（CPU 的 MLX elementwise 编译在本机 macOS 27 SDK 上链接失败，GPU 正常） |
| 正式 run 1 | 40.3 s；汇总单位缺陷作废；cells 保留未用 |
| **正式 run 2（最终）** | **39.62 s** |
| 合计 | **~83 s**（预算 20 min 的 ~7%） |
| swapouts | 全部 8 段 Δ+0；thermal 0；无 VOID；`stopped_early_at=None` |
| 两把锁 | 经 `python -m orchestrate.lock_run` 排序阻塞持有 |
| 落盘张量 | 0 |

## Caveats（与 RESULT §9 对应）

- 只在 MLX 0.32.3 上测；minicpm5 target 自钉 0.31.2，其 B2 行不是该 lane 的判据。
- 不加载 mflux/权重；fc25 的 MPP projection 不复制，A/E 用 BF16 GEMM 代替；
  绝对时间不等于 fc25 的 MLP 实际耗时。
- `mx.compile` 融合是时间推断，不是 kernel 计数。
- 单次最终 run；4096³ 与 1 GiB 的离群样本使 spread 很大；`t_floor` 形状无关性不成立，
  未从主数字扣。
- C/D 的 `u_seq` <100% 是单 kernel 相对同尺寸基的效率，不是序列缺口。
- `E.layout_out_contiguous` 也在 floor，本 shape 未强制物化 copy。
- 外部 step 分母（349 ms/block、11170 ms/step、33 ms/token）来自仓内已合并记录，
  不是本轮测量，只用于折算。
- **GitHub Project tracking 未更新**：本机 `gh` token 只有 `repo/read:org/gist`，
  没有 `read:project`/`write:project` scope；issue/PR 里的状态是本轮的唯一跟踪。
