---
run: round93-sdpa-dispatch-20261117
issue: 453
round: 93
kind: paper-code / archive_only
device_runs: 0
lock_held: none
base: 7a7f7012a4c3f50818aa0cb840e165dac4370a69
date: 2026-11-17
---

# #453 第 93 轮：SDPA 派发路径核对 + 同几何探针改成可执行（零设备）

> 本轮按 issue 原文只做**纸面/代码类**工作：不加载模型、不取 Metal 锁、不建 ANE 包、
> 不跑 gate/bench、不改 `enginetailor/` 任何源码、不写 KEEP/STOP 或验收声明。
> 设备运行留到 swap 回落到 < 3 GiB（本轮实测 5.90 GiB）。

## 0. 本轮要回答什么

第 92 轮（#447 / PR #448）把 C3 的下一步收敛为：

> “SDPA 的 split/blocked 实现若不比现在的融合路径快（≥60 lane ms），C3 关闭；
> 快则 C3 才继续。” 并预登记了 Q0–Q5 探针（设备 3–5 分钟）。

本轮不改这个方向，只做两件事：

1. **用源码回答 Q0 的一半**：13.38 ms 到底是不是“bd256 没有融合内核”或“MLX 版本
   差异”？——都不是。MLX 0.32.4 对 `head_dim == 256` 的 prefill **主动选择**
   unfused fallback（源码明写 “Unfused path is faster”）。所以第 92 轮用 bd128 的
   atlas 锚比较，比的是**两条不同派发路径**，不是同一路径的两个版本。
2. **把探针改成可执行、且判据正确**：真问题不是“手写 split 能不能快”，而是
   **`force_fused=True` 的 bd256 steel_attention 在同几何上快不快**。这是一个
   10 秒级、无模型、无 ANE 的 arm；若快，候选可能就是一行 `force_fused`。
   手写 split（第 92 轮 Q2）被降级为不必要：MLX 的 fallback 本身已经是
   `matmul + softmax + matmul`，手写同构实现不可能有数量级差异。

## 1. 判定规则（写在结果之前）

1. **源码优先**：派发路径以钉住的 MLX 0.32.4 源码为准；只有源码不能回答的
   运行时问题（同几何的实际价格）才留给设备。
2. **同几何地板**：探针的 upper/lower 对照是 **default（派发选中的 fallback）**
   与 **forced fused（bd256 steel_attention）**，两者只差派发，不差数学、不差输入。
3. **C3 判定沿用第 92 轮门槛**：114.7 lane ms；其它已识别项（out_proj 19.8 +
   o_proj 13.7 + qknorm 15.6）合计 49.1 lane，所以 SDPA 需要 **≥65.6 lane ms**。
   所有项都是 forced-eval 上界，所以合计是**可回收上界**：上界不过线，C3 可关闭。
4. **不预支结论**：本轮不判定 C3 成立/关闭，只把“下一枪打哪里”变成一次
   10 秒级、判据先落盘的测量。

## 2. 本轮明确不做

- 不重跑第 89/91/92 轮的任何设备 arm，不重测 A2；
- 不运行探针（`--run` 需要 `--execute`、双锁和 swap 门，本轮一个都不满足）；
- 不把 #230 的 A2 表搬进 main（owner 尚未裁定）；
- 不打开/关闭 cell，不声称任何 C3 候选成立。
