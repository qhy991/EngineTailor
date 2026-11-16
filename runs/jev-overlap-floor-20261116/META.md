# META — jev-overlap-floor-20261116（第 90 轮 / #442）

- round: 90
- issue: #442
- kind: **archive_only / 纸面分解**
- **device_runs: 0** —— 本轮不上设备，一次都没有
- base: `7340d5a3`
- 上游证据: PR #441（`runs/jev-sublayer-overlap-20261116/`，第 89 轮，4 次设备运行）
- target: MiniCPM-OCR-Jev / M4，row 655（T=2786）

## 本轮要回答的

1. 1803.5 ms 怎么拆（每一毫秒哪条 lane 在忙）
2. 第 89 轮报的 1147.3 ms 下界，是在什么假设下成立的
3. 哪些理论上不可重叠
4. ≥3 个候选方向（预计回收 ms / 代价 / 风险），各自对已有 689.7 ms 预取的影响
5. 二选一：存在 ≥100 ms 的方向就下一轮实现；不存在就明说真正的可达下界

## 为什么零设备

issue #442 要求「零设备优先」。本轮所需的全部输入都已在 #229 的四份 receipt 里：

```
/tmp/r229/out-1/report.json   schedule / inventory（含 Core ML internal duration）
/tmp/r229/out-2/report.json   prefix / gpu_only / qkv_ane
/tmp/r229/out-3/report.json   split / noprefetch
/tmp/r229/out-4/report.json   depth1 / depth2
```

分解是对这些数做算术，纸面即可完成，**没有重跑任何 arm**。
候选是**纸面推演，一个都没实现、没运行**。

本轮唯一需要设备的，是 §5 里那个**决定 C1 前提的判别量**（GPU 空闲 arm 上的
Core ML internal duration，约 2 分钟）。**本轮没测它** —— 纸面做不了，
而开不开 cell 是 owner 的决定。RESULT.md §5 写明了它是什么、要多久、两种结果各自意味着什么。

## 约束遵守

- 不改 oracle / gate / 判据 / 任何已有 run 的证据
- 不重跑 #229 的四个 arm
- 没有任何代码改动 —— 本轮只加两个 md
- 没有锚的量写「未知」，不写区间（见 RESULT.md §8）
- **不把「调度写坏了」当假设**：RESULT.md §4 证明了它的反面 ——
  现有调度在实测参数下已处在最优点

## 账本

设备 0 分钟；磁盘增量 = 两个 md。无 swap / thermal 窗口（没有测量窗口）。
