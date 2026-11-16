# META — jev-ane-solo-internal-20261116（第 91 轮 / #442 的判别量）

- round: 91
- issue: #442（续 PR #443 的 §5）
- kind: **measurement-only / archive_only**
- **device_runs: 0**（本文件在任何设备运行之前推送）
- base: `7340d5a3`
- target: MiniCPM-OCR-Jev / M4，row 655（T=2786）
- 预算：约 2–5 分钟设备时间，≤1 次 lock_run，不编译任何新程序

## 这一轮只测一个数

第 90 轮（PR #443）把 1803.5 ms 拆完了，结论是**调度层没有余量**（只剩 8.7 ms），
而 84% 的 656 ms 是两条 lane 互抢。但**互抢的物理成因没定**，
因为第 89 轮**只在并发 arm 上记了 Core ML internal duration，GPU 空闲的 arm 没记**。

同一份数据有两种读法，指向相反的下一轮：

```
读法 A  空闲时每次调用开销小 → ANE 计算几乎没变慢 → 主机侧串行 → C1（线程化）值 122–552 ms
读法 B  qkv 独立探针的 4.73 ms/call → ANE 计算慢了 37% → 共享带宽 → C1 ≈ 0，只剩 C3
```

**本轮补上那个数**：在**同一个进程、同一行、同一次 session** 里，
对两个 arm 都记录 `last_predict_duration_in_nano_seconds`。

| arm | GPU 在 predict 期间 | 产出 |
|---|---|---|
| `split` | 忙（下一个 unit 的 mixer 已预提交） | `I_contended` |
| `noprefetch` | **闲**（完全没有预提交） | `I_solo` |

这比第 89 轮的跨 run 比较强：两个数在同一进程同一 session 测出，
不受重编、缓存状态、机器温度漂移影响。

## 预登记的判据（测之前写死，事后不改）

```
I_contended / I_solo  < 1.10   →  主机侧    →  C1 成立，下一轮做 C1
                      > 1.25   →  带宽互抢  →  C1 ≈ 0，C3 是唯一剩下的杠杆
                      1.10–1.25 →  未定      →  照写「未定」，不往任一边靠
```

中间带**不解释成任何一边**。没有锚的量写「未知」，不写区间。

## H1（可证伪）

**H1：`I_contended / I_solo > 1.25`，即 ANE 自己在 GPU 忙时算得更慢（读法 B）。**

**H1 会被什么证伪**：若比值 < 1.10，则 ANE 的计算速度基本不受 GPU 影响，
+29.1% 的 predict wall 增长几乎全部落在**调用开销**上 —— 那是主机侧的问题，
线程化有机会回收，C1 的前提成立。

我**不预测**哪边会赢。第 89 轮我预登记的 H1 被证伪过一次（把 wall 占比读成了 lane 成本），
这次把两边的含义都先写清楚，免得事后挑一个顺手的解释。

## 方法

`/tmp/r91/probe5.py`，由第 89 轮的 `probe3.py` 派生，**只加两处**：

1. `predict` 之后读 `last_predict_duration_in_nano_seconds`（两个 arm 都读）
2. summary 里算比值并按上面的判据打印 verdict

其余逐行不动，包括对未改动的生产 `forward` 的 **bit-exact 校验**
（`split` / `noprefetch` 都必须 bit-exact，否则整轮作废）。

## 约束

- 不改 `enginetailor/models/jev/ane.py`，不改 oracle / gate / 判据
- 不重跑 #229 的四个 arm 的结论，只新测 internal duration 这一个量
- 新的 `--out` 目录，双 Metal 锁，激活后 free
- swapout 账本：窗口内 swapouts Δ ≠ 0 或 thermal ≠ 0 → 整窗 VOID
- 红线：swap > 8 GB 停、磁盘 < 12 GiB 不落盘

## 运行前的机器状态

```
两把 Metal 锁    FREE（实测 flock LOCK_NB 成功）
MLX 进程         无
swap used        817.75 MB（红线 8 GB）
磁盘可用         34 GiB（红线 12 GiB）
```

## 测后补记（2026-11-16，预登记内容以上各节一字未改）

- **device_runs: 1**（预登记时为 0，该次运行在本文件推送之后）
- 两个测量窗口 **swapouts Δ 全 0、thermal 全 0，无 VOID**；swap 817.75 → 817.75 MB
- 两个 arm 对未改动的生产 forward **都 bit-exact**
- **H1 成立**：`I_contended / I_solo = 1.428 > 1.25` → 带宽互抢，C1 的前提被证伪
