# RESULT — 互抢是带宽，不是主机串行。C1 的前提被证伪（#442，第 91 轮）

- kind: **measurement-only / archive_only**
- **device_runs: 1**（预登记 `f2b55a74`，`device_runs: 0`，在设备运行之前推送）
- base `7340d5a3`；row 655（T=2786）；`--calls 3`；双 Metal 锁
- **两个 arm 全 bit-exact；swapouts Δ 0、thermal 0、swap 817.75 → 817.75 MB，无 VOID**

---

## 0. 一句话

> **`I_contended / I_solo = 1.428`** —— 预登记的判据是 **>1.25 判带宽**。
> **ANE 自己在 GPU 忙的时候就是算得更慢**，不是「主机线程被 predict 卡住」。
> **C1（把 predict 挪到工作线程）的前提被证伪**，它的上限从「122–552 ms」塌到 **≤136 ms**。

**这次预登记的 H1 成立了** —— 但我事先写了两边的含义，没有预测哪边赢。

---

## 1. 测了什么

第 90 轮（PR #443）把 656 ms 拆完了，但**互抢的物理成因没定**：
第 89 轮只在并发 arm 上记了 Core ML internal duration，GPU 空闲的 arm 没记。
本轮在**同一进程、同一行、同一次 session** 里对两个 arm 都记录它。

| arm | predict 期间 GPU | predict wall | **internal** | 调用开销 |
|---|---|---|---|---|
| `noprefetch` | **闲** | 766.2 ms | **651.2 ms** | 115.0 ms（2.40 ms/call） |
| `split` | 忙 | 1181.2 ms | **930.0 ms** | 251.2 ms（5.23 ms/call） |

同 session 对比，不受重编、缓存状态、温度漂移影响 —— 这比第 89 轮的跨 run 比较强。

## 2. ANE 那 415 ms 的增长，三分之二是硬件

```
ANE predict wall 增长          +415.1 ms  (+54.2%)
  其中 ANE 计算本身            +278.9 ms  (67.2%)   <- 线程化碰不到
  其中 调用开销                +136.2 ms  (32.8%)   <- 线程化最多碰这些
ANE 计算单独的减速倍率          1.428x     (预登记判据 >1.25 = 带宽)
```

**三分之二的互抢代价发生在 Core ML 内部**，即 ANE 在执行同一个程序、同样的字节数时
就是慢了 42.8%。进程里换个线程不会改变这件事。

## 3. 第 90 轮那两种读法，判了

第 90 轮我说「两个锚一个指一边，我不替它选边」。现在有数了：

| | 对 `I_solo` 的点估计 | 实测 651.2 |
|---|---|---|
| 读法 A（空闲开销小 → 主机侧） | 742.2 | 差 +91.0 |
| 读法 B（qkv 锚 4.73 ms/call → 带宽） | 539.3 | 差 −111.9 |

**说清楚：两个点估计都没打中，而且 A 的点估计反而更接近。**
但决定方向的不是点估计，是**计算有没有变慢**这一问 ——
`1.428x` 落在读法 B 的结论一侧，而且远过判据线。

读法 B 当时那条自我削弱的注记（「qkv 搬 23.1 MB、MLP 只搬 11.5 MB，
4.73 ms/call 对 MLP 很可能高估」）**是对的**：实测空闲时只有 **2.40 ms/call**。
它高估了约一倍 —— 所以 B 的点估计偏低。**注记对，点估计错，结论对。**

## 4. 对候选的影响

### C1（predict 挪到工作线程）：**前提被证伪，从 122–552 ms 降到 ≤136 ms**

线程化能碰的只有调用开销那 **136.2 ms**，而且那是**上界**：
它要求工作线程能把全部额外开销藏进 GPU 工作下面，还要求 coremltools 真的释放 GIL。
那 **278.9 ms 的计算减速与线程无关**。

第 90 轮给的区间 122–552 ms 的上半段**作废**。按本轮的判据，我当时若直接实现 C1，
就是白烧一轮 —— 这正是那一轮坚持「先测这个数」的理由。

### C3（压 GPU lane）：**仍然是杠杆，而且多了一条新理由**

既然两条 lane 抢的是内存带宽，**减少 GPU 侧的内存流量会同时让两条 lane 都变快** ——
不止是「少 1 ms GPU work 少 1 ms 墙」的线性账。本轮**没有测**这个二阶效应，
所以**不声称**它有多大，只记下方向。

### C2（K=2 合批）：**本轮数据让它相对变好，但仍未过线**

合批把 48 次调用降到 24 次。实测空闲 **2.40 ms/call**、并发 **5.23 ms/call** ——
并发态省的是 24 × 5.23 ≈ 125 ms 的调用开销，比第 90 轮用 5.00 ms/call 估的 120 ms 略高。
但第 90 轮列的两条风险（流水头多等、粒度变粗压低 T_BOTH）**一条都没被本轮推翻**，
且它仍是**唯一可能侵蚀那 689.7 ms 预取收益**的候选。

## 5. 本轮没回答的 / 必须说清楚的

- **绝对值在两个 session 之间漂了**：`noprefetch` 的 predict wall 第 89 轮是 884.6 ms，
  本轮 766.2 ms（**−13.4%**）；forward 第 89 轮 1803.5 ms，本轮 1871.1 ms。
  **本轮的判别比值是 session 内测的，不受此影响**；但第 90 轮那套模型里的**绝对 ms 数
  带着这个量级的 session 方差**，不该当成稳定常数读。
- **没有重新推导第 90 轮的模型**。本轮只预登记了一个量，就只报那一个量。
  用本 session 的数重算 `r_g` / `W_g` / 各条下界，**不在本轮预登记范围内，不声称**。
- 本轮 `noprefetch` 的 `t_down` = 1533.1 ms，而第 89 轮 `gpu_only` 测的 `W_g` = 1147.3 ms。
  两者口径不同（前者把 mixer 的阻塞计入 `t_down`），**差异未归因**，本轮不解释。
- **带宽这个归因是行为层的**，依据是「Core ML 内部执行时间在 GPU 忙时变长 42.8%」。
  **没有读任何内存控制器计数器**，没有直接的带宽测量。
  更准确的说法是「**与主机线程调度无关的减速**」—— 带宽是最合理的解释，不是被测到的机制。
- 只测了 **row 655 一行**，`--calls 3`。其他行、其他 T 上比值是否一样，**未知**。
- 不是 gate、不是 candidate、不是准入声明。

## 6. 判断

**下一轮应该做 C3，不是 C1。**

C1 的前提被本轮证伪，上限 ≤136 ms 且需要 coremltools 释放 GIL 才可能兑现；
C3 的前提确定、对 689.7 ms 预取路径无影响，且本轮给了它一条新理由（带宽是共享的）。

**但开不开 cell、下一轮做哪个，是 owner 的决定，我不替你定。**

## 附：方法

`/tmp/r91/probe5.py`，由第 89 轮 `probe3.py` 派生，**只加两处**：
`predict` 之后读 `last_predict_duration_in_nano_seconds`（两个 arm 都读）；
summary 里按预登记判据算比值。其余逐行不动。
`split` / `noprefetch` 对未改动的生产 `forward` **都 bit-exact**。

```python
            t = time.perf_counter()
            y = wf.progs[L].predict({"x": host})["y"]
            rec["t_predict"] = 1e3 * (time.perf_counter() - t)
            # The whole point of this round. Core ML's own execution time, so
            # the predict wall splits into (ANE compute) + (call overhead).
            ns = getattr(wf.progs[L], "last_predict_duration_in_nano_seconds", None)
            if ns is not None:
                rec["t_predict_internal"] = ns / 1e6
```

> 脚本无法入库：`.gitignore:24` 的 `/runs/*/**` 只放行 `RESULT.md` / `META.md`。
> 决定性的插桩已内联在上面。

## 附：账本

| | split | noprefetch |
|---|---|---|
| swapouts Δ | 0 | 0 |
| thermal max | 0 | 0 |
| bit-exact | **True** | **True** |
| VOID | 否 | 否 |

swap 817.75 → 817.75 MB（红线 8 GB）；磁盘 34 GiB（红线 12 GiB）；
设备约 3 分钟（预算 ≤4 h）；未编译任何新程序。
