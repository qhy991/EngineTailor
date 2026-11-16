# RESULT — 第 94 轮：forced-fused SDPA 同几何实测（#455）

- kind: **measurement / light**（device_runs: 3；三次均为 zeros arm，无模型、无 ANE、无 gate）
  - 1 次预登记探针（receipt，单次顺序测量）
  - 2 次交错对照（第一版用于排查 atlas 异常；第二版是带 burn-in 的 warm 对照）
- base `392344cf`；探针改动在 `0620d0ab`；新增 `runs/round94-sdpa-fused-20261117/{META.md,RESULT.md}`
  + 本地 receipt/evidence（gitignored）
- 不改 `enginetailor/` 源码、不改 oracle/gate、不写 KEEP/STOP、不声称任何 C3 候选成立
- 判据沿用第 93 轮预登记（`runs/round93-sdpa-dispatch-20261117/META.md`），**运行前已落盘，本轮未改**

---

## 0. 结论先行

1. **forced fused 确实更快，但只值 21–23 lane ms（约 2.0% lane），低于预登记的 30 lane CLOSE 线，
   所以本轮判定 CLOSE。**

   | chunk | default（fallback） | forced fused | 节省 | 倍数 |
   |---|---:|---:|---:|---:|
   | c0 1393×1393 | 6.170 ms | 3.560 ms | 2.610 | 1.73× |
   | c1 1393×2786 | 12.163 ms | 9.715 ms | 2.448 | 1.25× |
   | 12 unit 求和（warm 对照） | **110.00 ms** | **79.65 ms** | **30.35 raw = 21.16 lane** | — |
   | 12 unit 求和（正式 receipt） | 112.27 ms | 79.33 ms | 32.95 raw = 22.97 lane | — |

   receipt 的判据输出是 `saved_lane = 22.97 < 30 → CLOSE`；warm 对照把量级修正到 21.16，
   判定不变。两者都按 `saved_raw × 0.69732` 计入 lane。

2. **C3 过不了线，而且对定价争议是稳健的。**
   本轮实测上界：`22.97 + 49.1 = 72.07`（receipt）/ `21.16 + 49.1 = 70.26`（warm）。
   即使按 A2 的 13.38/unit 重定价（它比本轮 warm default 高 46%），节省上界也只有
   `56.4 lane`，合计 `105.5 < 114.7`。**三种读法都到不了 114.7。**

3. **机制被真机证实：stock 走 fused，波前把它推成 fallback。**
   `stock_full`（2786×2786）的 default 12.916 vs fused 12.880（差 +0.28%）——两者是同一条
   fused 路径，符合第 93 轮对 `:1452-1455` 的源码判断。波前两个 chunk 的 default 合计
   18.712/layer（receipt），比 stock 贵 **5.796/layer = 34.78 raw = 24.25 lane**；
   强制 fused 后只剩 **+2.05 raw**（1.43 lane）。也就是说：**切分造成的派发代价约 24 lane，
   forced fused 能收回其中的 21–23 lane。**

4. **几何有代价，但只解释约 27%，不是 4.98× 的主因。**
   同版本、同主机、同总宽度的 fused-vs-fused：bd256 c0 = 3.560 ms，
   bd128 atlas 2.860 ms 按 T 归一到 1393 是 2.799 ms，**+27.2%**。
   第 92 轮的 4.98× 比的是 fallback 与 fused 两条派发路径，不是几何。

5. **版本项只有约 +3%**（atlas warm default 2.819 ms vs 0.31.2 的 2.744 ms，+2.7%）。
   也就是说 atlas 锚在 0.32.4 上复现，R0 通过；第 92 轮用 2.686 作分母没有大的版本偏差。
   （本轮第一版探针报告过 +27%，那是首个 arm 的冷启动偏差，见 §3.2。）

6. **160.56 与 110.00/112.27 的差是“价格差”，不是“median×12 口径差”。**
   12 个 unit 是 6/6 两种形状，pooled median 约等于两个形状中位的中点，`median×12` 与按形状
   中位求和的差只有形状内抖动（二阶量，解释不了 43–46%）。差额来自 A2 的单价更高，
   本轮**没有**解释它（real arm 未跑）。

---

## 1. 本轮实际执行了什么

### 1.1 正式探针（receipt）

```bash
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_sdpa_dispatch.py --run --execute --swap-limit-mib 8192 \
  --out runs/round94-sdpa-fused-20261117/receipt.json
```

| 项 | 值 |
|---|---|
| 运行时刻 | 2026-11-17 03:05:50 CST |
| 探针 commit | `0620d0abfcac` |
| 双 Metal 锁 | 由祖先 `orchestrate.lock_run` 持有（探针按 dev/inode 验证），运行后已释放 |
| MLX / mlx-vlm | 0.32.4 / 0.7.11 |
| swap 门 | `--swap-limit-mib 8192`（owner 第 94 轮红线）；实测 swap 6388 MiB |
| 窗口 swapouts | preflight / zeros / postflight **均为 194295823（未增长）** |
| 窗口 swap used | 6388.0 MiB（三窗口不变） |
| thermal / load | 0 / (1.79, 2.23, 2.17) |
| VOID | **无**（`void_arms: []`） |
| zeros arm 耗时 | 2.09 s |
| 模型 / ANE / gate | 均未加载/未建/未跑 |

receipt：

```
path   runs/round94-sdpa-fused-20261117/receipt.json   (gitignored: runs/*/**)
sha256 6b3141fbb98b3548ff449c4541675092bb599ea2fac3c204d02226ccfc9f2d48
```

> 为什么允许 8192：第 93 轮的 3072 MiB 门是**那一轮** owner 给的开测条件；第 94 轮 owner
> 原文是“可做轻量测量……守红线（swap>8GB 停、独占窗口）”。本轮只在**无模型**的 zeros arm 上
> 用 8192，`--real` 仍强制 3072（探针里硬编码），且 `--swap-limit-mib` 不允许超过 8192。
> 探针默认值仍是 3072，未静默放宽。

### 1.2 交错对照（用于排查首个 arm 的冷启动偏差）

正式 receipt 的 atlas arm（第一个测量）给出了 default 3.483 / fused 3.090，差 0.393 ms；
而最后一个 arm（stock）的差只有 0.036 ms。为判断这是派发差异还是时钟爬升，加跑两次
**default/fused 交错**的对照（同样双锁，无模型）：

| 对照 | 文件 | 内容 |
|---|---|---|
| 第一版 | `runs/round94-sdpa-fused-20261117/evidence/interleaved.txt` | atlas + c0，3 轮交错，无 burn-in |
| 第二版（采用） | `.../evidence/interleaved2.txt` | atlas + c0 + c1，先 burn-in 再 4 轮交错 |

第二版结果（每臂 5 warm + 21 次，取后两轮中位）：

| shape | default | fused | saving | 倍数 |
|---|---:|---:|---:|---:|
| atlas bd128 T=1408 | 2.819 | 2.860 | **−0.041**（fused 慢 1.5%） | 0.99× |
| c0 1393×1393 | 6.170 | 3.560 | 2.610 | 1.73× |
| c1 1393×2786 | 12.163 | 9.715 | 2.448 | 1.25× |

结论：**atlas 的 default 与 fused 是同一条内核（源码上 bd128 走 fused），0.393 ms 的差是
首个 arm 的冷启动/时钟爬升，不是派发差异。** c0/c1 的节省在 warm 状态下稳定
（c0 逐轮 6.156–6.247 / 3.546–3.571；c1 12.123–12.231 / 9.713–9.902）。

---

## 2. 正式 receipt 的四个 arm（单次顺序测量，5 warm + 21 次，中位）

| arm | 形状 (h/kv/q/kv/d) | default | fused | 节省 | 倍数 |
|---|---|---:|---:|---:|---:|
| A0 atlas bd128 | 16/2/1408/1408/128 | 3.483 | 3.090 | 0.393 | 1.13× |
| A1 jev c0 | 8/2/1393/1393/256 | **6.457** | **3.566** | **2.891** | **1.81×** |
| A2 jev c1 | 8/2/1393/2786/256 | **12.255** | **9.655** | **2.600** | **1.27×** |
| A3 stock full | 8/2/2786/2786/256 | 12.916 | 12.880 | 0.036 | 1.00× |

单位：ms，fp16，`mask="causal"`。**A0 与 A1/A2 含约 3–23% 的冷启动上偏**（§1.2）；
warm 数值见 §1.2。判据使用的是正式 receipt，因此判定仍按 receipt 数。

派生量（receipt）：

```
wavefront default /layer = 6.457 + 12.255 = 18.712
wavefront fused   /layer = 3.566 +  9.655 = 13.221
stock             /layer =                12.916   (default) / 12.880 (fused)

default:  波前 − stock = +5.796/layer → × 6 = 34.777 raw → 24.25 lane
fused:    波前 − stock = +0.341/layer → × 6 =  2.045 raw →  1.43 lane
saved = 6 × (2.891 + 2.600) = 32.945 raw → 22.97 lane
```

---

## 3. 预登记判据对照

### 3.1 判定

| 判据 | 条件 | 本轮 | 结果 |
|---|---|---|---|
| **R0 环境** | A0 的 default/fused ∈ [1.8, 4.0] ms | 3.483 / 3.090（receipt）；warm 2.819 / 2.860 | **通过** |
| **R1 stock 阈值** | A3 default ≈ fused（都走 fused） | 12.916 vs 12.880（+0.28%） | **通过**，派发机制与源码一致 |
| **R2 chunk 节省** | `saved_raw = 6 × (c0+c1 saving)` | 32.945 raw（receipt）/ 30.351（warm） | 记录 |
| **R3 C3** | ≥65.6 CANDIDATE；30–65.6 MARGINAL；<30 CLOSE | 22.97（receipt）/ 21.16（warm） | **CLOSE** |
| **R4 数值** | real arm 的 max\|Δ\| / rel-RMSE | 未运行 | **无声明** |
| **VOID** | swapouts 增长 / thermal>0 | 无增长 / 0 | 有效 |

`decide()` 的输出（receipt 原样）：

```json
{"saved_raw_ms": 32.94, "saved_lane_ms": 22.97,
 "other_items_lane_ms": 49.1, "upper_bound_total_lane_ms": 72.07,
 "c3_threshold_lane_ms": 114.7, "required_sdpa_lane_ms": 65.6,
 "verdict": "CLOSE",
 "reason": "SDPA saving is below 30 lane; the other items alone are below the C3 threshold"}
```

### 3.2 测量方法上的一个真实问题（本轮发现）

探针按固定顺序测四个 arm，每个 arm 只有 5 次 warm-up。GPU 从空闲状态起测时，**第一个 arm
（atlas）的前 21 次采样处在时钟/功耗爬升期**：atlas default 3.483 → warm 2.819（+23%），
c0 default 6.457 → warm 6.170（+4.7%），c0 fused 3.566 → warm 3.560（+0.2%）。
后果：receipt 的 atlas 差（+0.393）是伪差；c0/c1 的 saving 被高估约 7–10%（32.9 vs 30.4 raw）。
**判定不变**（22.97 与 21.16 都 < 30），但下一轮设备测量应给探针加 burn-in 或改成交错
（本轮不改探针协议——那是看到结果之后的事，会污染预登记）。

---

## 4. 对账本与 C3 的修正

### 4.1 波前的“切分派发代价”被量化了

```
default 波前 vs stock：  +34.78 raw = 24.25 lane（receipt 内部同一次测量）
forced fused 收回：       30.35–32.95 raw = 21.16–22.97 lane
残余：                   + 2.05 raw =  1.43 lane
```

所以“波前把 fused 推成 fallback”不是推测，而是 **约 24 lane 的实测代价**；同时它说明
**这 24 lane 不是注意力算子的固有成本，而是调度/派发选择**。

### 4.2 几何：约 +27%，不是 4.98×

第 92 轮 §4.1 用 atlas bd128（2.744 ms，0.31.2）比 8×256 的 13.38 ms，得到 4.98×，
并把“geometry（8×256 vs 16×128）”列为待排混淆。本轮 warm 同版本对照：

```
atlas bd128 fused 2.860 → 按 T 归一到 1393: 2.799 ms
jev c0 fused:                                 3.560 ms   (+27.2%)
```

**bd256 fused 比同总宽度的 bd128 fused 慢约 27%**——有代价，但远小于 4.98×。
4.98× 的主因是 fallback vs fused 的派发（c0 的 fallback 比 fused 慢 1.73×），
加上 A2 可能含的 in-lane 固定开销（§4.4）。

### 4.3 版本项：约 +3%

atlas 锚从 0.31.2 的 2.744 到本机 0.32.4 的 warm 2.819（default）/ 2.860（fused），
即 **+2.7% / +4.2%**。atlas 锚在 0.32.4 上复现，R0 通过；第 92 轮用 2.686 作分母
没有大的版本偏差。

> 第一版探针给出的 “3.483 vs 2.744 = +27%” 是冷启动偏差，已由 §1.2 的 warm 对照推翻；
> 本文件以 warm 数为准。

### 4.4 A2 的 13.38 与本轮 6.17/12.16：未解释的 +46%

- A2（#230 的 closed 分支，`runs/jev-m4-pipeline-scan/RESULT.md`）的 sdpa 是 **in-lane、
  真实 row-655 输入、forced-eval** 的 12 个 unit 中位：13.38 ms。
- 本轮 warm zeros default 的 12 unit 求和是 110.00（等价中位 9.167），比 A2 低 **46%**
  （receipt 是 112.27，低 43%）。
- 可能的解释（未验证）：in-lane 的 KV cache `update_and_fetch`、mask 物化/布局、非连续输入、
  forced-eval 的开销，或测量会话差异。**real arm 才能分辨**，本轮没有跑（模型 4.1 GB +
  3072 MiB 门）。
- **但它不改变 C3 判定**：见 §5。

### 4.5 median×12 与 sum 的差是二阶量（修正第 93 轮 §2.4 的担心）

12 个 unit 是 6 个 c0 + 6 个 c1。pooled median 落在两个形状中位之间、约等于中点；因此
`12 × pooled_median` 与 `6 × (c0_med + c1_med)` 的差只来自形状内抖动，量级是几百 µs，
不是 43–46%。本轮按两形状中位计算时，receipt 两者都精确等于 112.2702、warm 都等于 110.00。
第 93 轮 §2.4 担心的“median×12 口径需要修正”不是这个差额的来源；**差额来自 A2 的单价**
（4.4）。

---

## 5. C3 判定与稳健性

按第 93 轮预登记 R3：`saved_lane = 22.97 < 30` → **CLOSE**；warm 对照 21.16 → 同样 CLOSE。

```
本轮实测上界：          22.97 + 49.1 =  72.07 < 114.7（receipt）
                        21.16 + 49.1 =  70.26 < 114.7（warm）
A2 单价重定价的上界：   56.42 + 49.1 = 105.52 < 114.7
```

第三种算法把 A2 高出本轮的 46% 全部记到 fallback 头上（fused 总价不变），这是对 forced fused
最有利的读法；它仍然过不了 114.7。**所以“C3 不能只靠 SDPA/forced fused 过线”这个结论不依赖
§4.4 的争议。**

> 仍有一项未定价：`gated_delta`（98.2 lane，自定义 chunked kernel，**没有已测地板**）。
> 第 92 轮把它排除在合计之外，本轮沿用。所以本轮关闭的是“已识别项集合”上的 C3 路线；
> 是否在关闭 C3 前先给 `gated_delta` 定价，属于 owner 的决定。

如果 owner 想把 forced fused 作为**独立的 ENABLE**（不是 C3）：

- 实测收益 21.2–23.0 lane（约 2.0% lane）；若按 A2 读法上界 56.4 lane（4.9%）；
- 它需要：real arm 确认 in-lane 价、Jev 注意力入口按形状开 `force_fused`、
  跑注册 gate（语义 + 数值）+ 端到端 wavefront 测量；
- 这些都不在本轮“轻量测量/纸面”的授权内，本轮不实施。

---

## 6. 未做与边界

- **real arm 未运行**：需要加载 4.1 GB 模型，探针规定 3072 MiB 门；本轮 swap 6388 MiB。
  因此本轮**没有任何 in-lane 数字、没有任何数值差、没有 gate 声明**（R4 空）。
- **冷启动偏差**：正式 receipt 是单次顺序测量，首个 arm 上偏约 23%，c0/c1 的 saving 上偏
  约 7–10%；warm 对照修正了量级（§1.2、§3.2），但**没有**重测 stock、没有重测 real arm。
- **zeros arm 的数据无关性**：attention 内核无数据相关分支，zeros 的价格对派发对照足够；
  但 §4.4 的 +46% 说明 in-lane 可能有额外固定开销，zeros 价**不能直接当 lane 价**。
- **只测 row 655 的形状族**（T=2786、K=2、PAD=1408）与一层 FA 的权重形状；
  不外推到其它 T、层或其它 wavefront 切分。
- **只测 MLX 0.32.4 的 wheel**；Apple 若打了私有补丁，派发可能与 tag 不同（R1 已排除
  本机走另一分支的可能）。
- **没有测 ANE lane**：本轮全部是 GPU 侧同几何对照，不涉及 wavefront 的 ANE 部分。
- 本轮不判 C3 最终关闭（owner 决定），也不开 candidate。
- CI：`smoke` / `issue-contract` 仍因账户计费无法启动（与第 92/93 轮同一问题），
  本地 `py_compile`、静态检查、8 个 CPU 测试通过。

---

## 7. 复现命令

```bash
# 1) 预登记判据与探针（零设备）
python3 -m py_compile probe/jev_sdpa_dispatch.py
python3 probe/jev_sdpa_dispatch.py                 # ok: true；默认门 3072 仍报警
python3 probe/jev_sdpa_dispatch.py --swap-limit-mib 8192   # ok: true；本轮的门
python3 -m unittest tests.test_jev_sdpa_dispatch_probe -v  # 8 tests OK

# 2) 正式 receipt（模型-free；同一命令）
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_sdpa_dispatch.py --run --execute --swap-limit-mib 8192 \
  --out runs/round94-sdpa-fused-20261117/receipt.json

# 3) warm 交错对照（脚本在本地 /tmp/interleave2.py；输出在 evidence/interleaved2.txt）
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python /tmp/interleave2.py

# 4) 校验 receipt
shasum -a 256 runs/round94-sdpa-fused-20261117/receipt.json
# 6b3141fbb98b3548ff449c4541675092bb599ea2fac3c204d02226ccfc9f2d48
```

---

## 8. 待决

| 项 | 现场 | 需要谁 |
|---|---|---|
| C3 的 SDPA 分支 | 预登记判为 CLOSE（22.97 / 21.16 lane < 30；上界也 < 114.7） | owner 确认关闭，或先给 `gated_delta` 定价 |
| forced fused 作为独立 ENABLE | 实测 1.25–1.73×/chunk，值 21.2–23.0 lane（上界 56.4） | owner 决定是否开一个后续轮次（real arm + 源码开关 + gate） |
| real arm（in-lane 确认 + 数值差） | 未跑；需 swap < 3072 MiB 且 4.1 GB 模型窗口 | 等内存窗口 |
| 探针的 burn-in / 交错测量 | 本轮用补充对照解决；协议改动留给下一轮 | worker（下一轮，改协议前先预登记） |
| A2 的 +46% 差异 | 未解释 | real arm 或重新定价 |
| #455 本轮 | 本文件 + receipt | owner 合并 PR |

没有“待合并的算法改动”：本轮不产生 candidate。
