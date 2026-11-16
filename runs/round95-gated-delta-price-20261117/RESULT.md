# RESULT — 第 95 轮：`gated_delta` 的单价地板（#461）

- kind: **measurement / light**（`device_runs: 2`；均无模型、无 ANE、无 gate、无源码改动）
  - 1 次预登记主探针（`receipt.json`）
  - 1 次 R0 诊断对照（`receipt2-diagnostic.json`，第二次运行前另写 `META-addendum.md`）
- base `c763b4f9`；预登记提交 `b7504c36`（`device_runs: 0`，在任何设备运行之前推送）；
  数据/JSON 修复 `e43990d1`；诊断追加预登记 `83bbdb74`
- 新增 `probe/jev_gated_delta_price.py`、`tests/test_jev_gated_delta_price.py`、
  `runs/round95-gated-delta-price-20261117/{META.md,META-addendum.md,RESULT.md}`
- 不改 `enginetailor/` 源码、不改 oracle/gate、不写 KEEP/STOP、不声称任何候选成立

---

## 0. 结论先行

1. **已 vendored 的 chunked 平行路径在这台 M4 上比现行 Metal 顺序 kernel 慢 4.4–4.7×
   → 它不是地板，`gated_delta` 没有可复用的 kernel 余量。**
   36 个 GDN unit 的同进程交错测量（两遍、正反序）：

   | arm | 中位 ms/unit | 相对 kernel |
   |---|---:|---:|
   | **kernel（production packed）** | **2.567** | 1.00× |
   | chunked C16 | 15.602 | 6.08× |
   | **chunked C32（最快）** | **12.061** | **4.70×** |
   | chunked C64（vendored 默认） | 15.716 | 6.12× |
   | chunked C128 | 35.725 | 13.92× |

   主探针（无 burn-in）给出同一结论：kernel 2.758，chunked 最好 12.093（4.39×）。
   **两个 receipt、所有 C、两遍交错方向一致，负号不依赖任何口径修正。**

2. **数值上 chunked 是等价的**：全 T 对 kernel 的 `y` rel-RMSE 1.2e-5–1.9e-5、
   `state` 1.0e-7–1.2e-6，max|Δy| = 3.05e-5（fp16 一个 ULP 级）；
   `T=128` 对逐 token 参考 `gated_delta_ops` 的 rel-RMSE 1.7e-5（chunked C64）。
   **它慢不是因为它算错了，是因为它做了更多、更小的 matmul。**

3. **R0 未过带，按预登记规则不能拿本轮绝对值替代 A2 的 3.91。**
   诊断对照把三个候选解释逐一测了：

   | 诊断比值 | 实测 | 预登记预期 | 判定 |
   |---|---:|---|---|
   | `production_update / kernel` | **0.946** | H1 若 ≈1.2–1.4 则 wrapper 解释 R0 | **否**（完整 `gated_delta_update` 与裸 kernel 同价） |
   | `kernel_masked / kernel` | **1.808**（4.641 / 2.567） | H3 若 ≈1.4 且 masked≈3.9 则 mask 路径解释 R0 | **部分**：masked 确实慢 1.8×，但 4.641 不是 3.91；且 wavefront 的 `ssm_mask is None`（`packed_conditions` 全 true） |
   | 3 s burn-in 后 kernel | **2.567**（两遍 2.366 / 2.746） | H2 若仍 2.5–3.0 则 in-lane 时钟/口径差异 | **一致，但未证明** |

   结论：**A2 的 3.91 与紧凑循环的 2.567 之差不是 wrapper、不是 mask 能解释的；
   最可能是 A2 那种逐 stage `mx.eval` 的串行归因 pass 的时钟/功耗条件（未归因）**。
   所以账本继续用 3.91 作 in-lane 上界，本轮只把它旁边的**紧凑循环地板 2.567** 报出来，
   不替换、不据此改任何 C3 结论。

4. **对账本的含义**：

   ```
   A2 的 98.2 lane       = 3.91 ms/unit × 36 × 0.69732
   本轮紧凑循环地板      = 2.567 ms/unit × 36 × 0.69732 = 64.4 lane
   两者之差              = 33.7 lane（约 1.9% 的 1803.5 ms 墙；这是口径差，不是候选）
   已 vendored 替代      = −238 lane（更慢，不是回收）
   ```

   **“gated_delta 98.2 lane 没有地板”这一条现在结清了：可复用替代没有地板；
   紧凑循环下算子本身只要 64.4 lane。** 自定义 kernel 若要做到比 2.567 ms/unit 更快，
   需要比现行 packed kernel 更高的有效吞吐；本轮没有测到任何这样的实现
   （见 §5 的边界）。

5. **不重开 C3。** C3 已由 owner 按 #455 的预登记判据关闭；本轮是独立的算子定价，
   不是 C3 的续命。

---

## 1. 本轮实际执行了什么

### 1.1 主探针（`receipt.json`）

```bash
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_gated_delta_price.py --run --execute \
  --out runs/round95-gated-delta-price-20261117/receipt.json
```

| 项 | 值 |
|---|---|
| 运行时刻 | 2026-11-17 06:11:25 CST（epoch 1794867085） |
| 探针 commit | `e43990d1` |
| 双 Metal 锁 | 由 `orchestrate.lock_run` 祖先持有，运行后释放 |
| MLX / mlx-vlm | 0.32.4 / 0.7.11（与 A2 相同） |
| 形状 | `B=1, T=1393, Hk=Hv=16, Dk=Dv=128`；q/k/v fp16、g fp32、beta fp16、state fp32 |
| `packed_conditions` | **全 true**（T>1、mask None、g.ndim=3、Dk=128、Dv%8=0、g/state fp32）→ 走 `gated_delta_step_packed_btree` |
| 窗口账本 | 5 个窗口 swapouts 均 **194301195（未增长）**、swap 6399.94 MiB、thermal 0 |
| VOID | **无**（`void_arms: []`） |
| 模型 / ANE / gate | 未加载 / 未建 / 未跑 |
| receipt sha256 | `b61ef589fa8b9a821222cc73186dc441c34cf65620e3b8de085fb1092d576e8e` |

计时方法：每个 arm 5 次 warm；两遍（正序、反序）交错，每遍每 arm 21 次；
`mx.eval` + `mx.synchronize` 包住每次调用；报合并 42 次中位。**这是第 94 轮
“单次顺序测量第一个 arm 上偏 3–23%”的直接修正。**

### 1.2 R0 诊断（`receipt2-diagnostic.json`）

```bash
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/.../jev-m4-env/bin/python probe/jev_gated_delta_price.py \
  --run --execute --diagnose --burn-seconds 3 \
  --out runs/round95-gated-delta-price-20261117/receipt2-diagnostic.json
```

| 项 | 值 |
|---|---|
| 运行时刻 | 2026-11-17 06:13:22 CST（epoch 1794867202） |
| 额外 arms | `kernel_masked`（全 true `[T]` bool mask）、`production_update`（完整 `gated_delta_update`） |
| burn-in | 3 s 连续 kernel |
| 窗口账本 | swapouts 均 194301195（未增长）、swap 6399.94 MiB、thermal 0 |
| receipt sha256 | `2cfb78da60cfe12b45c4875845f80d16476bc7131c61c7680f4f52f63e9a4e71` |

---

## 2. 主探针的完整数字

| arm | pass 1 中位 | pass 2 中位 | 合并中位 (n=42) |
|---|---:|---:|---:|
| kernel | 2.941 | 2.691 | **2.758** |
| chunked C16 | 14.758 | 15.588 | 15.020 |
| chunked C32 | 12.641 | 11.699 | **12.093** |
| chunked C64 | 15.510 | 15.798 | 15.633 |
| chunked C128 | 35.852 | 35.792 | 35.822 |

zeros 数据对照（晚于主 arm 运行）：kernel **2.308**、chunked C64 **14.233**。
**数据无关性成立**：zeros 与随机输入下两种实现的排序和量级一致；kernel 的
2.308 vs 2.758 差主要是整轮运行中的时钟爬升（第 94 轮同形偏差），不是数据相关分支。

预登记判据输出：

```json
{"saved_raw_ms": -336.04, "saved_lane_ms": -234.33, "verdict": "CLOSE",
 "best_arm": "chunked_C32", "r0_kernel_in_a2_band": false,
 "r1_numerics_ok": true}
```

按预登记规则，R0 失败把判决覆盖为 **`ENV-DRIFT`**（不是 `CLOSE`）；
但 **candidate-specific 的结论仍是 CLOSE**：chunked 在每一对比较里都慢 4.4× 以上。

---

## 3. 数值等价性（不是 gate，只判实现是否语义可用）

全 T 对 kernel：

| chunked | y rel-RMSE | y max\|Δ\| | state rel-RMSE | state max\|Δ\| |
|---|---:|---:|---:|---:|
| C16 | 1.16e-5 | 3.05e-5 | 1.00e-7 | 7.08e-8 |
| C32 | 1.31e-5 | 3.05e-5 | 1.53e-7 | 1.49e-7 |
| C64 | 1.55e-5 | 3.05e-5 | 7.13e-7 | 8.05e-7 |
| C128 | 1.87e-5 | 3.05e-5 | 1.21e-6 | 1.24e-6 |

`T=128` 对 `gated_delta_ops`（逐 token 顺序参考）：

| arm | y rel-RMSE | state rel-RMSE |
|---|---:|---:|
| kernel | 2.98e-6 | 4.67e-8 |
| chunked C64 | 1.67e-5 | 2.07e-6 |

**结论：vendored chunked 的数学是对的，慢是性能问题，不是数值问题。**
若将来要用它，仍需过注册 gate；本轮没有跑 gate。

---

## 4. 为什么慢（机制，量级估计）

两个实现在同一组形状上：

- packed kernel：每个 unit 沿 T 顺序 1393 步，状态是 `[16,128,128]` fp32；
  估算 ~2.6 GFLOP/unit，实测 2.567 ms → **~1.0 TFLOP/s 有效**；
- chunked：把 T 切成 C，做 `KK`、`qk^T`、三角求解、`Tinv@beta*v`、`Tinv@kbeta`、
  `M@Kt`、`M@U0`、逐 chunk 的 `Qeff@S`、`Kt@S`、`Uscaled@k`；估算 **~4.9 GFLOP/unit**
  （约 1.9× 的数学量），全部在 **fp32** 内部，实测 12.061 ms → **~0.41 TFLOP/s**。
- 所以 chunked 同时付了**更多 FLOP**（~1.9×）与**更低的有效吞吐**（~2.4×）：
  小矩阵（C×C、C×128）+ 每 chunk 的 Python 循环与多次 dispatch。
- **要在 2.567 ms 内跑完 4.9 GFLOP，需要 ~1.9 TFLOP/s 的有效吞吐**，约为现行 kernel
  达到的 1.0 TFLOP/s 的 1.9×，也约为 chunked 当前 0.41 的 4.7×。这不是一个
  “换个 chunk size”能补上的差距；它是另一条算法/内核工程路线。

**没有测 `mx.compile(gated_delta_chunked)` 或手写 chunked Metal kernel**：
它们可能把 Python/dispatch 开销压下去，但上述 FLOP 账要求仍高；
本轮预登记的候选是“已 vendored 的实现”，不是“为它写一个新内核”。
这条留作未测边界（§6），不冒充结论。

---

## 5. 对账本与 C3 的影响

| 量 | 现账本 | 本轮 |
|---|---:|---:|
| `gated_delta` 每 unit（A2，real in-lane、串行归因） | 3.91 ms | 保留为 in-lane 上界 |
| 紧凑循环 kernel（同形状、同 dtype、synthetic） | — | **2.567 ms** |
| 完整 `gated_delta_update`（含 g/beta、cache 包装） | — | **2.428 ms**（诊断） |
| masked generic kernel（全 true mask） | — | **4.641 ms**（诊断） |
| chunked 最好（C32） | — | 12.061 ms |

- **98.2 lane 这个数不是“可回收量”**，它是 A2 在串行归因 pass 里测到的算子价。
  本轮把它拆成“in-lane 3.91 / 紧凑 2.567 / 完整 update 2.428”，并证明
  **可复用替代（chunked）没有回收**。
- 若一个自定义 kernel 能在真实 lane 里做到 2.567，对 A2 账本的差是 33.7 lane
  （约 1.9% e2e 投影）；**但本轮没有实现或验证这样的 kernel**，不把它写成候选。
- **C3 不需要重开**：C3 的关闭依据是 SDPA 的 22.97/21.16 lane < 30，与本轮无关。
- **D3 的后续**（若 owner 想继续）：不是“把 chunked 接进来”，而是“做不做一条
  新的 fused/chunked GDN kernel 研究”；它的门槛是**先证明能 < 2.567 ms/unit**，
  再谈 lane 与 gate。本轮给出的是这个门槛的实测值。

---

## 6. 边界与未做

- **synthetic 张量，不是 real in-lane**：q/k 按 production `_normalize_qk` 归一化
  （首跑用未归一化的 raw normal 导致 1393 步递推溢出成 NaN，见 §7），
  但没有用真实 forward 捕获的激活；`v` 是标准正态、`g/beta` 由随机 `a/b/A_log` 现算。
  算子无数据相关分支，价格是形状/dtype 主导；但**输入连续性、cache 更新、
  `_compute_g_beta` 的外围成本不在主比较内**（诊断已把完整 update 测到 2.428，
  与裸 kernel 同价）。
- **R0 未归因**：3.91 vs 2.567 的差最可能来自 A2 串行归因 pass 的时钟/功耗条件，
  但本轮**没有** timeline/clock 计数器证据，不写成机制，只写“未归因”。
- **只测 row 655 的 chunk 形状**（T=1393）；不外推到 stock T=2786、其它 K、其它行。
  其它 T 上 kernel 与 chunked 的相对价格**未知**。
- **没有测 compiled chunked / 手写 chunked kernel**：见 §4。
- **没有跑 gate / real e2e**：本轮只定价，不产生 candidate、不声称任何速度验收。
- **没有测 masked 路径在生产里是否出现**：`packed_conditions` 只证明本轮构造的
  production 条件；其它调用方（padding/batch>1）是否走 masked 未审。
- CI：`smoke` / `issue-contract` 可能仍因账户计费不启动（第 92–96 轮同一问题）；
  本轮相关验证是本地的 `py_compile`、8 个 CPU 测试、静态检查与两份 receipt。

---

## 7. 一次失败的首跑（如实记录）

第一次设备运行（06:10:37 CST）在写 receipt 时因 `NaN` 失败，**没有产生任何持久数字**：

1. **合成数据不稳**：首版用 raw `mx.random.normal` 生成 q/k，没有做 production
   `_normalize_qk` 的 L2/RMS 归一化；GDN 递推在 1393 步后状态溢出为 Inf/NaN。
   这是**数据构造错误**，不是任何实现的性能/数值发现。
2. **JSON 不健壮**：非有限值让整个 receipt 写不出去（`allow_nan=False`）。

修复（`e43990d1`）：q/k 按 `_normalize_qk` 归一化；`_rel_metrics` 对非有限值记
`nonfinite: true`；`_write_receipt` 递归把非有限值替换为 `null`，让一个坏 arm
不能毁掉整份收据。**判据未改。** 修复后主探针与诊断两次运行都 `status: ok`。

---

## 8. 复现命令

```bash
# 0) 静态检查（无 MLX / 无设备）
python3 -m py_compile probe/jev_gated_delta_price.py
python3 probe/jev_gated_delta_price.py
python3 -m unittest tests.test_jev_gated_delta_price -v   # 8 tests

# 1) 主探针
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_gated_delta_price.py --run --execute \
  --out runs/round95-gated-delta-price-20261117/receipt.json

# 2) R0 诊断
python3 orchestrate/lock_run.py \
  --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  /Users/haiyan-mini/Agent4Kernel/jev-m4-env/bin/python \
  probe/jev_gated_delta_price.py --run --execute --diagnose --burn-seconds 3 \
  --out runs/round95-gated-delta-price-20261117/receipt2-diagnostic.json

shasum -a 256 runs/round95-gated-delta-price-20261117/receipt*.json
```

---

## 9. 待决

| 项 | 现场 | 需要谁 |
|---|---|---|
| `gated_delta` 是否还有自定义 kernel 路线 | 已 vendored 的 chunked 慢 4.7×；紧凑循环 floor 2.567 ms/unit；新 kernel 需先证明 <2.567 | owner 决定是否开一条独立 kernel 研究（不是本轮授权内的“轻量测量”） |
| A2 的 3.91 与紧凑 2.567 的口径差 | 已排除 wrapper 与 mask；最可能是串行归因 pass 的时钟条件，未归因 | 不需要动作；后续引用 98.2 lane 时应同时引用 64.4 lane 的紧凑地板 |
| C3 | 已在 #455 按预登记关闭 | 无 |
