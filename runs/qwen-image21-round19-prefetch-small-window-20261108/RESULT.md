# Round 19 — text-encoder prefetch 小窗口 + 内存门（救 1328² 换页）

Issue: https://github.com/qhy991/EngineTailor/issues/222
ApxInf 侧分支：`agent/prefetch-small-window-a2eda78e07f3`（qhy991/apxinf-metal，base origin/main = `a206ed56`；已验证 round-18 pin `6c6407ed` 后图像路径 crate 零提交，round-17/18 冻结 PPM 哈希继续作相等目标）。
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`；硬件：Mac mini M4 16 GB（设备独占）；MLX 0.32.3；双 Metal 锁、单进程单臂、同 recorder（`APXINF_QWEN_IMAGE_TIMING=1`）。

## 0. 任务与实现（对应 issue 任务 1/2）

第 17 轮的 prefetch worker 把 15.1 GB 分片全部读进 page cache 且无回收 → 16 GB 机器 1328² 档换页 STOP。本轮在**同一调度-only 杠杆**上收紧驻留并加运行时保护（`weights.rs`/`text.rs`，head commit `7567185f`）：

1. **小窗口预取**：worker 仍只暖「当前层 + 下一层」（`APXINF_QWEN_IMAGE_PREFETCH_WINDOW`，默认 1，~0.8 GB 上限）。**关键修复是回收**：每层 `compute(i)` 完成、权重 mmap 释放后，把该层分片字节段作为 `Msg::Purge` 投入**同一个 worker 队列**（异步、零关键路径成本），worker 用 `mmap(MAP_SHARED)` + `msync(MS_INVALIDATE)` 回收整页（只动完全包含的整页——与邻层共享的边界页不碰）；一次性的 ~0.8 GB embed 表在 gather 后同样入队回收。
2. **内存门**：encode 起点查 `vm.swapusage` used（sysctlbyname）与 host_statistics64 的可立即复用页（free+inactive+purgeable+speculative）；`swap_used > 3072 MB` 或 `available < 4096 MB`（`APXINF_QWEN_IMAGE_PREFETCH_MAX_SWAP_MB`/`_MIN_AVAIL_MB` 可调）→ 降级为**purge-only**（不预热但照回收，压力态 encode 不再增缓存）并打 `qwen-image: text prefetch disabled by the memory gate ...` 日志。`APXINF_QWEN_IMAGE_TEXT_PREFETCH=1|0` 仍为测量/回滚双向强制（=1 完全绕门，=0 为精确 legacy：无 worker 无回收）。`APXINF_QWEN_IMAGE_PREFETCH_PURGE`（默认开）可单独关回收做隔离测量。
3. **档级门控放开**：驻留不再随档位增长 → `PREFETCH_MAX_IMAGE_TOKENS` 2304 → **6889**，1328² 默认开；更大档未测仍关。统计查询失败保持 legacy admit（不盲关杠杆）。

字节、内核、求值顺序不变 → 位级安全。单元测试 23 passed / 4 ignored（门控矩阵、window 解析、整页包含数学）。

### 0.1 机制选型证据（本轮微基准 + 仪器化归因）

- **回收原语**（`experiments/qwen-image21-prefetch-small-window-20261108/madvise_microbench.py`，本机实测）：`msync(MS_INVALIDATE)` on `MAP_SHARED` —— 2.1 ms/386 MB，inactive **−386 MB**、free **+388 MB**（真回收）；`madvise(MADV_DONTNEED)` on `MAP_PRIVATE` —— 0.5 ms 但 inactive Δ**+0**（无效）；`MADV_FREE` —— purgeable 仅 +13 MB（基本无效）。
- **首版作废记录**：第一版实现用内联 `madvise(MADV_DONTNEED)`（commit `4381cdf4`）。仪器化分解（`evict=`/`join=` 计时行）显示 37 次同步 mmap+madvise+munmap 在 encode 关键路径花 **3.06 s**（512² short 臂；long 臂 0.79 s），且原语本身无效 → 全版重写，8 臂初步数据（/tmp/r19-inline-firstcut/）作废重测。
- **双派发处置**：本轮被派发到两个 ticket（`a2eda78e`、`784f919f`）。按 owner 判据留本线；784f919f 的回收机制（msync + 异步 purge，`cd5ddb2a`）经上述独立复测采纳，其门控差异（无档级 cap、force 不绕门）保留本线语义（cap 6889、force 绕门——round-18 测量协议要求强制臂确定性）。决定与理由已写 issue #222 comment；784f919f 为 fallback 记录，未跑 e2e。

## 1. 机制探针（非验收臂）：encode 窗口 vm_stat 4 Hz 采样

long@512²、双锁、fresh process，两臂同机连跑（off 先 on 后），采样文件页驻留（active+inactive+speculative × 16 KiB 页，相对起跑点）。CSV 在 /tmp/r19/probe/（每臂 ~670 样本），汇总 `summarize_probe.py`。

| 臂 | encode 窗口峰值 | t≈3 s 后稳态 | t=16 s |
|---|---|---|---|
| prefetch=0（legacy） | **+8.87 GB**（1.6 s 内灌入，free 同步 −8.9 GB） | ~+2.9 GB 驻留不降 | +3.02 GB |
| prefetch=1（小窗+purge） | +7.40 GB 瞬时（embed 0.78 GB + 首层 + 前臂遗留，purge 启动前） | **~+0.1~0.5 GB**（窗口驻留） | **+0.06 GB** |

- off 臂在这台 16 GB 机器上的驻留模型：并非静态持有 15.1 GB，而是 VM 以回收速率连续换手（free 触底后文件页驻留稳定在 ~3 GB）——1328² 的换页风险来自**到达速率 + 稳态驻留双重压力**；purge 把两者都压掉（到达限速到窗口、驻留 ~0）。
- on 臂稳态 ~0.1–0.5 GB ≈ 设计窗口（当前+下一层 ~0.8 GB）减边界页保守量（contained-pages 不碰与邻层共享的页）+ 采样噪声；**purge 顺带清掉了前臂 legacy 驻留**（同一批分片页），t=16 净增量 +58 MB。

## 2. A/A 位级（任务 3：A/A + 跨轮锚）

base `a206ed56` 与 round-18 pin `6c6407ed` 之间图像路径零提交 → round-17/18 冻结哈希继续作相等目标。**全部命中**：

| 对照 | 结果 |
|---|---|
| 512²（comp, seed 42, sc0.25, 40 步）×6 臂（canary B/A、aa1/aa2、tier B/A） | 全等 `dbede24ae85bb66f` ✅（= round-17 canary / round-18 apxinf-L1 冻结值） |
| aa1 vs aa2（同臂复跑，forced off ×2） | 互等 ✅ |
| 1024×576 tier B/A | 全等 `fb7234ffd4615eb7` ✅（= round-17/18 冻结值） |
| long@512² ABBA ×4 | 全等 `e157be6032a63cbf` ✅（= round-17 冻结值） |
| 1328² tier B/A | 互等 `21661e4048fc04ca` ✅（= round-17 同档 A/B 哈希前缀，跨轮锚亦命中） |
| gatecheck 降级臂 / window=2 臂 | 全等 `dbede24ae85bb66f` ✅（门降级与窗口配置均不动字节） |

注：A 臂含**默认路径**臂（档门+内存门 admit）与强制臂；默认臂的 timing 行记录门状态（512²-A：`avail=4217MiB swap_used=2507MiB`；1024×576-A：`avail=4338MiB swap_used=2507MiB`）——闸门实测 admit。

## 3. 配对 B→A（任务 3：三档 + long ABBA）

### long @512² ABBA（主收益保留验证；A=forced on、B=forced off，A B B A 序）

| 臂 | text_encode | embed | load_sum | compute_sum | Generated | peak | RSS(poll) | swapouts Δ | pageouts Δ |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 10.895 s | 0.659 | 0.756 | 9.456 | 173.07 s | 6.601 GB | 2.911 GB | +0 | +489 |
| B1 | 14.193 s | 0.485 | 4.455 | 9.240 | 175.37 s | 6.601 GB | 2.977 GB | +0 | +221 |
| B2 | 14.105 s | 0.473 | 4.437 | 9.182 | 175.24 s | 6.625 GB | 3.114 GB | +0 | +202 |
| A2 | 10.980 s | 0.629 | 0.762 | 9.567 | 172.32 s | 6.601 GB | 2.858 GB | +0 | +129 |
| **配对均值** | **14.149 → 10.938 s（−3.21 s，−22.7% of encode）** | | | | **175.31 → 172.69 s（−2.61 s，−1.49% e2e）** | Δ≤24 MB | | 全 +0 | |

- 对照 round-17（同档同 ABBA）：encode −3.10 s（−21.9%）、e2e −3.44 s（−2.0%）——**主收益完整保留并略优**（−3.21 s）；e2e −1.49% 与 −2.0% 同量级（噪声内）。issue 期望带 encode −4~5 s 未达：理想重叠上界 4.40 s 的 73%（round-17 为 70%），embed 0.63~0.66 s 与每层固定开销不可重叠为余项主体。
- A 臂 load_sum 4.44→0.76 s（−83%）；encode 内非仪表段（"other"）0.02 s——异步 purge 零关键路径成本（首版内联方案此处为 0.79–3.06 s，§0.1）。
- 四臂 PPM 全等命中冻结锚；peak Δ≤24 MB（远低于 200 MB 阈值）；swapouts 全 +0。

### 三档（composition-en，B=forced off → A=**默认路径**：档门+内存门默认 admit）

| 档 | text_encode B→A | Generated B→A | peak B→A | PPM | swapouts Δ B/A | pageouts Δ B/A |
|---|---|---|---|---|---|---|
| 512×512 | 5.814 → 5.493 s（−0.32 s） | 146.28 → 146.43 s | 5.830 → 5.830 GB | 同 `dbede24a…` ✅ | +0 / +0 | +176 / +85 |
| 1024×576 | 5.823 → 5.600 s（−0.22 s） | 334.99 → 334.80 s | 5.830 → 5.830 GB | 同 `fb7234ff…` ✅ | +0 / +0 | +160 / +123 |
| 1328×1328 | 5.806 → 5.622 s（−0.18 s） | 1247.96 → 1272.55 s（+24.59 s，热排序伪影——见下） | 5.830 → 5.830 GB | 同 `21661e40…` ✅ | **+0 / +0** | +217 / **+43** |

- 标准两档 encode −0.22~−0.32 s，与 round-17/18 同型（短 prompt 近盘 bound，收益本小利稳）；A 臂均默认路径 admit（门日志在案），PPM 全等、peak 字节级全等、页账干净。
- **1328² 换页修复（本轮第一目标）成立**：A 臂在**默认路径**（档门 6889 + 内存门双重 admit：`avail=5171MiB swap_used=2507MiB`）全程 swapouts **+0**、pageouts **+43**（比 B 臂 +217 更低，与小窗驻留一致）、swapusage 起止 2507→2499 MB；对照 round-17 同档 A 臂 +12.26M（受染窗口）与 owner 现场换页判定。B 臂（legacy）本窗亦干净（+0/+217，与 round-17 B +1,480 同型）。
- 1328²-A 的 Generated +24.59 s：归因为热排序伪影（tier 对 B→A 单序连跑，A 起步时机器已被 B 臂 21 min DiT 加热——A 首个计算步即 40.2 s vs B 39.1–39.7 s/步，29 个计算步累计 ≈ +25 s）。**该归因是单序推断、未经配对证实**（round-17 canary 的同型记录只证明 512² 存在过该伪影）；按 owner 评审限制，1328² e2e 收益不宣称，若该档成为目标用途需补 ABBA（§4.5）。encode（杠杆目标、进程首段）不受其影响：−0.18 s 为正。e2e 无偏锚为 512² ABBA（−1.49%）。

### gatecheck

| 臂 | 期望 | 实测 | PPM |
|---|---|---|---|
| `tier-comp-512x512-A-gate`（`APXINF_QWEN_IMAGE_PREFETCH_MIN_AVAIL_MB=999999`，默认路径） | 内存门关闭 → 降级：不预热、仍回收、打日志 | ✅ `qwen-image: text prefetch disabled by the memory gate (available 4.63 GB < 999999 MB ...); reading weights on demand, still purging consumed layers` + `enabled=0 window=1 purge=1`；encode 5.906 s（≈B 臂 5.814，legacy 速度） | 同 `dbede24a…` ✅ |
| `tier-comp-512x512-A-win2`（`APXINF_QWEN_IMAGE_PREFETCH_WINDOW=2`，forced on） | window=2 生效且位级不变 | `enabled=1 window=2 purge=1`；encode 5.659 s | 同 `dbede24a…` ✅ |

## 4. Falsifier 台账（预注册：encode 不缩 / A-A 不一致 / RSS +>200 MB / swap Δ>5000 → STOP）

- encode 窗口：long ABBA −3.21 s ✅ 收缩（配对 −22.7%）；三档 −0.18~−0.32 s ✅ 全正。
- A/A 位级：16/16 臂 PPM 命中各自冻结锚或互等（§2 全表）✅。
- peak：全部臂 5.830 GB（comp 三档）/ 6.601–6.625 GB（long）——A/B 字节级全等或 Δ≤24 MB ✅ 远低于 200 MB 阈值。
- swap：16/16 臂 swapouts Δ 全 **+0** ✅（含 1328²-A 默认路径）；pageouts Δ +43~+489，全部远低于 5,000/500,000 阈值；无臂触发污染重测。
- 过程事件（不构成数据污染，全部入账）：(a) 首版实现作废（§0.1）；(b) 双派发干扰——fallback 线 4 波启动被 kill（owner 根因：双 supervisor 重复接 ticket，已终停其一并裁定本线为真源）；本线 canary-A 臂窗口曾含对方 2.5 min 锁排队与末段活动，该臂页账 +127 仍远低于阈值，且其 encode/PPM 与后续干净臂一致；(c) 本线 runner 04:54 被误杀（owner 误判为对方进程），断点续跑无数据损失；(d) tier 对 B→A 单序热排序伪影（1328² Generated +24.6 s）按 round-17 同型记录入账，无偏锚为 ABBA。

## 判定

**ENABLE（KEEP，条件已解除）**：三个目标全部达成——

1. **1328² 换页修复**：默认路径 A 臂 swapouts +0 / pageouts +43、位级命中锚；档级门控 2304→6889 随 PR 放开，1328² 默认安全开启（该档宣称换页修复 + encode −0.18 s；e2e 收益不宣称——见 §4.5 限制记录）。
2. **long-zh 主收益保留**：ABBA encode −3.21 s（−22.7%）/ e2e −1.49%，bit-exact 四臂全等——达到并略超 round-17 水平（−3.10 s/−21.9%），低于 issue 期望带（encode −4~5 s）但 e2e −1.49% ≈ −2% 口径同量级；上界分析（§3）说明 embed+固定开销为不可重叠余项。
3. **标准档稳定受益**：512²/1024×576 encode −0.32/−0.22 s（与 round-17 同型正值）、三档 PPM 全等、peak 不胀、页账全净；内存门降级路径实测正确（不预热仍回收 + 日志），window 可配。

回滚：`APXINF_QWEN_IMAGE_TEXT_PREFETCH=0`（精确 legacy：无 worker 无回收）；`APXINF_QWEN_IMAGE_PREFETCH_PURGE=0` 单独关回收（=round-17 行为）；内存门在压力态自动降级。

## 4.5 Claims（已配对证实 vs 未配对推断；owner 评审限制记录 2026-11-08）

**已配对证实（paired/anchor-backed，可宣称）**：

- long@512²：**ABBA** encode 14.149→10.938 s（−3.21 s，−22.7%）、Generated −2.61 s（−1.49%）；四臂 PPM 全等命中冻结锚。
- 512²/1024×576：encode −0.32 s / −0.22 s（B→A 配对，encode 为进程首段、热态影响最小）；PPM 命中冻结锚；peak 字节级全等。
- 1328²：**换页修复**——默认路径 A 臂 swapouts +0、pageouts +43（B +0/+217）、swapusage 起止不升；**encode −0.18 s**；PPM 互等命中跨轮锚。1328² 档门控可随 PR 放开（6889）。
- 内存门降级正确（gatecheck：不预热、仍回收、日志在位、PPM 不变）；window=2 位级不变；16/16 臂 A/A 位级。

**未配对推断（unpaired inference，不宣称）**：

- **1328² 的 e2e（Generated）收益不宣称**。该档为 B→A 单序（非 ABBA）：A 臂 Generated +24.59 s（1247.96→1272.55），其"热排序伪影"归因（A 臂紧随 B 臂 21 min DiT 后起跑，首个计算步即 40.2 s vs B 39.1–39.7 s/步）是**基于单序推断**，未经配对证实——round-17 canary 的同型记录只说明该伪影在 512² 存在过，不构成 1328² 的配对证据。owner 评审限制（2026-11-08，不阻塞合并）：1328² 若将来成为目标用途，需补 ABBA 配对确认其 e2e 符号；在此之前该档只宣称换页修复 + encode −0.18 s。

## 5. 验证清单

- [x] 16/16 臂 receipt 在案（无受染臂；过程事件 §4 入账）+ 首版 8 臂隔离于 /tmp/r19-inline-firstcut/
- [x] 每臂 fresh process + 双 Metal 锁 + 同 recorder；A 档臂含默认路径（门状态日志：avail/swap_used）
- [x] A/A 位级：aa1==aa2、16/16 命中冻结锚或互等（512² `dbede24a…` ×10、1024×576 `fb7234ff…` ×2、1328² `21661e40…` ×2、long `e157be60…` ×4）
- [x] 单元测试 23 passed / 4 ignored（新增门控矩阵、window 解析、整页包含数学）
- [x] peak/RSS 全臂记录（MLX peak 行 + 1 Hz ps 轮询；swapusage 起止、swapouts/pageouts Δ 全臂）
- [x] 1328² 换页修复证据（A 默认路径 swapouts +0、pageouts +43、swapusage 不升）
- [x] 内存门降级与 window 配置 e2e 证据（gatecheck 两臂）
- [x] 机制探针（§1 vm_stat 4 Hz 驻留曲线）
- [x] 双派发处置闭合（issue 决定 comment、fallback 线停止、owner 根因裁定入账）
