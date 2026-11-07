# Round 17 — text-encoder 权重磁盘 I/O 预取重叠（bit-exact 类）

Issue: https://github.com/qhy991/EngineTailor/issues/217
ApxInf 侧分支：`agent/text-encoder-io-overlap-f6373d2c7c92`（qhy991/apxinf-metal，base origin/main = abb623c4，第 14 轮 PR #36 合并后 + upstream 后续合并）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`；硬件：Mac mini M4 16 GB；MLX 0.32.3；双 Metal 锁、单进程单臂、同 recorder（`APXINF_QWEN_IMAGE_TIMING=1`，第 14 轮装置扩展本轮逐层 load/compute 分解）。

## 杠杆（任务 2）

`metal_qwen_image::text::encode` 逐层 `TextEncoderFiles::layer()` 读盘（MLX mmap 惰性数组，`eval` 边界同步 page-in），与前一层的 GPU compute 完全串行。`encode()` 内起一个后台 worker（`weights::TextPrefetch`）：入口提交 layer 0/1 的分片字节段（headers 阶段已记录的绝对 payload 偏移、按文件合并相邻段），之后每次 load(i) 完成、compute(i) 开始前提交 layer i+2；worker 以 8 MiB 顺序 `read()` 预热 OS page cache，主线程随后 mmap+eval 命中缓存。**只动调度：字节、内核、求值顺序全部不变** → bit-exact。回滚：`APXINF_QWEN_IMAGE_TEXT_PREFETCH=0|false|off|no`。Drop 时 join，worker 不泄漏进后续阶段。

## 1. 量化串行段（任务 1：prefetch=0 @512²，40 步，sc0.25）

| 臂 | raw tokens | text_encode | embed | load_sum（36 层） | compute_sum | 理想重叠上界 Σmin(load_{i+1}, compute_i) |
|---|---|---|---|---|---|---|
| short（composition-en） | 69 | 5.861 s | 0.510 s | **4.448 s** | 0.879 s | 0.86 s |
| medium（long-zh[:1200]） | 931 | 9.239 s | 0.529 s | **4.508 s** | 4.195 s | 4.06 s |
| long（long-zh 全文） | 2,048 | 14.255 s | 0.530 s | **4.523 s** | 9.190 s | 4.40 s |

- 逐层 load 高度均匀：median 0.122–0.124 s × 36（max 0.175 s），**与 prompt 长度无关** —— 这就是第 14 轮标价的 ~5.8 s 串行段的主体（load 4.5 s + embed 0.53 s + 每 load 固定开销）。
- compute_sum 随 prompt 长度增长（0.88 → 4.19 → 9.19 s）；可重叠收益 ≈ min(compute 窗口, load) → long ~4.4 s、medium ~4.1 s、short ~0.9 s。
- 结论：**关键路径 I/O = 36 次逐层 page-in（4.45–4.52 s）+ embed（0.51–0.53 s）**；全部可预取（后续层权重在读当前层时即可入缓存）；三档分辨率下该段相同（encode 与分辨率无关）。

## 2. A/A 位级（任务 4）

| 对照 | short | medium | long |
|---|---|---|---|
| 同二进制 prefetch=0 两次（quantify vs aa） | `dbede24ae85bb66f` = `dbede24ae85bb66f` ✅ | `e0f27187135d0b75` = `e0f27187135d0b75` ✅ | `e157be6032a63cbf` = `e157be6032a63cbf` ✅ |
| canary A(on) vs B(off) @512² | `dbede24ae85bb66f` = `dbede24ae85bb66f` ✅ | — | — |
| ABBA long 四臂 | — | — | `e157be6032a63cbf` ×4 ✅ |

**注**：第 14 轮冻结哈希（706d9dd7/3afb6a63/cd726716）本轮不作为相等目标：round-14 之后 main 并入 upstream PR #152（fused DiT blocks，M4 `applegpu_g16g` 默认开，README 明示与 mflux 不逐位一致；已验证 6c0a1dab 是 516915fb 的祖先）。本轮位级证据改为同二进制 A/B 互等 + 同臂复跑互等（上表）。

## 3. 配对 AB/BA（任务 3）

### long @512²（机制门，A=prefetch on、B=off，A B B A 序）

| 臂 | text_encode | Generated | peak | swapouts Δ |
|---|---|---|---|---|
| A1 | 11.088 s | 172.65 s | 7.113 GB | +0 |
| B1 | 14.141 s | 175.72 s | 7.088 GB | +0 |
| B2 | 14.201 s | 176.21 s | 7.113 GB | +0 |
| A2 | 11.060 s | 172.40 s | 7.113 GB | +0 |
| **配对均值** | **14.171 → 11.074 s（−3.10 s，−21.9% of encode）** | **175.97 → 172.53 s（−3.44 s，−2.0% e2e）** | Δ ≤ 25 MB | 0 |

−3.10 s ≈ 理想重叠上界 4.40 s 的 70%（剩余为 embed 0.53 s 不可重叠 + worker 与主线程在 layer 0/1 的盘带宽竞争 + 每层固定开销）。

### 三档（composition-en，A/B 配对；512² 兼作短 prompt 近盘-bound falsifier）

| 档 | text_encode B→A | Generated B→A | peak B→A | PPM | swapouts Δ |
|---|---|---|---|---|---|
| 512×512 | 5.841 → 5.527 s（−0.31 s） | 147.16 → 145.67 s（−1.49 s） | 6.260 → 6.260 GB | 同 `dbede24a…` ✅ | +0 / +0 |
| 1024×576 | 5.873 → 5.371 s（−0.50 s） | 331.86 → 334.50 s | 6.260 → 6.260 GB | 同 `fb7234ff…` ✅ | B 干净重跑 +550,181 / A +0 |
| 1328×1328 | 5.989 → （STOP，见 §4） | 1271.79 → 1295.15（A 臂 bench 尾段窗口） | 6.260 → 6.260 GB | 同 `21661e40…` ✅ | B +1,480 / A +12,260,137（窗口含 bench 存活期） |

**环境污染与换页台账**（falsifier 判定的完整证据）：

- 19:38–20:54 合租 `qwen35_dlite.bench` 流水线在设备上运行（owner 20:54 停掉）。vm_stat 全系统计数：19:43→20:33（我臂运行之外）Swapouts 净增 **+5,047,582 页**；其后系统 swap 驻留一路升至 used 4.4 GB/5 GB。
- **1328²-A**（prefetch=1）的 receipt 窗口 = 20.3 min 排队（bench 存活）+ 21.6 min 运行（wall 2509.9 s vs Generated 1295.15 s）→ +12,260,137 页不能归因杠杆运行段。但 owner 现场观测到机器剧烈换页并中止了安静重跑（swap used 4.4 GB/5 GB），按 falsifier 判 **1328² 档 STOP**，不作重跑。
- **1024×576-B 干净重跑**（21:38，bench 已死）仍 +550,181 页、model-load 段卡顿 ~233 s（wall 565.1 vs Generated 331.86 s）——与首次受染运行同型（+36,940、~225 s 卡顿），证明该卡顿/换页型态在 bench 消失后仍由环境（post-bench swap churn）产生，且**打在 prefetch=0 基线臂上**。同期全部 5 个 prefetch=1 臂（canary/512²/1024×576/long ABBA）swapouts Δ=0。
- 机制事实：prefetch 与基线在 encode 窗口读入 page cache 的**总量同为 15.1 GB**（同一批 shard 页），差别只在到达速率（~8 s vs ~14 s）；encode 结束两臂缓存剖面相同。1328² 的换页归因（杠杆 vs 机器级 churn）在本轮环境证据下未能完全分离——owner 判定按保守口径执行：1328² 关、条件启用。
- 1328² 配对产出仍然有效：PPM A==B（`21661e40…`）、peak 全等（6.260 GB）、B 臂干净（+1,480）。

## 4. Falsifier 台账（预注册：encode 不缩 / A-A 不一致 / RSS +>200 MB / swap >0 → STOP）

- encode 窗口：long −3.10 s ✅ 收缩；512² −0.31 s、1024×576 −0.50 s ✅（短 prompt 近盘 bound，预期小）。
- A/A 位级：全部相等 ✅（见 §2；三档 A/B 配对 PPM 全等）。
- peak：Δ ≤ 25 MB（7.088–7.113 GB @long；6.260 GB 各档全等）✅ 远低于 200 MB 阈值。
- swap：512²/1024×576 全部 prefetch=1 臂 swapouts Δ=0 ✅；**1328²-A +12.26M（窗口含合租 bench 存活期 20.3 min）→ owner 现场判 1328² 档 STOP**（机器 swap used 4.4 GB/5 GB，安静重跑被中止）❌ 触发。
- canary 曾见 Generated +4.1 s 反向点（单臂未配对）：per-step 分解为热排序伪影（B 先跑 4.18 s/步、26–39 步漂至 4.49 s；A 紧跟热机 4.47 s/步起步），ABBA 配对后消除。
- 1024×576-B 两次运行均见 ~225–233 s model-load 卡顿 + 换页（+36,940 与 +550,181，第二次无 bench 存活）——环境 churn 型态，打在基线臂上；同一窗口的 prefetch=1 臂（1024×576-A）swapouts Δ=0。编码相位（text_encode 5.867/5.873 s）两次一致，配对数值不受卡顿段影响。

## 判定

**conditional ENABLE（KEEP，条件代码已进分支）**：

- **开**：默认门控 `image_tokens ≤ 2304`（512²=1,024、1024×576=2,304 启用；1024²=4,096 未测保守关闭）。证据：ABBA long@512² text_encode 14.171→11.074 s（**−3.10 s，−21.9% of encode**，≈理想重叠上界 4.40 s 的 70%）、Generated 175.97→172.53 s（**−3.44 s，−2.0% e2e**），ABBA 四臂 PPM 全等 `e157be6032a63cbf`；512²/1024×576 tier 配对 PPM 全等、peak 字节级全等、prefetch=1 臂 swapouts Δ=0。
- **关**：1328²（image_tokens 6,889）。按 owner 现场 falsifier 判定（§4）：该档 15.1 GB 缓存预热在 16 GB 机器上触发剧烈换页、收益被吃掉；作为已知限制记录。
- env 双向强制：`APXINF_QWEN_IMAGE_TEXT_PREFETCH=1|0`（测量与回滚），缺省走门控。
- 位级安全：调度-only 杠杆；A/A、ABBA、三档配对 PPM 全等；peak 不胀；单元测试 20 passed / 4 ignored（含门控测试）。

## 5. NEXT（设计改进建议，供下一轮单独验证）

1. **预取窗口收窄到"当前层 + 下一层"（~0.8 GB）**：当前实现累计驻留 15.1 GB（与基线同量但到达更快）；对已消费层追加 `madvise(MADV_DONTNEED)` 提示回收，可把稳态驻留压到 ~1.2 GB，显著降低 1328² 压力。
2. **按可用内存门控**：encode 起点读 `vm.swapusage`（如 free > 4 GB）或 host_statistics free+inactive 阈值，压力态自动回落到按需读盘（调度-only，仍 bit-exact）。
3. 1328² 在上述两改造下也许能安全受益；需在安静机窗单独开一轮验证（本轮换页型态的环境归因未能完全分离，见 §4）。

## 6. 验证清单

- [x] 18 臂 receipt 在案（含 2 臂受染隔离：`*-tainted/`）；canary/quantify/aa/abba/tiers 全阶段完成
- [x] 每臂 fresh process + 双 Metal 锁（阻塞 FIFO 模式，见 META notes）+ 同 recorder
- [x] A/A 位级（同臂复跑 ×3 + 全部 A/B 配对 PPM 互等）
- [x] 单元测试 20 passed / 4 ignored
- [x] peak/swap 全臂记录（vm_stat 前后 + qimage-timing memory 行）
- [x] 1328² 换页证据归档（受染 receipt + 系统计数序列 + owner 现场判定）

