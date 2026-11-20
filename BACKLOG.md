# EngineTailor measured backlog

## 2026-11-20 第 142 轮：68.5% 保持 opt-in——默认化被 gate 基础设施缺失阻塞

**owner 决策（#601）：不把 `CLEF_ANE_INT8=7168` 做成默认，保持 opt-in；默认仍是
5632/1248（56.0%）。** #599 的 case-level A/B 是真的（1024–2047 段
`inventory-064-zh`：中位 +9.72%，5/5 block 同向，符号 p=0.031，A/A 地板
3.61%），但默认化被三条 gate 缺口阻塞：

1. 注册 gate `qualify` / `gate.faithful` / `controls` / `bench.paired` =
   **NOT_RUN**（`protocol_contract.DATA_ROOT(m4)` 缺失且 deadline 已过）。
2. 幅度下界只到地板：最小 block +3.54% vs 地板 3.61%；均值 t95 下界 +3.48%。
3. 542 请求 / 2386 问的注册语义复核未跑。

**`DATA_ROOT` 不可重建**：campaign 目录与四个 pinned bootstrap 脚本在 repo、
git 历史、本机 checkouts、Spotlight 索引和 T7 备份/归档里都没有副本；即使重新
生成，也过不了 hash-pinned `BINDINGS`，而且硬编码 deadline
`2026-10-11T09:24:14Z` 已过、`remaining_seconds()` 仍会抛错。所以按 #601 的
选项 4 永久停在这里：**方向已验证（opt-in 可开），默认不动**；重开需要 owner
批准新的 protocol/campaign（或恢复数据根 + 修 deadline），不是本机/本轮能完成的。

**边界**：只覆盖 1024–2047 段的一个 case；0–511 测不出（0.18% < 3.02%）；
2048–4096 是 host limit；注册 8 例 KEEP/STOP 未交付（需 32 GiB）。
开关：`CLEF_ANE_INT8=5632` 默认、`=7168` opt-in、`=8352` opt-in（78.125%）、
`CLEF_ANE=off` GPU-only。

证据：`runs/round142-ane-share-default-20261120/RESULT.md`、#599、#601。

## 2026-11-20 第 141 轮：68.5% 在 1024–2047 段的判定性 A/B（中位 +9.72%，5/5）

**Clef-Flash 68.5% ANE share（`CLEF_ANE_INT8=7168`）在注册套件的 `inventory-064-zh`
（T=1873，1024–2047 段）上测出判定性增益：中位 +9.72%（5/5 block 正，符号
p=0.031），A/A 地板 3.61%，J1–J7 全过。** 这是该方向第一个「效应 > 底噪」的
case-level 读数；它与 #309 网格 1024–2047 段 +13.06%（8352）、#43 timeline
T=1873 natural −8.4%（7168）、未完成 4-block 的 `inventory-064` −12.86% 三条
独立先验一致。

**边界**：

- **不是方向 KEEP/STOP**：注册 8 例仍是唯一路径，`inventory-128-en`（T=3514）
  的 pre-pass wired 9.17–10.24 GiB + 峰值 7.02 GiB 越过 16 GiB（#343 §6.1）；
  这条没有改变。
- **量级只到 ≥3.5%**：最小 block +3.54% ≈ 地板 3.61%，均值 t95 下界 +3.48%；
  点估计 9.7%。要收紧量级需同一 case 加 block（5 → 10 block 约 40 min）或更安静窗口。
- 0–511 段仍测不出（效应 0.18% < 地板 3.02%），**不要重跑 short5 当判定路径**；
  2048–4096 仍 host limit。
- 默认仍是 5632/1248；本轮零源码、零判据改动，注册 gate 仍 `NOT_RUN`
  （m4 `DATA_ROOT` 缺失）。

**工具残留（只记录）**：driver 的 `per_stratum.gains` 用 B/A−1（B 快为负），与
顶层 `1−B/A` 符号相反；`claim_scope`/`metric_definition` 仍是 short5 文案。

证据：`runs/round141-ab68-long1873-20261120/{META,RESULT}.md`（预注册 `a43eaa4d`
先于任何设备运行）。

## 2026-11-18 第 125 轮：prefill M 开关关闭（#554）

**qwen35-4b-dlite / M4：M 开关（M≤15 a / M≥16 c4）不扩到 prefill。** timing 加权下
85.92% 的 prefill forward 在 M≥16、M=512 占 71.83%；selected c4 比 a 慢 **5.44%**
（fwd −7.76% / rev −3.23%），M=511/512 分别慢 6.22%/5.69%。c4 只在 M=77/84/88/132
快 9–10%，但即使只在这些 M 使用也只省 **0.147%**，远低于 3% 胜线。M=8 的 c4 +24.4%
由 `ms` 的 M≤15 边界挡住（`ms/a` 1.004）——decode 边界安全，prefill 侧负收益。
结论：在 serial-B1 生产形状不变的前提下方向关闭，不再重开；无候选、无 e2e。若未来
verify 形状变成 M≥16（B≥2 或新 target），需新的预注册 e2e；prefill 侧仍是负收益。证据
`runs/dlite-prefill-m512-20261118/RESULT.md`；收敛台账
`runs/round133-direction-closeout-20261119/RESULT.md`。

## 2026-11-17 第 95 轮：`gated_delta` 单价地板 —— 已 vendored 的 chunked 路径慢 4.7×，CLOSE（#461）

2026-11-17 — **MiniCPM-OCR-Jev / Apple M4 / GDN `gated_delta` 算子定价。
结论：可复用替代没有地板；现行 packed kernel 的紧凑循环价 2.567 ms/unit
（64.4 lane），A2 的 in-lane 3.91 ms/unit（98.2 lane）保留为上界。**

**为什么做**：第 92 轮把 `gated_delta` 列为“98.2 lane、自定义 chunked kernel、
没有已测地板”的未定价大项；第 94 轮关 C3 时仍把它空着。本轮用 `mlx_vlm 0.7.11`
**已 vendored** 的 `gated_delta_chunked`（非 Metal 后端的平行 scan）做 reuse-first
对照，无模型、无 ANE、无 gate。

**实测**（`runs/round95-gated-delta-price-20261117/`，两遍正反序交错，`device_runs: 2`）：

| arm | ms/unit | 相对 kernel |
|---|---:|---:|
| kernel（packed） | **2.567** | 1.00× |
| chunked C32（最快） | 12.061 | **4.70×** |
| chunked C16 / C64 / C128 | 15.60 / 15.72 / 35.73 | 6.1× / 6.1× / 13.9× |

数值等价：chunked 对 kernel 的 `y` rel-RMSE 1.2e-5–1.9e-5、`state` 1e-7–1e-6
（max|Δy| = 3.05e-5，fp16 ULP 级）；**慢是性能问题，不是数值问题**。

**R0**：紧凑 kernel 2.567 落在 A2 的 3.91±20% 带外（ENV-DRIFT）。诊断排除了
wrapper（完整 `gated_delta_update` 2.428，与裸 kernel 同价）与 mask
（masked generic kernel 4.641，1.8×，但 A2 的路径 `ssm_mask is None`）；
最可能是 A2 逐 stage `mx.eval` 串行归因 pass 的时钟/功耗条件，**未归因**。
账本继续用 3.91 作 in-lane 上界，不替换。

**含义**：`gated_delta` 的“98.2 lane 未定价”结清 —— **可复用替代是负的**；
紧凑循环下算子只要 64.4 lane。两者之差 33.7 lane（~1.9% e2e 投影）是口径差，
不是候选。自定义 kernel 若要继续，门槛是**先证明 <2.567 ms/unit**；本轮未实现、
未验证，不写候选。C3 不重开（已在 #455 按预登记关闭）。

**边界**：synthetic 张量（q/k 按 production `_normalize_qk` 归一化）；只测 row 655
的 T=1393 形状；未测 compiled chunked / 手写 chunked kernel；无 gate、无 e2e。
首跑因 raw normal q/k 使递推溢出 NaN 且 JSON 不健壮而失败（未产生数字），
修复为归一化 + 非有限值置 `null`，判据未改。

## 2026-11-17 第 93 轮：#114 27B BF16 on M4/16GB 判死（#449，PR #451 已合）

2026-11-17 — **qwen38-27b-m4-16gb-local-bf16-256k — EXCLUDED on this host, by
physical memory** (owner 已据此关闭 #114)。零设备判定：无 GPU、无 Metal lock、
未加载模型、未下载权重；唯一实测是一次只读的 internal SSD 顺序读带宽。

**判据**（预登记在测量之前，commit `5ef323f4`）：落盘流式下每 token 必须跨盘
**43.12 GB**（4k 档，已把 11.84 GiB 全给权重的最宽容读法），所以
`B >= 43.12 GB/s` 则写「可行」，否则写「不可行」。
**实测 `B = 2.00 GB/s`**（`F_NOCACHE` 三趟 1.999 / 2.011 / 2.000，
page-cache 对照 11–17 GB/s 证明打到了盘）→ **FAIL，差 21.6 倍**。分母未事后更换。

**硬数**：权重 51.75 GiB（18 分片 `55563006776` B，pinned revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`）对本机 GPU 实际可用
**11.84 GiB**（Metal `max_recommended_working_set_size = 12713115648` 实测，
**不是** `hw.memsize` 的 16 GiB —— 按 16 GiB 算缺口乐观了 4.16 GiB）。
**缺 39.91 GiB**；#114 写死的 262144 终点另加 16 GiB 全注意力 KV，需 67.75 GiB，
**缺 55.91 GiB**。落盘流式下界 **21.6 s/token**（4k）～ **36.4 s/token**（256K），
距 1 tok/s 慢 **21.6–36.4×**，距 10 tok/s 慢 216–364×。这是**下界不是估计**：
只假设数据必须从它所在的地方到达计算单元，完美流水线也超不过。
瓶颈在 generation 不在 prefill —— 262144 的 prefill 分块 32768 只需 8 趟权重
pass、343 GB、2.9 分钟，而 generation 每 token 都要重读全部权重**和** 16 GiB KV，
128 token 要 1.3 小时。swap 不是另一条路：同一块盘、16 KiB 随机页，比 2.0 GB/s
顺序读更慢，且要 36+ GiB 交换量（越过本仓 swap > 8 GB 红线 4.5 倍）。

**判决对两个未知量稳健**：48 个非 full-attention 层的循环状态维度未记录（UNKNOWN），
但与上下文无关且**只会让缺口更大**；配置是否含 expert router 未记录（UNKNOWN），
若为 MoE，1 tok/s 的盈亏平衡点是**激活比例 ≤ 4.67%**（约 1.30 B 激活参数），
即 1/20 稀疏也只是刚够到 1 tok/s，还需假设逐 token 路由从不打乱那 22.9% 的常驻份额。

**量化 — EXCLUDED by #114's own scope**（"BF16 checkpoint weights are mandatory;
quantization is excluded"），即便放开也救不了本机：27.78 B 参数在
**Q4（4.5 bpw）下是 14.55 GiB > 11.84 GiB，装不下**；只有 Q2_K（3.0 bpw，
9.70 GiB）能在 ≤32k 下装进去，而 **262144 终点与权重比特数无关** —— KV 那
16 GiB 量化压不掉。该 revision 无任何已转换版本，且量化本身要约 62 GiB 磁盘，
本机只剩 15 GiB。**量化是换成另一道题，不是对 #114 的回答。**

**什么条件下会变成可行**（reopen trigger，全部按 Metal 可用比例
11.84/16.00 = 74.0% 折算）：

| 条件 | 可用 | 够不够 |
|---|---:|---|
| 本机 16 GB，任何软件手段 | 11.84 GiB | **永远不够**，缺 39.91 GiB |
| 32 GB | 约 23.7 GiB | 不够 |
| 48 GB | 约 35.5 GiB | 不够 |
| **64 GB（M4 Pro mini 顶配）** | 约 **47.4 GiB** | **连 51.75 GiB 权重都装不下** |
| 64 GB + `iogpu.wired_limit_mb` 调至约 56 GiB | 约 56 GiB | 4k/32k BF16 可以；262144（需 67.75 GiB）**不行** |
| **96 GB** | 约 **71.0 GiB** | **≥ 67.75 → 262144 BF16 可行** |

**M4 代 Mac mini 最高 64 GB，默认配置连权重都装不下 —— 换一台 Mac mini
解决不了，要换产品线（96 GB 以上的 Mac Studio / MacBook Pro）。**
其余使之可行的路都在改题：换更小的模型（约 ≤ 5 B BF16，或 ≤ 20 B 的 Q4）、
放弃 BF16、或放弃 262144 终点（但短上下文 BF16 在本机**同样不可行**，缺 40.16 GiB）。

**附带作废的前提**：`targets/qwen38-27b-m4-16gb-local-bf16-256k/PREPARATION.md`
记录 2026-10-26 内部卷可用 **94.93 GiB**，2026-11-17 实测**只剩 15 GiB**
（460 GiB 已用 415 GiB，97%）。51.75 GiB 的 checkpoint 现在无法落地，
`START.md` 的「51.75 GiB checkpoint + 16 GiB KV + 6 GiB workspace + 20 GiB 底线」
≈ 94 GiB 预算**已不成立**。此项与判决独立 —— 磁盘够了上面的数也不变。
另：Metal `max_buffer_length = 8.88 GiB`，262144 的 16 GiB KV 不能是单个 buffer，
必须切分（不改变判决，但两个 target 的账本里没有这一条）。

两个 `qwen38-*` target 目录与其 `START.md` / `PREPARATION.md` **未改动**，
保留为准备记录。Evidence `runs/qwen38-27b-16gb-paper-verdict-20261116/`
（`META.md` 为预登记，`RESULT.md` 含完整账本与四个脚本全文）；PR #451；
判定评论见 #114。

## 2026-11-14 第 58 轮：三条 owner 裁定落地（#366）

三条均为纯工具/文档、零设备，实现 `enginetailor/tools/measure_guard.py`，测试
`tests/test_measure_guard.py` 46 → 54。逐条证据在 `docs/MEASUREMENT-FRICTION.md` §9。

- **缺口 ① `complete` 判据 — FIXED（owner 解封）**。`classify_out` 认
  `RESULT.md` = complete（`META.md` 单独存在仍为 `partial`），
  `--replace-complete` 逃生口保留。**影响面：`runs/` 356 个目录全部有
  `RESULT.md`（META-only 0），即 356 个从「可起跑」变为「被拒」**；这不是回归——
  旧行为正是把真实 run 改名、让 EXPERIENCE/PR 引用失效的那条缺口，迁移路径就是
  显式的 `--replace-complete`（只改名、不删证据）。
  计数命令：`find runs -maxdepth 2 -name RESULT.md | sed 's#/RESULT.md$##' | sort`。
- **缺口 ② 缓存方向 — FIXED（owner 解封）**。新增上限 `max_cache_gib`（warning，
  默认 8.0 GiB；任一扫描根或全部扫描根合计达到即告警）；默认扫描
  `~/Library/Caches/apxinf*`、`~/Library/Caches/r9_*`、
  `~/Library/Caches/com.apple.e5rt*`、`~/Library/Developer/CoreML`、
  `~/.cache/enginetailor`；提示语写明「缓存过大是磁盘告警的常见真因，先看缓存再看
  worktree」。真机默认 preflight **0.41 s** 报到 **22 个根 / 15.26 GiB / 1682
  文件**，其中 `r9_bw` 6.28 GiB、`~/.cache/enginetailor` 6.52 GiB；显式
  `--cache` 的下限检查与缺失即失败保持原样。
- **F4 worktree — 已落地为可执行流程**。preflight 警告直接给出下一条命令
  `bash scripts/prune-merged-worktrees.sh --older-than=2`；文档写明干净的已合并
  worktree 可删、脏的（有未归档 dev evidence）必须保留；脚本默认行为不变
  （仍 dry-run，不自动删）。真机 dry-run：`candidates=0 skipped=25`（本机
  29 worktree）。

## 2026-11-14 local 测量路径摩擦清单结账（第 56–57 轮，#357 / #361）

本条不是优化杠杆，是**测量路径本身**的账：11 条摩擦（F1–F11）各自的状态，加上第 57
轮新开的两处缺口。实现 `enginetailor/tools/measure_guard.py`（1239 行）、测试
`tests/test_measure_guard.py`（766 行 / 46 个用例），清单与逐条证据在
`docs/MEASUREMENT-FRICTION.md`。全程零设备、零 oracle/判据改动、零既有 run 证据改动，
**没有重写任何 driver**（#357 交付要求 4）——所以既有命令一字不改仍是旧行为，
要吃到修复得走 guard 的写法。

- **F1 / F2 / F6 / F7 / F9 — FIXED（护栏层，#358/#359 → #360 收敛）**。
  可计量的浪费按 #357 与既有 run 记录是 **F1 40 min + F6 30 min**（F2 是秒级失败但
  打断长跑，F7/F9 未计量）。拦截点各自可核验：F1 `check-arms` 把 `--baseline` 解析成
  40 位 commit，**在 A 臂开跑之前**退出；F2 `prepare_out` 把 partial/empty 整目录改名
  为 `<out>.attempt-<UTC>`、**只改名不删除**；F6 磁盘/缓存前置在 `prepare_out` 之前
  以退出 3 拦住；F7 `--criteria` 必填并哈希进 `<out>.guard/`；F9 `launch --dry-run`
  打印解析后的臂源（它是 F1 的假阴性入口——driver 的 `--dry-run` 在比较之前就 return，
  本机实测传短 SHA 的 dry-run 退出 0 且一行 TIMED 都不少）。
  **验证时测到一条更好的事实**：短 SHA 不是被拒绝而是被**展开**（`resolved_from_short:
  true`），这比报错更可用。
- **F3（driver 各自实现 Arm/lock/guard）/ F8（VOID 臂回执被 driver 删掉）— PARKED，
  范围外而非没做好**。两条都只能改 driver，而 #357 明确要求不重写 driver。
  F8 是审计项：目录看起来像没跑到某 block，事后要重推。**解除条件**是 owner 批准一次
  driver 重构轮；在那之前任何轮不得把 F8 当「已有护栏覆盖」。
- **F4（worktree 只增不删）— ELIGIBLE，且本机此刻正在告警**。清理脚本
  `scripts/prune-merged-worktrees.sh`（dry-run 默认）已有，本轮新增的是预检。
  2026-11-14 本机实测：**28 个 worktree**，preflight 报
  `28 worktrees on disk; git worktree add can hang when this grows`。
  历史代价 94 worktree / 10 GiB、一次卡 **1h20m**（#357）。
  这条是**唯一一条「已经能看见、但要人动手」**的：护栏只报，不替 owner 删。
- **F5（预注册轮与普通轮合并方式不同）— 文档已修（#352），本轮不重复**。
- **F10（worktree 里 `gh pr merge --delete-branch` 退出码骗人）— 文档记录，本轮不碰**；
  第 57 轮又撞到**第三种形态**（命令报失败而操作其实成功），见 `EXPERIENCE.md` 2026-11-14。
- **F11（上一轮实验留下的孤儿进程）— 第 57 轮新发现并 FIXED（warning，#362/#363）**。
  这是一类此前没有名字的摩擦：**七项检查（disk / swap / load / thermal / lock holders /
  cache / worktree）全绿、`lsof` 查不到持锁，但环境确实脏**；唯一的判别量是**进程存活
  时长**。owner 在 M1 Pro 上把「Clef 路径成功率 1/7」归因到一个存活 **58 小时**的实验
  等待循环，`kill` 后 **6/6**（median 1840–1854 ms）。代价**没有墙钟锚，所以不写分钟数**。
  修法：`preflight` 扫 `ps -Ao pid,ppid,etime,command`，对存活超过
  `--orphan-min-hours`（默认 6）**且命令行呈实验形状**的进程报 warning（PID / 时长 /
  命中形状 / **命中片段**），附「先 kill 再重测，别急着重启主机」。
  **按形状不按字面**：issue 写的是 `until grep`，mini 上那个是 `until [ -s … ]`、
  不含 `grep`（实测字面命中 1 个、形状命中 4 个）——F6「硬编码名单比没有检查更糟」的
  同一个坑。**只按年龄＝没有检查**：审计机 579 个进程里 479 个存活超 6 小时、
  其中 474 个是系统 daemon。**已知盲区**（活体阳性对照量出来的，不是推测）：循环写在
  脚本文件里且**脚本路径不带实验标记**时看不见；路径带标记的仍命中（走
  `experiment-tree` 不走 `wait-loop`）。三种形态都钉成了测试，含那条
  `KNOWN LIMIT: an unmarked script hides its loop` 的否定断言——**这样盲区是一条被记录
  的边界，而不是一个以后会被误以为已修的洞**。
- **新开缺口 ①：`complete` 判据与真实收据不符 — BLOCKED（owner 裁定）**。
  `classify_out` 的 `complete` 要求 `report.json` 是合法 JSON object（或 guard sidecar
  记 `completed` + exit 0），而本仓 2026-11-14 实测
  `find runs -name report.json | wc -l` = **0**，真实收据是 **356 份 `RESULT.md` +
  328 份 `META.md`**。所以那条「拒绝覆盖已完成 run」的保护路径**在当前仓库一次都不会
  触发**：每个真实 run 目录都走 `partial` → 改名让路（`runs/x` → `runs/x.attempt-<UTC>`）。
  证据没删，但**路径变了**，`EXPERIENCE.md` 与 PR 里引用的 `runs/<name>/RESULT.md`
  会失效。修法很小（让 `classify_out` 认 `RESULT.md`），但**会让此前能起跑的目录开始被拒**
  ——改不改、认哪些文件名，是 owner 的判断，护栏不能替他定。
- **新开缺口 ②：缓存阈值方向反了 — BLOCKED（owner 裁定）**。
  `--cache` 是**显式参数**（不传就是 `"caches": []`，这是默认关不是检测 bug），且
  `min_cache_gib` / `min_cache_packages` 两个阈值都是**下限**（查缓存够不够热）；
  而 #357 第 6 条摩擦说的是反方向——**缓存撑爆磁盘**，即仓库里根本**没有**「缓存过大」
  这项检查。第 56 轮本机实录：默认 preflight 报 `free disk 12.00 GiB < 15.00 GiB`
  却一个字没提旁边躺着的 **11.39 GiB**（30706 个文件），显式传
  `--cache ~/Library/Caches` 才看得到。要加「上限」方向得先定**哪些目录算可回收**，
  而第 54 轮删过一个在跑的 lane 的缓存——这个判断不是护栏能做的。
  **注意不要误读本机当前状态**：2026-11-14 磁盘已回到 **15.85 GiB**、preflight
  `ok: true`，那是空间被释放了，**不是这条缺口被修了**。

**核实（2026-11-14，本机现跑，不是从会话里抄）**：

```
find runs -name report.json | wc -l            → 0
find runs -maxdepth 2 -name RESULT.md | wc -l  → 356
find runs -maxdepth 2 -name META.md | wc -l    → 328
python3 -m unittest tests.test_measure_guard   → Ran 46 — OK
preflight: ok=true, failures=[], disk_free_gib=15.85, worktrees=28,
           orphan_processes={"scanned": 636, "suspects": []}
```

落盘 PR：#360 `50f4c872`（收敛 #358/#359 重复实现、消除 `docs/` 大小写撞车）、
#362 `a41232b5`（孤儿护栏 + F11 + 真机证据）、#363 `25c9a452`（已知盲区）、
#364 `9765e3c0`（`EXPERIENCE.md` 一行）。
**CI 的红灯与本条无关**——注解是 `The job was not started because recent account
payments have failed or your spending limit needs to be increased`，**job 根本没启动**
（所以 `--log-failed` 查不到日志），`main` 上每个提交同样，需账单侧处理。

## 2026-11-13 qwen35-4b-dlite DECODE 实测登记（decode-P0，#334）

- **dlite-decode-proposal-count（K ∈ {3,5,7}）— TESTED_STOP（① 预注册判据 FAIL）；
  按 A4 item 4 同时自动 PARK（实测天花板低于 A4 线）**。杠杆 =
  `enginetailor/models/qwen35_dlite/engine.py:299-345` 投机环的提案数。
  decode-P0 为 archive-only 探针（**未改一行 `enginetailor/`**），判据于 `e3af4589`
  以 `device_runs: 0` 预注册，**分支先于首次设备运行推送**，测后一条未改。
  **① FAIL：K=3 加权 +10.69%、K=5 +0.30%，阈值 −13.18%**（= A4 的 5% e2e ÷
  实测 decode 占比 37.94%）。配对 bootstrap（B=20000，按例联合重采样 rep 标签以
  保留「三臂同进程交错」的配对）：K=3 95% CI **[+10.08%, +12.30%]** —— 确实更慢；
  K=5 95% CI **[−0.80%, +2.23%]** —— **跨零，诚实说法是「与出厂 K=7 测不出差别」，
  不是「更慢」**。两臂连 CI 下界都够不到阈值。加权统计自身的 A/A 散布
  K=7 4.02% / K=5 3.25% / K=3 2.43%；逐格散布中位 6.30%、最大 8.69%。
  **「整体最优」≠「逐例最优」**：逐例最优 K 只有 **5/10** 是出厂的 7
  （K=3 赢 tool-en-route、tool-zh-search；K=5 赢 code-zh-fix、history-zh-plan、
  documents-2048）。出厂值赢在加权上，靠的是 agent-4096/8192 两个 w=0.150 且
  接受数最高（4.56/4.63）的例子。两件事分开记。
  **K=9 不可测**：`block_size=8` 写在 draft checkpoint config 里，
  `contract.py:37 BLOCK = 8` 以 `DRAFT_REVISION` 的 sha256 钉死。
  **结构性结论（比 ① 的 FAIL 更重要）：K 不是速度旋钮，是数值上不同的引擎。**
  K 改变 verify 的行数（K+1）→ 改变 GEMM 分块与归约顺序 → **改变平局的仲裁**。
  10 例中恰好 2 例跨 K 流不同，且**分歧跟轮数走、不跟上下文长度走** ——
  判别例是 agent-8192：上下文最长（8192）却逐 token 相同，因为它 126 token /
  27 轮就 EOS；分歧的恰是跑满 256 token 预算的 documents-2048（93–107 轮）与
  documents-8192（97–109 轮）。这两例占套件权重 0.200 但占**加权 decode 的 54.1%**
  （2.3877 s / 4.4157 s）——「跑满预算」同时是它们权重大和它们分歧的原因，
  所以这是结构性的、不是巧合。**documents-2048 是直接证据**：首次分歧 token #45
  由 bonus 行发布，该行 top1 = top2 = **21.625，间距精确为 0**（BF16 真平局）；
  **同 K 跑两遍逐 token 相同**（控制组通过 → 确由 K 引起，非引擎非确定性）。
  承 S0 ③ 的留话（agent-8192 top1/top2 间距 0.25 **小于** max|Δ| 0.3125–0.4375，
  「本轮没翻是漂移恰好没推过这两个坐标，不是余量」）—— 更长的生成上翻了，
  且是最硬的一种。**任何后续轮不得引用 ① 主张「K 可以自由改」**；改 K 要过注册 gate，
  archive-only 探针判不了。
- **dlite-decode-draft-body-quant（w8g64 / w4g32）— TESTED_STOP（②a FAIL）；
  且天花板本身在 A4 线下 → PARK**。②a 用**共享 bf16 轨迹**教师强制
  （两个 drafter 在同一组 anchor/pivot 上取提案，所以测到的分歧是量化的、
  不是两条流各自漂开的），已是 w4g32 的序列头不动。
  合规样本 5 例 × 25 轮 = 875 槽、`swapout_delta: 0`：
  **w8g64 pooled 0.9714（850/875）、w4g32 0.8731（764/875），阈值 0.98，均 FAIL**。
  **但样本分不开 w8g64 与 0.98**：朴素二项 95% CI **[0.960, 0.983]**，上界越过阈值，
  逐例散布（0.937–1.000）更宽。按预注册规则（点估计对阈值）判 FAIL，
  **不确定性照记不四舍五入** —— 因为它不影响决策，见下一条。
  **②（即使一致率 = 1.000）也够不到 A4**：躯干 969.93 MB = 每轮字节的 **9.95%**；
  w8g64 省 454.66 MB = 轮字节 4.66% = **e2e 1.77%**，w4g32 省 666.83 MB = 6.84%
  = **e2e 2.60%**。**杠杆不是没做好，是目标太小**；②b 因此从未可达。
  **修正 META §1/§3.2 的字节算术**：META 按 bits/16 直接折半写「w8 省 485.08 MB
  = 4.98%」；含 scales/biases 的实测比是 **0.53125**（每 64 个权重多 4 字节元数据），
  真实省 **454.66 MB = 4.66%**。
  失效**形状**比 pooled 数字有用：**w8g64 是全有全无**（125 轮里 114 轮完全干净，
  逐位一致率近乎平 0.992/0.984/0.976/0.984/0.984/0.944/0.936 —— 坏就整条提案一起歪）；
  **w4g32 是逐位衰减**（0.968 → 0.784，只有 86/125 轮干净）。
- **dlite-decode-acceptance — ELIGIBLE（#334 登记，当时未测；第 52 轮 #340 已算天花板 → 见下一条 PARK）**。
  这条单独立项，因为 decode 有两条轴而 decode-P0 只测了一条：
  **带宽下界约束的是 ms/轮，不是 ms/accepted-token（= ms/轮 ÷ tokens/轮）**。
  ①②测的全部杠杆都在**轮成本轴**上 —— ② 尤其是让 draft **更便宜**、从未让它**更准**，
  而「更便宜但提案更差」在两条轴上同时亏，这正是 ②a 测到的。
  **接受数轴的实测起点（本轮首次测得，P0 只留了聚合的 96/189、98/189）**：
  出厂 K=7 的 `a_r` 分布，1598 轮 / 49 个窗口汇总 —— a=0 **29.6%**、1 19.4%、
  2 17.6%、3 10.0%、4 7.4%、5 6.4%、6 3.9%、a=7 仅 **5.5%**。
  **近三成的轮一个草稿 token 都不接受，却照付 7 行 verify 换一个 bonus token**；
  套件加权 **3.464 accepted token/轮（满分 8）**，现值 34.678 ms/accepted-token。
  **需要多少**（轮成本不变时）：吃掉 decode 墙 5% 需 tokens/轮 3.646（+5.3%）、
  10% 需 3.849（+11.1%）、13.18%（A4 线）需 **3.990（+15.2%）**。
  候选杠杆（均未测）：更准的 drafter / 树状或多候选投机 / draft 重训。
  **立项前提**：任何这条轴的轮次都**不得**引用本轮 §5.2 的天花板当作否决理由。
- **dlite-decode-acceptance 天花板（第 52 轮，#340）— PARK（同 drafter、K=7、prefix 规则、
  无新算法下，天花板 = 现值；e2e 增益 0%）**。第 52 轮是**零设备**的归档分析：META
  `1706fec9`（`device_runs: 0`）先落盘，RESULT 只补逐位置表与边界；**未改一行
  `enginetailor/`、不跑 A/B、不占设备**。**结构结论**：`engine.py:313-335` 的接受规则
  就是最长匹配前缀；第一个 miss 之后的行，其输入 token 是错的 `d[acc]`，目标 argmax
  不是 target 的 greedy 续写，**任何接受规则都拿不到更多**——所以同一 drafter 的
  接受数天花板 = 实测接受数。**现值**（49 个 K=7 有效窗、10 例；5 个 rep 是同一确定性
  流，逐例 `a_hist` 完全一致 → 有效样本 **339 唯一轮**，1598 轮是重复、不是 5 倍独立
  证据）：套件加权 published **3.4638 token/轮**（accepted 口径 3.4669，差 0.0031 来自
  documents-8192 的 256 预算截断）；加权 a=0 **25.8%**、a=7 **7.0%**。
  **逐位置 top-1（到达该位置的条件命中率，pooled / case 加权）**：
  `0.705/0.742, 0.720/0.784, 0.645/0.666, 0.694/0.685, 0.675/0.597, 0.596/0.554,
  0.581/0.591` —— **平台 0.55–0.78，位置 6–7 明显下降，不是「首提案好、尾部崩」**；
  限制在 drafter 的逐位置精度，不在接受规则。晚位置分母小（位置 7 只有 31 轮 / 18 命中），
  逐例那几格只能读形状。
  **要过 A4 需要**：加权 **3.9896（+15.18%）**；dispatch 的 agent-4096 口径
  **5.4987（+20.70%）**、27 轮 → **22.37** 轮（123 token）。**天花板增益 0.00% < 5%
  → PARK**。
  **没测的**：首次 miss 之后的**边际**逐位置命中率 = 未知（需要 target 前向，本轮纪律
  禁止占设备）；它**不是** prefix 规则天花板的输入，不能改变本判定。要它的话：每例一次
  prefill 级前向（P0 的 agent-4096 prefill 单项 9.387 s），两把 Metal 锁、磁盘 >15 GiB
  （本机现在 12 GiB）。
  **明确不属本轮判据的更大天花板**（不得把 PARK 读成整条方向死了）：逐位置独立收割
  `1+Σc_i ≈ 5.62`（需要树/多候选 = 新算法；verify 增量成本未定价）；完美 drafter = 8
  token/轮（需要新模型）。两者都不在「无新算法」内。
  **Reopen**：一个 drafter，其 teacher-forced 逐位置曲线换算的加权接受数 ≥**3.9896**
  （或 agent-4096 ≥**5.4987**）；或一个**新算法**提案且自带每轮 verify 成本定价。
  Evidence: `runs/dlite-decode-accept-20261113/`（META `1706fec9` + RESULT）；来源
  `~/Agent4Kernel/EngineTailor-research-archive/dlite-decode-receipts-20261113/`
  （#334 仓外唯一副本，tar sha256 `f1761e109b9a…`）；派生收据 `devlocal/accept/ceiling.json`
  （出仓归档）。
- **dlite-decode 树/多候选投机（第 54 轮，归属 `#340` 的 reopen 条款；META `307edd9c`）— PARK（成本侧定价完成，
  盈亏平衡覆盖率在 `[0,1]^7` 内不存在；零设备）**。这是 `#340` reopen 条款里
  「**新算法**提案且自带每轮 verify 增量成本定价」那一支的**兑现**：定价做完了，结论是 STOP。
  **本轮无自己的 issue**；首版误把轮次序号当 issue 号写成 `#53`（该 issue 实为
  「Collect Qwen3-ASR MSL prototypes for apxinf migration」，与本轮无关），
  且「第 53 轮」与 `#345` 撞号，已更正为**第 54 轮 / 归属 `#340`**（PR #351；
  main 历史 `6b99792e` 保留原样不改写，`META.md` 作为预注册件亦不改）。
  第 54 轮**零设备**：META（`device_runs: 0`）先落盘再分析，**未改一行 `enginetailor/`**、
  不跑 A/B、不占设备、未碰注册 suite / 判据 / oracle。
  **成本侧（本轮新测得，`#340` 当时记为 unknown）**：verify 的逐行边际成本
  **m = 1.6391 ms/行，95% CI [1.5134, 1.7686]**，CI 不跨零、10/10 例同号。
  数据来自 `#334` K 扫描收据里一直带着的 `rows` 维度（rows ∈ {4,6,8} 各 1881/1760/1598 轮，
  同主机同模型同 tip）—— **不借 DSpark/MiniCPM5 的跨模型形状**。
  三臂从第 1 轮起站在不同流位置，故**不用朴素均值相减**，改把上下文长度作协变量回归
  （ctx 由 `ctx += a + 1` 精确重建，非估计），bootstrap 联合重采样 rep 标签保留配对（B=20000）。
  **线性性**：4→6 = **1.8400** [1.6474, 2.0506]，6→8 = **1.4201** [0.9691, 1.8394]，
  20/20 条每例分段斜率为正，两段之差 CI **[−1.0625, 0.1865] 跨零 → 线性在噪声内成立**。
  **判定**：A4 需 ms/accepted-token ≤ **30.2842**（−13.18%），现值 **34.8815**。
  对任一树形 `S`，把**加宽位置的 top-k 覆盖率置为 1.0**（任何覆盖率向量的上确界）得
  `R_max(S)`，与所需 `R*(S) = C(S)/30.2842` 比较 —— 于是
  「`R_max < R*` → 任何覆盖率下都不可能回本」**不需要任何测量**。
  三条预注册读法 × `4^7 = 16384` 形状，**能回本的形状 0 / 16384 / 三读法全 STOP**：
  A（中心 m、draft 跨分支免费）最近形状 `(2,1,2,1,1,1,1)` 短 0.1416 tok/轮；
  B（6→8 的 m = 1.4201、draft 免费，**最有利于树**）同形状短 **0.0186 tok/轮**；
  C（中心 m、draft 逐节点串行 `+N×0.793 ms`）`(2,1,1,1,1,1,1)` 短 0.3379 tok/轮。
  **盈亏平衡覆盖率不存在于 `[0,1]^7` —— 连覆盖率 = 1.0 都不够**，所以本轮
  **不向下一轮移交设备探针门槛**（没有「需要 0.9x 覆盖率」这种可测门槛）。
  **四项未知全部按对树最有利读，结论仍 STOP**：树的 select/回滚增量读作 0、
  树状 mask 增量读作 0、k>1 覆盖率读作 1.0、draft 跨分支免费（A/B）。
  **这条 STOP 不宽裕，引用时必须连薄度一起带**：盈亏平衡 **m = 1.3869 ms/行**
  （draft 免费读法；串行读法 0.5939）。实测六个口径里，池化 CI **整段**
  [1.5134, 1.7686] 在其之上，长上下文 `m@p90` CI [1.4198, 1.5775] 也整段在其之上；
  **唯一低于它的是 6→8 单段 CI 的下界 0.9691** —— 那是本轮最窄的一段（CI 宽 0.87），
  **该读法未被预注册，不用它改判，也不用它宽松化结论**。
  **没测的 / 读作最有利的**：k>1 的 top-k 覆盖率 = **未知**（本轮逐文件复核：dlite 线
  141 个 json / 2674 条 key path / 416 条 needle 命中**全部归账** —— `position_hit.<i>`
  是 `#340` 的逐位置 **top-1** `c_i`；`margin_at_divergence.top1/top2` 是 **target 自己**
  的两个最大 **logit 数值**，用于近平局仲裁，不是 draft 的 top-k token；
  `body_quant.hits` 是量化体与 bf16 草稿的 top-1 一致率。**全库无 k>1 覆盖率**）；
  树状 mask 对 target 前向的增量 = 未知；树的 select/回滚成本 = 未知；
  **逐位置草稿成本 = 未知且不可从本批收据取得** —— 归档 `k_suite.py` 写的是
  `propose(pivot, anchor)[:k]`，**截断**而非改变草稿步数，三臂 `draft_ms` 都是完整 7 位置，
  所以 draft 的近零边际（0.1032，CI [−0.0101, 0.2184] 跨零）是**探针假象，不是发现**。
  **`1+Σc_i ≈ 5.62` 在本轮只以「为什么不能用」的身份出现**：`c_i` 的分母是
  `position_hit.<i>.reached` = 贪心链到达位置 i 的轮数，语义是单链上的条件 top-1；
  树的分支收益要的是「target argmax ∈ draft top-k」。分母与事件都不同，
  **没有任何树能独立收割它**。后续轮**不得**把 5.62 当作树的收益上界引用。
  **Reopen（唯一的翻盘口径，按 §3.4）**：**rows > 8 处的真实边际成本**。本轮最优形状要
  **25 行**而实测只到 **8 行**，全部数字是**区间外线性外推**——这是比 `m` 的 CI 更大的
  不确定性。若 25 行处的真实 `m` < **1.3869**（例如 M 增大后 head 从 GEMV 进入 GEMM 规模、
  权重读进一步摊薄），读法 B 的判定会翻转。要它的话：固定 ctx，扫 rows ∈ {8,12,16,24,32}
  的 target 前向（一次设备探针，两把 Metal 锁）；注意 `contract.py:37` 的 `BLOCK = 8`
  由 sha256 钉死，**该探针只能测前向成本，不能据此改默认**。即使翻转，仍需实测 k>1
  覆盖率才能从「可能回本」走到「确实回本」。
  **非 Reopen**：树状 mask 的真实开销 —— 本轮读作 0，若非零只会让 STOP 更稳，
  它是「翻盘时必须一并付的账」，不是翻盘项。
  **边界**：本轮**不得**被引用去动轮成本轴的 PARK（`#334` §5.2 的 3.3–5.2% e2e），
  反之该天花板也**不**约束本轮——接受数轴与轮成本轴是两条轴。
  Evidence: `runs/dlite-decode-tree-pricing-20261113/`（META `307edd9c`，`device_runs: 0`
  先于分析落盘 + RESULT）；来源 `~/Agent4Kernel/EngineTailor-research-archive/`
  （`dlite-decode-receipts-20261113` + `dlite-decode-accept-20261113`，#334/#340 仓外副本）；
  派生脚本 `devlocal/tree-pricing/`（`.gitignore:101`，不进仓；11 个文件，含
  `gate.py` 三读法判定、`sensitivity.py` 盈亏平衡 `m` 反解、`fields2.py` 字段核验证据）。
- **dlite-decode 轮成本轴 — PARK（实测天花板 3.3–5.2% e2e，骑在 A4 的 5% 线上）**。
  ③ 首次测得出厂 **w4g32 tip** 的分段（META §3.3 记为「未知」：唯一可引的
  12.6–12.8 ms 来自 `dlite-verify-split`，归档于 2026-10-30T18:24Z，**早于**
  `dlite-head-quant` 的 10-31T00:01Z）：draft **17.365 ms/轮（14.5%）**、
  target verify **101.794 ms（84.7%）**、state select **0.965 ms（0.8%）**，
  轮 **120.124 ms**。字节下界（9.7480 GB/轮 @ 仓内实测锚 89–94 GB/s，
  **不用 M4 的 120 GB/s 标称峰**）= 103.70–109.53 ms/轮 → 字节可解释 **86.3–91.2%**,
  **带宽下界之上可回收 8.8–13.7% 轮墙 = 3.3–5.2% e2e**。
  **这是最宽松的读法**：字节只算权重、不含 KV，而 verify 随上下文每轮增 0.9–1.1 ms，
  真实下界更高、真实余量更小。可动的是**固定量不是比例**：残差
  **10.59–16.42 ms/轮**（verify 占 7.28–12.31 ms）—— **本轮没有 profile 这段残差是什么**。
  **未解释、记为未知**：draft 段在八个例上是 17.1–17.4 ms，在 agent-4096/8192 上是
  **20.6–21.0 ms**；draft 自身的工作量不随上下文变（它只在 8 的块上做注意力），
  所以这要么是跨轮边界的计时归属、要么是真的 —— 本轮不知道，也不猜。
  **Reopen（轮成本轴）**：(a) target verify 上的杠杆 —— 占轮字节 86.3%，但要改数值
  路径、过 542 例 qualify，**不是 P0 规模**；(b) 那 10.59–16.42 ms 残差被 profile
  出可去除的成分（需 Metal System Trace，本轮范围外）；(c) 带宽锚本身变化
  （换硬件 / MLX 分配策略变更）。
  **非 Reopen 条件**：接受数轴的任何进展 —— 它是**另一条轴**，不受本天花板约束，
  见上条 ELIGIBLE 登记。
  **口径更正（可迁移，与 decode 无关）**：dispatch 引用的四个锚量里有三个
  是从**同一个最讨喜的单例 agent-4096** 上读的 —— decode 占比 29.1%（实测加权
  **37.94%**）、4.6 token/轮（实测加权 **3.464**，4.6 是 agent-4096 的 4.56）、
  140.3 ms/轮（实测套件中位 **120.12**）。agent-4096 是权重最大（0.150）**且接受最快**
  的例子，从它身上读的任何量都会美化 decode。**单例读数不是 headroom 引用。**
  Evidence: `runs/dlite-decode-p0-20261113/`（META `e3af4589` + RESULT `402211f0`）；
  上游 `runs/dlite-prefill-p0-20261112/`、`runs/dlite-ane-share-p1-20261113/`、
  `runs/dlite-prefill-step-20261113/`（三者本轮一字未动）。
  **预注册顺序的证据活在未删的分支上**：`origin/task/dlite-decode-p0-20261113`
  —— META（`e3af4589`，`device_runs: 0`）与 RESULT（`402211f0`）是两个独立提交，
  且 META 在首次设备运行**之前**已推送；这是承 #327 squash merge 压平时间顺序的教训。
  **本轮自查出并入档的工具缺陷（4 条，判定均不受影响）**：
  (1) **META §3.1 的 `min(a_r,K)` 导出捷径只对第 0 轮精确** —— **测前**读
  `engine.py:299-345` 发现（记在 `devlocal/k_probe.py`），从第 1 轮起各臂站在不同的
  流位置，K′<7 臂的后续轮根本不在 K=7 的记录里。实测误差（导出 vs 真臂）：
  K=5 中位 0.69% / 最大 2.09%，K=3 中位 3.19% / 最大 13.27%。
  META 把「对不上就整轮作废」写成 VOID 触发条件，**但该 VOID 的前提（捷径精确）
  是假的，假前提不能作废直接实测的真臂** —— 而真臂也是 META 自己要求的。阈值未动。
  (2) `noise.py` 读了恒为 0 的 `rep` 字段（rep 只存在于 receipt 目录名），
  逐 rep 加权统计因此塌成一个点；`noise2.py` 从路径解析。**`judge_k.py` 从不读 `rep`，
  ① 的判定不受影响。**
  (3) `diverge.py` 只在发布的 bonus 行记 top1/top2 间距 —— 对 documents-2048 恰是
  分歧那一步（故 0.0 是直接证据），**对 documents-8192 不是**（其首次分歧落在被接受的
  草稿 token 上，记下的 6.875 属于同轮另一个 token #167）。该例的分歧通道
  （草稿流因 rollback 历史不同而改变）**本轮未测，记为未知**。
  (4) ②a 首跑样本不满足 META 自己的「≥5 例 × ≥25 轮」—— `code-zh-fix`/`tool-en-route`
  在 5–6 轮就 EOS（不是选少了，是这两例生成不出 25 轮），78 轮 / 546 槽：
  w8g64 0.9414、w4g32 0.7949。**按原阈值在能跑满 25 轮的五例上重跑**，阈值未动。
  该首跑的 w4g32 臂另有 `swapout_delta: 47224`（探针建新 qmap 时旧 qmap 未释放，
  两份量化副本同时驻留）—— 一致率不是计时量故数值保留，**但若从该臂取过任何时间数，
  按 VOID 规则整窗就该作废**；已修（建新档前 `draft.lin = orig_lin; qmap = None;
  mx.clear_cache()`），合规重跑两臂均 `swapout_delta: 0`。
  **测量卫生**：150 个计划窗口中 148 有效、**2 个 VOID**，两个都在最重的
  documents-8192 上、落在**不同 rep 的不同臂**（rep3 K=7 swapout +508；
  rep4 K=3 swapout +3156）—— 无系统性偏向任何一臂，均在 `dropped[]` 未并回 `rows[]`；
  148 个有效窗 swapout 全 0，峰 9.80–10.80 GB。**K=7 的等价性是证明的不是假设的**
  （`devlocal/identity.py`：4 例上探针 K=7 与出厂 `engine.generate()` 逐 token 相同、
  轮数相同、`first_divergence: null`）。每次运行均持双 Metal 锁。
  **原始 receipt 已搬到仓外持久位置**（2026-11-13）：
  `~/Agent4Kernel/EngineTailor-research-archive/dlite-decode-receipts-20261113/`
  （同级有 `.tar.gz` 与 `.sha256`，sha256 `f1761e109b9a…`）。**80 个文件 / 1.5 MB**
  —— 74 份 JSON receipt（50 个扫描窗口文件，含 148 个有效计时窗与 2 个 VOID 窗的
  逐轮 draft/verify/select 分段、`a_hist`、swapout、峰值）+ 5 份日志 + 产生
  RESULT 里每一个数的探针与分析脚本。按 `.gitignore:101` 它们仍不进仓，
  **本轮不改该策略**。搬运方式：copy → 80 个文件逐字节 sha256 比对 → 通过后才算完
  （源仍在 worktree，未删）。`MANIFEST.md` 写明目录构成与**六条读数前提**：
  `dropped[]` 不得并回 `rows[]`；`rep` 字段恒为 0（rep 只在目录名里，用 `noise2.py`
  不用 `noise.py`）；`diverge.py` 的 margin 只对 documents-2048 构成证据；
  `body-quant/` 样本不合规、判定用 `body-quant-long/` 且该臂的时间数不可用；
  META §3.1 的 `min(a_r,K)` 捷径只对第 0 轮精确；**K 是数值上不同的引擎，
  复用这批数据不得主张「K 可以自由改」**。
  **外部影响已入档**：为本轮清磁盘时删掉了另一条 lane 正在使用的
  `~/Library/Caches/apxinf-latency-worker-lut6`（PID 22631，ane-weave / E10-m4-lut6），
  可再生的 Core ML bundle cache，但**事先没跑 `lsof`**。已在对方 receipts 目录写
  add-only 说明（`.../receipts/E10-m4-lut6/EXTERNAL-NOTE-20261113-cache-deletion.md`），
  记录删除、漏检、以及「对方无可测影响」的证据（其 ledger cache 是另一路径
  `/private/tmp/e10m4-cache/`，未被触碰；`load_ms` 跨删除事件处在自身区间低端）。
  此前在本会话内说过的「对方 p-t1024 可能该作废」**已撤回**。

## 2026-11-13 qwen35-4b-dlite PREFILL_STEP 实测登记（S0，#327）

- **dlite-prefill-step — TESTED_STOP（① 预注册判据 FAIL）；按 A4 item 4 同时
  自动 PARK（实测天花板为负）**。杠杆 =
  `enginetailor/models/qwen35_dlite/engine.py:44` 的 `PREFILL_STEP = 512`。
  S0 为 archive-only 探针（**未改一行 `enginetailor/`**），判据于 `e81d7410`
  以 `device_runs: 0` 预注册，测后一条未改。
  **① FAIL：受影响 4 例加权 ΔS = +0.000%，阈值 +8.35%**（= A4 的 5% e2e ÷
  受影响占比 59.87%）。不是收益不足 —— **四例的最优 step 全是出厂的 512**，
  每个候选值都严格更慢：1024 档 +1.31/+3.26/+1.87/+2.00%，2048 档
  +2.60/+4.72/+3.24%/VOID。内部 A/A 噪声底 0.34%（T=2048 时 step 2048 与
  4096 切出完全相同的块，同一配置跑两遍），趋势在噪声之上。
  **不被换页污染**：512↔1024 这一对 40 个窗 swapout 全 0、零 VOID、
  峰 ≤11.54 GB，1024 仍四例全慢。
  **④ 给出该方向的实测天花板，且为负**：同步点调用成本仅 13.8–18.5 µs/次
  （8K 上 16 次合计 0.22 ms = S 的 0.001%）；更关键的是 NOSYNC 臂 —— 在出厂
  step 上把**全部**同步点拿掉，加权 **−0.276%**，4 例中 3 例**更慢**
  （+1.16% / −1.16% / −0.19% / −0.09%）。任何 step 取值能拿到的都是这个负数
  的子集，故 ① 无路可过。**机制未知**，只排除了内存压力（nosync 的峰在四例
  上都更低）。
  **② 本机测不了（非「测了不好」）**：32K 在 **step=512（出厂值本身）** 就
  swapout +76128、峰 12.04 GB —— **低于 13.0 GB 的 guard 却仍换页**，基线
  不可测则本机无任何 step 能判 ②，且阶梯向下无路。峰值曲线单调
  12.04 → 13.14 → 15.24 → **19.39 GB**（主机 16 GiB）。timing 四例 30 个 VOID
  **全部落在 step ≥ 2048**，512/1024 零 VOID；8K 两例 4096 档峰达 15.44 GB。
  **③ 不位等**：1.6–5.1 BF16 ULP（doc2048 1.60–1.75、agent-8192 3.62–5.06），
  top-1/top-5 两例三档全同。**但 top-1 全同不等于安全** —— agent-8192 的
  top1/top2 间距仅 0.25，**小于**该例的 `max|Δ|` 0.3125–0.4375；本轮没翻是
  漂移恰好没推过这两个坐标，不是余量。
  **副产物（正向）**：出厂的 512 此前在预注册 §1.1 被记为「没有记录在案的
  调优理由」（`fe8627fe` 带入，源码无注释），**现在它有了**：四例实测最优。
  同仓 stock MLX lane 的 `PREFILL_STEP_SIZE = 2048`（`bench_stock.py:50`）
  **不可照搬到 dlite**。
  **Reopen**：(a) 更大内存的主机 —— 使 step ≥ 2048 与 32K 的 ② 首次可测
  （但 ① 在 1024 档的失败与内存无关，重开也要先过 ①）；(b)「去掉同步点反而
  更慢」的机制被解释（需 Metal System Trace，本轮范围外）—— 若机制表明该
  负号是本机/本版 MLX 特有，方向可复议；(c) MLX 调度/分配策略版本变化。
  **非 Reopen 条件**：ANE 相关的任何进展 —— 本杠杆与 ANE 无关，P1 的 ②′a
  STOP 不因本轮改变。
  Evidence: `runs/dlite-prefill-step-20261113/`（META `e81d7410` +
  RESULT `2fef7c08`）；上游 `runs/dlite-prefill-p0-20261112/`、
  `runs/dlite-ane-share-p1-20261113/`（两者本轮一字未动）。
  **预注册顺序的证据只存活在分支上**：#327 是 squash merge，三份 META 以
  `device_runs: 0` 先于测量落盘的时间顺序，在 main 的历史里已被压平成一个提交。
  未压平的 12 个提交在 `origin/task/dlite-prefill-p0-20261112`（`73ef9b7e`）——
  **删掉该分支 = 丢掉「判据先于测量」的可核验凭证**；RESULT 里的自述不能替代它。
  **原始 receipt 已搬到仓外持久位置**（2026-11-13）：
  `~/Agent4Kernel/EngineTailor-research-archive/dlite-prefill-receipts-20261113/`
  （同级有 `.tar.gz` 与 `.sha256`，sha256 `0d6ecae9d947…`）。内含 P0/P1/S0 全部
  **96 个文件 / 75 MB** —— 83 份 JSON receipt（≈880 KB，含 1296 个 P1 计时窗与全部
  30 个 VOID 窗的逐窗 swapout/峰值）+ 10 个 `acts.npz`（≈74 MB，P1 在层 0/15/31
  抓的真实激活，是复现 P1 计时的输入）+ 产生它们的探针源码。
  搬运方式：copy → 96 个文件逐字节 sha256 比对 → 通过后才删源；
  `MANIFEST.md` 写明了目录构成、三条读数前提（v1 探针的分解缺陷、`dropped[]` 不得
  并回 `rows[]`、`peak_gb` 不是内存压力的充分指标）与对应的仓内 RESULT。
  按 `.gitignore:24` 的既定策略它们仍不进仓，**本轮不改该策略**。
  **worktree 已于 2026-11-13 删除（归档校验通过之后），该归档是这批数据的
  唯一副本**；代码侧的对应物在分支 `origin/task/dlite-prefill-p0-20261112`
  （`73ef9b7e`）。
  **更正**：本条目初版把规模写成「58 个目录 / 80 KB」，两个数都错了 —— 80 KB 只量了
  S0 的目录却配上了涵盖 P0/P1/S0 的目录计数。实测 81 个目录 / 96 个文件 / 75 MB。
  过程如实记账：第一版探针分解错误（MLX 惰性，`synchronize()` 置于
  `forward()` 后无事可等，整块算力落入被标成 sync 的桶），按 P0 §B.11 同一
  纪律**重跑**，v1 数据一个未用、错 receipt 原样留盘（RESULT §A）。


## 2026-11-10 qwen-image21 round-30 KEEP 的 1024² 档覆盖登记（round 35，#282）

- **qwen-image21-text-kv-cache（B+）1024² 档 — 覆盖完成：parity/peak 成立、
  值门未达（TESTED，时间收益本档不可分辨；非缺陷、不回滚 512² KEEP）**。
  round-35（#282）在 returning-user 全命中会话 @1024×1024 上实测：
  **parity 位级**（ANE-admitted 五进程 W/A1/A2r2/B1/B2 两请求逐字节一致，
  max|Δp|=0——「命中 ≡ 重算」在 4096-token 档首证）；**peak −0.54 GiB**
  （A 5.70/B 6.24，两窗逐请求全等 ≡ round-30 per-request 锚）；**时间收益
  不可分辨**（long 命中配对 −3.89 s = −0.68% <1% 门，跨窗变号 ±20 s
  噪声带 > ~10 s 绝对节省；text 侧节省 9.3–10.0 s 相位归因真实）。机制
  结论：节省分辨率无关、噪声随档摊薄不足（±1.8% > 0.9%）→ 1024² 档
  时间价值 = 噪声内 wash；峰值价值成立。**首窗 B2/A2 被环境事件作废**
  （兄弟线 swap>8 GB、Δswapouts 12.4M/6.9M、步墙递增；A2 ANE 内存门
  翻转 disabled——配对对称性破坏），平静窗 round-2 复跑补齐 ABBA。
  **跨时代实测**：GPU 数值线 ≡ round-18 L1 1024² 锚（sha256 前缀
  `5b86812c46ab`——GPU 线零漂移 + `qwen_image_loop` ≡ CLI 前端 @1024²）；
  ANE-admitted 线 ≠ GPU 线首个 1024² e2e 证据（d86a79a3 让步的成像级
  验证）。过程：双派发（本线 1024²、兄弟线 1328² 分走候选第一名两半，
  `rm -rf /tmp/r35` 撞车→本线改 `/tmp/r35-1024`）、锚登记规格错误
  （pre-#57 锚混用，如实认领）、ANE=0 探针 dyld 夭折（round-25b 同款坑）。
  未覆盖：1328²（兄弟线在跑）、LRU 多条目 e2e、真·冷读。Evidence:
  runs/qwen-image21-round35-kv-1024-20261110、
  experiments/qwen-image21-round35-kv-1024-20261110。

## 2026-11-10 qwen-image21 round-30 B+ returning-user 形态复价登记（round 32，#265）

- **qwen-image21-text-kv-cache（B+）returning-user 形态 — TESTED_KEEP 复证
  + peak 收益首次会话级显现**。round-32（#265）测 round-31 未覆盖清单第
  1 条（会话首请求即命中）：缓存目录跨进程持久，老用户会话 4 请求全命
  中 @512²。**会话峰值 6.24→5.70 GiB（−0.54 GiB，四臂逐请求峰值各自
  全等，A 臂 running max 由首请求命中钉在 5.70 ≡ round-30 per-request
  锚）**；long 命中 −6.52%/−7.21% e2e（逐对 −7.25/−7.36、−7.83/−8.85
  s）；序列 −16.05 s（−3.87%）；parity 16/16 跨臂逐字节 + 4/4 锚；
  KV 读盘 0.36–0.66 s。状态确认：#75/#260/#263 已合入；**#76 合错
  base（驱动不在 main）**，本轮二进制 = main 27335c4c + 驱动
  cherry-pick 027665dc 重建，驱动落 main PR 随收档开出。如实入账：
  store 由上一会话付（long 1.222 s）；comp 命中收益随编译热度口径；
  真·冷读（页缓存全逐出）本机未复现。未覆盖：1328²/1024²、LRU 多条目
  e2e、真·冷读。Evidence:
  runs/qwen-image21-round32-first-hit-20261110、
  experiments/qwen-image21-round32-first-hit-20261110。

## 2026-11-10 qwen-image21 round-30 B+ 长驻形态复价登记（round 31，#261）

- **qwen-image21-text-kv-cache（B+）长驻 demo 形态 — TESTED_KEEP 复证**。
  round-31（#261）在 round-30（#259）KEEP 基础上把收益量化到端到端 demo
  路径（单进程一次 load + 5 请求脚本化序列；round-30 RESULT 列出的「未覆
  盖：长驻服务形态」缺口）：long 每命中 −5.24%/−7.57%（ABBA 四读数
  −4.85%~−7.72%），会话序列（3 命中）−2.28%；parity 20/20 跨臂逐字节 +
  2/2 跨形态锚；peak 6.24≡6.24 GiB；KV 读盘 0.36–0.44 s（页缓存余热）。
  驱动 = apxinf example `qwen_image_loop`（引擎零改动），
  `agent/qwen-image-demo-loop-2b0d281d180d` @ 0609c644（叠于 #75）。如实
  入账：comp 命中收益随编译热度口径变（暖窗 +0.87% 噪声内）；长驻序列峰
  值由首绘决定；首绘付 store 0.86–1.46 s。Evidence:
  runs/qwen-image21-round31-demo-loop-20261110、
  experiments/qwen-image21-round31-demo-loop-20261110。
## 2026-11-10 qwen-image21 B+ 实测登记（round 30，owner 准入裁定前不算翻状态）

- **qwen-image21-text-kv-cache（B+）— TESTED_KEEP（实测 KEEP，待 owner 准入
  裁定）**。round-23（#239）登记后从未测量的方向，round-30（#259）实测：
  ABBA pair a −6.35% / pair b −8.21% e2e 每命中 @512² long（control 簇
  spread 1.7%）；parity 6/6 位级（max|Δp|=0）；peak 6.24→5.70 GiB；KV load
  0.58–0.63 s；回滚臂 ≡ 未改二进制 ≡ cold 簇；round-2 pair b 复现 −7.52%。
  实现 apxinf `agent/text-kv-cache-902acd870cf5` @ eef5e4ad（默认开、
  `APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0` 回滚）。如实入账：首绘付 ~1.6 s
  store；命中场景 = 重掷/复跑/截断尾编辑（同 round-22 B）；F_NOCACHE 探针
  reject 回退。口径申报：「swap 干净」字面条文在本机 churn 下不可达，留
  owner 裁定是否需平静机窗复测。Evidence:
  runs/qwen-image21-round30-text-kv-cache-20261110、
  experiments/qwen-image21-round30-text-kv-cache-20261110。

## 2026-11-08 qwen-image21 M4 优化线收尾登记（round 20 提议，owner 确认前不算翻状态）

Wrap-up: runs/qwen-image21-final-summary-20261108/SUMMARY.md（#225）。
Attribution baseline: round-18 frozen baseline_pin；全部 δ 相对 L1。

- **qwen-image21-attention-kernel-route — TESTED_STOP**。stock SDPA 有效
  3.144/3.248 TFLOP/s = 实测可达 BF16 GEMM 峰 87.1%/90.0%；完美同数学内核上界
  0.47%/0.74% e2e（softmax 免费假设）< 配对重复性 1.6–2.7 pp 达 3–5×。
  Reopen：GPU counters 发现非 softmax/matmul 缺口、MLX 升级（steel/NAX g17+）、
  shape/精度变更、协议分辨率 <0.4%（round-8 §15）。Evidence:
  runs/qwen-image21-round8-sdpa-m4-20261106。
- **qwen-image21-vae-decode — TESTED_STOP**。占比 1.77%（1024²）/1.3%（1328²）；
  untiled 命中 memory（peak 5.99→16.44 GB + swap +227 MB）与 bit-exact 双
  falsifier。Reopen：更大档 VAE >5% 且不增 peak 的实现（round-11 §10）。
  Evidence: runs/qwen-image21-round11-highres-path-baseline-20261106。
- **qwen-image21-step-cache-r-gt-0.25 — TESTED_STOP（质量）**。r=0.5 上界
  −47~−48% 但 A007 五维 0/4；从不作默认。Reopen：owner 新质量口径或新档位
  预注册矩阵（round-10 §10）。Evidence:
  runs/qwen-image21-round10-step-cache-teacache-20261106。
- **qwen-image21-text-encoder-quantization — PARKED（未试，判不值得）**。
  bf16+causal SDPA 微基准上界 ~0.16 s/请求（15.7→11.2 ms/layer ×36）≪ ±1%
  配对噪声带，且改数值需 reviewed-tolerance 质量门。Reopen：协议分辨率
  提升或 owner 点单并先裁定质量口径。Evidence:
  runs/qwen-image21-round14-apxinf-longprompt-attn-20261107 §1。
- **qwen-image21-text-cache-q4-mpp — PARKED（可选低优先，owner 点单才开）**。
  微基准 ~1.09× ≈ ~0.8 s 一次性；bit-exact 类但需 padded-M 复核；同源
  padded-M 问题已由 round-16 ragged-M 解决大半。Evidence:
  runs/qwen-image21-round14-apxinf-longprompt-attn-20261107、
  round15 §5.4、round16。
- **qwen-image21-1328-prefetch-e2e-abba — PARKED（可选低优先）**。1328²
  prefetch e2e 目前只有热排序伪影单序值 [未配对]；encode 收益为证、1328²
  换页已修复（r19 默认路径 swapouts +0）。一次安静机窗 ABBA（~1.5 h/对）
  可闭合。Evidence: runs/qwen-image21-round19-prefetch-small-window-20261108 §3。
- **qwen-image21-tiers-gt-1328 — BLOCKED（无需求）**。prefetch 档级门控
  >6889 image tokens 仍关；1664² 等未测。Reopen：出现实际需求，先解冻门控
  再测。Evidence: runs/qwen-image21-round19-prefetch-small-window-20261108。
- **qwen-image21-hires-longprompt-direction — NOT-WORTH（方向收敛，round-15
  预注册判定）**。方向内候选全部终局处置，1328² 首测无新触发条件。
  Evidence: runs/qwen-image21-round15-hires-3tier-validate-20261107 §5。
## 2026-11-03 — GPU/ANE wavefront: which models this strategy can reach

Written after seven probes on two models, so the next candidate is screened
arithmetically instead of by another seven-probe campaign. Both anchors are
measurements, not estimates.

| anchor | layers | hidden/inter | precision | wired, measured | outcome |
|---|---|---|---|---|---|
| **Jev text, M1 Pro** | 24 | 2048/6144 | fp16 | pages ~1 GB/block on 16 GB | **MERGED, +12.43%** |
| **MiniCPM5-2B, M4** | 42 | 2048/6144 | fp16 | **4.9 GB wired** (probe-3) | blocked → int8 → int8 program broken (probe-7) |

The two have **identical MLP shape**. The only structural difference is how
many programs must stay resident, which is why layer count — not model size,
not parameter count — is the screen. probe-3/probe-4 fitted

```
wired_per_program ≈ 0.994 × weight_MB + 44.7 MB
```

across both precisions, and it reproduces probe-3's independently measured
4.9 GB for MiniCPM5 at 4.91 GiB. The +44.7 MB floor is the load-bearing term:
**42 programs wire 1.83 GiB even at zero weight bytes**, so compression has a
hard floor and "just quantize it" is not a general escape.

Four gates a candidate must pass, in this order, each one a thing that actually
killed or nearly killed one of the two anchors:

1. **Residency.** fp16 wired must leave the engine's own peak room on the host.
   Jev's 24 programs were already marginal at ~1 GB of paging per block on 16 GB.
2. **Overlap.** The ANE lane only pays if GPU attention runs concurrently —
   needs `mx.async_eval`, never a blocking `predict` (probe-1's false NO-GO).
   probe-6 then measured the ceiling: once overlapped, ANE-side savings land in
   a lane that was already idle, so the whole program-rotation cost is worth
   **~1.2 points end to end**, not the 6.8% it looks like in isolation.
3. **Bit-exactness of the split.** K-chunked prefill is exact only with k/v
   inputs padded past MLX's split-K GEMM dispatch threshold (probe-2). Without
   the pin, layer-0 KV drifts one BF16 ULP and amplifies monotonically.
4. **Semantics of the real ANE program, free-running to text.** The gate that
   cannot be skipped. probe-7: an MLX quantize-dequantize simulation said zero
   factual errors; the real int8 ANE program returned non-language on both long
   cells. **A simulated numerics result is not evidence about an ANE program.**

Screened with the fitted formula (fp16 / int8 wired for all layers):

| model | L | hid/inter | fp16 | int8 | verdict |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 1024/3072 | **1.74 GiB** | 1.48 | **best fp16 candidate** — fits at fp16, so the *quantization* branch of gate 4 never arises; gate 4 itself still does |
| Qwen3.5-0.8B (d3-lite) | 28 | 1024/3072 | **1.74 GiB** | 1.48 | same, but its workload is 255-code FP32 readout, not long prefill |
| Qwen3-ASR-1.7B | 28 | 2048/6144 | 3.27 GiB | 2.25 | marginal fp16 on 16 GB; needs gate 1 measured first |
| Clef-Flash9B | 48 | 4096/12288 | 16.17 GiB | 9.13 | **out** — exceeds physical RAM at both precisions |

**The recommendation is Qwen3-0.6B, and the reason is structural rather than
hopeful: at 1.74 GiB fp16 it never needs quantization, so the *specific* failure
that killed MiniCPM5 — a quantized ANE program whose free-running output is
non-language — cannot occur.** That is narrower than "gate 4 never arises".
Gate 4 is semantics of the real ANE program free-running to text, and it applies
to an fp16 program too: probe-2 measured a one-BF16-ULP layer-0 KV drift that
amplifies monotonically unless the split-K pin holds, which is a gate-4 failure
mode with no quantization anywhere in it. What Qwen3-0.6B's footprint buys is
exemption from one branch of gate 4, not from the gate. **Gate 4 is still
mandatory and still cannot be simulated.** Both Qwen3 ctx cells are already OPEN
(`qwen3-06b-m4-bf16-realqa-v1`, `m4-bf16-p512-o128`) with registered targets,
gates and benches, so gates 1-3 are measurable without new apparatus.

Two conditions on that recommendation, both unmeasured and stated as such.
Qwen3-0.6B's MLP is 1/4 the FLOPs of the two anchors, so the ANE lane may not
be long enough to hide GPU attention behind — gate 2 could fail for the
opposite reason to probe-1. And its registered workloads are p512/ctx2048,
below the T>1024 band where a length-gated lever engages at all; the ctx cells
reach 32768 and that is where to look. Neither is a reason not to probe; both
are reasons to measure the overlap window before building 28 programs.

**Not claimed:** that the formula extrapolates past 2048/6144, the widest shape
measured. Clef-Flash9B's 16.17 GiB is far enough past the host to decide
without that precision, but a borderline candidate needs its own measurement.
## 2026-10-09 local Metal restart — current campaign

2026-10-09T08:12Z — **qwen-extreme-final-source-qualification — ELIGIBLE**.
The last source task is archived0011a94b with runtime unchanged at84ab19d7.
Its exact oversized NPZ remains local and externally hash-bound through the
supported retention contract. All prerequisites are terminal; the sole remaining
dispatch slot belongs to read-only exact-tip qualification. No further source
trial may consume it. Full worker/independent qualification and public delivery
remain required within the original12:43:22Z hard end.

2026-10-09T08:12Z — **qwen-extreme-projection-lowering — TESTED_STOP**.
One TM8/BM4 screen is exact over32 real states but fails candidate/compiler
aggregate1.005567067774 and nine state guards against each reference. No production
install, whole-request candidate filter or HTTP gain draw. Independent gain
verification correctly refuses the missing worker receipt before any model draw;
machine direction is tested_fail. Archive0011a94b and manager
preparation/HEAD-NOMINATION-TERMINAL-AUDIT.json preserve every sample and both raw
tensor copies. No physical cause, roofline, general ANTI or unchanged retry.
Reopen only for a source-distinct mapping/changed backend condition with fresh
complete-consumer evidence and the unchanged full acceptance protocol.

2026-10-09T08:00Z — **qwen-extreme-projection-lowering — RUNNING**.
The original pinned Codex configuration reached the ready prompt at07:39Z;
supported same-slug recovery event153 launched one tracked worker at07:41:11Z.
The failed attempt/event152 remains preserved and counted. TASK/contract are
identical and handoff08:54:40Z still binds. Native baseline metadata and canonical
16-answer metadata now exist; no HTTP acceptance arm is present and the trial
has not been adjudicated. Exactly one dispatch slot remains, reserved for final
source qualification. Evidence: campaign preparation/HEAD-LAUNCH-RECOVERY-PREFLIGHT.json,
HEAD-NOMINATION-LAUNCH-RECEIPT.json and HEAD-NOMINATION-CANONICAL-RECEIPT.json.

2026-10-09T07:37Z — **qwen-extreme-projection-lowering — BLOCKED**.
Event152 records pre-model launcher failure; no Goal, model draw or source change.
Pinned Codex startup reproduces workspace-routing account/read timeout, including
supported proxy options. Head mechanism remains untested. The controller retained
exact launch files/state/event and released only the own idle session. Reopen on
verified startup recovery and feasible unchanged08:54:40Z handoff; same-slug
supported retry consumes one of two remaining dispatch slots, leaving the final
qualification slot reserved. No counter reset, new clock or fabricated archive.
Evidence: campaign preparation/HEAD-LAUNCH-RECOVERY-STATUS.json.

2026-10-09T07:25Z — **qwen-extreme-projection-lowering — ELIGIBLE** for
OPEN realQA-v1/path_bringup/floor1.8. Preparation STOP is archived3067d6ff;
three-STOP replan acknowledged. Actual84ab source/upstream/recipe bindings and
lock availability pass; strict v2 task selects one TM8/BM4 complete-head mapping,
distinct from the rejected one-row prototype. Fresh32-state complete native,
same-expression compiler and candidate consumers must nominate before source
installation; complete-request and all three full40 gates remain unchanged.
Measured3.6070215ms head envelope is not removable GPU time; lower bound0.
Handoff08:54:40Z, independent/archive09:29:40Z, source cutoff10:43:22Z and final
qualification slot reserved. No CPU tests, large searches or compilation during
timed model runs. Evidence: campaign preparation/HEAD-NOMINATION-FINAL-PREFLIGHT.json,
HEAD-NOMINATION-DISPATCH-WINDOW.json and REPLAN-AFTER-PREPARATION.md.

2026-10-09T07:23Z — **qwen-extreme-constant-preparation — TESTED_STOP**.
Archive3067d6ff; complete native ratio1.016307707 and four cases fail1.03.
No HTTP gain draw or runtime admission. Observer bias and CPU-test interference
remain limitations; no unchanged retry. Reopen requires a source-distinct
mechanism with fresh net complete-request evidence. See campaign
preparation/DECODE-PREPARATION-TERMINAL-AUDIT.json and REPLAN-AFTER-PREPARATION.md.

2026-10-09T06:45Z — **qwen-extreme-constant-preparation — ELIGIBLE** for
OPEN realQA-v1/path_bringup/floor1.1, with measurement before any source edit.
Prefix archiveb813d935 leaves accepted84ab and its M1 body unchanged. The selected
router builds28 index arrays and56 position-row slices per uniform M1 call;
historical complete lazy construction0.6028125ms is an inclusive, order-confounded
envelope, not this preparation share. Fresh full baseline and bounded actual
preparation attribution are mandatory; absent usable headroom means STOP without
coding. One exact-key position-only form, fixed complete native filter, one frozen
candidate and unchanged three full40 draws. Handoff08:14:54Z, independent/archive
08:49:54Z; source cutoff10:43:22Z, hard end12:43:22Z and final slot unchanged.
Evidence: campaign preparation/DECODE-PREPARATION-FINAL-PREFLIGHT.json and
DECODE-PREPARATION-DISPATCH-WINDOW.json. No inherited cache or full-step gain.

2026-10-09T06:45Z — **qwen-extreme-prefill-compilation — TESTED_STOP**.
Archiveb813d935; fixed native ratio1.001364946, school-en1.055019034 and
voldemort-en1.045837619 exceed1.03. No HTTP draw or runtime admission; supervisor
rejects missing worker receipt before independent draw. All256 plain outputs,
273 state observations and15,561 raw difference arrays audited. A changed
source/workload mechanism addressing these regressions is required to reopen;
no unchanged retry or general graph ceiling. See PREFIX-BLOCK-TERMINAL-AUDIT.json.

2026-10-09T06:15Z — **qwen-extreme-prefill-compilation — ELIGIBLE**.
KV archive427873fa leaves accepted84ab/native256 unchanged. Exact source/API/recipe
bindings rechecked; strict v2 contract PASS. One fresh-prefix block compiler,
new baseline before edits; preserve M1 and async ownership. Handoff07:44:57Z,
independent/archive08:19:57Z, original cutoff10:43:22Z. Evidence: campaign
preparation/PREFIX-BLOCK-FINAL-PREFLIGHT.json and PREFIX-BLOCK-DISPATCH-WINDOW.json.

2026-10-09T06:15Z — **qwen-extreme-kv-allocation-quantum — TESTED_STOP**.
Both fixed native filters failed case<=1.03:128 house1.062026736,64 house-en1.034597775.
Aggregate ratios0.990504632/0.996803285 do not override the caps. No HTTP draw;
independent receipt red for missing required worker receipt; no runtime admission.
All448 native outputs and full state evidence audited. Reopen requires new
source/workload evidence; no unchanged retry or mechanism-impossibility claim.
Evidence: campaign preparation/KV-QUANTUM-TERMINAL-AUDIT.json, archive427873fa.

2026-10-09T05:51Z — **qwen-extreme-prefill-compilation — QUEUED**.
CPU source review at accepted84ab19d7 identifies448 logical native multirow
prefix-block fallbacks across16 questions/14 shapes. Archived native prefill
44.605433671ms is an inclusive envelope, removable lower bound0. One fresh-block
compiler form is distinct from rejected whole-step and changed-token-geometry
trials. Strict v2 DRAFT passes; active KV allocation is an explicit dependency.
Rebind actual terminal tip/cache policy and collect a fresh baseline before edits.
Evidence: campaign preparation/PREFIX-BLOCK-SOURCE-REVIEW.json and
PREFIX-BLOCK-PREFLIGHT.md. This is not a measured gain or dispatch authorization.

2026-10-09T05:36Z — **qwen-extreme-kv-allocation-quantum — ELIGIBLE**.
Rebound to admitted84ab19d7; native capacity256 remains on all16 real state
cases, with unchanged full-history growth and compiled consumer. Fresh plain
dispatch-base profile required before edits. Preserve async-prefill ownership;
test only128/64, one frozen candidate, all unchanged guards. Exact handoff
07:05:56Z and independent/archive reserve07:40:56Z fit original cutoff10:43:22Z.
Evidence: campaign preparation/KV-QUANTUM-ACCEPTED-TIP-REVIEW.json and
KV-QUANTUM-DISPATCH-WINDOW.json. One final qualification slot remains reserved.

2026-10-09T05:30Z — **qwen-extreme-lazy-prefill-boundary — TESTED_WIN / ENABLE**.
Independent214.813089438->213.283102580ms, ratio0.992877590178, upper95
0.998215703916; all guards PASS. Integrated84ab19d7, archive7e43c913, all16
answers unchanged and5760 primary joins audited. Next: rebind native-KV allocation
to this source and collect its fresh baseline. Broader graph/host coverage remains.

2026-10-09T04:43Z — **qwen-extreme-kv-allocation-quantum — QUEUED**.
Prospective floor1.2 native-state trial, dependent on active prefill-boundary.
Current capacity256 versus populated35..95 gives a real masked compiled-block
consumer; test only native instance quanta128 and64 while preserving growth,
full history and accepted prefill. Logical storage reduction is not measured
time or physical traffic; removable lower bound0. Strict DRAFT prepared,
90 worker+35 independent/archive minutes, one frozen candidate, all unchanged
full40/quality/meaning/resource guards. Rebind actual source/profile/window
before ELIGIBLE or dispatch. Evidence: campaign preparation/KV-QUANTUM-PREFLIGHT.md,
KV-QUANTUM-SOURCE-REVIEW.json and KV-QUANTUM-DRAFT-RECEIPT.json.

2026-10-09T04:30Z — **qwen-extreme-single-pass-prefill — TESTED_STOP**.
Archive 2a24f82b, candidate 0c27c59c; worker40 215.886283 -> 204.257323 ms,
ratio 0.946133860408, but voldemort-en 1.031553562443 exceeds 1.03. Independent
verification rejects the failed worker receipt before a draw. Fifteen exact
answers and one equivalent +1-token answer; no source admission or unchanged
redraw. Reopen requires a source-distinct mechanism and unchanged full guards.
Evidence: campaigns/qwen3-m4-extreme-20261009-s01/preparation/SINGLE-PASS-PREFILL-TERMINAL-AUDIT.json.

2026-10-09T04:30Z — **qwen-extreme-lazy-prefill-boundary — ELIGIBLE**
for OPEN realQA-v1/path_bringup/floor 1.1 after the archived prefill result.
Preserve native prefix N-1 and final M1 geometry; test deferred prefix evaluation
or one asynchronous prefix submission without the intermediate global drain.
Fresh native prefill 46.794193 ms/15.1667% is the measured consumer envelope,
with removable lower bound zero. No head projection savings or source-gain
transfer is assumed. Two bounded forms, one frozen candidate, 90 worker +
35 independent/archive minutes, unchanged three full40 draws and all guards.
Evidence: campaign preparation/LAZY-PREFILL-PREFLIGHT.md; exact window pending.

2026-10-09T04:05Z — **qwen-extreme-final-source-qualification — QUEUED**.
Mandatory read-only exact-tip closeout, current path_bringup floor 1.8; reserve
one task slot, 45 worker + 35 independent/archive minutes and at least 40 further
minutes for public operations before the unchanged 12:43:22Z hard end. Strict
v2 draft is prepared, but actual final tip/API, completed source search and
archived admitted evidence must be rebound before ELIGIBLE/dispatch. Explicit
successful_source_qualification marker, complete worker/independent full40,
all meaning joins and exact immutable archive are required. Public delivery is
a separate dependent direction and remains unresolved. Evidence:
campaigns/qwen3-m4-extreme-20261009-s01/preparation/FINAL-SOURCE-QUALIFICATION-DRAFT-RECEIPT.json.

2026-10-09T03:51Z — **qwen-extreme-host-boundary-diagnostic — TESTED_STOP**.
Independent full 40/control PASS and archive dcff03de; unchanged df22. Worker
and independent source qualification pass, but observer order effects leave
source nomination inconclusive. All 160 observer outputs and both 1,920-output
primary sets join reviewed answers. No calibrated overhead or physical idle claim.

2026-10-09T03:51Z — **qwen-extreme-device-feedback — BLOCKED**.
The source draft's required usable host nomination remains unresolved; no source
implementation was tested. Reopen only with new source-bound evidence resolving
order bias/useful overlap, or a separately justified prospective scheduling
experiment with measured consumer headroom. Preserve the diagnostic outcome;
no unchanged observer retry. Evidence: campaign preparation/HOST-DIAGNOSTIC-WORKER-AUDIT.json
and HOST-DIAGNOSTIC-INDEPENDENT-AUDIT.json.

2026-10-09T03:51Z — **qwen-extreme-single-pass-prefill — ELIGIBLE**.
OPEN realQA cell, path_bringup floor 1.6. The calibrated whole TTFT envelope is
48.625995209 -> 48.288816628 ms; exact df22 executes a cache-only N-1 prefix and
separate final-token M1 call. Consolidating the prompt schedule is a distinct
source hypothesis; prefix head logits are already lazy-dead. Fresh source rebind
confirms the selected Session consumer; no host source landed. At most two forms,
one frozen candidate, 90 worker + 35 independent minutes and all unchanged
acceptance guards. Source/KV reduction risk and full consumer tests are explicit
in tasks/qwen-extreme-single-pass-prefill.DRAFT.md and preparation/SINGLE-PASS-PREFILL-PREFLIGHT.md.

2026-10-09T03:10:11.425323+00:00 — **qwen-extreme-competitive-anchor — TESTED_STOP**.
Available-resource follow-up independently PASS, archive0296869e, complete
bounded peer study; no source changes. Two peer answer uncertainties and missing
allocator peaks prevent parity claims. Zero-draw cd9a3271 failure remains intact.
Phase0 completion evidence: campaigns/qwen3-m4-extreme-20261009-s01/FLOOR0-EVIDENCE.md.

2026-10-09T03:10:11.425323+00:00 — **qwen-extreme-host-boundary-diagnostic — ELIGIBLE**
after supported phase0 record/advance. OPEN cell, path_bringup/floor1.1; diagnostic
hypothesis and45+35min envelope unchanged from queued entry. Fresh archived
anchor and independent receipts satisfy dependencies. Exact dispatch window
will be bound before launch. REPLAN-AFTER-ANCHOR.md records source/profile
nomination, observer limits, unchanged clock and recipe rationale.

2026-10-09T02:45Z — **qwen-extreme-host-boundary-diagnostic — QUEUED**,
OPEN realQA cell, path_bringup/floor1.1, read-only/archive-only. Fresh calibration's
all-call observer distorts complete requests (school-en113.557/149.757ms);
the2.755291ms construction median is not removable headroom. A fixed lightweight
plain/observer diagnostic with160 full outputs measures this missing prerequisite.
45-minute worker plus35-minute independent envelope, unchanged source and full
qualification/control; no gain or calibration redraw. Register source candidate
only after usable observed boundaries and review. Draft:
campaigns/qwen3-m4-extreme-20261009-s01/tasks/qwen-extreme-host-boundary-diagnostic.DRAFT.md.
The diagnostic depends on calibration and the current anchor; phase0 and an
exact dispatch window remain pending. Host device-feedback direction now
depends on this diagnostic through supported campaign controls.

2026-10-09T01:44Z — **qwen-extreme-os2701-calibration — TESTED_STOP**,
superseding the initial ELIGIBLE entry below. Worker and independent full40
calibrations PASS on macOS27.0.1 at unchanged df22, archive d8d67051. No source
gain; historical macOS27.0 failure remains immutable. Exact outputs/packages/
checkpoint/source audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/CALIBRATION-INDEPENDENT-AUDIT.json.

2026-10-09T02:18Z — **qwen-extreme-competitive-anchor — BLOCKED**,
superseding the initial ELIGIBLE entry below. Archive cd9a3271 contains zero
model draws: the common Metal lock remained occupied through the02:12Z latest
start. Independent verification stopped at missing semantic evidence after
guard/smoke PASS. This does not reject the peer hypothesis or complete floor0.4.
Reopen only after actual lock availability and a full new bounded collection,
review, independent verification and archive envelope fit the original clock.
Audit: campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-ARCHIVE-AUDIT.json.

2026-10-09T02:24Z — **qwen-extreme-competitive-anchor — ELIGIBLE** for new
slug qwen-extreme-competitive-available, superseding the resource block above.
Actual flock is now available and prior owner PIDs84169/30482 are absent; no
service was stopped by this manager. Prior archive contains zero model draws.
New bounds: latest canonical start02:32:38Z, handoff03:19:38Z, independent/archive
envelope03:54:38Z, unchanged owner cutoff/end. Evidence:
campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-AVAILABLE-DISPATCH-WINDOW.json.
Full fixed primary and peer sets remain mandatory; this is not a calibration or
failed-candidate acceptance redraw.

- **qwen-extreme-competitive-anchor — ELIGIBLE**, same OPEN realQA cell,
  correctness_baseline/floor0.4, measurement/archive-only. Historical ET220.41
  versus SGLang208.40ms has software and two answer uncertainties; fresh new-OS
  calibration/profile is now independently green. One bounded retained-env
  peer study resolves the anchor gap, with complete answers/lengths, cleanup
  and resource limits recorded. No source-gain claim or unchanged A/A retry.
  Scope and CPU shutdown-cause evidence:
  campaigns/qwen3-m4-extreme-20261009-s01/preparation/PEER-COMPARISON-PREFLIGHT.md.

- **qwen-extreme-os2701-calibration — ELIGIBLE**, cell
  `qwen3-06b-m4-bf16-realqa-v1`, floor0.2, measurement/archive-only.
  The verified macOS27.0→27.0.1 epoch permits one new registered worker40
  plus independent40, with every old failure preserved and unchanged judge.
  [Environment evidence](campaigns/qwen3-m4-extreme-20261009-s01/preparation/ENVIRONMENT-EPOCH.md),
  [bounded TASK](campaigns/qwen3-m4-extreme-20261009-s01/tasks/qwen-extreme-os2701-calibration.md).
  Historical head3.979ms is a profile lead, not current removable time.
  Source experiments depend on independent calibration and fresh profile.
  Follow [the continuous Metal program](docs/METAL-OPTIMIZATION-PROGRAM.md);
  no unchanged redraw or inference of saturation from a STOP streak.


2026-10-08T07:08Z — **minicpm-astra-msl-query-qualification — TESTED_STOP**,
superseding its earlier ELIGIBLE row. Complete worker40 ratio1.001584014,
upper95%1.004486708 and independent40 ratio0.9982930633, upper1.0039655503
both miss prospective stability. Archive5139070c, receipt6534bb3a; no source
admitted, df22 retained. Reopen requires changed source or newly measured
complete-consumer evidence under a new registered task, never an unchanged redraw.
Broad graph, host, sibling-projection and state directions remain incomplete.


2026-10-08T05:37Z — **minicpm-astra-final-source-qualification — ELIGIBLE**
for the mandatory final exact-tip read-only qualification, OPEN
minicpm5-m4-agent-v1/path_bringup/floor1.8. Registered behind the active MSL
direction; no concurrent dispatch or source edit. The manager must first
resolve remaining source work and bind the actual final integration tip.
Sixty-minute worker retains own-corpus OFF/T1/block numerical/control checks,
32 canonical answer reviews and all320 normal-EOS benchmark occurrences;
independent green archive precedes promotion/public delivery. This is mandatory
qualification, not an optimization-headroom claim. Scheduling evidence is
campaigns/minicpm5-m4-astra-12h-20261008/preparation/DELIVERY-READINESS-AUDIT.json
(135–170min full closeout); final collection planned by10:01:03UTC, hard end
12:51:03UTC unchanged. Explicit primary semantic selector is dspark-off;
supplementary ON comparison remains required.

2026-10-08 — **minicpm-astra-os2701-calibration — ELIGIBLE** for OPEN
minicpm5-m4-agent-v1/correctness_baseline/floor0.2. Exactdf22 source and all
historical v2 A/A receipts validate, but actual OS update27.0→27.0.1 at00:25:35UTC
violates exact calibration environment matching. One90min read-only full40
replacement with numeric/control/32 canonical/1280 occurrence reviews; no source,
profile repetition or redraw. Evidence: campaigns/minicpm5-m4-astra-12h-20261008/
preparation/CALIBRATION-TRANSFER-AUDIT.json and OBJECTIVE.md. Original12h fixed.

2026-10-08 — **minicpm-astra-msl-query-qualification — ELIGIBLE**
for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.4. New150min task restores
exact025aa56a query norm/RoPE MSL ondf22, with full worker40 plus independent40.
Old20min timeout remains FAIL/PARKED with no E2E negative draw. All43 retained
artifacts/source hashes validate; primitive196.0835→176.854µs and
173.6665→161.3125µs are exploratory only. Current calibration/floor prerequisite
is satisfied by archived calibration-v2 and independent complete numerical and
semantic adoption reviews; supported floor activation precedes dispatch.
No effect-size floor or unchanged negative redraw.
Evidence: current campaign preparation/ARCHIVED-CANDIDATE-AUDIT.json and PLAN.md.

2026-10-07 16:54UTC — **qwen-astra-baseline-profile — TESTED_FAIL** after
independent full40. Worker A/A PASS229.011663→230.001730ms; supervisor same-source
231.089613→229.973732ms, ratio0.995171218 with interval[0.991475344,0.998880868]
excludes1. Numerical/meaning/timing guards pass, all80 servers exit0;3840 primary
joins rechecked. No source change/merge; archive6a22d29b. Preserve false-positive
calibration without pooling/redraw. A90min actual TM8/BM4/TN4 MSL head draft is
**PENDING OWNER PHASE EXCEPTION**, not ELIGIBLE: full native consumer3.979ms,
same-expression compiler3.8257085ms has only6/10 positive pairs and inconclusive
interval; recoverable lower bound0. New mapping differs from native TM4/BM8
and old one-row/SIMD reject. All source acceptance rules and original clock stay.
Evidence: campaigns/qwen3-m4-astra-10h-20261007/CALIBRATION-FAILURE-REPLAN.md and
preparation/BASELINE-WORKER-AUDIT.json. Current floor0 is not complete.

2026-10-07 — **qwen-astra-baseline-profile — ELIGIBLE** for OPEN
qwen3-06b-m4-bf16-realqa-v1/correctness_baseline/floor0.2 after independently
reviewed bridge cleanup integration and current MiniCPM resource handoff.
Prior realQA calibration accepted0/40 arms because first server exit was-9;
isolated BF16 M1 head3.497605ms/norm+head3.525958ms is only a provisional
consumer envelope. One new90min archive-only full40 calibration/profile,
independent full40, numerical/control/full-answer review, unchangeddf22.
No source gain or ceiling closure. Evidence: new campaign PLAN.md,
preparation/ORIGINAL-ADOPTION.json and tasks/qwen-astra-baseline-profile.md.

2026-10-07 13:25UTC — **minicpm-perf-msl-query-norm-rope — ELIGIBLE** for OPEN
minicpm5-m4-agent-v1/path_bringup/floor1.4. Exactdf22; both complete40 v2
calibrations and2560 meanings PASS committed66710082. Actual official-drafter
query BF16(1,7,16,128) norm→RoPE native0.1841875ms/compiled0.1823955ms;
400 counterbalanced samples, captured real input/offset342, output exact.
60 consumers on actual12-proposal request give11.05125ms descriptive isolated
serial envelope, recoverable production lower bound0, not E2E saving.
ONE20min bounded source-distinct MSL kernel/consumer, no sweep or calibration
repeat. Original14:02:09/16:02:09UTC unchanged; full40 and separate independent40,
all quality/state/layout/semantic/16GiB controls mandatory for admission; actual
budget exhaustion yields retained STOP without shortened gate. Evidence:
campaign measurement-review/MSL-QUERY-CONSUMER-DECISION-20261007.md and
qnorm-rope-headroom-20261007/report.json; ROOT-INDEPENDENT-REVIEW.json c5d04840.

2026-10-07 — **minicpm-perf-own-quality-calibration — ELIGIBLE** for OPEN
minicpm5-m4-agent-v1/correctness_baseline/floor0.2. Verified seed archive retains
own118c originals/new0af8 MPS oracle and same-source OFF1611.4372/ON1112.1106ms;
these are selection costs, not a gain. Reviewed main d51e7c4b now supports own
numerical/control authority and fixed40-arm ON A/A. One90min read-only task,
zero source candidates, canonical32 mode pairs and all1280 occurrences reviewed;
strict resource/noise/pin/provenance guards. A real passing main-committed A/A
is a precondition for later source choice/reservation. No runtime headroom or
common-family closure claimed. Evidence: campaign PLAN.md, BASELINE-BINDING-REVIEW.md,
measurement-review/ROOT-INTEGRATION-REVIEW-20261007.md; runs/minicpm-perf-seed-preparation/RESULT.md.

2026-10-07 — **minicpm-perf-seed-preparation — ELIGIBLE** for OPEN
minicpm5-m4-agent-v1/correctness_baseline/floor0.2 in the new12h performance
campaign. Read-only preparation of own OFF originals, independent MPS oracle,
seed ON answers and actual current profile. Historical HTTP OFF1569.00ms and
native ON1146.27ms are different timing boundaries; post-gain ON inclusive
37.489169% prefill/16.157723% draft/46.296119% verify motivate attribution only.
No removable ceiling or source gain assumed. Fixed75min/zero source candidates,
own corpus, old gate/control supplementary, all320 native EOS outputs reviewed.
Evidence: campaigns/minicpm5-m4-performance-12h-20261007/OBJECTIVE.md, PLAN.md;
docs/FRAMEWORK-COMPARISON.md; old OWNER-REMAINING-PERFORMANCE-ADVICE-20261007.md.

2026-10-07T03:14:53Z — **minicpm-dspark-tap-residual-reuse — TESTED_STOP**
at the first consumer nomination screen. Sixteen width1..8 consumers retain
all1,376 materialized array identities. Width8 five-pair medians are +0.685001%
for tool-en-read (3/5 positive) and −0.297705% for retrieve-zh-table (2/5 positive).
Physical removal was not established. No source was nominated: final945987c8
is an empty bookkeeping commit whose entire tree equals qualifieda84.
The later complete registered draw is A/A, with only3/5 positive pairs and a
history-zh-correction case ratio1.035684>1.03; its1137.32→1122.43ms point estimate
is not a tap-reuse gain. All960 worker occurrences and fresh16 answers bind
complete previously read payloads; manager review023a8221 preserves raw evidence.
Independent verification/archive remains pending at this observation.
The broader fusion, invariant-host and state/layout methods remain unresolved.
At03:14:53Z only5m44s remain before the original03:20:37Z source cutoff;
this task's recorded full collection alone consumed46.611286min. A new complete
source trial cannot fit. Preserve qualifieddf20140e and finish canonical review
and archive within05:20:37Z; this is a budget disposition, not saturation.

2026-10-07T02:11:27Z — **minicpm-dspark-tap-residual-reuse — ELIGIBLE**
for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.5, qualified a84 unchanged.
New next-layer residual reuse removes five redundant tap-only packed producers
without adding arithmetic/kernel; old norm-padding explicitly kept taps unchanged.
Accepted source exposes37.489169percent prefill/16.157723draft/46.296119verify
inclusive wall, not removable ceilings. First10min actual full consumer/lowering/
all86-array and lifetime screen before one source version; no source count gain
claim. One60min worker fits original03:20:37Z cutoff, complete fixed paired
draws/full960+320 reviews and all numerical/state/control/resource guards remain.
Measured44.283min complete source collection plus31.798min public joint640
supports one narrow attempt and a conditional complete final schedule; if actual
costs do not fit, retain old qualifieddf20140e. No new epoch or clock reset.
Evidence: campaigns/minicpm5-m4-dspark-24h/OWNER-REMAINING-PERFORMANCE-ADVICE-20261007.md,
OWNER-REMAINING-WINDOW-PERFORMANCE-20261007.md, BATCHED-M1-FRESH-PHASE-COLLECTION-ACCOUNTING-20261006.json
under that campaign's measurement-review, and task minicpm-dspark-tap-residual-reuse.

2026-10-06T22:48:14Z — **minicpm-dspark-final-qualification — ELIGIBLE**
for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.8. This is mandatory read-only
qualification of exact admitted a84f8e94, not a source-gain experiment. Activation
633cce60 rebinds both archived source admissions, raw independent receipts,
256 artifacts and ten runtime blobs. Actual untapped OFF, tapped T1/block7,
separate corrupt control, state edges, fresh32 named semantic decisions and all
640 normal/fixed64 occurrences are required. Zero source candidates/commits;
90min worker plus30min independent/archive and170min public closure. Exact-source
640 processes recorded30.264051min; allocations are prospective, not guarantees.
Search remains incomplete. Source cutoff03:20:37Z and hard end05:20:37Z unchanged.

2026-10-06T22:48:14Z — **minicpm-dspark-norm-padding-layout — TESTED_STOP**.
Archived early feasibility result has no runtime delta (empty bookkeeping commit
d1bc0e97); twelve diagnostic pairs give four positive and median−0.140280percent.
All86 width8 arrays exact; acceptance/control/semantic sets were not reached.
Audit51b59610 validates30 archived files1291262bytes and red independent receipt
a1593aaf, which refused missing semantic evidence before any model gate.
The broader projection/fusion direction is reopened through the supported
controller because this single carrier screen does not test sibling mechanisms.

2026-10-06T22:30:10Z — **minicpm-dspark-norm-padding-layout — ELIGIBLE**
for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.5, candidate.py only, admitted
a84 unchanged. Existing projection-fusion-lowering direction nominates the
owned BF16 norm-to-K+1 vector boundary, preserving TG256 and both rounding seams.
Selected full verification exposure is about45.5percent; actual padding recovery
is unknown and must be measured in the first10min before coding, otherwise STOP.
Current exact-a84 five base arms give a ten-same-source request/preparation proxy
7.696986min; accepted full640 comparison process30.264051min, subtotal37.961037
before numerical/control/semantic/edit/review overhead. This is not a forecast.
One version/85min worker+30min independent/full review/archive; last legal
dispatch22:35:37Z, followed by complete290min final/public envelope. Both actual
all-positive five-pair sets, every case<=1.03, all quality/state/control, worker960
and independent320 reviews/defaultOFF remain mandatory. Evidence: campaign
memory-review/NORM-PADDING-TASK-ACTIVATION-REVIEW-20261006.json (004c960d);
measurement-review/MARKOV-INDEPENDENT-ARCHIVE-REVIEW-20261006.json (b203d80f).
No redraw, arithmetic waiver, clock extension or broad fusion/graph closure.

Add a direction only with measured recoverable share, a fixed target, an
explicit eligibility decision and a bounded acceptance rule. Missing
measurement is not a dispatch justification. Previous backlog decisions are
preserved under the [archive policy](docs/ARCHIVE.md).

| Direction | Target | Recoverable share | Status | Evidence |
|---|---|---|---|---|
| asr-m2-op-encoder-qkv | qwen3-asr-17b-m2-bf16-offline-v1 | Complete19008calls, AA fails13/27bands; AB0.931004036574 is exploratory. Source/quality independently verified; private151142400bytes. | TESTED_STOP | runs/asr-m2-op-encoder-qkv/RESULT.md; campaign manager-evidence/encoder-qkv-terminal-review.json; no admitted gain |
| asr-m2-op-decoder-qkv | qwen3-asr-17b-m2-bf16-offline-v1 | Exact19008calls and independently verified quality; AA23band failures and AB25upper failures. | TESTED_STOP | runs/asr-m2-op-decoder-qkv/RESULT.md; manager-evidence/decoder-qkv-terminal-review.json; source1fb1e285 archived, no admitted gain |
| asr-m2-op-encoder-quartet | qwen3-asr-17b-m2-bf16-offline-v1 | Exact ed9d60fa restoration;19008calls, AA15band failures and AB2upper failures; independent quality PASS. | TESTED_STOP | runs/asr-m2-op-encoder-quartet/RESULT.md; manager-evidence/encoder-quartet-terminal-review.json; no admitted gain or unchanged redraw |
| asr-m2-op-head-packed | qwen3-asr-17b-m2-bf16-offline-v1 | Numerical/control PASS;8448complete calls; AA11band/AB10guard failures; canonical semantic timeout, completed separate successor. | TESTED_FAIL | runs/asr-m2-op-head-packed/RESULT.md; sourcea062; verifier RED at failed canonical receipt, archive only |
| asr-m2-op-head-receipt | qwen3-asr-17b-m2-bf16-offline-v1 | Exact a062 fresh numerical/control and canonical semantic PASS;173 copies and159 external objects verified. Actual worker handoff BLOCKED, preserved. | TESTED_STOP | runs/asr-m2-op-head-receipt/RESULT.md; events147/148; campaign manager-evidence/head-receipt-terminal-review.json; no performance draw or admission |
| asr-m2-op-down-tm8 | qwen3-asr-17b-m2-bf16-offline-v1 | Complete native norm+MLP+residual1.185593783ms is measured; per-thread output reuse may halve logical input loads across SIMD groups, with unknown register/traffic effect. | PARKED | campaign FRONTIER-AT-SOURCE-CUTOFF.md; no implementation or measurement; needs future full task budget and fresh controls, not an unchanged redraw |
| asr-m2-op-mlp-bm8 | qwen3-asr-17b-m2-bf16-offline-v1 | Exact12672complete calls and3612down/full-consumer model outputs; local AA PASS, AB1.014393709192 with one upper-guard failure. | TESTED_STOP | runs/asr-m2-op-mlp-bm8/RESULT.md; events165/166; manager-evidence/mlp-bm8-terminal-review.json; no gain |
| asr-m2-op-final-qualification | qwen3-asr-17b-m2-bf16-offline-v1 | Exact stock5be independently qualified;30complete rows,1182.610708748ms unpaired context; gate/control/six semantic pairs and actual handoff PASS. | TESTED_STOP | runs/asr-m2-op-final-qualification/RESULT.md; events161/162; manager-evidence/final-qualification-terminal-review.json; no source gain or public target qualification |
| asr-m2-op-mlp-residual | qwen3-asr-17b-m2-bf16-offline-v1 | Exact12672complete calls and3612selected outputs; local AA PASS, AB1.008241627490 with positive interval and no gain. | TESTED_STOP | runs/asr-m2-op-mlp-residual/RESULT.md; manager-evidence/mlp-residual-terminal-review.json; events155/156 independently verify/archive, actual handoff/audit present |
| asr-m2-op-mlp-down-packed | qwen3-asr-17b-m2-bf16-offline-v1 | Exact12672complete calls and3612selected outputs; AA11band and AB9upper failures; independent quality PASS. | TESTED_STOP | runs/asr-m2-op-mlp-down-packed/RESULT.md; manager-evidence/mlp-down-packed-terminal-review.json; actual handoff/audit archived |
| asr-m2-op-gqa-layout | qwen3-asr-17b-m2-bf16-offline-v1 | Exact 52498c9f executes TG1024. All 19008 saved outputs are exact. AA fails 21 bands. AB ratio1.128055156 fails stability and 23 guards. | TESTED_STOP | runs/asr-m2-op-gqa-layout/RESULT.md; events123/124 independently verify/archive; actual handoff and final audit present; no admitted gain |
| asr-m2-op-gqa-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Valid 27 stock states and 216 native calls. ff1db118 pipeline limit 896 prevents TG1024 and every candidate output. | PARKED | runs/asr-m2-op-gqa-pair/RESULT.md; events 118–120 archive FAIL; worker final audit missing because failed-receipt predicate is wrong; manager review preserves gap and untested hypothesis |
| asr-m2-op-head-tm8 | qwen3-asr-17b-m2-bf16-offline-v1 | Exact 7e10c46e. 8448 calls, AA fails five states. AB ratio 0.951004048465466, upper95log -0.0056527559345812065, JFK first-decode ratio 1.496246268 fails guard. | TESTED_STOP | runs/asr-m2-op-head-tm8/RESULT.md; events 113/114 independently verify/archive; actual handoff and final audit present; no speed admission |
| asr-m2-op-head-consumer | qwen3-asr-17b-m2-bf16-offline-v1 |12realstates,4224exactnativecalls;native median28.215932313ms;AA1.009540132,7/12statebands fail. | TESTED_STOP | runs/asr-m2-op-head-consumer/RESULT.md; independent events109/110; worker actual handoff/finalaudit archived; no gain or stable local timing |
| asr-m2-op-mlp-gemv | qwen3-asr-17b-m2-bf16-offline-v1 | Correct e696d1d6;18exactstates,1584localcalls,3612actualMSLcalls;AA1.044310285 fails16/18bands;AB1.198557376,14/18guards fail. | TESTED_STOP | runs/asr-m2-op-mlp-gemv/RESULT.md; events105/106 independently verify/archive; manager canonical handoff recovery retained with original preaudit; no admitted gain |
| asr-m2-24h-msl-kv-init-vec4 | qwen3-asr-17b-m2-bf16-offline-v1 | Correct reachable vec4 source;16/18local helper medians lower;full40arms B/A0.991178556754,upper95log0.018535060617,qwen-en1.051620244 fails guard. | TESTED_STOP | runs/asr-m2-24h-msl-kv-init-vec4/RESULT.md;events169/170 verify/archive source and quality; completion-audit.json and worker-handoff.log missing from archive, preserved as delivery gap; no admitted gain |
| asr-m2-24h-msl-kv-init | qwen3-asr-17b-m2-bf16-offline-v1 |168exact states,360local calls and40source arms complete. Local7/18lower;full B/A1.004189394791,upper95log0.024260690027,qwen-zh1.055258616513 fails guard. | TESTED_STOP | runs/asr-m2-24h-msl-kv-init/RESULT.md; events165/166; manager-evidence/msl-kv-init-review.json; correct source,no admitted gain |
| asr-m2-24h-kv-init-consumer | qwen3-asr-17b-m2-bf16-offline-v1 |168exact states and144native calls complete;18medians0.785667..3.848625ms,all V inputs noncontiguous. Independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-kv-init-consumer/RESULT.md; events161/162; manager-evidence/kv-init-consumer-terminal-review.json; no source gain |
| asr-m2-24h-msl-kv-growth | qwen3-asr-17b-m2-bf16-offline-v1 | Correct reachable TG256 dual-output growth;27/28local medians lower. Full40arms B/A0.964832557739,upper95log0.007956450455,AISHELL1.033048997727 fails guard. | TESTED_STOP | runs/asr-m2-24h-msl-kv-growth/RESULT.md; events155/156; manager-evidence/msl-kv-growth-review.json; no admitted gain |
| asr-m2-24h-kv-snapshot-consumer | qwen3-asr-17b-m2-bf16-offline-v1 | Four snapshot controls,28full-state/alias captures and224original growth calls pass;layer medians1.375458..3.840084ms diagnostic only. Independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-kv-snapshot-consumer/RESULT.md; events151/152; manager-evidence/kv-snapshot-consumer-review.json; no source gain or safe-overlap claim |
| asr-m2-24h-kv-growth-consumer | qwen3-asr-17b-m2-bf16-offline-v1 |24stock calls and28captures complete;56full tails/aliases invalid after later wrapper mutation;0of224consumer calls. Independent qualityPASS. | PARKED | runs/asr-m2-24h-kv-growth-consumer/RESULT.md; events147/148; manager-evidence/kv-growth-consumer-review.json; exact immutable growth snapshot required before a new consumer trial |
| asr-m2-24h-constant-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arms B/A0.991817030863,upper95log0.010442753350,FunASR1.038954738938 fails guard. Original-callable/prefix/real-addition/private-table proof and independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-constant-source-pair/RESULT.md; events141/142; manager-evidence/constant-source-pair-review.json; no admitted gain |
| asr-m2-24h-host-envelope | qwen3-asr-17b-m2-bf16-offline-v1 | Complete48stock timing calls plus12observer greedy checks; actual queue accounting and full qualityPASS. D/S0.512737 descriptive only; D0/D3 drift precludes gain or causal-overhead claim. | TESTED_STOP | runs/asr-m2-24h-host-envelope/RESULT.md; events137/138; manager-evidence/host-envelope-review.json; native buffer envelopes do not prove useful safe prestaging |
| asr-m2-24h-gateup-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm stock/649pair:B/A1.012052142796,upper95log0.041059072679;JFK1.032156446294 fails guard. Full707public plus28private ownership and independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-gateup-source-pair/RESULT.md; events133/134; manager-evidence/gateup-source-pair-review.json; no admitted gain; mixed apparatus unqualified |
| asr-m2-24h-qk-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm stock/8045pair:B/A1.015229684554,upper95log0.055921107854;funasr1.031024815146 fails guard; independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-qk-source-pair/RESULT.md; events127/128; manager-evidence/qk-source-pair-review.json; no admitted gain or unchanged redraw |
| asr-m2-24h-prefill-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm stock/0b3pair:B/A0.957882169368,upper95log0.018894322438;qwen-zh1.191056288292 and qwen-en1.033551028155 fail guards; independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-prefill-source-pair/RESULT.md; events123/124; manager-evidence/prefill-source-pair-review.json; no admitted gain or unchanged redraw |
| asr-m2-24h-encoder-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm stock/4b8pair:B/A1.011921623537,upper95log0.059470839139;funasr1.058573691846 and aishell1.092755408520 fail guards; independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-encoder-source-pair/RESULT.md; events119/120; manager-evidence/encoder-source-pair-review.json; no admitted gain or unchanged redraw |
| asr-m2-24h-attention-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm stock/0781pair:B/A0.954676195370,upper95log0.086493672885;aishell1.077725627930 and librispeech1.031129620048 fail guards. Full independent qualityPASS. | TESTED_STOP | runs/asr-m2-24h-attention-source-pair/RESULT.md; campaign events113/114; manager-evidence/attention-source-pair-review.json; source archive-only, no admitted gain or unchanged redraw |
| asr-m2-24h-shared-view-aa | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arm identical-stock calibrationFAIL:B/A0.959463894461,4.053611percent aggregate deviation;three case bands fail. All source/backing/output quality and independent verification pass. | TESTED_STOP | runs/asr-m2-24h-shared-view-aa/RESULT.md; manager-evidence/shared-view-aa-review.json; complete failed set preserved,no unchanged redraw; apparatus unqualified |
| asr-m2-24h-shared-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40arms/480requests;B/A0.9900940277890941,upper95log0.004544723006130997; qwen-zh1.059509528 fails3percent guard. Full quality/source/backing verified,no admitted gain. | TESTED_STOP | runs/asr-m2-24h-shared-source-pair/RESULT.md; campaign events105/106 independently verify/archive; manager-evidence/shared-source-pair-review.json; stock remains selected |
| asr-m2-10h-final-qualification | qwen3-asr-17b-m2-bf16-offline-v1 | Mandatory final exact integration-tip source quality;no optimization headroom or gain claim. | TESTED_STOP | campaign tasks/asr-m2-10h-final-qualification.md;fixed original gate/control/six-answer review and five-repeat context;source remains unchanged;reserve11:00:46..11:45:46Z; independently verified and archived runs/asr-m2-10h-final-qualification/RESULT.md; unchanged stock quality only |
| asr-m2-10h-shared-weights-source-pair | qwen3-asr-17b-m2-bf16-offline-v1 | Earlier complete-request comparison12of40arms was dominated by repeated setup;1095.832351s outside measured requests. Exact19b7 whole-step consumer is independently correct. BF16 storage observer now has pinned CPU source and positive/negative model-free proof;actual backing still must pass. | PARKED | campaign manager-evidence/bf16-storage/REVIEW.md; tasks/asr-m2-10h-shared-weights-source-pair.md; one exploratory40arm true source pair,unqualified apparatus,archive-only regardless of signs;admit only before10:10:46Z ; runs/asr-m2-10h-shared-weights-source-pair/RESULT.md:29of40arms,one partial,timeout beforehandoff;no valid comparative statistic |
| asr-m2-10h-msl-attention-tg256 | qwen3-asr-17b-m2-bf16-offline-v1 | Complete selected attention1.149833..1.202958ms nested envelope; native shortGQA TG1024/32SIMD source, actual SDPA cost must be measured first. | TESTED_FAIL | campaign manager-evidence/attention-source/REVIEW.md; one TG256/8SIMD consumer, exact restored MSL graph, full quality and archive-only fixed local comparison ; runs/asr-m2-10h-msl-attention-tg256/RESULT.md: unstarted launch |
| asr-m2-10h-msl-attention-tg256-r1 | qwen3-asr-17b-m2-bf16-offline-v1 | Complete selected attention1.149833..1.202958ms nested envelope; native shortGQA TG1024/32SIMD source, actual SDPA cost must be measured first. | TESTED_FAIL | campaign manager-evidence/attention-source/REVIEW.md; one TG256/8SIMD consumer, exact restored MSL graph, full quality and archive-only fixed local comparison ; runs/asr-m2-10h-msl-attention-tg256-r1/RESULT.md: unstarted launch |
| asr-m2-10h-msl-attention-tg256-r2 | qwen3-asr-17b-m2-bf16-offline-v1 | Complete selected attention1.149833..1.202958ms nested envelope; native shortGQA TG1024/32SIMD source, actual SDPA cost must be measured first. | PARKED | campaign manager-evidence/attention-source/REVIEW.md; one TG256/8SIMD consumer, exact restored MSL graph, full quality and archive-only fixed local comparison ; runs/asr-m2-10h-msl-attention-tg256-r2/RESULT.md: committed0781f2c,timeout before report/handoff,no independent verification |
| asr-m2-10h-shared-weights-aa | qwen3-asr-17b-m2-bf16-offline-v1 | First partial comparison1731.405136s:635.572785s measured,1095.832351s outside;current validation27.246607s/load7.835512s. Shared immutable weights/two exact source views change apparatus ownership;neutrality unknown. | TESTED_FAIL | campaign SHARED-WEIGHTS-AA-PROTOCOL.md and partial-comparison-diagnosis.json;fixed40arms,unchanged neutrality/quality,mandatory archive-only; runs/asr-m2-10h-shared-weights-aa/RESULT.md: unstarted launch, zero samples |
| asr-m2-10h-shared-weights-aa-r1 | qwen3-asr-17b-m2-bf16-offline-v1 | First partial comparison1731.405136s:635.572785s measured,1095.832351s outside;current validation27.246607s/load7.835512s. Shared immutable weights/two exact source views change apparatus ownership;neutrality unknown. | TESTED_FAIL | campaign SHARED-WEIGHTS-AA-PROTOCOL.md and partial-comparison-diagnosis.json;fixed40arms,unchanged neutrality/quality,mandatory archive-only ; runs/asr-m2-10h-shared-weights-aa-r1/RESULT.md: unstarted launch, zero samples |
| asr-m2-10h-shared-weights-aa-r2 | qwen3-asr-17b-m2-bf16-offline-v1 | First partial comparison1731.405136s:635.572785s measured,1095.832351s outside;current validation27.246607s/load7.835512s. Shared immutable weights/two exact source views change apparatus ownership;neutrality unknown. | PARKED | campaign SHARED-WEIGHTS-AA-PROTOCOL.md and partial-comparison-diagnosis.json;fixed40arms,unchanged neutrality/quality,mandatory archive-only ; runs/asr-m2-10h-shared-weights-aa-r2/RESULT.md: BF16 metadata preparation STOP,zero arms; reopen requires verified backing audit |
| asr-m2-10h-msl-qk-norm-rope | qwen3-asr-17b-m2-bf16-offline-v1 | Actual native QKV/norm/RoPE0.633792..0.694250ms and fullattention1.149833..1.202958ms diagnostic envelopes;nativeD128 mapping and arithmetic differ from legacy Metal fused path. | TESTED_STOP | runs/asr-m2-path-profile/RESULT.md; campaign manager-evidence/qk-rope-source/REVIEW.md;one native-semantics MSL adaptation,measure actual consumer first,archive-only and full quality; runs/asr-m2-10h-msl-qk-norm-rope/RESULT.md: correct8045e5e,mixed17/27local signs,no gain,milestone deviation retained |
| asr-m2-10h-text-prefill-compile | qwen3-asr-17b-m2-bf16-offline-v1 | Correct0b3d264;full58outputs/state/isolation exact;240local samples,mixed3of6lower medians;unpaired2910.879986ms,no gain. | TESTED_STOP | runs/asr-m2-path-profile/RESULT.md; campaign PLAN; one complete text-prefill graph with fresh explicit56KV outputs and real MSL,archive-only quality plus exploratory timing |
| asr-m2-10h-audio-encoder-compile | qwen3-asr-17b-m2-bf16-offline-v1 | Actual whole audio encoder80.312958..345.422167ms diagnostic envelopes; uncompiled pure24layer consumer remains in19b7f552. Recovery unknown until new complete-consumer screen. | TESTED_FAIL | runs/asr-m2-path-profile/RESULT.md; campaign PLAN; one stable whole-encoder MLX graph, actual MSL retained, archive-only and fresh full quality; runs/asr-m2-10h-audio-encoder-compile/RESULT.md records unstarted launch, source hypothesis untested |
| asr-m2-10h-audio-encoder-compile-r1 | qwen3-asr-17b-m2-bf16-offline-v1 | Correct4b8db51;240local samples,fiveof6lower medians butfunasr+11.709percent;unpaired2581.522919ms,no gain. | TESTED_STOP | runs/asr-m2-path-profile/RESULT.md; campaign PLAN; one stable whole-encoder MLX graph, actual MSL retained, archive-only and fresh full quality |
| asr-m2-10h-gateup-consumer | qwen3-asr-17b-m2-bf16-offline-v1 | Actual M1 MLP complete1.464583..1.481625ms nested envelopes; D2048 native sibling projections remain in full-step MSL prototype. Fresh complete-consumer recovery unknown. | TESTED_FAIL | runs/asr-m2-path-profile/RESULT.md; recipes/projection-weight-fusion.md M4 failures; one source mechanism, archive-only with full quality; runs/asr-m2-10h-gateup-consumer/RESULT.md records unstarted launch, source hypothesis untested |
| asr-m2-10h-gateup-consumer-r1 | qwen3-asr-17b-m2-bf16-offline-v1 | Actual M1 MLP complete1.464583..1.481625ms nested envelopes; D2048 native sibling projections remain in full-step MSL prototype. Fresh complete-consumer recovery unknown. | TESTED_FAIL | runs/asr-m2-path-profile/RESULT.md; recipes/projection-weight-fusion.md M4 failures; one source mechanism, archive-only with full quality; runs/asr-m2-10h-gateup-consumer-r1/RESULT.md records unstarted launch, source hypothesis untested |
| asr-m2-10h-gateup-consumer-r2 | qwen3-asr-17b-m2-bf16-offline-v1 | Actual M1 MLP complete1.464583..1.481625ms nested envelopes; D2048 native sibling projections remain in full-step MSL prototype. Fresh complete-consumer recovery unknown. | TESTED_FAIL | runs/asr-m2-path-profile/RESULT.md; recipes/projection-weight-fusion.md M4 failures; one source mechanism, archive-only with full quality; runs/asr-m2-10h-gateup-consumer-r2/RESULT.md records unstarted launch, source hypothesis untested |
| asr-m2-10h-gateup-consumer-r3 | qwen3-asr-17b-m2-bf16-offline-v1 | Correct649e8f5;18states720samples,mixed9of18lower medians;unpaired2751.582396ms context,no gain. | TESTED_STOP | runs/asr-m2-path-profile/RESULT.md; recipes/projection-weight-fusion.md M4 failures; one source mechanism, archive-only with full quality |
| asr-m2-10h-full-step-paired | qwen3-asr-17b-m2-bf16-offline-v1 | Incomplete12of40arms; timeout and unreviewed semantics; source effect cannot be admitted. | TESTED_FAIL | runs/asr-m2-astra-msl-full-step/RESULT.md; campaigns/qwen3-asr-m2-astra-msl-10h-20261008/OBJECTIVE.md; bounded40arm exploratory source comparison, archive-only, no gain admission |
| asr-m2-astra-full-step-aa | qwen3-asr-17b-m2-bf16-offline-v1 | New verified whole-step source changes the prior native-control precondition; exact shared-Engine40-arm control reused with unchanged neutrality. Stable timing is unknown. | TESTED_STOP | runs/asr-m2-astra-full-step-aa/RESULT.md;events127/128;manager-evidence/full-step-aa-audit.json;complete40arms,calibrationFAIL on two case bands |
| asr-m2-astra-msl-full-step | qwen3-asr-17b-m2-bf16-offline-v1 | Verified block construction median0.03312475ms plus28 host boundaries,embedding/norm/head/argmax composition remains;full-step removable cost measured first,not multiplied as E2E headroom. | TESTED_STOP | runs/asr-m2-astra-msl-full-step/RESULT.md;events123/124;manager-evidence/msl-full-step-audit.json;one complete graph/state correctness verified,no gain admission |
| asr-m2-astra-msl-block-compile | qwen3-asr-17b-m2-bf16-offline-v1 | Local graph cuts measured build to0.0081..0.0113ms decode;wholeblock prior host/consumer path and real256->512 KV growth remain outside. Completeblock removable share must be measured first. | TESTED_STOP | runs/asr-m2-astra-msl-block-compile/RESULT.md;events119/120;manager-evidence/msl-block-compile-audit.json;exact fullstate/graph capability,unaccepted timing |
| asr-m2-astra-msl-consumer-compile | qwen3-asr-17b-m2-bf16-offline-v1 | Actual MLP complete1.465..1.482ms diagnostic envelopes and TG256 residual/norm0.17..0.32ms host envelopes;nonadditive. Graph construction within this pure complete consumer remains measurable and untested. | TESTED_STOP | runs/asr-m2-astra-msl-consumer-compile/RESULT.md;events113/114;manager-evidence/msl-consumer-compile-audit.json;actual graph reuse and quality verified,local completion mixed,no E2E admission |
| asr-m2-astra-msl-single-simd | qwen3-asr-17b-m2-bf16-offline-v1 |3612 real decode calls reach TG256 dual-output kernel with two cross-group barriers;native complete-consumer envelopes0.322917..0.961000ms. Removable cost unknown; first profile then one TG32 refinement,archive-only. | TESTED_STOP | runs/asr-m2-astra-msl-single-simd/RESULT.md; events109/110; manager-evidence/msl-single-simd-audit.json;12/12 local decode medians slower,no causal spill or E2E claim |
| asr-m2-astra-msl-capability | qwen3-asr-17b-m2-bf16-offline-v1 |18 native D2048 BF16 dual-output envelopes:decode0.322917..0.961000ms,prefill0.694000..1.646916ms;recoverable E2E unknown. New owner-authorized correctness-only MSL successor;45minutes/archive-only/STOP. | TESTED_STOP | runs/asr-m2-astra-msl-residual-rms/RESULT.md; campaign events105/106; manager-evidence/msl-rms-audit.json; actual MSL quality verified, no performance admission |
| asr-m2-aa-protocol | qwen3-asr-17b-m2-bf16-offline-v1 | Same-source ten-quartet control failed: B/A1.0458302797155936, logCI0.018185280439279427..0.071436911544071169 excludes0, three case ratios fail. Numerical/semantic independent verify green; no source gain. | TESTED_STOP | runs/asr-m2-aa-calibration/RESULT.md; evidence/analysis.json; campaign events105/106 verify/archive; original TASK/data immutable |
| asr-m2-aa-persistent-control | qwen3-asr-17b-m2-bf16-offline-v1 | Same-interpreter forty-arm control FAIL: B/A1.031712781530485; interval contains0 but aggregate and two case ratios fail. Model reconstruction remains per arm; cause unknown, zero source candidates. | TESTED_STOP | runs/asr-m2-aa-persistent-process/RESULT.md; evidence/evidence/analysis.json; independent verify/archive110/111; original set preserved |
| asr-m2-aa-model-lifetime | qwen3-asr-17b-m2-bf16-offline-v1 | Two-resident-Engine control B/A1.0120719457878713: interval/aggregate pass, qwen-zh0.94907068 and funasr1.04862162 fail fixed bands. Two-model active8.15GB and system free9% observed; memory causality unknown. | TESTED_STOP | runs/asr-m2-aa-resident-engines/RESULT.md; evidence/evidence/analysis.json; independent verify/archive115/116; original set preserved |
| asr-m2-path-attribution | qwen3-asr-17b-m2-bf16-offline-v1 | Complete immutable diagnosis: stock1132.128776/1226.782171ms,+8.36%; actual textMLP front0.892..0.916ms/complete1.465..1.482ms selected-layer envelopes,3612 decode SiLU calls. No source gain or calibrated anchor. | TESTED_STOP | runs/asr-m2-path-profile/RESULT.md; diagnostic/analysis/provenance and full quality; independent verify/archive121/122 |
| asr-m2-aa-position-control | qwen3-asr-17b-m2-bf16-offline-v1 | Forty balanced-position arms fail five case bands despite B/A0.9986780868890525 and interval containing0; order balancing alone is insufficient, quality green, source unchanged. | TESTED_STOP | runs/asr-m2-aa-case-balanced/RESULT.md; evidence/evidence/analysis.json; campaign manager-case-balanced-audit-20261007.json; independent verify/archive125/126 |
| asr-m2-aa-shared-engine-control | qwen3-asr-17b-m2-bf16-offline-v1 | One Engine across40 valid arms still fails calibration:B/A1.0373139070064177,aggregate and3 case bands,AISHELL1.350092336738183. Quality green,source unchanged,lifetime alone insufficient. | TESTED_STOP | runs/asr-m2-aa-shared-engine/RESULT.md; evidence/evidence/analysis.json; manager-shared-engine-audit-20261007.json; independent verify/archive129/130 |
| asr-m2-observer-boundary-diagnosis | qwen3-asr-17b-m2-bf16-offline-v1 | Fixed D/S blocks giveS/D1.003331013/1.005692836,mixed case effects and large shared block drift;causality unknown.18 actual BF16 D2048 dual-output native captures complete,not source gain/calibration. | TESTED_STOP | runs/asr-m2-observer-boundary-profile/RESULT.md; archived=True after external-tensor custody recovery; manager-observer-archive-audit-20261007.json |
| asr-m2-aa-case-local-control | qwen3-asr-17b-m2-bf16-offline-v1 | Complete40 logical arms fail qwen-en0.967676726/JFK0.967307010 case bands;aggregate/interval and all quality pass. Case-dependent first-position association observed,source unchanged. | TESTED_STOP | runs/asr-m2-aa-case-local/RESULT.md;manager-case-local-audit-20261007.json;independent verify/archive142/143 |
| asr-m2-aa-position-balanced-control | qwen3-asr-17b-m2-bf16-offline-v1 | Exact position-balanced repeat2 fails qwen-en0.969933398059<0.970873786408;aggregate/interval/full quality pass. No calibrated source anchor or gain. | TESTED_STOP | runs/asr-m2-aa-position-balanced/RESULT.md;manager-position-balanced-audit-20261007.json;independent verify/archive146/147 |
| asr-m2-msl-capability-exception | qwen3-asr-17b-m2-bf16-offline-v1 | Seven failed controls block source search;actual D2048 BF16 dual-output consumer measured. Correctness-only fixed MSL proposal awaits explicit owner exception,not performance waiver. | BLOCKED | campaigns/qwen3-asr-m2-12h-20261007/tasks/asr-m2-msl-correctness-prototype.PROPOSAL.md;REPLAN-20261007-SEVEN-CONTROLS.md |
| asr-m2-exact-tip-qualification | qwen3-asr-17b-m2-bf16-offline-v1 | Exact unchanged67687ff independently passes quality/control/six complete original reviews;all30 original benchmark samples retained,1165.892499ms uncalibrated context. No gain,MSL execution or public-entry qualification. | TESTED_STOP | runs/asr-m2-final-qualification/RESULT.md;campaigns/qwen3-asr-m2-12h-20261007/manager-final-qualification-audit-20261007.json;independent verify/archive152/153 |
| minicpm-delivery-closure | minicpm5-2b-m4-bf16-agent-v1 | Actual public1dc682fc complete80primary1577.837220ms/TTFT291.539278ms/decode54.531813ms,430/433 EN262/ZH168/control0,16 complete unchanged original answers. Qualified source/main/public closure bindings pass. | TESTED_STOP; qualified delivery complete, no new gain | continuation-24h/PUBLIC-ROOT-QUALIFICATION-REVIEW.md and ACTUAL-DELIVERY-DIRECTION-DISPOSITION.json; real exact-target M4 receipt03:47:50Z, supported direction update03:55:06Z. Canonical stopped_incomplete31/1/4/25;7directions/3memory unresolved, no frontier or floor closure. |
| minicpm-continuation-final-qualification | minicpm5-2b-m4-bf16-agent-v1 | Exactdf fresh430/433 EN262/ZH168/control0,all16 complete meanings identical,80primary1616.112349ms/native decodedwall1579.738685ms; all104 new archive files/five admission joins/30terminal archives ROOT rebound. | TESTED_STOP; exact-tip source qualification complete | runs/minicpm-continuation-final-qualification/RESULT.md; independent GREEN269/archive270/maina9fbb9b; measurement-review/FRESH-FINAL-MANAGER-AUDIT.json and FRESH-FINAL-ROOT-REVIEW.md. Supported actual-cutoff finalization/source promotion and separate public1dc682fc M4 qualification subsequently complete; FINAL-DELIVERY-REPORT preserves7directions/3memory incomplete, no new gain/saturation claim. |
| minicpm-lm-nested-stack-screen | minicpm5-2b-m4-bf16-agent-v1 | Complete currentdf A/B/C/D scopes430/433 and all64 unchanged full answers;320 primary/256 Latin rows. Balanced descriptive B/A0.99848409,C/B0.99717805,D/C1.02055146; no stable software gain/removable physical share inferred. | TESTED_STOP; no stack admission | runs/minicpm-lm-nested-stack-screen/RESULT.md; independent GREEN226/archive227; continuation-24h/NESTED-MANAGER-REVIEW.json and NESTED-ARCHIVE-RAW-AUDIT.json ROOT full64 meanings/raw metric/source/env/protocol/nativeEOS/state/process replay PASS. Old A/source unchanged; later software admission needs separately registered both complete40-arm sets, all guards/quality. |
| minicpm-last-token-head | minicpm5-2b-m4-bf16-agent-v1 | Admitted bee04dc4 at event186: both complete40-arm sets independently pass,worker18.233188%/manager19.474603%; numerical/control/all16 meanings pass. All42-layer positions/84KV preserved; A-role spikes retained and physical cause UNKNOWN. | DONE source admission | measurement-review/HEAD-ADMISSION-REVIEW.md,HEAD-INTEGRATION-AUDIT.json; runs/minicpm-prefill-last-position-head/. Fresh actual-tip profile collected; source/public final qualification remain separate. No whole-prefill compiler or attention/projection/residual closure. |
| minicpm-mlx-core-version-screen | minicpm5-2b-m4-bf16-agent-v1 | Same-source isolated core0.32.3 passes430/433 (ZH168/171),corrupt control/all16 identical canonical meanings; full80 primary1637.543970ms versus old1620.387520ms,unpaired. Selected host/physical kernel recovery still UNKNOWN. | TESTED_STOP; no stack admission | runs/minicpm-mlx-core-version-screen/RESULT.md; independent GREEN179/archive180; continuation-24h/CORE-SCREEN-MANAGER-REVIEW.json verifies all80 medians/metric and full16 meanings. Accepted old environment retained; future adoption requires separate pinned version/schedule contract and both40-arm sets. |
| minicpm-continuation-seed-decode-attribution | minicpm5-2b-m4-bf16-agent-v1 | Fresh migrated-seed quality432/433 EN262/ZH170/control0,all16 meanings,80primary1620.387520ms,nativeEOS1618.231934ms. Complete-step reachability retained; selected host construction1.41..3.06%,physical recovery UNKNOWN. | TESTED_STOP; source qualification complete in accepted old environment | runs/minicpm-continuation-seed-decode-attribution/RESULT.md; independently GREEN174/archive175; continuation-24h/SEED-QUALIFICATION-MANAGER-REVIEW.json. No source gain/new version acceptance/public delivery. |
| minicpm-final-qualification | minicpm5-2b-m4-bf16-agent-v1 | Exact frozen1603 source qualified: fresh432/433 EN262/ZH170/control0,all16 ROOT meanings/80 primary rows1669.761733ms/complete435EOS wall1627.446963ms; no source delta/new gain. | TESTED_STOP; source qualification complete | runs/minicpm-final-qualification/RESULT.md; independent GREEN165/archive166/safe cleanup; campaigns/minicpm5-m4-agent-18h/measurement-review/FINAL-QUALIFICATION-REVIEW.md plus binding/benchmark/completion audits. Public delivery remains separately blocked and incomplete; original18h unchanged. |
| minicpm-one-storage-projection-screen | minicpm5-2b-m4-bf16-agent-v1 | Distinct single-storage row views keep active weights unchanged and all433 teacher/state records/1344 final arrays match;only17/20 fresh-process arms,all4 descriptivequartets favor unchanged source. Incomplete fixed set has no CI/nomination;repeats5missing/fullwalllate. Recovery unresolved. | PARKED incomplete study | runs/minicpm-one-storage-projection-screen/RESULT.md;campaigns/minicpm5-m4-agent-18h/measurement-review/ONE-STORAGE-REVIEW.md and archived raw/binding audits. Reopen only separately authorized complete prospective study accounting for measured warmup/lock-wait/quality cost,no old-data pooling;both40-arm source admission sets unchanged. Original18h not extended. |
| minicpm-aa-protocol | minicpm5-2b-m4-bf16-agent-v1 | V1 calibration failed; prospective v2 same-source ten counterbalanced quartets PASS, ratio0.987841943181073 with wide0.9377060847600597..1.040658390264636 bounds containing1. Retained anomalies; no source gain or causal explanation. | TESTED_STOP | runs/minicpm-aa-calibration/RESULT.md; runs/minicpm-aa-balanced-v2/RESULT.md; campaigns/minicpm5-m4-agent-18h/measurement-review/AA-V2-REVIEW.md; v2 independent verify/archive110/111 completes calibration prerequisite |
| minicpm-parity-graph | minicpm5-2b-m4-bf16-agent-v1 | Local/block/full-step independently ENABLED; head bee04dc4 WIN; packed residual df295dd7 ENABLE with independent worker40 gain0.794140%/manager40 gain1.197644%, quality and full meanings PASS. NativeNorm190/QKV194/L32attention199 STOP; physical recovery UNKNOWN. Whole-prefill Chinese167/171 remains FAIL; KV/gate-up/version/method coverage incomplete. | ELIGIBLE | campaigns/minicpm5-m4-agent-18h/measurement-review/PACKED-ADMISSION-REVIEW.md and PACKED-INTEGRATED-RANGE.json; physical221 independently GREEN/archive222/root PHYSICAL-MANAGER-REVIEW and RAW-AUDIT: tiny route exits86, attribution parked/incomplete. Nested227 and prefill231 STOP independently GREEN/archived/root reviewed; all16 earliestnorm drift nominates one explicit runtime-normalizer uncut source intervention. Normalizing runtime factor candidate235 STOP/236 GREEN/237 archive: worker40 ratio1.004883214311 upper1.009328993737, no manager redraw/source admission; ROOT 423720f replay/16 meanings pass. Direct-CB239 STOP/240GREEN/241archive/rootec3e983: verified environment then single139; no physical attribution. New distinct single-block+runtime-factor composition uses currentdf and a measured-cost185min complete envelope,unchanged full quality/BOTH40 sets; original observer86 remains unchanged; both40 admission sets/quality/ownership unchanged, no shaderbusy/traffic/roofline/saturation claim. Preserve fixed owner24h clock and both independent40-arm admission sets. |
| m4-host-dispatch | qwen3-06b-m4-bf16-p512-o128 | 65.69% diagnostic host/control zero-cost ceiling; achievable gain unknown | ELIGIBLE | runs/mac-qwen3-opt-bootstrap/RESULT.md; bounded candidate trials require paired positive gain + unchanged gate + semantic preservation |
| m4-full-step-stable-confirmation | qwen3-06b-m4-bf16-p512-o128 | Archived immutable-weight whole-step0.913431309% median paired gain,5/5 positive, old1% contract STOP; actual packaging0.112979ms diagnostic is not additive recovery. | TESTED_STOP | OWNER-STABLE-GAIN.md explicit reopen; runs/m4-full-decode-step-compile/RESULT.md and continuation step-manager-audit.json; new exact-source worker5 pairs plus separate manager5 pairs, every gain>0/median>0, unchanged quality/resource guards, no failed confirmation redraw | Dated independent confirmation disposition: campaigns/qwen3-m4-bf16-continuation/bootstrap/confirmation-manager-audit.json; no failed redraw.
| m4-attention-stable-confirmation | qwen3-06b-m4-bf16-p512-o128 | Current complete-consumer screen over accepted16955ccf: prefix and prefix+tail3/3 exact/positive, median7.131224/7.085719% state gains;672 actual layer hits each. Short cloned-state/fixed-order filter, E2E recovery unproven. | TESTED_STOP | continuation bootstrap/ATTENTION-REASSESSMENT.md and attention-reassessment.json; OWNER-STABLE-GAIN explicit reopen; exact archived alternatives require separate manager5+worker5 all-positive sessions and all quality/resource gates | Dated independent confirmation disposition: campaigns/qwen3-m4-bf16-continuation/bootstrap/confirmation-manager-audit.json; no failed redraw.
| m4-decoder-block-state | qwen3-06b-m4-bf16-p512-o128 | Fresh complete stateful decoder-block screen: 9/9 byte-exact outputs/full KV, 9/9 positive isolated walls, median 2.229699%; native build 0.033500..0.042750 vs compiled 0.010416..0.012125 ms/block. E2E recoverable share unproven; local effects are not additive. | TESTED_WIN | campaigns/qwen3-m4-bf16-continuation/bootstrap/RESULT.md; state-discovery.json; bounded source-distinct block requires unchanged all-positive >=1% alternating paired gate and frozen-answer review | Final continuation disposition: runs/m4-decoder-block-compile/RESULT.md; final exact-source qualification incremental2.312994092%/5positive, source16955ccf.
| m4-full-decode-step-compile | qwen3-06b-m4-bf16-p512-o128 | Current accepted block integration16955ccf/source7dc07b6a reassessed: complete embedding/28-block/norm/head outputs/full KV exact at3 states, one reused trace. Isolated gains3.441560/0.764495/6.772650%; construction lower2/3 states. E2E recovery unproven; retained capture/clone/noise effects forbid extrapolation. | TESTED_STOP | campaigns/qwen3-m4-bf16-continuation/bootstrap/STEP-RESULT.md, step-tip-discovery.json and block-manager-audit.json; unchanged all-positive >=1% prospective paired E2E; source-distinct full-step live ownership trial, not another seed admission draw | Terminal old contract STOP in runs/m4-full-decode-step-compile/RESULT.md; owner-amended confirmation4/5positive fails stability, no failed redraw.

2026-10-05T23:49Z ROOT update for ELIGIBLE minicpm-parity-graph: block243/244/245
is a complete independently green archived STOP, ratio0.994633254391 upper95
1.005395409723, no manager redraw/admission. REPLAN-20261005T2347 prepares a new
complete80min current-consumer single-storage gate/up screen after three STOPs.
Old1603 partial17/20 and four unfavorable descriptive quartets remain excluded;
currentdf includes accepted head/packed-residual consumers. New20-arm set is a
nomination filter only, never source admission; both separate complete40-arm
source sets/allquality/publicownership/fixed24h/final90min remain mandatory.
No physical traffic ceiling or scientific closure; final delivery remains pending.

2026-10-06T01:13Z ROOT update for ELIGIBLE minicpm-parity-graph: forwarded
258STOP/259GREEN/260archive and full ROOT d385307 preserve unchangeddf. Actual
tiny consumer loads old descriptor after new runner, causing duplicate adapters
and assertion before MLX. New complete filename closure passes both actual
consumer paths under CPU native-load interception; same binary, zero builds.
Separate90min consumer-bound diagnostic keeps full required source authority,
one tiny/no retry and every auxiliary quality/ownership/fixedABBA obligation.
Complete90+20archive/ROOT+110final envelope fits fixed05:05:52Z; no quant/draft
120min contract fits and phase prerequisites remain unresolved. Third STOP needs
ordinary supported replan; fresh exact-tip final source/public qualification follows.

2026-10-06T00:45Z ROOT update for ELIGIBLE minicpm-parity-graph: current
single-storage254/255/256 and full ROOT review0ce44a6 give complete20 ratio
0.998360745181/upper1.023348743892, nominationfalse; source df unchanged.
Owned historical67754 crash/UUID/disassembly plus CPU fake-symbol calibration
measure RTLD_NEXT self-resolution; direct forwarding calls once. Separate
minicpm-cb-forwarded-device-diagnostic consumes one CPU-prepared two-site public
forwarding build,90min read-only +30min independent archive/ROOT before03:05Z.
One tinyA/B, no worker rebuild/fix/retry; conditional full auxiliary quality,
nativeEOS/ownership/fixedABBA before envelopes. Old86/139 immutable. No source
admission, shader-busy/DRAM closure or saturation; both40/allquality/fixed24h/
final90min unchanged. Fresh exact-tip qualification and public delivery follow.

2026-10-06 DSpark campaign preparation: **minicpm-dspark-preparation — ELIGIBLE**
for OPEN minicpm5-m4-agent-v1. Historical exact-qualified df refresh reports
TPOT54.3048ms/E2E1569.0024ms in reports/minicpm-df295dd7-refresh/REPORT.md;
SEED-AUDIT.json binds all9 runtime bytes to new existing-target seed6247.
This nominates read-only preparation of new candidate/no-draft originals,
independent BF16 oracle and fresh complete-consumer/profile evidence only.
It is not measured DSpark headroom, source admission or a speedup claim.
Campaign tasks/minicpm-dspark-preparation.md pins120min, no source edits,
full16case meanings/80primary rows, immutable stack and official BF16 block7.

2026-10-06T06:20Z DSpark preparation independently verified and archived:
**minicpm-dspark-native-bringup — ELIGIBLE** for OPEN minicpm5-m4-agent-v1.
Fresh exact6247 complete-EOS1709.352ms/TPOT60.058ms/TTFT301.313ms,
peak5837574252bytes,415/417 selected full-step hits and zero block hits are
recorded in runs/minicpm-dspark-preparation/RESULT.md and measurement-summary.json.
Repeated target invocation is the measured consumer for native seven-proposal,
eight-row verification; its achievable gain is unknown. This bounded120min,
two-version task admits only correct manually selectable default-OFF support
under the prospective external support SLA, with full ON semantics and both
normalEOS/fixed64 OFF/ON cost datasets. No default-ON or speedup claim.
Main0f2a9cf trusted judges are independently byte-bound and CPU-reviewed;
real-model gate/control/state and eventual public ON/OFF qualification remain
mandatory. Registered direction minicpm-dspark-native-bringup depends on the
closed preparation direction and recorded correctness_baseline floor.

2026-10-06T07:38Z native DSpark outcome and fresh quality direction:
Native bring-up archived FAIL at a68c795; source remains excluded. Block ZH167/171
fails the registered98% bar despite22 state edges and nonregressing full answers.
Two new and one recovered mismatch sites are not a one-site numerical cause.
Normal1566.046177->1189.796791ms and fixed643944.897371->4276.449137ms are
complete rejected-source cost observations, not admitted gain or a ceiling.

**minicpm-dspark-block-parity — ELIGIBLE** for OPEN minicpm5-m4-agent-v1.
Exact archive shows OFF/no-taps, tapped explicit-loop prefill/returned packed taps
and multirow projections/SDPA change together. Separate identical-input OFF T1,
tapped T1 and tapped eight-row controls before one uniform repair. Consult the
model-specific cast parity, runtime normalizer, packed ownership, native
reachability and row-batching recipes; re-establish compiler-factor consumption
or first-divergence preconditions, never import the old timing rejects as wins.
New120min/two-version contract includes unchanged a68 reconstruction and one
repair, with full fresh gate/control/ON16 reviews and both640-output cost studies.
Measured ON normal verify wall50.310075%,draft14.680764%,prefill34.954355% nominates
the actual consumer only, with no physical recoverable-share claim. Strategic
ENABLE can only establish default-OFF selectable support under the unchanged
external SLA. Registered direction depends on the archived native attempt;
clock and prior candidate cap remain unchanged.

2026-10-06T09:56:56.039401Z DSpark admitted-consumer update:

minicpm-dspark-block-parity is TESTED_ENABLE: fresh independent430/433 EN262/ZH168/control0/all22 edges, full16 semantic and640 cost-output reviews; supported exact95f6019 integration/archive581723d. This default-OFF manual support is slower (normal1593.008235->3603.987496ms; fixed3976.495635->13084.131726ms), not a gain.

**minicpm-dspark-residual-profile — ELIGIBLE** for OPEN minicpm5-m4-agent-v1, current path_bringup/floor1.1. Fresh admitted ON normal verify82.099505percent and fixed90.079919percent synchronized wall cost identify the actual consumer for read-only attribution, with no physical recoverable-ceiling claim. Exact95f6019/archived source and new full640/ON16 review binding prerequisite are satisfied prospectively by the revised TASK.120min/zero source candidates, native tooling only, separate local/block/full-step/draft/8row graph scopes and state/host construction measurements. Evidence: runs/minicpm-dspark-block-parity/RESULT.md; campaign memory-review/MANAGER-PARITY-INTEGRATION-PROFILE-REVIEW.json and REMAINING-MEASUREMENT-PLAN.md.

2026-10-06T13:02:40.852736+00:00 — **minicpm-dspark-row-grid-batch — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/current path_bringup/floor1.5. Actual admitted95f verification wall share82.241130percent normal/89.872349percent fixed, already-compiled consumer serially invokes rowwise TG256 packed residual+norm seams;89 logical helpers per step are source topology, not physical launch count or guaranteed recoverable ceiling. Bounded arithmetic-preserving independent-row-grid trial: candidate.py only/two versions/180min prospectively justified by complete960 records, independent60min scheduling. Exact-sourceON five alternating pairs/allpositive/medianpositive/everycase<=1.03 plus independent repeat/full quality/defaultOFF. Evidence: runs/minicpm-dspark-residual-profile/RESULT.md; campaign PAIRED-SOURCE-GAIN-DESIGN.md, TRUSTED-SOURCE-PAIR-TOOLING-REVIEW.json, OWNER-PERFORMANCE-AMENDMENT-20261006.md and OBSERVER-SOURCE-PAIR-COLLECTION-COST-20261006.json. No repeated baseline or physical saturation claim.

2026-10-06T15:31:24Z — **minicpm-dspark-projection-reshape — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/current path_bringup/floor1.2. Next bounded slug minicpm-dspark-batched-m1-projections uses unchanged admitted95f after row-grid STOP/archive7403325f. Fresh base-source80 measured requests expose verification82.089249% inclusive phase wall at3715.523646ms; this is a consumer share, not removable physical headroom. Exact MLX68cf2fdd source folds ordinary contiguous batch reshapes into M8. A padded vector batch with shared weight view is a distinct conditional M1 geometry; actual installed compiled lowering and weighted widths1..8 must be proved within25min, with all padding/copy costs timed. Candidate.py-only/two versions/180min plus60min independent envelope, both fixed all-positive five-pair sets, full worker960/independent320 review and unchanged quality/state/memory/defaultOFF gates. Evidence: campaigns/minicpm5-m4-dspark-24h/memory-review/BATCHED-M1-SOURCE-GEOMETRY-REVIEW-20261006.json; measurement-review/ROW-GRID-TERMINAL-FULL-REVIEW-20261006.json; runs/minicpm-dspark-row-grid-batch/evidence/source-pair.json. No duplicate baseline or source-row-grid redraw.
2026-10-06T17:20:59Z — **minicpm-dspark-draft-graph — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/current path_bringup/floor1.2. Next bounded slug minicpm-dspark-official-draft-graph changes dspark.py only against admitted a84f8e94, byte-identical to measured b98f0229. Current ON draft16.157723percent inclusive wall and normal/fixed64 draft16.113143/21.580771percent nominate the unchanged eager official five-layer proposal body; no physical ceiling is inferred. Public MLX0.31.2 whole-body compilation with explicit moving arrays/returned KV and full7-row head/Markov chain is reuse-first; first25min real-weight/state feasibility,180min/two-version worker plus60min independent fits before23:20:37Z reserve. Both all-positive five-pair sets, full worker960/fresh16/independent320 reviews, current quality/state/resource controls and defaultOFF remain mandatory. Evidence: campaigns/minicpm5-m4-dspark-24h/measurement-review/BATCHED-M1-FRESH-PHASE-COLLECTION-ACCOUNTING-20261006.json; measurement-review/BATCHED-M1-INTEGRATION-ARCHIVE-AUDIT-20261006.json; memory-review/TRUSTED-OFFICIAL-DRAFT-GRAPH-PROSPECTIVE-REVIEW-20261006.json. No new baseline or owner clock extension.

2026-10-06T18:25:03Z — **minicpm-dspark-tapped-prefill-graph — BLOCKED** for
OPEN minicpm5-m4-agent-v1/current path_bringup/floor1.6. This distinct complete
fresh tapped target consumer is unchanged by the active dspark.py-only drafter
task. Current admitted a84/b98 prefill37.489169percent source wall and
normal ON38.317192percent expose a consumer, not a physical ceiling. Prepared
strict draft/review0668beaa propose reuse-first whole MLX target prefill with
explicit moving inputs,84 returned KV arrays, five complete taps, unchanged
untapped OFF/verify/draft/acceptance and both stable source draws/full1280 reviews.
Preserve old numerical-red/factor timing outcomes. Dependency is the active
official draft direction's terminal verification/archive; activation additionally
requires actual admitted tip/fresh cost/quality evidence and the entire120+60min
envelope before23:20:37Z (latest provisional20:20:37Z start). The strict draft's
prospective ELIGIBLE field is not current backlog authority. Evidence:
campaigns/minicpm5-m4-dspark-24h/memory-review/TAPPED-PREFILL-FRONTIER-SPLIT-20261006.md;
memory-review/TAPPED-PREFILL-AND-DELIVERY-PREPARATION-REVIEW-20261006.json. If the
envelope does not fit, retain incomplete search and enter final qualification.

2026-10-06T18:42:36Z — **minicpm-dspark-tapped-prefill-graph — ELIGIBLE**,
superseding the preceding BLOCKED row after canonical event205/main3fc34491.
OPEN minicpm5-m4-agent-v1/path_bringup/floor1.6, actual admitted a84 unchanged;
fresh exact-base80 rows expose prefill37.9334076percent, request1102.463257ms.
Full1280 output/independent/archive review67c7da22 and cost0946f70e bind that
consumer;44.283180min is preceding complete five-job elapsed, not forecast.
The next bounded whole tapped-prefill graph task keeps all84 KV/five taps,
untappedOFF/verify/draft/acceptance, both stable five-pair sets/full1280 reviews,
120min worker plus60min independent and original clocks. New graph must prove
actual real-weight feasibility/parity in first20min; exposure is not a calibrated
physical ceiling. Latest complete-envelope start20:20:37Z; otherwise enter final
qualification and retain untried scope incomplete. Evidence: campaigns/
minicpm5-m4-dspark-24h/measurement-review/OFFICIAL-DRAFT-GRAPH-INDEPENDENT-ARCHIVE-REVIEW-20261006.json;
campaigns/minicpm5-m4-dspark-24h/memory-review/TAPPED-PREFILL-EXACT-SOURCE-COST-PREFLIGHT-20261006.json.

2026-10-06T19:55:15Z — **minicpm-dspark-native-attention — ELIGIBLE** for
OPEN minicpm5-m4-agent-v1/path_bringup/floor1.8, actual admitted a84 unchanged
after tapped-prefill STOP/archive349c379a/event210. Fresh base80 requests expose
verification45.629064percent inclusive wall at1098.266309ms; this is a consumer
share, not attention-only or removable physical headroom. Exact MLX0.31.2
source68cf2fdd requires rows*GQA<=32 for native short-query attention: actual
16:2/head128 widths5..8 select fallback. Terminal b98 width8 retains84 attention
GEMMs. A bounded two-call batch2/head4/zero-stride one-head KV broadcast option
preserves original-offset masks/head order in64 CPU geometry cases; actual
real-weight full-consumer/native lowering/math/state proof remains mandatory.
Candidate.py only/two versions/120min plus60min independent, both complete
all-positive five-pair source draws and worker960/independent320 reviews, all
quality/control/state/memory guards/defaultOFF. Entire envelope ends before
23:20:37Z; latest start20:20:37Z. Evidence: campaign memory-review/
NATIVE-ATTENTION-SELECTOR-PREFLIGHT-20261006.json (40b8f098),
NATIVE-ATTENTION-EXACT-SOURCE-COST-PREFLIGHT-20261006.json (061a1afd),
measurement-review/TAPPED-PREFILL-GRAPH-INDEPENDENT-ARCHIVE-REVIEW-20261006.json
(4b193770). No redraw, backend arithmetic waiver or hardware-ceiling claim.

2026-10-08T01:26Z — **minicpm-astra-os2701-calibration-v2 — ELIGIBLE**,
OPEN minicpm5-m4-agent-v1/correctness_baseline/floor0.2. New complete full40
read-only contract following outcome-blind infrastructure invalidation of
minicpm-astra-os2701-calibration. Evidence: campaign preparation/CONTRACT-DEFECT-OUTCOME-BLIND-DECISION.json and PROSPECTIVE-TASK-COMPILE-AUDIT.json.
Same df22 source, OS27.0.1 material mismatch, full quality/control/canonical32
and1280 occurrence review,90min bounded, no statistical redraw/pooling/shortening.
No source gain or final qualification claim; old immutable evidence preserved.

2026-10-08 owner-confirmed renewal — **minicpm-astra-renewal-tapped-consumer-dispatch-diagnostic — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.8. Exact qualified df22,45min unchanged complete tapped consumer/native reachability diagnostic; actual16request census and fixed20observer OFF/ON arms, no packing/source gain. Existing profile verify12/7 envelopes895.763/570.526ms are altered-schedule attribution, physical recoverable lower bound0/upper UNKNOWN. Parent MSL worker40+independent40 stable gain FAIL retained; unchanged rerun prohibited. Qualified seed archivee7647aac, green receipt216a3628, validOS2701A/A c7ad6a00 reused by exactsource. New hardend2026-10-09T00:51:03Z and170min final reserve bound in successor OWNER-WINDOW.json. Source packing draft remains phase2.3 BLOCKED until genuine phase1 evidence/disposition. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/OBJECTIVE.md; parent/preparation/next-direction-review/TASK-REVIEW.md (parent=campaigns/minicpm5-m4-astra-12h-20261008).

2026-10-08T11:45Z — **minicpm-astra-renewal-drafter-ffn-graph — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.2. Exactdf22 source-bound profile-consumers-input-ready b418c24f reaches all5 drafter post-norm/FFN boundaries on12/7 proposals (60/35 sites), hidden[1,7,2048]; these altered-schedule envelopes establish reachability, production recoverable lower0/physical shareUNKNOWN. One distinct stateless post-attention norm–three-native-BF16-projections–activation–residual compilation, excluding bidirectional attention/KV, head and Markov; no packed-M7 or whole-draft redraw. First25min complete Drafter.propose census must prove positive recovery before source edits; otherwise STOP. Reviewed120min one-candidate dspark.py-only worker plus65min independent full40 and adoption fits original sourcecutoff22:01:03Z;170min finalreserve unchanged. Both full40 stable-positive rules, all quality/control/state/memory/32canonical+1280occurrence meanings and defaultOFF remain mandatory. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/preparation/phase1-next-review/TASK-REVIEW.md; REPLAN-AFTER-TAPPED-DIAGNOSTIC.md; preparation/phase1-next-review/DISPATCH-FORECAST.json. Diagnostic archived77cd1333 STOP with qualified correctness but biased observer; no source headroom inferred from it.

2026-10-08T12:22Z — **minicpm-astra-renewal-drafter-ffn-graph — TESTED_STOP nomination / TESTED_FAIL independent admission**. Archiveac7b1b50 preserves fixed20 complete-proposal R0.9990635601/upper1.0004574801, unchangeddf22 tree, all624 state/logit/proposal matches. No stable nomination; CPU semantic refusal is honest and expected, no source admission. Reopen only for separately demonstrated compiler/source precondition change, never unchanged redraw. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/REPLAN-AFTER-FFN-SCREEN.md.

2026-10-08T12:22Z — **minicpm-astra-renewal-target-eval-roots — ELIGIBLE** for OPEN minicpm5-m4-agent-v1/path_bringup/floor1.1 after native third-STOP replan. Exactdf22 tapped Session.verify_top1 already publishes84 full native K/V arrays; getter roots construct11844 source-level prefix views across141/142 actual calls. Production recoverable lower0/physical shareUNKNOWN; view count is not dispatch/copy cost. One engine.py-only root-expression change, preserving single eval/readback/all state/fresh prefill/defaultOFF. First25min fixed20 complete142-call consumer screen with resident official drafter must prove R<1/U<1 and all state/guard checks before edits. Then unchanged fullworker40+independent40, all meanings/quality/control/resource;120+65min must fit22:01:03Z cutoff,170min finalreserve intact. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/preparation/after-ffn-options/TASK-REVIEW.md and REPLAN-AFTER-FFN-SCREEN.md. No observer redraw, phase advancement or inherited saving.

2026-10-08T13:17Z — **minicpm-astra-renewal-target-eval-roots — PARKED / incomplete**. Archive1ca3d786 retains11 complete arms and one partial at the fixed25-minute cutoff; empty bookkeeping b8552b7d has the exactdf22 tree. No complete effect estimate or nominated source. Independent contract/guard/smoke PASS, missing fresh semantic receipt refused. Reopen only after an independently audited pinned ready helper, complete ownership/retention/reducer checks, realistic full-chain budget and reviewed new fixed20 task committed before old performance inspection; exclude the entire old partial study regardless of unseen values. No continuation/pooling/redraw/calibration. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/preparation/eval-root-budget-review/TERMINAL-ADOPTION.md and REVIEW.md. Same direction history/counters remain; broad coverage incomplete.

2026-10-08T14:35Z — **minicpm-astra-renewal-target-eval-roots — ELIGIBLE on supported reopening**. New evidence f29ef82e supplies audited exact prepared helpers, full descriptor/paging/cleanup/finalization checks and22 independent CPU tests. New slug minicpm-astra-target-eval-roots-prepared uses SAME direction/floor1.1/source df22, a fresh complete fixed20/142 census and unchanged full40+independent40 admission; old partial draw entirely excluded before effect inspection.35min screen,195min complete chain, latest18:46:03Z, original reserve/deadlines. Evidence: campaigns/minicpm5-m4-astra-renewal-20261008/REPLAN-AFTER-EVAL-ROOTS.md and preparation/eval-root-ready/TASK-REVIEW.json. No unchanged failed-effect redraw or source claim.

2026-10-09 stage02: **qwen-engine-seed-calibration — ELIGIBLE**, OPEN cell
qwen3-06b-m4-bf16-realqa-v1, floor0.2. Accepted async-prefix source d7706768
has no fresh calibration; old df22 calibration and84ab mode=qualify are different
conditions. One full40 worker plus independent full40 and bounded current
consumer profile, zero source edits. Current recoverable time is unknown.
Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/BOOTSTRAP.json,
preparation/INDEPENDENT-STARTUP-REVIEW.json and tasks/qwen-engine-seed-calibration.md
under that campaign. This new-stage authority preserves all stage01 failures.

2026-10-09T16:52Z stage02: **qwen-engine-seed-calibration — TESTED_STOP / calibration supported**, both full40 and3840 joins green; source unchanged. **qwen-engine-selected-schedule-diagnostic — ELIGIBLE**, OPEN realqa cell, path_bringup/floor1.1 after phase0 record. Actual selected LazyPrefillSession differs from observer's MlxSession; compare execution lookahead and graph-only lookahead with all roots, full KV, EOS and cleanup charged. Removable lower bound0 / upper unknown; diagnose before source. Two fixed task-local forms, complete state/answer checks, each one prospective40-arm native study plus canonical qualification and independent full40;75worker+35verification minutes (prospective revision of unissued draft for two-form correctness cost). Existing failed directions remain excluded. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/preparation/ENGINE-DESIGN-OPTIONS.md and CALIBRATION-TERMINAL-AUDIT.json.

2026-10-09T17:44Z stage02 — **qwen-engine-selected-schedule-diagnostic — TESTED_STOP**;
both frozen native forms fail TTFT despite graph-only stable0.8235percent completion
gain. **qwen-engine-decode-only-schedule — ELIGIBLE**, OPEN realqa cell/path_bringup/
floor1.1, existing device-feedback direction with supported reopening. Preserve
native prefill_top1/first yield before any successor, overlap only later decode.
Physical recoverable lower0/upperUNKNOWN; source-distinct complete native40 screen
must pass before production edits. Oneform75+35minutes plus80final qualification,
latest dispatch17:50Z, sourcecutoff21:16:22Z. No old sample reuse or source admission
from native timing. Evidence: stage02 preparation/DECODE-ONLY-SCHEDULE-OPTIONS.md,
SELECTED-SCHEDULE-WORKER-AUDIT.json and SELECTED-SCHEDULE-TERMINAL-AUDIT.json.

2026-10-09T18:17Z stage02 — **qwen-engine-decode-only-schedule — TESTED_STOP
nomination / TESTED_FAIL independent binding**, archive5e63c0fa, unchangedd770.
**qwen-engine-yield-before-submit — ELIGIBLE after replan**, same device-feedback
direction, OPEN realqa/path_bringup/floor1.1. Frozen prior code delays current
visible delivery until successor submission; measured first decode gaps grow
while EOS gaps shrink. New form yields current first and submits on resume,
preserving EOS/full request boundaries and ownership. Removable physical share
unknown; new full40 all-guard nomination before edits.65+20minutes and80final
reserve, latest18:25Z. Evidence: stage02 REPLAN-AFTER-DECODE-ONLY.md and
preparation/DECODE-ONLY-TERMINAL-AUDIT.json. No unchanged redraw or guard change.

2026-10-09T18:46Z stage02 — qwen-engine-yield-before-submit PARKED / production verification incomplete. Prepared recovery qwen-engine-yield-prepared-recovery ELIGIBLE for OPEN realqa/path_bringup/floor1.1 only after supported reopening with new per-resume observer CPU proof. Exact archived source, completed native nomination reused without redraw, fresh complete production checks and all three HTTP40 draws.45worker+20independent+80final minutes, latest18:50Z; original clocks/counters fixed. Evidence: stage02 REPLAN-YIELD-PREPARED-RECOVERY.md and preparation/yield-recovery/REVIEW.json.

2026-10-09T19:28Z stage02 — qwen-engine-yield-prepared-recovery TESTED_FAIL, failed confirmation retained without redraw. **qwen-engine-final-source-qualification — ELIGIBLE**, OPEN realqa cell/path_bringup/floor1.8. Mandatory read-only qualification of unchangedd770 accepted LazyPrefillSession/API and complete closure; no recoverable-share or gain claim. One worker40 plus independent40,45+35minutes, latest19:56:22Z reservation before21:16:22Z. All source attempts archived; no further source task. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/FINAL-SOURCE-DECISION.md.

2026-10-09T20:05Z stage02 — qwen-engine-final-source-qualification TESTED_STOP/PASS, both exact-head authorities archived. No further source task: final accepted d770 unchanged; finalization at original 21:16:22Z remains pending. 12 directions and 37 relevant recipe entries unresolved, not saturation; no unchanged failed pair may be redrawn. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/REPLAN-FINAL-SOURCE-CLOSEOUT.md.

2026-10-09T21:16:33Z stage02 — Fixed-window campaign is terminal stopped_incomplete; no further dispatch is authorized within it. The 12 unresolved directions and 37 relevant recipe entries remain recorded with prior evidence and reopen conditions. This resource closeout does not make them tested or scientifically closed. Any future task needs an authorized campaign/window and fresh prospective binding; no unchanged failed pair redraw. Evidence: campaigns/qwen3-m4-engine-8h-20261009-s02/SEARCH-REPORT.md.

## 2026-11-03 owner — M4 wavefront reopen, re-costed on measurement

2026-11-04 — **minicpm5-wf-int8-mlp — STOP. The direction is closed, not
parked.** The 15:30Z entry below closed it *on the candidate* and left a reopen
trigger ("a program whose free-running output is readable"). That trigger stays
open in principle and is now known to have **no reachable path on this model**,
because each of the three escapes from int8 per-channel is blocked by a separate
measurement and together they close the ring. This entry records the ring; it
does not retract anything below.

```
         fp16 does not fit                      probe-3, measured: +4916.8 MB wired
                 |
                 v
        must quantize to fit
                 |
      +----------+-----------+
      |          |           |
      v          v           v
  affine Q4   per-block    int8 per-channel
  group-64    int8/int4    (the only survivor)
      |          |           |
  not          falls off   3.5x the budget;
  expressible  the ANE     the real program
  in Core ML   (0.7 TF/s)  returns non-language
```

1. **Community affine Q4/group-64 weights do not open it** — screened, not
   assumed. **Provenance: this is a 2026-11-04 desk screen** against the lessons
   ledger and the published model cards; it has **no probe of its own**, and
   nothing below was measured by downloading these files. Stated that way so a
   later reader does not mistake it for a run. Published MLX quantizations of
   this checkpoint exist
   (`abenzerps/MiniCPM5-2B-MLX-8bit`, affine 8-bit group-64, 2.5 GB; and
   `MiniCPM5-2B-MLX-4bit`, affine 4-bit group-64, 1.4 GB; both from base
   `openbmb/MiniCPM5-2B` at revision `3497c460`). Three independent reasons they
   are not a fix, recorded so the screen is not re-run. (a) **Core ML has no
   weight format that expresses affine group-64** (lessons ledger L4, `measured`;
   ANEMLL reports the same limitation), so consuming one on the ANE means
   dequantize to fp16 and re-quantize into a Core ML format — which is exactly
   the step that produced the broken program in probe-7. They change the starting
   point, not the ending one. (b) They are **GPU weights for MLX, not Core ML
   programs**, so they address footprint on the GPU lane rather than wired ANE
   program residency, which is what probe-3 measured as binding. (c) They are a
   **different base revision** (`3497c460`) than the frozen target
   (`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, pinned at
   `enginetailor/models/minicpm/contract.py:9`),
   so adopting one invalidates the frozen oracle, the 16-case reference
   trajectories and both gate layers. **That is a new target, not a fix.**
2. **Per-block formats fall off the ANE and are less accurate, not more**
   (L5, `measured`): `constexpr_blockwise_shift_scale` with per-block int8 or
   uint4 is not placed on the ANE and drops to 0.7 TF/s at T=512. Falling off the
   ANE removes the premise of the wavefront. And the trade is not a trade —
   against a GPU-derived budget of 2.5e-3 rel-RMSE at T=512: FP16 4.3e-4 (0.17x,
   on ANE), int8 per-channel 8.7e-3 (3.5x, on ANE), int8 per-block-64 1.06e-2
   (4.2x, **off**), int8 per-block-32 1.03e-2 (4.1x, **off**), LUT6 2.3e-2 (9.2x,
   on ANE), uint4 per-block-32 6.0e-2 (24x, **off**), LUT4 9.0e-2 (36x, on ANE).
   **Only FP16 meets the budget.** Compressed formats are *faster* than FP16
   (int8 per-channel 8.11, LUT6 8.58, LUT4 8.99 against FP16's 5.03 TF/s), so
   speed was never the obstacle. Measured on the M1 Pro at Clef's 4096/12288 MLP
   shape, not on MiniCPM5's 2048/6144 — stated as such.
3. **int8 per-channel is the only survivor and it is broken** — probe-7, below.

**Reopening therefore requires new evidence of a kind no measurement here
supplies**, not another candidate: either a Core ML weight format that did not
exist when L4/L5 were measured, or a diagnosis showing probe-7's non-language
output is a fixable fusion/scale bug rather than the accuracy the table predicts
(3.5x budget). Neither is in hand. **Until one is, do not spend a candidate
here.** The 44.7 MB/program intercept means even a perfect compression schedule
wires 1.83 GiB for 42 programs, so this is a model-level stop on MiniCPM5-2B,
not a statement about the wavefront strategy — the strategy merged at +12.43% on
Jev's 24 layers. Write-up `wasabi/experiments/ane-failed-cases/int8-quantization-closed.md`;
evidence `runs/minicpm5-wf-probe-{3,4,5,6,7}/RESULT.md` and the private `graft`
Apple ANE lessons ledger (L4, L5).

2026-11-03T13:30Z — **minicpm5-wf-prefill-transfer — PARKED, reopen trigger
re-costed** (was: a footprint design fitting the 12 GiB process cap). probe-3
measured what probe-2 bounded, and the bound was wrong in both directions. Task
`phys_footprint` for 42 resident ANE MLP programs is **373.44 MB**, 0.123 of the
2.954 GiB compiled bound, so the per-process cap never was the binding
constraint. The weights land in system **wired** memory instead: +4916.8 MB,
free pages 1771.9 -> 78.6 MB on the 16.00 GiB machine, with ANE daemon RSS
unchanged (-3.4 MB) and swapouts flat. Wired memory cannot be swapped,
compressed, or split across processes, so the prize (measured prefill -34.25% /
-31.72%, ANE lane worth ~36% / ~33% like-for-like) is blocked by physical RAM
rather than by a cap a process split could dodge. Any reopen must shrink the
programs themselves, and the per-layer target is **117 MB wired per program**,
not 75.5 MB compiled. Four candidate levers, none measured: int8 or palettized
MLP weights (needs its own numerics pass — the FP16 program is rel-RMSE 7.3e-4
vs the FP64 oracle against the GPU BF16 path's 4.3e-3, so there is headroom to
spend), **k-resident swap-in schedule — EXCLUDED by probe-3's own load timing**
(the footprint of a load is cheap, 7.1 MB across 42, but the *wall time* is not:
`load_s` totals 18.0 s, which is 10.3x the entire 1749.7 ms wavefront prefill.
A k=21 schedule pays 21 loads = 9.0 s per prefill to save 0.9 s, so prefill goes
to +303.9% against production instead of -34.3%. Every smaller k is worse. An
earlier revision of this entry called the schedule "arithmetically possible" by
reading the footprint delta and not the clock; that was wrong and probe-3's own
rows refute it), one dynamic-weight program, or fewer wavefront layers chosen by
measured per-layer benefit. The per-layer predict
cost is now known to be uniform (median 10.65 ms, no layer-index trend), so the
last lever cannot pick layers by cost and must pick them by dependency position.
Evidence runs/minicpm5-wf-probe-3/.

2026-11-03T15:30Z — **minicpm5-wf-int8-mlp — CLOSED ON THE CANDIDATE, NOT THE
GATE** (probe-7; supersedes both entries below on the question of what blocks
this direction). Every entry below says the direction is blocked on an owner
gate decision. That is **retracted**. The owner made the decision — amend per
option D — and chose to measure the real path's semantics first. The real
42-program int8 ANE wavefront, free-running to text, produces **non-language
output on both long cells**:

```
retrieve-en-exception (T=2029)
  baseline   {"exception_id": "R19A", "owner": "Mira",
              "retention": "30 days",
              "unblock_condition": "checksum validation passes"}
  wavefront  30)040p"asspress(vP"", ( only          (14 tokens)

retrieve-zh-exception (T=2032)
  baseline   唯一的阻塞项由 owner Mira 负责,在恢复快照并通过校验和验证后可继续。
  wavefront  ractable minimum.find玺否<FFFD> Heller unlруг-EC...  (88 tokens)
```

Required facts preserved: **0 of 2**, against a grading rule fixed before the
numbers. `gpu_k2` — the same K=2 split with the MLP on the GPU — is
**token-identical to baseline on all 16 cases**, so the fault is the int8 ANE
MLP program and nothing else. Reproduced token-identically; greedy decode.

**The optimism in the entries below is withdrawn.** probe-4 §4's "zero factual
errors in 16 cases, two answers more correct than the frozen oracle" was MLX
quantize-dequantize with the forward path on the **GPU**. It does not describe
what the ANE computes, and it was the basis for calling this direction merely
gate-blocked. The −32.53% prefill gain prices a configuration whose output is
unusable; it was not mismeasured, it is unshippable.

The gate amendment landed anyway, on probe-4's evidence, and would reject this
candidate on its first case — the layer working correctly. Also measured: the
lever is length-gated as claimed, verified per token (only 2 of 16 cases exceed
T=1024; all 14 short cases bit-identical across all three arms), so the real
int8 path can only ever change two of the 16 answers.

**Reopen requires a program whose free-running output is readable.** Diagnose
whether the 2^8 input scale plus int8 per-channel weights overflow or underflow
the ANE accumulation on this 2048-6144-2048 shape, or whether the `conv_gate`
fusion path misbehaves under quantization. Neither is diagnosed. Semantics get
re-measured before any timing. Evidence runs/minicpm5-wf-probe-7/.

2026-11-03T23:10Z — **minicpm5-wf-int8-mlp-residency — MEASURED END TO END,
BLOCKED ON AN OWNER GATE DECISION** (probe-5; supersedes the 22:40Z entry
below, whose projected gain was wrong; **its "blocked on the gate" framing is
in turn superseded by the 15:30Z entry above**). The residency falsifier that
closed probe-2 and probe-3 is **cleared**: 42 per-layer int8 programs and the
MLX engine hold in one process on the 16 GiB M4 with **zero swapouts**, and the
wavefront runs.

| requirement | status | evidence |
|---|---|---|
| ANE/GPU overlap on M4 | YES | probe-2, reconfirmed in probe-5 (5.47 ms residual attention wait over 83 predicts) |
| 42 int8 programs hold resident | **YES, zero swapouts**, by compressing 2.130 GiB | probe-5 §1 |
| end-to-end prefill gain | **1767.9 vs 2620.2 ms, −32.53%** | probe-5 §3, `retrieve-en-exception` |
| registered gate | **FAIL 427/433**, two Chinese tokens | probe-4 §4 |

**The −40.15% projection in the entry below is retracted.** A one-program int8
control decomposes the 175 ms miss, both terms measured:

```
precision, int8 vs fp16 at one program   -10.67%   (probe-2's 1033.3 -> 923.0 ms)
rotation, 42 programs vs one at int8     + 6.82%   (923.0 -> 986.0 ms)
net vs probe-2's fp16 single-program lane + 1.04%
```

Two independent errors in the projection. The single-layer A/B advantage
(15.2%, disjoint distributions) shrinks to 10.67% in context, and **rotation
was never priced at all** — probe-4 carried a single-layer predict into a
schedule that had itself been measured with a single hot program, so 42
distinct programs appear in neither term. Rotation costs more than precision
buys, so a real int8 engine's ANE lane is marginally *slower* than probe-2's
fp16 stand-in.

Next engineering question, if the gate opens: the +6.82%. Only the 42-program
run drives `stored_in_compressor` (+2.130 GiB where a one-program control moves
it by zero), so decompression inside the predict is the mechanism candidate.
Correlation plus a plausible mechanism, not causation. The direct test is to
lower the MLX cache limit so 42 programs have uncompressed room and re-run; if
the mechanism holds, −32.53% moves toward the control's −36.04%.

Two things probe-5 retracted, both mine. The **free-page abort floor** in its
own first attempt, breached by the engine alone before any program loaded —
free pages are not headroom on macOS, the same two-ledger error as the 4.12 GiB
criterion below. And **probe-2's attribution** of the wavefront KV divergence
to stand-in weights: with each layer on its own weights the divergence is the
same magnitude (logits max abs 24.10 vs 29.3), so it belongs to the ANE MLP
path, which is exactly the transfer risk probe-4's "Not claimed" flagged.

Decision material unchanged: `runs/minicpm5-wf-probe-4/INT8-DECISION.md`. Not
my call, no recommendation attached. `int8_down` passes the gate and does not
fit; `int8_all` fits and fails the gate. Nothing merges until that is decided.

2026-11-03T22:40Z — **minicpm5-wf-int8-mlp-residency — OPEN, BLOCKED ON AN
OWNER GATE DECISION** (probe-4 measured it; supersedes the ELIGIBLE entry below,
whose fit arithmetic was wrong and is retracted). Four requirements, three
measured favourable and one standing:

| requirement | status | evidence |
|---|---|---|
| ANE/GPU overlap exists on M4 | YES | probe-2: 83 ANE predicts per cell, 2.85 / 1.96 ms total residual attention wait |
| 42 int8 programs fit | 80.5 MB wired per program, **3.301 GiB** for 42 | probe-4 §1, median of increments, cross-checks probe-3 within 0.7% |
| int8 predict not slower than fp16 | **15% FASTER**, 8.174 vs 9.637 ms median, n=60 each, distributions disjoint (fp16 min 9.24 > int8 max 8.65) | probe-4 §5 |
| registered gate | **FAIL 427/433**, two Chinese tokens | probe-4 §4 |

Carrying the measured int8 predict into probe-2's measured schedule:
en 1749.7 -> **1592.8 ms** (-40.15% vs 2661.2 production), zh 1811.0 ->
**1650.4 ms** (-37.78% vs 2652.5). Arithmetic on two measured quantities, not an
end-to-end run; the end-to-end run is the open task.

The blocker is not precision in the op-level sense. Free-running greedy
generation read against each case's rubric finds **zero factual errors** in
`int8_all`'s 16 cases and **two cases where int8 is more correct than the frozen
oracle** (`code-zh-review` produces the counterexample the rubric asks for and
the oracle does not; `retrieve-zh-table` preserves owners the oracle drops).
Meanwhile the arm that *passes* the gate (`int8_down`, 431/433) carries the only
real rubric violation, a dropped follow-up, which teacher-forced top-1 cannot
see because every step is fed the frozen correct token. On this corpus the two
judgements are inverted. `int8_down` is also the arm that does **not** fit
(4.280 GiB), so the fitting arm and the gate-passing arm are different arms.

Decision material: `runs/minicpm5-wf-probe-4/INT8-DECISION.md`. Not my call, and
no recommendation is attached. Until it is made, int8 produces residency and
timing evidence only; nothing merges.

Also retracted here: the **4.12 GiB headroom** figure below. It subtracted a
1.75 GiB system page count from a 10.13 GiB MLX allocator peak, two different
ledgers never measured together, which is the exact error probe-3's receipt
refuses to commit. Same-ledger observation that does exist: probe-2 saw wired go
2.15 -> 4.55 GiB with **one** program resident and free fall to 1.09 GiB. The
retraction does not change the `down_only` exclusion, which fails the op-level
filter independently.

2026-11-03T14:05Z — ~~**minicpm5-wf-int8-mlp-residency — ELIGIBLE**~~
**RETRACTED, see the entry above.** The projection was 58.5 MB wired per program
and 2.40 GiB for 42, against a 4.12 GiB headroom. Measured: 80.5 MB and
3.301 GiB, and the headroom figure mixed ledgers. The open question it named —
whether the 1.626x wired overhead scales with weight size or is a fixed
per-program cost — **is answered and it is mostly fixed**:
`wired_per_program ~= 0.994 x weight_MB + 44.7 MB` fitted across both precisions,
so 42 programs wire 1.83 GiB even at zero weight bytes. That bounds every
weight-compression lever on this direction, int8 included. Evidence
runs/minicpm5-wf-probe-4/RESULT.md §1.

2026-11-03T13:30Z — **bench-context-baseline-is-dispatch-base-not-rollback —
BACKLOG** (owner downgrade of task #112's second half; the first half, candidate
footprint rejecting rather than voiding, shipped as #114). `bench_context` builds
its baseline arm from the task's `.task-base`, which is the dispatch base, not
the path a rollback would restore. On the lastrow probe that arm measured
**7.837 GB** against the candidate's 3.403 GB and stock MLX's 3.274 GB, and it
is the sole source of block contamination: within one block the two light arms
agreed within 0.2 ms (candidate 66.719 / 66.553, mlx 67.487 / 66.883) while the
heavy arm swung 6.7 ms and twin-minus-baseline, the same process running the same
code, read -9.575 then -0.645 ms. Not fixed now, for two measured reasons.
First, `5e51e7b30` is **not** a clean rollback: measured at 7.837 GB, identical
to `.task-base`, because the wavefront band path (WAVEFRONT_T_MAX 16384,
STOCK_T_MAX 6144, PAD 8192, K 2) is already in it, so no commit swap removes the
weight. Second, `Arm.__init__` (bench_context.py:339) builds every arm's child
env from the shared parent, so `ENGINETAILOR_WAVEFRONT=0` cannot be applied to
one arm. The right shape is a separate optional `--rollback-ref` defaulting to
`.task-base`, which keeps the immutability two readers depend on
(bench_dspark_pair.py:46,48,53) and leaves the other five
(clef_flash/gate.py:170, clef_flash/explore_gate.py:69, qwen_image21/gate.py:222,
mlx/bench_realqa.py:111, gate_agent_text.py:53, bench_context.py:556) untouched.
Only two targets are affected (qwen3-06b-m4-bf16-ctx, qwen3-06b-m1pro-bf16-ctx).
ELIGIBLE when a real candidate needs a paired verdict at 16384; until then the
cheaper apparatus is a two-arm paired bench reusing `rank_stats.py`, since the
heavy arm has no role in a candidate-vs-stock comparison. Evidence:
runs/lastrow-verdict/ on owner/bench-arm-residency-m4 (five contaminated blocks
across two baseline refs, preserved as stdout-taskbase-baseline.log and
stdout-rollback-baseline.log).
