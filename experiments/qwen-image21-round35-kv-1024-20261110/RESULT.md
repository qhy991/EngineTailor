# Round 35 RESULT — text-K/V 缓存 KEEP 的 1024² 档覆盖（round-32 未覆盖清单第 1 条）

Issue: #282（第 35 轮自选 bounded 方向）。方向登记：#282 comment（2026-11-10）。
计划与 falsifier：`PLAN.md`。套件：`run_round35.py`；分析：`analysis.txt`
（`analyze_round35.py` 输出）；双轴 timeline：`timeline_round35.png`
（`timeline_round35.py` + `r35_common.py`；before = round-2 B2 / after =
round-2 A2，最干净的一对）。

## 0. 结论

**覆盖轮 verdict = 值门未达（STOP for the value claim at 1024²），机制与
peak 双成立，parity 位级干净；引擎零改动、512² KEEP 原样不动。**

- **F1 parity PASS**：ANE-admitted 臂（W miss+store / A1 A2 hit / B1 B2
  recompute）2 请求 × 4 臂 + W 全部逐字节一致（`1f0f66d9…` /
  `017116de…`），**max|Δp| = 0 ≤ 0.035**——1024² 档「命中 ≡ 重算」位级
  由构造保证首次实测成立，KV 变量本身干净。
- **F2 peak 双门 PASS**：A 臂 5.70/5.70 GiB、B 臂 6.24/6.24 GiB（两窗
  各自逐请求全等），B−A = **−0.54 GiB**（≥0.30 显现门过，且 ≡ round-30
  per-request 锚 5.70）——1024² 档会话级 peak 收益复证。
- **F3 值门未达**：long 命中配对 e2e = −3.89 s（**−0.68%**，门 ≥1%）；
  窗间变号（窗1 hit +13.88 s 慢 / 窗2 hit −21.67 s 快）——**跨窗噪声带
  ±~20 s（±1.8%）大于分辨率无关的绝对节省 ~10 s（~0.9%）**，时间收益在
  本档、本协议下不可分辨。相位归因 text 侧节省真实（text_cache
  10.01/9.30 s → 0.000 s、KV 读盘 0.65–0.81 s ≤1.5 门）；comp 档纯噪声
  （+1.02% 反号）。
- **F4 红线/判窗**：臂前 swap 预检全部通过（797–1756 MB）；首窗 reversed
  半窗被环境事件污染（16:02 起兄弟线把整机 swap 推过 8 GB，B2 步墙
  18→46–53 s 递增、Δswapouts 12.4M；A2 同型 6.9M 且 **ANE 内存门翻转 =
  disabled**）→ 按预注册递增判据**首窗 B2/A2 作废**（证据 *.voided.*
  存档），平静窗 round-2（16:54–17:32，B2 1068.2 s / A2 1051.2 s，
  Δswapouts 58.6k/76.0k）复跑补齐 ABBA。

**跨时代公共发现（锚事件闭环，实测）**：作废 A2 的 GPU-only 渲染
sha256 = `5b86812c46ab37a0…`，**逐字节命中 round-18 L1 1024² 冻结锚**——
① GPU 数值线自 round-18 零漂移（prefetch-on / encode-cache / KV 缓存
全程位保）；② `qwen_image_loop` 驱动 ≡ 当年 CLI 前端在 1024² 位级等价；
③ ANE-admitted 线 ≠ GPU 线拿到首个 1024² 端到端实测（即 d86a79a3 质量
让步在本档的成像级证据）。ANE=0 独立探针因 dyld 环境剥离夭折
（round-25b 同款坑），本已由 A2void 锚命中替代。

## 1. 状态确认（本轮开头核验）

- 第 34 轮（#275）：MEASURED STOP 收档；归档 PR #279 已合入。
- 第 33 轮（#274）：8-bit markov_w2 提名；PR #278 已合入。
- mlx-lm 横评（#267）：PR #271 已合入（shipped e2e 快 9.5%，优势全在
  prefill）。
- qwen-image 线：第 32 轮（#265）KEEP 收档；归档 PR #266 已合入。本轮
  二进制 = round-32 同一构建（apxinf-metal `027665dc` = main
  `27335c4c` + 驱动；引擎语义零改动，跨轮可比）。
- 口径申报（「swap 干净」字面不可达 → 保留臂 + 步墙漂移判窗 + churn
  台账）：owner 尚未裁定；本轮沿用。8 GB 红线：臂前预检全过；首窗
  B2/A2 臂**内**环境越线 → 作废臂（非字面红线违规，如实入账）。

## 2. 方向与机制

backlog 其余项全部 TESTED_STOP / PARKED（owner 点单）/ BLOCKED → 沿用
round-32 未覆盖清单第一名「1328²/1024²」的标准高档 **1024×1024**
（1328² 单请求 ~21 min 且 round-11 注「非实际需求，可选」，与 LRU 多条目
e2e、真·冷读一起留在清单；1328² 半由兄弟线
bounded-direction-35-646d69990b74 并行承接，见 §7）。

机制回顾：round-30 KEEP 的跨请求 DiT text-K/V 缓存（默认开）此前只在
512² 实测。缓存字节只随 prompt（与分辨率无关），命中 ≡ 重算位级由构造
保证；1024² 档 DiT 跑 4096 image tokens（4×512²），交叉注意以 4× query
消费同一 K/V 字节——位级 parity 在该档是新证据。每命中**绝对**节省与
分辨率无关（text_cache 重算 ~9.3–10.0 s + encode 读 ~0.7 s vs KV 读盘
~0.65–0.81 s，净 ~9–10 s），相对收益随档摊薄（e2e ~1100 s → ~0.9%）；
peak 收益（命中请求不实例化 prompt states）在 returning-user 形态会话级
显现。

形态沿用 round-32 returning-user 全命中会话，@1024²：r1 long-zh s44、
r2 comp-en s42（40 步、step-cache 0.25、ANE 开、其余 shipped 默认）。
A 臂 KV on（预热目录 APFS clone 分发）；B 臂 KV off = 精确 legacy 路径
（`APXINF_QWEN_IMAGE_TEXT_KV_CACHE=0` + 预热 encode 目录）。配对变量
只有 KV 缓存一层（首窗 A2 被内存门翻转到 GPU-only → 配对对称性破坏，
该臂作废；见 §4）。

## 3. 测量（fresh process × 双 Metal 锁 × ABBA × 串行 × 两窗）

各臂 = 一个 fresh 进程跑同一 2 请求全命中会话；双锁
（orchestrate.lock_run）；臂间 45 s 排空；逐臂 swapouts/pageouts/peak
台账；`APXINF_QWEN_IMAGE_TIMING=1`。

**窗 1（13:17–13:46 W；A1 14:34–14:57；B1 15:15–15:32；B2 15:33–16:16；
A2 16:24–16:53）**：W（预热，未测量，miss+store，r1 encode 17.705 s +
text_cache 12.810 s + store 2.218 s/1.066 GB、r2 text_cache 0.384 s，
per-request peak 6.24 GiB）。四臂读数与相位见 `analysis.txt`；B2/A2 被
污染作废（§4、§7）。A1/B1（干净半窗）：

| 请求 | A1(on) | B1(off) | 相位归因（A−B） |
|---|---:|---:|---|
| r1 long | 593.02 | 579.14 | text 侧 −10.0 s（text_cache→0）、denoise +14.5 s（环境）、step_prepare +2.4 s |
| r2 comp | 513.66 | 508.09 | text 侧 −0.3 s、denoise +5.4 s（环境） |
| 序列 | 1106.69 | 1087.23 | +19.46 s（hit 慢，窗 1 热窗） |

**窗 2 / round-2（16:54–17:32，平静窗复跑 reversed 对）**：

| 请求 | A2(on) | B2(off) | 相位归因 |
|---|---:|---:|---|
| r1 long | 546.52 | 568.19 | text 侧 −9.3 s、denoise −14.1 s（hit 快） |
| r2 comp | 504.70 | 499.96 | text 侧 −0.3 s、denoise +3.7 s |
| 序列 | **1051.22** | **1068.16** | **−16.93 s（−1.59%，hit 快）** |

**ABBA 汇总（跨两窗，作废臂剔除）**：A 簇 1106.69/1051.22（均 1078.96）、
B 簇 1087.23/1068.16（均 1077.69）；long 命中配对 −3.89 s（−0.68%）、
序列 −1.27 s（−0.12%）。**窗间变号**（+19.46 / −16.93）= 跨窗噪声带
±~20 s 的直接读数。KV 读盘族：0.65–0.81 s（long）/ 0.02–0.04 s
（comp，页缓存暖）≤1.5 s 门。

**资源**：干净臂 Δswapouts 58.6k–156k（环境性 churn，修订口径）；作废臂
12.4M/6.9M（污染事件）。步墙漂移比：干净臂 0.998–1.033 平坦；作废 B2
r1 0.867（后半更慢 = 递增污染签名）、A2 r1 0.509（重度）。A2 首窗
per-request peak 6.95 GiB 为污染下分配器膨胀读数（干净 A 臂 5.70 ≡
round-30 锚，B 臂 6.24 ≡ 512² miss 锚）。

## 4. Parity（42/42、max|Δp| ≤ 0.035 的 round-25b 映射）

位级类候选（引擎零改动，唯一变量 = K/V 字节来源；round-30 tip 核对
text 路径恒 plain qmm、与分辨率/ANE/fused 配置无关）：

- **ANE-admitted 五进程（W/A1/B1/B2 + round-2 A2）2 请求全部逐字节
  一致**：r1 `1f0f66d96d361c5df357e361b85dfd82`、r2
  `017116de2024c8c9f21fc6d638b52579`（`ppm_md5.txt`）；**42/42 全过，
  max|Δp| = 0**（round-2 A2 admitted、渲染回到 admitted 线）。
- **锚事件（登记规格错误 → 实测闭环）**：登记时把 round-18 L1 1024² 锚
  （sha256 前缀 `5b86812c46ab…`）当硬门，W 触发自停。根因 = 该锚是
  **pre-#57 GPU-only 数值线**，而当前默认 = ANE MLP split admitted
  （d86a79a3 起，非位级、owner 让步发货）——post-#57 渲染对 pre-#57 锚
  预期不符。修正后硬门 = 跨臂 + 臂 ≡ W（本档无跨轮锚，B 臂即 live
  legacy 锚）。闭环证据：作废 A2（GPU-only 线）r2 sha256
  `5b86812c46ab37a0…` **逐字节命中 round-18 锚**（GPU 线零漂移 +
  loop-driver ≡ CLI @1024²）；admitted 线 `aabbcd72f683…` ≠ GPU 线 =
  ANE split 非位级首个 1024² e2e 证据（与已知让步一致，非缺陷）。
- 首窗 A2（ANE disabled + 污染）退出 parity 集合（配对对称性破坏），
  其渲染改作跨时代证据；round-2 A2 admitted 后 parity 恢复 5/5。

## 5. 双轴 timeline

`timeline_round35.png`（before = round-2 B2 / after = round-2 A2，同
recorder 语义、round-30/31/32 图例：GPU blocking 蓝 / ANE busy 红 /
overlap 灰 / bubble 黄 + 40 步墙条带）：r1 的 text_encode+text_cache
GPU 段（before 左侧 ~14 s 蓝）在 after 缩成 ~0.7 s KV 读盘气泡；denoise
段同构（GPU-blocking ~394–441 s / ANE ~80 s / 重叠上界 ~0）；步墙条带
两臂轨迹一致（和 514.8 s vs 528.9 s）。

## 6. 判定（falsifier 台账）

- **F1 parity**：W≡A1≡A2(r2)≡B1≡B2 逐字节、max|Δp|=0 → **PASS**；
- **F2a peak 回归门**：A 5.70 ≤ B 6.24 + 0.15 → **PASS**；
  **F2b peak 显现门**：B−A = 0.54 GiB ≥ 0.30（≡ round-30 per-request
  锚 5.70 逐位复现）→ **PASS**；
- **F3 值门**：long 命中配对 e2e −0.68% < 1%，且跨窗变号、绝对值
  ~3.9 s 落在 ±20 s 噪声带内 → **未达（预注册口径：不判机制失效，
  判「本档本协议不可分辨」）**；KV 读盘 ≤0.81 s ≤1.5 → **PASS**；
- **F4 红线/判窗**：臂前预检全过（797–1756 MB）；首窗 B2/A2 臂内环境
  越线（swap>8 GB、Δswapouts 12.4M/6.9M、步墙递增、A2 ANE 门翻转）
  → **两臂作废 + 平静窗 round-2 复跑**（作废判据按 round-25b 递增
  口径执行；测量串行全程未破）。

**结论表述**：1024² 档 = 「正确但不省时（可证分辨意义上）」：位级
parity 与 peak −0.54 GiB 成立，时间收益 ~9–10 s 绝对值真实（相位归因）
但 < 本档配对噪声（±1.8%）。512² KEEP 的 −6~−8% 在本档摊薄至噪声内
——符合「相对收益随档摊薄」的预注册预期方向，但本轮 pairing 无法把
它从噪声里分离（窗间变号）。**不新增 KEEP、不改默认**；未覆盖项
（LRU e2e、真·冷读、1328²[兄弟线在跑]）留清单。

## 7. 过程事件（全部如实入账）

1. **双派发**（13:17）：本轮被派发到两个 ticket——本线（1024²）与
   兄弟线（1328²，`bounded-direction-35-646d69990b74`），恰好分走候选
   清单第一名的两半。兄弟线启动时 `rm -rf /tmp/r35` 删掉本线首个 W
   （两侧同用 /tmp/r35 + 同名臂）——本线将该 W 作废并主动杀掉（未动
   兄弟线任何进程），改用 `/tmp/r35-1024` 重跑；协调说明已发 #282。
2. **锚事件**（13:41）：见 §4。登记规格错误，如实认领；W 保留有效。
3. **ANE=0 探针夭折**（13:47 排队，16:50 获锁即崩）：nohup+lock_run
   链把 `DYLD_LIBRARY_PATH` 剥掉（dyld 找不到 libmlx）——round-25b 同款
   坑的又一形态；已由 A2void 锚命中替代，不再补跑。
4. **污染事件**（16:02–16:20）：兄弟线（`minicpm.gate_dspark` 等）把
   整机 swap 推过 8 GB（峰值 8.49 GB），首窗 B2/A2 臂内步墙 18→
   46–60 s；压力源 16:04 退出后 swap 回落、B2 r2/A2 恢复。按预注册
   递增判据作废两臂；round-2（16:54–17:32）平静窗复跑补齐。
5. **首窗 A2 ANE 门翻转**（admitted→disabled）：压力下的内存门把 A2
   降到 GPU-only——配对对称性破坏 + 污染双重作废；同时产出 GPU 线
   锚证据（§4）。
6. **锁队列**：两条兄弟线 + m4_format_sweep 线在同一双锁上 FIFO 交错
   全程（m4 线单次持锁 36 min），排队在测量窗外；测量串行未破。

## 8. 后续（不阻塞本轮收档）

- 未覆盖（更新版）：LRU 多条目 e2e、真·冷读（页缓存全逐出形态）、
  1328²（兄弟线在跑）。
- backlog 登记 + EXPERIENCE 一行随归档 PR 入库。
- 给 owner 的口径提醒：ANE 内存门在压力下翻转会同时破坏配对 parity
  与数值线——「swap 干净」裁定悬置期间，凡 A 臂测量建议顺带校验
  ane_gate 日志。
