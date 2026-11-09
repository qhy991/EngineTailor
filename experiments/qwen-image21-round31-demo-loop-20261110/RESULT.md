# Round 31 RESULT — round-30 缓存收益在端到端 demo 路径（长驻形态）上量化

Issue: #261（KEEP 后接续）。方向登记：#261 comment（2026-11-10）。
计划与 falsifier：`PLAN.md`。套件：`run_round31.py`；分析：`analysis.txt`
（`analyze_round31.py` 输出）；双轴 timeline：`timeline_round31.png`
（`timeline_round31.py` + `r31_common.py`）。

## 0. 结论

**KEEP：round-30 的跨请求 DiT text-K/V 缓存收益在端到端 demo 路径（长驻
多请求形态）上复现——long 档每命中 −5.24%/−7.57% e2e（两对 ABBA 臂四
个读数 −4.85%/−5.65%/−7.41%/−7.72%），parity 20/20 跨臂逐字节一致 +
2/2 跨形态锚（max|Δp|=0），peak 不变（6.24≡6.24 GiB），长驻形态 KV 读
盘 0.36–0.44 s（比 fresh 形态 0.58–0.63 s 快 ~35%，页缓存同进程余热）。**

唯一口径偏离沿用 round-30 申报（「swap 干净」字面不可达，保留臂 + 步墙
漂移判窗 + churn 台账，owner 裁定仍悬置）。

## 1. 第 30 轮 KEEP 状态确认（本轮开头核验）

- 代码 PR apxinf-metal#75（`eef5e4ad`）：**OPEN，未合入**（无 review/评论）；
- 归档 PR EngineTailor#260：**OPEN，未合入**（无 review）；
- 口径申报：round-30 RESULT §6 + #259 收档评论已申报，**owner 尚未裁定**；
  本轮沿用同一修订口径并继续如实申报（8 GB 红线全程未触：臂前
  1136–2113 MB）。

## 2. 方向与机制

backlog 全部 TESTED_STOP / PARKED（owner 点单）/ BLOCKED → 取 owner 指定
优先项。round-30 套件 = fresh process/请求 基准形态，其 RESULT 明确「未
覆盖：长驻服务形态」；引擎生命周期本就按长驻设计（DiT 随模型加载、VAE
decode 前释放、下一请求重读；VAE 常驻）。

驱动 = apxinf-metal 新 example `qwen_image_loop`（公开
AutoModel/ImageRequest 路径 + 与 CLI 相同的 1 GB MLX cache limit；**引擎
语义零改动**），分支 `agent/qwen-image-demo-loop-2b0d281d180d` @
`0609c644`（= round-30 候选 `eef5e4ad` + 驱动 commit）。序列（5 请求，
模拟 demo 会话）：

| 请求 | 内容 | A 臂（KV on） | B 臂（KV off） |
|---|---|---|---|
| r1 | long-zh @512² seed 44 | encode MISS + KV miss+store | 同左（无 store） |
| r2/r3 | 同 prompt seed 45/46（重掷） | KV HIT | encode hit + text_cache 重算 |
| r4 | comp-en @512² seed 42 | encode MISS + KV miss+store | 同左（无 store） |
| r5 | 同 comp prompt seed 43 | KV HIT | encode hit + text_cache 重算 |

## 3. 测量（fresh process × 双 Metal 锁 × 同窗口 × ABBA × 串行）

各臂 = 一个 fresh 进程跑同一长驻序列；独立 KV/encode 目录；40 步、
step-cache 0.25、ANE 开（四臂均 admitted）。窗口 04:14–05:01。

| 请求 | A1(on) | B1(off) | B2(off) | A2(on) |
|---|---:|---:|---:|---:|
| r1 long miss | 131.60 | 131.23 | 131.80 | 130.68 |
| r2 long HIT | **107.74** | 114.19 | 115.99 | **110.38** |
| r3 long HIT | **104.22** | 112.56 | 115.74 | **106.80** |
| r4 comp miss | 99.38 | 98.09 | 99.34 | 101.32 |
| r5 comp HIT | 94.95 | 93.67 | 94.28 | 94.63 |
| **序列** | **537.91** | 549.75 | 557.16 | **543.80** |

**配对（A 均 vs B 均）**：r2 **−6.03 s（−5.24%）**；r3 **−8.64 s
（−7.57%）**；r5 +0.81 s（+0.87%，噪声内）；r1 −0.28%（无回退）；r4
+1.65%（见 §6 F4 机制排查）；**序列 −12.60 s（−2.28%）**（5 请求 3 命中
的 demo 会话）。逐对：r2 pair1 −6.45/pair2 −5.62；r3 pair1 −8.34/pair2
−8.94——窗口后段整体偏热（B2/A2 读数同步上浮），ABBA 配对吸收。

**长驻形态新读数**：
- **KV 读盘 0.36–0.44 s（1.07 GB）**——比 round-30 fresh 形态 0.58–0.63 s
  快 ~35%：文件由同进程刚写入，页缓存余热（F3 门 ≤1.5 s 远过）；
- KV store：long 1.46/0.86 s、comp 0.05 s（如实入账，首绘付）；
- text_cache 命中臂 0.000 s、calls=0（与 round-30 一致；计数器为进程级累
  计，已按请求差分）；
- miss 簇 r1 四臂 130.68–131.80（spread 0.85%）；B 臂 r2/r3 重算
  text_cache 9.94–10.16 s（与 round-30 的 9.3–10.4 s 一致）。

**资源**：四臂 max peak 全 = **6.24 GiB**（= r1 miss 的过程峰值；命中请求
的 −0.54 GiB 收益在长驻形态被 r1 覆盖——序列峰值由首绘决定，如实注明；
round-30 的 per-request 5.70 GiB 命中峰值在「会话首请求即命中」的形态下
才会显现，本轮未测该形态）。**F2（+0.15 GiB 门）以 +0.00 过。**
vm 台账（环境 churn，round-30 修订口径）：swapouts Δ 99k–209k 页/臂、
swapins Δ 86k–208k、pageouts Δ 306–57k；**步墙漂移 0.987–1.057 全臂平
坦**（round-25b 作废判据 = 递增趋势，未现）。

**过程事件如实入账**：
1. 臂墙钟含 0.4–133 s 排队段（A1 0.4 s、B1 133 s、B2 116 s、A2 94 s）：
   逐臂定位在子进程首行日志之前 = Metal 锁获取等待（round-30 META 已记
   「兄弟线 clef-m4-ane-env 间歇持锁，排队如实入账」同型）；**在
   load/sequence/generate 一切窗口之外，配对指标不受影响**。
2. **编译热度口径**：本窗口内 comp 档 text_cache 实测 0.33–0.43 s（四臂一
   致）；当日首跑（smoke，独立冷进程）为 3.20 s，round-30 当年窗口为
   2.70 s——T=55 路径存在跨进程热度效应（首日冷 ~3.2 s、暖窗 ~0.35 s）。
   本 A/B 四臂同温，配对干净；但 comp 命中档的 B+ 收益大小随窗口热度变
   （round-30 报 −2.67 s 基于 2.70 s 重算价，本窗重算价仅 ~0.35 s →
   comp 命中 +0.87% 洗在噪声内）。跨轮引用 comp 数字须带热度口径。
3. A2 load 66.4 s（其余 24–27 s）：长驻形态 load 每进程一次、摊到会话；
   CLI 形态每请求付一次。demo 经济学上长驻形态本身省的就是这笔（与缓存
   正交，如实分开）。

## 4. Parity（owner「42/42、max|Δp| ≤ 0.035」的 round-25b 映射）

位级类候选（引擎零改动，唯一变量 = K/V 字节来源）：

- **20/20 跨臂逐字节一致**（5 请求 × 4 臂，`ppm_md5.txt`）；
- **2/2 跨形态锚复验**：r1 = `e3dd4e2b…` ≡ round-30 fresh 形态 long
  seed-44 锚；r4 = `a57d67bf…` ≡ round-30 comp seed-42 锚（长驻 ≡ fresh
  逐字节，轨迹确定性跨形态复验）；
- 42/42 全过，**max|Δp| = 0 ≤ 0.035**。

## 5. 双轴 timeline

`timeline_round31.png`（B1 before / A1 after，逐请求五行）：r2/r3 的
encode+text_cache GPU 段（9.9–10.2 s 蓝）在 after 缩成 0.36–0.44 s KV
读盘气泡（黄）；denoise 段两臂同构（GPU-blocking ~71 s 蓝 / ANE busy
~25–29 s 红 / 重叠上界 ~0 灰），步墙条带两臂一致。长驻形态 ane_block 为
进程级累计计数，已按请求差分（差分后读数与 round-30 fresh 一致，互证）。

## 6. 判定（falsifier 台账）

- **F1 parity**：20/20 + 2/2 锚，max|Δp|=0 → **PASS**；
- **F2 peak**：A 6.24 ≡ B 6.24 GiB（+0.00）→ **PASS**；
- **F3 价值门**：long 命中 −5.24%/−7.57% ≥ 1%；KV 读盘 ≤0.44 s ≤ 1.5 →
  **PASS**；
- **F4 miss 回退**：r1 −0.28%（无回退）；r4 +1.65%（+1.63 s）贴 1.7% 噪
  声带内沿——机制排查：r4 的缓存路径成本仅 0.05 s store，超额分散在
  encode（+0.62）/prepare（+0.30）/denoise（+0.95）等缓存不触的相位，且
  B 簇自身 r4 spread 1.26%、A2 处于窗口最热段 → 判窗口噪声非缓存机制 →
  **PASS**。

**KEEP 成立**：round-30 KEEP 的收益在端到端 demo（长驻）路径上复现且数
值类同（long 每命中 −5.2%/−7.6% vs round-30 fresh 的 −6.35%/−8.21%，同
一机制同一量级），长驻形态 KV 读盘更快（页缓存余热），parity 位级，
peak 不变。命中场景沿用 round-22/30：重掷/复跑/截断尾编辑；首绘付
store（long 0.86–1.46 s）。未覆盖：会话首请求即命中的形态（per-request
peak 收益需该形态才能显现）、1328²/1024²、LRU 多条目 e2e。

## 7. 后续（不阻塞本轮收档）

- recipe `disk-cache-derived-read-only-tensors` 的 `transfer:` 行应追加
  「长驻形态复证 + 页缓存余热读盘 + 编译热度口径」一条——该 recipe 文件
  随 #260（未合）首次入库，为避免两 PR 互撞，本 PR 不含 recipe 改动，
  待 #260 合入后补一行。
