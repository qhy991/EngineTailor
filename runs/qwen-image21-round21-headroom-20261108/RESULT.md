# Round 21 — 剩余空间再探：当前 tip 画像 + 文本编码跨请求复用候选

Issue: https://github.com/qhy991/EngineTailor/issues/228
Target：`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`（Qwen-Image 2.1 / MLX affine q4 / BF16 mixed / Mac mini M4 16 GB）
快照：`c78c0880dfa969d42a406e6abfadc2375bfa118d`（JoyFusionAI/Qwen-Image-2.1-MLX-4bit）
**当前 tip**：EngineTailor `main` tip `25cc37a` + qhy991/apxinf-metal `origin/main` = `e8be1a78`（round-19 PR #47 squash 合并）。测量二进制 = round-19 工作区 `prefetch-small-window-a2eda78e07f3` 的 release 构建（HEAD `e4ce01bc` 与 `e8be1a78` git tree 全等，已验证），构建于 2026-11-08 04:36。
测量口径：fresh process、双 Metal 锁（sorted 阻塞模式）、`APXINF_QWEN_IMAGE_TIMING=1`、`--model-variant auto --step-cache-ratio 0.25`、40 步、默认路径（prefetch 档门+内存门自行裁定，另加强制 off 臂）。**全部数字为本轮当前 tip 实测**；历史数字仅作一致性对照并标注。

## 0. 预注册判据（issue #228）

任一候选若**预估 e2e ≥ 1%（或 encode ≥ 10%）且位级/质量可证** → 下一轮实测；否则写 STOP 并给出"上界不够"的算式。

## 1. 当前 tip 画像（任务 1）

### 1.1 分段表（进程内秒数，Generated 口径）

**long-zh @512×512**（T=2034，seed 44；pf=on 为默认 admit 态，pf=off 为内存门降级态）：

| 段 | pf=on s | % | pf=off s | % | 可压缩上界（依据） |
|---|---:|---:|---:|---:|---|
| text_encode | 10.83 | 6.3% | 14.24 | 8.1% | 无复用 ≈ **0**：compute 9.36 s 在 GEMM 有效 ~3.2 TFLOP/s ≈ 可达 BF16 峰（3.609，round-8）的 86–89%；load 已压缩至 0.78 s（prefetch）。复用命中时 = −10.8 s（B）/ −0.7~−4.7 s（A，前缀深度函数） |
| text_cache | 9.82 | 5.7% | 9.59 | 5.5% | Q4→MPP ~1.09× ≈ −0.8 s（round-20 已 parked）；跨请求缓存 DiT text K/V（B+，~0.5 GB/条）可 −100% |
| step_prepare | 9.34 | 5.4% | 9.19 | 5.3% | 首步前向 ~4.7 + 编译/物化 ~4.6；单发 CLI 不可压；服务化跨请求摊薄编译 |
| denoise_loop | 139.81 | 81.4% | 139.82 | 80.0% | attention/MLP 已在可达峰 87–90%（round-8）；完美同数学内核 ≤0.5–0.7% e2e < 配对噪声 → **无可挖** |
| vae_decode | 1.81 | 1.1% | 1.82 | 1.0% | untiled 已 STOP（peak×2.7，round-11） |
| **Generated** | **171.75** | | **174.88** | | peak 6.60/6.62 GB，swapouts +0 |

**comp-en @512×512**（T=55，seed 42，pf=on）：Generated 146.29 — encode 5.57（3.8%，embed 0.70+load 3.92+compute 0.93，**load 冷读地板**）/ text_cache 0.44（0.3%）/ step_prepare 8.55（5.8%）/ denoise 129.79（88.7%，30×4.33）/ vae 1.84（1.3%）。peak 5.83 GB，swapouts +0。

**comp-en @1024×576**（T=55，N=2304，seed 42，pf=on）：Generated 334.79 — encode 5.65（1.7%）/ text_cache 0.44（0.1%）/ step_prepare 20.47（6.1%，compile ~10 + 首步 10.4，shape 专属编译）/ denoise 301.74（90.1%，30×10.06）/ vae 6.38（1.9%）。peak 5.83 GB，swapouts +0。

三臂 PPM 全部命中历史冻结锚（`e157be60…` / `dbede24a…` / `fb7234ff…`），与 round-18/19 L1 参照位级一致。pf-on/off 两臂 denoise 逐位一致（139.81/139.82，per-step 4.660/4.661）→ prefetch 纯 I/O 杠杆的结论在当前 tip 复验。

### 1.2 per-step attention vs MLP 拆分（任务 1"若能拆"——用 T 阶梯免插桩拆分）

512² 上 5 个 text_len 点的计算步均值（n=30，Generated 已扣 step-cache 10 个 skip）：

| text_len | 55 | 504 | 1008 | 1510 | 2034 |
|---|---:|---:|---:|---:|---:|
| per-step s | 4.326 | 4.337 | 4.466 | 4.464 | 4.660 |

T 不变地板（MLP+图像 attention+固定项）≈ 4.33 s；T 相关项（text-KV 拼接+对 T 个 key 的 SDPA）在 T=2034 时 ≈ **+0.33 s/step（占 per-step 7.1%，占 denoise 0.7% of Generated）**。当前 tip（融合 DiT）的 T 响应比 round-14 旧基（0.83–1.75 ms/token）平 2–5×；与 round-14 微基准（kv=1079→3058 边际 ~3.1 TFLOP/s ≈ 引擎吞吐）合读：**该 0.33 s/step 是真实计算且在硬件吞吐上，无内核空间**。对 per-step 4.33 s 地板做绝对 attention/MLP 进一步拆分需 forced-eval 级插桩（会扭曲 fused 步），本轮不做。

### 1.3 encode 成本模型 vs T（阶梯，pf=on，512²）

| raw tokens | 69 | 518 | 1022 | 1524 | 2048 |
|---|---:|---:|---:|---:|---:|
| encode s | 5.57–5.65 | 5.30 | 6.09 | 8.37 | 10.83 |
| ├ embed | 0.70 | 0.68 | 0.70 | 0.70 | 0.68 |
| ├ load（暴露） | 3.9 | 2.06 | 0.66 | 0.68 | 0.78 |
| └ compute | 0.92 | 2.55 | 4.71 | 6.97 | 9.36 |
| text_cache s | 0.44 | 2.42 | 4.89 | 7.51 | 9.82 |

结构：**embed ~0.7 s 固定**（1.24 GB 表页入，不可重叠）；**load 暴露随 compute 增长被 prefetch 吃掉**（短 prompt 受 15.1 GB 冷读地板 ~4–5.4 s 支配）；compute 3.6–4.8 ms/token 近平线（GEMM 主导 + 弱二次项）。

## 2. 候选 B：完整 text-encoder 输出缓存

设计（缓存键/失效/预算/命中成本）：键 = SHA-256(模型快照 id ‖ tokenizer 哈希 ‖ 模板版本 ‖ **模板化+截断后的 token id 序列**)；值 = `[1, text_len, 4096]` BF16（T=2034 → 16.7 MB/条）+ sidecar；LRU 按字节预算（磁盘 100 条 ≈ 1.7 GB；服务化内存 20 条 ≈ 333 MB）；命中成本 ≈ 0.03 s。**位级**：重载字节即重算字节 → 恒等，无需质量门。键用 token id → 截断区尾编辑（token 流不变）天然命中。

**实测收益**（encode 为本轮实测，命中成本 0.03 s）：

| 档 | 命中节省 | e2e | encode |
|---|---:|---:|---:|
| long@512² pf-on | 10.80 s | **6.29%** | −100% |
| long@512² pf-off（门降级态） | 14.21 s | **8.13%** | −100% |
| comp@512² | 5.54 s | **3.79%** | −99% |
| comp@1024×576 | 5.62 s | **1.68%** | −99% |

**命中率（`/tmp/r21/hit_rate.json`，tokenizer 复刻已校验）**：构造会话 8 请求（long-zh 模板改稿 v1–v4 + 截断区编辑 v5 + 重掷 v6/v7）。owner 读数"完整命中 0、前缀仅 14.7%"对应**连续改稿链的前段**：逐条核对——精确命中 3/7（v5 截断区编辑 = 免费精确、v6/v7 重掷 = 100%）；连续编辑转移 v1→v4 精确命中 **0/4**、前缀率 14.8/23.1/34.1/72.8%。即：**B 对重掷/复跑/尾编辑是 100%，对"反复改提示词"的编辑链是 0%**——两种负载必须分开判。

判据结论：**B 判 GO**——在重掷/复跑负载下 e2e 1.68–8.13%、encode −99~100%、位级平凡可证，远超预注册线；实现为纯磁盘缓存 + 哈希查找，复杂度低。对 owner 的动机场景（编辑链）B 不适用（0 命中），如实记录。

## 3. 候选 A：前缀 KV 缓存

**位级可证性（本轮探针，MLX 0.32.3 同 dylib，无争用重测）**：层内所需的四条性质全部 BIT-EXACT——(1) bf16 GEMM 行对 M 不变（p=303/699/1490）；(2) split-KV 加性掩码 SDPA ≡ 全长 causal（p=303/699/1490/1900）；(3) 缓存 K/V bf16 存读恒等；(4) causal flag ≡ 显式全长掩码（round-14 性质复核）。rnorm/RoPE/repeat 均行/头局部恒等。**位级路径闭合**，剩余为工程项。

**设计与预算**：值 = 36 层 post-RoPE 前缀 K/V（144 KB/token，T_p=2034 → 293 MB）+ 前缀终态 hidden 16.7 MB ≈ **310 MB/前缀**；掩码 SDPA 开销（探针实测）：后缀 s=558 时 +0.29 s/encode，s=1745 时 +0.47 s/encode（36 层合计，通用核无 tile-skipping）。

**编辑链逐请求预估**（encode 模型 = §1.3 阶梯插值 + 掩码开销 + 0.13 s 读盘； Generated 171.75）：

| 转移 | 前缀率 | encode 节省 | e2e | 过线?（≥1% 或 encode ≥10%） |
|---|---:|---:|---:|---|
| v1 | 14.8% | 0.68 s（6.3% of encode） | 0.40% | **否** |
| v2 | 23.1% | 1.49 s（13.8%） | 0.87% | encode 项过线 |
| v3 | 34.1% | 2.52 s（23.3%） | 1.47% | 过线 |
| v4 | 72.8% | 4.73 s（43.7%） | 2.75% | 过线 |
| 会话均值 | 36.2% | 2.36 s（21.8%） | 1.37% | 均值过线 |

owner 的保守算式对应 v1 行：encode 14.2 s × 15% ≈ 2.1 s ≈ e2e 1.2%，扣前缀树/KV 管理（310 MB/前缀的存取、LCP 查找、失效）后净不足——**v1 类浅前缀编辑判 STOP 成立**。但同一判据对 v2–v4 机械执行是通过的（encode 13.8–43.7% ≥ 10%）。

**综合判定：A 判"条件通过、建议排序在 B 之后"**。依据：(1) 仅长 prompt 编辑链且编辑深度 ≳23% 时过线，浅编辑不过；(2) 实现复杂度 ≈5–10× B（逐层 KV 序列化、部分编码路径、LCP 索引），而 B 已免费覆盖 100% 前缀的情形（v5+），A 的增量价值只剩 4 次编辑转移（会话均值 1.37% e2e @512² long；comp 档 encode 本就 load-bound，前缀缓存无意义）；(3) CLI 单发场景浅编辑受 15.1 GB 冷读地板压制（v1 的 suffix compute 8.6 s > 地板，节省被压缩近半）。**重开条件**：服务化常驻（权重驻留、load 地板消失）且长 prompt 编辑链流量被证实为主负载；届时 A 与 B 互补（B 吃重掷、A 吃编辑）。

## 4. 候选 C：文本编码器精度（BF16→8-bit/FP8）— 仅预估（owner 指定）

算式：T=2034 GEMM 9.36 s 在有效 ~3.2 TFLOP/s ≈ 可达 BF16 峰 86–89%；M4 无 FP8 硬件路径（FP8 无收益）；int8 权重只在**权重带宽端**有利：15.1→7.6 GB，冷读 4.5→2.3 s。encode 预估：comp@512² 5.57→~3.3 s（**−2.2 s，−1.5% e2e**）；comp@1024×576 −2.2 s = **−0.66% e2e**；long@512² load 已被 prefetch 隐藏，仅 embed/边际 ≈ −0.3–0.6% e2e。**判 STOP**：唯一过线的 comp@512² 需完整 reviewed-tolerance 质量门（非位级，A007 四例 + long-zh Vision 复核），绝对收益与 B 同档但质量成本不可比；owner 前置条件"B 不行才实测"未触发（B 判 GO）。重开：FP8 硬件可用、或 owner 接受 int8 质量门换 ~1.5%。

## 5. ANE 搬迁可行性（owner 追加项；与复用结论正交，独立评估）

**吞吐依据（apple-ane 台账，均为本机 M4 实测）**：L17 — Qwen-Image 形状（4096→12288、4096→4096、12288→4096）ANE ≈ 2× GPU（6.6–7.8 vs 3.4–3.65 TF/s，T=1024/2304），fp16 程序 4 GB 内驻留无限制、64×50 MB 循环免费；L19 — 真实块 MLP 分裂配对最高 2.9×。文本编码器逐层 GEMM 形状与之完全同族。

**预估**：GEMM 9.36 s → ~4.7–5.3 s；encode（fp16，load 同 15.1 GB 但可重叠）≈ 6.5–7 s → **e2e −2.3~−2.6% @long@512²**；int8 权重（7.6 GB）则 encode ≈ 3.5–4 s → **−3.7~−4.2%**，但非位级 + L22 的 int8 程序 ~9% cycling 罚。comp 短档受冷读地板支配，fp16 无收益、int8 −1.5%（同 C 的质量门问题）。**"与 GPU 去噪重叠"仅在跨请求流水（服务化）成立**；单请求内 encode→denoise 是依赖链，编码器内部 GEMM(ANE)×attention(GPU) 的层间流水需按 L50 定价调度自身成本，L15 的教训（32 层逐层 handoff 丢 37%，固定 ~0.9 GB + 60 MB/层 RSS）在文本编码器 36 层上按比例缩小但未消除；handoff 转置本身便宜（L16，T=2034 ~2 ms/向）。

**代价账**：owner 记录的 **+931 MB swap 历史代价**；台账最近先例 L21（A003 块级 +12.8% 但 +0.68 GB swap 增长 → 整机 −0.9%，swap 吃掉增益）、L24（驻留 bug 4.1 GB）、L15；fp16 权重副本与现有 bf16 分片同量级，过渡窗口双驻留是 swap 风险峰。质量：fp16 需 L18 式逐层尺度（静态尺度在深溢出，L20；近阈决策翻转，L23）→ 完整 A007 + long-zh Vision 门，非位级。工程：36 层 Core ML 程序（构建 0.5–3.7 s/个，L19）+ MLX↔Core ML 双向转换 + 编译缓存管理。

**判定：可行、形状吞吐优势已实测（2×），e2e 上限 −2.3%（fp16）/ −3.7%（int8），是首轮 prompt 方向剩余最大杠杆；但非位级 + swap 先例 + 仅服务化可吃满重叠 → PARK**。重开 = owner 接受质量门与内存预算并确认服务化场景；首步 = 按 ANE skill 流程做一轮有界探针（T=2034 真实激活、placement 检查、同形状 GPU 对照、swap 记账），不写生产代码。本轮按 owner 指示只出评估。

## 6. 总结论（对照 §0 判据）

| 候选 | 判定 | 关键数字 | 依据 |
|---|---|---|---|
| **B 完整输出缓存** | **GO（下一轮实测/实现）** | e2e 1.68–8.13%、encode −99~100%（重掷/复跑/尾编辑命中时） | 位级平凡可证；编辑链 0 命中不适用，如实入账 |
| A 前缀 KV 缓存 | 条件通过、排序在 B 后；浅编辑（<~23% 前缀）STOP | 编辑链单转移 0.40–2.75% e2e / 6.3–43.7% encode | 位级已证；判据按 v1–v4 逐行机械执行（v1 否、v2 encode 项过、v3/v4 过） |
| C 编码器 8-bit/FP8 | STOP | comp@512² −1.5% e2e 唯一过线，其余 <1%；非位级 | owner 前置条件未触发；算式见 §4 |
| ANE 搬迁（追加） | PARK（可行已标价） | e2e −2.3%（fp16）/ −3.7%（int8）上限 | 非位级 + +931 MB swap 先例 + 服务化才吃满重叠 |

**本轮对"剩余空间"的回答**：denoise（81–90%）已在可达峰、无内核空间（round-8 STOP 在当前 tip 复验成立）；一次性段中 text_encode（1.7–8.1%）是复用杠杆的明确目标——B 在真实重掷负载下过线且位级可证，是第 22 轮最值得做的一件；A 仅在长 prompt 深度编辑的服务化场景补足 B 的盲区；C 不值；ANE 是首轮 prompt 的正交杠杆但贵。

## 7. 过程事件与诚实边界

1. **GPU 竞争（我方失误）**：首轮画像三臂窗口内我并行运行了两个 MLX 探针（~08:33–35、~08:38–39），与测量竞争。探针位级结论不受影响；三臂 PPM 虽均命中冻结锚且 Generated 与 round-19 同态值一致，per-step/encode 计时按协议不作数 → 三臂已隔离（`/tmp/r21/*-probe-overlap`）并于无争用下重测，**正文只采用重测数据**（重测与首轮一致：如 encode 首轮 15.79 s vs 清洁 pf-off 臂 14.24 s——首轮 encode 恰被探针拖慢 ~1.5 s，隔离决定正确）。
2. **双派发/owner 最终裁定**：本轮出现过两条工作线同机（本测量线 `superagent-apxinf` 与 mini 线）。08:46:27–09:00 另一工作线（`column-split-m4-75efa182ee73` 的 `clef-resident-scan`，`lockrun --timeout 1200`）持有双 Metal 锁，lad-t1024 排队等待。按 owner 2026-11-08 第 21 轮处理（issue #228 comment）的最终裁定：**保留 superagent-apxinf 测量线为唯一真源；mini 线停手，仅保留 `e8be1a78` 的构建与 runner 作 fallback，不再启动测量、不抢锁**。本线被竞争影响的臂（第 1 条的三臂 + lad-t1024 首试）一律作废重测，正文数据全部来自重测臂；锁排队期间无数据损失。
3. **lad-t1024 首试污染**：窗口 swapouts +1.22M（机器 churn，swapusage 净降 216 MB）→ 预注册规则自动隔离重测；重测干净（+0/+202），两次 PPM 互等（`f2a1f58…`）——换页乱流下输出仍位级确定。
4. **内存门两种形态**：long@512² 首轮（avail 3521/swap 3118）触发门降级（pf-off）；其余臂 avail 4215–5635 均 admit。画像两种形态均已清洁测量（§1.1 双行）。
5. 命中率套件为单条构造会话（8 请求）；编辑深度分布是构造的，A 的逐转移数字随之；重掷 100% 与截断区免费命中是结构性结论（不依赖分布假设）。A/B 的收益数字是**实测阶梯 + 实测探针开销的插值预估**，非端到端实测——这正是判据授权的下一轮内容。
6. 探针计时在无竞争下重测（首轮竞争版本作废）：masked-split SDPA p=1490 时 9.59 ms/层（×36 = 0.35 s）、p=303 时 30.38 ms/层（×36 = 1.09 s）。

## 8. 复现入口

- runner：`experiments/qwen-image21-round21-headroom-20261108/run_round21.py`（`profile` / `ladder` / `longoff` 相位，可断点续跑；污染自动隔离重试规则沿用 round-18/19）
- 分析：`analyze_round21.py`（分段表）、`hit_rate.py`（命中率，含 tokenizer 校验与 prompts/v*.txt 产物）、`probe_prefix_cache.py` + `probe_sdpa_timing.py`（位级与掩码 SDPA 开销，无争用下重测）、`savings_model.py`（候选算式）
- receipts：`/tmp/r21/`（本地 gitignored）；隔离臂在 `/*-probe-overlap`、lad-t1024-tainted
