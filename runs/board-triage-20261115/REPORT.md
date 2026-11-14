---
run: board-triage-20261115
issue: 392
round: 68
device_runs: 0
lock_held: none
verdict: 已关 14（每条指到具体 PR）；ACTIVE 13；NEEDS-OWNER 48 issue + 17 PR，分 7 个决定组
date: 2026-11-15
---

# #392 第 68 轮：issue / PR 分诊

> 全量 **80 open issue + 17 open PR**（本 ticket 说 79，加上 #392 自己是 80）。
> 逐条清单见 §6，**97 条一条不缺**。

## 0. 结果

| 类 | issue | PR | 动作 |
|---|---:|---:|---|
| **CLOSE** | **14** | 0 | **已关**，每条评论指到具体 PR 号 |
| **CLOSE-REC** | 5 | 0 | 当轮**建议关但没关**；**你随后授权，已全部关闭 —— 见 §9** |
| **ACTIVE** | 13 | 0 | 没动 |
| **NEEDS-OWNER** | 48 | **17** | 没动，分 7 个决定组见 §5 |
open issue **80 → 66**（本轮分诊）→ **61**（你授权后补关 5 条，§9）。**PR 一个都没动。**
open issue **80 → 66**。**PR 一个都没动。**

## 1. 先说三件可能影响你判断的事

**① 这个板子上的 open issue 一个标签都没有。**
`owner` / `decision` / `blocked` 标签在本仓 **不存在**（唯一有标签的是 PR #93 的 `archive_only`）。
所以「不许关带 owner/decision/blocked 标签的」这条纪律**在本板上无从执行** ——
我改用正文标记代替（「待 owner」「owner 裁定」「由 owner」等），并把这个替代如实写在这里。
**如果你本意是靠标签挡，那这道闸现在是空的。**

**② 「有已合并 PR 引用」不等于「完成」。** 这条差点让我关错三个：

- **#48** —— PR #52 引用它且已合并，但**你本人在 2026-10-14T11:06:27Z 手动 reopen 过**，
  评论写「#52 only added the owner-decision tool; the campaign itself is not complete」。
  **脚本的规则会把你明确重开的单再关一次。** 已加 reopen 事件查询作为硬闸。
- **#55** —— PR #143 只交付了「去重/归并」那半；验收标准里的
  「Qwen-Image2.1 block0 前瞻性随机配对比较」没有交付证据。
- **#114** —— 它自己的验收标准写着「Unresolved feasibility remains incomplete」，
  而 PR #115 明说「does not claim 256K feasibility」。三个 PR 都是准备工作。

这三条全部移出 CLOSE。**脚本只找可关项，关不关是逐条读验收标准读出来的。**

**③ 这个板子有并发会话在动。** 今天 17:53/17:54，**#389 被两个会话各做了一遍**：
我的 PR #391 与另一会话的 PR #390 相隔 31 秒先后合并，产出落在两个不同路径
（`experiments/clef-gate-census-20261115/` vs `enginetailor/tools/gate_blockers.py`）。
**板子读不出状态，代价已经在重复劳动上兑现了。**

## 2. 已关的 14 条（每条指到具体 PR，无一条写 stale）

| # | 由谁完成 |
|---|---|
| #194 | PR #196（第 9 轮 elementwise fusion） |
| #190 | PR #191（qmm BM64 retile 进运行时源码） |
| #188 | PR #189（qmm tile BM 32→64） |
| #178 | PR #181（text-cache mx.compile → STOP） |
| #152 | PR #151（owner wall 延长后 worker 时钟失效） |
| #109 | PR #108（d3-lite on M1 Pro） |
| #99 | PR #100、#118（campaign agent 中立化） |
| #96 | PR #97（开 Clef M4 lane，交付 m4a012） |
| #86 | PR #87（交付 Clef frontier A04） |
| #83 | PR #84（apple-ane skill + lessons ledger） |
| #38 | PR #39（fc25 快照与配对测量归档） |
| #35 | PR #36（Ralph 继承已验证改进） |
| #32 | PR #33、#37（Humanize hmz 可选 executor） |
| #25 | PR #28（Clef-Flash 9B 4bit M1 Pro 起步） |

每条都先贴评论再关（`gh issue close --comment` 在已关闭的单上会静默丢评论，#383 吃过这个亏）。
**14 条全部核验：state=CLOSED，末条评论 459–569 字符在位。**
评论里都写了一句：**判断有误直接 reopen**。

## 3. 建议关但我没关的 5 条（CLOSE-REC）

| # | 证据 | 为什么没关 |
|---|---|---|
| #297 | PR #299 已合，末条是收口结论（W1 KEEP / W2 STOP） | 5 天内有活动 |
| #295 | PR #298 已合，**你本人**已贴 Go/No-Go | 同上 |
| #293 | PR #294 已合，第 37 轮纸面结论已落 RESULT | 同上 |
| #290 | 两个子任务各有已合并 PR（A→#291，B→#296） | 末条评论只是**接单回执**不是结果；属 minicpm lane |
| #265 | PR #266 已合，末条「第 32 轮收档 → KEEP」 | 属 qwen-image lane |

它们同时满足 CLOSE（有已合并 PR）和 ACTIVE（7 天内有活动）两条判据。
判据冲突时我按「不许猜」处理：**列出来、给证据、不动手**。
**你一句话我就关这 5 条。** —— **你已经说了，这 5 条现在是 CLOSED，经过见 §9。**

## 4. ACTIVE 13 条（没动，这是还在跑的）

| # | 标题 | 最后活动 |
|---|---|---|
| #306 | 第 42 轮：自选下一个 bounded 方向（qwen-image） | 11-11 |
| #305 | 第 41 轮：自选下一个 bounded 方向（qwen-image） | 11-11 |
| #304 | 第 40 轮（三起）：等锁释放后做 W1 端到端量化 | 11-11 |
| #303 | 第 40 轮（重跑）：W1 落地确认 + 端到端量化 | 11-11 |
| #302 | 第 40 轮：W1 落地后接续（qwen-image） | 11-11 |
| #300 | 第 39 轮：Clef W1 扩展 78.1% 落成交付 | 11-11 |
| #292 | 第 37 轮：自选下一个 bounded 方向（qwen-image） | 11-10 |
| #288 | wavefront census 的 corr>=0.99 挡不住 L01 饱和损伤 | 11-10 |
| #283 | minicpm/profile.py 遮蔽标准库 profile | 11-10 |
| #282 | 第 35 轮：自选下一个 bounded 方向（qwen-image） | 11-10 |
| #244 | 第 26 轮：MiniCPM5-2B/M4 画像与天花板审计 | 11-10 |
| #229 | 逐层 GPU/ANE 流水可行性扫描 → 条件式 qkv-on-ANE | 11-08 |
| #209 | Multi-SA 第一棒：继续 qwen3.5-4b-dlite 优化线 | 11-08 |

> **#300 在这里值得单说**：它是 78.1% 的落成交付单，而 #389（第 67 轮普查）
> 刚刚证明注册 gate 有 17 条去重阻拦项、5/5 子 gate 全被拦。
> **它的「落成」依赖的验收通道现在是堵死的** —— 这正是你那个
> 「78.125% 能否从 opt-in 转正式验收」的决定悬着的地方。

## 5. NEEDS-OWNER：需要什么决定

**48 个 issue 分 7 组，每组写清要你定什么。17 个 PR 单列在末尾。**
完整逐条见 §6 表（每条带决定组编号）。

### A. qwen-image / apxinf-metal 早期轮单
**19 条**：#210、#207、#204、#203、#201、#195、#192、#186、#184、#182、#180、#179、#169、#168、#167、#166、#164、#43、#27

该 lane 现在跑到第 41/42 轮（#305/#306 仍 ACTIVE）。这些是第 4–15 轮及其派单执行单，大多已被后续轮取代但**没有一条写明被谁取代** —— 需要你定：**是否按「轮次已推进」整组关闭**，还是逐条要求补取代说明。

### B. 长跑 campaign 单（早已停机）
**5 条**：#72、#70、#51、#48、#34

都是 10–24 小时 campaign 的发起单，最后活动在 10 月中。**需要你定：标成「未完成/已终止」并关，还是仍要续跑**。#48 你本人 reopen 过（「the campaign itself is not complete」），所以这组我一条都没动。

### C. Q4 机制对照线
**4 条**：#57、#56、#55、#54

#55 的验收标准要求「Qwen-Image2.1 block0 前瞻性随机配对比较」，PR #143 只交付了去重/归并那半。**需要你定：这条线还做不做** —— 要做则 #55 未完成不能关；不做则四条一起标记终止。

### D. Clef 影像 / vision tower
**5 条**：#107、#104、#102、#98、#90

对应 PR #93 / #106 / #103 都还开着（#93、#106 可合但 CI 红；#103 有冲突）。**需要你定：vision 这条线是继续合还是封存**。

### E. 基础设施缺陷
**5 条**：#154、#153、#149、#148、#145

#153 是 #152 关闭时**明确拆出来的独立缺陷**（same-slug redispatch 复用 HEAD 超前的 worktree），至今无 PR。**需要你定：是否还修**，以及 PR #150（可合，CI 红）合不合。

### F. TTS / ASR 归档线
**4 条**：#77、#53、#26、#20

对应 PR #21 / #40 / #71 / #85 都开着且多数有冲突。**需要你定：这几条归档 PR 是合、是关、还是重做**。

### G. 需要你拍板方向的活口
**6 条**：#392、#252、#232、#211、#208、#114

#252 你上次在改 G3 判据（「the G3 criterion I proposed last round is wrong」），线还在动；#114 自己的验收标准写着 256K 可行性未结论；#232/#208/#211 是方向单。**这组每条都要你给方向，不是关不关的问题**。

### PR
17 个 open PR **一个都没动**（纪律：有冲突的不许碰）。9 个 CONFLICTING、8 个 MERGEABLE 但 CI 红（本仓 CI 红是计费问题，不是代码问题）。

## 6. 全量清单（80 issue + 17 PR，97 条）

| # | 标题（前 60 字） | 分类 | 依据 |
|---|---|---|---|
| #194 | 继续优化 Qwen-Image 2.1 / M4：第 9 轮自选方向（elementwise fusion / CB 间 | **CLOSE** | 已由已合并 PR #196 完成（最后合并 2026-11-06） |
| #190 | 第 7 轮：集成 qmm BM64 retile 到运行时源码（#189 → ENABLE，512 −5.99% / 1 | **CLOSE** | 已由已合并 PR #191 完成（最后合并 2026-11-06） |
| #188 | 继续优化 Qwen-Image 2.1 / M4：第 6 轮自选方向（qmm tile / SDPA / step-ca | **CLOSE** | 已由已合并 PR #189 完成（最后合并 2026-11-06） |
| #178 | Qwen-Image 2.1 M4：从 #175 排序清单自选下一优化方向并执行（@Open-Cake） | **CLOSE** | 已由已合并 PR #181 完成（最后合并 2026-11-06） |
| #152 | Owner wall extension fails running workers through task_budg | **CLOSE** | 已由已合并 PR #151 完成（最后合并 2026-11-02） |
| #109 | d3-lite on the Apple M1 Pro: engine, promoted point and regi | **CLOSE** | 已由已合并 PR #108 完成（最后合并 2026-10-23） |
| #99 | Make governed campaigns agent-neutral with Humanize dispatch | **CLOSE** | 已由已合并 PR #118、#100 完成（最后合并 2026-10-26） |
| #96 | Open the Clef M4 lane and ship the GPU+ANE frontier m4a012 i | **CLOSE** | 已由已合并 PR #97 完成（最后合并 2026-10-18） |
| #86 | Ship the Clef GPU+ANE frontier A04 in the engine | **CLOSE** | 已由已合并 PR #87 完成（最后合并 2026-10-17） |
| #83 | Add an Apple Neural Engine skill with a lessons ledger | **CLOSE** | 已由已合并 PR #84 完成（最后合并 2026-10-17） |
| #38 | Archive reproducible Qwen Image fc25 snapshot and dual-resol | **CLOSE** | 已由已合并 PR #39 完成（最后合并 2026-10-12） |
| #35 | Make Ralph optimization inherit verified improvements and de | **CLOSE** | 已由已合并 PR #36 完成（最后合并 2026-10-11） |
| #32 | Integrate Humanfia hmz as an optional campaign executor | **CLOSE** | 已由已合并 PR #33、#37 完成（最后合并 2026-10-14） |
| #25 | Bring up and optimize Clef-Flash 9B 4bit on M1 Pro with deci | **CLOSE** | 已由已合并 PR #28 完成（最后合并 2026-10-11） |
| #297 | 第 38 轮（重跑）：Clef 逐层计时探针（模型超时中断，@Open-Cake） | **CLOSE-REC → 已关(§9)** | 【人工复核】PR #299 已合并且末条是收口结论（W1 KEEP / W2 STOP）；但 5 天内有活动且属 clef 别的 lane，建议关、本轮不替你关 |
| #295 | 第 38 轮：Clef 逐层计时探针（判定 W1 扩展 + W2 波前是否值得）(@Open-Cake) | **CLOSE-REC → 已关(§9)** | 【人工复核】PR #298 已合并，owner 本人已贴 Go/No-Go 结论；同上，建议关、不替你关 |
| #293 | 第 37 轮：ANEWeave 迁移规划（下一个模型，纯纸面不占设备）(@Open-Cake) | **CLOSE-REC → 已关(§9)** | 【人工复核】PR #294 已合并，第 37 轮纸面结论已落 RESULT；同上 |
| #290 | 第 36 轮：收尾 K=32→34 + markov q8 转默认（小而干净的 gain）(@Open-Cake) | **CLOSE-REC → 已关(§9)** | 【人工复核】两个子任务各有已合并 PR（A→#291，B→#296）；但末条评论只是接单回执、不是结果，且属 minicpm lane —— 建议关、不替你关 |
| #265 | 第 32 轮：自选下一个 bounded 方向（qwen-image，@Open-Cake） | **CLOSE-REC → 已关(§9)** | 【人工复核】PR #266 已合并且末条是「第 32 轮收档 → KEEP」；属 qwen-image lane，建议关、不替你关 |
| #306 | 第 42 轮：自选下一个 bounded 方向（qwen-image，@Open-Cake） | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #305 | 第 41 轮：自选下一个 bounded 方向（qwen-image，@Open-Cake） | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #304 | 第 40 轮（三起）：等锁释放后做 W1 端到端量化（@Open-Cake） | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #303 | 第 40 轮（重跑）：W1 落地确认 + 端到端量化（@Open-Cake） | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #302 | 第 40 轮：W1 落地后接续（qwen-image，@Open-Cake） | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #300 | 第 39 轮：Clef W1 扩展 78.1%（8352 神经元 + down conv 3×2784 分块）落成交付  | **ACTIVE** | 2026-11-11 有活动（7 天内），无已合并 PR 收口 |
| #292 | 第 37 轮：自选下一个 bounded 方向（qwen-image，@Open-Cake） | **ACTIVE** | 2026-11-10 有活动（7 天内），无已合并 PR 收口 |
| #288 | wavefront census 的 corr>=0.99 挡不住 L01 的饱和损伤；OVER_BUDGET 是承重的 | **ACTIVE** | 2026-11-10 有活动（7 天内），无已合并 PR 收口 |
| #283 | minicpm/profile.py 遮蔽标准库 profile，把 cProfile 导入链炸成误导性的 AutoTo | **ACTIVE** | 2026-11-10 有活动（7 天内），无已合并 PR 收口 |
| #282 | 第 35 轮：自选下一个 bounded 方向（qwen-image，@Open-Cake） | **ACTIVE** | 2026-11-10 有活动（7 天内），无已合并 PR 收口 |
| #244 | 第 26 轮：MiniCPM5-2B/M4 agent — 迁移 Qwen-Image 打法，先画像与天花板审计 (@O | **ACTIVE** | 2026-11-10 有活动（7 天内），无已合并 PR 收口 |
| #229 | 逐层 GPU/ANE 流水可行性扫描 → 条件式 qkv-on-ANE 扩展（measurement-only，@Ope | **ACTIVE** | 2026-11-08 有活动（7 天内），无已合并 PR 收口 |
| #209 | Multi-SA 第一棒：继续 qwen3.5-4b-dlite 优化线 | **ACTIVE** | 2026-11-08 有活动（7 天内），无已合并 PR 收口 |
| #392 | 第 68 轮：issue/PR 分诊 —— 79 open issue + 17 open PR 已读不出状态（只关可证 | **NEEDS-OWNER** | 正文有「待 owner」字样，纪律禁止自动关闭｜决定组 **G** |
| #252 | 第 29 轮：修 ANE wavefront 数值门槛（−32.5% prefill 已测到，被 gate 卡住）(@O | **NEEDS-OWNER** | 【人工复核】19 条评论，末条是 owner 在改判据（「The G3 criterion I proposed last round, which #273 encodes, is wrong」）—— 线还在动，不是完成态｜决定组 **G** |
| #232 | DLite 恢复（Multi-SA 新 Ticket）：RSS<10GB 口径，canary → 完整基线（@Open- | **NEEDS-OWNER** | 正文有「由 owner」字样，纪律禁止自动关闭｜决定组 **G** |
| #211 | 算子能力×成本图谱（ANE×GPU）垂直切片：projections / norm / RoPE / SDPA 对照（m | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **G** |
| #210 | Multi-SA 第二棒：继续 qwen-image 优化线（1024²/1328² 长 prompt） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #208 | qwen3.5-4b-dlite M4 优化线（并行于 qwen-image，@Open-Cake） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **G** |
| #207 | 第 15 轮：长 prompt 的一次性开销（text_cache +9.58 s / text_encode / pe | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #204 | 第 13 轮：长 prompt 的 attention 成本优化（ApxInf Metal + 质量复核 PR #32） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #203 | 收尾 ApxInf Qwen-Image 迁移：1024 同口径 + 质量四例 + 评审 PR #32（@Open-Ca | **NEEDS-OWNER** | 无已合并 PR 引用，静置 7 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #201 | 在 M4 mini 执行 apxinf-metal Qwen-Image 迁移（#30）：构建/基线/BM64/step | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #195 | 第 10 轮：step-cache / TeaCache（reviewed-tolerance 口径，512 −23–2 | **NEEDS-OWNER** | 正文有「由 owner」字样，纪律禁止自动关闭｜决定组 **A** |
| #192 | 继续优化 Qwen-Image 2.1 / M4：第 8 轮自选方向（SDPA / step-cache 需质量裁定 / | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #186 | 继续优化 Qwen-Image 2.1 / M4：第 5 轮自选方向（首评估缺页 / qmm tile / SDPA / | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #184 | 继续优化 Qwen-Image 2.1 / M4：第 4 轮自选方向（DVFS 缓解 / 首评估缺页 / qmm til | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #182 | 继续优化 Qwen-Image 2.1 / M4：自选下一方向（step 漂移 / 首评估缺页 / step-cache | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #180 | 执行 #178：自选下一优化方向并实现（@Open-Cake） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 9 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #179 | 派单链路自检：@Open-Cake 请回一句 READY（随后关闭） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 9 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #169 | 执行容差质量协议并在 M4 上重评 A007（@Open-Cake，见 #167） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #168 | 执行容差质量协议并重评 A007（见 #167） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 9 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #167 | qwen-image21：新增容差质量协议并据此重新评估 A007（#165） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 8 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #166 | qwen-image21 ANE+GPU 协同优化：执行入口（见 #164） | **NEEDS-OWNER** | 无已合并 PR 引用，静置 9 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #164 | qwen-image21 M4：ANE+GPU 异构协同（megakernel 思想）降低整图时延 | **NEEDS-OWNER** | 无已合并 PR 引用，静置 9 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #154 | Prepare private GPU–ANE execution technical disclosure | **NEEDS-OWNER** | 无已合并 PR 引用，静置 12 天 —— 去留需要人判断，不猜｜决定组 **E** |
| #153 | Same-slug redispatch reuses a worktree whose HEAD is ahead o | **NEEDS-OWNER** | 无已合并 PR 引用，静置 12 天 —— 去留需要人判断，不猜｜决定组 **E** |
| #149 | Fix canonical Claude spawn provenance writer and approved-wo | **NEEDS-OWNER** | 无已合并 PR 引用，静置 12 天 —— 去留需要人判断，不猜｜决定组 **E** |
| #148 | Complete Jev wavefront causal study and launch cross-model G | **NEEDS-OWNER** | 无已合并 PR 引用，静置 12 天 —— 去留需要人判断，不猜｜决定组 **E** |
| #145 | Verify DLite and MiniCPM5 M4 gains before ApxInf migration | **NEEDS-OWNER** | 无已合并 PR 引用，静置 12 天 —— 去留需要人判断，不猜｜决定组 **E** |
| #114 | Investigate Qwen3.8-27B BF16 at 256K on M4 16GB with local s | **NEEDS-OWNER** | 【人工复核】#114 自己的验收标准写「Unresolved feasibility remains incomplete」，而 PR #115 明说「does not claim 256K feasibility」——三个 PR 都是准备工作，256K 可行性未结论｜决定组 **G** |
| #107 | Latency worker for the cross-implementation comparison with  | **NEEDS-OWNER** | 无已合并 PR 引用，静置 25 天 —— 去留需要人判断，不猜｜决定组 **D** |
| #104 | Ship the Clef M4 vision tower vis009 and image requests in t | **NEEDS-OWNER** | 无已合并 PR 引用，静置 27 天 —— 去留需要人判断，不猜｜决定组 **D** |
| #102 | Measurement and acceptance rules from the Clef GPU+ANE runs  | **NEEDS-OWNER** | 无已合并 PR 引用，静置 27 天 —— 去留需要人判断，不猜｜决定组 **D** |
| #98 | Track Clef runtime and trusted gate availability on main bef | **NEEDS-OWNER** | 无已合并 PR 引用，静置 27 天 —— 去留需要人判断，不猜｜决定组 **D** |
| #90 | Open the Clef engine to image requests; qualify on a Decisio | **NEEDS-OWNER** | 无已合并 PR 引用，静置 28 天 —— 去留需要人判断，不猜｜决定组 **D** |
| #77 | Add EngineTailor2ApxInf migration skill | **NEEDS-OWNER** | 无已合并 PR 引用，静置 28 天 —— 去留需要人判断，不猜｜决定组 **F** |
| #72 | Construct production-derived Qwen-Image Q4 SwiGLU MLP task f | **NEEDS-OWNER** | 无已合并 PR 引用，静置 31 天 —— 去留需要人判断，不猜｜决定组 **B** |
| #70 | Qualify Predictor MLP compilation in Qwen3-TTS M4 end-to-end | **NEEDS-OWNER** | Blocked by 非空：- An uncontaminated M4 A/A calibration and independently confirmed paired end-to｜决定组 **B** |
| #57 | Test frozen Q4 layer snapshot through all32 real-image gener | **NEEDS-OWNER** | 无已合并 PR 引用，静置 32 天 —— 去留需要人判断，不猜｜决定组 **C** |
| #56 | Combine verified Q4 layer mechanisms and measure baseline ac | **NEEDS-OWNER** | 无已合并 PR 引用，静置 32 天 —— 去留需要人判断，不猜｜决定组 **C** |
| #55 | Audit all Metal branches and compare transferable Q4 layer m | **NEEDS-OWNER** | 【人工复核】PR #143 只交付了「去重/归并」那半（删 metal-library、合 138 条 .audit 决定）；#55 验收标准里的「Qwen-Image2.1 block0 前瞻性随机配对比较」没有证据交付 —— 部分完成，不够关｜决定组 **C** |
| #54 | Compare cross-task Q4 operator optimizations fairly on local | **NEEDS-OWNER** | 无已合并 PR 引用，静置 32 天 —— 去留需要人判断，不猜｜决定组 **C** |
| #53 | Collect Qwen3-ASR MSL prototypes for apxinf migration | **NEEDS-OWNER** | 无已合并 PR 引用，静置 32 天 —— 去留需要人判断，不猜｜决定组 **F** |
| #51 | Clef M1 Pro complete block0 Astra Ralph 12h optimization | **NEEDS-OWNER** | 无已合并 PR 引用，静置 32 天 —— 去留需要人判断，不猜｜决定组 **B** |
| #48 | Optimize one Qwen3-ASR M2 layer with Astra Ralph for 10 hour | **NEEDS-OWNER** | owner 手动 reopen 过（qhy991@2026-10-14T11:06:27Z）——「有已合并 PR」不足以再关｜决定组 **B** |
| #43 | Run Qwen Image M4 optimization with Ralph loop for 15 hours | **NEEDS-OWNER** | 无已合并 PR 引用，静置 33 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #34 | Run Qwen3-ASR M2 optimization for 24 hours with native Ralph | **NEEDS-OWNER** | 无已合并 PR 引用，静置 33 天 —— 去留需要人判断，不猜｜决定组 **B** |
| #27 | Prepare Qwen-Image-2.1 MLX 4bit on M4 before a 12-hour optim | **NEEDS-OWNER** | 无已合并 PR 引用，静置 34 天 —— 去留需要人判断，不猜｜决定组 **A** |
| #26 | Archive M4 text-agent stage04 results and unapplied infrastr | **NEEDS-OWNER** | 无已合并 PR 引用，静置 34 天 —— 去留需要人判断，不猜｜决定组 **F** |
| #20 | Publish current Qwen3-TTS MLX research checkpoint without st | **NEEDS-OWNER** | 无已合并 PR 引用，静置 36 天 —— 去留需要人判断，不猜｜决定组 **F** |
| PR #230 | experiments(jev-m4): #229 逐层 GPU/ANE 流水可行性扫描 + 条件式 qkv-on-AN | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #187 | runs: probe Qwen-Image 2.1 M4 first-eval pre-touch (issue #1 | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #185 | runs: probe Qwen-Image 2.1 M4 DVFS step pacing (issue #184) | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #183 | runs: diagnose qwen-image21 M4 512x512 step drift as a GPU p | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #170 | qwen-image21 M4: reviewed tolerance quality protocol + A007  | **NEEDS-OWNER** | 静置 8 天，mergeState=UNSTABLE —— 合或关需要人判断 |
| PR #165 | qwen-image21 M4: ANE+GPU timeline analysis + A007 split (tol | **NEEDS-OWNER** | 静置 9 天，mergeState=UNSTABLE —— 合或关需要人判断 |
| PR #163 | Record the seam-attribution experiment as transferable recip | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #159 | Judge a prefill-stage lever on TTFT: bench_context --primary | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #150 | Fix Claude spawn provenance and approved-workspace selection | **NEEDS-OWNER** | 静置 12 天，mergeState=UNSTABLE —— 合或关需要人判断 |
| PR #106 | Select the Clef M4 vision tower vis009 and accept image requ | **NEEDS-OWNER** | 静置 27 天，mergeState=UNSTABLE —— 合或关需要人判断 |
| PR #105 | Add queue-mediated device access for parallel campaign autho | **NEEDS-OWNER** | draft，作者尚未请求合并 |
| PR #103 | Skills: measurement and acceptance rules from the Clef GPU+A | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #93 | Accept image requests in the Clef engine; qualify on a Decis | **NEEDS-OWNER** | draft，作者尚未请求合并 |
| PR #85 | Add the enginetailor2apxinf porting skill with hardware cove | **NEEDS-OWNER** | 静置 25 天，mergeState=UNSTABLE —— 合或关需要人判断 |
| PR #71 | Record inconclusive M4 Qwen3-TTS end-to-end Predictor trial | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #40 | Archive Qwen3-ASR M2 acceptance STOPs and MSL experience | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |
| PR #21 | Publish final Qwen3-TTS MLX research history and terminal ev | **NEEDS-OWNER** | 有冲突（mergeable=CONFLICTING），纪律禁止碰 |

## 7. 纪律对照

| 纪律 | 执行情况 |
|---|---|
| 不许关带 `owner`/`decision`/`blocked` 标签的 | **本板无任何标签** —— 闸为空，已改用正文标记并声明（§1①） |
| 不许关正文有「待 owner」的 | 已查，命中的全部归入 NEEDS-OWNER |
| 不许碰有冲突的 PR | **17 个 PR 一个没动**（9 个 CONFLICTING，8 个可合但 CI 红） |
| 关闭评论必须具体 | 14 条全部指到 PR 号；**零条写 stale** |
| 只用 `gh` 读，不 clone、不占设备 | 零设备、零锁、未起模型 |

## 8. 可重跑

```
python experiments/board-triage-20261115/triage.py            # 人读三分类
python experiments/board-triage-20261115/triage.py --json     # 机读
python experiments/board-triage-20261115/triage.py --refresh  # 重新向 gh 取数
python experiments/board-triage-20261115/make_report.py       # 重渲染 §5/§6
```

`triage.py` **默认且只有 dry-run**，没有 `--close`：它最多打印供人审阅的 `gh` 命令。
**关闭动作由另一个一次性脚本执行，不在可重跑的普查路径里。**

> 取数有个坑记在这：GitHub 的 `mergeable` 是**惰性计算**的，首次拉取可能返回 `UNKNOWN`。
> 我第一轮就因此把 **PR #230 误分成 ACTIVE**（它实际 CONFLICTING）。
> `--refresh` 重取后归位。**所以用缓存判 PR 冲突状态不可靠，判前先 refresh。**

---

## 9. 后续：§3 那 5 条已关（2026-11-14，你授权后补记）

**本节是分诊之后发生的事，不是分诊结论的改写。** §3 原文保留 —— 当轮我确实没关，
那条记录说明的是「判据冲突时怎么处理」，不该因为后来关了就抹掉。

PR #394 合并（main `50dd8dd2`）之后你说「**那 5 条也关掉**」，据此补关：

| # | 交付 PR | 关闭时间 (UTC) | 结案评论 |
|---|---|---|---:|
| #297 | #299（第 38 轮重跑；W1 KEEP / W2 STOP） | 2026-11-14T19:24:14Z | 656 字符 |
| #295 | #298（你本人贴的 Go/No-Go） | 2026-11-14T19:24:19Z | 687 字符 |
| #293 | #294（第 37 轮 ANEWeave 纸面规划） | 2026-11-14T19:24:23Z | 638 字符 |
| #290 | #291（任务 A）+ #296（任务 B） | 2026-11-14T19:24:27Z | 794 字符 |
| #265 | #266（第 32 轮收档 KEEP） | 2026-11-14T19:24:32Z | 632 字符 |

**open issue：66 → 61。PR 仍然一个都没动。**

照 §2 同一套做法执行：**先贴评论再关**（`gh issue close --comment` 在已关闭的单上会静默
丢评论），每条评论**指到具体 PR 号**、写明是你第 68 轮授权的、并留一句「判断有误直接 reopen」。
五条关闭后逐条复核 `state=CLOSED` 且末条评论在位（字符数见上表）。

**关闭仍然不在可重跑路径里。** `triage.py` 依旧只有 dry-run、没有 `--close`；
这 5 条走的是一次性脚本，和 §2 那 14 条一样。**普查可重跑，动手不可重跑。**
