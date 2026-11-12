# run: clef-decompose-20261112
- branch:      agent/clef-w1-extend-bf858e3dc6c7
- ticket:      bf858e3dc6c7fd4493d7b7af66007f1a
- issue:       #316（短上下文的时间去哪了 —— 可相加的墙钟构成；接 #309 的「机制未立」）
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
- stage:       只剖析，不改源码。两个 T 点（T≈480 / T≈1850）各一轮分解。
- why:         #309 定下了形状（tiles 4/7/8/11/15 → +3.31/+3.17/+4.80/+7.43(partial)/+13.06%），
               但机制没立。按 recipe measure-component-ceiling-before-optimizing 反推，
               MLP 占短请求墙钟只有 ~12%（分母 −28.6%）或 ~6.6%（分母 −50.3%）——
               **两个分母差一倍，正是本轮要把「反推」换成「实测」的理由。**
               480→850 是平台（−0.14 pp，在该点 0.77% 地板之内）= 份额这个杠杆在短段已饱和。
- no source edit: 钩子在运行时打在已导入的模块对象上
               （`m4a012._Slot.__call__` / `m4a012._GDN.__call__` / `m4a012.ane.Async`），
               每个模式之间拆掉。子进程开跑前检查 `enginetailor/` 与 `targets/` git 干净，
               否则拒跑 —— 分解必须能指名一个确切 commit。
- engine facts measured, not assumed:
               **32 层**（`engine.py:78-93`，`is_linear` 的 GDN 层硬断言 24 → 注意力层 8），
               所以每请求 **32 次** Core ML batch prediction，不是 MiniCPM5 的 42；
               每层的 `ane.Async(model, feeds)` 已经是**一次 batch 覆盖该层全部 tile**
               （`m4a012.py:2826-2828`），所以「合并 ANE 程序降调用次数」只能指**跨层**合并，
               tile 那一级已经合过了。MiniCPM5 的 1.53 ms/call **不迁移**，本轮实测。
- method:      同一进程内四个模式、对称排序 `P W A S S A W P`，每个模式 16 例：
                 P  生产      不挂任何钩子             → 真实墙钟
                 W  钩子对照  挂钩子但不 mx.eval        → 给钩子本身定价
                 A  仅 ANE    只包 ane.Async           → 低扰动（predict 本就阻塞+join）
                 S  串行化    钩子 + 每站点 mx.eval     → 可相加分解
               MLX 惰性且本路径**故意重叠**（`m4a012.py:2824-2829`：排 handoff → async_eval
               GPU 份额 → 阻塞等 Core ML），**每站点强制同步恰好拆掉让引擎快的那个重叠**，
               所以不假装一个调度既是生产的又是可加的。
               `sum(S 站点) − P 墙钟` 作为**重叠项单独成行**，不摊进任何桶；
               钩子没看见的时间记为 **unattributed**，不并进「其他」。
- nesting:     `gdn.in_proj_*`/`out_proj` 在 `_GDN.__call__` **之内**（`gdn.total` 已含）；
               `mlp.ane_predict` 在 MLP slot **之内**（`mlp.total` 已含）——相加会重复计数。
               不相交的顶层是 {mlp.total, gdn.total, attn.{q,k,v,o}_proj}。
               `in_proj_b`/`in_proj_a` 不是 slot（`m4a012.py:2856`），按构造落在 `gdn.core` 里，
               这一点在输出里明写而不是悄悄吸收。
- material:    已有的真实请求，不是新造的 —— `grid-suite.json` sha256 `33e9b0bf2465f95b…`
               正是三份已归档段回执 pin 的那个值。0-511 与 1024-2047 两层各 16 例
               （4 domain × 2 lang × 2 rep）。8 模式 × 16 例 ×（2 预热 + 1 计时）= 384 次真实请求/轮。
- guard:       与 ABBA 驱动逐字相同的换页守卫（阈值 0、最多 3 次重试，VOID 的产物连日志一起删）
               + 同一组三把锁 + 同一个 settle 规则（swap ≤ 3584 MB）。
- arm:         `--arm shipped`（5632/1248 默认，即要解释其时间预算的那个引擎）。
               `--arm candidate`（CLEF_ANE_INT8=8352）走同一个 child，可逐行对比。
- scripts:     devlocal/clef-length-domain-suite/scripts/{decompose_child,decompose_driver,
               analyze_decompose}.py + run_decompose.sh
- to run:      zsh devlocal/clef-length-domain-suite/scripts/run_decompose.sh \
                 <0-511|1024-2047> <新的 out 目录> [shipped|candidate]
- acceptance-data state: protocol_contract.DATA_ROOT(m4) 仍 ABSENT；
               **本轮是归因，不是验收**，不声称任何 gate 结果。
