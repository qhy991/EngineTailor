---
run: asr-noise-audit-20261117
issue: 497
round: 106-A
kind: 零设备归档审计（只读 EXPERIENCE.md + 62 个 runs/ 归档；无模型加载、无设备命令、无源码改动）
device_runs: 0
lock_held: 未取（零设备）
base: 10f4bd01
verdict: 主因是「测不出」而不是「没收益」——19 次真正做了候选性能对比的 STOP 里 14 次 UNRESOLVED；另 9 次 A/A 标定自己 FAIL、19 次没做性能判定、2 次测量坏了；只有 5 次 NO-GAIN
date: 2026-11-17
---

# RESULT — 第 106-A 轮：ASR/M2 零收益真因

**一句话**：`qwen3-asr-17b-m2-bf16-offline-v1` 的 49 次 STOP 不能读成「62 次尝试、
零收益」。真正做过候选性能对比的只有 19 次：**14 次是「测不出」，5 次是「没收益」**；
另外 9 次是 A/A 标定自己失败（这正是噪声的直接证据），19 次是能力/诊断/资格化轮
（合同规定 STOP，根本没做性能判定），2 次是测量坏了。**结论是修度量，不是关 lane。**

## 0. 结论（先给判据要的二选一）

> **「有 14 次（若把 9 次 A/A 标定也算上则 23 次）是 UNRESOLVED；噪声源是共享 M2
> 主机的非平稳外部负载/内存压力 + 亚 5% 的效应量 + n=10 的配对设计；可用手段是独占
> 安静窗口、预注册更大 n、按 host load 分层采样；按现有 SD 投影，n=100 时聚合 90%
> 半宽约 1.0%，n≈336 时约 0.5%，安静窗口若把 SD 减半则再减半。下一步是修度量，不是
> 修模型。」**

三条独立依据：

1. **候选的最好点估计和 A/A 的零分布一样大。** 19 次候选对比里最大的 e2e 加速点估计是
   attention 的 **−4.53%**、prefill 的 **−4.21%**；而 9 组同源 A/A 的聚合偏差范围是
   **−4.05% … +4.58%**，其中 `24h-shared-view-aa` 用**完全相同的源码**跑出了 **−4.05%**。
   4.5% 的「收益」和 4.05% 的「零效应」在数上不可分。
2. **真正被配对区间判死的只有 5 次，其中 3 次是候选明显更慢。** mlp-gemv **+19.9%**、
   gqa-layout **+12.8%**、decoder-qkv **+13.6%** 的 AB 区间整段在慢侧；mlp-residual
   **+0.8%**、mlp-bm8 **+1.4%** 是 AA 过、点估计更慢、区间只能排除 >1–2% 的收益。
3. **剩下 30 次 STOP 根本不是「没收益」的证据。** 9 次是 A/A 标定（STOP 是合同规定的
   处置，失败的是标定本身）；19 次是能力/诊断/资格化轮（合同写死「STOP / archive_only /
   default OFF，无性能判定」）；2 次是 0 臂 / 0 replay。把它们计入「没收益」是类别错误。

同时要说清楚一件与 issue 预设不同的事：**按条数，最大的一类不是 UNRESOLVED，而是
「根本没测性能」的 19 条。** 只有在「真的做了候选对比」的 19 条里，UNRESOLVED 才是多数
（14/19）。所以「49 次 STOP 里最多次是 A/A 噪声超过效应量」这句话，对候选对比子集成立，
对全部 49 条不成立。

---

## 1. Part A — 49 次 STOP 逐条归因

### 1.1 口径与数据来源

- 台账：`EXPERIENCE.md:144-266`，`campaign-merge **asr-m2-*` 共 **62** 条
  = **13 FAIL + 49 STOP**（与 `runs/asr-m2-*` 的 62 个目录 1:1）。
- 每条 STOP 读 `runs/<slug>/RESULT.md` 的 front matter（`verdict`、`calibration_status`、
  `metric_before/after`、`direction_reason_code`）与正文 Judge/Decision 段。
- 标签定义（按 issue）：
  - **NO-GAIN**：候选确实更慢或相同，有配对区间支持；
  - **UNRESOLVED**：效应量小于 A/A 噪声，测不出来；
  - **BROKEN**：测量本身坏了（0 臂、0/224 replay、超时、worker 死）；
  - **OTHER**：别的（能力/诊断/资格化轮，没有做性能判定；或合同写死 STOP）。
- `gate=PASS` 与 STOP 不矛盾：`gate` 是数值/语义质量门，STOP 是**配对性能准入规则**
  （AA 中性 + AB `upper95<0` + 逐 case/state 护栏）。`gate=PASS` 只说明候选没把模型
  做坏，不说明它更快。

### 1.2 计数

| 标签 | 条数 | 构成 |
|---|---:|---|
| **NO-GAIN** | **5** | 3 条 AB 区间整段在更慢侧 + 2 条 AA 过、点估计更慢 |
| **UNRESOLVED** | **23** | **14 条候选对比** + **9 条 A/A 标定 FAIL** |
| **BROKEN** | **2** | `10h-shared-weights-aa-r2`（0/40 臂）、`24h-kv-growth-consumer`（0/224 replay） |
| **OTHER** | **19** | 5 条 astra 能力轮、4 条 10h 能力轮、3 条资格化、5 条诊断、2 条 custody |
| **合计** | **49** | |

> 如果把 9 条 A/A 标定单独看，候选对比的账是：**19 次 = 14 UNRESOLVED + 5 NO-GAIN**。

### 1.3 UNRESOLVED：14 次候选对比（噪声盖过效应量）

**端到端 source pair（10 次，全部 n=10 quartets，40 臂/480 请求）**

| # | run | 方向 | 点估计 B/A | 90% 区间（ratio） | upper95 | 判读 |
|---|---|---|---:|---|---:|---|
| 1 | `24h-shared-source-pair` | 共享权重残差 MSL | −0.99% | [0.9758, 1.0046] | +0.46% | 本组最紧的一条：若 A/A 过，可判「无 >0.5% 收益」；但同源 A/A 的最大偏差是 4.58% |
| 2 | `24h-attention-source-pair` | TG256 attention | **−4.53%** | [0.8359, 1.0903] | +8.65% | 区间宽 ±13%，4.5% 的收益和 0 不可分 |
| 3 | `24h-encoder-source-pair` | 整段 encoder compile | +1.19% | [0.9649, 1.0613] | +5.95% | 点估计在慢侧，但区间跨零 |
| 4 | `24h-prefill-source-pair` | 整段 prefill graph | **−4.21%** | [0.9004, 1.0191] | +1.89% | 点估计最好之一，upper95 仍为正 |
| 5 | `24h-qk-source-pair` | QK norm/RoPE | +1.52% | [0.9746, 1.0575] | +5.75% | 区间跨零 |
| 6 | `24h-gateup-source-pair` | gate/up 融合 | +1.21% | [0.9830, 1.0419] | +4.11% | 区间跨零 |
| 7 | `24h-constant-source-pair` | constant 位置表 | −0.82% | [−2.69%, +1.05%] | +1.05% | 区间跨零；一个 case 超护栏 |
| 8 | `24h-msl-kv-growth` | KV growth MSL | −3.52% | [0.9235, 1.0080] | +0.80% | 点估计好，upper95 仍为正 |
| 9 | `24h-msl-kv-init` | KV init MSL | +0.42% | [0.9842, 1.0246] | +2.43% | 区间跨零 |
| 10 | `24h-msl-kv-init-vec4` | KV init vec4 | −0.88% | [0.9644, 1.0187] | +1.85% | 区间跨零 |

这 10 条的 `upper95` 全部为正，按注册的稳定增益规则（`upper95<0` 才可 ENABLE）都不能
准入；但**不能准入 ≠ 没收益**。它们的点估计范围 −4.53%…+1.52%，其中 6 条在快侧。

**局部 op 级消费者（4 次，n=10 quartets × 18–27 个 state）**

| # | run | 局部点估计 | 判决与 AA |
|---|---|---|---|
| 11 | `op-head-tm8` | 30.543 → 27.153 ms（**−11.1%**） | AB `upper95<0`，但 AA 失败 5/12 state band → 不能准入 |
| 12 | `op-encoder-qkv` | 1.7073 → 1.6116 ms（**−5.6%**） | AA 失败 13/27 state band |
| 13 | `op-encoder-quartet` | 2.0393 → 1.9151 ms（**−6.1%**） | AA 失败 15/27 state band |
| 14 | `op-mlp-down-packed` | 2.4072 → 2.4785 ms（+3.0%） | AA 失败 11/18 state band；AB upper95 +7.4% |

**代表条目**：`24h-prefill-source-pair`（−4.21%，upper95 +1.89%）与
`op-head-tm8`（局部 −11.1%，AB 显著但 AA 挂 5 个 state）。这两条最能说明「测不出」：
一个在 e2e 上、一个在局部上，点估计都不小，却都卡在**控制组的噪声/逐状态带**上。

### 1.4 NO-GAIN：5 次（有配对区间支持）

| # | run | 点估计 | 配对证据 | 备注 |
|---|---|---|---:|---|
| 1 | `op-mlp-gemv` | 2.6660 → 3.1953 ms（**+19.9%**） | AB 区间 [+13.7%, +26.4%] 整段在慢侧；AA 失败 16/18 | 明确更慢 |
| 2 | `op-gqa-layout` | 1.1445 → 1.2911 ms（**+12.8%**） | AB 区间 [+4.9%, +21.3%] 整段在慢侧；AA 失败 21/27 | 明确更慢 |
| 3 | `op-decoder-qkv` | 1.3881 → 1.5770 ms（**+13.6%**） | AB 区间 [+10.3%, +16.9%] 整段在慢侧；AA 失败 23/27 | 明确更慢 |
| 4 | `op-mlp-residual` | 1.1710 → 1.1806 ms（+0.8%） | AA 全过；AB upper95 +1.09% | 点估计慢侧，区间只能排除 >1.1% 的收益 |
| 5 | `op-mlp-bm8` | 1.1856 → 1.2027 ms（+1.4%） | AA 全过；AB upper95 +1.79% | 点估计慢侧，区间只能排除 >1.8% 的收益 |

前 3 条是真正意义上的「这个候选更慢」；后 2 条的结论应读作「**在 ~1–2% 的分辨率下
没有收益**」，不是「物理上不可能有」。它们已经是 49 条里最接近「没空间」的证据。

### 1.5 BROKEN：2 次（测量本身坏了）

| # | run | 坏在哪 |
|---|---|---|
| 1 | `10h-shared-weights-aa-r2` | BF16 DLPack metadata export 失败，**0/40 臂**，标定 incomplete/not evaluated（PARKED） |
| 2 | `24h-kv-growth-consumer` | full-state capture proof invalid，**0/224 replay**，consumer 调用未执行（PARKED） |

### 1.6 A/A 标定本身：9 次（不是候选结论，是噪声的直接证据）

| # | run | 设计 | 聚合 B/A | \|dev\| | 90% 区间（ratio） | per-quartet log SD | 失败 case |
|---|---|---|---:|---:|---|---:|---:|
| 1 | `aa-calibration` | 40 个新进程/臂，10 quartets ABBA/BAAB | 1.04583 | **+4.58%** | [1.0184, 1.0741] | 4.59% | 3/6 |
| 2 | `aa-persistent-process` | 单解释器、每臂新 Engine | 1.03171 | +3.17% | [0.9975, 1.0671] | 5.82% | 2/6 |
| 3 | `aa-resident-engines` | 两个 label-owned 常驻 Engine | 1.01207 | +1.21% | [0.9884, 1.0363] | 4.08% | 2/6 |
| 4 | `aa-case-balanced` | 每 quartet 内 case 位置平衡 | 0.99868 | −0.13% | [0.9120, 1.0936]* | **15.66%** | **5/6** |
| 5 | `aa-shared-engine` | 单 Engine + 位置平衡 | 1.03731 | +3.73% | [0.9438, 1.1401] | **16.31%** | 3/6 |
| 6 | `aa-case-local` | case 内相邻配对 | 0.98382 | −1.62% | [0.9523, 1.0164] | 5.61% | 2/6 |
| 7 | `aa-position-balanced` | 精确 per-case 物理位置平衡（720 请求） | 1.00422 | +0.42% | [0.9843, 1.0246] | 3.47% | 1/6 |
| 8 | `astra-full-step-aa` | 编译 full-step 候选的同源 A/A | 1.00029 | +0.03% | [0.9567, 1.0458] | 7.68% | 2/6 |
| 9 | `24h-shared-view-aa` | 两个 source namespace 共享权重 | 0.95946 | **−4.05%** | [0.9023, 1.0203] | 10.60% | 3/6 |

\* 该区间由报告的 mean/SD 推算（`mean ± 1.833·SE`）；其余抄自报告。

**9/9 全部失败**：聚合 ±3% 带被 4/9 突破；per-case ±3% 带 9/9 至少有一个 case 失败。

### 1.7 OTHER：19 次（没有做性能判定）

| 类别 | 条目 | 为什么不能算「没收益」 |
|---|---|---|
| astra 能力轮（5） | `astra-msl-residual-rms`、`-single-simd`、`-consumer-compile`、`-block-compile`、`-full-step` | 合同要求「正确性 capability anchor 满足即 STOP/archive_only/default OFF，无性能准入」；没有配对 e2e |
| 10h 能力轮（4） | `10h-gateup-consumer-r3`、`10h-audio-encoder-compile-r1`、`10h-text-prefill-compile`、`10h-msl-qk-norm-rope` | 同上；有局部 timing（mixed），但没有 40 臂配对 e2e |
| 资格化（3） | `final-qualification`、`10h-final-qualification`、`op-final-qualification` | 同源资格化，`metric_before == metric_after`，是单点不是两臂；10h 那条还叠了进度违规 |
| 诊断（5） | `path-profile`、`observer-boundary-profile`、`24h-host-envelope`、`24h-kv-snapshot-consumer`、`24h-kv-init-consumer` | 只做路径/观察者/队列/消费者诊断，零候选 |
| custody（2） | `op-head-consumer`（stock 原生 head 诊断）、`op-head-receipt`（语义收据恢复） | 不产生新的性能对比；`op-head-receipt` 明确「adds no timing」 |

### 1.8 13 次 FAIL 也不支持「没收益」

| 类别 | 条数 | 例子 |
|---|---:|---|
| 启动器失败/0 臂 | 8 | `10h-gateup-consumer`、`-r1`、`-r2`、`10h-audio-encoder-compile`、`10h-shared-weights-aa`、`-r1`、`10h-msl-attention-tg256`、`-r1` |
| worker 超时/部分臂 | 3 | `10h-full-step-paired`（12/40）、`10h-msl-attention-tg256-r2`、`10h-shared-weights-source-pair`（29/40） |
| 实现/交付 | 2 | `op-gqa-pair`（pipeline 896 上限，0 候选输出）、`op-head-packed`（数值 PASS 但语义交付 FAIL/incomplete） |

这 13 条全部是**测量没做完**，同样不能被当作「候选没收益」。也就是说，62 次尝试里
真正能支持「没收益」的仍然只有 §1.4 的 5 条。

---

## 2. Part B — 如果主因是 UNRESOLVED，噪声源在哪

### 2.1 A/A 差值分布（9 组端到端同源对照）

- **聚合偏差**（B/A − 1）：**−4.05% … +4.58%**；\|dev\| 中位 **1.62%**、均值 2.11%、
  最大 **4.58%**。
- **per-quartet log SD**：**3.47% … 16.31%**，中位 **5.82%**。n=10 时聚合 90% 半宽
  中位约 **3.4%**、最宽约 **9.5%**。
- **per-case 比值**（54 个）：\|dev\| 中位 **2.57%**、p90 **8.33%**、最大 **+35.01%**
  （`aa-shared-engine` 的 wenet-aishell-zh，同源！）；**23/54 个 case 带（42.6%）在纯
  同源对照里就失败**。
- **逐 case 的 run-to-run SD**（9 组 A/A 的同一 case 比值）：qwen-zh **8.8%**、
  funasr-zh 3.1%、wenet-aishell-zh **12.5%**、qwen-en 4.6%、whisper-jfk-en 2.3%、
  wenet-librispeech-en 3.6%。**±3% 的 per-case 护栏落在 1 个 SD 以内**，所以同源也会挂。
- **局部 op 级 A/A**：state-band 失败 5/12（head-tm8）、7/12（head-consumer）、
  11/18（mlp-down-packed）、13/27（encoder-qkv）、15/27（encoder-quartet）、
  16/18（mlp-gemv）、21/27（gqa-layout）、23/27（decoder-qkv）；只有 mlp-residual、
  mlp-bm8 两组全过。**逐状态 ±3% 带在约一半 state 上过不了。**

读法：**聚合噪声（中位 1.6%）没有 per-case/逐状态噪声（中位 2.6%、p90 8.3%）大**。
这正是「STOP 的大多数形状是某个 case/某个 state 的带子挂了」，而不是聚合整体偏了。

### 2.2 效应量上限（X）vs 噪声（Y）

19 次候选对比的 e2e 点估计：**−4.53% … +1.52%**；局部 op 点估计：**−11.1% … +19.9%**。
最乐观的三条是 attention **−4.53%**、prefill **−4.21%**、KV growth **−3.52%**。

用归档自己的阶段份额估上限：

| 方向 | 物理上限（纸面） | 来源 |
|---|---|---|
| attention | 1.15 ms/次 × 129 次 decode ≈ 148 ms ÷ ~3.1 s ≈ **4.8%** | `24h-attention-source-pair` 的 attention envelope；`op-final-qualification` 的 decode 75.6% |
| MLP（gemv/down/residual） | 1.5 ms/次 × 129 次 ≈ 194 ms ÷ ~3.1 s ≈ **6.1%** | `op-mlp-*` 的 consumer median；同上 |
| encoder+prefill | 阶段份额 **23.5–32.4%**（整段替换才是上限） | `op-final-qualification` 23.46%；`aa-calibration` 32.44% |
| 单 case/state 局部收益 | 5–11%（head-tm8、encoder-qkv/quartet） | `op-*` 的局部点估计 |

**attention 的 −4.53% 已经接近「attention 变成免费」的 4.8% 物理上限；而同一台机器上
同源 A/A 能跑出 −4.05%。** MLP 的物理上限 ~6.1%，但实测候选是 +19.9%（更慢）。
所以在这条 lane 上：

> **X（单算子真实 e2e 效应）≈ 0–6%；Y（n=10 的聚合分辨能力）≈ 3.4%（90% 半宽，
> 中位），per-case 更差。X 与 Y 同量级；≤4.5% 的真实效应落在零分布的包络里。**

这就是「测不出」的量化含义，不是修辞。

### 2.3 他们试过哪几种 A/A 设计，每种解决什么、为什么不够

| # | 设计 | 想消掉的状态 | 结果 | 为什么不够 |
|---|---|---|---|---|
| 1 | `aa-calibration`：40 个新进程/臂 | 进程间残留 | +4.58%，qwen-zh +25% | 进程隔离后仍有大 drift；qwen-zh 是每个 quartet 的第一个 case，疑似冷启动/首触 |
| 2 | `aa-persistent-process`：单解释器 | 解释器/库初始化 | +3.17%，2 case | 解释器不是主因 |
| 3 | `aa-resident-engines`：两个常驻 Engine | 权重加载/模型生命周期 | +1.21%，2 case | 聚合降了，per-case 仍挂（qwen-zh −5.1%、funasr +4.9%） |
| 4 | `aa-case-balanced`：case 位置平衡 | case 顺序 × 时间 | −0.13%，但 **5/6 case 挂**，SD 15.7% | 位置平衡把聚合拉回零，却没降低 per-case 方差，反而最大 |
| 5 | `aa-shared-engine`：单 Engine | Engine 生命周期 | +3.73%，3 case，ratio 区间 [+14.0%, −5.6%] | 单 Engine 不降噪；CI 比 n=10 的理论值还宽 |
| 6 | `aa-case-local`：case 内相邻配对 | case 间时间漂移 | −1.62%，2 case（−3.2/−3.3%） | 相邻配对仍挂带，且点估计偏快侧 |
| 7 | `aa-position-balanced`：精确物理位置平衡（720 请求） | 首/非首位置效应 | +0.42%，仅 1 case 挂（qwen-en 0.96993 vs 下界 0.97087，差 0.1%） | **最接近过的一条**，但 per-case 带仍卡 0.1% |
| 8 | `astra-full-step-aa`：编译 full-step 候选自身 | 候选源码改变噪声结构 | +0.03%，2 case（wenet-zh +23.8%） | 换源码不解决噪声，反而引入新的 case 偏移 |
| 9 | `24h-shared-view-aa`：两个 source namespace 共享权重 | 源码视图/import 差异 | **−4.05%**，3 case | 同源能偏 −4%；这是「4% 级收益不可分」的直接证据 |

共同缺口：**9 组全是 n=10 quartets**，聚合 CI 半宽 2.0–9.5%；**没有一组在真正安静的
主机上跑**（见 §2.4）；**per-case 护栏 ±3% 落在逐 case 噪声 1 个 SD 以内**，所以设计
再巧也会挂。失败的方向不一致（−4.05%…+4.58%），更像非平稳 drift，而不是固定 label
偏置——固定偏置本可被 ABBA/BAAB 抵消。

### 2.4 没试过的降噪手段：逐条可行性 + 是否触红线

| 手段 | 试过吗 | 可行性 | 触判据红线？ |
|---|---|---|---|
| 固定进程/解释器/Engine/权重 backing | **试过 6 种**（#1–#5、#9） | 已证明不够 | 否 |
| 固定 request KV / feature / output 缓存 | 已按合同保持 fresh（不缓存） | 这是 workload 定义的一部分，不能拿来降噪 | 改它就是改 workload |
| 增加重复次数 n | **没试过**（全部 n=10） | 高；~3 min/quartet，n=100 ≈ 5 h/候选 | 否（不改阈值；但要预注册 n） |
| 用 paired differences 而不是比值 | 已经用了（quartet log ratio） | — | 否 |
| 缩小 case 集到最稳的 case | 没试过 | 会改变注册 workload/覆盖 | **是（owner 决定）** |
| 换一个噪声更小的指标（局部 consumer / 阶段延迟） | 局部 op 轮已做 | 局部 AA 也挂 state band；且不回答 e2e | **是（注册 metric，owner 决定）** |
| 换估计量（min-of-N、trimmed、中位数替代 geomean） | 没试过 | 会改注册判据/统计量 | **是（owner 决定）** |
| 放宽 ±3% / `upper95<0` | 没试过，也不该试 | — | **是（明确红线）** |
| 独占安静窗口（停掉其它 agent/进程） | **没试过**（所有归档都记录了重负载） | 最高价值；不改判据；需要 owner 给机器窗口 | 否 |
| 环境级固定：CPU/GPU QoS、禁 Spotlight/索引、避免 swap、thermal/power 监控 | 只观察，没控制 | 中高；不改判据 | 否 |
| 按 host load 分层/阻断采样（只收 load 在带内的 quartet） | 没试过 | 中；改采样协议，不改阈值 | **需要预注册**（不是阈值红线，但不能偷偷改） |
| 跨天重复独立 A/A + 候选 | 没试过 | 中；能验证非平稳性 | 否 |

**host 负载证据**（全部是归档里的关联观察，不是因果隔离）：

- `aa-case-balanced`：1-min load min/median/max **4.13 / 63.81 / 131.62**；swap 用量
  **8.7–11.1 GiB**；free memory 24–70%。
- `aa-shared-engine`：load **4.16 / 17.92 / 51.77**；swap **8.4–11.2 GiB**。
- `24h-attention-source-pair`：load 端点从 **7.4 / 8.1 / 36.5** 到 **83.5 / 117.5 / 121.5**；swap
  **11.1 → 13.2 GiB**。
- `24h-encoder-source-pair`：load **7.7 / 7.3 / 20.3 → 51.2 / 57.5 / 65.8**；swap **9.7 → 13.0 GiB**。

这些数字说明：**这台 M2 在测的时候不是安静的**。归档本身也说「associations, not
causes」，所以 §3 把它写成「最可能的噪声源」，并要求先做安静窗口的 A/A 验证。

### 2.5 n 的算术投影（投影，不是承诺）

用观测到的 per-quartet log SD 中位 **5.8%**，按 `1.833·SD/√n` 算聚合 90% 半宽：

| n（quartets） | 90% 半宽 | 约合墙钟（~3 min/quartet） |
|---:|---:|---:|
| 10（现状） | **3.4%** | 30 min |
| 40 | 1.6% | ~2 h |
| 100 | **1.0%** | ~5 h |
| 336 | **0.5%** | ~17 h |

结论：**在现有 5.8% 的 per-quartet SD 下，要把分辨能力压到 1% 需要 ~100 quartets；
要压到 0.5% 需要 ~336 quartets。** 若安静窗口把 SD 减半，同样的 n 可再减半。
这是「预计把 A/A 压到 Z%」的唯一诚实写法：Z 取决于 SD，而 SD 取决于主机是否安静——
所以先做一次 40-quartet 的 A/A 验证，而不是直接重跑候选。

---

## 3. Part C — 结论与下一步

### 3.1 二选一

**选第二种：修度量，不关 lane。**

- 说「ASR 方向确实没有空间」需要**在能分辨 1–2% 的机器上**跑出 NO-GAIN；现在 19 次
  候选对比里只有 5 次 NO-GAIN，且 3 次是候选明显更慢（+13–20%），不是「方向没有空间」。
- 说「14 次是 UNRESOLVED」是有数的：它们的点估计在 −4.53%…+1.52%，而 9 组同源 A/A 的
  聚合偏差是 −4.05%…+4.58%；最好的一条候选（attention −4.53%）和最好的一条零效应
  （shared-view −4.05%）在数上重叠。
- 唯一接近「无收益」的是 `shared-source-pair`（−0.99%，upper95 +0.46%）；如果 A/A 过，
  它可以判「无 >0.5% 收益」。但同源 A/A 的最大偏差是 4.58%，所以不能升级为 NO-GAIN。

### 3.2 建议顺序（都不改判据）

1. **零成本先做**：向 owner 要一个**独占的 M2 窗口**（停掉其它 agent/进程），记录
   load/swap/thermal；在同一窗口跑一次 **40-quartet 同源 A/A**（~2 h）。这是唯一能
   同时检验「噪声源是外部负载」和「n=40 够不够」的实验。
2. **若 40-quartet A/A 过**（聚合 ±3% + 全部 case 带）：用同一窗口重跑两个最有希望的
   source pair —— `prefill`（−4.21%）与 `attention`（−4.53%），各 40 臂。它们是目前
   唯二点估计 ≥4% 的候选。
3. **若 40-quartet 仍不过**：把 n 提到 100（~5 h/候选，聚合半宽 ~1.0%），并预注册
   按 load 分层的采样；仍不过，则接受「当前判据/套件下不可判」，请 owner 决定是否
   改指标/套件/估计量（红线，见 §2.4）。
4. **不要直接重跑全部 19 个候选**：在 3.4% 的半宽下重跑只会再得到一批 STOP；先修
   分辨能力，再谈候选。

### 3.3 需要 owner 决定的事

- **缩 case 集 / 换 metric / 换估计量**：三条都是判据红线，本轮不碰，只登记。
- **是否给独占窗口**：这是资源决定，不是技术决定；没有它，n=100 的 5 h/候选仍可能
  被外部负载污染。
- **是否接受「当前不可判」作为 lane 的阶段性结论**：如果既不给窗口也不加 n，那么
  这条 lane 的诚实状态是「49 次 STOP 中 14 次测不出、19 次没测、5 次没收益、2 次坏」，
  而不是「零收益」。

### 3.4 本轮局限

- **raw 证据不在 Git**：`.gitignore:24-27` 只保留 `runs/*/RESULT.md` 与 `META.md`；
  `analysis.json`、`raw.jsonl`、`arm-*.json`、`evidence/` 都不在仓库，本机也没有
  `/Users/haiyan-infiniai/Agent4Kernel` 归档盘。因此本轮**没有从原始样本重算区间/SD**，
  所有统计量抄自归档报告；由中位数能反推的聚合 B/A 已当场复核算术。这个限制不影响
  分类结论（分类依据是每份报告的判决段与 front matter），但影响「噪声分布」的精度。
- **host load 是关联，不是因果**：归档只记了前后端点和 1-min 快照，没有同步到每个
  quartet；所以 §2.4 的噪声源是「最可能项」，不是已隔离的因果。
- **计数口径**：本单标题写 47，正文与 `EXPERIENCE.md` 台账都是 49（62 − 13 FAIL），
  本轮按 49 计；如果标题的 47 是另一次筛选口径，需要 owner 说明，但不影响分类。
- **零设备**：本轮没有模型加载、没有 Metal 锁、没有新测量；§2.5 的 n 投影是算术，
  不是实测。

---

## 4. 交付与复现

- 本文与 `META.md` 是唯一新增文件；`runs/INDEX.md` 由 `scripts/build_run_index.py`
  重新生成。
- 复现本轮分类：解析 `EXPERIENCE.md` 的 `campaign-merge **asr-m2-*` 行（62 条），
  对每个 `runs/<slug>/RESULT.md` 读 front matter 与 Judge 段；§1.3–§1.7 的每一条都
  给出了可核对的点估计/区间/失败带数。
- `device_runs: 0`，两把 Metal 锁一次都没取。
