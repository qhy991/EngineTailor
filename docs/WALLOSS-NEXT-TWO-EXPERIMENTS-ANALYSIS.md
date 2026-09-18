# Wall-OSS 下一阶段两个实验：设计、证据与判定分析

更新时间：2026-07-28  
性质：只读实验设计与可行性分析；未启动 OMoE manager、worker 或 GPU 实验  
目标：把 megakernelization 从当前 Wall-OSS case study 推进为严格因果证据，并
判断是否存在值得实现的 SM100 arithmetic megakernel

## 结论摘要

下一阶段应当分成两个互相独立的实验：

1. **实验一：统一 environment epoch 的 execution-megakernel full
   ablation。**  
   目标不是继续优化，而是把当前跨 epoch 的代表性轨迹升级为可归因、可复现
   的 causal waterfall。它应复测 eager、RMSNorm、R6、R7、R9、R11 和 R12，
   使用同一软件/硬件 epoch、相邻阶段 paired A/B、直接 eager→R11 endpoint
   和统一 profile contract。

2. **实验二：R11 后的 SM100 native-GQA attention assembly feasibility
   experiment。**  
   目标是验证 arithmetic megakernel 是否能从 R11 的约 `72.09 ms` GPU busy
   中再回收至少 `4.01 ms`。现有证据只支持优先测试 action GQA attention：
   当前 360 个 attention kernels 共 `12.165514 ms`，仍显示为 SM80 FMHA，
   且执行前把 2 KV heads 实体扩成 16 heads。M=32 persistent GEMM、纯
   PDL/GDC、单独 CLC 或 grouped GEMM 都没有足够证据成为第一候选。

两个实验必须分开：

- 实验一只回答“已有 execution-boundary trajectory 是否在同一 epoch 下成立”；
- 实验二只回答“graph-level optimum 之后是否存在 ≥5% 的 device-arithmetic
  headroom”；
- 不得把实验二的候选混入实验一，否则无法区分历史收益与新 arithmetic
  收益。

---

# 实验一：同一 Epoch 的 Execution-Megakernel Full Ablation

## 1. 研究问题

当前轨迹为：

```text
profile anchor              684.920 ms
  -> fused RMSNorm          543.195 ms
  -> R6 suffix graph        189.405 ms
  -> R7 action graph        121.243 ms
  -> R9 vision+action        84.565 ms
  -> R11 prepared boundary   80.212 ms
  -> R12 whole-call          81.865 ms (STOP)
```

它清楚地表达了优化方向，但不同阶段来自不同实验 session/epoch。当前可以使用
阶段内 paired gain，却不能把所有节点当成一次统一 waterfall。

实验一要回答：

1. 所有 accepted gains 能否在同一 environment epoch 下复现？
2. 每一层 execution-boundary enlargement 的独立贡献是多少？
3. R11 是否仍是最优边界？
4. R12 的回退是否稳定，而不是一次 driver/GC 波动？
5. 从 eager 到 R11 的直接端点加速是多少？
6. latency 的下降分别来自 GPU busy、host submission、sync 还是 graph
   driver？

## 2. 预注册假设

### H1-A：已接受阶段保持收益方向

预期：

- eager→RMSNorm：至少不回退，目标复现约 `8.75%`；
- RMSNorm→R6：保持数量级最大收益，目标复现约 `71.7%`；
- R6→R7：目标复现约 `31.3%`；
- R7→R9：目标复现约 `32.4%`；
- R9→R11：达到预注册 `5%` bar；
- R11→R12：不能达到 `5%` WIN bar，且预期仍为回退或无显著收益。

这里“复现”不要求 rounded percentage 完全相等，而要求：

- 输出和 gate acceptance class 不变；
- paired gain 的方向一致；
- accepted step 仍超过各自预注册 bar；
- 置信区间和 raw samples 不支持相反结论。

### H1-B：端点收益显著，但小于把历史百分比相乘所得的伪结果

历史跨 epoch anchor 为 `684.920 -> 80.212 ms`，约 `8.539×`。统一 epoch
直接 eager→R11 measurement 才是可以写入论文 abstract/table 的总加速。

不能使用：

\[
\prod_i \mathrm{speedup}_i
\]

来代替端点实测，因为各历史 stage 的 baseline、process state 和 environment
不同。

### H1-C：R7、R9、R11 主要减少 host/runtime，而不是 device math

现有证据：

| 阶段 | wall gain | GPU busy 变化 |
|---|---:|---:|
| R7 | -55.291 ms | `74.449 -> 72.695 ms`，仅 -1.754 ms |
| R9 | -40.569 ms | `72.298 -> 71.743 ms`，仅 -0.555 ms |
| R11 | -5.008 ms | `72.111 -> 72.090 ms`，仅 -0.021 ms |

统一 epoch 应重现“wall 大幅下降、GPU busy 基本稳定”的机制特征。

## 3. 实验 Arms

建议在一个只用于 measurement 的 immutable worktree 中，暴露以下显式
default-off arms：

| Arm | 内容 | 预期状态 |
|---|---|---|
| A0 | official eager/reference contract | oracle |
| A1 | fused RMSNorm | accepted |
| A2 | R6 fixed-index suffix graph | accepted/default-off |
| A3 | R7 flat action graph | accepted/default-off |
| A4 | R9 vision + action sibling graphs | accepted/default-off |
| A5 | R11 certified prepared boundary | landing GO/default-off |
| A6 | R12 one whole-call graph | rejected/default-off |

不能仅通过 checkout 不同历史 worktree 顺序运行后拼表，因为那会重新引入代码
epoch 和 harness 差异。应从一个固定 measurement commit 调用冻结的 named
variants，并为每个 arm 保存：

- source commit；
- variant name；
- vendor/artifact SHA；
- graph body AST hash；
- model/checkpoint；
- environment fingerprint；
- candidate ownership和 borrowed-output 语义；
- benchmark/gate command。

如果 A0/A1 与 R6--R12 无法安全共存于同一 runtime，应保留一个统一的
外层 contract，并把 arm 绑定到 immutable executor adapter；不能通过
monkeypatch 改变 oracle。

## 4. 为什么使用相邻 Pair，而不是七模型常驻

七个模型/graph executors 同时常驻会引入：

- 不必要的显存压力；
- allocator 和 graph pool 相互影响；
- graph-owned pointer alias 风险；
- 不同 arm 的 RNG/counter/state 泄漏；
- measurement order 难以解释。

建议使用六组相邻 pairs：

```text
P01: A0 vs A1
P12: A1 vs A2
P23: A2 vs A3
P34: A3 vs A4
P45: A4 vs A5
P56: A5 vs A6
```

再增加一个端点 pair：

```text
P05: A0 vs A5
```

每个 pair 使用两个隔离 resident models/executors；两者之间不得共享：

- model parameters/buffers；
- graph pools；
- RNG state；
- replay counters；
- prepared tokens/capabilities；
- output tensors；
- allocator-owned persistent buffers。

## 5. 固定测量合同

保持当前 Wall-OSS contract：

| 项目 | 固定值 |
|---|---|
| model | `x-square-robot/wall-oss-0.5` |
| checkpoint | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| GPU | one NVIDIA B200 / SM100 |
| batch | 1 |
| images | face + right-wrist，448×448 |
| action | H=32，D=26 |
| flow | exactly 10 Euler updates |
| token bucket | full 638，prefix 606，action `[606:638)` |
| precision | checkpoint-native BF16，TF32 off |
| timing | complete `forward_candidate` |
| correctness | rel-L2 `<=8e-3`，cosine `>=0.999` |
| negative control | remove one Euler update，必须被拒绝 |

环境必须在整个实验冻结：

- GPU UUID、driver、CUDA、PyTorch、Wall-X、ANE commits；
- application clocks/power state 或等价稳定状态；
- CPU affinity、NUMA、后台负载；
- GC policy；
- model weights和artifact hashes；
- graph capture warmup；
- 环境变量与 backend selection；
- 不允许阶段间自动更新依赖。

## 6. Timing protocol

每个 pair：

1. 两个 arm 分别 cold load、bind、capture；
2. 每个 arm 2 次 warmup；
3. 7 个 synchronized samples/arm；
4. 严格 opposite-order：

```text
A B
B A
A B
B A
...
```

5. 保存每个 raw sample、顺序、GC events、clock/temperature/power receipt；
6. pair 完成后销毁进程，不复用到下一 pair；
7. 建议完整 pair sequence 至少重复 3 个 sessions，用于检查 day/session
   drift，而不是只增加同一进程中的伪重复。

论文主表使用：

- per-arm median；
- paired relative delta；
- paired absolute delta；
- bootstrap confidence interval 或明确的 raw-pair range；
- P90/P99 作为 tail 观察，不用它们替代预注册 median；
- direct P05 作为最终总加速。

现有 `2 warmups + 7 samples` 是 acceptance authority，不应为了得到更漂亮的
数字临时改变。额外 sessions 作为 reproducibility lane 单独报告。

## 7. Correctness protocol

每个 arm 在 timing 前必须完成：

1. observation seed 0/1 与 flow seed 0/1；
2. cold/warm outputs；
3. normalized/final action；
4. 两个 camera 的独立 freshness perturbation；
5. 72 个 prefix K/V；
6. graph capture/replay/object count；
7. unsupported shape `636/604` fail closed；
8. faithful family gate；
9. skipped-final-update negative control；
10. fresh process matrix。

允许的 acceptance class必须保持历史合同：

- graph-only、调度-only arm 应保持其 exact/bitwise class；
- RMSNorm 保持已接受的 faithful rel-L2/cosine class；
- 不能在 full ablation 中放宽某一阶段 gate 来换取完整曲线。

## 8. Profile protocol

每个 arm profile 一个 exact hot request，至少导出：

| 类别 | 指标 |
|---|---|
| end-to-end | wall、CPU self、host gap |
| device | timeline span、summed busy、kernel interval union |
| graph | graph count、`cudaGraphLaunch` count/duration、child count |
| outside work | graph 外 kernels/copies、D2H、scalar、stream sync |
| roles | attention、GEMM、copy/layout、norm、activation、RoPE |
| resources | peak memory、graph pool memory、capture time |
| tails | GC、outlier attribution、first-child launch delay |

该 profile 用于机制归因，不能替代 paired timing。

## 9. 结果表设计

### 9.1 Causal waterfall

| Pair | baseline | candidate | Δms | Δ% | correctness | verdict |
|---|---:|---:|---:|---:|---|---|
| A0→A1 | | | | | | |
| A1→A2 | | | | | | |
| A2→A3 | | | | | | |
| A3→A4 | | | | | | |
| A4→A5 | | | | | | |
| A5→A6 | | | | | | |

### 9.2 Direct endpoint

| Pair | baseline | candidate | speedup | reduction |
|---|---:|---:|---:|---:|
| A0→A5 | | | | |

### 9.3 Mechanism decomposition

```text
wall latency
  = device interval
  + host/runtime exposed gap
  + graph-driver/launch overhead
  + synchronization
```

图中必须把 “summed busy” 与 “timeline span” 分开，避免并发 kernel 时把 busy
求和错误解释为 wall。

## 10. GO/STOP 判定

实验一不是新 candidate 开发，因此最终不是“merge GO”，而是论文证据判定：

### Evidence GO

- A1--A5 correctness/gate acceptance class 全部复现；
- accepted stage 的 paired gain 方向与 bar 复现；
- A5 仍为最低 accepted latency；
- A6 仍未超过 A5 的 5% bar；
- P05 direct endpoint 与相邻 pair 路线不存在无法解释的矛盾；
- profile 支持 host/runtime→device-bound 的机制转变。

### Evidence PARTIAL

- correctness 全通过，但一个历史 gain 落入当前 epoch noise；
- direct endpoint仍显著；
- 必须把该阶段写成 environment-sensitive，而不是删除结果。

### Evidence STOP

- 任一 arm 不能复现历史 correctness class；
- variant source/body hash 不一致；
- pair 共享状态；
- raw order/GC/environment receipt 缺失；
- 只有跨 worktree 非配对数字，无法形成同 epoch ablation。

## 11. 实验一能够带来的论文提升

成功后，可以把：

> representative optimization trajectory

升级为：

> same-epoch causal execution-boundary ablation

并正式回答每一级 megakernelization 的独立贡献，而不是只呈现工程优化历程。

---

# 实验二：SM100 Native-GQA Attention Assembly

## 12. 为什么实验二选择 Attention，而不是直接写 Persistent GEMM

R11 的最终 profile：

| 项目 | 数值 |
|---|---:|
| R11 median | `80.212460 ms` |
| 5% target | `<=76.201837 ms` |
| 需要净回收 | `>=4.010623 ms` |
| total GPU busy | `72.090181 ms` |
| graph child busy | `71.971978 ms` |
| action graph span | `63.811323 ms` |
| vision graph span | `7.888048 ms` |

Action graph role breakdown：

| 角色 | busy |
|---|---:|
| copy/gather/fill/cat | `30.153764 ms` |
| attention | `12.165514 ms` |
| GEMM | `11.314183 ms` |
| activation/multiply | `4.198491 ms` |
| norm/reduction | `3.053624 ms` |
| RoPE | `0.899527 ms` |

当前 action attention：

- 36 layers × 10 transformer passes = 360 calls；
- Q heads = 16；
- KV heads = 2；
- head dim = 128；
- postfix Q shape 为 `[1,16,32,128]`；
- native K/V 为 `[1,2,638,128]`；
- 当前先把 K/V materialize 到 16 heads，再进入
  `fmha_cutlassF_bf16_aligned_64x128_rf_sm80`；
- 每个 action graph 的 KV `2 -> 16` head logical write payload 约
  `1,794.375 MiB`，另有 cat/staging。

因此 attention assembly 同时瞄准：

1. 旧 SM80 FMHA backend；
2. 2→16 head 的冗余实体 repeat；
3. K/V cat/layout/materialization；
4. 360 次固定小-Q attention 调用。

保守只计算 attention busy，`12.165514 ms` 要净省 `4.010623 ms`，至少需要
降低：

\[
4.010623 / 12.165514 = 32.97\%
\]

考虑 integration glue，isolated assembly 应预注册 `>=4.1 ms` 净省，即约
`33.7%`。

## 13. 预注册假设

### H2-A：native GQA 可以删除 KV head materialization

候选直接接受：

```text
Q: [1, 16, q_len, 128]
K: [1,  2, kv_len, 128]
V: [1,  2, kv_len, 128]
```

由 kernel 内部用 `q_head -> kv_head` 映射共享 K/V，而不是在 HBM 中把
2 heads 展开成 16 heads。

### H2-B：SM100-native path 对固定小-Q shape 至少净省 4.1 ms/request

这不是由公开 FA4 长序列数字推导，而必须在 Wall-OSS 两个真实 shape 上实测：

- full：Q=638，KV=638；
- postfix：Q=32，KV=638。

最终按真实执行频次加权，不能只展示单个最快 shape。

### H2-C：如果 exact/faithful gate 或 5% e2e bar 未通过，R11 保持最优

实验二即使 STOP，也有研究价值：它会证明当前 graph-level optimum 已经进入
device-math saturation，且公开 SM100 attention 技术不能直接迁移到该小-Q
GQA contract。

## 14. Candidate ladder

遵循 reuse-first：

| Candidate | 内容 | 进入条件 |
|---|---|---|
| B0 | 当前 expanded-KV + SM80 FMHA | baseline |
| B1 | 现成 SM100 library/native GQA path | API/shape/precision 支持 |
| B2 | 现成 SM100 kernel的最小 adapter/assembly | B1 接口存在额外 materialization |
| B3 | CuTe DSL/CUDA custom kernel | 只有 B1/B2 未过性能，但 NCU 证明仍有 ≥4.1 ms ceiling |

不允许从 B0 直接跳到 B3。否则无法判断收益来自 SM100 backend、GQA layout，
还是自定义代码。

## 15. Stage 0：只读 baseline characterization

在改代码前锁定：

1. 360 个 FMHA kernels 的 exact names、grid、duration distribution；
2. full 与 postfix attention 分开计时；
3. K/V cat、repeat、contiguous、copy 的 kernel chain；
4. current cubin 的 SASS/PTX；
5. 是否已启用 PDL/GDC；
6. DRAM/L2 bytes；
7. SM/tensor-pipe utilization；
8. active warps/occupancy；
9. stalls 和 waves；
10. output hashes和逐层 reference tensors。

NCU 关注：

- duration；
- DRAM/L2 read/write throughput和bytes；
- SM/tensor-pipe active；
- achieved occupancy/active warps；
- grid size与waves；
- memory dependency、barrier、not-selected等 stalls；
- launch/configuration；
- replay pass 必须固定且不能改变输入状态。

SASS/ptxas 关注：

- 当前 SM80 backend是否真的只生成旧架构路径；
- 候选是否出现 `tcgen05`、TMEM、TMA 相关指令；
- registers/thread；
- static/dynamic shared memory；
- local memory和spills；
- 1-SM 与 2-SM schedule 的资源差异。

不能根据 kernel 名 `sm80` 或 `nvjet_tst` 单独下结论；binary evidence 才是
authority。

## 16. Stage 1：isolated op differential

固定输入集合：

| case | Q | K/V | mask/causal | frequency weight |
|---|---|---|---|---:|
| full | `[1,16,638,128]` | `[1,2,638,128]` | exact current semantics | 36 |
| postfix | `[1,16,32,128]` | `[1,2,638,128]` | exact current semantics | 324 |

需要覆盖：

- observation seeds 0/1；
- cold/warm buffers；
- prefix/current K/V content变化；
- mask boundary；
- head mapping；
- BF16 accumulation/output order；
- non-contiguous/stride contract；
- alias和pointer stability。

正确性顺序：

1. per-call output `torch.equal`；
2. max-abs、rel-L2、cosine 作为诊断；
3. 每层 attention output；
4. 下一层 hidden；
5. 72 prefix K/V；
6. normalized/final action frozen hash；
7. faithful family gate；
8. skipped-final-update control。

现有 R11 是 exact graph transformation。若候选只能达到 family faithful 而不
bitwise，必须在任务开始前明确注册新的 acceptance class；不能在看到性能后
临时放宽。

## 17. Stage 2：isolated performance

同进程、交替测量：

```text
B0 B1
B1 B0
...
```

分别报告：

- full attention；
- postfix attention；
- KV assembly；
- attention+assembly total；
- 按 `36 full-layer calls + 324 postfix-layer calls` 的 request-weighted total。

升级到 graph integration 的硬门：

```text
weighted attention+assembly net saving >= 4.1 ms/request
```

如果只减少 kernel 数但没有减少该 assembly 的总 device interval，不升级。

## 18. Stage 3：R11 graph integration

只有 Stage 1/2 通过后，才创建一个新的 explicit/default-off R11-derived arm：

```text
R11 vision graph
  -> unchanged certified prepared boundary
  -> action graph with native-GQA attention assembly
```

保持不变：

- R11 graph ownership/lifetime；
- prepared tokens/capabilities；
- entry noise/RNG；
- 10-step Euler semantics；
- finalizer；
- eager oracle；
- global default；
- unsupported shape fail-closed；
- all non-attention math。

正式 paired bar：

| 项目 | 要求 |
|---|---|
| R11 baseline | same-process isolated resident model |
| warmup/repeats | 2 + 7 |
| order | opposite-order |
| median target | `<=76.201837 ms` |
| relative | `>=5%` |
| absolute/noise | exceed `max(2%, 2 ms)` |
| GPU busy | 不得因候选显著回退 |
| correctness | 预注册 exact/faithful class全部通过 |
| negative control | 必须继续 convict |

## 19. Blackwell 技术适用性

本节使用 KernelWiki；其中以下页面均为 `source-reported`，不能把外部 shape
的性能直接外推到 Wall-OSS：

| 技术 | KernelWiki page/id | 对实验二的判断 |
|---|---|---|
| low SM utilization | `wiki/patterns/low-sm-utilization.md` / `pattern-low-sm-utilization` | 先看 grid/waves，不能看到小 M 就默认 persistent |
| persistent/CLC | `wiki/techniques/persistent-kernels.md` / `technique-persistent-kernels` | 建议 output tiles 至少为 SM 数 2–3×；小问题可能不值开销 |
| PDL/GDC | `wiki/hardware/pdl-gdc.md` / `hw-pdl-gdc` | SM100 默认启用；现有 graph 空洞不足 1 ms，不是独立 5% 方向 |
| epilogue fusion | `wiki/techniques/epilogue-fusion.md` / `technique-epilogue-fusion` | 可作为以后 MLP 候选，但不是第一实验 |
| gated dual GEMM | `wiki/kernels/gated-dual-gemm.md` / `kernel-gated-dual-gemm` | TMEM 双 accumulator有机制价值，但公开 shape 与 dtype 不同 |
| FlashAttention-4 | `wiki/kernels/flash-attention-4.md` / `kernel-flash-attention-4` | SM100 attention设计参考；长序列吞吐不能外推到 Q=32 |

需要明确隔离的公开性能 claim：

| page | GPU | dtype | shape | metric | value | source |
|---|---|---|---|---|---:|---|
| gated dual GEMM | B200 | NVFP4 | `M=1024,N=2×2048,K=7168` | latency | `18.5 µs` | `contest-gpumode-p3` |
| FlashAttention-4 | B200 | BF16 | `seqlen=8192, headdim=128` | throughput/utilization | `1605 TFLOPS / 71%` | `doc-flash-attention-4` |

Wall-OSS 的关键 shape 是 BF16、Q=32/KV=638 或 Q=638/KV=638。因此上表只能
证明 SM100 存在相关实现机制，不能作为 Wall-OSS 预期收益。

### 为什么暂不选择 M=32 persistent GEMM

M=32 action GEMM：

| role | approximate output tiles |
|---|---:|
| QKV | 10 |
| O | 4 |
| gate-up | 16 |
| down | 4 |

B200 有 148 SM。这些问题远少于一波 SM，更不满足 2–3×SM tiles；36 layers
和 9 postfix steps 之间又有严格数据依赖，不能拼成一个同时 ready 的 CLC
queue。

现有 M=32 GEMM 总 busy 为 `7.503 ms`。要达到 5% e2e，候选必须降到约
`3.492 ms`，即相对当前 `nvjet_tst_*` 至少快 `53.5%`。在 NCU/SASS 证明当前
backend存在这一差距前，只能做 microbenchmark probe，不能作为第二实验主线。

### 为什么暂不选择 SwiGLU epilogue

vision + action 的 SiLU/Mul 理论可删除 busy 约 `4.494 ms`，只比
`4.010623 ms` 门槛多 `0.483 ms`。候选 epilogue 本身、数值保护和 integration
只要超过这点余量就会失败，所以优先级低于 12.166 ms 的 attention assembly。

### 为什么纯 PDL/GDC 不够

当前 action graph kernel-union 空洞约 `0.593 ms`，vision 约 `0.035 ms`。
即使无成本全部消除，也只有约 `0.78%` e2e，不足以单独达到 5%。

## 20. 实验二 GO/STOP 决策树

```text
baseline NCU/SASS 是否证明旧 backend/materialization 有 >=4.1 ms ceiling?
  no  -> STOP，R11 定义为当前 arithmetic floor
  yes
   |
   v
native-GQA op 是否通过预注册 numerical class?
  no  -> STOP correctness
  yes
   |
   v
weighted isolated assembly 是否净省 >=4.1 ms?
  no  -> STOP performance，保留为 CONDITIONAL recipe
  yes
   |
   v
R11-derived full graph 是否 <=76.201837 ms 且通过全部 gate?
  no  -> STOP integration/performance
  yes -> arithmetic-megakernel WIN，进入独立 landing verify
```

## 21. 实验二的可能结果与论文含义

### Outcome A：native GQA WIN

可支持：

- execution megakernel之后仍能通过 arithmetic assembly继续优化；
- graph boundary search 与 device kernel search 是连续的两层方法；
- 删除模型语义上冗余的 KV materialization 比扩大 graph 更有效；
- Wall-OSS 主线从 M4 execution megakernel进入 M6 arithmetic megakernel。

### Outcome B：op 快，但 full e2e <5%

结论：

- isolated kernel speedup 不能替代 model-level metric；
- 保留 recipe，但 R11仍是 accepted optimum；
- 这是 OMoE end-to-end gate 的正面证据。

### Outcome C：numerical STOP

结论：

- attention reduction/softmax order 是 arithmetic megakernel 的精度边界；
- R8 的 RoPE失败与该结果共同说明 real-layer/model-level differential 的必要性。

### Outcome D：baseline已是 SM100-efficient

结论：

- kernel name造成的 “SM80” 假设被 binary/NCU推翻；
- 不实现自定义 kernel；
- 把 R11 定义为该 contract 的 measured saturation point。

任何一个 Outcome 都可以形成研究结论；不能把“必须 WIN”作为实验成功定义。

---

# 两个实验之间的论文关系

## 22. 证据链

```text
实验一
  同 epoch 证明 execution boundary 的因果收益
       |
       v
  确认 R11 是 graph-level optimum
       |
       v
实验二
  从 R11 device floor 检验 arithmetic boundary
       |
       +--> WIN: execution -> arithmetic 的完整优化主线
       |
       +--> STOP: 识别 arithmetic saturation / numerical boundary
```

实验一回答“过去的路线是否科学成立”；实验二回答“下一步是否值得实现”。

## 23. 推荐图表

实验一：

1. same-epoch latency waterfall；
2. wall / GPU busy / host gap stacked decomposition；
3. accepted solid path + rejected dashed branches；
4. capture cost、memory 和 tail table。

实验二：

1. action graph role breakdown；
2. current expanded-GQA 与 native-GQA dataflow；
3. KV logical materialization bytes；
4. current/candidate NCU roofline与waves；
5. isolated saving→full e2e saving funnel；
6. GO/STOP decision tree。

## 24. 最终优先级

如果以后执行，顺序必须是：

1. 先完成实验一，冻结同 epoch R11 baseline和论文因果曲线；
2. 再执行实验二 Stage 0 baseline NCU/SASS；
3. 只有 ceiling成立才进入 native-GQA op prototype；
4. 只有 isolated `>=4.1 ms` 才修改 R11-derived action graph；
5. 任一 gate失败立即 STOP并写回 OMoE memory。

不能并行修改 full-ablation arms 和 arithmetic candidate，否则实验一的
measurement commit不再稳定。

## 25. 当前分析状态

截至本文：

- 两个实验的 hypothesis、arms、measurement contract、accuracy contract、
  performance bars、profile requirements 和 GO/STOP branches 已定义；
- 没有创建任务 worktree；
- 没有启动 OMoE manager/worker；
- 没有占用 GPU；
- 没有生成新的实验结果；
- 所有数值来自已归档的 R6--R12 evidence和只读 KernelWiki。

## 相关材料

- [Megakernel as a model-optimization thesis](MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md)
- [Wall-OSS OMoE trajectory and breakdown](WALLOSS-B200-OMOE-TRAJECTORY.md)
- [Fixed-contract VLA megagraph ladder](../recipes/fixed-contract-vla-megagraph-ladder.md)
- [Wall-OSS trajectory manifest](../paper/manifests/walloss05-b200-optimization-trajectory-20260728.json)
- `$HOME/megakernel-analysis/r12_arithmetic_megakernel_feasibility.md`
- `$HOME/ane-walloss05-b200-prepared-padding-r11/RESULT.md`
- `$HOME/ane-walloss05-b200-whole-call-graph-r12/runs/walloss05-b200-whole-call-graph-r12/RESULT.md`

