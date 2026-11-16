# RESULT — 逐层 GPU/ANE 流水可行性扫描（#229，第 89 轮）

- target: **MiniCPM-OCR-Jev / Apple M4 mini**，row **655**（T=2786，最长的合格行）
- kind: **measurement-only / archive_only** —— 零源码改动、零 gate、零 candidate、零合并
- base `71466221`，预登记提交 `b62c7e1b`（`device_runs: 0`，设备运行之前推送）
- 四次设备运行，全程双 Metal 锁；**八个测量窗口的 swapouts 增长全为 0、thermal 全为 0，无一 VOID**

---

## 0. 一句话结论

> **问：MLP 投影之外，还有哪些子层值得进 ANE lane？**
> **答：没有。一个都没有。**

两条 lane **已经是平衡的**（GPU 1147.3 ms / ANE 1121.3 ms，比值 1.023）。
重叠窗口是 `min(a, g)`，而完美重叠的下界是 `max(a, g)` —— 在两条 lane 本就等长时，
**把任何工作从一条搬到另一条，只会让 `max(a, g)` 变大**。最大的那个候选
（GDN `in_proj_qkv`，占 GPU lane 的 30.0%）搬上 ANE 会让下界 **+23.7%**，
另加 74.6 ms 的新 join。

**但本轮真正的发现不是这个答案，而是这个**：今天的 schedule 跑在 1803.5 ms，
而它自己的完美重叠下界是 **1147.3 ms** —— **中间有 656 ms（占整个文本 forward 的 36%）
不属于任何一条 lane，是调度损耗**。这比任何子层搬迁的赌注都大，且不需要新程序、
不增加常驻、没有精度风险。第 §5 节给出它的去向，第 §6 节说明为什么最直觉的修法
（加深预取）**实测会让它更糟 41.8%**。

---

## 1. 预登记的假设被证伪了（先说这个）

META.md 在任何测量之前写下 **H1**：

> 重叠窗口是 `min(a, g)`。`runs/jev-m4-lane-probe` 已测得 ANE predict 占整请求 42–44%，
> 是最大单项，所以 `a > g`，lane 是 ANE-bound；搬运任何 GPU 子层到 ANE 会同时抬高 `a`
> 并压低 `g`，净效应为负。
> **证伪条件**：实测 `g > a`。

**实测 `g/a = 1.023`。证伪条件触发了**，虽然只是弱触发。

H1 的**前提是错的**：ANE lane 并不占优。它在 wall time 上看起来占 63.5% 的 forward，
但那是因为 `predict` 的 wall 里**包含了等待**；把 GPU 拿掉单独测，ANE lane 只有 884.6 ms。
之前那个「42–44%」是 wall 占比，不是 lane 成本，我当初据此推 ANE-bound 是读错了量。

H1 的**结论侥幸成立，但靠的是另一个机制**：不是 ANE 饱和，而是**两条 lane 恰好等长**。
这两件事对「该不该搬」给出同样的答案，但对「下一步该做什么」给出完全相反的答案 ——
ANE 饱和意味着无路可走；lane 平衡意味着**瓶颈在调度，不在放置**。所以这个区分不是文字游戏。

按预登记规则，`g > a` 触发后我**照章走完了 Part B 的三个条件**（§7），没有因为
结论没变就把它跳过去。

---

## 2. 方法

**不改源码。** 插桩是进程内把 `ane.py:_wavefront_forward` 的**忠实副本**装到
`Qwen3_5Model.__call__` 上（与 `_BoundMethod` 同样的装法），逐行对齐，`# FAITHFUL` 标注。
每个 arm 都先与**未插桩的 production forward** 对拍：

| arm | 作用 | 位异构检查 |
|---|---|---|
| `schedule` | 真实流水，只在**本来就阻塞的点**加计时器，不增删任何 `eval` | **bit-exact ✓** |
| `prefix` | 同上，但循环前先 `mx.eval(h)`，把 vision 前缀从 unit 0 的账上摘出来 | **bit-exact ✓** |
| `gpu_only` | 同一 schedule，`predict` 换成同形状 zeros，**ANE 完全不调用** | **必须 ≠ ✓**（对照成立） |
| `split` | `predict` 返回后立刻 `mx.eval(prev_r)`，把 `t_down` 劈成两段 | **bit-exact ✓** |
| `noprefetch` | 去掉预取，单 lane 对照 | **bit-exact ✓** |
| `depth2` | 预取深度 1→2 | **bit-exact ✓** |
| `inventory` | **故意串行化**，每个子层单独 `mx.eval` 定价 | 不是 schedule，见下 |

两个设计点值得说清楚：

- **`gpu_only` 必须对不上**。它绕过了 ANE，层 0 之后的值按构造就是错的。
  它 `bit_exact=False` 正是**对照生效的证据**：若它还能对上，说明 ANE 根本没在算。
  它只测时间，而形状与被计时的算子一个没变。
- **`inventory` 是上界，不是 schedule**。串行化消除了重叠，所以每个数都是该子层
  对 GPU lane 贡献的**上界**。本报告只用它的**占比**，lane 的**总量**一律取
  `gpu_only` 的实测值（1147.3 ms），不把串行化的 1645.3 ms 当作 lane 成本。
- **`split` 是调度中性的**：下一轮的 `np.asarray(feed)` 本来就会阻塞在同一个 mixer 上，
  把这个等待挪到本轮只是**换个地方记账，没有新增**。它 bit-exact 支持这一点。

---

## 3. 请求的真实构成

```
request                                3182.7 ms  100.0%
  prefix: vision tower + embed         1310.3 ms   41.2%   <- 比任何一条 lane 都大
  text wavefront forward               1803.5 ms   56.7%
  rest (classifier head, host)            68.9 ms    2.2%
```

**第一个意外**：`runs/jev-m4-lane-probe` 把 430.3 / 1703.0 ms 记在
「GPU→host `np.asarray(feed)`」名下，两次修订互相矛盾、当时未能归因。
**现在归清楚了**：那是 **vision tower**。

本轮 run 1 在 `t_feed_submit` 上看到 1184.7 ms，而中位数只有 0.256 ms；
逐 unit 拆开，**1174.8 ms 全部落在 idx=0 一个 unit 上** —— MLX 是惰性的，
整个视觉塔排在队列里没人 flush，直到文本栈第一次 `mx.async_eval` 才兑现。
它既不是 wavefront 的成本，也不是 handoff 的成本。`prefix` arm 把
`mx.eval(h)` 提到循环之前，这笔钱就干净地落在自己名下：**1310.3 ms**。

> 这条对 #229 本身是旁证，但它纠正了上一轮 probe 的一处归因错误，
> 且指出**整个请求里最大的单块是视觉塔，不是文本栈的任何部分**。

---

## 4. 两条 lane（核心测量）

```
GPU lane  g   gpu_only arm（ANE 从不调用）             1147.3 ms
ANE lane  a   三个 arm，GPU 并发                       1121.3 ms   [1145.5 1121.3 1073.6]
ANE lane  a   noprefetch arm，GPU 空闲                  884.6 ms
              => ANE lane 的并发代价                     +26.8%
ratio g / a                                              1.023
重叠窗口 min(a, g)                                      1121.3 ms
```

**第二个意外，也是本轮最重要的机制发现：两条 lane 互相抢。**
同一个 Core ML 程序、同一批输入，GPU 空闲时 `predict` 合计 884.6 ms，
GPU 并发时涨到 1073.6–1145.5 ms，**+26.8%**。

这直接推翻了「ANE 的影子是白捡的」这个隐含假设。把工作搬上 ANE 的代价，
**比它单独测出来的价格贵约 27%**，而且这笔涨价会落在**已经和 GPU 等长**的那条 lane 上。

整体吞吐因此远没有 2×：

```
串行下界 a_solo + g                                    2031.9 ms
实测串行（noprefetch arm）                             2493.2 ms
今天的 schedule（depth1）                              1803.5 ms
=> 并发实际交付                                           1.127x
=> 预取值多少钱（noprefetch − depth1）                   689.7 ms
```

**现有的一单位预取是有效的，值 689.7 ms**，这点要讲清楚：本轮不是在说调度写坏了。
它是在说这个调度**已经拿到的**和**理论上限**之间还差 656 ms。

---

## 5. 那 656 ms 去哪了

`split` arm 把 `t_down` 劈开后：

```
GPU lane 总量                                          1147.3 ms
  藏进 predict 窗口的                                    515.9 ms   (45.0%)
  mixer 余量：没塞进窗口的部分                           523.9 ms   (45.7%)
  mixer 之后的主机链 layernorm+build_feed+copy           107.6 ms   ( 9.4%)
```

逐 unit 看：一个 ~23.9 ms 的 mixer 紧挨着提交给 GPU，随后是一个 ~23.4 ms 的
`predict` 窗口 —— 时间上**本该正好装下**，实际只装进去约 55%。
`t_down` 的中位数因此是 11.3 ms，而不是只剩主机链的 ~2.3 ms。

与 §4 的 +26.8% 合起来，一致的图景是：**两条 lane 并行时谁都跑不满速**。
把这归因到具体是内存带宽、Core ML 的 CPU 侧工作、还是 MLX 提交延迟，
**本轮没有测，不写**。它是下一轮的问题。

---

## 6. 加深预取：实测更糟 41.8%

最直觉的修法是让 GPU 多跑几个 unit。**依赖关系允许 depth=2**：
迭代 idx 结束时写入 `hks[k]`，而 unit idx+2 正是同一 chunk 上的下一个 unit，
恰在此刻变得可建；unit idx+1 的 chunk 在迭代 idx−1 末尾就已写好。
mixer 仍严格按 unit 序构建，所以每层的 `ArraysCache`/`KVCache` 依然先见 k=0 再见 k=1。

同进程内交错跑两个 arm（避免把主机漂移读成深度效应）：

```
arm        forward   predict      down   bit_exact
depth1      1803.5    1073.6     625.5     True
depth2      2557.0     970.6    1491.8     True      <- +41.8%
```

**两个 arm 都 bit-exact**，这证明上面那段依赖推理是对的 —— depth2 算出的是同一个答案，
只是慢得多。`t_down` 从 625.5 涨到 1491.8 ms，涨幅几乎就是全部劣化。

**最符合这个数的解释**（未单独测量，按此标注）：GPU 队列是顺序的。
多预取一个 unit，等于把**投机工作插在关键路径前面** —— 下一个 `feed` 必须排在
unit idx+2 的 mixer 后面才能兑现。深度越大，关键路径等得越久。

> **结论：一单位预取在当前队列纪律下已经是最优的。**
> 那 656 ms 不是靠加深预取能拿到的，`JEV_ANE_WAVEFRONT_K` 改 K 也不会改变这条
> （代码里 `prev_r` 恒为一个 unit，与 K 无关；而 `jev-k-sweep` 已测 K>2 另有代价）。

---

## 7. 逐子层表（#229 要的那张）

占比取自 `inventory` arm（串行上界，但**占比**可靠），总量锚在 `gpu_only` 实测的 1147.3 ms。
36 个 GDN unit + 12 个 full-attention unit = 48 units（`full_attention_interval=4`）。

| 子层 | 形状 | 占 GPU lane | 估计 ms | 值得进 ANE lane？ |
|---|---|---|---|---|
| GDN `in_proj_qkv` | 2048→6144 | **30.0%** | 344.1 | **否** —— 见下，下界 +23.7% |
| GDN conv1d+递推+norm+`out_proj` | — | 25.2% | 289.4 | 否 —— 递推不是 token-并行 GEMM，ANE 不适配 |
| FA RoPE+SDPA+`o_proj` | — | 11.7% | 134.6 | 否 —— 同上，且只有 12 个 unit |
| GDN `in_proj_z` | 2048→2048 | 10.7% | 122.2 | 否 —— 形状合适，但 lane 已平衡 |
| FA `q_proj` | 2048→4096 | 8.6% | 98.8 | 否 —— 同上，且仅 12 unit |
| `build_feed`（pad+transpose） | — | 3.1% | 35.6 | 否 —— 它**就是** handoff 本身 |
| `input_layernorm` | — | 2.3% | 26.3 | 否 —— ANE lesson：T≥512 时 GPU 更优 |
| 残差加 | — | 2.3% | 26.0 | 否 —— 搬过去的 handoff 比算还贵 |
| `post_attention_layernorm` | — | 1.8% | 20.7 | 否 —— 同上 |
| GDN `in_proj_b` / `in_proj_a` | 2048→16 | 1.6% | 18.4 | 否 —— 太小 |
| FA `k_proj` | 2048→512 | 1.5% | 17.5 | 否 —— 太小 |
| FA `v_proj` | 2048→512 | 1.2% | 13.7 | 否 —— 太小 |
| **全部输入投影合计** | 纯 GEMM | **65.3%** | **749.3** | **否 —— 理由见下** |

按「ANE 适配性」挑，输入投影是对的候选：它们占 GPU lane 的 **65.3%**，而且全是
token-并行的纯 GEMM —— 正是 ANE 擅长的形状。**但适配性不是判据，lane 平衡才是。**

### Part B 的三个条件（issue 规定，逐条，不自行放宽）

| # | 条件 | 判定 |
|---|---|---|
| 1 | qkv ≥ 5% of GPU critical path | **PASS** —— GDN `in_proj_qkv` 30.0%，FA q+k+v 11.3% |
| 2 | program 数 / 常驻在预算内 | **本轮未测 —— 写「未知」，不写区间** |
| 3 | 新 handoff ≪ qkv 的 ANE 时间 | **勉强**：predict 8.267 ms（internal 3.541），join 2.072 ms，比值 **0.251**。25% 不该叫「≪」 |

条件 2 诚实地标未知：#229 的预算要对照 atlas 的 `program_bytes` 与 L50 的 42-program
bound，而 `runs/minicpm5-wf-probe-3` 测到的约束是**系统 wired 内存**（每程序 ~117 MB），
不是 package 大小。本轮没测 wired，就不给数。已知的只有 package：
`in_proj_qkv` 程序 int8 **12.6 MB**，24 层共 ~302 MB package。

**条件 1 过了，但 Part B 的探针我没有做，理由必须说清楚**（这是偏离预登记触发器，
所以要给依据，不是悄悄跳过）：Part B 要测的那个量，**它要支撑的那笔账已经被 §4 判负了**，
而且差额是 lane 不平衡度的十倍：

```
把 GDN in_proj_qkv 搬上 ANE lane（按 ANE 的单独价，并发只会更贵）：
  GPU lane   1147.3 ->  803.2 ms
  ANE lane   1121.3 -> 1418.9 ms
  下界 max   1147.3 -> 1418.9 ms   +23.7%，另加 74.6 ms 新 join
```

lane 失衡度是 2.3%，这笔搬迁造成的下界劣化是 **23.7%**。再精确地测一遍
program 常驻，不会把 +23.7% 测成负数。花设备时间去测一个**无论结果如何都不改变决策**
的量，不是本轮该做的事。条件 2 因此留作未知而非 blocker。

### 一个顺带的、与时间无关的观察

给 `in_proj_qkv` 做 int8 per-channel 量化时，coremltools 报了
`RuntimeWarning: invalid value encountered in cast`（`optimize/_utils.py:294`）。
MLP 的三个权重量化时**没有**这个告警。这**不影响本轮任何计时结论**（计时与值无关），
但如果将来有人真要把这个投影放上 ANE，**它得先解释这个告警**，
否则就是 `runs/minicpm5-wf-probe-7` 那个「int8 ANE 程序输出非语言」的老故事重演。
记在这里，不在本轮展开。

---

## 8. 本轮没有回答的

- **656 ms 调度损耗的物理成因**：是内存带宽、Core ML 的 CPU 侧工作，还是 MLX 提交延迟？
  §5 只给了「两条 lane 并行时都跑不满」这个现象和 +26.8% 的幅度，**没有归因**。
- **program 常驻 / wired 内存**：未测（见上）。
- **vision tower（请求的 41.2%）**：本轮只是把它归清楚了，没有碰它。
  `runs/jev-m4-vision-ane-probe`、`runs/jev-vision-preblock-fuse` 是那条线。
- **只测了 row 655 一行**。另外三行合格行（1196 / 1481 / 1177，T=2733 / 2676 / 2288）未测。
  lane 平衡这个结论**在不同 T 上是否成立，本轮无法声称**。
- 不是 gate、不是 candidate、不是准入声明。没有任何东西被合并或被建议合并。

## 9. 主机账本

四次运行、八个测量窗口，全程双 Metal 锁（`/tmp/enginetailor-metal.lock` +
`~/.cache/enginetailor/metal-measure.lock`），`orchestrate.lock_run` 持有：

| 窗口 | swapouts Δ | thermal | VOID |
|---|---|---|---|
| run1 schedule / inventory | +0 / +0 | 0 / 0 | 否 / 否 |
| run2 prefix / gpu_only / qkv | +0 / +0 / +0 | 0 / 0 / 0 | 否 / 否 / 否 |
| run3 split / noprefetch | +0 / +0 | 0 / 0 | 否 / 否 |
| run4 depth1×3 + depth2×3（交错） | +0 | 0 | 否 |

- swap：开始 945.75 MB → 结束 **929.75 MB**（不升反降；红线 8 GB）
- 磁盘：47 → **35 GiB**（红线 12 GiB）。其中 **2.5 GB** 是 ANE 程序缓存
  （`~/.claude/cache/enginetailor-jev-ane-mlp`，1408 族 50 个条目，本轮重编了 int8 那批 ——
  owner 清理 30 GiB 时把它清掉了）。**其余约 9 GiB 不是本轮产生的，未归因。**
- 设备占用约 35 分钟（预算 ≤4 h），单进程，无并发作业。
- 临时 `.mlpackage` 已删除；`/tmp/r229/out-{1..4}` 四份 `report.json` 合计 440 KB。

---

## 附：插桩的 forward（可复现的那部分）

`.gitignore:24` 的 `/runs/*/**` 只放行 `RESULT.md` 与 `META.md`，脚本无法入库
（上一轮 `runs/jev-m4-lane-probe/probe/` 正是这样消失的），所以核心插桩内联在此。
四个 arm 只在标注处分叉；其余逐行对齐 `enginetailor/models/jev/ane.py:265-347`。

```python
def forward(wf, model, inputs, inputs_embeds, mask, position_ids, *, mode, depth):
    import mlx.core as mx
    lang = wf.lang
    h = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds   # FAITHFUL
    T = h.shape[1]

    t = time.perf_counter()          # prefix/gpu_only/split/depth arms only:
    mx.eval(h)                       # bill the lazily-queued vision tower to itself
    trace["t_prefix_ms"] = 1e3 * (time.perf_counter() - t)

    caches = [wf.ArraysCache(size=2) if l.is_linear else wf.KVCache()             # FAITHFUL
              for l in model.layers]                                              # (trap 1)
    wf._ensure_programs()                                                         # FAITHFUL
    k_count, pad = wf.k, wf.pad                                                   # FAITHFUL
    bounds = [round(i * T / k_count) for i in range(k_count + 1)]                 # FAITHFUL
    lens = [bounds[k] - bounds[k - 1] for k in range(1, k_count + 1)]             # FAITHFUL
    hks = [h[:, bounds[k]:bounds[k + 1], :] for k in range(k_count)]              # FAITHFUL

    def build_mixer(L, k, hk):                                                    # FAITHFUL
        layer = model.layers[L]
        fa_mask = lang._create_qwen3_5_attention_mask(hk, caches[model.fa_idx])
        ssm_mask = lang._create_qwen3_5_ssm_mask(hk, caches[model.ssm_idx])
        m = ssm_mask if layer.is_linear else fa_mask
        pos_k = (position_ids[:, :, bounds[k]:bounds[k + 1]]                      # trap 2:
                 if position_ids is not None else None)                           # stays 3D
        if layer.is_linear:
            return layer.linear_attn(layer.input_layernorm(hk), m, caches[L])
        return layer.self_attn(layer.input_layernorm(hk), mask=m,
                               cache=caches[L], position_ids=pos_k)

    def build_feed(mlp_in, tlen):                                                 # FAITHFUL
        feed = mx.zeros((1, ane.HIDDEN, 1, pad), dtype=mx.float16)
        feed[0, :, 0, :tlen] = mx.transpose(mlp_in[0], (1, 0))
        return feed

    units = [(L, k) for L in range(len(model.layers)) for k in range(k_count)]    # FAITHFUL
    n, pending, built, rows = len(units), {}, 0, []
    zeros = np.zeros((1, 1, pad, ane.HIDDEN), dtype=np.float16)   # gpu_only arm only
    for idx in range(n):
        L, k = units[idx]
        rec, tlen = {"idx": idx, "L": L, "k": k}, lens[k]
        r = pending.pop(idx) if idx in pending else build_mixer(L, k, hks[k])     # FAITHFUL
        built = max(built, idx + 1)
        hm = hks[k] + r                                                           # FAITHFUL
        mlp_in = model.layers[L].post_attention_layernorm(hm)                     # FAITHFUL
        feed = build_feed(mlp_in, tlen)                                           # FAITHFUL

        # depth=1 is today's schedule: exactly units[idx+1]. `noprefetch` skips it.
        while mode != "noprefetch" and built < min(n, idx + 1 + depth, idx + 2):
            L2, k2 = units[built]
            pending[built] = build_mixer(L2, k2, hks[k2])                         # FAITHFUL
            built += 1

        mx.async_eval(feed)                                                       # FAITHFUL
        t = time.perf_counter()
        host = wf.np.asarray(feed)                                                # FAITHFUL
        rec["t_down"] = 1e3 * (time.perf_counter() - t)
        if pending:
            mx.async_eval(list(pending.values()))                                 # FAITHFUL
        t = time.perf_counter()
        y = zeros if mode == "gpu_only" else wf.progs[L].predict({"x": host})["y"]  # FAITHFUL
        rec["t_predict"] = 1e3 * (time.perf_counter() - t)

        t = time.perf_counter()               # `split` arm only. Schedule-neutral:
        if mode == "split" and pending:       # the NEXT asarray(feed) already blocks
            mx.eval(list(pending.values()))   # on this very mixer.
        rec["t_mixer_remainder"] = 1e3 * (time.perf_counter() - t)

        t = time.perf_counter()
        arr = wf.np.asarray(y)                                                    # FAITHFUL
        ymx = mx.array(arr[0, 0, :tlen])[None]                                    # FAITHFUL
        rec["t_up"] = 1e3 * (time.perf_counter() - t)
        hks[k] = hm + ymx                                                         # FAITHFUL
        # hks[k] is current now, so units[idx+2] becomes buildable (depth>=2).
        while built < min(n, idx + 1 + depth):
            L2, k2 = units[built]
            pending[built] = build_mixer(L2, k2, hks[k2])
            built += 1
        if depth >= 2 and pending:
            mx.async_eval(list(pending.values()))
        rows.append(rec)
    return model.norm(mx.concatenate(hks, axis=1))        # FAITHFUL (trap 3: full T)
```

`inventory` arm 是另一支：同样的结构，但每个子层单独 `mx.eval` 定价
（`input_layernorm` / 各 `in_proj_*` 与 `q/k/v_proj` / `mixer_total` / 残差 /
`post_attention_layernorm` / `build_feed`）。投影是输入的纯函数、不碰 cache，
所以在原位重算一次定价是正确的 —— 花时间，不改值。
