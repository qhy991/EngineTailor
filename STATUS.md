# STATUS — 下一优化方向选择（#178 / #175 排序清单）

- Ticket: `timeline-next-optimization-cb90343f294a` / Dispatch [#180](https://github.com/qhy991/EngineTailor/issues/180) / Task [#178](https://github.com/qhy991/EngineTailor/issues/178)
- 输入：[#175](https://github.com/qhy991/EngineTailor/pull/175) §11 排序清单 + §11.2 before/after 证据规格
- 主机：Mac mini M4、16 GB 统一内存；单 Metal 锁（`/tmp/enginetailor-metal.lock`、`~/.cache/enginetailor/metal-measure.lock`）；禁用 Core AI 仪器
- 状态：**选择已冻结，进入实现与测量**

## 1. 选择：#4 text-cache host 批处理 / `mx.compile`

排序口径 = 「现实整图收益 × 证据强度 × 门禁风险」（不是按上界）：

| 方向 | 现实收益 | 证据强度 | 门禁风险 | 本 ticket 取舍 |
| --- | ---: | --- | --- | --- |
| #1 step-cache / TeaCache | ~46–58 s | 高（mflux 口径） | **高**：改像素，须先拿 owner 质量口径裁定 | 不选：前置未满足，#178 明确"未拿到前不要当 KEEP 候选" |
| #2 GPU+ANE MLP 分列 | 上界 −62.3 s | 中：**overlap 未证** | 高 | 不选：#165 正在跑该方向，且须先证 overlap% ≠ 0（勿重复） |
| #3 step 漂移排查 | ~8.9 s | 高（三次 run 复现） | 低 | **后备**：预期更大，但属"无代码诊断→可能热/频硬件绑定、未必有代码解"；本 ticket 要求"实现+测量"，故排在可实现的 #4 之后 |
| **#4 text-cache 批处理/编译** | **~5.1 s（2.5%）** | **最高**：window/busy/idle 三项均由同 recorder 双轴直接测出 | **最低**：只重排同算子、不改数学 → 数值不变（A/A） | **✓ 选它** |
| #5 qmm tile/group | 1.8–5.4 s | 中（近天花板） | 低–中 | 不选：tile 参数在 MLX kernel 内部，本仓无可改面；累加顺序变即转容差协议 |
| #6 attention kernel | 0.75–1.5 s | 中 | 低–中 | 不选：现实收益最小的一档；steel_attention 已是 flash 路径 |

选择理由一句话：**#4 是清单里"证据最硬 + 门禁风险最低 + 可在本仓实现"的交集，且其 5.07 s 气泡占全部 GPU idle 的 78.8%。**

## 2. 机制（一句话）

32 个 text block 的前向在 `_build_text_cache`（mflux 0.22.0，未编译懒图）里逐块构造/调度，CPU 供给跟不上 → 其 `mx.eval` 的 6,713.909 ms 窗口里 GPU 只忙 1,639.572 ms、空转 5,074.337 ms；用 `mx.compile` 把整条 text 前向折叠为一个编译图，减少每原语的 CPU 调度/分配，使 GPU 忙碌变连续、气泡收窄。

- 同 recorder 直接可读的机制证据：`text_cache` 窗口 ms、窗内 GPU busy ms、10 ms 桶 `none/gpu-only-partial` 计数（#175 §5.4 / §6）。
- 类比但不外推：recipe `compile-fusion-of-parity-mandated-seams`（WIN，Qwen M4：graph primitives −38.7% → e2e −13.4%）与 `iterative-denoise-graph-replay`（WIN，M4）证明"在 M4/MLX 上用 `mx.compile` 减少图原语能换来真实端到端收益"。

## 3. Falsifier（哪种测量关掉它）

1. **主 falsifier**：候选下同 recorder 的 `text_cache` 窗口仍 ≈6.7 s（GPU busy 不变、idle 仍 ≈5 s）→ 瓶颈不是提交/调度，**STOP，源码不合并**。
2. **次 falsifier**：fresh-process `process_seconds` 不降（编译一次性成本 ≥ 省下的气泡）→ 即使 generate 窗口变短也不算收益，**STOP**。
3. **门禁 falsifier**：RGB 不再与冻结参考逐像素一致（数值不变承诺失败）→ **STOP**（数值已变则须另走 #169 容差协议，超出本 ticket 授权）。

## 4. 预期收益与依据

- 上界 **~5.1 s（2.504% of generate）**：#175 §5.4 实测 text-cache idle = 5,074.337 ms，占 generate 2.504%、占全部 GPU idle 的 78.8%。
- 现实区间 **2–4 s**：扣掉编译一次性 trace/构建成本与残余 host 余量。
- 窗口构成预期变化（cache 类必须报）：`text_cache` 窗口 6,713.9 → 收窄；窗内 GPU busy 1,639.6 → 上升；真气泡 3.179% → 下降。

## 5. 实现与测量计划（一次一个、前台、单锁）

- 实现载体：**同一 signpost recorder**（`experiments/qwen-image21-timeline-m4-20261105/measure.py`）+ 可选 candidate patch（`--candidate`），before/after 同口径；mflux 本体不改 site-packages，候选以仓内 monkey-patch 交付。
- 候选变体上限 2：`compile-whole`（整条 text 前向 `mx.compile`）、必要时 `compile-per-block`。
- 性能口径：trace-OFF（signpost 可开），fresh process，固定 512×512 / 40 步 / guidance 1 / linear / low-ram / seed 42 / composition-en。
- KEEP 门槛（DISPATCH-TEMPLATE §5）：A/A 数值不变（RGB 逐像素一致）+ 配对 AB/BA + twin/contention 记录 + 每 case 不回退；点估计不算稳定。
- Before/after timeline（§11.2）：同 recorder 的 window ms、阶段和、GPU busy%、overlap%、bubble%（10 ms 桶四分类）、PNG、一句话机制。
- 预算：512×512 fresh-process ≤6 次 + 1024×576 抽查 ≤2 次 + trace-ON timeline before/after 各 1 次；超出或三次 falsifier 任一命中即 STOP。

## 6. 约束与缺失能力

- 与 #165（ANE+GPU）不并行抢 Metal 锁；测量前复核锁空闲。
- 禁用 Core AI 仪器；ANE 结论限于软件 signpost。
- 大 trace / `.trace` / ktrace 不进 git，用完即删。
- **缺失能力**：GitHub Project checkpoint 更新不可用 —— 令牌缺 `read:project`（`gh project item-list` 报 scope 错误），与 #175 记录一致。

## 7. 执行记录（计划修订，结果驱动）

### 7.1 机制细化：falsifier 前先做便宜的因果探针

首轮 baseline（`runs/ab-before-1`，trace-OFF、signpost-ON、两把 Metal 锁）给出与 #175 一致的 `text_cache` 窗口 6.151 s，但新增的 rusage 仪器显示窗口内 **`ru_stime` 2.743 s、`ru_utime` 仅 0.058 s、`ru_minflt` 386,409、`ru_nivcsw` 77,379**；对照 step-0 image eval 只有 847 次 minor fault / 0.123 s stime。这说明窗口成本主要是**内核态首次触页**，不是用户态图调度。

为此新增 `probe_faults.py`（秒级、锁内、非性能测量）定位来源：

| 探针步 | wall | utime | stime | minflt | ≈触页 |
| --- | ---: | ---: | ---: | ---: | ---: |
| model_construct | 1.584 s | 1.196 s | 0.183 s | 46,436 | 0.76 GB |
| A: eval `img_in` weight | 0.0001 s | 0.0001 s | 0.0001 s | 22 | ~0 |
| B: eval block0 qkv weights | 0.0087 s | 0.0001 s | 0.0032 s | 1,729 | 0.03 GB |
| C: one text block forward | 0.197 s | 0.0090 s | 0.0264 s | 10,456 | 0.17 GB |
| D: full 32-block text cache (L=64) | 1.175 s | 0.0137 s | **0.561 s** | **232,343** | **3.81 GB** |

结论：构造期不预触权重页（46 k faults），**首次全图 eval 才把 32 个 block 的权重页批量 fault 进来**（D ≈ blocks 1–31 的权重足迹）。这与 baseline 的 386 k faults（≈ 6 GB）一致。含义：`mx.compile` 只能压缩用户态调度（窗口内 utime 仅 58 ms 量级），对内核态触页成本作用有限 → falsifier #1 有真实可能命中，必须实测而非假定。

### 7.2 测量完整性事故：候选静默 no-op（已修复）

第一次候选 run（现归档为 `runs/ab-after-1-noop-install-bug/`）的 receipt 显示 `compiled_transformers: 0`：`candidate_text_cache.install()` 在 `model = QwenImage21(...)` **之前**调用，拿不到实例；且其实例扫描用 `Qwen21Transformer.__subclasses__()`，而该类不是自身的 subclass，永远扫不到本体。该 run 数值（text_cache 6.519 s / generate 197.682 s / process 200.159 s）**不构成对候选的证伪**，且当次 swap 由 564.81 涨到 2292 MB、`mlx_peak` 8.64 GB，内存条件也与 baseline 不可比。

修复（`measure.py` + `candidate_text_cache.py`）：

1. 顺序改为 **model 创建 → candidate install（传入 `model`）→ `install_patches` recorder → model wraps**；这样 recorder 的 `original_text_cache` 捕获的是候选包装，计时口径不变。
2. 实例发现改为显式 `model.transformer` + `gc.get_objects()` 兜底。
3. 新增 receipt 字段 `patched_transformers`（install 时即写入），并在 `patched < 1` 时**直接 `RuntimeError` 拒绝记录**——杜绝再次把 no-op 当测量。

### 7.3 第二个 bookkeeping 事故：`_clear_inference_projections` 抹掉执行证据（已修复）

修复顺序后的 run（`runs/ab-after-1/`）仍报 `compiled_transformers: 0`。原因：mflux 的 `generate_image` 用 `with self.transformer.inference_projections():` 包住整个 denoise 循环（`qwen_image_21.py:124`），该 context 的 `__exit__` 调用 `_clear_inference_projections()`；候选的 `patched_clear` 会 `_STATE.pop(id(self))`，于是在 receipt 写出前把唯一证据删掉了。

执行链本身是闭合的：candidate install（`measure.py:563`）先于 `install_patches`（`:574`），后者 `:299` 捕获的 `Qwen21Transformer._build_text_cache` 即 `patched_build`，而 `text_cache_seconds` 正是 `timed_text_cache` 调用它所记下的。但"逻辑闭合"不等于 receipt 自证，故再修：

1. 新增永不清除的 `_HISTORY`（per-transformer 记录）与 `_TEXT_CACHE_CALLS` 计数；`stats()` 改读 `_HISTORY`，并报告 `text_cache_calls`、`cleared_by_inference_projections`。
2. `measure.py` 在写 receipt 前增加 **candidate-exercise gate**：候选已装但 `text_cache_calls < 1` 或 `compiled_transformers < 1` → `RuntimeError`，receipt 落 `status: failed`。

`runs/ab-after-2/` 即为此 gate 之后的自证 run（trace-OFF）。

### 7.4 结论：STOP（falsifier 1、2 命中；3 未命中）

`runs/ab-after-2/` 自证候选确实执行（`compiled_transformers=1`、`text_cache_calls=1`、
`fn_calls=1`、`first_fn_call_seconds=0.004023`），与 baseline `runs/ab-before-1/` 对比：

| falsifier | 观测 | 判定 |
| --- | --- | --- |
| #1 窗口不收窄 | text_cache **6,151.2 → 6,152.7 ms**（+1.5 ms, +0.02%）；同 phase `ru_minflt` 386,747 → 386,690（+0.01%） | **命中** |
| #2 process 不降 | 199.571 → 200.188 s（**+0.617 s, +0.31%**；预期 −2～−4 s） | **命中** |
| #3 RGB 不一致 | `dc5154…28487` 与冻结参考逐字节一致 | 未命中 |

机制拆分（同一窗口的 rusage）：`ru_utime` 0.0599 → 0.0551 s（compile 确实省下约
5 ms 用户态，compiled fn call 本身仅 4.02 ms），`ru_stime` 2.74 → 2.22 s、`ru_minflt`
386k 不变 → 成本是 `mx.eval` 物化约 6 GB 页的内核态缺页，compile 不可达。
另：候选把 MLX peak 由 5.81 GB 抬到 8.64–9.96 GB（3/3 候选 run ≥8.64，2/2 无候选
run = 5.810）。详见 `runs/qwen-image21-text-cache-m4-512-20261105/RESULT.md`。

### 7.5 Timeline 证据的资源约束与取证策略（计划修订）

trace-ON timeline 取证暴露了 host 资源上限，记录如下以免下个 worker 重蹈：

- 单次 `xctrace record`（Metal System Trace + Points of Interest，240 s）产生
  **ktrace ≈ 12.6 GB + 10 个 `xrgpu_aps_*` ≈ 17 GB** 临时文件；录制结束后
  `xrgpu_aps_*` 会被回收，但 `instruments*.ktrace` **不会自动删除**（须手动清）。
  折叠后的 `hw.trace`（corespace）约 3.3 GB；`trace-data.atrc` 会并入 corespace。
- `xctrace export --toc`（连带建表）会写 **≈48 GB** 的
  `com.apple.dt.InstrumentsCLI/path_manager/xrtmp__<pid>.*` 临时 store，且边写边涨；
  在 16 GB 盒 + 82 GB 可用盘上单独做一次 before+after 完整导出不可行。
- 实测磁盘水位：81 GB → 一次 record+export 探试后仅剩 18 GB；kill export 后清掉
  48 GB `xrtmp` 临时目录，删掉 before 的 `hw.trace`/孤儿 ktrace，恢复到 81 GB。

取证策略（在 RESULT §7 写明）：

1. **Before = #175 的 `runs/structure-512-trace/`**：同 recorder、同 template、
   同主机/快照/workload、baseline revision，已含 `crosscheck.json` + `timeline.png`
   + `signposts.xml`/`gpu.xml`/`signposts.json`/`gpu.json`/`gpu-depth0.json`/`sw.json`
   （#175 §16 已记 SHA-256）。这是 #4 排序的原始证据，作为 before 最权威。
2. **Apparatus 等价性由本 ticket 的 in-ticket `runs/tl-before/receipt.json` 独立佐证**：
   改动后的 measure.py 在 trace-ON 下仍发出 **566 个 signpost**、287 个 trace event、
   RGB 与 #175 逐字节一致 → recorder 未变，#175 的硬件导出对本候选仍可比
   （其 text_cache 7,236 ms 与 #175 的 6,714 ms 差 7.8%，即 trace-ON 窗口噪声量级）。
3. **After = 本 ticket 的 `runs/tl-after/`**，`TIME_LIMIT=60s`、candidate
   `compile-whole`（`run_hardware.sh` 新增 `TIME_LIMIT` env，默认仍 240s）。
   60 s 覆盖 attach+imports+load+text_cache（约 9–16 s）+约 9 个稳态 step，
   因此 **text_cache 相位前后同 recorder 完整可比**；request 级 after 硬件窗口
   **只覆盖前 60 s**（受上述磁盘上限），request 级 after 主指标仍以 trace-OFF
   receipt 为准 —— 该限制在 RESULT §7 如实标注。


