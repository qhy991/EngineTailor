---
slug: dlite-proj-gemm-jump-20261118
title: 第 120 轮：verify 投影 GEMM 在 M=12→16 的跳变——定位并尝试修复（单层算子，预注册）
kind: 只读设备探针，不加载模型权重，不改 `enginetailor/`、oracle、gate、workload、判据，不产生候选
device_runs: 0
gate: NOT_RUN（无候选，本轮不声称任何验收或 e2e 收益）
cell: qwen35-dlite-m4
issue: '#533'
related: '#524（跳变出在投影 GEMM：76→132 ms、94→54 GB/s），#523（免费行预算决定 decode 方向），#488（C_compute 3.6266 TFLOP/s、C_bw_rw 96.7 GB/s）'
---

# META：verify 投影 GEMM 的 M 跳变（单层算子）

**本文件在任何设备运行之前提交并推送，`device_runs: 0`。测后一字不改。**
探针与 CPU 测试与本文一起推送；设备上运行的探针源码就是这一版。测量写进同目录 `RESULT.md`。

## 0. 问题与口径

`runs/dlite-verify-shape-grid-20261118`（#524 / PR #532）在 ctx 512 测到：target 一次前向的成本只取决于
总行数 M = B·R；M ≤ 8 时 89–96 ms，M = 12 时 105 ms，M ≥ 16 时 151–164 ms。跳变全部在 32 层线性投影里：
M ≤ 8 时 76 ms（7.14 GB 上 94 GB/s），M = 32 时 132 ms（54 GB/s）。带宽（96.7 GB/s ⟹ 74 ms）和算力
（2·3.57 G·32 ÷ 3.6266 TFLOP/s = 63 ms）都解释不了。推测是 MLX 在 M 12→16 之间换了 matmul kernel，
**#524 没有观测，本轮定位并把 M 网格加密到 1 行**。

**这是单层算子测量**：只用真实形状的随机张量做 GEMM，不加载模型权重，不建 target，不读 T7 外置盘，
进程内存 ≤ 2 GB。本轮回答：

1. 跳变从哪一行开始（M 网格含 10、12、13、14、15、16，判定边界是 15→16 还是 12→13 等）；
2. 每种 `nn.Linear` 形状在跳变两侧的绝对时间、GB/s 和占下限比例；
3. (a)–(f) 阶梯里有没有实现在 M = 32 时把加权投影合计压到 ≤ 85 ms 且不拖慢 M ≤ 8；
4. 机制是什么（测得的边界 + 安装版本的派遣源码 + 尽可能的 GPU capture 内核名）。

本轮**不是**候选，不改默认，不主张 e2e 收益，不重跑 #524 的整前向网格，不把 M4 的结论外推到 M1 Pro / M2。

## 1. 形状清点（写死）

来源：`/Users/haiyan-mini/Agent4Kernel/models/Qwen3.5-4B-851bf6e/config.json` 的 `text_config`（sha256
`ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670`，与 `enginetailor/models/qwen35_dlite/contract.py`
的 `MODEL_FILES` 一致）加上**实际执行的模型代码** `mlx_lm 0.32.0` 的 `mlx_lm/models/qwen3_5.py`
（`GatedDeltaNet`、`DecoderLayer`、`TextModel`）与 `mlx_lm/models/qwen3_next.py`（`Qwen3NextAttention`、
`Qwen3NextMLP`）。派生量：hidden = 2560，intermediate = 9216，heads = 16，head_dim = 256，kv_heads = 4，
layers = 32，`full_attention_interval` = 4 ⟹ 24 个 GDN 层 + 8 个全注意力层；GDN 的 key_dim = 16×128 = 2048，
value_dim = 32×128 = 4096；`q_proj` 输出 = heads·head_dim·2 = 8192（`attn_output_gate`），k/v = 4×256 = 1024，
o_proj 输入 = heads·head_dim = 4096；`in_proj_qkv` = 2·2048 + 4096 = 8192；`in_proj_z` = 4096；
`in_proj_b/a` = 32；`out_proj` 输入 = 4096；`vocab_size` = 248320，`tie_word_embeddings` = true。

每个权重按 bf16 计（2 字节/元素）。**id 在本文与探针里固定**。

| id | (K, N) | 次数/前向 | 出现位置 | 字节 | 占投影 |
|---|---|---:|---|---:|---:|
| **H** | (2560, 9216) | 64 | `mlp.gate_proj` + `mlp.up_proj`，每层各 1 | 3019.90 MB | 42.3% |
| **F** | (9216, 2560) | 32 | `mlp.down_proj` | 1509.95 MB | 21.2% |
| **Q** | (2560, 8192) | 32 | `linear_attn.in_proj_qkv`(24) + `self_attn.q_proj`(8) | 1342.18 MB | 18.8% |
| **O** | (4096, 2560) | 32 | `linear_attn.out_proj`(24) + `self_attn.o_proj`(8) | 671.09 MB | 9.4% |
| **Z** | (2560, 4096) | 24 | `linear_attn.in_proj_z` | 503.32 MB | 7.1% |
| **KV** | (2560, 1024) | 16 | `self_attn.k_proj` + `self_attn.v_proj`，每个全注意力层各 1 | 83.89 MB | 1.2% |
| **AB** | (2560, 32) | 48 | `linear_attn.in_proj_a` + `in_proj_b`，每个 GDN 层各 1 | 7.86 MB | 0.1% |
| | **合计** | **248** | 32 层内全部 `nn.Linear` | **7138.18 MB** | 100% |

另加 **HEAD** = tied embedding `embed_tokens.as_linear`，(2560, 248320)，1 次/前向，1271.40 MB。
两行合计 8409.58 MB ≈ 8.41 GB，与 `runs/dlite-decode-p0-20261113` §5 的 9.748 GB/轮口径中的 target 权重一致。
**投影合计只含 H…AB 这 7 种形状**（7.138 GB），与 #524 的 `linear` 分段口径相同；HEAD 单独一行报告，不进判定。

不测：`conv1d`、RMSNorm、RoPE、SDPA、`gated_delta_kernel`、embedding 查表——它们不是 GEMM，不在本单范围。
`in_proj_b/a`（AB）只占 0.1%，权重 0.16 MB 级，必然驻留缓存，其 GB/s 不作为证据，只为保证合计完整。

## 2. M 网格（写死）

M ∈ {1, 4, 8, 10, 12, **13, 14, 15**, 16, 20, 24, 32}。13/14/15 三个点专门用来钉边界。
HEAD 用同一个 M 网格。所有测量在 bf16、单进程、单形状 pool 下进行。

## 3. 实现阶梯（写死；便宜的先试）

**公共计时单元**（每个 (形状, M, 实现) 一个点）：

- 权重 pool：`nn.Linear(K, N, bias=False)` 造出的 [N, K] bf16 权重（生产布局），pool 大小
  `P = min(次数, max(2, ceil(32 MiB / (2·K·N))))`，即 pool 字节 ≥ 32 MiB（M4 的 SLC 量级，避免同一权重被
  缓存反复命中）；AB 因次数上限只能到 48 × 0.16 MB，已知驻留缓存，单独说明。
- 输入：`mx.random.uniform` 的 bf16 x，每次调用用不同行块（形状 [C·M, K] 切出），避免输入复用。
- 链：**每次前向 = 该形状的全部 C 次调用**（C 见表 1），第 i 次调用的输入按 #524 的 `_chain` 与第 i−1 次
  输出绑定（`x_i + (prev.flat[0] * 0).astype(x.dtype)`），强制串行；最后一次输出 `mx.eval` 一次。
  一次 rep 就是这样一条链，`mx.synchronize()` 包在 rep 前后，与生产"每层栈一次 eval"的同步粒度一致，
  **不做逐算子同步**。链本身的 glue 控制在 M ∈ {8, 32} 上另测并报告（#524 的 `glue_linear`）。
- 每点：热身 5 次、计时 30 次，报链中位数、每次调用中位数（链 ÷ C）与四分位距。
- 调用 Python 侧构图开销计入（生产同样每层构图），不额外扣除。

| id | 定义 |
|---|---|
| **a** | 生产路径：`nn.Linear.__call__`，即 `x @ w.T`，w 为 [N, K] bf16 |
| **b** | 权重预转置：`w_t = mx.contiguous(w.T)`（[K, N] 连续），`x @ w_t` |
| **c1** | `mx.addmm(mx.zeros((N,), bf16), x, w.T)`（零 bias；与带 bias 的 `nn.Linear` 同一派发入口） |
| **c2** | 手工 split-K，S = 2：K 均分为 2 段，`Σ_s x[:, s] @ w[:, s].T` |
| **c3** | 手工 split-K，S = 4：同上 4 段 |
| **c4** | 转置方向的等价 GEMM：`y = mx.contiguous((w @ x.T).T)`（输出 [M, N]，含必要的转置拷贝） |
| **d8** | M pad 到 8 的倍数：零行补齐 → `x_p @ w.T` → 取前 M 行；M 已是倍数时不补齐（等同 a，标记 identity） |
| **d32** | M pad 到 32 的倍数，其余同 d8 |
| **e** | 隔离 venv 里的 `mlx==0.32.4`（预注册时 PyPI 上唯一比 0.32.3 新的版本），跑 a（全 M 网格）；同一进程接着在 M ∈ {8, 12, 15, 16, 32} 上跑 b/c1/c2/c3/c4/d8/d32 作描述性对照（这些点不进判定） |
| **f** | 自写 skinny GEMM：`mx.fast.metal_kernel` 移植 MLX 0.32.3 的 `gemv_wide`（`nv = 5`、`kl = 16`、`grid_x = 1`，行块循环留在 kernel 内），任意 M 只读一遍权重 |

**c1–c4 属于本单 (c) 的"`mx.addmm` 或其他 MLX 等价调用"**；c4 是同一数学的转置写法，输出必须与原布局
逐元素可比，转置拷贝计入它的时间。**b 与 c4 都按 (b)/(c) 阶梯测量，不改变判定式。**

**HEAD 只测实现 a**：那一行只做清点（1.27 GB 单独进程、不进判定），不为它造 32 位或转置副本。

**f 的触发条件**：只有 (a)–(e) 全部达不到 §7 的 FIXABLE 时才跑。f 的内核是形状参数化的，同一份代码服务
全部 7 种形状；本单把"只做占比最大的 1–2 种形状"理解为**调优与验证的工作量上限**——H 与 F 承担数值守卫与
重复稳定性验证，其余 5 种形状只跑同一内核、不单独调优。f 另有 ≤ 30 min 设备预算。

机制证据（不占判定）：读安装版本对应的 MLX 源码（`mlx/backend/metal/matmul.cpp` 的 `Matmul::eval_gpu` 与
`gemv_wide_config`，tag v0.32.3）；若 `mx.metal.start_capture` 可用，再对 H/M=15 与 H/M=16 各捕获一次
`.gputrace` 并列出用到的 pipeline 名。捕获失败不影响任何判定。

## 4. 指标（写死）

对每个点 (形状 s, M, 实现 i)：

- `chain_ms` = 30 次 rep 的中位数（该形状一次前向里全部 C 次调用的时间，单位 ms）；
- `call_ms` = `chain_ms / C`；
- `gbps` = `C · 2·K·N ÷ chain_ms`（字节/秒，换算 GB/s）；
- `floor_ms` = `max(C·2·K·N ÷ 96.7e9, 2·M·K·N·C ÷ 3.6266e12) × 1e3`；
- `floor_fraction` = `chain_ms / floor_ms`。

**加权投影合计** `W(i, M) = Σ_{s ∈ {H,F,Q,O,Z,KV,AB}} chain_ms(s, M, i)`（ms/前向，只含 7.138 GB）。
聚合下限（M = 32）= max(7.13818 GB ÷ 96.7 GB/s, 2·32·3.5691 G ÷ 3.6266 TFLOP/s) = max(73.82, 63.00) =
**73.82 ms**。HEAD 单独报 `chain_ms`、`gbps` 与下限比例，不进 W。

每个 (M, i) 的点值取正向与逆向两个有效进程的中位数的**均值**；两个进程相差 > 5% 的点标 `unstable`，
两个值都报。只有一个有效进程时用该进程值并标 `single-process`。两个都作废则该 M 的 W 缺失、该实现不判。

## 5. 数值守卫（写死）

对每个 (形状, M ∈ {8, 16, 32}) 与每个实现（含 f）：

- oracle：同输入、同权重的 **fp32** `x.float() @ w.float().T`（同一设备，fp32 累加），报
  `max_abs = max|y − y32|`、`max_rel = max_abs / (max|y32| + 1e-30)`；
- 基线：实现 a 在同一 (形状, M) 上的 `max_rel_a`；
- **有效**：`max_rel ≤ 10 · max_rel_a` 且 `max_rel_a > 0`、输出全部有限。否则该实现在该形状作废，
  它的 W 用 a 的对应值代替并标注（该实现不得据此进 FIXABLE）。
- HEAD 不建 fp32 oracle（fp32 权重 2.5 GB 超内存预算）：改为与 a 的输出比较，
  `max|y − y_a| / (max|y_a| + 1e-30) ≤ 2e-2` 为有效。
- d8/d32 只比较前 M 行；c4 与 a 的输出都是 [M, N]。

## 6. 与 #524 对账（写死，先看对账再下结论）

用实现 a 的加权合计与 #524 的 `linear` 分段（ctx 512，真实权重）比较：

- `W(a, 8)` 对 **76.1 ms**、`W(a, 32)` 对 **131.35 ms**（(1,32) 的 132.2 与 (4,8) 的 130.5 的均值）；
- 偏差 = `W / 目标 − 1`，允许 **±15%**。超出则 RESULT 必须先写清"单层孤立计时没有复现生产现象"，
  逐形状说明差在哪，再往下判；此时 §7 的判定照写执行，但结论要带这条限制。

## 7. 判定式（写死，此后不改）

- **FIXABLE**：存在实现 i ∈ {a,b,c1,c2,c3,c4,d8,d32,e,f}，满足
  `W(i, 32) ≤ 85.0 ms`（= 1.15 × 73.82，取 85.0）**且** `W(i, M) ≤ 1.05 · W(a, M)` 对 M ∈ {1, 4, 8} 都成立
  **且** 该实现在 7 种形状的数值守卫全部有效。判定成立时报告：实现 id、M=32 的 W、每个形状的 GB/s、
  每个 (形状, M∈{8,16,32}) 的 max_rel，以及下一轮接进 verify 前向需要改的唯一函数。
- **NOT FIXED**：阶梯里每个实现都被完整测过、且都 `W(i, 32) ≥ 110.7 ms`（= 1.5 × 73.82）；缺任何一个实现的全网格点就只能是 PARTIAL。
- **PARTIAL**：其余。报最好的实现、它的 W(32)、与 85.0 的差、以及每个形状离下限的倍数。

判定只用 §2 网格上的完整 W；某实现若缺任何一个 (形状, M) 点，该实现不参与 FIXABLE，也不能让它把 NOT FIXED
挡掉——RESULT 逐条列出缺了哪些点。**HEAD 不参与判定。**

## 8. 卫生、作废与预算（写死）

- **锁**：每次启动一条外层 `orchestrate/lock_run.py`，两把锁
  （`~/.cache/enginetailor/metal-measure.lock`、`/tmp/enginetailor-metal.lock`）独占，
  `--acquire-order argument --acquire-timeout 600`；不在 `lock_run` 里再套 `lock_run`。
- **守卫**：每个测量进程一条 `python -m enginetailor.models.qwen35_dlite.window --run --label … --timeout 1200
  --rss-cap-mb 2048 --swap-growth-cap-mb 512 --disk-min-gb 8 --log-dir <archive>/guard -- <cmd>`。
  本探针常驻 < 2 GB，heap 里的 swap 增长上限沿用 window 的默认 512 MB。
- **预检**（每个窗口开头，CPU）：swap used < 3000 MB、磁盘 ≥ **8 GB**（本探针只写 KB 级 receipt 与日志，
  不落任何权重；`window.py` 的硬下限就是 8 GB；预注册时 `df` 显示 13.0 GiB 可用，因此不沿用 #524 的 15 GB）、
  thermal 0、1 分钟 load < 4；
  记录 uptime、`vm.swapusage`。失败则 5 min 后重试一次，仍失败则本窗口不测。
- **作废**：进程锚点（H, M=8, 实现 a）在进程首尾各测一次（5 rep 中位数），漂移 > 3% ⟹ 进程作废，重跑一次。
  RSS 超 2048 MB、thermal ≥ 2、超时 ⟹ 进程作废（window 已停）。**swapout 计数逐点记录但不作废点**：
  本探针 heap < 2 GB，不会自己造成换页；共享 16 GB 主机上其它进程的 swapout 不能归到本点。
  作废进程最多重跑一次，原因写进 RESULT；不为了好看的数字重跑。
- **进程/方向**：ladder 臂两个进程（fwd：M 升序、形状按字节降序、实现按 a→c4→b→c1→c2→c3→d8→d32；
  rev 全序反转），点值取两者均值。HEAD 单独一个进程（1.27 GB 权重，fwd 再 rev，锚点用 HEAD/M=8/a）。
  mlx 0.32.4 臂一个进程。f 臂一个进程。capture 一个off进程。
- **预算**：ladder 臂 ≤ 20 min，HEAD ≤ 3 min，0.32.4 臂 ≤ 6 min，capture ≤ 1 min，合计 ≤ 30 min；
  f 臂 ≤ 30 min（另计）。超预算时按上面列出的优先序跳过剩余点并记录 `skipped`：a 与 c4 先跑完，其余后补。
- **不读 T7、不加载权重**：探针只从本文件冻结的 `text_config` 子集派生形状；`--check-config` 只在预注册时
  跑一次（CPU，读 config.json），设备运行不碰模型目录。
- **不改共享 venv**：a–d/capture 用 `~/Agent4Kernel/clef-m4-env`（MLX 0.32.3 / mlx-lm 0.32.0，不安装、不修改）；
  e 用本轮自建的隔离 venv `~/Agent4Kernel/mlx-0.32.4-jump-venv`（`/opt/homebrew/bin/python3.12 -m venv` +
  `pip install mlx==0.32.4`，只装这一个包及其依赖）。探针只 import `mlx.core`，不 import `mlx_lm`，
  所以两臂只差 MLX 版本。

## 9. Receipt 与复算

原始数据全在 mini 的 `~/Agent4Kernel/EngineTailor-research-archive/dlite-proj-gemm-jump-20261118/`：
`window-<arm>.json`（驱动：commit、dirty、预检、每个子进程的 window receipt、作废原因、跳过点）、
`guard/<label>.{stdout.log,stderr.log,heartbeat.jsonl}`、`<arm>-<direction>.json`（点表与数值守卫）、
`summary.json`（`--summarize` 从进程 receipt 重算）、`capture/`（若成功）、`launch.txt`。
RESULT 引用每个文件的 sha256。

```bash
python3 probe/dlite_proj_gemm_jump.py                      # 计划，无 MLX、无设备
python3 probe/dlite_proj_gemm_jump.py --check-config <config.json>
python3 probe/dlite_proj_gemm_jump.py --selftest           # 只走 CPU device 的代码路径检查
python3 -m unittest tests.test_dlite_proj_gemm_jump        # CPU 测试
python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \
    --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \
  <py> probe/dlite_proj_gemm_jump.py --window --execute --arm ladder --archive <archive>
python3 probe/dlite_proj_gemm_jump.py --summarize --archive <archive>
```

`--execute` 与 `--run` 同时给才动设备；只给 `--window` 打印计划。

## 10. 预测（写在测量之前，对错都记）

| # | 预测 | 把握 |
|---|---|---|
| 1 | 实现 a 的跳变边界在 **M = 15→16**：M ≤ 15 时 7.138 GB 跑 94 GB/s 量级（W ≈ 76–84 ms），M ≥ 16 时掉到 54 GB/s 量级（W ≈ 130 ms）；12→15 之间没有台阶 | 中高 |
| 2 | 机制是 MLX 0.32.3 的 `gemv_wide` 只在 `passes = ceil(M/5) ≤ 3`（即 M ≤ 15）时启用；M ≥ 16 落到 steel GEMM 或 split-K。测得的边界与源码一致 | 中高 |
| 3 | 分形状看：H/Q/Z（K < N）在 M ≥ 16 掉到 54 GB/s；F/O/KV/AB（K ≥ N）走 split-K，掉得少。故 W(a, 32) 落在 110–135 ms | 中 |
| 4 | b（权重预转置）在所有 M 上都慢：`b_transposed = false` 不满足 `gemv_wide` 的前置条件 | 中高 |
| 5 | c4（转置方向 + 转置拷贝）在 M = 32 上能回到 ≥ 85 GB/s，W(c4, 32) ≤ 90 ms；M ≤ 8 不变慢（拷贝 < 5%） | 中 |
| 6 | c1 与 a 同级（`AddMM` 有同一条 `gemv_wide` 入口）；d8/d32 不解决 M = 16/32，只把 M = 13/14/15 推到慢的一侧 | 高 |
| 7 | e（MLX 0.32.4）在 M4 上不修：新增的 `steel_gemm_thin_nax` 只在 NAX（arch gen ≥ 17）可用，M4 是 g16 | 中高 |
| 8 | 对账：#524 的 76.1 / 131.35 ms 与 W(a, 8) / W(a, 32) 相差在 ±15% 内 | 中 |
| 9 | 若前 8 条成立，f 的自写 kernel 在 H/F 上回到 94 GB/s 量级，完整 7 形状的 W(f, 32) ≤ 85 ms | 中 |

## 11. 不做什么

- 不加载模型权重、不建 target/engine、不跑整前向网格（#524 已测）、不读 T7。
- 不改 `enginetailor/`、oracle、gate、workload、判据；不产生候选，不主张 e2e。
- 不装/改共享 venv；新 MLX 只进本轮隔离 venv。
- 不把 M4 的结论外推到 M1 Pro / M2；不重判 #524 的 D1–D4。
- 若设备预算内无法得到完整 W，就按 §7 报缺失点，不补测、不外推。

## 12. 附记 A：实现 (f) 的分派定义（2026-11-18 12:12Z，早于 f 的任何设备运行）

写这条的原因：MLX 0.32.3 自己按 M 分派——M = 1 走 `gemv`，2 ≤ M ≤ 15 走 `gemv_wide`，M ≥ 16 才落到
steel GEMM/split-K。生产里把一个自写 kernel 接进去，不会、也不该把 M = 1 的高效 `gemv` 换掉；否则
"修 M=32" 会以拖慢 decode 为代价，而 decode 正是 #523 要保住的那一档。因此把 (f) 的"实现"定义为
**按 M 的二元分派**，并冻结两个可报告的形态：

- **f-kernel**（原定义）：全部 M 都调用自写 `mx.fast.metal_kernel`（`gemv_wide` 的移植，`nv=5`、`kl=16`、
  `grid_x=1`，行块循环留在内核里）。
- **f-prod**（生产形态）：M = 1 用生产路径（实现 a，即 MLX 的 `gemv`）；M ≥ 4 用 f-kernel。
  组合值直接由同一批点合成，不需要额外设备时间：`W(f-prod, 1) = W(a, 1)`，
  `W(f-prod, M) = W(f-kernel, M)`（M ≥ 4）。

两者都按 §7 的同一判定式判；FIXABLE 只要 f-kernel 或 f-prod 任意一个满足即可，RESULT 两个都报。
**§7 的阈值（85.0 / 110.7 ms）、1.05× 的 M ≤ 8 守卫、M 网格、数值守卫、§3 对 f 的调优工作量限制
（只对 H/F 做验证、其余 5 种形状跑同一内核不单独调优）与 §8 的 f 预算都不变。**
本附记在 f 臂的任何设备运行之前 commit + push；此后不再改。

## 13. 附记 B：实现 (f) 的第二种内核几何（2026-11-18 12:20Z，早于 f 的任何设备运行）

`gemv_wide` 的行块循环本来就用 `chunk += threadgroups_per_grid.x`，所以 `grid_x` 是一个未定的内核参数：
`grid_x = 1` 让每个 threadgroup 串行走完全部行块（权重行块在 L1/L2 复用最好、并行度最低）；
`grid_x = ceil(M/5)`（MLX 对 M ≤ 15 自己的取法，`grid_x = passes`）让每个行块由多个 threadgroup 并发处理
（并行度高、行块要经 L2 广播）。两者都不改数值，只改调度。

因此在 (f) 下冻结两个可报告形态，**都在 84 点全网格上测、都用同一份 kernel 源码**：

- **f**：`grid_x = 1`（§3 的原定义）；
- **gx**：`grid_x = ceil(M/5)`。

判定式仍用 §7 的同一套（85.0 / 110.7 ms、M ≤ 8 的 1.05×、数值守卫），FIXABLE 只要 f、gx、f-prod、gx-prod
任意一个满足即可。组合形态按附记 A 的定义推广：`f-prod` = M=1 用 a、M ≥ 4 用 f；
`gx-prod` = M=1 用 a、M ≥ 4 用 gx。阈值、M 网格、数值守卫、调优工作量限制（H/F）与 §8 的 f 预算
（≤30 min）都不变。本附记在 f 臂的任何设备运行之前 commit + push。
