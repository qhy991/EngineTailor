# run: dlite-decode-p0-20261113

- branch:      task/dlite-decode-p0-20261113
- base:        adc03003（origin/main，#333 合并后的 HEAD）
- host:        Apple M4 (10 cores), 16 GiB unified memory
- target:      qwen35-4b-dlite-m4-bf16-v1 (Qwen3.5-4B + DLite)
- lever:       投机 decode 轮的 **draft 侧**：提案数 K 与 draft 躯干精度
- issue:       owner 定的 #334 方向。P0 实测 prefill 已达同机 BF16 GEMM 峰 92.5%
               （P1 收紧到 MLP 94.8%）、ANE 三轮 STOP/PARK，decode 是还没被本
               lane 量过天花板的那一半
- device_runs: **0 at the time of this commit.** 本文件在本轮任何设备运行之前落盘
               并提交；阈值此后不改。测量写入同目录 RESULT.md，不回头改本文件。

**这是第四份预注册，与 P0/P1/S0 并列，不修订任何一份。**
`runs/dlite-prefill-p0-20261112/`、`runs/dlite-ane-share-p1-20261113/`、
`runs/dlite-prefill-step-20261113/` 一字不动、继续有效。

---

## 0. 先说会让你想取消这轮的两件事

### 0.1 decode 不是未被触碰的地块 —— 碰过六轮，两个 WIN 已在出厂路径里

dispatch 理由里写的「decode 完全没碰过」**不成立**。`origin/main` 上存着一整个
dlite decode campaign（2026-10-30/31，cell `qwen35-dlite-m4`，与本 lane 同一 target，
case 名逐个对得上），EXPERIENCE.md:808-818 有六条 campaign-merge 记录：

| run | 判 | 数 |
|---|---|---|
| `dlite-profile` | TESTED_STOP（只读归因） | verify 49.5–50.5%、rollback 38.3–38.5% of round |
| `dlite-rollback-apply` | **TESTED_WIN, default_on** | 15067.2 → 12133.6 ms（**−19.47%**） |
| `dlite-head-quant` | **TESTED_WIN, default_on** | 11999.1 → 11849.7 ms（+1.29%） |
| `dlite-verify-split` | TESTED_STOP | 逐段归因，段和 99.98/100.01% |
| `dlite-batch-verify` | TESTED_STOP | padded-batch 前提被证伪 |
| `dlite-adaptive-off` | TESTED_STOP | plain decode 在 6 例上全部更慢 15–213% |

**本轮因此有两条硬约束，不是风格偏好：**

1. **draft 输出头已经是 4-bit。** `engine.py:75` 的
   `ENGINETAILOR_DLITE_HEAD_QUANT` 默认 `"w4g32"`。dispatch 提的
   「draft 量化 bf16→int8」在**头**上是**往回退**（int8 比 w4g32 读更多字节），
   当年实测该 GEMV 2.25×、top-1 提案一致率 1.0000（5 例 × 25 轮）。
   → 本轮 ② 改为量化 draft **躯干**，头一字不动。
2. **退回 plain decode 已被证伪。** `dlite-adaptive-off` 在 composed tip 上实测
   break-even 接受数 R/S ≈ 0.79–0.81，**低于该 workload 实测的最低接受数 1.89**。
   → 本轮不碰这条，任何「要不要投机」的问题都已经有答案。

### 0.2 但 decode 的份额比 dispatch 写的大，不是小

dispatch 用 agent-4096 的 29.1% 立论。按注册 timing 10 例加权（P0 §B.11 的
warmup 修正表，权重合计 1.000）：

| | 加权 | 占加权 request |
|---|---:|---:|
| request | 11.7525 s | 100% |
| prefill | 7.2934 s | 62.06% |
| **decode** | **4.4592 s** | **37.94%** |

**并且分组后是反过来的**：**short 组 decode 占 79.78%**、long 组 32.85%。
P0 §B.11 的结论是「prefill 空间集中在长上下文，短例上 decode 仍主导」——
decode 正是那句话的镜像面，它吃的恰好是 prefill 杠杆够不到的那半权重。

**A4 换算（`docs/EXPERIMENT.md` §5c）**：decode-only 杠杆要够到 5% e2e，
必须吃掉 **decode 墙的 13.18%**。
（按 P0 的 256-token 预算归一化口径 decode 占 57.58%，门槛只要 8.68%；
**本轮judge 用更严的 13.18%**，不用对自己有利的那个。）

---

## 1. 天花板（本节在任何设备运行之前算完，这是 A4 要求的 headroom citation）

### 1.1 每轮必须过总线的字节 —— 逐张量读 safetensors header 得到

方法：只解析 `model.safetensors*` 的 JSON header 取 shape/dtype，不加载模型、不占设备。
脚本在 `devlocal/dec_bytes.py`，**但 `devlocal/` 按 `.gitignore:101` 不进仓**
（收尾时随 receipt 一起进仓外归档）。所以本节的表与 §1.4 的量化字节公式
**写得足以脱离脚本重新推出来**：每个张量的字节 = `prod(shape) × dtype_size`，
分组规则就是表里那六行的前缀匹配，不依赖任何未提交的文件。

**两处修正，不修正就会把分母灌水：**

- target 文件总 9.3197 GB 里有 **`model.visual.*` 667.03 MB + `mtp.*` 241.20 MB
  这个引擎根本不碰**（`engine.py` 只走 `mlx_lm` 的文本路径，无视觉输入、不用 MTP 头）。
- `config.json` 的 `tie_word_embeddings=True` → `embed_tokens` 既是输入查表
  **也是输出头**，verify 要为 8 行算 248320 维 logits，**必须全量读一次**。
  输入侧的查表是 gather（8×2560×2 B），不计入流式。

| 段 | 每轮字节 |
|---|---:|
| draft 躯干 5 层（L=8 行） | 970.16 MB |
| draft 序列头 7 次 output_proj GEMV（w4g32） | 347.65 MB |
| draft 序列头 小权重 ×7 | 18.65 MB |
| draft `prev_token_embedding` | **行 gather，不流式** |
| target `language_model.layers.*` 32 层 | 7140.11 MB |
| target 输出头（tied `embed_tokens`） | 1271.40 MB |
| **每轮合计** | **9747.97 MB = 9.7480 GB** |

draft 占 13.7%，target 占 86.3%。

### 1.2 带宽锚 —— 用仓内实测值，不用规格书

`runs/dlite-head-quant/RESULT.md:209` 实测 **89–94 GB/s**（同 RESULT:41 的量化头臂
报 109–112 GB/s）。**本轮取 89–94 GB/s**，因为它是整段权重流式的口径，
与 1.1 的字节同口径。M4 规格峰 120 GB/s **不用**（那是没被本机测过的数，
按 P0→S0 的方法论教训，没有同口径实测就不进分母）。

**→ 每轮下界 = 9.7480 GB ÷ (89…94 GB/s) = 103.70…109.53 ms/轮。**

### 1.3 对着实测轮墙

`dlite-verify-split/RESULT.md` 的逐段归因（段和 99.98/100.01%，80/67 轮）：

| 段 | 字节下界 | 实测 (documents-2K / agent-8K) | 字节能解释 |
|---|---:|---:|---:|
| draft 躯干 | 10.32–10.90 ms | 11.7 / 11.5 ms | **88–95%** |
| 序列头 ×7 | 3.90–4.12 ms | 12.8 / 12.6 ms | **30–33%** |
| target verify | 89.48–94.51 ms | 132.8 / 158.8 ms | 60–67% |
| 轮墙 | 103.70–109.53 ms | 157.7 / 183.1 ms | |

对 P0 §B.1 的 agent-4096（3.788 s / 27 轮 = 140.3 ms/轮、30.5 ms/token）：
带宽占 74–78%，**高出下界的余量 ≤ 22–26%** → **过 dispatch 写的 10% 线**。

**但这个 22–26% 是上界里最松的读法，META 必须把话说死**：1.1 只数了权重，
没数 KV。verify-split 实测 verify 墙随 KV 长度 **+0.9–1.1 ms/轮**
（documents-2K 102→160 ms over 80 轮；agent-8K 108→165 ms over 67 轮）——
高出下界的那部分里有一块是真 SDPA 工作，**不是可回收的浪费**。

**按段看，唯一明显不被带宽解释的是序列头：只有 30–33%。**
躯干已贴在自己的墙上（88–95%），verify 的余量混着真工作。
**所以本轮三条判据全部指向 draft 侧，不碰 target。**

### 1.4 一处对不上，我用自己的数

`engine.py` 的 docstring 写 w4g32 头「~178 MB/round，bytes ratio 0.160」。
按 `[248320, 320]` 的实际形状算 MLX affine w4g32 =
`248320×320×4/8` + `2×(248320×10)×2` = **49.66 MB/次 ×7 = 347.65 MB，ratio 0.312**。
差约 2×。**本轮下界用 header 推出的 347.65 MB，不用 docstring 的 178 MB。**
docstring 那个数错在哪，本轮不查（不是本轮的问题），但记在这里。

---

## 2. 两个「不能做」的边界，先写死免得测完才发现

### 2.1 K=9 做不了 —— 是 checkpoint 不是物理

`config.json` 的 `block_size = 8` 烧在 draft checkpoint 里，`contract.py:37` 的
`BLOCK = 8` 跟着 `DRAFT_REVISION` 的 sha256 一起钉死。
`propose()` 里 `toks = [anchor] + (L−1) 个 mask`，L=10 **机械上能跑**，
但位置 8/9 的 mask token 从没训过。**那不是旋钮，是另一个 draft 模型。**

→ **K 的扫描范围定为 {3, 5, 7}，上限就是出厂的 7。**
（dispatch 写的 3/5/7/9 里的 9 从本轮移除，理由如上，不是我嫌麻烦。）

### 2.2 K 往下走，字节几乎不动 —— 所以 ① 必须按时间判，不能按字节判

| K | 每轮字节 | vs K=7 |
|---|---:|---:|
| 3 | 9538.66 MB | −2.15% |
| 5 | 9643.31 MB | −1.07% |
| 7 | 9747.97 MB | 0 |

因为 target 的 8.4 GB 与行数无关（权重读一次，1 行和 8 行一样），
K 只动那 7 次串行头 GEMV。**字节上 K 的全部空间只有 2.15%，而 tokens/轮
会被截断（K=3 时上限 4.0，P0 实测 K=7 是 4.56）。**

recipe `speculative-acceptance-beats-the-bandwidth-wall` 的 `failure-modes`
第一条正好是 "pricing the round in bytes instead of measured time"；
第三条是 "assuming the maximum proposal count is the optimal one"。
**两条都适用于本轮，方向相反** —— 所以 ① 的判据量是
**ms / accepted-token**，不是 ms/轮，也不是字节。

（MiniCPM5 上 width 4 赢的是 **−24.4%**，不是 dispatch 写的 −16.3%；
见 recipe 的 `effect:` 行。那条 lane 的 drafter 占比大得多，
dlite 的头已被 w4g32 压到只占轮的 8%，**不可照搬**。）

---

## 3. 判据（阈值与测法同时落盘 —— P0 的教训，不留到测完再补）

### ① 提案数 K ∈ {3,5,7} 的 ms / accepted-token

**阈值**：某个 K≠7 要被判 WIN，必须在注册 timing 10 例加权上
把 decode 墙吃掉 **≥13.18%**（= A4 的 5% e2e ÷ decode 占比 37.94%）。
达不到 → 出厂的 7 保留，判 FAIL。

**测法（两路，必须互相对上）**：

- **接受数，精确导出，不额外占设备。** 接受的是**前缀**：若 K=7 的第 r 轮接受
  `a_r` 个，则任意 K′≤7 的该轮接受数**恰好**是 `min(a_r, K′)`。
  序列头是串行因果的 —— 第 t 个提案只依赖 `state_{t-1}` 与 `x[t]`，
  不依赖 t 之后的任何东西，所以前 K′ 个提案与 K 无关、逐位相同；
  target 对共享行的 argmax 也相同。
  → **一次带仪器的 K=7 跑同时给出 K=3/5/7 的 tokens/轮，且是精确值不是外推。**
  P0 只记了聚合的 96/189、98/189，**没记 `a_r` 分布，所以它现在是未知**。
- **时间，真臂测。** K=3/5/7 三条真臂，轮转顺序，每例 ≥5 轮次。
  不靠「从 K=7 减去 (7−K)×头成本」推算 —— 那个头成本本身是本轮要测的量（见 ③）。

**一致性检查（判 VOID 用）**：真臂实测的 tokens/轮 必须与导出的
`mean(min(a_r,K))+1` 吻合；不吻合说明截断不等价，整轮作废重做。

### ② draft 躯干量化的提案 top-1 一致率

躯干 970.16 MB = 每轮字节的 **9.95%**，且已贴在自己带宽墙 88–95%
——**只有量化能动它**。

| 档 | 躯干字节 | 每轮省 | 占轮字节 |
|---|---:|---:|---:|
| w8 | 485.08 MB | 485.08 MB | **4.98%** |
| w4g32 | 303.18 MB | 666.99 MB | **6.84%** |

**②a 阈值（先测质量，不先测速度）**：w8 的提案 top-1 一致率 vs bf16，
在 **≥5 例 × ≥25 轮** 上必须 **≥0.98**；低于 → 该档 STOP。w4g32 同样测，同样阈值。
（口径照搬 `dlite-head-quant` 当年对头的做法：top-1 提案一致率，不是 logit 距离。）

**②b 阈值**：②a 过了才算 ②b —— 用 ① 实测的 `a_r` 分布重算该档的
tokens/轮，换算出的 ms/accepted-token 必须吃掉 decode 墙 **≥13.18%**，
否则判「测了不够」，不开后续 S 轮。

**接受的 token 仍由 target 把关**（`verify_top1` 不变），所以躯干量化
只动提案质量、不动输出正确性 —— 但它**会**动接受数，这正是 ②b 要量的。

### ③ 序列头的非带宽成本（无阈值，记录）

1.3 显示序列头只有 30–33% 被字节解释，余下 **8.7–9.1 ms/轮**（轮的 5–6%）
是串行派发 + 7 次 248320 维 argmax + 7 次 state 递推。

**但必须指出：`dlite-verify-split` 的 12.6–12.8 ms 是 BF16 头的数。**
它归档于 2026-10-30T18:24Z，`dlite-head-quant` 归档于 10-31T00:01Z ——
**verify-split 早于 head-quant，所以出厂 w4g32 tip 上的每步头成本
在任何已提交的 RESULT 里都没有被测过，现在是未知。**
本轮测它，不预测它。

---

## 4. 本轮不做、不主张

- **不改一行 `enginetailor/`。** 与 S0 同样是 archive-only 探针：
  K 的截断在探针里复刻 decode 循环实现（取 `propose()` 返回的前 K 个、
  verify K+1 行），不改引擎。躯干量化在探针里对 `Draft.w` 做
  `mx.quantize` 后替换 `lin()`，同样不落引擎。
- **不碰 ANE。** P0/P1 三轮 STOP+PARK 的结论不在本轮复议。
- **不碰 target。** target 占每轮字节 86.3% 且其余量混着真 KV 工作；
  动它要改数值路径、要过 542 例 qualify，不是本轮规模。
- **不碰注册 suite / 判据 / oracle。**
- **不主张 e2e 收益。** 本轮产出的是判据判定与天花板，不是可合并的候选。
- **不跑注册 gate。** archive-only，无候选可判。

---

## 5. 可证伪的预测（写在测量之前；没有锚的量写「未知」）

P0→P1→S0 三轮的方法论教训是：**没有同类实测可依据的量，写「未知」，
不要写区间** —— 区间看起来更专业，但它把猜测伪装成有分辨率的预测。
本轮据此分开写：

**有锚，所以敢给数：**

1. **K=3 的 ms/accepted-token 比 K=7 差。** 锚：字节上 K=3 只省 2.15%
   （1.1 的 header 实测），而 tokens/轮 从 4.56 被截到上限 4.0（−12.3%）。
   除非头成本远大于 verify-split 的 12.8 ms，否则省的时间买不回截断的 token。
   **可证伪形式：若 K=3 的头段省下 >18.5 ms/轮（= 4.56/4.0 − 1 乘以 157.7 ms），
   这条预测就错。** 而整个头段实测只有 12.6–12.8 ms（BF16 口径，w4g32 只会更小）
   —— 预测 K=3 FAIL。
2. **① 整体 FAIL，出厂的 7 保留。** 同上，且 K=5 的截断损失更小但省得也更少。

**没锚，写未知：**

3. **出厂 w4g32 tip 上每步序列头成本 = 未知。** 唯一可引的 12.6–12.8 ms
   是 BF16 头的（§3），而 head-quant 自己的 0.79 ms/GEMV 与 109–112 GB/s
   两个数互相对不上（49.66 MB ÷ 0.79 ms = 62.9 GB/s），**我不挑一个来用**。
4. **躯干 w8 的提案 top-1 一致率 = 未知。** 头的 1.0000 不可迁移到躯干 ——
   头是最后一层投影、躯干是 5 层 transformer，误差会逐层累积，
   本 lane 没有任何同类实测。**不写区间。**
5. **躯干量化后的接受数变化 = 未知。** 这是 ②b 存在的理由。

---

## 6. 纪律（与 P0/P1/S0 同）

- 每次运行新 `--out` 目录；双 Metal 锁经 `orchestrate/lock_run.py`，单实例。
- **swapout 账本**：窗口内 swapout 增长 ≠ 0 → **整窗 VOID**，移入 `dropped[]`，
  不进任何中位数、**不得并回 `rows[]` 重算**。
- 峰值同时记录，但 **`peak_gb` 不是内存压力的充分指标**（S0 实测 32K 在峰
  12.04 GB、未触 13.0 GB guard 的情况下 swapout +76128）。
- A/A 噪声底：每例跑同配置两遍，先标定地板再判任何差。
- 判据不放宽。测不出来写「本机测不了」，不写「测了不好」。
- 开测前磁盘 >15 GiB：已清 `~/Library/Caches/apxinf-latency-worker-lut6`
  （ANE 编译产物缓存，可再生），12 → **17.74 GiB**。
