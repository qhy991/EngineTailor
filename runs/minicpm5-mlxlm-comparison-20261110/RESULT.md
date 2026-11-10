# RESULT — 社区对标：mlx-lm 同机同精度横评（MiniCPM5-2B / M4）

Issue: https://github.com/qhy991/EngineTailor/issues/267 （owner 批准）

**一句话结论**：在同一台 M4、同一 BF16 快照、同一 16 例套件与同一生成设置下，
shipped 引擎（A）对社区标准 mlx-lm `generate_step`（B）的端到端请求延迟几何均值
**1432.36 ms vs 1568.56 ms（B/A = 1.095，A 快约 9.5%）**；优势主要来自 prefill
（TTFT 几何均值 289.31 vs 399.90 ms，B/A = 1.382），decode 基本持平
（TPOT 49.02 vs 49.70 ms/token，B/A = 1.014）。代价是峰值设备内存 A 高 0.67 GB。
这是 **B1 单请求对比**；批量吞吐（continuous batching / paged KV）不在本轮范围。

## 方法（严格同条件）

| 项 | 值 |
|---|---|
| 模型快照 | openbmb/MiniCPM5-2B `f97400052a43d642bbc6e9975e2397e3ae6a6b52`（本地 HF snapshot，manifest sha256 两臂一致） |
| 精度 | BF16（两臂全部权重 bfloat16，A 臂引擎自检强制） |
| 套件 | `targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json`（16 例双语 real-question，含 2 例 tool declarations、4 例 6 轮多轮） |
| Chat template | 两臂逐 token 相同（`prompt_token_ids` 16/16 完全一致，均由同一 transformers tokenizer + `enable_thinking=False` + 原生 tools 渲染） |
| 生成设置 | greedy（B 臂 `make_sampler(temp=0.0)`）、max_new_tokens=256、ctx4096、checkpoint EOS {1, 130073} 停止 |
| A 臂 | shipped 引擎：`enginetailor.models.minicpm.Engine(variant="candidate")`，默认配置（pipeline decode 开、DSpark 关），源码未修改，repo commit `25bdeb9` |
| B 臂 | 独立脚本：`mlx_lm.generate.generate_step` + `make_prompt_cache`（标准 KV cache；不用 pipeline_decode 变体、不用 DSpark/任何草稿） |
| 环境 | `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`：Python 3.12.10、mlx 0.32.3、mlx-lm 0.32.0、transformers 5.19.0；macOS 27.0.1，Mac mini M4 16 GB |
| 计时 | 每例 `mx.synchronize()` 夹逼：TTFT = prefill 完成点；TPOT = decode 段 / (输出token−1)；latency = 完整请求；每例前 `mx.reset_peak_memory()` |
| 采样 | 每臂 1 趟全套件 untimed warmup（覆盖 mx.compile 编译与分配器增长）+ 5 趟 measured，每例取 median；fresh session/KV per request |
| 纪律 | 双 Metal 锁（`/tmp/enginetailor-metal.lock` + `~/.cache/enginetailor/metal-measure.lock`）一次性锁住整个 A→B 窗口，臂间无外来 GPU 工作；每臂 fresh process；每臂前查 swap（红线 8 GiB，实测 0 MB）；测量串行 |

## 结果（绝对值 + 比值；每例 5 趟 median 后再几何均值）

### 总体（16 例几何均值）

| 指标 | A（shipped） | B（mlx-lm） | B/A |
|---|---:|---:|---:|
| TTFT（prefill）ms | 289.31 | 399.90 | **1.3823** |
| TPOT（decode）ms/token | 49.02 | 49.70 | **1.0139** |
| 完整请求延迟 ms | 1432.36 | 1568.56 | **1.0951** |
| 峰值设备内存（全臂 max）bytes | 6,321,098,860 | 5,651,267,660 | 0.894（A 高 669,831,200 ≈ 0.62 GiB） |

### 分类几何均值（latency ms / B/A）

| 类别（各 4 例） | A | B | B/A | TTFT B/A | TPOT B/A |
|---|---:|---:|---:|---:|---:|
| tool_use | 1324.6 | 1455.1 | 1.0985 | 1.3641 | 1.0419 |
| coding | 1609.6 | 1786.6 | 1.1100 | 1.5907 | 1.0430 |
| retrieval | 2134.5 | 2204.1 | 1.0326 | 1.2327 | 1.0117 |
| conversation | 924.9 | 1056.5 | 1.1422 | 1.3649 | 0.9612 |

### 逐例（median）

| case | P tokens | 输出 A/B | TTFT A | TTFT B | TPOT A | TPOT B | 延迟 A | 延迟 B | token 一致 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| tool-zh-search | 342 | 25/25 | 466.7 | 547.8 | 47.24 | 49.72 | 1599.3 | 1737.7 | 完全相同 |
| tool-en-read | 338 | 21/21 | 463.6 | 538.9 | 47.87 | 49.65 | 1419.7 | 1531.9 | 完全相同 |
| tool-zh-json | 89 | 19/19 | 156.1 | 249.2 | 48.02 | 49.39 | 1021.3 | 1141.2 | 完全相同 |
| tool-en-route | 89 | 26/26 | 157.6 | 250.6 | 47.06 | 49.38 | 1327.4 | 1475.6 | 完全相同 |
| code-zh-fix | 76 | 26/26 | 152.7 | 247.9 | 47.31 | 48.91 | 1337.7 | 1470.7 | 完全相同 |
| code-en-fix | 83 | 44/44 | 152.9 | 241.9 | 46.33 | 48.92 | 2145.0 | 2344.9 | 完全相同 |
| code-zh-review | 77 | 20/21 | 156.8 | 242.0 | 48.06 | 49.46 | 1063.4 | 1231.2 | 17 token 后分叉 |
| code-en-test | 91 | 45/45 | 151.5 | 244.6 | 46.56 | 49.05 | 2200.1 | 2399.8 | 完全相同 |
| retrieve-en-exception | 2029 | 42/42 | 2693.0 | 2683.1 | 49.29 | 51.13 | 4718.5 | 4798.4 | 完全相同 |
| retrieve-zh-exception | 2032 | 33/35 | 2750.0 | 2730.8 | 49.66 | 51.75 | 4329.3 | 4487.4 | 22 token 后分叉 |
| retrieve-en-summary | 126 | 41/35 | 179.0 | 273.9 | 46.79 | 49.82 | 2047.8 | 1967.5 | 1 token 后分叉 |
| retrieve-zh-table | 100 | 7/7 | 170.6 | 260.1 | 54.27 | 49.40 | 496.2 | 557.1 | 完全相同 |
| history-zh-plan | 181 | 35/35 | 243.8 | 335.6 | 47.22 | 49.39 | 1852.5 | 2010.5 | 完全相同 |
| history-zh-correction | 183 | 5/5 | 245.1 | 336.5 | 57.77 | 50.54 | 473.1 | 538.7 | 完全相同 |
| history-en-plan | 168 | 34/38 | 242.9 | 331.9 | 46.21 | 49.28 | 1765.9 | 2160.1 | 7 token 后分叉 |
| history-en-correction | 169 | 5/5 | 248.6 | 334.0 | 56.64 | 49.54 | 472.9 | 532.5 | 完全相同 |

读法备注：
- 短 prompt（≤200 token）B 臂每次请求固定多花 ~90–95 ms TTFT（如 89 token prompt：A ≈157 ms vs B ≈250 ms）；2k token prefill 两臂持平（2693.0 vs 2683.1 ms）。A 的 TTFT 优势全部来自短 prompt 段。
- 5–7 token 的极短输出例（retrieve-zh-table、history-*-correction）TPOT 样本太少且受 decode 首步固定成本影响，A 反而 54–58 ms/token；conversation 类 TPOT B/A=0.9612 即由此造成，不宜外推。
- 4 个分叉例的延迟比受输出长度不同影响（如 retrieve-en-summary B 少生成 6 token 而延迟更低）。

## 精度（同 BF16 → 逐 token 对比 + 对冻结原始答案）

- **prompt 完全一致**：16/16 `prompt_token_ids` sha256 相同 → 分叉不来自模板/分词。
- **两臂各自完全确定**：5 趟输出逐 token 相同（A、B 所有 16 例），greedy 无运行内随机性。
- **A vs B**：12/16 逐 token 完全相同；4 例单点分叉后级联（分叉点：code-zh-review@17、retrieve-zh-exception@22、retrieve-en-summary@1、history-en-plan@7）。
- **对实验冻结原始答案**（`reference/oracle.json`，sha256 `622b5c1e…`）：A 14/16 相同，唯二偏差是资格认定时已审阅接受的两个等价对（history-en-plan、history-zh-plan）；B 也是 14/16 相同，但子集不同（偏差在 code-zh-review、retrieve-zh-exception、retrieve-en-summary）。
- **机制**：BF16 greedy 的 near-tie logits 上 1-ULP 级 argmax 翻转，翻转后级联改写后续文本；不是采样或模板差异（两臂 greedy、模板逐 token 相同）。
- **语义审阅**（逐条读了全部 5 个分叉对； reviewer: Open-Cake worker）：
  - retrieve-en-summary：A=冻结答案；B 等价复述，但丢了 10:05/10:12 两个时间戳并加了 "due to empty index" 因果。
  - history-en-plan：B=冻结答案；A 的第 3 步为已接受的等价改写（"Update docs if needed." vs "Finalize and commit."）。
  - code-zh-review：A=冻结答案；B 的反例输入由 `x = None` 变 `x = 0`——内容性改变，near-tie 翻转所致，记为 B 臂本例质量偏差。
  - retrieve-zh-exception：A=冻结答案；B 等价改写（显式提及"文档分区"）。
  - history-zh-plan：A=B，二者对冻结答案均为已接受的等价改写（"输出路径" vs "输出完整路径"）。

## mlx-lm 有没有我们没有的技巧

没有实质性缺口。逐项核对 mlx-lm 0.32.0 `generate.py`/`cache.py`：

- `generate_step` 的 decode **不用 `mx.compile`**（逐算子 eager 调度）；A 的整步编译（embedding+42 block+norm+head）在此只换来 ~1.4% TPOT——decode 已接近该模型/机器的带宽瓶颈。
- `mx.async_eval` 提交 t+1 再读 t 的流水线：两臂都有（A 的 pipeline_decode 即同一手法）。
- prefill 按 2048 分块、KV cache 按 256 步增长：标准实现；A 的 prefill 单次原生增长 + 末位 lm-head 在短 prompt 上反而更快。
- B 臂每请求 ~90–95 ms 固定开销（短 prompt TTFT 差），来源是 `generate_step` 的 Python 侧装配/缓存构造；2k prefill 时该固定项被摊平到持平。
- 批量方向（continuous batching / paged KV / 量化 KV）mlx-lm 具备而本目标（B1 agent 请求）不启用；这是 vLLM 类引擎的强项，另记，不在本轮结论内。

## 噪声与纪律核验

- swap：两臂开测前均 0 MB（红线 8192 MB）；整个窗口双 Metal 锁独占，无外来 GPU 工作介入（排队期间另一会话的 acceptance 任务先行完成，序列化符合纪律）。
- 重复性：A 臂例内 5 趟延迟极差/中位 median 3.23%（max 15.2%，最短例）；B 臂 median 2.93%（max 16.9%）。rep4/rep0 延迟比 median：A 1.0114、B 0.9903——无升温漂移。
- e2e 差距（9.5%）显著大于噪声（延迟 15/16 例 B>A）；TPOT 差距（1.4%）小于单例噪声但几何均值方向一致（13/16 例 B>A；其余 3 例为 5–7 token 极短输出，A 的首步固定成本摊在极少 token 上，属小样本假象）。

## 限制

- **B1 单请求对比**；不覆盖批量吞吐、paged KV、量化 KV、连续批调度。
- 跨引擎对比，数字不是"对自家基线"的同会话配对百分比，不能与 PROGRESS 中的配对增益复合。
- 4 个分叉例的延迟比部分反映输出长度差异；结论以几何均值与相同输出例为准。
- 峰值内存为 MLX 分配器进程口径（`mx.get_peak_memory`），非整机内存。

## 复跑与归档

```bash
bash runs/minicpm5-mlxlm-comparison-20261110/run_comparison.sh   # 约 8–10 分钟，含锁等待
```

归档（本目录，gitignored 原始数据 + 已提交本报告）：
`arm_a_shipped.py`（A 臂驱动）、`arm_b_mlxlm.py`（B 臂独立脚本）、`compare.py`（对比/一致率）、
`run_comparison.sh`（锁/swap 纪律）、`run.log`、`arm_a.json`、`arm_b.json`、`comparison.json`。

sha256：arm_a_shipped.py `9a4d9d1b…`，arm_b_mlxlm.py `28c1eb37…`，compare.py `8bcbeec1…`，
run_comparison.sh `3bef06ae…`，arm_a.json `a508ef10…`，arm_b.json `e9a716a9…`，comparison.json `0108a92c…`，
agent-suite.json `9d7c0174…`。A 臂源码 = repo commit `25bdeb9`（未修改）。
