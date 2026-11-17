# PLAN — 第 105-A 轮：SiLU 融合（`sigmoid × mul`）

- run: silu-fusion-20261117
- issue: 491
- round: 105-A
- kind: 源码审计 + 有界设备机制核对（不加载模型、不改 oracle/gate）
- 预登记写于任何本机测量之前；测量只补观测，不改本文件的判据。

## 0. 要判定的问题

第 104 轮普查（`runs/mlx-op-utilization-20261117/RESULT.md` §5.1）测到
`elem.silu` 平台利用率 36.4% / 40.2%，机制是**同一次调用走了两趟内存**
（`sigmoid` 88.9 GB/s 与 `mul` 91.2 GB/s 各自都在平台）。本轮要判定的是：

> **这个两 kernel 结构在真实目标的生产调用链上是否仍然存在？**

- 若存在 → 按 issue ②③④实现融合并跑该目标的注册 gate + 语义复核。
- 若不存在（生产链已是一 kernel）→ 按 issue 纪律**直接 CLOSE**，不写新 kernel、
  不跑 e2e、不加载模型。CLOSE 本身就是本轮交付。

## 1. 判据（测量前写定）

**C1（结构判据，决定是否 CLOSE）：**
逐条核对三个被点名目标（qwen-image21 / minicpm5 / clef）里每个 SiLU / SwiGLU
调用点，回答"该调用在 MLX 里提交几个 kernel"。判定规则：

- **全部站点都是 1 kernel** → CLOSE。
- **存在 ≥1 个生产站点是 2 kernel** → 进入实现分支（C2–C4）。

1 kernel 的三种合法形态（本轮都要在源码里核到，不靠猜）：
1. `mx.compile` 融合：`nn.silu` 本身是 `@mx.compile(shapeless=True)`；MLX 的
   fusion 资格是 unary/binary/ternary/broadcast（`mlx/compile.cpp: is_fusable`），
   `x*sigmoid(x)` 与 `silu(g)*u` 都在资格内；
2. 嵌套 compiled 被外层 compile 以 tracer 内联（`compile.cpp`：输入是 tracer 时
   `return fun(inputs)`），因此 `mlx_lm.swiglu`（已 compile）在模型的大 compile
   里不会退化成独立 kernel；
3. 自定义融合 kernel（GEMM epilogue 里直接算 `silu(gate)*up`，只写一次结果）。

**C2（若进入实现分支，数值判据，二选一，先定后测）：**
- 首选 **bit-exact**：融合后每个输出元素与现网 kernel 序列逐位相等
  （`mx.array_equal` 全 True）。理由：同一代数、同一 dtype、每步都按 dtype 舍入的
  融合属于"代数学相同"的改动，按仓库规则用位级门槛。
- 只有 bit-exact 不成立时才退到**注册 gate 容差**：minicpm5 的注册门
  （`enginetailor/models/minicpm/gate.py`）要求 overall/zh/en 每个总体都在
  baseline−1.5 点以内且 negative control 被拒；同时必须做完整答案语义复核
  （`gate_semantic_agent`）。这一步不得用 op 级 report 代替。

**C3（若进入实现分支，e2e 判据）：**
- 比的两臂必须只差这一层杠杆：candidate 引擎 + 融合 ON vs 同引擎 + 融合 OFF
  （env kill switch），不得用 public-vs-candidate（后者还差 int8/编译/管线等）。
- 至少一个真实目标上跑注册 gate +（candidate vs public 的）完整答案对比；
  e2e 数值取该 lane 的注册 bench 协议，报告 per-layer 贡献与总 e2e、峰值内存。

**C4（e2e 上界，纸面，先算好）：**
minicpm5-2B（`hidden 2048 / inter 6144 / 42 layers`，
`targets/minicpm5-2b-m4-bf16-agent-v1`，快照 revision `f9740005…`）。
若生产链是两 kernel，每 token 每层多付 `2 × I × 2B`（写 + 读中间量）
= 24,576 B；42 层 = **1.032 MB / token**：

| prompt tokens | 可省流量 | @96.8 GB/s（普查实测组合体速率） |
|---:|---:|---:|
| 1024 | 1.06 GB | 10.9 ms |
| 2048 | 2.11 GB | 21.8 ms |
| 4096 | 4.23 GB | 43.7 ms |

这是 TTFT 的上界；折算成请求 e2e 需要该 lane 的实测 prefill 时间（本轮 CLOSE
时不测，不编数字）。decode（T=1）只剩 42 次多余的 kernel 提交，约 0.1–0.2 ms/step。

## 2. 先做零设备源码审计（本文件 §3 的测量之前）

对象与证据来源（全部仓内文件或读源码，不占设备）：

| 目标 | 生产调用链 | 预期 |
|---|---|---|
| qwen-image21 | `enginetailor/models/qwen_image21/engine.py:_swiglu` | GEMM+SwiGLU 单 kernel（自定义 MPP kernel） |
| clef-flash9b | `enginetailor/models/clef_flash/m4a012.py:_c14_create_mlp` / `create_mlp` | GEMM+SwiGLU 单 kernel（`A13SwiGLU` epilogue） |
| minicpm5-2B | 上游 `mlx_lm.models.llama.MLP` → `mlx_lm.models.activations.swiglu`（已 compiled）；candidate `step_call`/`block_call` 内同函数 | 1 kernel（compiled，或被外层 compile 以 tracer 内联） |

同时核对 MLX 源码（tag v0.32.3 与安装版本 0.31.2 的 Python/绑定一致性）：
`mlx/compile.cpp` 的 `is_fusable` 与 tracer 内联、`mlx/backend/metal/compiled.cpp`
的逐节点 dtype 临时量（融合不把中间值升到 FP32）、`nn.silu` 与
`mlx_lm.models.activations.swiglu` 的 `@mx.compile` 装饰器。

外加仓内既有先例（不是本轮新测）：
- `recipes/m1-row4-packed-projection-with-fused-swiglu.md`（MLX `mx.compile` 融合 SwiGLU，byte-exact）；
- `recipes/gemm-swiglu-epilogue-fusion.md`（epilogue 融合把独立 activation kernel 删掉）；
- 外部知识库 `metal-kernelwiki` 页 `wiki/mlx-swiglu.md`（2026-10-07，M4/MLX 0.31.2/
  MLX-LM 0.31.3）：库内 `swiglu` 已 compile；`expression` 与 `library_compiled`
  输出精确相同；BF16 custom MSL 与两者都不是逐位等价；M512 下 compiled 更快但
  M1/M32 轮次反转；结论"无模型收益"。

## 3. 设备测量（只在 §2 发现"存在 2 kernel 生产站点"时才需要）

本轮按 issue"零设备优先"：若 §2 判 C1=全部 1 kernel，则**不取设备**，CLOSE。
若 C1 发现缺口，则用下面预登记的协议测成本结构与候选：

### 3.1 成本结构（两种口径都报，不换指标）

- shape：普查的 `T4096×D4096` 与 `T4096×D12288`，以及缺口所在层的真实
  `(T, I)`；BF16。
- cell：`x*sigmoid(x)` 裸表达式（两 kernel）；`sigmoid` 单独；`mul` 单独
  （输入为预先算好的 sigmoid）；`nn.silu(x)`（生产 API）；`silu(g)*u` 裸表达式；
  安装版 `mlx_lm.swiglu`；`mx.compile` 扁平 SwiGLU。
- 每个 cell：5 次预热后 31 个样本取中位数；`mx.eval` 计入区间。
- 报 ms + GB/s（理想流量与真实流量两列）+ **中间张量 `.nbytes` 实测值**
  （不按 dtype 猜）。
- 分母：本机实测带宽平台（普查 `C_bw_rw`，≥96.7 GB/s，是下界）；不引 datasheet。

### 3.2 若实现，数值与 e2e

- 数值按 C2：先测 `mx.array_equal(融合, 现网)`；bit-exact 不成立才用注册 gate。
- e2e 按 C3：candidate+ON vs candidate+OFF、同进程同权重、交替臂、注册 bench
  协议；报告 per-layer 贡献与总 e2e。峰值设备内存两臂都要报。
- 不达标即放弃，不连续重抽。

## 4. 设备纪律

- 两把锁：`/tmp/enginetailor-metal.lock`、`~/.cache/enginetailor/metal-measure.lock`，
  经 `python -m orchestrate.lock_run` 持有。
- 设备上界 30 min（issue 硬约束）；每段前后取 `vm_stat`，swapouts Δ>2000 页判该段
  VOID；thermal 非 0 记录。
- 不加载模型、不跑 gate/bench，除非 C1 进入实现分支。
- 不写盘张量；随机输入在目标 dtype 直接生成。
