# fp8 下 SGLang + FlashInfer 混用的精度问题

> **状态（2026-07-20）**：bf16 已 merge SGL prelude（`MODE=full`）；fp8 仅 ship
> **`rope_store`** 子集（FI qk-norm + SGL fused RoPE/KV-store）。fp8 下 SGL
> qk-norm / `full` 仍为 **STOP**（gate 不过，见下文）。
>
> **相关（2026-07-21）**：fp8 GEMM 侧的 rowwise vs block-scale（DeepGEMM UE8M0）
> 精度分解与权衡见 [`fp8-precision-rowwise-vs-blockscale.md`](fp8-precision-rowwise-vs-blockscale.md)
> —— 结论是 B=1 掉点源于 block **粒度**而非 UE8M0 指数格式。

本文整理 Qwen3-4B / B200 上 batched prefill 路径中，将 **SGLang JIT** 与
**FlashInfer** 组合接入 **fp8 GEMM** 栈时出现的 teacher-forced top-1 精度下降问题：
现象、排查过程、根因、当前策略与 reopen 条件。

---

## 1. 背景

### 1.1 目标

把 SGLang 在 batched prefill 上更快的 JIT 内核接到 enginetailor，替换部分 FlashInfer /
`copy_` 路径：

| 组件 | SGLang JIT | enginetailor 原路径 |
|------|------------|-------------|
| Q/K RMSNorm | `sglang.jit_kernel.norm.fused_inplace_qknorm` | FlashInfer `rmsnorm` |
| RoPE + KV 写入 | `sglang.jit_kernel.rope.apply_rope_inplace_with_kvcache` | FlashInfer RoPE + `torch.copy_` |

任务 slug：`qwen3-4b-b200-sglang-qk-rope-store-port`。

### 1.2 结果概览

| 板子 | 延迟 | Gate | 说明 |
|------|------|------|------|
| **bf16** B16×512 | ~55 → ~53 ms（−3.9%） | PASS | `MODE=full` 已 merge 为默认 |
| **fp8** B16×512 | ~41 → ~39 ms（−4% 量级） | **FAIL**（含 SGL qk-norm） | 仅 `rope_store` 可 ship |

bf16 上组合是 **WIN**；fp8 上「更快但 gate 红」——不是单一 kernel bug，而是
**跨库数值栈在 fp8 路径上不兼容**。

---

## 2. 验收标准（gate）

enginetailor 的权威验收是 teacher-forced **top-1 agreement ≥ 98%**（`python -m enginetailor.models.qwen3.gate`），
不是 free-running token 一致，也不是 op 级 maxabs（见 `AGENTS.md` / `enginetailor/gate.py`）。

### 2.1 关键 stage：batched-prefill-B16-T128

Stage-4 覆盖 **`forward_prefill_batched`**：16 个 distinct prompt、统一 T=128 的
batched prefill，再 decode 32 步。fp8 精度问题 **集中出现在此 stage**。

| 配置 | Stage-4 top-1 | 结论 |
|------|---------------|------|
| 已接受的 fp8 基线（FI qk-norm + FI RoPE + copy KV） | **503/512 ≈ 98.2%** | PASS |
| fp8 + SGL `full` / `qknorm` / 任何含 SGL qk-norm 的组合 | **499/512 ≈ 97.5%** | **FAIL**（< 98%） |

其它 stage（B=1 top-1、distinct decode、Paris probe 等）在 fp8+SGL 尝试中往往仍 PASS，
因此容易误判为「整体没问题」——**必须以 stage-4 为准**。

### 2.2 Dual gate（fp8 实现级诊断，2026-07-19）

对新的 fp8 实现，可用 precision-matched dual gate：

```bash
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128 \
  --fp8-baseline-attr=_bp_sgl_fp8
```

在同一 BF16 oracle 轨迹上，比较「候选 fp8（attr=True）」与「已接受 fp8（attr=False）」：

| 检查项 | 门槛 |
|--------|------|
| 候选 vs 已接受 fp8 | ≥ **99.8%** |
| 候选 vs BF16 oracle | ≥ **97%** |
| 相对已接受 fp8 的 BF16 降幅 | ≤ **0.5 个百分点** |

**注意**：dual gate 使用的 prompt 集合与 stage-4 不完全相同。早期诊断曾出现
**502/512 = 98.0%**（略低于 99.8%）。**标准 gate 的 stage-4 97.5% 才是
fp8+SGL qk-norm 失败的最终证据**——dual gate 是辅助，不能替代 stage-4。

Dual gate 的设计动机（`enginetailor/gate.py`）：在 fp8 路径上区分 **实现回归** 与
**量化本身的质量边界**，避免两个 fp8 路径一起相对 BF16 oracle 漂移。

---

## 3. 排查过程：组件消融

通过 `ENGINETAILOR_BP_SGL_MODE` 拆分 SGL prelude 各段（定义见 `enginetailor/model.py`）：

| `ENGINETAILOR_BP_SGL_MODE` | QK-norm | RoPE | KV store |
|-------------------|---------|------|----------|
| `full` | SGL | SGL fused | SGL fused |
| `qknorm` | SGL | FlashInfer | `copy_` |
| `rope` | FlashInfer | SGL | `copy_` |
| `store` | FlashInfer | FlashInfer | SGL |
| **`rope_store`** | **FlashInfer** | **SGL fused** | **SGL fused** |

环境：`ENGINETAILOR_PREFILL_GEMM=fp8`，`ENGINETAILOR_BP_SGL_FP8=1`。

### 3.1 RoPE：已定位并修复

**现象**：FlashInfer on-the-fly RoPE（从 `positions` + `inv_freq` 算 cos/sin）
vs SGLang float32 **cos/sin cache** RoPE，tensor 级约 **2 ULP** 差异。

**修复**：在 enginetailor 中统一使用共享 float32 cos/sin cache
（`_sgl_rope_cache` / `_rope_qk_cos_sin_cache`），使 FI 与 SGL RoPE **bit-exact**
（maxabs=0）。

**影响**：修复后 `rope` / `store` / `rope_store` 在 dual gate 上可达 **100% parity**；
但 **含 SGL qk-norm 的模式仍 FAIL**——RoPE 不是唯一根因。

### 3.2 QK-norm：SGL 内核本身正确

隔离 probe：`scratch/sgl_prelude_component_probe.py`

```bash
ENGINETAILOR_PREFILL_GEMM=fp8 ENGINETAILOR_BP_SGL_FP8=1 ENGINETAILOR_BP_SGL_MODE=store \
  python scratch/sgl_prelude_component_probe.py
```

结论：

- **SGL `fused_inplace_qknorm`** vs **`ops.rmsnorm.reference`**：**maxabs = 0**
  （与 `F.rms_norm(fp32)` 一致）
- **FlashInfer qk-norm** vs reference：**稀疏 outlier**，maxabs 可达 **~0.25**

因此：**不是「SGL qk-norm 算错了」**；相对 reference，FlashInfer 才是 outlier。
已接受的 fp8 基线 deliberately 使用 FI qk-norm，与整条 FI residual 栈自洽。

### 3.3 Residual / norm 栈：fp8 失败的真正边界

Batched fp8 prefill 的 attention 前序大致为：

```
FI fused_add_rmsnorm  →  fp8 q/k/v GEMM  →  qk-norm  →  RoPE  →  KV write  →  ...
```

当在 **FI residual 栈 + fp8 GEMM** 之上换成 **SGL qk-norm**（虽与 reference 逐点一致）时：

- Stage-4 掉到 **97.5%**（约 **8/512** 步 argmax 在 borderline 上翻转）
- 相对已接受 fp8 基线约 **−0.7pp**

**数值自洽的慢路径**（研究用，未 default）：

```bash
ENGINETAILOR_PREFILL_GEMM=fp8 ENGINETAILOR_BP_SGL_FP8=1 \
  ENGINETAILOR_BP_SGL_REF_RESIDUAL=1 ENGINETAILOR_BP_SGL_MODE=full
```

- 整条 batched fp8 改用 **reference residual / layernorm**（不用 FI fused_add_rmsnorm）
- Stage-4 可回到 **98.0%**
- 代价：B16×512 墙钟 **~41 → ~56 ms**（unfused layernorm，不可 ship）

**结论**：失败模式是 **栈级 incoherence**——SGL qk-norm 的输入分布与 FI
fused_add_rmsnorm + fp8 量化后的激活 **不在同一数值契约下**；隔离 maxabs=0
不足以保证 e2e gate 通过。

### 3.4 可 ship 的 fp8 子集：`rope_store`

RoPE 对齐后，仅保留：

- **FlashInfer qk-norm**（与已接受 fp8 基线一致）
- **SGL fused RoPE + KV store**（latency 收益所在）

| 指标 | 结果 |
|------|------|
| Dual gate parity | **512/512 = 100%** |
| Standard gate stage-4 | **98.0% PASS** |
| fp8 B16×512 墙钟 | **~39.5 ms**（与 SGLang fp8 持平） |

**fp8 默认策略**（`enginetailor/model.py`）：若 `ENGINETAILOR_BP_SGL_MODE` 未显式设置且为 `full`，
在 fp8 下 **自动降级为 `rope_store`**。

---

## 4. 根因模型

```mermaid
flowchart TB
  subgraph accepted ["已接受 fp8 基线 ✅"]
    A1[FI fused_add_rmsnorm] --> A2[fp8 q/k/v GEMM]
    A2 --> A3[FI qk-norm]
    A3 --> A4[FI RoPE + copy KV]
    A4 --> A5[attn + fp8 MLP ...]
  end

  subgraph broken ["fp8 + SGL qk-norm ❌"]
    B1[FI fused_add_rmsnorm] --> B2[fp8 q/k/v GEMM]
    B2 --> B3["SGL qk-norm (≈ reference)"]
    B3 --> B4[...]
    B4 --> B5["stage-4: 97.5%"]
  end

  subgraph shipped ["fp8 当前默认 ✅"]
    C1[FI fused_add_rmsnorm] --> C2[fp8 q/k/v GEMM]
    C2 --> C3[FI qk-norm]
    C3 --> C4["SGL RoPE+store + 共享 cos/sin cache"]
    C4 --> C5["stage-4: 98.0%, wall ~39 ms"]
  end

  subgraph slow ["研究路径 🐌 不 default"]
    D1[reference residual/norm] --> D2[SGL full]
    D2 --> D3["gate 可恢复, wall +37%"]
  end
```

**一句话**：在 98% teacher-forced 门槛下，fp8 路径对 **borderline argmax** 极敏感；
跨库拼装时，即使某个 kernel 与 reference **bit-exact**，只要与上下游 **数值契约**
不一致，就会在 stage-4 上稳定 FAIL。

---

## 5. 与「SGLang 服务端 fp8 是否正确」的区别

| | SGLang 服务端 fp8 | enginetailor fp8 + 部分 SGL JIT |
|--|-------------------|-------------------------|
| 栈 | 端到端 SGL 自有实现 | FI norm/residual + fp8 GEMM + 可选 SGL 片段 |
| 自洽性 | 内部一致 | 需显式保证片段与 FI/fp8 栈契约一致 |
| enginetailor gate | 不适用 | stage-4 是硬门槛 |

**不能**把 enginetailor 上 fp8+SGL qk-norm 的 97.5% 等同于「SGL fp8 内核错误」——
这是 **enginetailor 拼装路径** 在 fp8 下的兼容性问题。

---

## 6. 当前 main 上的默认策略

| 板子 | SGL prelude | 环境变量要点 |
|------|-------------|--------------|
| **bf16** | `MODE=full` | `ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1`（默认 ON） |
| **fp8** | 自动 **`rope_store`** | `ENGINETAILOR_BP_SGL_FP8=1`（默认 ON）；未显式设 `ENGINETAILOR_BP_SGL_MODE` 时 `full` → `rope_store` |
| **fp8 + SGL qk-norm** | 不 default | 需 `ENGINETAILOR_BP_SGL_REF_RESIDUAL=1` + `MODE=full` 才数值自洽，且极慢 |

### 6.1 相关环境变量

```bash
# SGL prelude 总开关（bf16/fp8 默认 ON）
ENGINETAILOR_BP_SGL_QK_ROPE_STORE=1   # 设为 0 则整条回到 FlashInfer + copy

# fp8 下是否启用 SGL prelude（默认 ON）
ENGINETAILOR_BP_SGL_FP8=1

# 组件模式；fp8 且未显式设置时，full 自动降为 rope_store
ENGINETAILOR_BP_SGL_MODE=full|qknorm|rope|store|rope_store

# 研究用：fp8 下用 reference residual/layernorm，使 SGL qk-norm 栈自洽（慢）
ENGINETAILOR_BP_SGL_REF_RESIDUAL=1
```

### 6.2 代码位置

| 内容 | 路径 |
|------|------|
| Prelude 逻辑与 mode 降级 | `enginetailor/model.py`（`_bp_sgl_*`，`forward_prefill_batched`） |
| Dual gate | `enginetailor/gate.py`（`--fp8-baseline-attr=`） |
| Tensor 级组件 probe | `scratch/sgl_prelude_component_probe.py` |
| 任务说明 | `tasks/qwen3-4b-b200-sglang-qk-rope-store-port.md` |

---

## 7. Reopen 条件（fp8 + SGL qk-norm / full）

在 **不放宽 gate** 的前提下，reopen 需满足其一：

1. **整条 residual 栈统一**  
   batched fp8 prefill 全程使用同一套 norm/residual 语义（全 reference、全 FI、或全 SGL），
   gate ≥98%，且墙钟可接受。

2. **源码级对齐**  
   在 FlashInfer / DeepGEMM / SGL 一侧修改 kernel 或 epilogue，使 FI
   `fused_add_rmsnorm` 输出与 SGL qk-norm 输入在 fp8 路径上 **e2e 等价**
   （不能仅靠 isolated maxabs=0）。

3. **Residual 栈升级且不失速**  
   找到比 `ENGINETAILOR_BP_SGL_REF_RESIDUAL=1` 更快、又能与 SGL qk-norm 自洽的 norm 路径
   （当前 reference 路径 +37% wall，不可 ship）。

---

## 8. EXPERIENCE 时间线（摘要）

| 日期 | 事件 |
|------|------|
| 2026-07-19 | SGL qk/rope/store port merge **bf16**；fp8 因 dual gate 98.0% < 99.8% 标记 STOP |
| 2026-07-19 | 加入 `--fp8-baseline-attr` dual gate 基础设施 |
| 2026-07-19 | fp8 组件消融：`qknorm` / `rope_store` / `full` dual parity 均为 502/512；**标准 gate stage-4 为 499/512 = 97.5%** |
| 2026-07-20 | 共享 cos/sin cache：RoPE bit-exact；**fp8 default = `rope_store`**，dual 100%，stage-4 98.0% PASS |
| 2026-07-20 | 确认 SGL qk-norm == reference；FI qk-norm 为 outlier；`REF_RESIDUAL` 可恢复 gate 但太慢 |

完整 ledger：`EXPERIENCE.md` 中 `sglang-qk-rope-store-port` 相关条目。

---

## 9. 复现与诊断命令

```bash
conda activate sglang
export ENGINETAILOR_MODEL_DIR=$DATA/models/Qwen3-4B

# 标准 gate（bf16 默认）
python -m enginetailor.models.qwen3.gate 128

# fp8 基线（已 ship 的 rope_store 默认）
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128

# fp8 + 显式 full（预期 stage-4 FAIL）
ENGINETAILOR_PREFILL_GEMM=fp8 ENGINETAILOR_BP_SGL_FP8=1 ENGINETAILOR_BP_SGL_MODE=full \
  python -m enginetailor.models.qwen3.gate 128

# fp8 dual gate 诊断
ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128 \
  --fp8-baseline-attr=_bp_sgl_fp8

# 组件级 maxabs（单层 q/k，非 e2e gate）
ENGINETAILOR_PREFILL_GEMM=fp8 ENGINETAILOR_BP_SGL_FP8=1 ENGINETAILOR_BP_SGL_MODE=store \
  python scratch/sgl_prelude_component_probe.py
```

---

## 10. 相关但未混淆的事项

- **packed-QKV retile**（`sglang-qkv-retile`）：STOP，主因是 latency 收益不足，与
  本文 fp8 精度问题不同；该任务中 SGL qk-norm 在 isolation 下仍 bit-exact。
- **fp8 SwiGLU+quant 融合**（`fp8-epilogue-numerics`）：已 merge，作用于 MLP 下游，
  与 attention prelude 精度栈无关。
- **bf16 DeepGEMM SwiGLU epilogue**（`deepgemm-fi-swiglu-epilogue`）：bf16-only
  MLP 源码融合，不改变 fp8 prelude 结论。

---

*文档版本：2026-07-20，对应 main @ `deepgemm-fi-swiglu-epilogue` 合并前后策略。*
