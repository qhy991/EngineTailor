# 迁移优化实验：论文可引用材料（Qwen3.5-2B × RTX 5070）

**Date:** 2026-07-26  
**Cell:** `qwen35-2b-rtx5070-beat-sglang`（hybrid GDN + full-attn，sm_120，8GB WSL2）  
**Paper hook:** Contribution 4 / H2 — *frozen experience (recipes + STOP list) transfers to an unseen model×hardware cell without weakening the target gate*  
**Related docs:** [`B200-TO-5070-TRANSFER.md`](B200-TO-5070-TRANSFER.md), [`paper/PAPER-PLAN.md`](../paper/PAPER-PLAN.md), campaign `PLAN.md` / recipes under `recipes/`

---

## 0. 一句话结论（给论文作者）

**有收益，且可以作为迁移经验实验支撑论文论点——但只能按「机制可迁移 + 门控下验证」来写，不能写成「跨 cell 无脑加速 ×N」。**

| 主张强度 | 是否站得住 | 建议论文用法 |
|---|---|---|
| Experience / recipes 作为可检验假设，在新 cell 上缩短搜索并产出 gate-verified 改进 | **是** | §7 transfer / ablation 主证据 |
| 部署足迹类机制（碎片回收、单副本权重）跨 stack 复用 | **是（有正负两端）** | 正例 C11；机制成立但 PP 否证 C12 |
| B200 内核级 WIN 直接搬到 5070 仍加速 | **否（多数 STOP）** | 负迁移 / 边界条件（sm_120、DeepGEMM） |
| Prefill 相对 SGLang fp8 追平（Board B ≥0.95×） | **否（仍 ~0.72×）** | 勿作 transfer 成功判据；作「精度 razor 限制迁移」 |
| Decode 相对 SGLang fp8 ~1.03× | **弱支撑迁移** | tip 演进关闭残差；首选 legal lever（cudnn-tail）同会话 **-8.7%**，不宜写成「迁移出 decode 杠杆」 |

---

## 1. 性能收益：诚实分档

### 1.1 C11 — `prefill-fp8-footprint-close-sgl`（**有明确吞吐收益**）

| 项目 | 数值 | 证据 |
|---|---|---|
| Lever | `ANE_QWEN35_FP8_LOWMEM_PREP`：GPU-quant → CPU-stage → `empty_cache` → repack | `runs/prefill-fp8-footprint-close-sgl/RESULT.md` |
| Gate | **127/128 PASS**，fp8-hash 与 OFF 路径 byte-identical；negctrl 111/128 REJECT | `gate_lowmem_on.log` / `negctrl_lowmem_on.log` |
| Board A（同会话 crater→修复） | PP@4k **1166.1 → 11252.8**（**9.65×**）；gen **78.2 → 87.2**（+11%） | RESULT Board A 表 |
| 相对健康 baseline（C8 暖稳态 ~10500） | 约 **+7%**（≥5% bar），且消除间歇 crater | RESULT 诚实脚注；**禁止**单独引用「9.65× speedup」而不提 crater |
| Reserved after prep | **8502 → 4978 MiB**（frag tail ~1596 → 24 MiB） | residency probe |
| Board B vs same-day SGL fp8 | 仍 **~0.72×**（SGL ~15697）；SLA ×0.95 **未达** | 本 lever 只清碎片尾，不消 5.3GB 双副本 residency |

**论文可用论点：**  
在新 cell（hybrid + 8GB + WSL2）上，旧 recipe「weight-prep 后 `empty_cache`」（C8）**不够**；经验账本把残差钉成「persistent e4m3 与 transient 交错 → empty_cache 不可回收的 frag tail」。Agent 在 **不碰 frozen oracle、不 role-widen** 的约束下，把机制 refinement 为 CPU-stage defrag，得到 **gate-pass 的吞吐恢复 + 部署确定性**。这是 *transfer of a named mechanism with local adaptation*，不是抄代码。

**Recipe 沉淀：** `recipes/prefill-fp8-board-8gb-weightprep-cpu-stage-defrag.md`（WIN）

### 1.2 C12 — `prefill-fp8-onecopy-close-sgl`（**有足迹 / decode 侧收益；PP 否证**）

| 项目 | 数值 | 证据 |
|---|---|---|
| Lever | `ANE_QWEN35_FP8_ONECOPY`：graph decode 复用 prefill fp8，释放 dead bf16 backing（默认 gate_up-only） | `runs/prefill-fp8-onecopy-close-sgl/RESULT.md` |
| Gate | gate_up-only **126/128 PASS**；full gate_up+gdn **124/128 FAIL**（non-monotonic razor） | RESULT §TRY |
| Footprint | reserved **5464 → 4360 MiB**（−1104 MiB gate_up）；free **1213 → 2583** | residency logs |
| vs SGL fp8-native ~3160 MiB | 双副本差距减半（5.3 → 4.36 GB） | Board B footprint pack |
| PP@4k | **FLAT**（11397 vs 10673，区间重叠；prefill graph byte-identical） | Board A — **residency 不再是 PP 瓶颈** |
| gen@4k | **87.3 → 97.3**（**+11%**，fp8 M=1 decode） | Board A |
| Verdict | ENABLE / strategic_merge，**非 WIN**（Board A PP≥5% 与 Board B×0.95 均不可达） | RESULT frontmatter |

**迁移先验来源（TASK MEMORY 明示）：** MLX「free redundant gate_up」、Orin「never rematerialize bf16」、C8 additive-residency 表、C11 lowmem recipe（见 `MANAGER-KICKOFF.md`）。

**论文可用论点（正负一体）：**  
跨 stack 的「单副本 / 勿重物化 bf16」先验 **机制上成立**（足迹真实下降、gate 可通过、gen 受益），但在本 cell 上 **不转化为 prefill 吞吐**——因为 C11 已离开 VRAM-edge。这正是论文要的 *transfer 可检验性*：recipe 是先验，**metric class 由测量决定**；否证本身强化「必须 engine-level gate + board」，而非 microbench/口号迁移。

**Recipe 沉淀：** `recipes/prefill-fp8-onecopy-decode-reuse-drop-bf16.md`（CONDITIONAL）

### 1.3 Decode 路径 C10r3（**parity 达成；弱迁移故事**）

| 项目 | 数值 | 证据 |
|---|---|---|
| Same-day Board B | omoe warm-steady gen@4k **~91.4** vs SGL fp8 **88.73** ≈ **1.03×** | `runs/sglang-decode-residual-close-r3/RESULT.md` |
| vs C9 | C9 **0.912×**（78.3 vs 85.86）→ 残差由 tip 演进关闭，**无新 decode lever** | RESULT §JUDGE |
| 首选 legal lever | `flashinfer-cudnn-tail` 同会话 **-8.7%**（DID_NOT_HOLD） | RESULT / recipe_outcomes |
| Attribution | decode 仍 ~84% GEMM/HBM @M=1 | profile bucket 表 |

**论文用法：** 可写「在经验 STOP 列表约束下，agent 避免重开 forbidden levers，并诚实关闭方向」；**不要**写成「从 B200/SGL 迁移出某 kernel 从而 beat SGL」。

### 1.4 B200 → 5070 内核迁移清单（**负迁移 / 边界——同样支撑论点**）

见 `docs/B200-TO-5070-TRANSFER.md` + inventory `runs/qwen35-2b-rtx5070-b200-migrate-inventory/`：

- DeepGEMM / block-scaled fp8：**sm_120 Unsupported** → STOP  
- 多项 B200 default-on fuse：在 Qwen3.5 hybrid / partial-RoPE / 8GB 上 **STOP 或 WAIT**  
- 已落地的是 **策略级** 迁移（fp8 role-select 等），不是「同一 kernel 同增益」

**论文可用论点：** frozen STOP/recipes **减少无效探索**；transfer success ≠ copy-paste speedup。负结果是 H2 的合法臂，不是失败叙事。

---

## 2. 映射到论文主张（Contribution 4 / H2）

论文冻结表述（摘要）：  
> *…a frozen-source transfer experiment tests whether verified recipes reduce time-to-first-win on an unseen model×hardware cell without weakening the target gate.*

本战役可支撑的 **可写句子**（建议直接或轻度改写进 §7）：

1. **新 cell 定义清晰：** 从 dense Qwen3-4B@B200 到 **hybrid Qwen3.5-2B@RTX5070 8GB**，acceptance 仍为 teacher-forced gate（≥98%）+ negctrl，oracle 机械保护不变 → 「不削弱 target gate」。
2. **经验以 recipe / STOP 形式冻结并被引用：** C11/C12 RESULT 的 MEMORY 步显式 cite `recipes/INDEX.md` 与 named residuals；C12 kickoff 点名 MLX/Orin/C8/C11 priors。
3. **正迁移（adapted WIN）：** C8 `empty_cache` 机制在 5070 上 **部分失效** → 账本命名 frag-tail → C11 CPU-stage defrag **gate-pass WIN**（部署足迹瓶颈类）。
4. **机制迁移 + 度量否证：** one-copy / no-rematerialize 先验落地为 C12 ENABLE（−1.1GB，gen+11%），同时 **PP flat** 否证「足迹⇒prefill SLA」——展示 *transfer of hypothesis, not of headline number*。
5. **负迁移边界：** B200 DeepGEMM 等 **硬件不可达** 被 inventory 钉死，避免伪加速；prefill Board B 仍受 **fp8 stage-1 razor** 绑定（full one-copy 124/128），说明迁移上限由精度契约决定。
6. **复合记忆的价值：** crater 修复（C11）与 residency 否证（C12）连续两轮，把「下一步该打什么」从猜测变成 **已测量的 reopen trigger**（razor unlock / sm_120 block-scaled / 更大 VRAM）——即 evolution memory 的可操作产出。

**不要写入论文主结论的句子：**

- 「C11 取得 9.65× 加速」而不说明是 **crater→healthy**。  
- 「迁移优化使 omoe prefill 追平 / 超过 SGLang fp8」。  
- 「one-copy 关闭了 Board B PP gap」。  
- 「decode 1.03× 来自本次迁移出的新 lever」。

---

## 3. 建议的论文图表素材（可直接制图）

### Figure A — Transfer of deploy-footprint mechanism（C8→C11）

```
C8 recipe: empty_cache after fp8 weight-prep
    → reserved ↓，暖稳态 ~10.5k t/s（CONDITIONAL）
On 5070 tip: empty_cache leaves ~1.6GB frag tail (persistent e4m3 interleaved)
    → PP crater 366–1166 t/s
C11 refinement: GPU-quant + CPU-stage + empty_cache + repack
    → reserved 8502→4978 MiB; PP 1166→11253 (same-session); gate 127/128
```

### Figure B — Mechanism holds, metric class flips（C12）

| | reserved MiB | PP@4k | gen@4k | gate |
|---|---:|---:|---:|---|
| C11 board (onecopy OFF) | 5464 | 11397 | 87.3 | — |
| onecopy gate_up ON | **4360** | ~flat | **97.3** | 126/128 |
| SGL fp8-native (ref) | ~3160 | ~15697 (Board B) | — | — |

Caption 要点：足迹先验成立；**PP 否证 VRAM-bound**；Board B 剩余为 compute/razor，非 residency。

### Table C — What transferred vs what stopped

| Prior / source | Target action | Outcome | Metric that moved |
|---|---|---|---|
| C8 empty_cache crater recipe | C11 CPU-stage defrag | **WIN** | PP recover, frag↓, gate hold |
| MLX free-redundant / Orin no-rematerialize bf16 | C12 one-copy decode reuse | **ENABLE** | residency↓, gen↑; **PP flat** |
| B200 DeepGEMM / block-scaled | inventory + STOP | **STOP** | cycles avoided |
| flashinfer-cudnn-tail（decode） | C10r3 Board A | **regress −8.7%** | lever falsified |
| Tip evolution + lm_head fp8 path | C10r3 Board B | ~**1.03×** SGL | parity；非新 lever |

---

## 4. 关键证据路径（审稿可追溯）

| 声明 | 路径 |
|---|---|
| C11 WIN + 诚实 +7% 脚注 | `runs/prefill-fp8-footprint-close-sgl/RESULT.md` |
| C11 recipe | `recipes/prefill-fp8-board-8gb-weightprep-cpu-stage-defrag.md` |
| C12 ENABLE + PP falsify | `runs/prefill-fp8-onecopy-close-sgl/RESULT.md` |
| C12 recipe | `recipes/prefill-fp8-onecopy-decode-reuse-drop-bf16.md` |
| Decode board / lever fail | `runs/sglang-decode-residual-close-r3/RESULT.md` |
| PP direction park + reopen | `campaigns/qwen35-2b-rtx5070-beat-sglang/PLAN.md`（2026-07-26 C12 park） |
| Transfer priors 明示 | `campaigns/qwen35-2b-rtx5070-beat-sglang/MANAGER-KICKOFF.md` |
| B200→5070 矩阵 / STOP | `docs/B200-TO-5070-TRANSFER.md` |
| Tip land commits（rebase 后） | `7f6b76f` C11 archive … `a49339a` C12 land … `b47b1be` park docs（以 `git log` 为准） |

---

## 5. 若审稿追问「算不算 transfer experiment？」

**算，但属于 *mechanism-level / memory-guided transfer*，不是完整预注册的 cold-vs-recipes A/B 成本实验。**

- **已具备：** 冻结 recipe/STOP → 新 cell 引用 → 门控验证 → 正/负结果入账本 → 产出新 recipe。  
- **尚未具备（若 H2 要硬指标）：** 预注册的 cold-start vs recipes-on 的 **time-to-first-verified-win** 对照、相同 GPU 日历时间、固定 worker 预算。  

写论文时建议：  
- 主文用本文件 §1–3 作 **qualitative + measured case study**；  
- 若需要严格 H2 数字，另开一节或 appendix说明本战役是 *supporting case*，完整 cost ablation 仍待 / 另 cell 补齐。

---

## 6. Owner 可用摘要（中文）

1. **有收益：** C11 把 fp8 板从 VRAM crater 拉回健康吞吐（同会话最高可报 9.65×，公正对比健康板约 +7%），并固化为 WIN recipe；C12 降 1.1GB 足迹、decode +11%，但 **prefill 对 SGL 仍 ~0.72×**。  
2. **能撑论文：** 支撑的是「经验账本 / recipe 可迁移、可否证、且不削弱 gate」，不是「迁移必加速」。  
3. **写法红线：** 勿把 C11 写成绝对 9.65×；勿把 C12/足迹写成追上 SGL prefill；decode 1.03× 勿归因于本次新 lever。  
4. **最强故事线：** C8→C11（机制 refinement 得 WIN）+ C12（跨 stack 先验落地但 PP 否证）+ B200 STOP（负迁移边界）= 完整 transfer 叙事。
