# Recipe-transfer case: cross-model experience → π₀.₅ / Jetson Orin L-W8A8

**Status:** evidence frozen for paper use as of 2026-07-26 (Rungs A–B terminal; Rung C pending).  
**Campaign:** `pi05-omoe-orin` · cell 13 · cold tip ~200 ladder.  
**Primary archives:** `runs/pi05-omoe-orin-l-w8a8/`, `runs/pi05-omoe-orin-l-w8a8-g128/`, worker RESULT for `l-w8a8-hotlayer` (HANDOFF).  
**Related recipes:** `recipes/l-stage-w8a8-int8tc-smoothquant-sm87.md`, `prefill-fp8-role-layer-mask-razor-recovery.md`, `decode-body-fp8-layer-mask.md`, `norm-quant-fold-blockscale-fp8.md`, `a-stage-weight-int8-w8a16-reload-regime-sm87.md`.

---

## 中文摘要（给作者）

**有性能收益，而且适合写成「可迁移的是机制/recipe，不是验收本身」的案例。**

| 实验 | 判决 | 性能 | 对论文论点 |
|------|------|------|------------|
| **#8 L W8A8 SmoothQuant**（迁 Qwen/B200 的 W8A8+SQ+role/layer mask） | **ENABLE**（default-OFF） | **305.1→260.8 ms（−44.4 / −14.5%）**，relerr 1.37e-2 ≤ owner 2e-2 | **正迁移成功**：机制可跨模型/硬件复用，但必须在新 gate 下重验 |
| **#9 g128 细粒度权重**（迁 B200 group-128 / norm-quant-fold 直觉） | **STOP** | 快集加速被抹掉；唯一过 stock 8e-3 的配置反而 **+6.7 ms 更慢** | **条件失败（DID_NOT_HOLD）**：细 scale 不自动带来可上 tip 的 WIN |
| **#10 hot-layer bisect**（迁 Qwen hot-layer razor recovery） | **STOP**（对 stock 8e-3） | 仍净正：**skip2@α0.6 → −42.1 ms（−13.8%）@ 1.17e-2**；relerr 地板 ~1.0e-2，进不了 (≤8e-3 ∧ ≥20ms) | **条件失败 + 副产品**：mask 战术有效改善 fidelity，但不足以穿越硬 gate；并暴露 **非加性 razor** |

**怎么写进论文：** 不要只报 WIN。这对 RQ「cross-target migration」最有力的是——同一套 recipe 库在 Orin/VLA 上同时产生 **HELD（大加速 ENABLE）** 与 **DID_NOT_HOLD（g128 / hot-layer 冲 8e-3）**，证明 acceptance 不随 recipe 搬运，而机制假设可缩短搜索。

**注意：** tip **默认路径**仍 ~304 ms（L quant default-OFF，保证 stock gate 3.906e-3）。论文若报 −44 ms，必须标明 **opt-in / env-gated**，与 fair remasure tip（313.27 vs PhyAI 333.88）区分开。

---

## 1. Does this transfer experiment show a performance benefit?

**Yes — on the shipped opt-in path (#8), and refined under Rung B.**

| Config | e2e (same-session candidate) | Δ vs tip ~305 ms | composed action relerr | vs stock gate 8e-3 | vs owner bar 2e-2 |
|---|---|---|---|---|---|
| Tip (L quant OFF) | 304–305 ms | 0 | 3.906e-3 | PASS | PASS |
| **#8 ENABLE opt-in** `gate,up,down` + `skip2` α=0.5 | **260.8 ms** | **−44.4 (−14.5%)** | 1.37e-2 | FAIL | PASS |
| Rung B best full-speed `skip2` α=0.6 | 262.7 ms | **−42.1 (−13.8%)** | **1.17e-2** | FAIL | PASS |
| Rung B 7-layer quant subset | 284.0 ms | −20.8 (−6.8%) | 1.03e-2 | FAIL | PASS |
| #9 g128 on fast set | ~304 ms | ~0 | 2.05e-2 | FAIL | FAIL |
| #9 gate,up g128 α0.7 (only ≤8e-3) | tip+6.7 ms | slower | 7.81e-3 | PASS | PASS |

**Interpretation for the paper**

1. **Transfer produced a large, gate-disciplined latency win** (−14.5% e2e) when source *mechanisms* matched the target bottleneck (sm_87 bf16 compute ceiling on L GEMMs → need W8A8 INT8-TC; activation outliers → SmoothQuant; composed razor → selective role/layer mask).
2. **Further migration of “finer scale / hotter mask” recipes did not convert that ENABLE into a default-ON WIN** under the *un-loosened* stock gate. That is not a null result: it is the paper’s **conditional recipe** claim measured end-to-end.
3. Tip defaults stay gate-green; the win is **opt-in substrate**, consistent with Omoe’s one-way acceptance plane (default path must remain independently verifiable).

---

## 2. Thesis mapping (what claim each arm supports)

Paper framing (from `paper/dai2026/main.tex`): *cross-target migration adapts a source mechanism or runnable variant and rebuilds evidence under a fresh oracle/gate; it does not transfer acceptance.*

| Claim | How this Orin L-W8A8 case supports it | Evidence tag |
|---|---|---|
| **C1. Mechanisms transfer; binaries/acceptance do not** | SmoothQuant + fused act-quant + INT8-TC W8A8 + composed role/layer mask were re-implemented clean-room on π₀.₅/Orin and re-gated with `omoe.models.pi05.gate` | #8 ENABLE; recipe `l-stage-w8a8-int8tc-smoothquant-sm87` |
| **C2. Recipes are conditional (HELD / DID_NOT_HOLD)** | Same recipe IDs yield HELD on #8 for razor-recovery *to the 2e-2 owner bar*, then DID_NOT_HOLD when asked to recover *to stock 8e-3* via g128 or hot-layer bisect | `recipe_outcomes` in #8 / #9 / #10 RESULT YAML |
| **C3. Bottleneck class selects the lever** | A-stage was HBM-reload → weight-only W8A16 (#7, −11.4 ms, relerr unchanged). L-stage is compute-bound → weight-only STOP; W8A8 required | #6 nsys, #7, #8 §0–§1 |
| **C4. Composed razor is non-monotonic / non-additive** | Stacking “good” masks worsens relerr; skip2 is a local minimum; error cancellation under STAGES=LA fusion | #8 mask table; #10 greedy overshoot 1.17→1.95e-2 when combining layers 4+11 |
| **C5. Negative transfer is publishable evidence** | B200-style g128 / Qwen hot-layer recovery *shortened search* (clear STOP in one task each) instead of open-ended thrashing | #9 STOP, #10 STOP with measured frontier floor ~1.0e-2 |
| **C6. Opt-in ENABLE is a first-class outcome** | Large win that cannot move tip defaults without regressing the stock gate still lands as durable env-gated substrate | #8 merged `strategic_merge`, default-OFF |

---

## 3. Source → target transfer table (what was tried)

| Rung | Source experience (model / recipe) | Target adaptation (Orin / π₀.₅) | Predicted benefit | Measured outcome | Recipe verdict |
|---|---|---|---|---|---|
| **#8 base** | Qwen/B200: fused act-quant; SmoothQuant-style outlier migration; role mask; “W8A8 when compute-bound” | Triton INT8-TC `tl.dot` W8A8 (no `torch._int_mm` on Orin); SQ α=0.5 folded into norm; roles `gate,up,down`; layers `skip2` | Cut L GEMM compute (54% GPU-busy) | **−44.4 ms / −14.5%** @ 1.37e-2 | **HELD** (to 2e-2 bar) |
| **A #9** | B200 `norm-quant-fold-blockscale-fp8` / DeepGEMM **group-128** intuition: finer weight scales → lower error | `ANE_PI05_QUANT_L_GROUP=128` per-(out,K-group) int8 + one-dot-per-group Triton kernel | Pull composed relerr ≤8e-3, keep −44 ms → default-ON | Fast set: relerr **worse** 2.05e-2, speed ≈0; only ≤8e-3 config **+6.7 ms slower** | **DID_NOT_HOLD** |
| **B #10** | Qwen `prefill-fp8-role-layer-mask-razor-recovery` / `decode-body-fp8-layer-mask`: mask 1 hot layer → gate PASS keeping most of win | Hot-layer grammar `~i,j` / bands; bisect under **compile-ON** authority | Cross under 8e-3 while ≥20 ms | Best full-speed **−42.1 ms @ 1.17e-2**; floor ~1.0e-2; **never** (≤8e-3 ∧ ≥20 ms) | **DID_NOT_HOLD** (for stock 8e-3) |
| *(same campaign)* | A-stage weight-only when reload-bound | #7 W8A16 on A GEMMs | Byte-cut without act quant | −11.4 ms, relerr unchanged 3.906e-3 | **HELD** (contrast to L) |

**Hard exclusions (anti-transfer, already known):** FP8 on sm_87 (no FP8 TC); L weight-only W8A16 (compute-bound → ~1.01×); torch multi-kernel act-quant (#8: erases GEMM win).

---

## 4. Numbers suitable for a paper table / figure panel

### 4.1 Positive transfer (opt-in L INT8-TC)

| Metric | Tip (L OFF) | #8 opt-in | Δ |
|---|---|---|---|
| e2e_candidate_ms (paired) | 305.1 | 260.8 | −44.4 (−14.5%) |
| action relerr vs frozen oracle | 3.906e-3 | 1.37e-2 | within owner 2e-2 |
| stock `gate_pi05` @ 8e-3 (quant ON) | — | FAIL | → default-OFF |
| stock gate (quant OFF / tip default) | PASS | PASS | tip unchanged |

**Microbench (M=968, gemm-only, supports mechanism):** gate 1.34× / up 1.29× / down 3.78× vs bf16; naive W8A8 act error ~9e-2 → SQ recovers per-GEMM ≤1.6e-2.

### 4.2 Conditional failures (search-cost evidence)

| Rescue | Best ≤8e-3? | Best ≥20 ms? | Intersection | Search outcome |
|---|---|---|---|---|
| g128 (#9) | yes (gate,up only) | no (+6.7 ms) | empty | STOP |
| hot-layer (#10) | no (floor ~1.0e-2) | yes (−42 ms @ 1.17e-2) | empty | STOP |

### 4.3 Non-additive razor (supports “must re-gate composed boards”)

From #10 greedy (compile-ON, α=0.5):

| kept bf16 beyond {0,1,16,17} | n_quant | relerr |
|---|---|---|
| +4 | 13 | 1.17e-2 |
| +11 | 13 | 1.17e-2 |
| +{4,11} | 12 | **1.95e-2** (worse than either alone) |
| +{2,3,4,6,8,9,11} | 7 | 1.03e-2 (best fidelity, only −20.8 ms) |

---

## 5. Suggested paper prose (draft English)

> On the π₀.₅ / Jetson Orin cold tip, profiles showed the Gemma-2B L-prefill GEMMs to be compute-bound at the sm_87 BF16 ceiling. We therefore migrated *mechanisms* previously validated on Qwen/B200 prefill quantization campaigns—INT8 tensor-core W8A8 matmul, SmoothQuant-style activation-outlier migration with a fused act-quant, and selective role/layer masking under a composed razor—rather than porting kernels or gate thresholds. Clean-room re-implementation yielded an env-gated ENABLE of −44.4 ms (−14.5% e2e) at action relative error 1.37×10⁻² (owner quant bar 2×10⁻²), while the tip default path remained byte-identical under the stock 8×10⁻³ gate.
>
> The same memory then proposed two standard rescues toward default-ON acceptance: per-group g=128 weight scales (B200 group-quant intuition) and Qwen-style hot-layer masking. Both rebuilt evidence under `omoe.models.pi05.gate` and **DID_NOT_HOLD** for the joint objective (≤8×10⁻³ ∧ ≥20 ms): g=128 erased the INT8-TC speedup on the shippable role set, and hot-layer bisect improved fidelity to 1.17×10⁻² at −42 ms but never entered the stock-gate WIN box (composed error floor ≈1.0×10⁻²), with explicitly non-additive mask interactions. This Orin cell therefore instantiates Omoe’s transfer claim: recipes prioritize hypotheses and can deliver large target-side wins, yet acceptance remains target-local and must be re-earned.

---

## 6. What *not* to claim

1. Do **not** claim tip default is 260 ms — L quant is **default-OFF**; fair PhyAI board uses the tip stack without this opt-in unless explicitly enabled.
2. Do **not** claim g128 / hot-layer “failed to transfer” as engineering incompetence — they are **measured DID_NOT_HOLD** under a harder objective than the ENABLE bar.
3. Do **not** equate teacher-forced LLM token gates with VLA action relerr — different acceptance authorities (paper already separates these).
4. Do **not** cite compile-OFF eager relerr rankings — #10 showed they are cancellation-dominated and disagree with compile-ON authority.

---

## 7. Artifact pointers

| Artifact | Path / id |
|---|---|
| #8 RESULT + evidence | `runs/pi05-omoe-orin-l-w8a8/` |
| #8 recipe | `recipes/l-stage-w8a8-int8tc-smoothquant-sm87.md` |
| #9 RESULT + archive | `runs/pi05-omoe-orin-l-w8a8-g128/` |
| #10 RESULT (worker) | `ane-pi05-omoe-orin-l-w8a8-hotlayer/RESULT.md` (archive on ingest) |
| Campaign scoreboard | `campaigns/pi05-omoe-orin/PLAN.md` (L W8A8 / ladder section) |
| Tip / fair PhyAI | `docs/TIP-SCOREBOARD-pi05-omoe-orin.md`, fair remasure 313.27 vs 333.88 |
| Prior cross-GPU transfer matrix | `docs/B200-TO-5070-TRANSFER.md` |

---

## 8. One-line takeaway

**Migrating quantization *mechanisms* from Qwen/B200 to π₀.₅/Orin delivered a −14.5% opt-in e2e win; migrating the usual *acceptance rescues* (g128, hot-layer) under Orin’s stock gate did not — exactly the HELD / DID_NOT_HOLD pattern the paper needs for verified recipe transfer.**
