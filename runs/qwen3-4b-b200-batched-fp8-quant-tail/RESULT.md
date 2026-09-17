# RESULT — fp8 batched quant-tail / packed-UE8M0 fusion (qwen3-4b / B200)

**Slug:** qwen3-4b-b200-batched-fp8-quant-tail (backlog B35, campaign cell 3)
**Verdict:** **STOP — updated ceiling.** No OPEN class in the fp8 quant tail has
≥5% recoverable headroom via an in-budget, gate-safe lever. Both TASK hypotheses
are refuted by measurement (H1) or already-done / vendor-blocked (H2). **0
candidates coded** — measurement refuted them before any edit, per the TASK rule
"only implement if recoverable class ≥5% of wall." Tip fp8 path is unchanged;
no regression, kill-switch N/A.

## 1. Required first measurement (TASK Step 2) — FRESH tip fp8 profile

**Baseline, same-session tip, fp8** (`ANE_PREFILL_GEMM=fp8
scratch/bench_batched_prefill.py --batch 16,64 --prefill-len 128,512 --repeats 9
--warmup 2`, idle B200):

| cell | wall ms |
|---|---:|
| B16×128 | 9.903 |
| **B16×512** | **33.918** |
| **B64×128** | **34.331** |
| B64×512 | 135.778 |

**Per-kernel CUDA self-time** (`scratch/prof_quant_tail.py`, torch.profiler over
30 graph-replays; self-time ≈ wall so shares ≈ wall shares). The batched-prefill
path is CUDA-graph captured (`BatchedGraphDecoder._prefill_batched` → `graph.replay()`),
so every kernel below — including the packer — runs **inside the graph**.

| class | B16×512 us | share | B64×128 us | share |
|---|---:|---:|---:|---:|
| GEMM (DeepGEMM sm100 fp8) | 21377 | **63.4%** | 20923 | **59.8%** |
| attn (cuDNN flash SDPA) | 5069 | 15.0% | 6828 | 19.5% |
| **quant (standalone)** | **3734** | **11.1%** | **3680** | **10.5%** |
| fused_add_rmsnorm_group_quant (B27 fold) | 2071 | 6.1% | 2040 | 5.8% |
| rope (fused_rope_store) | 1303 | 3.9% | 1287 | 3.7% |
| **packer** `transpose_and_pack_fp32_into_ue8m0` | **197** | **0.58%** | **191** | **0.55%** |
| kv/copy, elementwise, other | ~180 | 0.6% | ~210 | 0.6% |
| TOTAL self | 33742 | 100% | 34969 | 100% |

The **quant(standalone) 11.1%** splits into two kernels:
- **2831 us** = `dg_swiglu_quant_act` — the down-proj prelude that **already fuses**
  `silu(gate)*up` + group-128 UE8M0 quant into **one** SGL pass
  (`_dg_quantize_act(gate_up, fuse_silu_and_mul=True)`), reading the bf16 gate_up
  the DeepGEMM GEMM wrote.
- **900 us** (≈2.5%) = o_proj-input quant (`dg_linear` on attention output) +
  layer-0 qkv-input (no residual → unfolded). Neither has a norm producer.

> Note: the frontier `fp8_quant_tail_summary.json` "quant 91.5% of wall" is a
> **miscalibrated** substring classifier (its `prof_sum` 76 ms ≫ 33 ms wall,
> `gemm` only 2.1 ms). The trustworthy per-kernel profile above (GEMM 60–63%,
> quant 10–11%) supersedes it and matches B27's Kineto.

**fp8 gate on tip (baseline health):** `ANE_PREFILL_GEMM=fp8 python -m omoe.gate 128`
→ **GATE PASS**, stage-1 126/128 = 98.4%, stage-4 batched-prefill-B16-T128
**503/512 = 98.2%** (one flip from the 98.0% floor — razor-edge), all 8 stages green.

## 2. Recipes consulted

- `norm-quant-fold-blockscale-fp8` (CONDITIONAL) — **held**: its fold is merged on
  tip (B27) and is the 6.1% `fused_add_rmsnorm_group_quant` above; its scale-layout
  gotcha (raw fp32 UE8M0 + `get_mn_major_tma_aligned_packed_ue8m0_tensor` under
  graph = 1.6 µs/call) is exactly the 0.58% packer this task targeted.
- `header-jit-source-fusion` (WIN method), `gemm-swiglu-epilogue-fusion` (WIN,
  bf16) — the bf16 swiglu-epilogue GEMM is a **custom CUTLASS** kernel
  (`dg_swiglu.gate_up_swiglu`), not DeepGEMM; no fp8 analog exists.
- `fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI) — reinforces the 98.2%
  stage-4 razor edge: any fp8-numerics-touching fusion is one ULP from a gate flip.

## 3. Hypothesis verdicts (TASK preferred hypotheses)

**H1 — producer emits DeepGEMM-ready packed UE8M0 scale (kill standalone pack):
REFUTED by measurement.** The packer `transpose_and_pack_fp32_into_ue8m0` is
**197 us (0.58%) on B16×512 and 191 us (0.55%) on B64×128** — it runs inside the
prefill CUDA graph at ~1.6 µs/call × 71 folds. Fully eliminating it (emit the
packed int32 TMA-aligned column-major UE8M0 layout from the fold kernel) has a
hard ceiling of **<0.6%**, an order of magnitude under the 5% bar. It would also
require hand-packing that layout in-kernel — which the recipe flags as
"fiddly, correctness risk" — against a **98.2% razor-edge** gate, for a change
that cannot meet the bar. B27's "~0.79 ms reopen" figure was **fold + pack vs the
pre-fold tip**; the fold is now merged, so only the ~0.19 ms packer remains.

**H2 — SwiGLU→down / norm→QKV end-to-end fuse (only if ≥5% after H1): ALREADY
DONE / vendor-blocked.**
- norm→QKV and norm→gate_up: **already folded** (B27 `fused_add_rmsnorm_group_quant`,
  merged default-ON; the 6.1% line above).
- SwiGLU·mul + quant: **already fused** into one kernel (`dg_swiglu_quant_act`).
- The only residual ≥5%-class gain is eliminating the **bf16 gate_up GEMM→act
  round-trip** (GEMM writes 319 MB bf16 gate_up, then `dg_swiglu_quant_act`
  re-reads it — ~2.8 ms / 8.4% of B16×512). That requires fusing silu·mul+quant
  into the **DeepGEMM gate_up epilogue**. DeepGEMM does **not** expose this for
  dense shapes: `fp8_gemm_nt(a,b,d,c,recipe,…)` has no epilogue/activation hook
  (profiled kernel = `EpilogueIdentity`), and the **only** swiglu-fused DeepGEMM
  path is the MoE megablocks kernel (`deep_gemm.mega.fp8_fp4_mega_moe`), which
  needs experts / `topk_idx` / symmetric-memory buffers / a `ProcessGroup` —
  inapplicable to dense Qwen3-4B without a from-scratch SM100 epilogue. That is a
  multi-session vendor-kernel effort and falls under the TASK-STOP'd "generic GEMM
  re-tune" scope, not a ≤6 h / ≤4-candidate quant-tail worker.

## 4. Judge (TASK Step 5)

**STOP.** Attackable OPEN headroom in budget:
packer 0.58% + o_proj/layer0 quant 2.5% (unfoldable) → **< 1% actually recoverable**;
the 5% bar is unreachable within the quant-tail scope. GEMM (60–63%), attn
(15–20%), norm-fold (optimal), and rope (3.7–3.9%) are all STOP'd or already
minimal. The tail is **fusion-complete at the activation level** post-B27.

**Success criteria:** (1) ≥5% wall — **NOT MET** (max in-budget ≈0.6%).
(2) fp8 gate PASS + tip_agree — baseline confirmed PASS (no code change).
(3) kill-switch — N/A (no new path). (4) bf16 no-regress — N/A (no change).
→ **Miss within budget → STOP** (TASK §3), 0 candidates spent.

**Updated ceiling / reopen criteria.** The fp8 batched quant tail is at its
fusion floor with the current vendor surface. **Reopen ONLY when:**
- (a) DeepGEMM ships a **dense** `fp8_gemm_nt` swiglu/gated activation epilogue
  emitting fp8 + UE8M0 directly (turns the ~8% gate_up round-trip into a reuse
  win), **or**
- (b) a vendored SM100 `gate_up-GEMM + swiglu + group-quant` epilogue kernel is
  scoped as its **own multi-session kernel task** (not a quant-tail worker).

**Do NOT reopen:** packer hand-packing (0.58% ceiling, razor-edge risk);
o_proj-input fold (no norm producer, cuDNN producer is a black box); FA4 / cuDNN
SDPA replace / down-add-norm / attn→O / ordinary TGV / generic DeepGEMM
tile/2-SM/PDL re-tunes (all prior STOP).

## 5. Files / evidence

- `scratch/prof_quant_tail.py` — per-kernel CUDA self-time profiler for the fp8
  batched-prefill graph path (new; kept as evidence).
- `runs/qwen3-4b-b200-batched-fp8-quant-tail/profile_summary.json` — the numbers above.
- No `omoe/` source changed. Reference oracle, gate, and harness untouched.

## Cost

Wall ≈ 45 min spawn→done; candidates coded 0 (both hypotheses refuted at the
measurement gate); GPU runs: 1 baseline bench + 2 profiles (B16×512, B64×128) +
1 fp8 gate. Budget: well under ≤6 h / ≤4 candidates.
