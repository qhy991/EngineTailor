# TASK: B=1 norm→group-128 quant fold + re-score `gate_up` DeepGEMM — Qwen3-4B / B200

> Owner reopen of **cell 2** (2026-07-22). Exact **B29 reopen condition**:
> fold gate_up (and optionally qkv) group-128 act-quant into producer
> `fused_add_rmsnorm`, then re-measure `down` vs `down,gate_up@18:36`.
> Kernel-Harness lesson: contiguous SwiGLU+group-128 **direct-write** (~2× geo)
> is the transferable win — not MoE pack surface speedups.

## 1. Target (fixed — do not change)

- Model: Qwen/Qwen3-4B (`$ANE_MODEL_DIR`)
- Hardware: **1× B200, pin `CUDA_VISIBLE_DEVICES=2`**, exclusive under
  `flock /tmp/ane-b200-gpu-2.lock`. Verify idle before every wall A/B.
- Env: `conda activate sglang`,
  `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`,
  `TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp`.
- Workload: **B=1** graph PP@4k/8k, `ANE_PREFILL_GEMM=fp8`. Cell 2 OPEN.
- Success metric: B=1 fp8 **PP@8k ms** (median-of-5 interleaved A/B);
  PP@4k + TG reported.
- Tip denominator: **23.67 / 52.95** ms (`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`).
- Headroom: explore-8 `fusion-memory-traffic` Seam 2 — **~1–3 ms** if fold
  exposes B29's micro `gate_up` DG 0.758×; fold-alone (Seam 3 rowwise) ~0.7–1.0 ms.
- Budget: ≤1 GPU-evening, ≤5 candidates, ≤2 full gates. Miss → STOP; do not
  re-run raw B29 without fold.
- Out of scope: decode; FA4; graph topology; DeepGEMM `_C.so` rebuild;
  MoE NVFP4 runners; hand-rolled Triton GEMM.

### Acceptance (WIN) — all required

**Primary (preferred):** with fold ON,
`ANE_B1_FP8_DG_ROLES=down,gate_up@18:36` (or best green band from B29)
clears **PP@8k ≤ tip − 1.0 ms** vs tip `down`-only, AND full GATE PASS
(fp8 + bf16 kill-switch).

**Alternate WIN (fold alone):** fold on tip `down`-only path clears
**PP@8k ≤ tip − 0.8 ms** at GATE PASS — still merge-eligible as traffic win;
then document gate_up DG re-score as STOP or PARTIAL.

STOP if after a correct fold, paired gain &lt;0.5 ms @8k (B29 lesson repeats)
AND fold-alone &lt;0.5 ms. Record reopen evidence (e.g. packed-UE8M0 emit,
SmoothQuant weights).

## 2. Why this is a precondition-FLIP (not B29 re-run)

- B29 STOP: accuracy unlockable (`down,gate_up@18:36` GATE PASS) but e2e
  **+0.000 ms @8k** — `gate_up`-DG *adds* group-128 quant (net 0.881×) while
  `down`-DG *fuses* swiglu+quant.
- B27 MERGED on **batched**: `fused_add_rmsnorm` + group-128 UE8M0 quant
  (`ANE_BP_FUSED_NORM_QUANT`). B=1 never got the same fold for gate_up input.
- Kernel-Harness `routed_swiglu_prefill` ~2.0× geo = eliminate quant helper
  alloc/`copy_` (direct `out_fp8`) — apply the *pattern*, not MoE layout.
- Blind fused silu+quant failed numerics in KH; prefer **norm→quant fold**
  and existing graph-capturable SGL group-quant contracts.

## 3. Phase plan (cheap → dear)

### Phase 1 — fold (must land or STOP before Phase 2 latency claims)

1. Locate B27 surface (`omoe` fused norm+group quant / vendored `.cuh`).
2. Port into B=1 `forward_prefill` for **post-attn → gate_up input** (primary);
   optionally **input → qkv** when DG roles need it.
3. Env kill switch e.g. `ANE_B1_FUSED_NORM_QUANT=1` (default off until WIN).
4. Microbench: two-kernel (norm + `sglang_per_token_group_quant_fp8`) vs fused
   @ M=4096/8192; confirm graph-capturable (no host sync).
5. Stage-1 / smoke; one full gate on fold+`down` before claiming e2e.

### Phase 2 — re-score gate_up DG (only after Phase 1 green)

1. Interleaved A/B: tip `down` vs `down,gate_up@18:36` **with fold ON**.
2. If green band still flat (&lt;0.5 ms): try `@15:36` / `@all` only if stage-1
   holds; do not thrash accuracy-only masks.
3. Optional bolt-on (below bar alone): direct packed-UE8M0 emit (~0.11 ms) if
   already editing the epilogue.

Hard STOP list: raw B29 without fold; CUTLASS ordinary-fp8 as "finer" path
(known gate loser); `_C.so` host rebuild; swapping FI norm semantics under fp8
(`docs/fp8-sgl-flashinfer-numerics.md`).

## 4. Ground rules

- REUSE B27 / existing `*_w_dg` / SGL group-quant contracts.
- Smoke after every edit; gate is sole accept authority.
- Keep variants with VERDICT; default stays `down` until WIN.
- GPU pin **2**; do not steal GPU 0 (sibling qknorm-fuse task).

## 5. Report + Finish

Write `runs/qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg/RESULT.md`: Phase 1/2
numbers, gate manifests, Kernel-Harness recipes consulted
(`direct-output-two-stage-fallback`, B27/B29 RESULT). Commit on `task/<slug>`,
print `TASK-DONE qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg`.

Evidence anchors:
- `runs/qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock/RESULT.md`
- `runs/qwen3-4b-b200-fp8-quant-fuse/RESULT.md` (B27)
- `runs/explore-8/fusion-memory-traffic/REPORT.md` §7 Task B
- KH `testbench/knowledge/entries/glm52--routed_swiglu_prefill--b200-*.json`
