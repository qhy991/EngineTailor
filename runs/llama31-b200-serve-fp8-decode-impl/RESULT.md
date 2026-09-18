---
slug: llama31-b200-serve-fp8-decode-impl
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2846.16
metric_after: 3052.24
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-body-fp8-layer-mask=NOT_APPLICABLE;norm-quant-fold-blockscale-fp8=HELD;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD
summary: DeepGEMM block-scaled fp8 gate/up+down decode GEMM lifts VibeSys c16 +7.24% pooled (both pairs >=5%) at faithful B=16 top-1 98.71%; default flipped ON, ANE_LLAMA_DECODE_GEMM_FP8=0 byte-identical rollback
---

# RESULT — llama31-b200-serve-fp8-decode-impl (LS15, cell 10, direction fp8-decode-impl)

Improve the env-gated Llama B=16 decode gate/up+down fp8 GEMM impl so its realized
same-session VibeSys c16 gain clears ≥5% (post-GIL-fix), faithfully at ≥98%.

## Decision protocol trace

**(1) MEMORY.** LS11 rowwise fp8 ENABLE (`runs/llama31-b200-serve-fp8-gate-probe-claude-r2`)
is faithful (99.10%, +28 tok) but realized only +1.55% c16 (whole-step GPU saving
0.0985 ms/step) — GIL-bound pre-fix. The r3 async-SSE WIN (`49ac814`) freed the GIL.
Recipes consulted: `decode-body-fp8-layer-mask`, `norm-quant-fold-blockscale-fp8`,
`fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI — check the 98% margin first,
esp. block-scale UE8M0). `blockscaled-fp8-scope-by-M`: DeepGEMM block-scaled fp8 is
faster at large M but UE8M0 flips short **B=1** stage-1 (96.9%); its own note and the
ANTI both say the amplifier is a **single-prefill-KV-feeds-all-steps** effect **absent
in batched decode** (each row's KV feeds only its own short decode; this change is
MLP-only). So block-scale is razor-*qualifiable* at B=16 — must measure the margin.

**(2) EVIDENCE.** Isolated CUDA-graph 2-GEMM A/B at the served decode shape (M=16),
`runs/.../evidence/probe_gemm_backends.py` (median of 11 round-blocked rounds ×100
replays):

| backend @ M=16 | µs/layer (gate_up+down) | ms/step (×32) | saving vs bf16 |
|---|---:|---:|---:|
| bf16 `linear` | 68.40 | 2.189 | — |
| rowwise `_scaled_mm` (LS11) | 61.70 | 1.974 | 0.214 ms/step |
| **DeepGEMM block-scaled fp8** | **57.49** | **1.840** | **0.349 ms/step** |

DeepGEMM reclaims **+0.135 ms/step MORE** than rowwise (+63% larger GEMM saving) at
decode M=16 — the rowwise `_scaled_mm` under-uses the fp8 weight-traffic saving at
small M (memory-bound, 176 MB fp8 weights ideal ≈22 µs, rowwise realizes ≈16%). The
fuse-boundary lever is ~0 at M=16: standalone quant is 4–6 µs/layer of compute that
*moves* into the producer, not eliminated (folding saves only the tiny activation
reread — the `norm-quant-fold` recipe's own small-M ~0-ms caveat). So the **M-effective
/ block-scale DeepGEMM kernel is the single lever with real headroom**; fuse-boundary
and rowwise are dominated.

**(3) HYPOTHESIS.** Replacing rowwise `_scaled_mm` with DeepGEMM `fp8_gemm_nt`
(group-128 UE8M0 act quant + 128×128 block-scaled weight) for the M=16 decode
gate/up+down GEMMs reclaims ≈0.35 ms/step of the ~2.11 ms bf16 MLP GEMM — ~3.5× the
rowwise whole-step saving — and, with the GIL freed, translates to ≥5% c16, provided
the UE8M0 block scale passes the B=16 98% razor with margin.

**(4) TRY.** One candidate: `_llama_decode_mlp_fp8_deepgemm` in `omoe/backends/fp8_gemm.py`,
selected by `ANE_LLAMA_DECODE_FP8_BACKEND=deepgemm` (default when DeepGEMM importable)
under the existing kill switch `ANE_LLAMA_DECODE_GEMM_FP8`. Weights block-scaled +
cached LAZILY (`_cached_dg_weight`) during the decode graph's eager warmup; bf16 SwiGLU
kept between the two GEMMs (OFF vs ON differ only by the two GEMM kernels). qkv / o_proj
/ lm_head / k / v stay bf16. Guard-safe: `forward_static_batched` body + backend only,
function-local import, no `Llama.__init__` edit. Smoke PASS after the edit.

## Guardrails (baseline, default OFF path unchanged)

- **Exclusivity:** leased physical GPU index 1, UUID `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`,
  `CUDA_VISIBLE_DEVICES=1`. Only compute app on the box is on device 0
  (`GPU-30b619de…`); device 1 held 0 MiB at idle throughout. loadavg during the
  session ranged ~26–37 (CPU-contended neighbors on **other** GPUs; my GPU exclusive).
- **Base = HEAD:** `49ac814` (async-SSE tip). conda `sglang`, Python 3.12.13.
- **`python -m omoe.smoke`:** PASS before and after every edit.
- **Guard self-check:** `orchestrate/guard.py task/llama31-b200-serve-fp8-decode-impl
  --worktree . --warnings-as-errors` → `guard: PASS — judges and oracle untouched by
  this branch.` (exit 0, no WARN/VIOLATION).

## Faithfulness razor (THE decision) — focused B=16 teacher-forced top-1, 160 steps × 16 rows = 2560

`runs/.../evidence/focused_deepgemm_ab_m2048.json` (bf16 prefill KV feeds both arms;
reference = fp8-OFF free-run; candidate = fp8-ON teacher-forced):

- bf16 self-check: **2560/2560 = 100.000%** (harness valid).
- **DeepGEMM fp8 vs bf16 top-1: 2527/2560 = 98.711%**, **margin +18 tokens** (98% floor
  allows 51 miss; actual 33). **FAITHFUL-AT-98% = True.** First mismatch step 0 row 11.
- vs LS11 rowwise 2537/2560 = 99.102% (+28) — DeepGEMM's UE8M0 block scale is coarser
  (lower margin) but comfortably clears the floor. The B=1 UE8M0 razor (ANTI recipe)
  did **not** transfer to batched B=16 — confirming the recipe's own boundary.

## Focused decode-GEMM A/B (CUDA-event GPU time under graph, round-blocked)

Whole decode-step OFF (bf16) vs ON (DeepGEMM fp8) — only the two MLP GEMMs differ:

| context | OFF ms/step | ON ms/step | saving ms/step | % | projected c16 (0.781·Δ/TPOT) |
|---|---:|---:|---:|---:|---:|
| max_len 2048 | 4.8891 | 4.5477 | **0.3414** | 6.98% | +5.36% |
| max_len 256 (served 256-bucket) | 4.2803 | 3.9412 | **0.3391** | 7.92% | +5.32% |

Saving is context-independent (it is the GEMM). **3.5× the LS11 rowwise whole-step
saving (0.0985 ms/step / 2.01% / +1.55% projected)** — DeepGEMM realizes ~the full
isolated 0.349 ms/step saving in the whole step, whereas rowwise realized only ~46%.

## Exact opposite-order c16 A/B

### Attempt v1 (contract 1-warmup) — RAMP-CONTAMINATED, invalid for acceptance

`runs/.../c16/c16_ab_summary.json`. Every arm reboots a fresh server; under loadavg ~35
the per-arm cold ramp needs ~3–4 runs to reach steady state, so 1 warmup + median-of-5
sampled mid-ramp. The **session-first OFF arm was ice-cold** (runs 1811→2854, median
2383) while later arms were warm (~2800–3050), breaking pair reproducibility:

- pair1 (OFF→ON): OFF 2382.7, ON 2945.5 → **+23.62%** (contaminated)
- pair2 (ON→OFF): OFF 2837.4, ON 3009.8 → **+6.08%**
- pooled: OFF 2775.5, ON 2990.7 → **+7.76%**; 0 failed; accuracy PASS all arms.

Pairs disagree >5% (pair1 cold-arm artifact) → invalid; re-run with steady-state warmup.

### Attempt v2 (prewarm + 3 warmups/arm → steady-state) — AUTHORITY

`runs/.../c16v2/c16_ab_summary.json`. A global GPU prewarm before arm 1 + 3
warmups/arm push every arm to steady state before its 5 measured runs (each arm
now reproduces to ~2% spread), removing the v1 cold-ramp artifact. All arms:
accuracy PASS, **0 failed requests**, GPU returned to 0 MiB idle between arms.

| arm | measured runs (tok/s) | median |
|---|---|---:|
| pair1 slot0 OFF | 2803, 2842, 2820, 2857, 2844 | 2842.17 |
| pair1 slot1 ON  | 3049, 3045, 3054, 3075, 3115 | 3053.51 |
| pair2 slot0 ON  | 2886, 3013, 3131, 3051, 3094 | 3050.98 |
| pair2 slot1 OFF | 2848, 2844, 2891, 2896, 2883 | 2883.21 |

| comparison | OFF | ON | **Δ c16** |
|---|---:|---:|---:|
| **pair1 (OFF→ON)** | 2842.17 | 3053.51 | **+7.44%** |
| **pair2 (ON→OFF)** | 2883.21 | 3050.98 | **+5.82%** |
| **pooled** | 2846.16 | 3052.24 | **+7.24%** |

Both pairs and pooled clear **≥5%**. Reproducibility: OFF arms agree to 1.44%,
ON arms to 0.08% (well within 5%). Latency corroboration: TPOT p50 drops OFF
~4.80 ms → ON ~4.45 ms (~0.34 ms/tok, = the measured decode-GEMM saving); TTFT
p50 unchanged ~80 ms (prefill stays bf16). **WIN BAR MET.** (v1's 1-warmup run
above, though each-pair-≥5%, is discarded for acceptance — the cold first-arm
artifact broke pair reproducibility; v2 is the authority.)

## Final guardrails (on the new fp8-default-ON tip)

- **`omoe.smoke`:** PASS (after the default flip).
- **Guard self-check:** `guard: PASS — judges and oracle untouched by this branch.`
  (`--warnings-as-errors`, exit 0).
- **`gate_llama 128` (default path):** **GATE PASS — top-1 127/128 = 99.2%**, B=4
  64/64 = 100%, prefix-KV reuse OK, "Paris" OK. Unchanged vs the bf16 tip because
  the gate drives `forward`/`forward_fast`/`forward_fast_batched`, never
  `forward_static_batched` (the only consumer of the decode-fp8 flag).
- **Negative control:** CONTROL PASS — convicts the broken kernel (B=1 89.1%,
  B=4 92.2%, both correctly REJECTED).
- **B=1 TG (`bench_llama --path fast`):** `forward_fast` reads **none** of
  `{ANE_LLAMA_DECODE_GEMM_FP8, llama_decode_mlp_fp8, …}` (verified by source
  introspection) → byte-identical to the tip by construction. Round-blocked
  paired candidate(ON)-vs-OFF-rollback A/B (`evidence/tg_paired.py`, shared-noise-
  cancelling): **TG@4096 ratio 0.9990, TG@8192 ratio 1.0027** (bar ≤1.01) —
  4.919/5.095 ms/tok, on-tip (LS11 tip 4.881/5.037). A raw single-arm
  `--require-noise` bench flagged NOISE-INVALID from a transient host spike
  (loadavg ~33 on this host-bound B=1 path, exactly as LS11 saw); the paired
  ratio is the authority and shows no regression.
- **Byte-identical OFF rollback:** `llama_decode_gemm_fp8_enabled()` returns
  False for `ANE_LLAMA_DECODE_GEMM_FP8` ∈ {0, off, false, no} → the unchanged
  bf16 `linear` else-branch in `forward_static_batched` (verified).

## Recipe outcomes

- **decode-body-fp8-layer-mask = NOT_APPLICABLE.** All-layer gate/up+down DeepGEMM fp8
  passed the B=16 razor (98.711%, +18) without needing a per-layer mask; the mask lever
  (recover a *failing* all-layer body fp8) did not apply. The recipe's non-monotonic
  "re-gate every composition" caution was honored (fresh B=16 razor + gate_llama).
- **norm-quant-fold-blockscale-fp8 = HELD.** The recipe's small-M caveat ("at B=1 the
  fold exposes ~0 ms even at a 72-fold ceiling") held at decode M=16: standalone quant
  is 4.15 µs/layer of compute that *moves* into the producer, not eliminated (folding
  saves only the tiny activation reread ≈0 at M=16). Correctly did **not** pursue the
  fold — the GEMM-kernel lever dominated it.
- **fp8-b1-stage1-razor-rejects-faithful-fusion = HELD.** Checked the B=16 margin FIRST
  per the ANTI; the block-scale UE8M0 razor did **not** block the batched path (98.711%,
  +18), confirming the recipe's explicit boundary: it does not transfer to the batched
  fp8 stages (the single-KV-feeds-all-steps amplifier is absent at B=16).

## Files / env / cost

- Worker-owned source: `omoe/backends/fp8_gemm.py` (new `_llama_decode_mlp_fp8_deepgemm`,
  `_cached_dg_weight`, `_llama_decode_fp8_backend`, dispatch in `llama_decode_mlp_fp8`).
  `omoe/model_llama.py` call site UNCHANGED.
- Kill switch `ANE_LLAMA_DECODE_GEMM_FP8` (+ backend `ANE_LLAMA_DECODE_FP8_BACKEND`).
- Vendor: DeepGEMM `fp8_gemm_nt` + `sglang_per_token_group_quant_fp8` (pinned conda env;
  no install). Evidence + harnesses under `runs/llama31-b200-serve-fp8-decode-impl/`
  (untracked). Reused LS11 `focused_fp8_ab.py`.

## (5) JUDGE — VERDICT: WIN

The improved DeepGEMM block-scaled fp8 gate/up+down decode-GEMM impl clears the
bar on the default served path: **+7.24% pooled c16** (pair1 +7.44%, pair2
+5.82%, both ≥5%, 0 failed, accuracy PASS), **faithful-at-98%** (B=16 top-1
98.71%, +18-tok margin; `gate_llama 128` PASS 127/128; negative control
convicts), **no bf16-tip regression** (B=1 TG ratio ≤1.003; gate/TG/TTFT
unchanged; guard + smoke green). Per the WIN contract the default flips **ON**
(`ANE_LLAMA_DECODE_GEMM_FP8` now default-ON = DeepGEMM fp8) with a byte-identical
bf16 rollback (`ANE_LLAMA_DECODE_GEMM_FP8=0`). This converts the LS11 rowwise
substrate's stranded fp8 GPU saving (+1.55% pre-GIL) into a realized c16 WIN
post-GIL by (a) freeing the GIL (r3 async-SSE) and (b) swapping the M=16-weak
rowwise `_scaled_mm` for the TMA/UE8M0 DeepGEMM kernel that reclaims ~3.5× the
whole-step saving. What would reopen further work: an even better M=16 fp8 kernel
(DeepGEMM still realizes only ~32% of the halved-weight-traffic ideal at M=16) —
out of this task's one-candidate scope.

**Cost:** one worker session, ~2.5 h wall. 1 improved candidate (DeepGEMM
block-scale). Evidence: M=16 backend probe, B=16 razor (×2 contexts), whole-step
A/B (×2 contexts), c16 A/B (v1 1-warmup invalid + v2 prewarm/3-warmup authority,
40 measured client runs), gate ×2 + control ×1, paired B=1 TG A/B, guard/smoke.

TASK-DONE llama31-b200-serve-fp8-decode-impl
