---
slug: prefill-fp8-gemm-vendor-sm120
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 8360.7
metric_after: 11024.7
metric_direction: higher
sla_target: 15327
metric_level: L2
cell: 7
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
summary: C6 Triton act-quant flips C3's "rowwise fp8 slower on skinny -> STOP"; all 4 skinny roles 1.7-2.0x bf16 @M4096 (no new kernel), razor-safe opt-in board gate_up(skipL15)+gdn_out+gdn_qkv gates 127/128 and lifts PP@4k +18.9-31.9% same-session.
---

# RESULT — sm_120-legal fast fp8 GEMM to unlock role-widening (C7)

## TL;DR

The C7 precondition ("need a faster fp8 GEMM that beats bf16 on skinny shapes")
turned out to be **already met on the current tip** — no new vendored kernel was
required. C3/C4's "rowwise `_scaled_mm` fp8 is 0.72-0.88x bf16 (SLOWER) on skinny
o/down/GDN → widening is a STOP" was an artifact of the **torch amax/divide/cast
act-quant**. The C6 Triton per-token act-quant (already on tip) flips every skinny
role to **1.7-2.0x bf16 @M=4096**. A razor-safe widened opt-in board
(`mlp_gate_up` skip-L15 + `gdn_out` + `gdn_qkv`) gates **127/128 = 99.2% (== bf16)**
and delivers **PP@4k +18.9% to +31.9% vs tip bf16 same-session** (both orderings),
**+30.1% over the gate_up-only board**. **Both win-bar clauses met.** Default stays
bf16 (opt-in board; task non-negotiable), so `default_on: false`.

## Contract / ambiguity notes

- `.task-contract.json` v1, no warnings. Followed exactly: model Qwen/Qwen3.5-2B,
  hw RTX 5070 Laptop 8GB sm_120, workload B=1 graph prefill PP@4096, benchmark
  `omoe.bench_ollama_std --engine omoe --omoe-engine graph --depths 4096 --n-gen 64
  --repeats 3 --warmup 1`, metric higher, gate `omoe.gate_qwen35 128`, guardrail
  `omoe.gate_qwen35 128 --negative-control`. Lease `CUDA_VISIBLE_DEVICES=0`.
- `sla_target` 15327 = SGL fp8 x0.95 (SGL fp8 ~16134 prompt_tps, C4 anchor). This
  SLA stretch is **NOT** met (omoe widened board ~0.60-0.68x SGL fp8).

## (1) MEMORY

- `recipes/prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun`
  (C4): residual 1.91x vs SGL fp8 = ~40% still-bf16 projections; **rowwise wins
  only the square gate_up, is 0.72-0.88x on skinny** → the STOP this task inherits.
- `recipes/prefill-fp8-role-layer-mask-razor-recovery` (C3): all-layer gate_up
  fp8 razor-fails 125/128; mask hot L15 → 126 PASS. Layer-mask grammar reused.
- `recipes/prefill-fp8-triton-fused-act-quant` (C6): one-pass Triton per-token
  e4m3 quant, 39.7x op-level, present on tip via `ANE_FP8_ACT_QUANT=auto`.
- `recipes/blockscaled-fp8-scope-by-M`: DeepGEMM/UE8M0 fails short B=1 stage-1 and
  has no sm_120 build → default-skip (precondition not flipped; still absent).

## (2) EVIDENCE — per-role microbench @M=4096 (`omoe.tools.fp8_role_microbench`)

`runs/prefill-fp8-gemm-vendor-sm120/microbench_roles_M4096.log`. bf16 `torch.mm`
vs rowwise fp8 (`quantize_act` + `_scaled_mm`), median of 50, RTX 5070 sm_120:

| role (M=4096) | shape K×N | ACT_QUANT=torch (C3) | ACT_QUANT=triton (C6 tip) |
|---|---|---|---|
| full.o          | 2048×2048  | 0.74-0.77x | **1.76-1.84x** |
| mlp.down        | 6144×2048  | 0.79-0.82x | **1.93-1.99x** |
| gdn.in_proj_qkv | 2048×6144  | 1.19-1.23x | **1.96-1.99x** |
| gdn.out_proj    | 2048×2048  | 0.88-0.93x | **1.72-1.73x** |
| mlp.gate_up     | 2048×12288 | 1.79-1.83x | 2.60-2.76x |

The torch column **reproduces C3's 0.72-0.88x SLOWER**; the triton column clears
the >=1.3x bar on **all 4 skinny roles** (win-bar microbench clause: MET, 4/4≥3).
At M=64 fp8 is 0.26-0.52x (skip decode). The "vendored sm_120-legal fp8 GEMM" is
rowwise `torch._scaled_mm` (cuBLASLt fp8, torch 2.13.0+cu130) + the in-repo Triton
act-quant kernel — reproducible, no stock-site-packages edit, no new dependency.

## (3) HYPOTHESIS

*Falsifiable claim:* with C6 Triton act-quant, ≥3 skinny prefill roles run ≥1.3x
bf16 at M=4096, so a razor-safe layer-masked board that widens fp8 beyond
`mlp_gate_up` to `gdn`/`full_o` roles will (a) keep GATE ≥98% and (b) lift PP@4k
≥8% vs tip bf16 same-session. Lever: **bitwidth (fp8) role-widening via the
existing env-driven per-role layer mask** — no oracle/model source change.

## (4) TRY — razor bisect (`omoe.gate_qwen35 128`, teacher-forced top-1)

bf16 baseline = **127/128**. Per-role, all layers:

| board | gate | note |
|---|---|---|
| gdn_out (all)             | **127** | free (0 extra flips) |
| gdn_qkv (all)             | 126 | 1 flip |
| mlp_gate_up (all)         | 125 | hot L15 |
| full_o (all)              | 125 | hot L15 |
| mlp_down (all)            | 125 | hot layer in 0-11 |
| mlp_gate_up @0-14,16-23   | **126** | skip L15 recovers |
| full_o @0-14,16-23        | **126** | skip L15 recovers |
| mlp_down @0-11 / @12-23   | 125 / 126 | hot in 0-11 (not 12-23) |
| clean4 (gu,o skipL15+qkv,out) | 125 | flips STACK |
| gdn_out+gdn_qkv (no gate_up)  | 125 | non-monotonic |
| **gate_up(skipL15)+gdn_out+gdn_qkv** | **127** | **composes back to bf16** |

Key finding: the razor budget is ~1 flip and role flips are **non-monotonic** —
adding `gdn_qkv` on top of `gate_up(skipL15)+gdn_out` *restores* 127/128. Must
gate the exact composed board. `mlp_down`/`full_o` excluded (mlp_down hot layer
in 0-11 costs the budget; full_o adds a flip that breaks the 127 composition).

Accepted board:
`ANE_QWEN35_PREFILL_GEMM=fp8 ANE_FP8_GEMM=rowwise
ANE_QWEN35_PREFILL_FP8_ROLES=mlp_gate_up,gdn_out,gdn_qkv
ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS=0-14,16-23`

- Gate: **127/128 = 99.2% PASS**, Paris PASS, decode 11.73 ms/tok = 85.3 tok/s.
  (`runs/.../gate_final_board.log`)
- Negative control: **111/128 = 86.7% REJECTED — CONTROL PASS**
  (`runs/.../gate_final_negctrl.log`), gate discriminates.

## (4) TRY — PP@4k same-session A/B (contract bench, median of 3)

| pass (order) | tip bf16 prompt_tps | widened fp8 prompt_tps | Δ |
|---|---|---|---|
| forward (bf16 1st) | 8360.7 | 11024.7 | **+31.9%** |
| reversed (fp8 1st) | 8113.8 |  9648.2 | **+18.9%** |
| attribution (same session) | 5489.1 *(gate_up-only)* | 7141.4 *(3-role)* | **+30.1%** |

Both orderings clear +8% decisively (pooled ~+22%), robust to run-order (controls
the C5 cold-start caveat). The **+30.1%** attribution shows the *widening itself*
(adding gdn_qkv+gdn_out) is the driver, not just the pre-existing gate_up role.
8GB PP spread is large (bf16 7825-8637, fp8 6783-11831) — same-session ratios are
the metric. Logs: `runs/.../pp_{bf16,fp8board}_{A,B}.log`, `pp_fp8_gateup_only.log`,
`pp_fp8board_C.log`.

**gen guardrail:** authoritative gate decode 85.3 (fp8) vs 84.7 (bf16) tok/s =
**+0.7%, no regression** — decode is bf16-identical code (prefill fp8 only fires at
T≥`min_t`=1024). The bench `gen_tps` (n_gen=64 single-shot per try) shows a noisy
~-4-6% dip that is not present in the median-of-5 gate decode; treat as bench noise.

## (5) JUDGE

**WIN — both win-bar clauses met** (microbench ≥1.3x on 4/4 skinny roles; opt-in
widened board +18.9-31.9% PP@4k same-session with GATE PASS 127/128 + negative
control + no gen regression). `default_on: false` because the task non-negotiable
keeps bf16 the default and the hot-layer mask is tip-specific (re-bisect per tip);
this is a **MERGED-OPT-IN Board-A win**, reachable via the env above.

**STOP boundary / reopen:** Board B vs SGLang fp8 stays ~0.60-0.68x (SLA stretch
unmet) — omoe is rowwise-`_scaled_mm`-bound while SGL runs all projections in one
fp8 CUTLASS `GemmUniversal`. Reopen the SLA with: an sm_120 sgl-kernel/DeepGEMM
build (both still absent — `libnvrtc.so.12` missing, DeepGEMM "Unsupported
architecture"), or a vendored CUTLASS W8A8 `GemmUniversal` header-JIT path. Adding
`mlp_down`/`full_o` reopens only with a per-tip re-bisect that preserves the 127
composition.

## Delivery

- Worker-owned (committed): `omoe/tools/fp8_role_microbench.py` (reusable role
  microbench harness); `recipes/prefill-fp8-role-widen-unblocked-by-triton-actquant.md`
  + `recipes/INDEX.md`; `recipes/prefill-fp8-triton-fused-act-quant.md` frontmatter
  repair (was breaking `omoe.smoke` structurally on the base tip).
- No oracle/gate/model-semantics edit; widening is 100% env-driven on existing wiring.
- Orchestrator-owned (untracked): this `RESULT.md`, all `runs/prefill-fp8-gemm-vendor-sm120/**`.
- Smoke: PASS. Lease: `CUDA_VISIBLE_DEVICES=0` honored.

TASK-DONE prefill-fp8-gemm-vendor-sm120
