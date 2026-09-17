---
slug: pi05-omoe-orin-phyai-stage-gemm-attr
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 364.7
metric_after: 364.7
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: >-
  Attribution ENABLE. Fair same-session stage split (M=968) localizes the omoe-vs-PhyAI
  gap (omoe 364.7 / PhyAI 331.2 = +33.5 ms) ENTIRELY to the A-stage (expert denoise:
  omoe 125.7 vs PhyAI 58.0 = +67.8 ms) plus omoe per-call orchestration (+18.4 ms) —
  offset by omoe WINNING the L-stage by 57.4 ms and V by 4.1 ms. H-A CONFIRMED
  (per-step AdaRMS modulation recompute = 14.8 ms reclaimable in-graph -> #2). H-V and
  H-L REFUTED: omoe V (46.7) < PhyAI V (50.8) and omoe L (167.7) is 57 ms FASTER than
  PhyAI L (225.1), so #3/#4 as framed are dead. Beyond modulation the A residual (~52 ms)
  is diffuse memory-bound expert-layer elementwise/norm/residual glue (in-graph GEMM
  fusion buys only +2.7 ms) -> needs a fused-A-runner or quant, not a single clean lever.
  Tip byte-identical; gate PASS (relerr 5.859e-3 @ 8e-3).
---

# RESULT — Pi05 omoe Orin: PhyAI stage / GEMM attribution (beat-PhyAI #1)

**Slug:** `pi05-omoe-orin-phyai-stage-gemm-attr` · **Hardware:** 1× Jetson Orin
(sm_87), `--gpu 0`, `CUDA_VISIBLE_DEVICES=0` · **Model:** π₀.₅ (`pi05_libero_base`),
bf16 · **Workload:** B=1 cold action-chunk, 10 flow steps, 3 cameras, dense
L-prefill **M=968** (fair PhyAI `--phyai-lang-lens 200`), model-step only ·
**Acceptance authority:** `omoe.gate_pi05` @ 8e-3.

**Verdict: ENABLE (attribution / science).** This is not a WIN cell (no tip edit).
The deliverable is the measured localization of the ~27–31.9 ms omoe-vs-PhyAI fair
gap so the beat-PhyAI chain (#2/#3/#4) attacks a **real** lever. It does — and it
**inverts the task's priors**: the gap is not in L or V; it is entirely the
**A-stage (expert denoise)** plus omoe's per-call orchestration, while omoe already
*beats* PhyAI on the L-stage by 57 ms.

## Contract ambiguity (resolved per directive)

- **Env.** `/goal` said "conda env sglang"; there is **no conda on this Orin box**,
  and `skills/omoe-profiling/SKILL.md`'s `conda activate sglang` line targets the
  *other* box (Qwen3-4B at `/mnt/...`). TASK §6 + `.worker-prompt.txt` name mizar's
  **`.venv-gr00t`** as the worker python — authoritative here (py 3.12.3, torch
  2.11.0+cu130, CUDA on Orin sm_87). PhyAI ran under its own `.venv`. Lease honored
  (`CUDA_VISIBLE_DEVICES=0`).
- **Metric.** `.task-contract.json` names `primary_metric: e2e_candidate_ms` with
  `benchmark: python -m omoe.bench_pi05 10`, but this task is ATTRIBUTION (win_bar =
  "science ENABLE"); the measured metric is `forward_candidate` / `engine.step`
  latency via the fair harness. The contract's `gate_pi05` was run verbatim as the
  accept authority (no bar change).

## Decision protocol

1. **MEMORY.** `fullstep-graph` STOP (arm C = PhyAI's exact mechanism reaches 360.5 ms,
   ~27 ms above PhyAI → residual is a lower-level engine/GEMM diff, not graph-coverage
   / attn-kernel); `fair-anchor` (M=968 is the fair contract; +31.9 ms residual is
   real); `flashinfer-attn` (FI kernel 1.5× but e2e −56.7 ms via graph opacity);
   `torch-compile-win` (compiled-L fusion is omoe's L WIN); `bf16-attn-v-floor` /
   `geglu-frontend-compute-floor` (sm_87 bf16 GEMMs at the floor). ANTI respected:
   did not re-run FlashInfer single-kernel swap, whole-step/LA CUDA-graph coverage,
   GeGLU fuse, hand hd256 flash, naive INT8, prefix-reuse / fewer-steps / unpad-M.
2. **EVIDENCE.** Per `skills/omoe-profiling`: CUPTI/kineto GPU-busy is blocked on this
   Orin (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`), so I used **CUDA-event GPU-span** at
   every altitude and the repo-proven **direct discriminator** (build the variant,
   measure the delta) instead of ncu. Fair harness
   `scratch/attr_pi05_stage_gemm.py` — same protocol both sides (B=1, bf16, 10 steps,
   3 cams, M=968, warmup≥5, median-15), one model load per side. omoe stage split
   reuses the `fullstep-graph`-validated method; PhyAI stages come from
   **monkeypatching `event_scope`** in-process (no PhyAI source edit) into a
   CUDA-event timer per named scope.
3. **HYPOTHESIS.** The +31.9 ms residual splits across stages/ops; test H-A (A-stage
   AdaRMS modulation recompute), H-V (V host glue), H-L (L unmerged QKV/gate_up).
4. **TRY.** Built the harness + four drills (H-A, H-V, H-L, A-ops in-graph); smoke
   PASS after every edit; gate PASS on the untouched tip.
5. **JUDGE.** H-A confirmed; H-V/H-L refuted; A residual beyond modulation is diffuse.
   ENABLE + ranked lever map; escalate that <332.8 needs a fused-A-runner or quant.

## §2 Stage attribution — where the gap splits (CUDA-event GPU-span, median-15)

Fair full-step (un-instrumented headline): **omoe 364.7 ms** (min 344.8) vs **PhyAI
331.2 ms** (min 330.7) → **gap +33.5 ms**. omoe stages reconstruct the tip
(`COMPILE=1 STAGES=LA CUSTOM_OPS=down GRAPH=1`); PhyAI stages are its `event_scope`
regions (`use_cuda_graph=True`, flashinfer). PhyAI scope-sum 333.9 ≈ its full 331.2
(perturbation +2.6 ms → scopes trustworthy).

| stage | omoe ms | PhyAI ms | Δ (omoe−PhyAI) | note |
|---|---|---|---|---|
| **V** — vision prefix (SigLIP `embed_prefix` / `pi05.vision_loop`+`lang_pack`) | 46.7 | 50.8 | **−4.1** | omoe faster |
| **L** — lang/action prefill (Gemma-2B, M=968 / `llm_prefix_fwd`) | 167.7 | 225.1 | **−57.4** | **omoe MUCH faster** (compiled-L + custom-down beats FI L-prefill) |
| **A** — denoise ×10 (expert Euler loop / `expert_loop`) | 125.7 | 58.0 | **+67.8** | **omoe MUCH slower — THE gap** |
| glue (denoise-cache) | 2.5 | — | +2.5 | |
| per-call orchestration (full − stage-sum) | 18.4 | ~0 | **+18.4** | PhyAI caches layout across calls; omoe rebuilds masks + compile-path clones per call |
| **full step** | **364.7** | **331.2** | **+33.5** | reconciles: −4.1 −57.4 +67.8 +2.5 +18.4 ≈ +27 … +33 |

**The gap is A-stage + orchestration, NOT L/V.** omoe's torch.compile L-prefix
(the merged WIN) is 57 ms *faster* than PhyAI's flashinfer L-prefill at M=968;
omoe's V is already leaner than PhyAI's. Everything the priors put on L/V is dead.

## §3 Op / mechanism drill inside the top-delta stage (A) — hypotheses confirmed/refuted

A-stage internal breakdown (omoe 125.7 ms), **IN-GRAPH** (each op captured in a CUDA
graph over all 18 real gemma-300m layer weights, launch-free — the eager per-op
microbench is launch-dominated and overcounts, so it is *not* used for the verdict):

| A-stage bucket | omoe ms (in-graph) | mechanism |
|---|---|---|
| AdaRMS **modulation** dense (37 norms × 3072←1024) | 16.4 | recomputed per step ×10 (370 GEMMs, 6.29 MB each = 2.33 GB weight traffic) |
| expert **GEMM** q/k/v+o+gate/up+down (unmerged) | 44.0 | bf16, M=50 tiny; fusing QKV+gate_up saves **+2.7 ms only** |
| **attention** (SDPA, 50 q × 1018 KV, hd256) | 13.5 | padded joint attention |
| residual elementwise/norm/RoPE/KV-write/action-proj/Euler glue | ~51.8 | diffuse memory-bound expert-layer ops ×18×10 |

- **H-A (feeds #2 adarms-mod-table): CONFIRMED.** PhyAI's `bind_euler_schedule` →
  `build_modulation_tables` projects the whole `(num_steps, cond)` table **once** at
  setup ("the dense GEMMs stay out of the captured graph"; per-step it indexes
  `_mod_tables.step(i)`, source: `model_runner_pi05.py:545`, `modeling_pi05.py:882`).
  omoe's `GemmaRMSNorm.forward` runs `self.dense(cond)` **inside every norm every
  step** (`modeling_gemma.py:88`) → 37 norms × 10 steps = 370 tiny `1024→3072` GEMMs,
  memory-bound weight reloads. Measured in-graph: per-step ×10 = 16.45 ms vs
  project-once = 1.64 ms → **reclaimable 14.8 ms**. This is the single largest CLEAN
  lever and is bit-identical (deterministic schedule). **→ #2, ceiling ~15 ms.**
- **H-V (feeds #3 vision-static-graph): REFUTED.** omoe V (46.7) is already *below*
  PhyAI V (50.8); `embed_prefix` is SigLIP-compute-bound and the only reclaimable
  host glue (mask prep) is **0.74 ms**. A static 3-cam graph cannot close a gap that
  is already negative. **→ #3 dead.**
- **H-L (feeds #4 lean-lprefill-runner): REFUTED.** omoe L (167.7) is **57.4 ms
  faster** than PhyAI L (225.1) — omoe's compiled+custom-down runner already beats
  PhyAI's flashinfer L-prefill. Merging the L-stack QKV/gate_up at M=968 = **−0.91 ms**
  (fused marginally faster, negligible; consistent with the sm_87 bf16-GEMM floor).
  **→ #4 dead: there is no L-stage gap to reclaim; omoe wins it.**

**Is the A residual reclaimable or diffuse?** Beyond modulation (~15 ms), the A-stage
gap is: GEMM fusion **+2.7 ms** (negligible, in-graph), attention backend (part of
13.5 ms; FI could trim a few ms but attn is at the sm_87 hd256 bf16 floor —
`bf16-attn-v-floor`), and **~50 ms of diffuse memory-bound expert-layer glue**
(RMSNorm normalize, SiLU/act·mul, gated-residual adds, RoPE, suffix KV-write,
action in/out proj, per-step Euler). PhyAI reclaims this with a **hand-fused expert
runner** (flashinfer `act_and_mul`, fused-multiply-add gated residual, flashinfer
paged attention with no padding, whole-loop graph). That is **not a single clean
lever** — it is a full fused-A-runner rewrite with a bf16 memory-bound ceiling.

## §4 Ranked lever map (for the Manager's chain dispatch)

| rank | gap bucket | measured ms | candidate lever | ceiling / status |
|---|---|---|---|---|
| **1** | A-stage AdaRMS modulation recompute | **14.8** reclaimable | **#2 adarms-mod-table** (precompute `build_modulation_tables`, index per step) | clean, gate-safe (bit-identical); A 125.7→~111, full ~350. **Dispatch first.** |
| **2** | omoe per-call orchestration | **18.4** (realistic ~5–12) | NEW lever: cache layout/masks across calls + drop compile-path `clone()`s | partly compile-path tax; PhyAI has ~0 here |
| **3** | A-stage diffuse expert glue + padded attn | ~50 (incl. attn 13.5) | fused-A-expert-runner (act_mul + gated-residual FMA + FI paged attn) **or** quant | big rewrite, memory-bound bf16 ceiling; GEMM fusion alone only +2.7 ms |
| — | V vision host glue | −4.1 (omoe faster) | **#3 vision-static-graph** | **REFUTED / dead** (0.74 ms glue; omoe V already < PhyAI) |
| — | L unmerged QKV/gate_up | −57.4 (omoe faster) | **#4 lean-lprefill-runner** | **REFUTED / dead** (omoe L beats PhyAI L by 57 ms; merge −0.9 ms) |

**Refutations pruned from the chain (equally valuable): #3 and #4 as originally
framed are dead.** The L/V priors were wrong — omoe wins both. The chain should
NOT dispatch a vision-static-graph or a lean-L-runner against this cold-bf16 cell.

## §5 Verdict

**ENABLE.** Durable substrate: a fair same-session stage+op attribution harness
(`scratch/attr_pi05_stage_gemm.py`, incl. a read-only PhyAI `event_scope` CUDA-event
timer and an in-graph A-op drill) that RANKS the gap and validates/refutes each
downstream hypothesis with measured ms. Tip byte-identical (only `scratch/` added);
gate **PASS**: [1] oracle self-consistency `max|Δ| = 0.000e+00` (atol 1e-3), [2]
candidate-vs-oracle rel err **5.859e-3 @ 8e-3**, [3] actions shape (1,50,32) finite —
identical to the merged tip. No default-path change, no bar change.

**Honest escalation (per TASK §5).** The A-stage gap is **partly** a clean lever
(#2 modulation, ~15 ms) and **mostly** diffuse memory-bound expert-layer compute that
PhyAI reclaims only with a hand-fused expert runner. So **#2 alone lands omoe ~350 ms
(not < 332.8)**; combined with the orchestration trim it reaches ~338–345 ms. To
strictly beat PhyAI's 332.8 ms **additionally requires a fused-A-expert-runner rewrite
or A-stage quant** (owner quant-cell reopen) — the originally-hypothesized L/V/attn
levers cannot get there. This is a legitimate chain-pruning + escalate result, not a
silent dead end.

`recommended_next` (Manager): **dispatch #2 (adarms-mod-table) FIRST** — it is the
single clean ~15 ms lever, gate-safe, targeting the measured A-stage modulation
recompute (omoe 370 per-step dense GEMMs vs PhyAI's project-once table). Expected:
A 125.7 → ~111 ms, full ~350 ms (does not clear <332.8 alone). **Retire #3
(vision-static-graph) and #4 (lean-lprefill-runner)** — refuted (omoe already wins
V and L). If beat-PhyAI-<332.8 remains the goal, open a **fused-A-expert-runner** task
(act_mul + gated-residual FMA + flashinfer paged expert attention, whole-loop graph)
or an **A-stage quant** cell for the diffuse ~50 ms residual; do not reopen a
cold-bf16 L/V lever.

## Evidence files (worker-owned, committed)

- `scratch/attr_pi05_stage_gemm.py` — fair same-session stage+op attribution harness
  (`--side omoe|phyai`; drills H-A / H-V / H-L / A-ops in-graph; PhyAI `event_scope`
  monkeypatched in-process for timing, no PhyAI source edit).
- `scratch/_env_omoe.sh`, `scratch/_env_phyai.sh` — reproducible per-side env.

Measurement artifacts (orchestrator-owned, **untracked**):
`runs/pi05-omoe-orin-phyai-stage-gemm-attr/{omoe.json,phyai.json,*_run*.log,gate.log}`.

TASK-DONE pi05-omoe-orin-phyai-stage-gemm-attr
