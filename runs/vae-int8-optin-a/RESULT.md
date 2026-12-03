---
slug: vae-int8-optin-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: c_meas_m4_pct
metric_before: 0
metric_after: 0.548
metric_direction: higher
sla_target:
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD;dependent-dispatch-boundary-grows-with-grid=HELD;dispatch-removal-pays-only-on-the-critical-path=HELD;local-paired-setup-gains-do-not-transfer-to-judge=NOT_APPLICABLE
direction_id: vae-int8-optin
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The op-level price gate is below the 1.5% bar: at the exact production shapes (rows=2805) the NAX W8A8 int8 route is only 1.19-1.32x the BF16 MPSGraph route the --use-bf16-vae option already uses (it is NOT the 2x the hypothesis assumed), so after the extra per-linear activation-quantize and bias-add dispatches the net saving is S_int8=2.835 s over 90 m4 tile passes = C=0.548% of the 516.869 s m4 run (0.586% if priced from the isolated per-call arm), far below the 1.5% price bar; the direction is not implemented, no candidate is built and no judge trial is requested."
direction_evidence: RESULT.md,runs/vae-int8-optin-a/price-gate.json
direction_reopen_trigger: "Reopen only if a non-MPSGraph BF16 route or an int8 GEMM that beats the measured 1.3x at these rows=2805/K=2048..8192/N=2048..16384 shapes appears (which would move t_bf16 or t_int8), or if the m4 decoder wall the ceiling is priced against shrinks by >2.5x (C would then cross 1.5%); a fresh op probe at the new tip is required either way."
summary: "Read-only op-level price gate (no engine edit, no candidate, no judge request): at the m4 production shapes the opt-in int8 decoder linears are 1.19-1.32x the incumbent BF16 route, giving a measured ceiling C=0.548% of m4 against the TASK's 1.5% bar, so per TASK section 2.1 the direction STOPS before any implementation."
---

# RESULT vae-int8-optin-a — price gate for opt-in `--use-int8-vae` (int8 video-VAE decoder linears on NAX W8A8), on top of `--use-bf16-vae`

**Read-only, no source change.** Per TASK §2 step 1 the op-level price gate runs first and the
task stops if the ceiling `C < 1.5%` of m4. It does: **C = 0.548 %**. No file under
`enginetailor/` was edited (`git status --porcelain -- enginetailor/` is empty; branch HEAD ==
`.task-base` `c2beccf39ec2c1429077690aad931f092d9b5d04`), no candidate was built, no local m4 run
was taken and no judge trial was requested. `verdict: STOP`, `gate: FAIL` is the declared
front-matter value because there is no candidate to run the gate on.

## 0. Answer first — the price-gate table

Exactly the recipe the TASK registered: median of timed calls after warm-up, the whole probe
repeated 3 times, all under one continuous `/tmp/enginetailor-metal.lock` hold on a quiet device
(thermal pressure level 0 before and after both collections). Six whole-probe runs are reported
(3 AB/BA-interleaved + 3 block-sequential, deliberately both orderings); the medians below are
across all six. Raw output: `runs/vae-int8-optin-a/probe/modes.out`; structured:
`runs/vae-int8-optin-a/price-gate.json`; probe source: `runs/vae-int8-optin-a/probe/vae_int8_probe.c`.

`BATCH` = one op encoded `BATCHC`=36 times inside **one** command buffer, submit wall / 36 — this is
how the engine runs a tile (`h3_gpu_linear_mps` encodes into the shared `MPSCommandBuffer`, no
per-call commit; §1). `CALL` = one op per command buffer, AB/BA or block alternated. `bf16` is the
`--use-bf16-vae` body of `vae_linear` (cast f32→bf16, `h3_gpu_linear_bf16`, cast bf16→f32); `int8`
is the int8 body (cast f32→bf16, `h3_gpu_linear_int8_bf16` — which quantizes the activation to int8
per row then runs the NAX GEMM — broadcast bf16 bias add, cast bf16→f32). The weight is quantized
once by `h3_gpu_quantize_weight_int8` outside the timing. `rel-L2` is against an FP32
`h3_gpu_linear_f32` oracle on the same inputs.

| shape | rows | K | N | bf16 BATCH ms | int8 BATCH ms | Δ BATCH ms | int8 speedup | Δ CALL ms | rel-L2 bf16 | rel-L2 int8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qkv` | 2805 | 2048 | 6144 | 0.7236 | 0.5552 | 0.1684 | 1.303× | 0.1970 | 0.178 % | 0.181 % |
| `out` | 2805 | 2048 | 2048 | 0.2818 | 0.2364 | 0.0454 | 1.192× | 0.0610 | 0.177 % | 0.181 % |
| `ff1` | 2805 | 2048 | 16384 | 1.8354 | 1.3956 | 0.4398 | 1.315× | 0.4430 | 0.178 % | 0.181 % |
| `ff2` | 2805 | 8192 | 2048 | 0.9856 | 0.7668 | 0.2188 | 1.285× | 0.2313 | 0.179 % | 0.179 % |
| `proj_out` | 2805 | 2048 | 3072 | 0.3988 | 0.3126 | 0.0862 | 1.276× | 0.0895 | 0.178 % | 0.182 % |
| **Σ 4 block linears** | | | | | | **0.8725** | | **0.9323** | | |

Registered formula from TASK §2.1 with the m4 geometry `90 passes × (36 blocks × Σ_block + proj_out)`:

| quantity | BATCH arm | CALL arm |
|---|---:|---:|
| Σ block delta | 0.8725 ms | 0.9323 ms |
| proj_out delta | 0.0862 ms | 0.0895 ms |
| per-pass saving `36·Σ_block + proj` | 31.496 ms | 33.651 ms |
| `S_int8 = 90 × per_pass` | **2.835 s** | **3.029 s** |
| `C = S_int8 / 516.869 s` | **0.548 %** | **0.586 %** |
| bar | 1.5 % | 1.5 % |
| **go/no-go** | **below the bar → STOP** | below the bar → STOP |

Run-to-run spread of the registered quantity is tiny on a quiet device: the six whole-probe
`C` values are 0.5508, 0.5526, 0.5488, 0.5470, 0.5452, 0.5492 % (BATCH), i.e. ±0.4 % relative —
the measurement resolves the question far from the bar.

## 1. Why the numbers are trustworthy (and the one collection that is not)

- **The BF16 arm is the exact rollback path the engine runs.** `vae_linear` with
  `use_bf16_vae` does `h3_gpu_cast_f32_to_bf16` → `h3_gpu_linear_bf16` → `h3_gpu_cast_bf16_to_f32`
  (`h3_video_vae.c:543-555`). At the VAE shapes `h3_gpu_linear_bf16` cannot take the NAX branch (it
  requires `!bias`, and every VAE linear has a bias, plus `naxShape` needs the DiT 7168×5376 dims
  under the default `H3_NAX=qkv-attn`), so it takes `h3_gpu_linear_mps(..., MPSDataTypeBFloat16)` —
  the MPSGraph route the ceiling task already characterised. The probe measures that same call.
- **The int8 arm is the real available route.** `h3_gpu_linear_int8_bf16` internally does the
  per-row activation `h3_gpu_quantize_bf16_int8_rows` **and** the NAX GEMM
  (`h3_shaders.metal:2346`, `h3_linear_int8_local_scales_nax_r128`), and it has **no bias**, so the
  measured arm adds the bias back (broadcast bf16 `h3_gpu_add_bf16`) — i.e. the measured `int8` cost
  is the honest per-linear cost including everything the route needs, not the bare GEMM.
- **`BATCH` is the engine's execution mode.** `h3_gpu_linear_mps` encodes into the shared
  `MPSCommandBuffer` (`h3_gpu.m:2468`), and `h3_gpu_submit` clears it once per pass — the engine
  never pays a commit/wait per linear. `BATCH` reproduces that. `CALL` adds a per-call commit/wait
  (~0.17-0.20 ms/op, the same for both arms); it is reported because the TASK's price gate speaks of
  "timed calls", but it is the harness's cost, not the engine's, and it barely moves `C` (0.55→0.59 %).
- **The one contaminated collection.** The very first collections (07:58:43-07:59:19Z) reported
  C = 1.59-1.84 %. Those ran in the window in which a co-tenant `apxinf-inkling2` OpenCode E2E bench
  on this box crashed and restarted (its log records a `ClientConnectionResetError`, load average
  3.0); the device was not quiet. Both the AB/BA and the block-sequential re-runs at 08:00-08:03Z on
  the quiet device give 0.55/0.59 %, and the two orderings now agree, which falsifies the earlier
  "ordering effect" reading. The contaminated runs are kept in `probe/three-runs*.out` for the record
  but are excluded from `price-gate.json`.
- **Numerics are fine but irrelevant to the verdict.** int8 rel-L2 (0.181 %) is barely above BF16
  (0.178 %) — at ~0.18 % the decode would clear the ≥30 dB worst-frame PSNR bar. The mechanism is
  stopped for *size*, not for accuracy.

**Hypothesis tested (falsifiable).** "At the production tile shapes the NAX W8A8 int8 GEMM runs the
decoder's `ff1`/`ff2`/`qkv`/`out`/`proj_out` about 2× faster than BF16 MPSGraph, so int8 saves
~6-7 s of the ~26 s BF16 decoder = 1.1-1.4 % of m4." *Result: falsified.* The GEMM itself is only
1.19-1.32× BF16 at these rows/K/N (1.30× on `qkv`, 1.32× on `ff1`, 1.28× on `ff2`), and the extra
per-linear activation-quantize + bias-add dispatches absorb part of even that, so the achievable
saving is 2.8-3.0 s over the whole m4 run = 0.55-0.59 %, below the 1.5 % bar and below the ~26 s
BF16-decoder budget the headroom citation assumed. In particular `out` (N=2048) and the K=8192
`ff2` are the low-intensity shapes where int8 gains least, exactly the TASK's stated failure mode.

## 2. Design/diff summary

There is no design and no diff. `git diff .task-base..HEAD` is empty; no declared source path was
touched; the no-flag path and the `--use-bf16-vae`-only path are byte-for-byte untouched by
construction. The direction stops at the price gate per TASK §2.1.

## 3. Local runs / judge

None. TASK §2.1: "If C < 1.5 %, STOP here … Do not implement." Consequently there is no s1 check,
no local m4 AB/BA, no judge trial number, no cross-trial ratio and no owner review to report.

## 4. Skills, recipes, wiki pages used

- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` — the
  "probe baseline must be the rollback path" and "one timed unit per production unit, warm the
  shape" rules; the ×2 compromise that made `BATCH` the registered arm; the thermal/paging
  discipline (`thermalpressurelevel` read 0; footprint far below the engine's resident set).
- `skills/enginetailor-profiling/SKILL.md` — altitude ladder: this task sits at "which op role eats
  GPU-busy + roofline headroom", so the probe is per-op with the exact production shapes and call
  counts, not a timeline capture.
- `skills/metal-profile-report/SKILL.md` — capture/replay cannot establish e2e gain, and a
  profile's per-op duration is not a critical-path price; the ceiling is therefore reported against
  the registered `--profile` m4 wall (516.869 s) and the frozen geometry.
- Metal KernelWiki pages cited as hypotheses (never as acceptance): `metal-tensors`
  (TensorOps/quantisation candidates and the "keep layout+numbers verified" rule — the reason the
  int8 arm uses the engine's own `h3_gpu_linear_int8_bf16` rather than a hand-rolled kernel),
  `quantized-matmul-validation` (keep kernel error separate from quantisation error — the basis for
  reporting rel-L2 as a separate diagnostic, not folding it into `C`; and its warning that
  `transpose=True` GEMM paths have their own numeric/time profile, which is the route this probe
  measures), `gemm-moe` (shape-regime candidates are not portable thresholds).
- Recipe outcomes (all four TASK `recipe_ids`, classified exactly once, see front matter):
  - `ceiling-estimates-expire-when-the-tip-moves` = **HELD**. The archived ceiling
    (`runs/vae-decode-ceiling-a`) priced the decoder from isolated MPSGraph calls and forecast
    ~1.1-1.4 % for an "optimistic 2× int8"; a fresh measurement at the current tip gives 0.55 %.
    The stale estimate would have cleared the bar on the forecast and does not on the measurement.
  - `dependent-dispatch-boundary-grows-with-grid` = **HELD**. The int8 route adds a
    dependent activation-quantize and a bias-add per linear; the measured net int8 gain (1.3×) is
    smaller than the GEMM's own advantage, i.e. the extra dependent dispatches pay on the critical
    path exactly as the recipe says.
  - `dispatch-removal-pays-only-on-the-critical-path` = **HELD**. Its mirror image applies: adding
    dispatches costs on the critical path. The `CALL`-vs-`BATCH` gap (~0.17-0.20 ms per op of pure
    submission/commit) is the same lesson seen from the other side and is why `BATCH` is the
    registered arm.
  - `local-paired-setup-gains-do-not-transfer-to-judge` = **NOT_APPLICABLE**. No local paired setup
    gain was measured and no judge trial was submitted (the gate stopped at the op level).

## 5. Variants and VERDICT docstrings

- **`vae_int8_probe` BF16 arm (`BATCH` / ABBA `CALL`)** — *VERDICT: reference (the incumbent
  `--use-bf16-vae` route).* Reproduces `vae_linear`'s BF16 body on the engine's MPSGraph path. Its
  block-linear sum (BATCH 3.82 ms, CALL 4.65 ms) brackets the ceiling task's isolated t16 sum
  (4.62 ms), so it is a faithful reading of the same code.
- **`vae_int8_probe` int8 arm (`BATCH` / ABBA `CALL`)** — *VERDICT: price-gate candidate, NOT
  implemented.* The real available int8 route (`h3_gpu_linear_int8_bf16` + bias add). 1.19-1.32× the
  BF16 arm; `C = 0.548 %`.
- **`vae_int8_probe` `block` ordering (VLA arg `block`)** — *VERDICT: control.* Reproduces the
  original block-sequential ordering; on the quiet device it agrees with ABBA (0.545-0.549 % BATCH),
  proving the earlier 1.6-1.9 % run was device contention, not ordering.
- **`vae_int8_probe` `compile` mode** — *VERDICT: accepted harness check.* GPU context + shader
  library build is 2.4-2.7 s and `gpu_is_m5=1 has_int8_mlp=1`; the shader compile is not a
  confound.

## 6. Decision

Per the TASK-declared rule, `C = 0.548 % < 1.5 %` → **STOP before implementation.** `verdict: STOP`,
`gate: FAIL`, `strategic_merge: false`, `direction_outcome: TESTED_STOP`,
`direction_reason_code: MEASURED_STOP`. The int8 video-VAE direction is closed on a measured
mechanism failure (int8 NAX at these `rows=2805` shapes is ~1.3× BF16 MPSGraph, not ~2×), not on an
implementation block; § "direction_reopen_trigger" states what measurement would reopen it.

TASK-DONE vae-int8-optin-a
