---
slug: kernel-census-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_generate_s
metric_direction: lower
metric_level: L2
cell: 2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: denoise-exact-kernels
direction_outcome: TESTED_STOP
direction_reason_code: CEILING_BELOW_BAR
direction_reason: "the exact-fusion ceiling of denoise glue plus inter-dispatch idle is 0.011 s across all six cells (0.005% of the 242.2 s suite, ~600x below the 3% anchor): the glue is already fused into h3_gate_adaln_quantize_int8 / h3_qkv_project_split_int8_rope_* / h3_fc1_swiglu_int8 and there is no idle (0.014 ms of a 1072.1 ms step), so no exact-glue candidate can move the suite"
direction_evidence: RESULT.md,runs/kernel-census-a/census-analysis.json,runs/kernel-census-a/census.patch
direction_reopen_trigger: "a Layer-T (calibrated, non-exact) admission for the MPSGraph SDPA path, or a tip that moves attention out of MPSGraph into a direct kernel (then norm/RoPE/quantize around it could form real glue chains), or a new cell whose per-dispatch overhead share is materially larger (fewer steps / smaller resolution)"
summary: "Per-dispatch GPU census of one s2-conflict denoise step and the whole video VAE decode: denoise = 73.7% int8 NAX GEMM + 23.7% MPSGraph SDPA span + 2.8% already-fused glue + 0.001% idle; the exact-fusion-plus-idle remainder is 0.011 s over six cells = 0.005% of the 242.2 s suite, so no follow-up exact-glue candidate is justified"
---

# RESULT kernel-census-a — per-kernel GPU census of denoise and video VAE decode on the tip

Read-only diagnostic (`change_class: measurement`, `integration_policy: archive_only`). **No source is
promoted, no judge trial was requested, no candidate was built.** The instrumentation exists only as
`runs/kernel-census-a/census.patch` (untracked); the vendored tree is restored to the dispatch base.

**Verdict: STOP.** The decision anchor (a follow-up exact-glue candidate is justified only if glue kernels
+ idle that an exact fusion could remove is ≥ 3% of the 242.2 s suite) is **not met**: the measured ceiling
is **0.011 s = 0.005%**, ~600× below the anchor. `gate: FAIL` is the TASK-declared front-matter value for a
read-only STOP (no candidate exists to run the gate on); the oracle and the frozen capture are untouched.

## 0. Answer first

| question | measured |
|---|---|
| denoise step 10 wall (first sampled start → last sampled end) | **1072.087 ms** (profile: 1084.8 ms = 21.695 s / 20) |
| … GEMM (int8 NAX linear / fused MLP / fused qkv+RoPE) | 790.14 ms — **73.70%** |
| … attention (MPSGraph SDPA) | 253.65 ms — **23.66%** |
| … glue (norm, AdaLN, gate, quantize) | 29.69 ms — **2.77%** (already fused) |
| … idle between dependent dispatches | **0.014 ms — 0.001%** |
| **exact-fusion ceiling of adjacent glue chains, one step** | **0.059 ms/step** (one chain: `h3_adaln_bf16 → h3_quantize_bf16_int8_rows_scalar`) |
| **ceiling + idle, all six cells × 20 steps** | **0.0109 s = 0.0045% of 242.2 s** (fusion alone 0.0088 s = 0.0037%) |
| even the *whole* remaining glue (already fused, so not removable) | 4.45 s = 1.84% of 242.2 s |
| video VAE decode wall | 3909.19 ms — **95.8% MPSGraph** (linear 86.10%, SDPA 9.61%), glue 4.19%, idle 0.02%, **0 adjacent glue chains** |
| decision anchor ≥ 3% of the suite | **NOT worth a candidate** |

The census closes on the profile: 1072.09 ms/step × 149.90 step-equivalents = **160.71 s**, and the six
measured denoise walls sum to **160.71 s** (s1 16.14, s2 21.70, s3 21.33, s4 58.44, s5 21.79, s6 21.32).

## 1. Method and probe validation

Per-dispatch GPU time comes from **one `MTLCounterSampleBuffer` pair per dispatch**, using the device's
stage-boundary sampling point — nothing is reordered, re-encoded, or added to the executed graph.

* **Capability probe** (`runs/kernel-census-a/probe/probe.m`, CPU-side `clang`, run under the shared lock):
  `supportsCounterSampling:` → `MTLCounterSamplingPointAtStageBoundary = YES`; `AtDispatchBoundary`,
  `AtDrawBoundary`, `AtTileDispatchBoundary`, `AtBlitBoundary` = **NO**. So the TASK fallback
  (`sampleCountersInBuffer:atSampleIndex:withBarrier:`) was **not** needed; each encoder is created with
  `[command computeCommandEncoderWithDescriptor:]` and a `MTLComputePassDescriptor` whose
  `sampleBufferAttachments[0]` carries `startOfEncoderSampleIndex` / `endOfEncoderSampleIndex`.
* The probe also settled two mechanics the header documentation gets wrong on this SDK: the descriptor
  class is **`MTLComputePassDescriptor`** (not `MTLComputeCommandEncoderDescriptor`), and
  `counterSet` must be the `MTLCounterSet` **object** from `device.counterSets` (passing the
  `MTLCommonCounterSetTimestamp` string raises `unrecognized selector`).
* **Sample-buffer limits**: max attachment length is 32768 B = **4096 samples = 2048 dispatches**, so
  buffers are chained (denoise step 10 uses 920 samples; the VAE decode spills into a second buffer).
* **Units**: `[device sampleTimestamps:gpuTimestamp:]` returns identical GPU and CPU values on this
  device (`tick_ns = 1.000000000` recomputed in-run from the two references), i.e. the resolved counter
  values are already nanoseconds. Per `wiki/runtime-measurement.md` the raw counter is *not* divided by 1e9
  blindly; the ratio is established from two correlation points and reported in the JSON (`tick_ns`).
* **MPSGraph ops cannot carry counters.** The DiT's attention is `h3_gpu_sdpa_bf16` → MPSGraph SDPA, and
  the video VAE "linear" is `h3_gpu_linear_mps` → MPSGraph (1160 dispatches per decode). Every one of the
  six `encodeToCommandBuffer:` sites is bracketed by a marker, and the gap between the surrounding sampled
  encoders is attributed to that span (`mpsgraph:<function>:<graph>`) — exactly the labelling TASK.md asks
  for. Without this the VAE would have looked like 76% idle; the 1160 linear spans are 86.1% of it.
* Census window: `H3_DIAG_CENSUS_STEP` (default 10) opens for exactly one denoise step; a second window
  covers the whole video VAE decode. Everything else is unsampled. Deliberate scope: the audio VAE (136
  MPSGraph convs) and the text/vision encoders are outside the declared deliverable.
* Stderr carries the single line `h3 diag: census 2500 rows` and nothing else; the JSON goes to
  `H3_DIAG_CENSUS_OUT`. No `h3 profile:` line is added.

**Runs** (`runs/kernel-census-a/run_census.py`, all through `runner.run_cell`, i.e. pinned env + shared
Metal lock + `/usr/bin/time -l` + frame/PCM hashing):

| tag | census | real s | peak GiB | exit | frames digest | PCM sha | rows |
|---|---|---:|---:|---:|---|---|---:|
| census-r6 | on | 58.80 | 19.44 | 0 | exact | exact | 2500 (460 denoise + 2040 vae) |
| census-r7 | on | 59.22 | 19.44 | 0 | exact | exact | 2500 |
| census-r8 | on | 57.85 | 19.44 | 0 | exact | exact | 2500 |
| off-r2 | off | 59.44 | 19.44 | 0 | exact | exact | — |

* **Every run is byte-exact against the frozen capture** (frames digest
  `4803b96f…2166`, PCM sha `41b7c198…44c8`); the probe changes no output.
* **Probe effect**: census-on median 58.80 s vs census-off 59.44 s → **−0.64 s (−1.1%), i.e. no measurable
  cost**; the three census runs are 57.85–59.22 s, inside the run-to-run spread of the census-off run.
* Footprint 19.44 GiB ≪ the 84 GB ceiling.
* Step 10 records **410 dispatches + 50 attention spans**, matching the prediction in TASK.md exactly.

Two earlier runs are kept as evidence of the two defects found and fixed: `census-r1` (SIGSEGV in
`h3_census_flush`, exit 139, crash report `h3-2026-11-28-081450.ips`: the flush dereferenced a freed
`H3GPU`; fixed by comparing the pending owner's command-buffer serial instead of the stale pointer) and
`census-r2` (valid data, but the validity flag was never set and the VAE window was on the wrong decode
path). Both are load-bearing: they are why the final three runs are trustworthy.

## 2. Denoise step 10 — per kernel name (median over census-r6/r7/r8)

| kernel | class | count | total ms | share | median µs |
|---|---|---:|---:|---:|---:|
| `h3_fc1_swiglu_int8_nax_r128_full_k5376` | GEMM (fc1+SwiGLU fused) | 50 | 303.790 | 28.34% | 6073.0 |
| `h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4` | GEMM (qkv+RoPE fused) | 50 | 221.553 | 20.67% | 4429.9 |
| `h3_linear_int8_grouped_local_nax_r128x64` | GEMM (fc2) | 50 | 188.245 | 17.56% | 3761.5 |
| `h3_linear_int8_local_scales_nax_r128` | GEMM (out-proj) | 50 | 75.741 | 7.06% | 1512.4 |
| `h3_gate_adaln_quantize_int8` | glue/AdaLN (gate+AdaLN+quantize fused) | 99 | 13.306 | 1.24% | 135.3 |
| `h3_quantize_bf16_int8_groups_scalar` | glue/quantize | 50 | 10.717 | 1.00% | 214.1 |
| `h3_quantize_bf16_int8_head_major_to_rows_cached` | glue/quantize | 50 | 3.456 | 0.32% | 69.1 |
| `h3_adaln_linear_bf16` | glue/AdaLN (modulation proj) | 2 | 0.962 | 0.09% | 480.8 |
| `h3_linear_f32_tiled_bf16_map` | GEMM (patch/refiner) | 1 | 0.795 | 0.07% | 794.8 |
| `h3_gate_bf16` | glue/gate | 1 | 0.139 | 0.01% | 138.7 |
| `h3_euler_bf16` | other (solver) | 2 | 0.139 | 0.01% | 69.5 |
| `h3_adaln_bf16` | glue/AdaLN | 1 | 0.087 | 0.01% | 87.0 |
| `h3_quantize_bf16_int8_rows_scalar` | glue/quantize | 1 | 0.059 | 0.01% | 59.1 |
| `h3_rms_inverse_bf16` | other | 2 | 0.042 | 0.00% | 20.8 |
| `h3_linear_f32_tiled_bf16` | GEMM | 1 | 0.012 | 0.00% | 12.3 |

No kernel fails to classify (`other` = 0.17 ms total, listed above), so no GPU time is silently bucketed.

## 3. Denoise step 10 — classes, and the exact-fusion ceiling

| class | ms / step | share of step | × 20 steps × 6 cells | % of 242.2 s suite |
|---|---:|---:|---:|---:|
| GEMM (int8 NAX linear / fused MLP / fused qkv+RoPE) | 790.137 | 73.70% | 118.44 s | 48.90% |
| attention (MPSGraph SDPA span, 50/step) | 253.650 | 23.66% | 38.02 s | 15.70% |
| glue, already fused (AdaLN 15.32, quantize 14.23, gate 0.14) | 29.687 | 2.77% | 4.45 s | 1.84% |
| other glue-ish (solver `euler`, `rms_inverse`) | 0.181 | 0.02% | 0.027 s | 0.011% |
| idle between dependent dispatches | 0.014 | 0.001% | 0.002 s | 0.001% |
| **window wall** | **1072.087** | 100% | **160.71 s** | 66.35% |

Scaling: each cell contributes `20 × step_ms × (cell_denoise_s / 1.072087 s)`; Σ cell denoise walls =
160.709 s (measured in `runs/kernel-census-a/denoise-walls.json`). The class ms are medians of per-run
medians, so the four rows sum to 1072.78 ms — the closure error against the 1072.087 ms wall is 0.06%.

**Adjacent glue chains** (maximal runs of ≥ 2 glue dispatches with no GEMM/attention between them), one
denoise step, in dispatch order:

| chain | occurrences / step | chain time | exact-fusion ceiling (chain − largest member + internal gaps) |
|---|---:|---:|---:|
| `h3_adaln_bf16 → h3_quantize_bf16_int8_rows_scalar` | 1 | 0.146 ms | **0.059 ms** |
| **total** | | | **0.059 ms/step = 0.0055% of the step** |

There is exactly one such chain, and it is 0.146 ms of a 1072 ms step. The reason is structural, not luck:
the tip already dispatches the glue as fused kernels — `h3_gate_adaln_quantize_int8` (gate + AdaLN +
activation quantize in one dispatch), `h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4`
(qkv projection + RoPE in one), `h3_fc1_swiglu_int8_nax_r128_full_k5376` (fc1 + SwiGLU in one) — so the
"gate → AdaLN → quantize" chain that TASK.md names as an example is *already one dispatch*.

**Idle**: 0.014 ms of 1072.087 ms (0.001%). Consecutive dispatches are back-to-back on the GPU; the
command-buffer-per-step scheduling and per-encoder boundaries leave nothing to recover. This independently
confirms the roofline note that "one command buffer per step" is already at its floor.

## 4. Video VAE decode — the whole decode

Window = the whole `h3_video_vae_decoder_decode`/`decode_chunked` phase, 2016 rows (1752 direct
dispatches + 288 spans; the second sample buffer is used here).

| class | ms | share |
|---|---:|---:|
| MPSGraph linear (`h3_gpu_linear_mps`, 1160 dispatches) | 3366.00 | 86.10% |
| MPSGraph attention (SDPA, 288) | 375.80 | 9.61% |
| glue: RoPE (`h3_video_qkv_rope_f32`, 288) | 76.718 | 1.96% |
| glue: SwiGLU activation (`h3_swiglu_f32`, 288) | 53.620 | 1.37% |
| glue: scale/add (`h3_scale_add_f32`, 576) | 18.419 | 0.47% |
| glue: RMSNorm (`h3_rms_norm_f32`, 576) | 14.584 | 0.37% |
| glue: LayerNorm (`h3_layer_norm_f32`, 8) | 0.233 | 0.01% |
| conv | 0.00 | 0.00% (this decode has no conv stage; `conv=` in the profile is 0) |
| linear (direct, `h3_linear_f32`, 16) | 0.828 | 0.02% |
| idle | 0.968 | 0.02% |
| **window wall** | **3909.189** | 100% |

* **attention vs linear vs conv vs glue vs idle** = 9.61% / 86.10% / 0% / 4.19% / 0.02%.
* Every glue dispatch is separated from the next by an MPSGraph linear, so the VAE has **no adjacent glue
  chain at all → fusion ceiling 0.0 ms**. The only candidate-shaped pairs are `rms_norm → (MPSGraph
  linear)` and `swiglu → (MPSGraph linear)`, i.e. epilogue fusion *into a vendor graph*, which is not an
  exact-glue dispatch fusion and cannot be done without changing the MPSGraph operator.
* The measured 3909 ms GPU span matches the roofline's independent "GPU wait 3.85 s per 896x512 cell".
* Even if the entire glue (163.66 ms, 4.19%) of one 896x512 decode were removed, that is ≈0.98 s over six
  cells ≈ 0.4% of the suite — below the anchor on its own, and the blobs are already vendor graphs.

## 5. Recommendation against the decision anchor

**Not worth a candidate.** (glue an exact fusion could remove) + (idle) = 0.059 ms/step × 149.90
step-equivalents + 0.014 ms/step × 149.90 = **0.011 s**, which is **0.0045% of the 242.2 s registered
suite** (0.0028% of the 387.0 s suite measured in the sweep) — the anchor is 3%, so the measured ceiling is
~600× too small. The same holds for the video VAE decode (0.0 ms of chains, 0.02% idle).

For completeness, since TASK.md asks for the top chain *if* the answer had been yes: it would have been
`h3_adaln_bf16 → h3_quantize_bf16_int8_rows_scalar → (h3_linear_int8_*)` — a fused
AdaLN(modulation) + row-quantize prepended to the first int8 GEMM. It preserves the reduction order
because AdaLN is a per-element affine op and row-quantize is a per-row max/scale reduction on the
*activation* operand only, both of which precede the GEMM's K-accumulation. It is worth 0.059 ms/step =
0.005% of the suite, so it is not proposed. **Not implemented**, per the TASK boundary.

Where the remaining denoise time actually is: 73.7% is int8 NAX GEMMs and 23.7% is the MPSGraph SDPA
span — the roofline note puts the step at ~86% of the mixed int8/BF16 Neural-Accelerator roofline, and the
census confirms the residual is *kernel efficiency inside the GEMMs and the vendor attention graph*, not
fusable glue and not scheduling gaps.

## 6. Honest scope notes

* **The registered suite denominator is 242.2 s** (contract headroom citation, judge trial 20). My own
  six-cell sweep totals **387.0 s** of process wall for the same cells with the same runner
  (`s1 52.19, s2 58.68, s3 58.16, s4 100.46, s5 59.06, s6 58.45`). The *denoise* part agrees closely
  (160.71 s measured vs 165.2 s implied by "denoise = 68.2% of 242.2 s"), so the whole gap is in the
  load/encode/decode phases — six back-to-back fresh processes on a machine whose page cache cannot hold a
  134 GB checkpoint, versus the judge's trial conditions. The verdict is stated against the registered
  242.2 s anchor as TASK.md requires, and both denominators are printed by the analysis; the conclusion is
  unchanged either way (0.005% vs 0.003%).
* **MPSGraph spans are gaps, not counter samples.** Their bounds are the end/start of the surrounding
  sampled encoders, so a span includes any true idle adjacent to that op. In the denoise step the residual
  unattributed idle is 0.014 ms, so the attribution is tight; in the VAE the 1160 spans tile the window
  with 0.968 ms (0.02%) left over.
* **`h3_gpu_sdpa` also runs on non-NVIDIA-style vendor graphs**: its classification as "attention" is by
  the census marker plus the op's role, not by a counter inside the graph. It is *not* a fusion target.
* The audio VAE decode (5.29 s wall, 136 MPSGraph convs) was left out of scope per TASK.md's deliverable;
  it is named here so the omission is explicit.
* **`python -m enginetailor.smoke` does not pass in this frozen venv, before or after this task**: the
  torch-dependent modules (43 imports) report `ModuleNotFoundError: No module named 'torch'` because
  `torch` is absent from the shared venv and is not in `smoke._OPTIONAL_DEPENDENCY_ROOTS`; exit code 2 on
  the pristine base and identically after the (reverted) patch. Installing it is forbidden in a worker, so
  this is reported, not worked around. The lane gate that this task does own —
  `python -m enginetailor.models.minimax_h3.smoke` — **PASSES before and after**
  (`SMOKE PASS: minimax_h3 lane cells=… vendored=67 deviations=1 capture=frozen`).

## 7. Skills, wiki pages, recipes consulted

* `skills/metal-profile-report/SKILL.md`, `skills/enginetailor-profiling/SKILL.md`,
  `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`) — read before designing the
  probe; the "one bounded probe, correctness oracle first, counter support checked before timing" rules
  are why the capability probe and the capture comparison came before any measurement.
* Metal KernelWiki: `mwiki query 'MTLCounterSampleBuffer timestamp stage boundary compute encoder
  per-dispatch GPU time' --limit 5` → pages **`wiki/runtime-measurement.md`** (the raw-counter-vs-nanoseconds
  rule and the two-point `sampleTimestamps()` correlation used in §1) and **`wiki/fusion.md`** (the
  "prove the overhead exists before fusing; a kernel-count drop is not a win" rule that this census is
  the prerequisite for). Also surfaced: `wiki/metal-profiling.md`.
* `recipe_ids` is empty in the compiled contract (`.task-contract.json` `policy.recipe_ids: []`), so no
  recipe outcome is classifiable; `recipe_outcomes:` is left empty rather than inventing ids.
* Campaign memory read first: `campaigns/minimax-h3-native-m5ultra/evidence/denoise-roofline.md` (the
  headroom citation and the reopen trigger this task was dispatched to price).

## 8. Artifacts (all untracked, orchestrator-owned)

| path | what |
|---|---|
| `runs/kernel-census-a/census.patch` | the complete instrumentation diff (1086 lines, vendor/h3c only) |
| `runs/kernel-census-a/patch_census.py` | re-applies that patch deterministically (and `git checkout --` reverts it) |
| `runs/kernel-census-a/run_census.py`, `run_sweep.py`, `analyze_census.py` | the three measurement steps |
| `runs/kernel-census-a/runs/census-r{1,2,3,4,5,6,7,8}/`, `off-r{1,2}/`, `sweep-*/` | per-run `record.json`, `census.json`, `frames/`, `mp4` |
| `runs/kernel-census-a/census-analysis.json` | the full machine-readable analysis |
| `runs/kernel-census-a/denoise-walls.json` | the six per-cell denoise walls + suite |
| `runs/kernel-census-a/probe/probe.m`, `probe2.m` | capability and counter-semantics probes |
| `runs/kernel-census-a/build-diag/` | the throwaway diagnostic build |

`git status --porcelain -- enginetailor/` is empty: `vendor/h3c` is restored to the dispatch base (HEAD =
the dispatch base, `change_class: measurement`, nothing committed).

TASK-DONE kernel-census-a
