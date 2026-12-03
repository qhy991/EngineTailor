---
slug: ane-vae-derisk-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: episode_throughput_gain_pct
metric_before: 0
metric_after: 3.5
metric_direction: higher
metric_level: L2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: ane-offload-needs-independent-gpu-work=HELD;ane-offload-marginal-trade-and-engine-contention=HELD;ane-gpu-unit-pricing-shape-regime-flips=HELD;ane-resident-mlp-gain-needs-unified-memory-headroom=NOT_APPLICABLE
direction_id: episode-ane-vae-pipeline
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "The PLAN's Signature item 1 does not survive measurement. E1: ff2 (K=8192) at T=128 is NOT on the Neural Engine under the `linear` lowering (MLComputePlan places ios18.linear on MLCPUComputeDevice, 4.04 ms/call) and it takes the whole 134 MB decoder-block program to the CPU with it; the same shape IS 100% on the ANE as a 1x1 conv (0.96 ms) and program size is not the cliff (a 268 MB all-K<=4096 chain stays on the ANE). E2: with the real decoder op mix on the ANE and the cotest MPP GEMM on the GPU, chi_GPU = -0.36% (1 ANE process) and -1.12% (2 ANE processes) against a 0.21% A/A floor - chi ~ 0 holds. E3: offloading the video VAE decoder to the ANE (all of it hidden) gives +3.5% episode throughput on the default path (range +3.2..+3.9%) and +1.66% under --use-bf16-vae + --core-reuse=2, not +10-15%; the DiT denoise is 86.5% of m4 / 95.4% of p362 and the chained last-frame dependency keeps a decoder chunk of shots 3 and 5 on the critical path."
direction_evidence: RESULT.md,runs/ane-vae-derisk-a/results.json,runs/ane-vae-derisk-a/results_conv.json,runs/ane-vae-derisk-a/episode.json,runs/ane-vae-derisk-a/contention_gemm.json
direction_reopen_trigger: "A measured per-op ANE decoder rate that beats the GPU decoder per pass (ANE >= 1 TF/s effective at the block level on this box), or an engine route that runs the K=8192 ff2 and the whole block on the ANE at <= 205 ms/pass (the BF16-vae GPU pass), or an episode-level measurement showing the DiT shrunk >= 2.2x so the decode share exceeds 10%."
summary: "Read-only de-risk of the episode-level GPU+dual-ANE VAE pipeline: chi_GPU for the real decoder op mix is -0.36% (1 ANE) / -1.12% (2 ANE) vs a 0.21% A/A floor, every real decoder shape fits the <=32 MB / T=128 sweet spot ONLY under the 1x1-conv lowering (the `linear` lowering sends K=8192 ff2 to the CPU), and the whole episode gain from hiding the VAE decode is +3.5% (default) / +1.66% (bf16-vae + core-reuse=2), so the PLAN's +10-15% does not survive. No engine change, no h3 run, no judge request."
---

# RESULT ane-vae-derisk-a — de-risk the episode-level GPU (DiT) + dual-ANE video VAE pipeline

**Read-only measurement (`change_class: measurement`, `integration_policy: archive_only`).** No source
under `enginetailor/` (vendored `h3c` included) was touched, no `h3` model run was made, no judge trial
or tier was requested, and no episode runner was built. `git status --porcelain -- enginetailor/` is
empty; `source_change_paths` is empty and this branch commits nothing. `runs/**` and this file are
untracked runtime artifacts.

**Verdict: STOP** — the TASK-declared terminal verdict for a read-only measurement. `gate: FAIL` is the
declared front-matter value because there is no candidate to run the gate on (`win_bar_met: false`,
`default_on: false`, no judge request).

## 0. Owner answer (first)

1. **Does χ ≈ 0 hold for the real VAE op mix, with 1 and 2 ANE processes?**
   **Yes on the compute arm.** GPU (cotest MPP `mpp_f16_128x64_k32_4`, 8192³ f16)
   alone = 122.17 TF/s; with one ANE helper running the real decoder-block op mix = 121.73 TF/s
   (**χ_GPU = −0.36%**); with two ANE processes = 120.78 TF/s (**χ_GPU = −1.12%**). The A/A floor
   (GPU alone vs GPU alone) is **0.21%**, so 1-process χ is inside the floor and 2-process χ is a
   small real cost, still inside the task's −1.5% anchor. The bandwidth arm **did not reproduce a
   clean measurement** in this harness (see §3) and carries no χ claim.
2. **Does every op fit the ≤ 32 MB / T = 128 sweet spot, and does the block program cross the cliff?**
   **Fit: yes, in the ANE form; no, in the form the PLAN asserts.** Under the `linear` lowering the
   K=8192 `ff2` (8192×2048, 33.6 MB) is placed on **MLCPUComputeDevice** at T=128, and it drags the
   whole 134 MB decoder-block program to the CPU. Under the **1×1-conv lowering every real shape is
   100% on the Neural Engine**, including `ff2` (0.96 ms) and the 134 MB block (1.383 ms). Program
   size is **not** the cliff: a 268 MB all-K≤4096 program stays on the ANE. The PLAN's "every real-shape
   linear program at T=128 is 100% on the NE" and "the block program crosses the 128 MB cliff" are both
   **refuted as stated**; the real cliff is the **K=8192 `linear` op**, removable by lowering it as a
   conv or splitting K.
3. **Does the +10-15% episode-throughput claim survive?**
   **No.** Hiding the whole video VAE decoder on the ANE is worth **+3.5%** episode throughput on the
   default path (band +3.2%..+3.9%), and **+1.66%** under the admitted `--use-bf16-vae` +
   `--core-reuse=2` (band +1.5%..+1.8%). The DiT denoise is 86.5% of the m4 process and 95.4% of p362,
   and the chained `anchor-s3-last` / `anchor-s5-last` dependency keeps a decoder chunk of shots 3 and 5
   on the GPU critical path. **Reaching +10% needs the DiT itself reduced ≈ 2.2×** (sparse/int8
   attention), not the VAE offloaded.
4. **What would an episode runner still need?** Two ANE helper processes with shared IOSurface/IPC;
   a compiled-program cache and residency (36 blocks × 134 MB = 4.8 GB fp16, beside the DiT's 20–24 GB
   against the 84 GB cap); an FP16-ANE decode quality review pack (owner review — FP16 differs from the
   FP32 default and BF16); relaxed `h3c` single-process sandbox rules; last-chunk-first GPU decode at
   the 3→4 and 5→6 boundaries; and an episode-level timing protocol. Named, not built.

## 1. Evidence — what was measured, and the top shares

Inputs: the real decoder op table is `runs/vae-decode-ceiling-a/RESULT.md` §3 (`run_block`,
`h3_video_vae.c:591-623`: 36 blocks × {qkv, out, ff1, ff2, sdpa} + 1 `proj_out` per pass, 145 linears
per pass, 90 passes at m4 / 315 at p362, rows = 2805); the stage split and the two-term fit are
`campaigns/minimax-h3-native-m5ultra-stage2/evidence/m4-kernel-census-a/worker-RESULT.md` §1c/§3
(m4 549.17 s: denoise 474.93 s = 86.5%, video VAE decoder 58.21 s = 10.6%; p362 4711.57 s, denoise
4495.83 s, decoder 190.65 s = 4.0%); the ANE protocol is the apple-ane skill.

The relevant wall share is the **video VAE decoder: 10.6% at m4, 4.0% at p362**; the DiT denoise,
not the VAE, is the process. The VAE's own MPSGraph linears run at 21.5–28.4 TF/s FP32 (0.755–0.997 of
the measured FP32 peak), so the only VAE lever with size is precision/placement, not tuning.

Scripts (all under `runs/ane-vae-derisk-a/probe/`, all run under
`python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock -- …`):
`ane_shapes.py` (linear layout), `ane_disamb.py` (the placement disambiguation),
`ane_conv.py` (conv layout), `episode.py` (Part 2 arithmetic), `cotest_vae.swift` +
`contention.py` (Part 1c). Per-run logs in `runs/ane-vae-derisk-a/logs/`. ANE programs use **random
FP16 weights** — timing and placement only, no accuracy claim.

## 2. Per-shape table (Part 1a/1b/1c, T = 128, 1×1-conv lowering, ANE-formed)

Core ML time = `last_predict_duration_in_nano_seconds` median of 30 calls, ANE warmed immediately
before every timed call (L44). "ANE ms/pass" = 22 calls × coreml ms (⌈2805/128⌉ = 22 rows-chunks per
2805-row pass). GPU BF16 is a **same-run** MLX BF16 matmul at M = 2805 (see note).

| shape | K × N | weight MB | placement | ANE coreml ms | ANE TF/s | ANE ms/pass | GPU BF16 same-run TF/s |
|---|---|---:|---|---:|---:|---:|---:|
| `qkv` | 2048×6144 | 25.2 | ANE | 0.4410 | 7.30 | 9.70 | 90.6 |
| `out` | 2048×2048 | 8.4 | ANE | 0.2639 | 4.07 | 5.81 | 49.6 |
| `ff2` | 8192×2048 | 33.6 | ANE (conv) | 0.9618 | 4.47 | 21.16 | 87.9 |
| `ff1` split a | 2048×8192 | 33.6 | ANE | 0.4397 | 9.77 | 9.67 | 92.4 |
| `ff1` split b | 2048×8192 | 33.6 | ANE | 0.4936 | 8.70 | 10.86 | 93.1 |
| `proj_out` | 2048×3072 | 12.6 | ANE | 0.3010 | 5.35 | 6.62 | 68.4 |
| **block** (5 linears) | — | 134.2 | **ANE** | 1.3830 | — | 30.43 (=1 block × 22 chunks) | — |

- **Decoder pass on the ANE:** 36 × 22 × 1.3830 ms = **1095.5 ms/pass** as one-block-per-program
  chains, or 22 × [36×(0.4410+0.2639+0.9618+0.4397+0.4936) + 0.3010] = **2065.8 ms/pass** as separate
  single-op programs. Both are far above the **226.5 ms/pass** the same decoder costs on the GPU in
  BF16 (36 × 5.699 ms + 0.465 ≈ 205.6 ms/pass measured per op), i.e. the ANE decode is ~5× **slower**
  than the BF16 GPU decode and only pays off when hidden.
- **GPU BF16 note.** The requested same-run reference is BF16 MPSGraph/MPS at M = 2805. This box's
  shared venv has no torch and no MPSGraph binding, so the same-run reference here is MLX BF16
  (`mx.array @ mx.array`); the engine's actual `--use-bf16-vae` route is MPSGraph BF16, measured at
  rows = 2805 in `runs/vae-decode-ceiling-a/RESULT.md` §3 (t16): qkv 59.6 TF/s, out 32.8, ff1 95.9,
  ff2 96.7, proj_out 75.6, sdpa 57.7 (per-op FLOP/ms at M=2805). The cited MPSGraph numbers are the
  engine-path cross-check; the MLX numbers are the same-run check. Both agree the GPU is far ahead of
  the ANE on these shapes.
- **T sweep (linear layout, checked):** T=64/128/256 for qkv and ff1 show T=128 best for `out`-class
  shapes; `qkv` is better at T=256 (9.44 vs 8.40 TF/s) and `ff2` is better at T=64 — the T=128 regime
  is the REPORT's flat regime, not a strict optimum on every shape. No accuracy claim.

### 2b. Placement cliff — the disambiguation (E1)

`ane_disamb.py`, MLComputePlan per op:

| variant | weight MB | on NE | device | coreml ms |
|---|---:|---|---|---:|
| `linear` K=2048×N=2048 | 8.4 | yes | MLNeuralEngineComputeDevice | 0.264 |
| `linear` K=4096×N=2048 | 16.8 | yes | MLNeuralEngineComputeDevice | 0.409 |
| **`linear` K=8192×N=2048 (ff2)** | 33.6 | **no** | **MLCPUComputeDevice** | 4.038 |
| **conv** K=8192×N=2048 (same shape) | 33.6 | **yes** | MLNeuralEngineComputeDevice | 0.928 |
| conv K=8192 split into 2×K4096 + add | 33.6 | yes | MLNeuralEngineComputeDevice | 0.698 |
| chain 4 × (4096²) | 134.2 | yes | MLNeuralEngineComputeDevice | 1.213 |
| chain 8 × (4096²) | 268.4 | yes | MLNeuralEngineComputeDevice | 2.104 |
| chain 5 with a split collapse, all K≤2048 | 25.2 | yes | MLNeuralEngineComputeDevice | 0.384 |
| `linear` block (qkv/out/ff1/ff2) | 134.2 | **no** | **MLCPUComputeDevice** | 16.50 |

**The cliff is the K=8192 `linear` op, not program size.** It is removed by (a) the 1×1-conv lowering
(0.93 ms), or (b) splitting K into ≤4096 convs and adding (0.70 ms). This is the actionable E1 result
for any ANE decoder port.

## 3. Contention table (Part 1c)

Fixed ≥ 10 s windows (12.0 s), 3 repeats per cell, all workers warmed and released on a common epoch;
ANE side = the real decoder-block op mix (134 MB, one block per predict) in one and in two **separate**
processes; GPU side = the cotest kernels (`mpp_f16_128x64_k32_4` and `bw_read`).
`chi_GPU = GPU rate with ANE / GPU rate alone − 1`.

| arm | ANE procs | GPU alone | GPU with ANE | χ_GPU | A/A floor | ANE TF/s (per proc) | swap |
|---|---:|---:|---:|---:|---:|---:|---|
| gemm (compute) | 0 | 122.17 TF/s | — | — | 0.21% | — | 4936.69 → 4936.69 MB |
| gemm (compute) | 1 | — | 121.73 TF/s | **−0.36%** | 0.21% | 11.47 | unchanged |
| gemm (compute) | 2 | — | 120.78 TF/s | **−1.12%** | 0.21% | 11.55 ×2 = 23.1 | unchanged |
| bw (bandwidth) | 0 | 349.31 GB/s | — | — | 2.84% | — | 4936.69 → 4936.69 MB |
| bw (bandwidth) | 1 | — | 489.8 GB/s | **+40.3%** | 2.84% | 8.86 | unchanged |
| bw (bandwidth) | 2 | — | 645.1 GB/s | **+85.3%** | 2.84% | 10.0 ×2 = 20.1 | unchanged |

**χ ≈ 0 holds for the real VAE op mix on the compute arm, with 1 process (−0.36%, inside the A/A
floor) and with 2 processes (−1.12%, a real but small cost, inside the −1.5% anchor).** The ANE rate
is 11.47 TF/s per process (23.1 TF/s for two), reproduced to ±0.1% across repeats.

**The bandwidth arm is inconclusive in this harness and carries no χ claim.** Three defects are on the
record: (i) its A/A floor is 2.84%, 13× the compute arm's, so window noise already swamps any effect;
(ii) the GPU rate **rose** with ANE load (+40%, +85%), which is not a plausible contention sign — the
most likely explanation is a **power/clock-state ordering artifact** (the alone windows were always
measured first); and (iii) the harness's absolute rate (349 GB/s) is 3× below the m5-probe's 1068 GB/s
for the same `bw_read` kernel, so the GPU-side invocation is not faithful. The m5-probe's −12.6%
(bandwidth zero-sum) remains the prior for a bandwidth-bound GPU arm, unrefuted but not re-measured
here.

## 4. Episode table (Part 2 — arithmetic on cited shares; forecasts labelled)

Episode = 1×243 + 5×362 (s1 = 243 frames, s2..s6 = 362), all 1344×768, 20 steps. Chained conditioning:
`s4.first_frame = anchor-s3-last`, `s6.first_frame = anchor-s5-last`; s2/s3/s5 use the separate
22-frame anchor recipes `ref-lin`/`ref-shen` (**not part of the episode wall** below; they are separate
t2v generations — if run in-line they add 6 × (22-frame t2v) to the prologue).

Per-shot components (seconds). Denoise = 20 × [rest(N) + 50 × SDPA_ms(N)] with rest fit
`0.195603·N − 43.852` ms and SDPA from the sweep; decoder = passes × 608.85 ms (FP32 MPSGraph) or
205.62 ms (BF16), + glue; encoders/Qwen/DiT-load per shot; audio VAE scales with frames.

| shot | frames | qwen text | qwen vision | VAE enc | DiT load | **denoise** | **VAE dec (FP32)** | audio VAE | shot total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 243 | 4.32 | 3.88 | 8.60 | 9.23 | 2079.8* | 133.2* | 12.6* | 2251.6* |
| 2–6 (each) | 362 | 4.32 | 3.88 | 8.60 | 9.23 | 4347.8* | 194.0* | 18.7* | 4586.6* |

`*` = forecast for 243 (latent_t 72, N 75674, 210 passes) and for the m4-stage p362 rows scaled to
362; p362 denoise is measured (4495.83 s) and the fit gives 217.4 s/step (−3.3% vs the measured
224.79 s/step — inside the census's own ±10% validity). Decoder at p362 is measured 190.65 s. Total
default-path baseline (GPU-serial all stages) = **25213.9 s**.

| path | baseline (s) | pipelined with ANE decode (s) | **gain** | hideable decode (s) | critical-path penalty (s) |
|---|---:|---:|---:|---:|---:|
| **default** | 25213.9 | 24362.1 | **+3.5%** | 1086.8 | 1682.6 (2 chained chunks + drain + 2-ANE χ) |
| **`--use-bf16-vae` + `--core-reuse=2`** | 15133.2 | 14886.1 | **+1.66%** | 367.0 | 958.6 |

- **Critical path.** Shot k's DiT needs the last frame of shot k−1 for shots 4 and 6, so one decoder
  chunk (15 passes) of shots 3 and 5 stays on the GPU critical path; shot 6's decode is the drain
  (nothing left to hide behind). The "whole decode on the critical path" variant is the no-offload arm
  (gain 0 by construction); the "last chunk first on GPU, rest on ANE" variant is the central estimate.
- **Uncertainty.** Band = ±10% on the 243-frame forecast and the chained-chunk penalty:
  default **+3.2% .. +3.9%**, opt-in **+1.5% .. +1.8%**. The A/A χ floor (0.21%, and −1.12% at 2 ANE)
  is inside the central estimate.
- **The hideable share shrinks as the DiT shrinks.** `--core-reuse=2` cuts the baseline to 60% but also
  cuts the decoder you hide behind it, so the episode gain falls from +3.5% to +1.66% — offloading the
  VAE is *less* valuable once the DiT is faster.

**Verdict on the PLAN claim.** **+10-15% does not survive** under either path. To reach +10% the
hideable share must be ≥10% of the baseline, i.e. the DiT denoise must fall from ~21.8 ks to ≤ ~9 ks —
a **≈2.2× DiT reduction** (sparse/int8 attention, tracks B/C1), which VAE placement cannot supply.

## 5. Files and hygiene

Deliverables: `runs/ane-vae-derisk-a/results.json` (Part 1, linear layout),
`results_conv.json` (Part 1, ANE conv form), `contention_gemm.json` / `contention_bw.json` (Part 1c),
`episode.json` (Part 2), probe sources/scripts under `probe/`, per-run logs under `logs/`.

**Hygiene (done and verified).** Before cleanup every `.mlpackage` weight blob over 1 MiB was hashed
and sized into `runs/ane-vae-derisk-a/bigfiles-manifest.txt` (33 blobs, 8.4 MB–268.4 MB; e.g.
`45f26585…9009 268444288 ane-cache2/chain8_K4096.mlpackage/…/weight.bin`). Then every `.mlpackage` /
`.mlmodelc`, the compiled `cotest_vae` binary and the TMPDIR contents were deleted. Verified:

```
$ find runs/ane-vae-derisk-a -type f -size +1M
(empty)
$ du -sh runs/ane-vae-derisk-a
336K
$ git status --porcelain -- enginetailor/
(empty)
```

**Smoke.** `python -m enginetailor.smoke` exits 1 on this box because the frozen shared venv has **no
torch**: `enginetailor/smoke.py` `_check_ops()` imports `enginetailor.ops.registry` → `harness.py:34
import torch` → `ModuleNotFoundError`, which is raised outside the per-variant try and aborts the run.
This is a pre-existing environment limitation (no package installs are permitted), it is task-invariant,
and it is unrelated to this read-only task — no file under `enginetailor/` was modified (git status
empty). The TASK's own "SMOKE PASS" cannot be produced on this box.

## 6. Recipes and knowledge

- `ane-offload-needs-independent-gpu-work` = **HELD** — the `anchor-s3-last` / `anchor-s5-last`
  chain makes shots 3→4 and 5→6 dependent, so a decoder window inside that chain is worth less
  (Part 2 prices exactly that: 2 chained chunks of 15 passes stay on the critical path).
- `ane-offload-marginal-trade-and-engine-contention` = **HELD** — the ANE decoder is ~5× slower per
  pass than the BF16 GPU decoder, so the trade is marginal and only pays when hidden; χ_GPU stays at
  −0.36%/−1.12% vs a 0.21% A/A floor, so contention is not the limiter — the trade is.
- `ane-gpu-unit-pricing-shape-regime-flips` = **HELD** — a measured shape-regime flip: K=8192 is CPU
  under `linear` and ANE under `conv` (4.04 ms vs 0.93 ms), the whole-block program flips with it.
- `ane-resident-mlp-gain-needs-unified-memory-headroom` = **NOT_APPLICABLE** — no residency or
  memory-headroom measurement was taken (no runner built); the 134 MB block's ANE residency is
  observed, and the 36-block (4.8 GB) residency need is named in §0.4, not measured.

Skills used: `apple-ane` (`SKILL.md`, `references/lessons.md` L44/L48, `references/protocol.md`;
the `ane_probe.py` / `gpu_ane_overlap.py` scripts as the MIL/contention starting point),
`skills/enginetailor-measurement-design/SKILL.md`, `skills/metal-profile-report/SKILL.md`. No
Metal KernelWiki page matched (the symptom is ANE placement, not a GPU kernel); no page id cited.

## 7. Lesson entry (ledger format)

- **id:** ane-vae-derisk-a-placement-cliff
- **chip / OS:** Apple M5 Ultra (`applegpu_g17d`) / macOS 27.0 (26A425), coremltools 9.0
- **date:** 2026-12-03
- **claim:** a K=8192 reduction is placed on the CPU at T=128 under coremltools' `ios18.linear`
  lowering, independent of weight size (33.6 MB here), and it takes any program containing it to the
  CPU; the same shape is 100% on the ANE as a 1×1 conv; program size up to 268 MB is not a cliff.
- **numbers:** linear K=8192×N=2048 T=128 → MLCPUComputeDevice, 4.038 ms; conv same shape → ANE,
  0.928 ms; conv split 2×K4096+add → ANE, 0.698 ms; chain 4×4096² (134 MB) → ANE 1.213 ms; chain
  8×4096² (268 MB) → ANE 2.104 ms; `linear` block (134 MB, contains ff2) → CPU 16.50 ms.
- **status:** measured, single box, single coremltools 9.0; random FP16 weights.
- **receipt:** `runs/ane-vae-derisk-a/probe/disamb.json`, `runs/ane-vae-derisk-a/logs/ane_disamb.log`.
- **what would overturn it:** a coremltools/MIL version whose `linear` lowering keeps K=8192 on the ANE,
  or an ANE cost model that changes the T=128 threshold; both would be checked by re-running
  `ane_disamb.py`.

## 8. Correspondence to the campaign OBJECTIVE

This task tests OBJECTIVE Track A1 (`--use-bf16-vae`) / the PLAN's "Signature Apple Silicon Roadmap"
item 1 only. It does **not** touch tracks B/C1/C2 (sparse attention, adaptive caching), which the §4
verdict names as the actual route to +10%. No candidate was built, no flag was changed, no preset was
opened, and no sparse-attention work was reopened.

TASK-DONE ane-vae-derisk-a
