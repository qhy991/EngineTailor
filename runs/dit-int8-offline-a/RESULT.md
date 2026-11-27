---
slug: dit-int8-offline-a
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_generate_s
metric_before: 338.11
metric_after: 264.93
metric_direction: lower
sla_target:
metric_level: L2
cell: 2
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: disk-cache-derived-read-only-tensors=HELD;affine-q4-dense-preparation-preserves-loader-cast=HELD;ane-program-cache-content-addressed-and-sealed=NOT_APPLICABLE
direction_id: dit-int8-offline-prep
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Offline quantization of the DiT qkv/out/fc1/fc2 to int8, loaded no-copy, cuts the exposed DiT load window from ~15 s to ~8 s per cell; full-tier judge trial 9 is ADMITTED at suite -21.64% with every run byte-identical, which is inc -6.20% over reference R (ledger trial 7).
direction_evidence: RESULT.md,runs/dit-int8-offline-a/evidence/full-trial-receipt.json,runs/dit-int8-offline-a/evidence/fast-trial-receipt.json,runs/dit-int8-offline-a/evidence/ledger-trials.csv
direction_reopen_trigger:
summary: Prepare the int8 DiT weights once with --enginetailor-prepare and map them at runtime; judge trial 9 ADMITTED, suite -21.64% (paired), all runs byte-identical, inc -6.20% over R.
---

# RESULT — dit-int8-offline-a (prepare the DiT int8 weights once)

**Verdict: WIN.** The judge's full-tier trial **9** (`dit-int8-offline-a-full-1`,
candidate `f0f3004859f9d11e3c927af76daad94d34038abb`) is **ADMITTED**, every
candidate run **byte-identical** to the frozen capture, suite **264.93 s vs paired
baseline 338.11 s = −21.64 %**. `python -m enginetailor.models.minimax_h3.gate_judge
--commit f0f30048…` prints **GATE PASS**. Increment over reference R (ledger trial 7,
`9b779bd1`): **inc = −6.20 %**, no cell ratio above +1.5 %.

## 1. Consumer census (default path, `dit_layers 50`, no `--use-slower-*`, no `H3_*`)

The block weight holder is the file-scope `h3_dit_block` (`h3_dit.c:32-49`): BF16
`qkv/out/fc1/fc2`; int8 `qkv_int8/out_int8/fc1_int8/fc2_int8`; scales
`qkv_scales/out_scales/fc1_scales/fc2_scales`.

- Loaded by `load_block` (`h3_dit.c:502-526`): `LOAD2(qkv, "attn.qkv_proj.weight",
  INNER*3, HIDDEN)` etc. Quantized by `quantize_block_mlp` (`h3_dit.c:692-720`),
  `quantize_block_qkv` (`h3_dit.c:722-740`), `quantize_block_attention_out`
  (`h3_dit.c:742-761`); each calls `h3_gpu_quantize_weight_int8`
  (`h3_gpu.m:2932-2939` → `h3_gpu_quantize_bf16_int8_rows`, `h3_gpu.m:2779-2822`).
- `load_core` (`h3_dit.c:1241…`) is the **only** caller of `load_block` /
  `quantize_block_*` for the 50 core blocks (`h3_dit.c:1257-1266`), reached from
  both the background core thread (`h3.c:687-710` → `h3_dit_core_start` →
  `load_core`) and the serial path (`load_dit` → `h3_dit_core_start`).
- On the default path `keep_bf16_{mlp,qkv,attention_out}` are 0, so
  `quantize_block_*` frees the BF16 tensors (`h3_dit.c:738, 759, 715-718`). The run
  path (`run_block`, `h3_dit.c:2007-2179`) then reads only the int8 and scales:
  qkv `h3_dit.c:2036`, attn-out `h3_dit.c:2072/2078`, MLP `h3_dit.c:2119-2128`. The
  BF16 `fc1/fc2` passed at `h3_dit.c:2124` are **NULL** (freed), so
  `h3_gpu_mlp_int8_bf16` takes its int8 FC1/FC2 branch — this is the code path taken
  today. **Conclusion: after load the default path reads only int8 + scales.**

So `load_core` re-reads 36.7 GiB of BF16 qkv/out/fc1/fc2 and re-quantizes it in every
process. That is the redundant recompute this task removes.

## 2. Lever and file format

`--enginetailor-prepare` now also calls `h3_dit_prepare_int8`
(`h3_dit_schedule.c`), which runs the **same** `h3_gpu_quantize_weight_int8` calls
with the same arguments over the mapped BF16 weights and writes one file per block.

- Name `h3_prep_int8_v1_b<NN>` (product name: no dot), written to `h3_prep_int8_v1_b<NN>_part`
  then `rename`d. One `h3_prep_adaln_*` set is still written unchanged in the same run.
- Header (`h3_prep_int8_header`, `h3_dit_schedule.c`): magic `H3INT8B1`, version,
  `header_bytes`, block index, matrix count, per-matrix `rows`/`columns`, int8 and
  scale payload offsets and byte counts, the **AdaLN model fingerprint** (sha256 of
  `config.json` + every shard JSON header + `time_embedder.proj_out.bias` +
  `blocks.0.adaln_proj.linear.bias`) and the **sha256 of `h3_shaders.metal`** (the
  quantizer kernel). Payloads are 16 KiB-aligned, so each one is page-aligned and can
  be handed to `newBufferWithBytesNoCopy` with zero delta.
- Matrices/shapes mirror `h3_dit.c`: qkv (INNER·3, HIDDEN), out (HIDDEN, INNER),
  fc1 (FFN·2, HIDDEN), fc2 (HIDDEN, FFN); INNER = 7168, HIDDEN = 5376, FFN = 14336.
- Per block 385 646 592 B; 50 blocks ≈ **20.83 GB (19.4 GiB)**, under the 40 GiB cap.

Runtime (`h3_dit.c` `load_core`): if the int8 flags are on, `h3_dit_int8_probe`
computes the fingerprint + shader digest once; per block `h3_dit_load_int8` validates
every header field and maps the eight payloads as zero-copy `MAP_PRIVATE` buffers
(`h3_gpu_tensor_map_region`, `h3_gpu.m`), assigning `qkv/out/fc1/fc2_{int8,scales}`
and calling `load_block_norms` only. It **skips loading the four BF16 matrices and
skips the quantize submits**; the BF16 pointers stay NULL exactly as default. When a
file is absent or any header field mismatches, it falls back to the stock path
unchanged. One `h3 diag: int8 weights prepared|quantized` line is printed.

## 3. Bit-equality and determinism

- **Bit-equality (diagnostic build, never submitted).** With `H3_INT8_PREP_VERIFY=1`
  the runtime re-quantized blocks 0, 24 and 49 in-process and compared to the mapped
  file bytes. All **12/12 comparisons** (4 matrices × 3 blocks) printed
  `int8 match scales match` (`runs/dit-int8-offline-a/diag/s1-verify/stderr.log`).
  That diagnostic function was removed before the commit; the submitted tree
  contains no verification code.
- **Determinism.** Prepare run twice with the artifacts deleted in between: all 54
  files identical (`sha256` per file equal). The judge repeated this independently —
  `prepare.status = "prepared"`, `bytes = 20834058560`, artifact sha256 equal across
  both runs in trials 8 and 9.
- **End-to-end.** Both judge trials report `all_exact: true`; every candidate run's
  frame and PCM sha256 equal the frozen capture.

## 4. Prepare cost (receipts)

| trial | status | wall_s | repeat_wall_s | bytes | peak footprint | max RSS |
|---|---|---:|---:|---:|---:|---:|
| 8 fast | prepared | 18.098 | 15.979 | 20 834 058 560 | 3.53 GB | 9.08 GB |
| 9 full | prepared | 24.008 | 14.573 | 20 834 058 560 | 3.53 GB | 9.32 GB |

Local runs: 17.6–26.5 s, peak memory footprint 2.77 GB, max RSS 16.5 GB. Well under
the 15 min/run and 40 GiB caps; peak is far under the 84 GB ceiling. The judge runs
prepare twice and requires byte-identical artifacts, which it got.

## 5. Worker A/B (isolates the lever, same binary)

`runs/dit-int8-offline-a/ab/`, cell `s1-establish`, order **A B B A** (A = int8 files
absent → in-process quantize; B = present → mapped):

| order | arm | real_s | diag |
|---|---|---:|---|
| 0 | A | 46.72 | quantized |
| 1 | B | 41.34 | prepared |
| 2 | B | 38.13 | prepared |
| 3 | A | 44.86 | quantized |

Arm A median 45.79 s, arm B median 39.74 s → **≈ 6.1 s / 13 % per cell**, same
frames sha256 in all four runs. The `--profile` DiT load window falls from
16.98/14.88 s (A) to 8.65/7.64 s (B): the prepared path removes 7–9 s of load. Absolute
local numbers are colder than the judge's (which warms up first and pairs arms), so
the judge is the authority.

## 6. Judge trials — per-cell pair-0 / pair-1 and baseline drift

Full trial 9, candidate `f0f30048`, order pair-0 = candidate→baseline, pair-1 =
baseline→candidate (`runs` in the receipt):

| cell | cand pair-0 | cand pair-1 | base pair-0 | base pair-1 | cand median | base median | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 28.30 | 31.31 | 40.68 | 42.81 | 29.805 | 41.745 | −28.60 % |
| s2-conflict | 38.57 | 38.92 | 50.18 | 50.94 | 38.745 | 50.560 | −23.37 % |
| s3-intervene | 38.61 | 38.75 | 50.40 | 50.55 | 38.680 | 50.475 | −23.37 % |
| s4-water | 80.01 | 81.49 | 93.65 | 94.94 | 80.750 | 94.295 | −14.36 % |
| s5-realize | 38.47 | 38.29 | 50.11 | 51.00 | 38.380 | 50.555 | −24.08 % |
| s6-night | 38.53 | 38.61 | 50.37 | 50.59 | 38.570 | 50.480 | −23.59 % |
| **suite** | | | | | **264.93** | **338.11** | **−21.64 %** |

The order effect here is small and s1-only (pair-0 28.30 vs pair-1 31.31); every other
cell's two candidate runs agree to <0.5 %. Unlike trial 4, a prepared candidate no
longer faults the whole DiT set after another candidate run, because its resident
weight set is 19 GiB, not 62 GiB.

`baseline_vs_reference` — trial 9: s1 −3.56 %, s2 −2.05 %, s3 −1.38 %, s4 −1.43 %,
s5 −1.18 %, s6 −1.24 %; trial 8: s1 −2.81 %, s3 −1.99 %, s4 −1.13 %. Every baseline
cell is **faster** than the trial-1 reference (never more than 1.5 % slower), so the
19 GiB of int8 artifacts next to the BF16 reads did not tax the baseline arm.

Fast trial 8 (screen, 1 pair): s1 30.09 (−28.48 %), s3 38.035 (−24.17 %),
s4 80.84 (−14.53 %), suite 148.965 (−20.26 %); all exact, prepared. Its three cells
are 2.9–14.0 % better than R's same cells (trial 6: 34.975 / 40.645 / 83.225), which
is the pre-registered condition to run full.

## 7. Increment over reference R (ledger trial 7, `9b779bd1`)

- **inc = (1 + s_cand) / (1 + s_R) − 1 = (1 − 0.216438) / (1 − 0.164610) − 1 = −6.204 %** (rule: ≤ −0.5 %).
- Per-cell ratio (candidate median / R median): s1 **−14.08 %**, s2 −6.67 %, s3
  −6.52 %, s4 −4.66 %, s5 −7.00 %, s6 −6.85 % (rule: every cell ≤ +1.5 %).
- Suite directly: 264.93 vs 284.96 = **−7.03 %**.
- The candidate's own full trial is ADMITTED.

All three increment conditions hold.

## 8. Exact commit, skills, wiki, recipes

- Commit **`f0f3004859f9d11e3c927af76daad94d34038abb`** on `task/dit-int8-offline-a`
  (base `509745d5`); source digest `c82a33402f844a37b6ac5b3f52257fa5e82041767952e44cf8d7c92ebc1ef6cd`,
  binary sha256 `de53dacb7ab18d14dae0118bc9c0bde2db3beaeb06611a08c93f66df1cc10bb2`.
  Edited only files in `source_change_paths`; no new file; the Makefile, tests,
  evaluators and reference store are untouched (`enginetailor.smoke` → `SMOKE PASS`).
- Skills read and applied: `skills/enginetailor-profiling/SKILL.md` (altitude ladder;
  the bottleneck is a fixed load phase, not a kernel), `skills/enginetailor-measurement-design/SKILL.md`
  with `references/metal.md` (one timed unit = the whole fresh-process cell;
  paired AB/BA; warm-up belongs to the judge; hold the Metal lock),
  `skills/metal-profile-report/SKILL.md` (stage-split evidence from `--profile`).
- Metal KernelWiki (`mwiki query`): `metal-tensors` (TensorOps/quantization
  candidates), `mlx-cache-persistence` ("reading a saved tensor back is not the same
  as being able to continue" — the reason the file is keyed on the checkpoint
  fingerprint *and* the shader digest), `fusion` (submission overhead), `metal-profiling`.
  No page covers `newBufferWithBytesNoCopy`/mmap residency directly; the mapping
  mirrors the existing BF16 zero-copy loader in `h3_gpu.m`.
- Recipes: `disk-cache-derived-read-only-tensors` **HELD** (a hit is bit-identical by
  construction — 12/12 byte-equal tensors and every run exact; the key names the
  weight pin and the format version, as the recipe requires);
  `affine-q4-dense-preparation-preserves-loader-cast` **HELD** for its actionable
  claim (offline preparation that runs the loader's own decode/quantize is safe and
  load-bearing; here the resident weights are int8, not BF16, so the "BF16 cast"
  clause is the analogue, not literal); `ane-program-cache-content-addressed-and-sealed`
  **NOT_APPLICABLE** (no ANE in this lane).

## 9. Verdict and what would reopen a STOP

**WIN.** ADMITTED full-tier judge trial 9, every candidate run byte-identical,
suite −21.64 % (≥ 5 % bar), no cell regressed beyond `noise.cell`, GATE PASS, inc
−6.20 % over R. The change is emitted only by `--enginetailor-prepare` and is inert
without the artifacts, so the tip default path is unchanged for a candidate that does
not prepare; the campaign judge prepares every candidate, so this is the judged
production path.

Falsifiers checked: no run inexact; the artifacts are bit-equal to the in-process
quantizer (blocks 0/24/49); prepare is deterministic; the worker A/B shows 6.1 s per
cell (> 2 s); inc = −6.20 % ≤ −0.5 %.

Reopen only if a later candidate that also prepares a *different* quantizer (a new
`h3_shaders.metal` sha256) regresses, or if a production run shows the 19 GiB int8
read set does not stay resident (the `baseline_vs_reference` guard is the early
signal). A STOP here would need a run that is not byte-identical or a cell ratio
above +1.5 % against R.

TASK-DONE dit-int8-offline-a
