---
slug: minicpm-ane-prefill-gemm-probe
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1506.17
metric_after: 1506.17
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-prefill-gemm-probe
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: A fused FP16 Core ML program puts every MiniCPM5 prefill-MLP op on the ANE and beats MLX BF16 per call at T>=512, but replacing all 42 layers fails gate v2 numerics (retrieve-en-exception 1.074x RMS budget), while the split arm that passes numerics is not faster than the GPU and loses on the short tool prompts.
direction_evidence: RESULT.md,runs/minicpm-ane-prefill-gemm-probe/stage3-screens/s1.json,runs/minicpm-ane-prefill-gemm-probe/stage3-screens/s2.json,runs/minicpm-ane-prefill-gemm-probe/stage4-ttft/ttft.json,runs/minicpm-ane-prefill-gemm-probe/stage6-pricing/pricing.json,runs/minicpm-ane-prefill-gemm-probe/stage7-qualify/negative-control.log,runs/minicpm-ane-prefill-gemm-probe/semantic/receipt.json,runs/minicpm-ane-prefill-gemm-probe/bench/bench.log
direction_reopen_trigger:
summary: MiniCPM5 prefill MLPs run fully on the M4 ANE in FP16 and are 0.49-0.62x the GPU MLP wall per call at T>=512, but the all-layer fused in-engine screen fails one gate v2 case, the numerically clean split arm is slower than the GPU, and no uncontended TTFT or equal-category gain was measured; gate PASS on the unchanged HEAD.
---

# RESULT — MiniCPM5 prefill MLPs on the M4 ANE (read-only diagnostic)

Slug `minicpm-ane-prefill-gemm-probe`; direction `minicpm-ane-prefill-gemm-probe`; cell
`minicpm5-m4-agent-v1`; phase `ttft`; change class `measurement` (no source edit, zero
commits). HEAD == `.task-base` == `5f38bc4e8ba8a8874a41ec8827ffa0105192a57a`; tracked tree
clean before and after; `python -m enginetailor.smoke` PASS at stage 0.

Host: Apple M4, 16 GiB unified memory, macOS 27.0 (Darwin 27.0.0), `/System/Volumes/Data`
free 100 GiB at stage 0 and 88 GiB at stage 3 S2. Interpreter
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv` (CPython 3.13.3, immutable —
nothing installed or upgraded); `coremltools` 9.0, `mlx` 0.31.2, `mlx-lm` 0.31.3, `numpy`
2.4.3, `torch` 2.12.1, `transformers` 5.4.0; all 45 pins of
`targets/minicpm5-2b-m4-bf16-agent-v1/environment-ane.lock` match (`mismatches: {}`,
`missing: []`). Model `openbmb/MiniCPM5-2B` at
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`; oracle tensors at
`~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors` (226,131,376 B).

Every device stage ran as its own process under
`orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock`; the lock was
never nested; no Core ML or MLX process stayed alive between stages. Compiled Core ML
packages live **outside** `runs/` at
`/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/minicpm-ane-prefill-gemm-probe-cache`
(166 `.mlpackage` directories, 8,457,881,928 B = 7.88 GiB at the end). Largest file under
`runs/minicpm-ane-prefill-gemm-probe/` is 335,625 B (`semantic/pairs.json`), far below the
50 MB rule. Core ML build/load UTC windows for every process are in
`runs/minicpm-ane-prefill-gemm-probe/build-windows.json` (643 windows; processes
`stage2-unit`, `stage3-s1-smoke`, `stage3-s1`, `stage3-s2-smoke`, `stage3-s2`,
`stage4-ttft`) because `log show` is denied in this sandbox.

Scripts (task-owned, under `runs/minicpm-ane-prefill-gemm-probe/scripts/`):
`preflight.py`, `capture_activations.py`, `ane_mlp_lib.py`, `fused_mlp_unit.py`,
`s0_fp16_screen.py`, `s1_fused_screen.py`, `s2_split_screen.py` (this turn),
`ttft_screen.py` (this turn), `pricing.py` (this turn). All imports are of existing engine
functions; no oracle, gate, anchor, engine or tracked file was modified.

## Stage 0 — CPU preflight: PASS

`stage0-preflight/preflight.json`: Python 3.13.3 at the inherited venv; 45/45 environment
pins match; HEAD == `.task-base`; `git status --porcelain --untracked-files=no` empty;
smoke returncode 0 (`SMOKE PASS`); lock check `-- true` returncode 0; oracle and anchor
inputs present. Host: free 100 GiB, swap used 619.88 MB, 1-min load 2.69-2.96 (< 4.0, not
contended), thermal pressure unchanged.

## Stage 1 — real activation capture: COMPLETE

`stage1-activations/stats.json` (one MLX process). Engine `Engine(snapshot,
variant="candidate")`, BF16 weights only, run-time class swap on every `layer.mlp` (no
source edit). Prompts are the suite's own token ids, fresh KV: retrieve-en-exception 2029,
tool-zh-search 342, history-en-plan 168 tokens; prefill top-1 equals the frozen reference
on all three (`all_top1_match: true`). Stats for all 42 layers × 3 prompts (RMS and
max|x| of MLP input, gate, up, down input, MLP output). Ranges:

| tensor | RMS min / median / max | max&#124;x&#124; min / median / max |
|---|---|---|
| MLP input | 0.155 / 0.561 / 0.952 | 2.86 / 4.13 / 69.0 |
| gate out | 0.144 / 0.602 / 1.175 | 2.39 / 6.36 / 60.75 |
| up out | 0.139 / 0.493 / 1.358 | 2.75 / 6.38 / 69.5 |
| down input | 0.0220 / 0.134 / 4.168 | 3.08 / 14.53 / 4224.0 |
| MLP output | 0.0483 / 0.236 / 8.024 | 5.22 / 18.25 / 4512.0 |

Power-of-two scales (largest 2^s, s ≤ 8, with max·2^s ≤ 16384, per layer and tensor, from
these maxima; full table in `stats.json scales`): MLP input s=8 for layers 0-40, s=7 for
layer 41; down input s=8 for most layers, s=1 layer 7 (outlier max 4224), s=4 layers 40/41,
s=6 layers 1/8, s=7 layer 22. Captured layer inputs {0,1,20,41} of the 2029-token prompt
saved as BF16 bits under `$TMPDIR/minicpm-ane-capture-e1_15ul9/` (33,243,648 B, outside
`runs/`). Process peak RSS 2.64 GB, peak MLX 5.71 GB, swap unchanged. Capture wall times
are inflated by forced per-layer `mx.eval` and are not TTFT.

## Stage 2 — fused MLP unit (layers 0,1,20,41; tiles 256/512/1024/2048): COMPLETE

`stage2-unit/unit.json`, `summary.json`, `unit.log`; one measured process 02:09:52-02:11:44Z
after a script smoke. One fused Core ML program per layer: gate/up 1×1 convs (2048→6144),
SiLU in the `x*inverse(1+exp(-x))` form, multiply, down-input scale, down as 2×3072
K-split convs, inverse scale, FP16 out. Weights read BF16 and cast exactly to FP16 (no
requantization): 2.4k-30k of 12.58M elements per matrix are not bit-exact, all below the
FP16 normal range, none non-finite.

Placement: all 52 programs have every non-const op on `MLNeuralEngineComputeDevice`
(MLComputePlan); 13 structure×tile CPU_ONLY checks are not bit-identical and 0.14-0.49× the
CPU_ONLY Core ML time → ANE-executed by the fixed rule. Build 0.12-0.33 s convert,
0.15-0.64 s load per program.

Errors vs a float64 MLP of the same BF16 weights, all 2029 real rows, relative RMSE:

| layer | s_in/s_down | (a) GPU BF16 | (b) GPU FP16 (×a) | (c) fused ANE (×a) | (d) ANE GEMMs + MLX BF16 (×a) | (c) unscaled T512 (×a) |
|---|---|---|---|---|---|---|
| 0 | 8/8 | 3.163e-3 | 1.724e-3 (0.545) | 1.792e-3 (0.567) | 3.258e-3 (1.030) | 1.051e-2 (3.322) |
| 1 | 8/6 | 2.141e-3 | 1.197e-3 (0.559) | 1.212e-3 (0.566) | 7.580e-3 (3.540) | 3.802e-3 (1.775) |
| 20 | 8/8 | 4.274e-3 | 1.760e-3 (0.412) | 1.828e-3 (0.428) | 4.335e-3 (1.014) | 2.687e-3 (0.629) |
| 41 | 7/4 | 3.074e-3 | 1.696e-3 (0.552) | 1.731e-3 (0.563) | 3.066e-3 (0.998) | 1.743e-3 (0.567) |

Worst-row relative L2 for (c): 2.16e-3 / 2.56e-3 / 2.46e-3 / 2.90e-3 vs (a) 5.24e-3 /
7.34e-3 / 5.87e-3 / 4.75e-3. BF16 output elements differing from (a): (b) 55-65%, (c)
56-65%, (d) 41-51%. Arm (d) layer 1 is 3.54× over the 1.05×(a) budget; cause unknown, not
pursued.

Timing (diagnostic, same-process medians of 30 after 5 warmups), ms per call:

| tile | (c) fused wall incl. handoffs | (c) split in/predict/out | (c) Core ML | (d) wall | MLX BF16 GPU MLP (rows) |
|---|---|---|---|---|---|
| 256 | 3.82-5.10 | ~0.25/3.0-4.1/0.55-0.62 | 2.76-2.91 | 6.27-7.15 | 5.60-5.62 (256) |
| 512 | 6.56-6.90 | ~0.35/5.5-5.8/0.73-0.79 | 4.93-5.04 | 12.12-13.42 | 10.98-11.15 (512) |
| 1024 | 11.25-12.54 | 0.44-0.73/9.8-10.7/1.0-1.2 | 8.82-9.39 | 21.73-25.51 | 21.62-21.81 (1024) |
| 2048 | 20.87-22.02 | 1.08-1.37/18.3-18.8/1.5-2.1 | 16.09-17.36 | 40.83-42.11 | 43.08-43.36 (2029) |

Core ML 6.7-9.6 TF/s; wall 8.1-8.7 TF/s at T2048. MLX FP16 GPU MLP is within 1% of BF16.
**Tile choice (stage-2 rule, fastest derived ms per layer for 2029 rows among
{512,1024,2048}): T512 27.13, T1024 23.84, T2048 21.38 → 2048**, used by stages 3-4.

Host: load 3.15→2.41 (not contended), swap 619.88 MB unchanged, free 100→90 GiB, peak RSS
3.08 GB, peak MLX 0.41 GB, cache 2.72 GB.

## Stage 3 — in-engine numerics screens: S0 PASS, S1 FAIL, S2 PASS

Each screen is one process loading the MLX engine once, class-swapping every layer's `mlp`
so a call with T ≥ 256 rows takes the screened arithmetic and every other call (decode,
short prompts) stays incumbent; `gate_v2._inputs` / `read_anchors` / `collect_logits` /
`score_v2` with the pinned FP32 oracle and frozen anchors. Screened-call accounting is
exact in all three: 168 = 42 layers × 4 prompts with T ≥ 256 (2029, 2032, 342, 338); the
12 short prompts (76-183 rows) and every decode step fell back; no prompt row count is
repeated.

| screen | arithmetic | result | tightest per-case rms/budget | confident flips |
|---|---|---|---|---|
| S0 | MLX FP16 MLP on the GPU, output BF16 | **PASS 16/16** | 0.818-0.952 | 0 |
| S1 | fused ANE program (arm c), tile 2048 | **FAIL 15/16** | retrieve-en-exception **1.074** | 0 |
| S2 | ANE gate/up → MLX BF16 silu·up → ANE down (arm d), tile 2048 | **PASS 16/16** | 0.879-0.975 | 0 |

S0 (`stage3-screens/s0.json`, one process 02:18:34-02:19:14Z): 42 FP16 MLP copies (1.59 GB),
collect 37.8 s, peak RSS 4.84 GB, peak MLX 9.01 GB, swap unchanged, free disk 92 GiB before
and after. Nonconfident flips at retrieve-zh-exception [19], retrieve-en-summary [3,34],
history-en-plan [7]. S0 separates FP16 rounding from ANE behaviour: FP16 prefill arithmetic
alone passes everywhere.

S1 (`stage3-screens/s1.json`, 02:23:46-02:28:18Z): 42 fused T2048 programs, all non-const
ops on the ANE; 38 built (12.97 s convert+save), load 18.15 s (median 0.40 s), 75.52 MB
per package; component footprint after load 7.68 GB; cycling layers 0..41 three times vs
one repeated program: wall 20.61 vs 18.71 ms (1.10×), Core ML 17.76 vs 16.65 ms (1.07×) →
**no L14-style reload cliff at 3.17 GB**. In-process CPU_ONLY check (layer 20): not bit
identical, Core ML 16.46 vs 109.18 ms (0.151) → ANE-executed. Numerics per case
(rms/budget): retrieve-en-exception **1.074 FAIL** (0.03476 vs 0.03235), retrieve-zh 0.910,
tool-zh-search 0.875, tool-en-read 0.855; 12 short cases identical to S0; confident flips
0; nonconfident [19] on retrieve-zh. collect 59.4 s, peak MLX 5.32 GB, peak RSS 5.87 GB,
swap growth 365.8 MB (over the 256 MB rule), load 2.96→2.47.

S2 (`stage3-screens/s2.json`, 02:34:09-02:36:45Z): 84 programs (gu + down, tile 2048), all
non-const ops on the ANE; 76 built here (15.28 s), load 21.41 s; component FP16 bytes
3,170,893,824. Numerics (rms/budget, worst/budget, flips): retrieve-en-exception 0.879 /
0.406; retrieve-zh-exception 0.975 / 0.471 (nonconfident [19]); tool-zh-search 0.924 / 0.579;
tool-en-read 0.933 / 0.426; all 12 short cases identical to S0. Confident flips 0 in every
case. collect 94.1 s, peak MLX 5.36 GB, peak RSS 5.27 GB, swap start 1409.44 MB and growth
999.5 MB, cache 8.46 GB. CPU_ONLY checks (once per structure): `gu` not bit-identical,
Core ML 12.59 vs 41.55 ms (0.303) → ANE-executed; `down` not bit-identical, Core ML 22.22
vs 37.70 ms (**0.589, above the 0.5 rule**) at the *first* predict after load. The same
`down-T2048` structure in stage 2 measured 0.230 (10.2 vs 44.3 ms) at steady state after
warmup, so the fixed-rule (c) evidence for `down` rests on the stage-2 structure check; the
S2 first-predict number is recorded as measured and is attributed to lazy per-process
compile (L32), not to placement. (a) and (b) hold in both processes.

## Stage 4 — TTFT screen (S2 arithmetic, fresh process): MEASURED, CONTENDED

`stage4-ttft/ttft.json` (one process 02:37:19-02:45:20Z; no gate collection). S2 passed
numerics and S1 failed, so the protocol screens S2. 84 programs load 30.6 s; fresh
`engine.new_session().prefill_top1(ids)`, synchronized; one warmup each, then interleaved
ABAB × 3 with A=OFF (incumbent) and B=ON (S2 wrapper); weights shared.

| case | rows | OFF median ms | ON median ms | ON/OFF | valid? |
|---|---|---|---|---|---|
| retrieve-en-exception | 2029 | 15,605.5 | 35,978.6 | 2.31 | **contended** (swap +960 MB/sample; OFF 5.6× calibration) |
| retrieve-zh-exception | 2032 | 10,819.3 | 34,005.8 | 3.14 | **contended** (+1016 MB/sample; OFF 3.9× calibration) |
| tool-zh-search | 342 | 595.2 | 3,871.2 | 6.50 | contended (+479 MB/sample) |
| tool-en-read | 338 | 609.1 | 3,938.0 | 6.47 | least contaminated (OFF 1.29× calibration; +58 MB/sample) |

All top-1 values are equal between arms. Process swap grew 2,836.5 MB, peak RSS 5.88 GB.
The two long-prompt rows measure paging, not the mechanism, and are **not** a TTFT
measurement; the tool rows show the S2 path is several times slower than the incumbent at
338-342 rows, which is the direction the stage-2/6 arithmetic predicts for one 2048 tile on
a 338-row prompt (padding). Per-layer split for one extra ON run of retrieve-en-exception
(also inflated): handoff_in 5,094 ms, predict_gu 2,625 ms, mlx_swiglu 394 ms, predict_down
2,636 ms, handoff_out 173 ms; 168 screened calls. No uncontended ABAB was obtained; a
reopen would need it in a process with no gate collection and settled swap.

## Stage 5 — overlap and column split: MISSING

**Missing by design of the clock rule (TASK §1e: drop stage 5's split first, then stage 5,
then stage 6).** No GPU/ANE overlap record and no 3072-column split measurement were
produced; the remaining wall was reserved for the mandatory registered acceptance (stage 7)
and this report. Nothing about overlap is inferred beyond the stage-2 per-call wall times.

## Stage 6 — pricing (CPU, inferred): COMPLETE

`stage6-pricing/pricing.json`. Linear fit to the stage-2 measured MLX BF16 per-layer MLP
times (256/512/1024/2029 rows): slope 0.021162 ms/row, intercept 0.167 ms. ANE per-layer
wall at tile 2048 (padding and both handoffs included): fused 21.31 ms, split 41.64 ms.
Below the 256-row wrapper threshold nothing changes. Break-even rows: **~999 rows for the
fused arm, ~1960 rows for the split arm**.

| arm | predicted long-prompt TTFT saving (2029 / 2032) | predicted tool-prompt change (338 / 342) | predicted equal-category geomean | vs baseline |
|---|---|---|---|---|
| S1 fused | +915 / +918 ms | −588 / −584 ms | 1494.6 ms | 1.0124× (worse) |
| S2 split | +61 / +64 ms | −1442 / −1438 ms | 1598.7 ms | 1.0830× (worse) |

Baseline equal-category geomean from the calibration breakdown 1476.2 ms (coding 1686.7,
conversation 946.1, retrieval 2164.1, tool_use 1375.1). Everything in this stage is
**inferred from unit medians**, not measured end-to-end; it compares with the contended
stage-4 screen only qualitatively (the tool-prompt penalty is visible in both).

## Stage 7 — registered acceptance: GATE PASS, CONTROL PASS, SEMANTIC ACCEPTED

No Core ML process alive before the runs. Semantic collection with the trusted controller
`orchestrate/semantic_compare.py --runtime minicpm-mlx --candidate-worktree <this worktree>
--suite targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json --baseline
5f38bc4e8ba8a8874a41ec8827ffa0105192a57a --baseline-variant public --candidate-variant
candidate --reference <controller original-output> --snapshot <snapshot> --output
runs/minicpm-ane-prefill-gemm-probe/semantic`, then `--check-review`:
`SEMANTIC REVIEW ACCEPTED`. All 16 candidate answers are **token-identical** to the frozen
originals (same `token_ids`, all `finish_reason=eos`), so no semantic change exists to
judge; every pair in `semantic/review.json` is completed with `status: identical`, excerpts
and assessments. The numeric gate remains the acceptance authority.

Registered acceptance through the trusted runner, once:
`orchestrate/lock_run.py --lock <common lock> -- python
<controller>/orchestrate/acceptance_runner.py <worktree>` →
`mode=v2 variant=faithful`, `GATE PASS`. The gate's `MEASUREMENT_JSON` reports
`passed: true` for all 16 cases, `confident_flips: []` in every case, nonconfident flips
only retrieve-zh-exception [19,22], retrieve-en-summary [3,34], history-en-plan [7], worst
per-case rms/budget 0.945 (retrieve-en-summary 0.03230/0.03416; retrieve-en-exception
0.03035/0.03235; retrieve-zh-exception 0.02328/0.02445), `public_passes_anchors: true`,
`realistic_negatives_rejected: true`, `corrupt_rejected: true`, v1 continuity en 262/262
and zh 168/171 (reported only), oracle content sha256 `2883ef8a…3cb30`, runtime source
commit `5f38bc4e…`. Negative control, once:
`acceptance_runner.py <worktree> --negative-control` → `CONTROL PASS`
(`stage7-qualify/negative-control.log`).

Provenance note: the positive gate's stdout was not tee'd because
`runs/minicpm-ane-prefill-gemm-probe/stage7-qualify/` did not exist when the pipeline
started; the invocation printed `GATE PASS` to the worker transcript and the directory was
created before the negative control. The supervisor's independent verification reruns the
registered acceptance; this report does not re-run it, to keep the "exactly one registered
qualify run" rule.

Registered benchmark, once, on the unchanged HEAD
(`python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=1`,
`bench/bench.log`): `category_geomean_latency_ms = 1506.17` (coding 1736.7, conversation
959.8, retrieval 2175.5, tool_use 1419.2), `mode=cold-prefill`, peak MLX 5.84 GB, source
commit `5f38bc4e…`. Since no source changed, before == after; this is a baseline reading
(diagnostic, and 1.95% above the calibration median of 1477.4 ms, consistent with a single
repeat).

## Hypothesis: which parts held

- **HELD** — every compute op is on the ANE for all tested programs and shapes (T 256/512/
  1024/2048, 42 fused, 84 split): MLComputePlan reports no off-ANE non-const op, CPU_ONLY
  outputs differ, and Core ML time ratios are 0.14-0.49 for the stage-2 structure checks.
- **HELD (unit)** — the fused program meets 1.05× the GPU BF16 error against float64 on
  real activations at layers 0/1/20/41 (0.43-0.57×), and the power-of-two scales are
  necessary (unscaled error 1.78-3.32×).
- **HELD (unit timing)** — fused ANE wall per call including both handoffs is below the MLX
  BF16 GPU MLP at T ≥ 512: ~0.60× at T512, 0.52-0.58× at T1024, 0.49-0.51× at T2048 for
  2029 rows.
- **NOT HELD (in-engine, fused)** — replacing every layer's long-prompt prefill MLP with
  the fused program fails gate v2 on retrieve-en-exception (1.074× RMS budget) with no
  confident flip; FP16 on the GPU with the same rows passes at 0.844×, so the extra error
  comes from the ANE program arithmetic or its handoffs, not FP16 rounding. The manual
  per-layer unit error (four layers) does not localize it; the stage-1 small down scale at
  layer 7 (2^1) and ANE accumulation are the first untested suspects.
- **HELD (in-engine, split)** — the S2 split arithmetic passes gate v2 on all 16 cases.
- **NOT HELD (split timing)** — the split arm is at GPU parity per call (~0.96-1.01× at
  T2048), so it does not lower TTFT.
- **NOT MEASURED** — an uncontended TTFT reduction for the 2029/2032-token prompts. The
  screen is swap-contended; the inferred pricing says the fused arm would cut about 0.92 s
  off those two prompts' TTFT but would add about 0.59 s to the 338/342-token tool prompts,
  for a net equal-category regression (1.0124×). The falsifier "no TTFT reduction for the
  2029/2032 prompts" is therefore inconclusive rather than confirmed.

## Failures, retries, and other measured facts

- One script smoke preceded each measured S2 and TTFT process (S2 smoke 15 s, top-1 8869
  both ways); the measured runs were each attempted once, no retry.
- `pricing.py` had two CPU script errors, fixed before any device work: an `int('512-
  unscaled')` cache key and a wrong saving sign / fallback handling. The final receipt is in
  `stage6-pricing/pricing.json`; no device measurement was drawn twice.
- `s2_split_screen.py` imports `swiglu` from `mlx_lm.models.activations` for the BF16
  elementwise step, matching the stage-2 arm (d), and uses `np.asarray` → FP16 for the down
  program's input; no host tensor work is optimised.
- Memory: one ANE weight set is 3,170,893,824 B (3.17 GB), inside the 3.2 GB stop rule.
  Peak process RSS across stages 5.88 GB (< 11.0 GB). Swap growth over a measured pass
  exceeded the 256 MB rule in S1 (+366 MB), S2 (+1000 MB) and the TTFT process
  (+2837 MB); on this 16 GiB box the 42-program set plus a gate pass or a TTFT pass is not
  swap-clean. 1-minute load stayed 2.4-3.2 in the measured device stages (never > 4, so
  none is load-contended; the TTFT label comes from swap, not load).
- `/System/Volumes/Data` fell 100→88 GiB across stages, of which 7.88 GiB is the recorded
  Core ML cache; the remainder was not located (L51).
- Residency gain did not multiply across layers: the unit's per-layer wall advantage
  becomes a gate-v2 failure (fused) or a per-layer loss on short prompts (both arms).

## Recipe outcome

`resident-dense-layer-gain-needs-model-lifetime-bound` = **HELD**. The recipe's prescription
— bound the prepared representation's lifetime and total payload, keep cold setup and peak
lifetime in the transfer, and do not multiply a warm resident-layer percentage across all
layers — is exactly what this probe measured. 42 resident programs (3.17 GB) run with no
reload cliff (1.10× cycling), but cold build+load is 31.1 s and swap growth breaks the
256 MB rule; and the unit's 0.49× per-call advantage did not carry to the engine (S1 gate
failure, S2 parity plus short-prompt losses; inferred equal-category 1.0124×/1.0830×).

## Verdict

**STOP** — read-only diagnostic, no source change, `default_on: false`,
`win_bar_met: false`, `strategic_merge: false`, `direction_outcome: TESTED_STOP`,
`direction_reason_code: MEASURED_STOP`. `GATE PASS` on the unchanged HEAD. The mechanism is
falsified for an all-layer fused prefill-MLP substitution by the S1 gate-v2 failure and by
the inferred equal-category regression; the remaining unknowns that could reopen it are
(a) an uncontended TTFT/overlap measurement, (b) localizing and fixing the extra fused-arm
error on retrieve-en-exception, and (c) a tile smaller than 2048 (or a shape-aware policy)
for prompts under ~1000 rows so the tool prompts stop paying for padding. New ideas are
recorded here only; this worker does not self-dispatch.

TASK-DONE minicpm-ane-prefill-gemm-probe
