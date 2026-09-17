---
slug: prefill-fp8-sm120-residual-r2
verdict: STOP
stop_reason: WIN_BAR_MISSED_BOTH_ORDERINGS
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp4k_prompt_tps
metric_before: 11383.641871131918
metric_after: 11524.631450500494
metric_direction: higher
sla_target:
metric_level: L2
cell: 7
gate_stage1: 252/256
gate_module: omoe.gate_qwen35
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prefill-fp8-role-layer-mask-razor-recovery=HELD;prefill-fp8-role-widen-unblocked-by-triton-actquant=HELD;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=DID_NOT_HOLD;prefill-fp8-onecopy-decode-reuse-drop-bf16=HELD;header-jit-source-fusion=NOT_APPLICABLE
direction_id: close-sgl-fp8-pp-board-b-residual
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact recovery of 57a6275 remained gate-clean, but fresh same-lock PP@4k gains were only 1.24% and 3.75%, below the required 5% in both paired orderings.
direction_evidence: RESULT.md,runs/prefill-fp8-sm120-residual-r2/paired-ab.json,runs/prefill-fp8-sm120-residual-r2/evidence/candidate_gate256.log,runs/prefill-fp8-sm120-residual-r2/evidence/source_equivalence.log
direction_reopen_trigger:
summary: "Exact C15 source and every guard reproduced, but fresh paired PP@4k improved only 1.24% and 3.75%; the task-mandated integration verdict is STOP."
---

# RESULT — exact C15 sparse-column recovery

## Outcome

**STOP.** Commit `57a6275` was recovered without conflict and is
byte-equivalent on all four authorized paths. The configured 256-token gate
passes at **252/256 = 98.4%**, the negative control convicts the broken path,
and every source, selector, BF16, kill-switch, decode, smoke, and contract guard
passes.

The fresh performance authority does not reproduce the registered win bar:

- forward order: **11383.6 -> 11524.6 prompt tok/s = +1.24%**
- reverse order: **10403.0 -> 10793.0 prompt tok/s = +3.75%**

Both are below the required 5%. TASK.md says a genuine sub-bar ordering is
STOP and must not be pooled, rounded, or rerun for a favorable sample, so no
latency WIN is claimed. `sla_target` remains blank. `default_on: false` records
that this STOP is archive-only and does not establish a new accepted tip
default; the exact copied source still preserves C15's historical explicit-FP8
selector semantics, as the recovery task required.

Environment: dispatch base `b2d501e`, worker source commit `fda356d`, conda
environment `ane`, torch `2.13.0+cu130`, NVIDIA GeForce RTX 5070 Laptop GPU
8 GiB / `sm_120`, model snapshot
`15852e8c16360a2fea060d615a32b45270f8a8fc`, and only leased
`CUDA_VISIBLE_DEVICES=0`. All GPU work used
`/tmp/ane-rtx5070-gpu.lock`. No package was installed, upgraded, or modified.

## Five-step decision protocol

### 1. Memory

Before changing source I read `PHILOSOPHY.md`, `.task-contract.json`,
`TASK.md`, the C15 `RESULT.md`, the independent `verify_pass` memory note,
`recipes/INDEX.md`, and all six task-declared recipes. The inherited
recommendations were applied exactly:

- `prefill-fp8-role-layer-mask-razor-recovery` = **HELD**: preserve the exact
  calibrated role/layer masks and re-read the composed teacher-forced gate.
- `prefill-fp8-role-widen-unblocked-by-triton-actquant` = **HELD**: keep
  rowwise FP8 plus Triton activation quantization and the exact widened board;
  do not substitute another backend.
- `fp8-b1-stage1-razor-rejects-faithful-fusion` = **HELD**: treat the 98% gate
  count as authority despite apparently faithful local numerics.
- `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` =
  **DID_NOT_HOLD**: the dispatched board explicitly pins the now-fast rowwise
  path; the obsolete slow-rowwise/DeepGEMM-default premise is absent.
- `prefill-fp8-onecopy-decode-reuse-drop-bf16` = **HELD**: do not retry
  residency as a PP lever and retain the decode guard.
- `header-jit-source-fusion` = **NOT_APPLICABLE**: this task recovers an
  existing PyTorch/Triton mixed-precision path and introduces no vendor/JIT
  source.

The new `prefill-fp8-sparse-exact-k-column-repair` recipe is part of the exact
source commit; it is not added to or substituted for the six dispatch-time
recipe classifications.

### 2. Evidence

This recovery was explicitly prohibited from profiling. Its legal headroom
evidence was the independently verified C15 run cited by TASK.md:

- warmed graph wall / summed GPU busy: **425.125 / 409.032 ms**
- lower-half BF16 `mlp_down`: **41.335 ms / 10.12%** of attributed GPU busy
- upper-half rowwise-FP8 `mlp_down`: **17.559 ms / 4.30%**
- all FP8 GEMMs: **131.444 ms / 32.19%**
- top `_scaled_mm` aggregate: **128.342 ms**
- fused activation quantization: **4.075 ms / 1.00%**

That evidence and the prior independently verified **+9.64% / +6.93%** paired
result authorized exactly one action: source recovery of commit `57a6275`.
Initial smoke and the strict v2 task contract passed before the recovery.

### 3. Hypothesis

The pre-registered hypothesis was that a byte-exact recovery of the same
128/6144-column (2.08%-density) BF16 correction would preserve the gate and
again improve exact C13 by at least 5% in each paired ordering.

Falsifiers were fixed by TASK.md:

- any source or gate mismatch -> **FAIL**
- either fresh paired ordering below 5% -> **STOP**
- generation at 4k regressing by more than 3% -> guardrail failure

No alternative candidate, tuning, profile, parameter change, or retry was
legal.

### 4. Try

Commit `57a6275` applied cleanly on the dispatch base. The resulting worker
commit is `fda356d`. Git blob identity and an empty four-path diff prove byte
equivalence:

| path | recovered blob |
|---|---|
| `omoe/backends/fp8_gemm.py` | `a08bc8fa04995392236475781bc3c6261063b5d2` |
| `omoe/model_qwen35.py` | `09ce15702bd70e76ef123d190ed7ecd245a3da44` |
| `recipes/INDEX.md` | `dec8d15722d18a27b1b5601fea8e5b5094520f57` |
| `recipes/prefill-fp8-sparse-exact-k-column-repair.md` | `9563690f801ed17e743d5656694c16abe585f50e` |

The selector check also decoded the pinned payload and confirmed **12 x 128**
unique in-range columns with SHA-256
`538e97714c68a949cb86208c919b3f71184a710dd9ce46f681200483363d9cdd`.
No candidate semantics or VERDICT block changed.

### 5. Judge

All four benchmark processes ran consecutively under one outer GPU lock with
the exact task workload: B=1 graph, depth 4096, output 64, warmup 1, three
samples per process.

| ordering | path | raw prompt tok/s | median | raw gen tok/s | median |
|---|---|---|---:|---|---:|
| forward | exact C13 | 10505.0 / 11383.6 / 11737.4 | **11383.6** | 80.9 / 81.6 / 83.2 | **81.64** |
| forward | candidate | 10596.9 / 11532.9 / 11524.6 | **11524.6** | 78.6 / 79.3 / 80.9 | **79.34** |
| reverse | candidate | 10512.6 / 10793.0 / 12120.4 | **10793.0** | 77.6 / 79.8 / 81.6 | **79.83** |
| reverse | exact C13 | 10004.6 / 10491.5 / 10403.0 | **10403.0** | 77.3 / 76.6 / 78.7 | **77.25** |

The independent prompt-throughput gains are **+1.2385%** and **+3.7494%**.
Forward decode changes by **-2.8100%**, inside the allowed 3% regression
budget; reverse decode improves **+3.3385%**. The complete machine-readable
record is `runs/prefill-fp8-sm120-residual-r2/paired-ab.json`.

Acceptance and guard matrix:

| check | fresh result |
|---|---|
| configured candidate gate256 | **PASS**, 252/256 = 98.4%; Paris PASS; decode 12.30 ms/token |
| 128-token negative control | **CONTROL PASS**, broken path rejected at 111/128 |
| exact-C13 kill switch (`RESIDUAL=0`) | **PASS**, 127/128 = 99.2% |
| global BF16 with `RESIDUAL=1` | **PASS**, 127/128 = 99.2% |
| selector matrix | **PASS**: FP8 default/1=`columns`, 0=`off`; BF16/auto=`off` |
| calibrated payload | **PASS**, 12 x 128; checksum exact |
| decode regression | **PASS**, worst paired change -2.8100% |
| final smoke and recipe schema | **PASS** |
| strict task contract | **PASS v2** |
| oracle guard, warnings as errors | **PASS** |
| source equivalence | **PASS**, all four blobs equal `57a6275` |

The gate is green but the performance conjunction is red. Therefore
`close-sgl-fp8-pp-board-b-residual` is
**TESTED_STOP / MEASURED_STOP** for this integration recovery.

## Retained variant portfolio

The exact source retains every C15 variant and its original VERDICT block:

- `ANE_QWEN35_PREFILL_FP8_RESIDUAL=mse`: **REJECTED** historically at
  125/128 = 97.7%; runnable and default-off.
- `ANE_QWEN35_PREFILL_FP8_RESIDUAL=rows`: **REJECTED** historically at
  125/128 = 97.7%; runnable and default-off.
- `ANE_QWEN35_PREFILL_FP8_RESIDUAL=columns|1`: historical C15
  **MERGED/WIN** block preserved byte-for-byte, including its prior
  +9.64%/+6.93% e2e evidence.
- `ANE_QWEN35_PREFILL_FP8_RESIDUAL=0`: exact-C13 kill switch.

Those source comments are historical attempt memory and were intentionally not
rewritten. This session's fresh integration authority is the paired result
above, which makes the branch STOP/archive-only.

Worker-owned source commit: `fda356d`.

TASK-DONE prefill-fp8-sm120-residual-r2
