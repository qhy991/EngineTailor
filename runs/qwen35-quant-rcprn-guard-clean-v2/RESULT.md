---
slug: qwen35-quant-rcprn-guard-clean-v2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 762.9702592016006
metric_after: 929.487985417655
metric_direction: higher
sla_target: 785.203666
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: bitexact-triton-needs-scalar-lowering-sm100=HELD;register-budget-requires-occupancy-limiter-match=DID_NOT_HOLD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: qwen35-quant-rcprn-guard-clean-v2
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Guard-clean four-group rcp.rn.f32 activation quantization preserved exact production bytes and raised same-model-load aggregate decode throughput from 762.970259 to 929.487985 tok/s with the configured FP8 gate green.
direction_evidence: RESULT.md,runs/qwen35-quant-rcprn-guard-clean-v2/evidence/op-proof.json,runs/qwen35-quant-rcprn-guard-clean-v2/evidence/paired-e2e.json,runs/qwen35-quant-rcprn-guard-clean-v2/evidence/binary/manifest.json,runs/qwen35-quant-rcprn-guard-clean-v2/evidence/acceptance-summary.md
direction_reopen_trigger:
summary: Guard-clean exact SM100 activation quantization cleared the 785.203666 tok/s SLA at 929.848936 configured tok/s with GATE PASS and no B16/B32 regression.
---

# RESULT — guard-clean exact four-group activation quantization

## Verdict

**WIN / TESTED_WIN / MEASURED_WIN.** Commit `d4709559` changes only the body and
docstring of the existing `quantize_activation`, adds the isolated
`qwen35_quant.py` backend, and adds its independent-reference tests. The exact
four-group SM100 path is default-on only for CUDA BF16 M16/M32 and
K1024/3072/8192. `ANE_QWEN35_QUANT_RCPRN=0`, unsupported hardware/dtype/shape,
and invalid production eligibility return to the unchanged inline PyTorch
expression.

The configured gate printed **`GATE PASS`**. The configured benchmark measured
**929.848936 aggregate decode tok/s**, above the 785.203666 SLA, and the
same-model-load paired result was 762.970259 -> 929.487985 tok/s (+21.8249%).

## Five-step decision protocol

### 1. Memory

Read `.task-contract.json`, `PHILOSOPHY.md`, the three declared recipes, the
archived RESULT/diff/binary/op/paired evidence, and the independent-verifier
memory hook. The prior verifier rejected only ambient bindings added to
`qwen35_moe.py`; it did not falsify the kernel or its measured win.

- `bitexact-triton-needs-scalar-lowering-sm100=HELD`: ordinary reciprocal
  lowering changes E4M3 tie bytes, so the archived scalar inline PTX
  `rcp.rn.f32` and binary/value checks were retained.
- `register-budget-requires-occupancy-limiter-match=DID_NOT_HOLD`: both fresh
  specializations use 26 registers, 1,040 bytes/block, zero local memory and
  zero spill loads/stores. NCU reports register and warp limits both at 16
  blocks while the grid has only 0.041/0.081 waves/SM, so no cap sweep is
  justified.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: this is not
  a weight-streaming GEMM or a peak-HBM claim. Its mechanism is replacing seven
  short quantization launches with one.

The required history note is under
`runs/qwen35-quant-rcprn-guard-clean-v2/evidence/history/`. TokenSpeed PR #189
made scale layout/padding a first-class consumer contract; SGLang PR #17449
showed online block quantization must be validated through its downstream
linear; vLLM PR #18778 showed explicit SM100 small-M specialization is valuable
and should dispatch on stable M buckets. These precedents drove direct
MN-major stores, public-consumer byte checks, and the bounded M16/M32 portfolio.

### 2. Evidence

The archived source boundary costs 530.511716 ms/128 B16 (14.927% resolved
share), with a corrected source-bounded opportunity of 566.689577 ms/128
(15.95%). The reachable boundary executes 348 times/step at a
48/252/48 K1024/K3072/K8192 mix and emits seven launches per call.

Fresh NCU on the ptxas-13.2 binary confirms the kernel remains a tiny-grid
load/launch-latency kernel. M16/M32 use 96/192 CTAs, 26 registers and 1,040
bytes/block, with zero local loads/stores. DRAM throughput is only 0.27%/0.53%;
long scoreboard dominates at the input load (21/31 sampled stalls). This
supports the same hypothesis and rules out register-capping or bandwidth
tuning. Reports are under
`profile/qwen35-quant-rcprn-guard-clean-v2-ptxas13/`.

### 3. Hypothesis

Moving rollback/default policy and every new name into `qwen35_quant.py`, then
letting one local entry point return either `(data, scales)` or `None`, will
preserve the winning one-launch kernel while leaving all ambient bindings and
the inline fallback in `qwen35_moe.py` unchanged. Falsifiers were any AST guard
warning, data/scale/GEMM byte difference, spill/local memory, graph drift,
aggregate below 785.203666 tok/s, >2% B16/B32 regression, or gate failure.

### 4. Try

The base/candidate AST comparison returned empty `_review_required_diffs` and
empty frozen-function diffs. `qwen35_moe.py` has no new top-level import,
function, assignment, constant, class data or `__init__` change. Its existing
fallback expression remains inline. Tests carry their own independent reference
helper.

`python -m unittest -v tests.test_qwen35_moe_quantize` passed 5/5 suites:

- zero FP8 data-byte and scale-byte differences for random, zero, NaN/Inf,
  exponent/tie stress, rank-2/rank-3, and every production shape;
- exact CPU BF16/FP32, CUDA FP32, unsupported M/K and invalid-K behavior;
- default-on fast entry and explicit environment rollback;
- byte-identical BF16 output through public `gemm_fp8_nt_groupwise` at M16/M32
  K3072 with MN-major scales.

The required 256-call, seven-pair captured proof retained all samples:

| Shape | source us | candidate us | speedup | q/scale byte diffs |
|---|---:|---:|---:|---:|
| M16 K1024 | 15.781420 | 1.221135 | 12.9236x | 0 / 0 |
| M16 K3072 | 16.945615 | 1.260950 | 13.4388x | 0 / 0 |
| M16 K8192 | 17.661150 | 1.331935 | 13.2598x | 0 / 0 |
| M32 K1024 | 16.398462 | 1.244255 | 13.1793x | 0 / 0 |
| M32 K3072 | 17.753832 | 1.301913 | 13.6367x | 0 / 0 |
| M32 K8192 | 17.638150 | 1.450188 | 12.1627x | 0 / 0 |

### Binary and NCU closure

The archive used bundled Blackwell ptxas 12.9; the current pinned environment
selected system ptxas 13.2/PTX 9.2, so raw binary hashes changed and NCU was
rerun as TASK requires. The executed mechanism and resource usage did not:
both binaries contain one `rcp.rn.f32`, five `MUFU.RCP` occurrences plus the
rare-value slowpath, 26 registers, 1 KiB static shared memory, 0 stack/local,
and zero `LDL`/`STL`.

| Shape | cubin SHA-256 | PTX SHA-256 | SASS SHA-256 |
|---|---|---|---|
| M16 K3072 | `ee183d77dd103c3553ca16b669c606ae4e3c60b36748cc9be527b94ddcf753a7` | `7804949da9d33b016b5b2d5dbc31ee489be5a2ed419714637902de3e60929830` | `165dec60d854a1e39f15e2f90ac91a8a8508084a83bc7f70c40c7b2d1f2fe359` |
| M32 K3072 | `ba3bc466f038b9dd7523a81f36c6025acd83d58f68a997f27b96d2c327d8cc9b` | `94f89213cee7ecac39f9fbd09678e02ee048d594c62237cdd6288f738845380f` | `e5fdb378b3da1d3306e20fcf5c62be2b7af5a475052bede5ead83dae4321bb39` |

### 5. Judge

The one-model-load paired run alternated A/B order and retained every sample:

| Row | baseline | candidate | delta |
|---|---:|---:|---:|
| B16 tok/s | 576.284493 | 719.122700 | +24.7861% |
| B32 tok/s | 910.483433 | 1088.768431 | +19.5814% |
| aggregate tok/s | 762.970259 | 929.487985 | +21.8249% |

All B16/B32 qualification hashes match the archived frozen hashes. Peak
reserved memory was 149.508 GB / 177.161 GB, and both capacity estimates fit.

## Guard and acceptance gate

The mechanical AST check is clean, and the dispatch-aware command

```bash
python orchestrate/guard.py "$(git branch --show-current)" \
  --worktree "$(pwd)" --warnings-as-errors
```

printed **`guard: PASS`** with no warnings. The TASK's bare form lacks
`--worktree`; on this generated `base` topology it falls back to ancient merge
base `d3c21b9` and reports dozens of unrelated pre-dispatch infrastructure
paths. No bypass or guard edit was made; the supervisor's authoritative path
uses `.task-base` through `--worktree`.

Exact gate command:

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

Terminal authority: **`GATE PASS`**.

- Teacher forced: 393/400 = 98.25% (B1 15/16, B16 125/128, B32 253/256).
- Paris probe: PASS.
- Negative control: convicted at 4/8 = 50%.
- B16/B32 tokens, eager/graph state, snapshot/restore, reset and capacity: PASS.
- Gate JSON SHA-256:
  `08c01f8885973153481ad2a6a6e934cd9a96e52db0a62cf15fc5d27e4629a970`.

## Exact configured benchmark

```bash
python -m omoe.bench_qwen35_moe --context 32768 \
  --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

| Row | median total ms | tok/s |
|---|---:|---:|
| B16 | 2841.764893 | 720.678901 |
| B32 | 3765.775635 | 1087.690929 |
| Combined median-five | — | **929.848936** |

Aggregate p10/p90 were 929.782504 / 929.868334 tok/s. Benchmark JSON SHA-256:
`12de46296fc0596b686d88c23448c36e7da1a2c60a5ae2ff627221218ab53087`.

## Verification and delivery

- `python -m omoe.smoke`: PASS before edits and PASS after the accepted default.
- Five unit suites: PASS.
- Dispatch-base warnings-as-errors guard: PASS.
- Exact FP8 gate: PASS.
- Source commit contains only the three permitted paths; root `RESULT.md`,
  `runs/**`, and `profile/**` remain uncommitted for supervisor collection.
- Both live entry-point docstrings carry the WIN verdict and rollback/selection
  reason. No new recipe is drafted because the scalar reciprocal mechanism is
  already captured by the consulted bitexact recipe.

TASK-DONE qwen35-quant-rcprn-guard-clean-v2
