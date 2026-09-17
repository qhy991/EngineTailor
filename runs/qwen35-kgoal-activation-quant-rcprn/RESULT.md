---
slug: qwen35-kgoal-activation-quant-rcprn
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: aggregate_decode_tokens_per_s
metric_before: 762.8372068068373
metric_after: 929.7922162553837
metric_direction: higher
sla_target: 785.203666
metric_level: L2
cell: qwen35-moe-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: bitexact-triton-needs-scalar-lowering-sm100=HELD;register-budget-requires-occupancy-limiter-match=DID_NOT_HOLD;single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: qwen35-kgoal-activation-quant-rcprn
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The exact four-group rcp.rn.f32 quantizer removed six launches per activation-quant call and raised same-model-load aggregate decode throughput from 762.837207 to 929.432545 tok/s while preserving byte-exact quant/scales, downstream BF16 GEMM bytes, and the configured FP8 gate.
direction_evidence: RESULT.md,runs/qwen35-kgoal-activation-quant-rcprn/op-proof.json,runs/qwen35-kgoal-activation-quant-rcprn/paired-e2e.json,runs/qwen35-kgoal-activation-quant-rcprn/binary/manifest.json,runs/qwen35-kgoal-activation-quant-rcprn/acceptance-summary.md
direction_reopen_trigger:
summary: Exact four-group SM100 activation quantization cleared the 785.203666 tok/s SLA at 929.792216 tok/s with GATE PASS and no B16/B32 regression.
---

# RESULT — exact four-group `rcp.rn.f32` activation quantization

## Verdict

**WIN / TESTED_WIN / MEASURED_WIN.** The exact SM100 four-group kernel is the
default for CUDA BF16 M16/M32 and K1024/3072/8192. Unsupported hardware,
dtype, M, or K uses the unchanged PyTorch expression, and
`ANE_QWEN35_QUANT_RCPRN=0` is the explicit operational rollback.

The configured gate printed **`GATE PASS`**. The exact configured benchmark
measured **929.792216 aggregate decode tok/s**, above the 785.203666 SLA. The
same-model-load paired result was 762.837207 -> 929.432545 tok/s (+21.8389%);
neither B16 nor B32 regressed.

## Five-step decision protocol

### 1. Memory

Read `.task-contract.json`, `PHILOSOPHY.md`, all three declared recipes, the
Phase-0 result at archived commit `161a5665`, the activation research note at
archived commit `b54632fb`, the external prototype and all four group-quant
reports. The implementation was independently ported into this worktree and
does not import the research checkout.

- `bitexact-triton-needs-scalar-lowering-sm100=HELD`: generic Triton reciprocal
  was known to change FP8 tie bytes; the admitted kernel uses scalar inline PTX
  `rcp.rn.f32` and validates both values and emitted binary.
- `register-budget-requires-occupancy-limiter-match=DID_NOT_HOLD`: the compiled
  kernel naturally uses 26 registers/thread, no local memory, and no spill;
  register pressure is not the active limiter, so no register-cap sweep was
  performed.
- `single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE`: its regime is
  weight-streaming GEMM. This candidate is a short reduction/pointwise kernel
  whose lever is seven launches -> one, not a peak-HBM claim.

The required PR-history note is
`runs/qwen35-kgoal-activation-quant-rcprn/history/model-pr-history-notes.md`.
TokenSpeed PR #189 was the decisive prior: activation-scale layout can silently
invalidate fused MoE, so direct MN-major scale stores were tested through the
public FlashInfer consumer. SGLang PRs #18926/#23062 supplied block-FP8 and
scale-shape risk context but no matching activation kernel. The inspected vLLM
Qwen3.5 history had no reusable NVIDIA B200 group-128 activation path.

### 2. Evidence

Phase 0 measured the source activation quant/scales at 530.511716 ms/128 B16
(14.927% overlap-resolved); the corrected source-bounded opportunity was
566.689577 ms/128 (15.95%). The reachable `quantize_activation` boundary emits
six quant/scale kernels plus the FP8 cast, 348 times/step at the exact
48/252/48 K1024/K3072/K8192 mix.

The inspected NCU research report named the mechanism, not the benchmark:
four-group K3072 uses 96/192 CTAs for M16/M32, 26 registers, zero local
load/store instructions, and is launch/load-latency limited. M32 long
scoreboard fell from 12.61 for the one-group kernel to 9.70; cache preservation
reduced it to 3.53. The exact two-group arm was already slower on all six rows,
so its stated reopen precondition had not changed and it was not rebuilt.

### 3. Hypothesis

One four-warp CTA can reduce four adjacent group-128 blocks, store the public
consumer's `[K/128,M]` scales directly, use correctly rounded `rcp.rn.f32`, and
replace the seven-launch source boundary with one launch. The falsifiers were
any quant/scale/GEMM byte difference, spill/local memory, graph instability,
less than 785.203666 aggregate tok/s, a >2% B16/B32 regression, or gate failure.

### 4. Try

Added `omoe/backends/qwen35_quant.py` with explicit SM100, CUDA BF16,
M16/M32, supported-K and block-128 gates. The fallback remains the original
transparent PyTorch expression. The kernel propagates NaN explicitly because
Triton's max reduction otherwise selected Inf in a NaN+Inf group; it also
preserves NaN across the required ±448 saturation clamp.

`python -m unittest -v tests.test_qwen35_moe_quantize` passed all four suites:

- zero FP8/scale byte differences on random, zero, NaN/Inf, exponent/tie
  stress, rank-2 and rank-3 across all M16/M32 x K1024/3072/8192 shapes;
- exact CPU BF16/FP32, CUDA FP32, unsupported M/K fallback and invalid-K error;
- byte-identical public `gemm_fp8_nt_groupwise` BF16 output for M16/M32 K3072.

The required 256-call captured-graph, seven interleaved-pair op proof retained
all samples:

| Shape | source us | candidate us | speedup | q/scale byte diffs |
|---|---:|---:|---:|---:|
| M16 K1024 | 15.779208 | 1.218375 | 12.9510x | 0 / 0 |
| M16 K3072 | 16.943407 | 1.257253 | 13.4765x | 0 / 0 |
| M16 K8192 | 17.654930 | 1.331342 | 13.2610x | 0 / 0 |
| M32 K1024 | 16.395082 | 1.242303 | 13.1973x | 0 / 0 |
| M32 K3072 | 17.748307 | 1.307135 | 13.5780x | 0 / 0 |
| M32 K8192 | 17.632247 | 1.459533 | 12.0807x | 0 / 0 |

The measured mix costs 439.214078 us/step B16 and 459.086083 us/step B32.
Raw samples are in `op-proof.json`.

### Binary closure

The measured K3072 M16/M32 specializations were frozen from Triton 3.6.0 with
its bundled Blackwell ptxas 12.9.86. Both have 26 registers/thread, 1 KiB
static shared memory (Triton metadata: 16 dynamic bytes), 0 stack, 0 local,
and zero `LDL`/`STL`. PTX contains exactly one `rcp.rn.f32`; final SASS has the
expected `MUFU.RCP`/correction and one rare-value slowpath call. The predicted
launch reduction is 2,088/step or 267,264/128 steps.

| Shape | cubin SHA-256 | PTX SHA-256 | SASS SHA-256 |
|---|---|---|---|
| M16 K3072 | `3dffbb5ddea5a655e59e678a1294b8c3e1c4e9a4aae526fa522f6bc09ce0889b` | `d7316e952a44341a149ddcfe1797b0339afbede9aa9f6abbf50413425cc5aac4` | `15a72eb50a6f2663cb16853b427542e344292b5ea7a167436bad2bd5d17c6fbd` |
| M32 K3072 | `03b5f573ef4c4bce9e8300098705669c53eb902d816731a2e90809d62291ff4c` | `c93ffd1a8bda6ceec9d71aee2ccf48425f4ea8ddc0ff2b7579716421c42e2724` | `8df78b19cb83f1b341d118f778cb58e5559c15df7feb5ae1602ca94ec400040c` |

Full metadata, PTX, cubins, SASS and resource dumps are under
`runs/qwen35-kgoal-activation-quant-rcprn/binary/`.

### 5. Judge

The one-model-load paired run alternated A/B order and retained every sample:

| Row | baseline | candidate | delta |
|---|---:|---:|---:|
| B16 tok/s | 576.271904 | 719.023707 | +24.7716% |
| B32 tok/s | 910.440052 | 1088.771399 | +19.5874% |
| aggregate tok/s | 762.837207 | 929.432545 | +21.8389% |

All ten B16 and ten B32 replays reproduced the frozen qualification hashes
`4c41...7663` and `f04c...ede7a`. Peak reserved memory was 149.508 GB B16 and
177.161 GB B32; the task capacity estimates remained green. Full order and
samples are in `paired-e2e.json`.

## Acceptance gate

Exact command:

```bash
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe \
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

Terminal authority: **`GATE PASS`**.

- Teacher forced: 393/400 = 98.25% (B1 15/16, B16 125/128, B32 253/256).
- Paris probe: PASS.
- Negative control: CONVICTS at 4/8 = 50%.
- B16/B32: tokens, eager/graph state, snapshot/restore, and reset hashes equal.
- Gate JSON SHA-256:
  `a994c81541befc8bef632f01c8afa10c591baa9680a1f73d5a6d87ead28abb68`.

## Exact configured benchmark

Exact command:

```bash
python -m omoe.bench_qwen35_moe --context 32768 \
  --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

| Row | median total ms | aggregate tok/s | all five total-ms samples |
|---|---:|---:|---|
| B16 | 2841.843262 | 720.659027 | 2841.843, 2841.919, 2841.646, 2843.572, 2841.746 |
| B32 | 3765.702148 | 1087.712155 | 3766.370, 3765.592, 3766.282, 3765.702, 3765.699 |
| Combined | — | **929.792216** | median-five |

Benchmark JSON SHA-256:
`0c3f45cbc5dd4eee439717a94de018e4727265b133797ee4cade9a5d43e0d977`.

## Verification and delivery

- `python -m omoe.smoke`: PASS before edits and PASS after the accepted default.
- `python -m unittest -v tests.test_qwen35_moe_quantize`: 4/4 PASS.
- No oracle, gate, harness, dependency, site-package, recipe, or unrelated
  source was changed.
- No new recipe is drafted: the transferable mechanism is already captured by
  `bitexact-triton-needs-scalar-lowering-sm100`; this run is a new application,
  not a distinct lesson.
- The orchestrator should run
  `scripts/bench_progress.sh --omoe-only --note qwen35-kgoal-activation-quant-rcprn`
  on the integration host so this latency win lands in `docs/PROGRESS.md`
  without violating this task's three-path source boundary.

TASK-DONE qwen35-kgoal-activation-quant-rcprn
