---
slug: walloss05-b200-sm100-exact-shape-bf16-gemm-d5
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 64.61423495784402
metric_after: 65.33842487260699
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-kernel-megakernel-continuation
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD
direction_id: sm100-exact-shape-bf16-gemm
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Fresh native-GQA D5 census measured all three exact M32 BF16 projection roles at 7.261614 ms combined; 1.20x on all roles would save only 1.210269 ms versus the 3.230712 ms canonical five-percent bar, and the largest one-role bucket would need 4.936x. No legal source backend is present in wallx.
direction_evidence: RESULT.md,runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/evidence/profile-m32-current-candidate.json,runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/evidence/microbench-m32-incumbents.json,runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/evidence/vendor-env.md,runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/evidence/bench-baseline-m320.json,runs/walloss05-b200-sm100-exact-shape-bf16-gemm-d5/bench-m32-gemm.json
direction_reopen_trigger: Reopen only if a pinned-env source backend exposes an exact graph-capturable M32 BF16 GEMM that can plausibly deliver about 5x on the o/down bucket, or if a fresh profile raises one legal exact role above the five-percent bar before integration.
summary: STOP because exact current coverage and available source backends do not admit a one-role M32 GEMM candidate.
---

# D5 exact M=32 BF16 projection GEMM admission

## Outcome

**STOP.** I did not wire a native M32 GEMM implementation behind
`ANE_WALLOSS_M32_GEMM`. The only source change is the fail-closed prepared-input
attestation update for this D5 `TASK.md` and `.task-contract.json`; the default
native-GQA R11-derived path is unchanged.

The configured `ANE_WALLOSS_M32_GEMM=1` gate is a no-op guardrail in this result:
it passes because no D5 candidate was admitted.

## Five-step decision record

### 1. Memory

- `TASK.md` SHA-256: `b10a33253eaa832e7b12f6b30e70b4a510b3d2b3a21f0c0efe2c1615daa68a62`
- `.task-contract.json` SHA-256: `d4fe255663589cce99fa606e94563b0e7c340d33b4f92f2793f65e8859f4fc84`
- `.task-base`: `d4e8db4d17470632ddf6d54780434d9961aa53de281f1f4361d9e94d51087129`
- Runtime: `$HOME/walloss/conda-envs/wallx/bin/python`, Python 3.10.20, Torch 2.10.0+cu128, CUDA 12.8.
- GPU lease: `CUDA_VISIBLE_DEVICES=0`, NVIDIA B200, 148 SMs.
- Wall-X patch root: `$HOME/walloss/wall-x-prepared-padding-r11`, commit `334c872832e3a10332054b6044b8a7127194f68e`.

Prior outcomes read: D2 native-GQA is a WIN and remains the current path; D3
bounded runner is a STOP; D4 SwiGLU/gate-up epilogue is a STOP. No D3/D4 source
candidate changes are active here.

### 2. Evidence

Qualification with `ANE_WALLOSS_M32_GEMM=0`:

- Smoke after attestation edit: PASS.
- Faithful gate: PASS, rel-L2 `2.646992e-03`, cosine `0.999996543`, max abs `6.350160e-03`.
- Negative control: PASS, skipped update rejected at rel-L2 `2.172822e-01`, cosine `0.978198886`.
- Fresh five-sample baseline: `[66.531257, 63.924557, 64.081656, 64.614235, 65.610838]` ms, median `64.614235` ms.
- Canonical five-percent bar: `3.230712` ms.

Fresh candidate-path graph profile with `M32_GEMM=0`:

| item | value |
|---|---:|
| total kernels / busy | `17,274 / 57.634842 ms` |
| graph children / busy | `17,234 / 57.502715 ms` |
| vision graph | `1,071 / 7.909633 ms` |
| action graph | `16,163 / 49.593082 ms` |

Exact M32 role coverage from the action graph:

| role | calls | busy ms | 1.20x saving | perfect deletion e2e |
|---|---:|---:|---:|---:|
| qkv `(32x1024)x(1024x2560)` | 360 | `1.528757` | `0.254793` | `2.366%` |
| o/down `(32x2048)x(2048x1024)` | 720 | `4.051476` | `0.675246` | `6.270%` |
| gate-up `(32x1024)x(1024x4096)` | 360 | `1.681381` | `0.280230` | `2.602%` |
| combined | 1,440 | `7.261614` | `1.210269` | `11.238%` |

The task only admits one role. QKV and gate-up cannot clear 5% even with perfect
deletion. The largest role, o/down, would need candidate busy `<=0.820764 ms`
over 720 calls, i.e. `4.936x` speedup, to clear the canonical bar.

Graph-captured real-weight incumbent microbench:

- Captured 36 qkv, 36 o_proj, 36 gate_up, and 36 down source modules from real Wall-OSS action tensors.
- Every source had contiguous action activations and expected logical RHS shape.
- Graph replay control median: `0.016576 ms`.
- Representative incumbent kernels were the same nvjet kernels seen in the graph profile.
- Graph vs eager output max abs was `0.0` for all measured source modules.

Source/library audit in `wallx`:

- Present: Torch `2.10.0+cu128`, Triton `3.6.0`.
- Missing: `flashinfer` (tip-critical), `deep_gemm`, `sgl_kernel`, `sglang`, and `flash_attn.cute` / `cutlass`.
- No package was installed or modified. Stock site-packages and external Wall-X were not edited.

### 3. Hypothesis

The D5 hypothesis was that at least one exact source-reachable M32 BF16
projection role would have both:

1. a legal graph-capturable candidate at least `1.20x` faster than the current
   nvjet incumbent; and
2. enough measured current action coverage for its per-invocation saving to
   project to at least the fresh five-percent e2e bar.

### 4. Try

I measured all three roles before selecting a candidate. The coverage razor
failed before code generation:

- qkv and gate-up are below the five-percent bar even at impossible perfect deletion.
- o/down is the only role with enough perfect-deletion ceiling, but a one-role
  candidate would need about `4.936x`, not the pre-registered `1.20x`.
- The pinned env has no legal exact-shape library backend to test. A vendor-local
  from-scratch BF16 GEMM would be a speculative GEMM portfolio direction, not an
  evidence-backed one-role candidate.

### 5. Judge

STOP before integration. `ANE_WALLOSS_M32_GEMM=0` remains the measured default/
rollback path. `ANE_WALLOSS_M32_GEMM=1` remains no-op here and was still checked:

- Configured gate: PASS, rel-L2 `2.646992e-03`, cosine `0.999996543`.
- Configured negative control: PASS, rel-L2 `2.172822e-01`, cosine `0.978198886`.
- Exact configured benchmark with `M32_GEMM=1`: `[66.476360, 65.338425, 63.907837, 65.966308, 65.309531]` ms, median `65.338425` ms.
- Final smoke: PASS.

## Recipe outcome

`projection-weight-fusion=DID_NOT_HOLD`. Wall-OSS already presents packed QKV
and packed gate-up projections, so D5 cannot claim their pre-existing packing.
No remaining unfused source boundary was found for this task. The M32 small-M
projection mechanism also failed the admission math: current one-role coverage
is too small unless o/down reaches an implausible `~5x`, and the legal source
backend needed to try such a candidate is absent in the pinned env.

## Variant disposition

No runnable M32 GEMM variant was added. The evidence-only incumbent microbench
and candidate-path profile are retained under `runs/`; existing Wall-OSS variant
`VERDICT` docstrings are unchanged. No oracle, gate, harness, benchmark,
profile semantics, masks, precision, graph topology, external Wall-X source, or
stock package state was changed.

TASK-DONE walloss05-b200-sm100-exact-shape-bf16-gemm-d5
