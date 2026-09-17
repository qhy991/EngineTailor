---
slug: pi05-omoe-orin-bf16-250-integration
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: independent OMOE supervisor verification not run
metric_name: e2e_candidate_cuda_event_ms
metric_before: 203.645
metric_after: 202.035
metric_direction: lower
sla_target: 200.0
cell: 10
metric_level: L1
gate_stage1:
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;residual-add-norm-fusion=HELD;attn-backend-gputime-under-graph=HELD
summary: External Codex strict-BF16 checkpoint reached about 202.0 ms and implemented an unmeasured flat L-to-ten-A graph; archived for fresh OMOE manager/worker requalification, not for merge.
---

# Imported checkpoint — Pi05 / Orin strict BF16

## Trust boundary

This is a retrospective import of work performed by Codex directly. It did not
run through the OMOE campaign manager, immutable dispatch snapshot, supervisor
verification, or merge policy. `verdict: STOP` and `gate: n/a` are deliberate:
none of the exploratory wins below is eligible for `main` until a newly
dispatched OMOE worker reproduces it and the supervisor independently runs the
gate and negative control.

The reference/oracle was not intentionally changed. All measurements used
strict BF16 candidate outputs with quantization disabled; this was not FP16,
INT8, FP8, or a reduced-step fast mode.

## Source checkpoint

- Current `main` and archive base:
  `e53b49599321c68acdaa60126ae5d45fa77ef93e`.
- Source branch: `task/pi05-omoe-orin-bf16-250-integration`.
- Source head:
  `b6e6d196d7e4957fc2a9e1b5a7b7e6db2be5aa9a`.
- Scope: 29 commits, 62 changed files, including implementation, tests,
  strict A/B probes, profiling tooling, and the final checkpoint scripts.
- Worker artifacts were committed before archiving so no untracked source is
  omitted from `diff.patch`.

## Latest exploratory stack

The last accepted exploratory arm pinned:

```text
ANE_PI05_QUANT=off
ANE_PI05_QUANT_L=off
ANE_PI05_COMPILE=1
ANE_PI05_COMPILE_STAGES=VLA
ANE_PI05_COMPILE_VMODE=reduce-overhead
ANE_PI05_CUSTOM_OPS=down
ANE_PI05_GRAPH=1
ANE_PI05_ADARMS_TABLE=1
ANE_PI05_ORCH_CACHE=1
ANE_PI05_FUSED_A=1
ANE_PI05_FUSED_A2=1
ANE_PI05_ATTN_L=flashinfer_compiled
ANE_PI05_ATTN_A=flashinfer
ANE_PI05_COMPILE_STRICT=1
ANE_PI05_GRAPH_STRICT=1
ANE_PI05_COMPACT_PREFIX=1
ANE_PI05_SKIP_MASKED_VIEWS=1
ANE_PI05_SM87_AUTOTUNE=1
ANE_PI05_L_OUTER_GRAPH=1
ANE_PI05_L_OUTER_GRAPH_STRICT=1
ANE_PI05_L_GEGLU=dual
ANE_PI05_L_GEGLU_STRICT=1
ANE_PI05_A_MEGAKERNEL=dual_geglu
ANE_PI05_A_MEGAKERNEL_CONFIG=bm64_bn128_bk32_w8_s3
ANE_PI05_A_SEAM_FUSION=resid_adarms
ANE_PI05_L_RMSNORM=off
ANE_PI05_L_RMSNORM_STRICT=1
ANE_PI05_FI_SPLIT_KV=off
ANE_PI05_FI_SPLIT_KV_L=nosplit
ANE_PI05_FI_SPLIT_KV_A=off
```

## Measured intermediate results

All figures below are same-process exploratory CUDA-event brackets against the
loaded strict-BF16 oracle, not independent OMOE verification.

| Candidate | A1 / B / A2 or bracket | Observed delta | Oracle | Disposition |
|---|---:|---:|---:|---|
| A residual→AdaRMS seam | 207.631 / 203.318 / 204.482 ms | +2.738 ms vs bracket | exact A1; 3.90625e-3 | keep for requalification |
| FlashInfer split-KV, L only `nosplit` | 203.951 / 202.035 / 203.340 ms | +1.611 ms vs 203.645 bracket | bit-exact arm; 3.90625e-3 | keep for requalification |
| L FlashInfer add-RMSNorm all36 | 204.910 bracket / 205.976 ms | -1.066 ms | 5.859e-3 | reject |
| L FlashInfer add-RMSNorm post-attn18 | 204.554 / 204.790 ms | -0.237 ms | 4.883e-3 | reject |
| L no-clone fused RMSNorm 35 seams | 203.355 / 203.206 ms | +0.149 ms | 5.859e-3 | below noise/bar |
| L Triton fused add-RMSNorm 36 seams | 203.129 / 203.606 ms | -0.477 ms | 7.8125e-3 | reject |
| Raw child-graph L+10A parent | 175.336 / 174.999 ms for suffix | +0.337 ms | bit-exact | reject; child nodes do not flatten scheduling |

The direct combined checkpoint was about **202.035 ms**. The absolute
`<200 ms` SLA was not reached, so this archive cannot claim a WIN.

## Profiling checkpoint

Latest trace:
`evidence/nsys/nsys-aseam-lnosplit-202/`.

- 15 steady full calls.
- L graph: 112.236 ms/action, 234 kernels/action.
- A graph: 55.213 ms/action, 221 kernels per denoise step across ten steps.
- V graph: 25.954 ms/action, 389 kernels/action.
- Non-graph kernels: 0.224 ms/action.
- D2D copies: 1.102 ms/action.
- V+L+A kernel sum: about 193.4–193.6 ms/action.

The roughly 8–9 ms difference between kernel sum and the ~202 ms accepted
exploratory event time is the measured headroom for eliminating graph
boundaries and dispatch overhead. This is why the next route is a flat
mega-graph rather than a larger single arithmetic megakernel.

Dominant kernels per action:

- L `_dual_geglu_kernel`: 61.935 ms.
- L `_linear_nt_kernel`: 34.360 ms.
- L fused norm/template bucket: about 9.5 ms.
- A `_a_dual_geglu_kernel`: 20.198 ms.
- A cuBLAS GEMM buckets: about 25.307 ms.
- A FlashInfer main + merge: about 6.624 ms.
- A residual/AdaRMS seam: 1.807 ms.

## Closed directions

- Fourteen bounded M=650 down-projection configs plus focused S3/BK32/W4/BM32
  probes were slower than the existing
  `BM128/BN256/BK64/GM8/W8/S4`; fixed down retuning is closed.
- A whole-V arithmetic megakernel is infeasible as a useful product route under
  the measured 4 MiB L2/shared-memory constraints.
- A-stage `nosplit` was already slower by about 4 ms; only L uses `nosplit`.
- FlashInfer/Triton L fused RMSNorm variants were neutral or slower and remain
  default OFF.
- Nested/raw child graphs recovered only 0.337 ms; direct flat capture is the
  remaining graph route.

## Pending unmeasured candidate

Commit `008d879` implements `ANE_PI05_FULL_OUTER_GRAPH=1`, default OFF. It
directly captures warmed compiled L, KV refill, ten raw A denoise calls, and
Euler updates in one flat PyTorch CUDA graph. It avoids nested
`cudaGraphLaunch`, refreshes request-varying prefix/noise inputs, clones the
returned output for stability, and fails closed on signature drift.

Targeted CPU validation passed in the direct workflow. **No target-GPU A/B or
OMOE gate has been run for this candidate.** It is the first candidate a new
OMOE-managed task should qualify.

## Preserved evidence

- Standard OMOE archive fields: reconstructed `TASK.md`, compiled contract,
  this `RESULT.md`, base/head, commit list, diffstat, full branch diff, and
  uncommitted-state report.
- Raw nsys reports and SQLite exports for compact-FI, compiled-FI-L, autotune,
  dual outer graph, and the final A-seam/L-nosplit stack.
- SHA-256 manifest for every raw profiling artifact.
- All five formerly dirty/untracked probes are committed in checkpoint
  `b6e6d19`.

IMPORTED-CHECKPOINT pi05-omoe-orin-bf16-250-integration
