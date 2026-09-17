# Qwen3.5 TP2 P6 oracle-dispatch qualification

## Verdict

`TESTED_STOP` for a universal/default integration. The specialized long-prefill
profile is a measured WIN, but neither TRTLLM-compatible page size passed the
repeated B108 correctness guardrail under the current runtime DSO identity.

The safe default remains the qualified Triton attention path with page size 1.
No provider, gate, plan, or shared SGLang source change is promoted by P6.

## Qualified specialized profile

Admission is restricted to a dedicated prefill service where every request has
at least 8192 input tokens and decode/B108 capacity traffic is excluded:

```text
--attention-backend triton
--prefill-attention-backend trtllm_mha
--page-size 32
```

All page-size screen outputs matched the frozen oracle exactly. Page 32 was the
best long-prefill point:

| Case | P1 baseline | Page-32 TRTLLM | Change |
|---|---:|---:|---:|
| prefill 8K | 47,165.61 input tok/s | 56,514.91 | +19.82% |
| prefill 32K | 29,231.53 input tok/s | 56,482.35 | +93.22% |

The same-day paired page-64 screens independently measured +19.40% at 8K and
+95.07% at 32K. The page-32 six-case dynamic screen preserved decode B1/B8/B32
within 0.33% of P1 and passed all exact-output checks, but the 1K result was
-2.05% and repeated B108 remained disqualifying.

## Why this is not default-on

- Unconditional page-64 TRTLLM regressed same-day 1K prefill by 44.11%.
- Static page-64 full-matrix warmup changed the B8 output hash.
- Length dispatch with page 64 changed B108 output in round 2.
- Fresh B108-only services with page 32 and page 16 both passed warmup and the
  first measured request, then changed the output hash in round 1.
- The safe Triton/page-1 B108 recheck passed 5/5 at 2,711.91 generated tok/s.

The P1 frozen run used different cached FlashInfer MoE and MNNVL DSO hashes
than the current machine. P6 binds both identities and treats this as external
runtime state, not as permission to overwrite the shared cache.

## Reproduction and evidence

- `evidence/final-matrix-summary.json` contains baselines, medians, deltas,
  correctness failures, and the final dispatch decision.
- `evidence/EXTERNAL-ARTIFACTS.json` hash-binds all external results, failure
  logs, the frozen matrix, and the actually loaded runtime DSOs.
- `artifacts/attention-dispatch-sitecustomize.py` is the exact experimental
  length dispatcher used for the dynamic screens. It is retained as evidence,
  not installed or enabled by default.

Physical GPUs 1 and 2 were used under exclusive locks. Physical GPU 3 was not
queried or used. The pinned SGLang source remained clean at
`2a51dee179cb3ebde8cf54185017eba65217203a`.
