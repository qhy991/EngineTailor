# OBJECTIVE — three isolated Codex goals for native OMoE Qwen3.5-MoE decode

## Owner authorization

The owner explicitly requested several Codex `/goal` tasks and a tmux-backed
experiment launch to optimize operators in the current OMoE Qwen model. This
campaign is a bounded follow-up to the frozen Qwen3.5-122B-A10B-FP8 B200 32K
decode profile. It must use one isolated `task/*` worktree and one independently
leased GPU per goal; no goal may edit `main`, another task worktree, the oracle,
the gate, the benchmark, or stock site-packages.

All managers and workers use Codex `gpt-5.6-sol`, reasoning effort `high`, Fast
mode disabled, with tracked Goal mode required. Claude and untracked ad-hoc
workers are forbidden. Automatic source merge is disabled: these are experiments
whose terminal artifacts must be independently verified and owner-reviewed.

## Fixed target and metric

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B-FP8` text backbone, revision `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Runtime | native OMoE only; no SGLang/vLLM/TensorRT-LLM model runner |
| Hardware | one NVIDIA B200 `sm_100` per task, leased from physical GPUs 0, 1, or 2 |
| Forbidden | physical GPU3; never query, select, reset, profile, or use it |
| Precision | checkpoint-native block-FP8 weights/scales; BF16 activations, KV, outputs |
| Workload | real post-32768 state, distinct B16/B32 rows, 128 sync-free graph decode steps |
| Baseline | frozen aggregate `762.3336563817749 tok/s`; B16 `3553.939209 ms/128`; B32 `4505.472656 ms/128` |
| Acceptance SLA | aggregate `>=785.203666 tok/s` (3% over frozen baseline), exact FP8 GATE PASS, neither B16 nor B32 regresses over 2% |

The exact acceptance commands are:

```bash
python -m omoe.smoke
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8
python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

All latency claims require same-process, same-model-load, order-balanced paired
A/B samples with every raw sample and run order retained. Profiler replay time
is not benchmark time. A microbenchmark win is only a filter.

## Frozen evidence and prior history

The Phase-0 source of truth is
`runs/qwen35-moe-v2-p0-baseline-profile-freeze/RESULT.md` plus the v3
`PHASE0-INGEST.md`. Its mutually exclusive B16 exposure ranking is:

- routed MoE grouped core: 649.886732 ms / 18.286%;
- full-attention KV stream+merge: 635.175472 ms / 17.872%;
- activation quant/scales: 530.511716 ms / 14.927%.

Read the Qwen3.5 PR-history notes before editing. Relevant prior mechanisms
include FlashInfer Blackwell decode integration, fused projection/layout paths,
block-FP8 correctness constraints, and public fused-MoE backend selection.
For SM100 reasoning, distinguish source intent from final SASS and record ptxas,
spills/local memory, and hypothesis-specific NCU only when the task permits it.

## Three bounded directions

1. **Guard-clean batched paged attention redelivery.** Re-deliver the already
   measured public FlashInfer mechanism without changing protected ambient
   bindings or `__init__`; all new state belongs in the allowed attention
   backend and the model adapter may change only the non-frozen attention body.
2. **Exact four-group activation quantization.** Integrate the researched
   Triton `rcp.rn.f32` lowering with direct MN-major scale stores. It must remain
   byte-exact on random, zero, finite-boundary, all six production shapes, and
   the downstream public FP8 GEMM before the full model gate.
3. **MoE tuning bucket correction.** Test whether the fixed
   `tune_max_num_tokens=32768` selects an irrelevant fused-MoE tuning bucket for
   actual B16/B32 decode. Compare launch-known power-of-two token buckets using
   the installed public FlashInfer API; add dispatch only if a stable bucket
   policy beats the fixed baseline without extra synchronization.

Each direction gets one worker, at most six wall-clock hours and at most three
candidate variants. A direction that misses its falsifier or SLA finishes STOP;
workers do not pivot into another direction. Preserve negative evidence.

## Completion

The campaign is complete when all three directions have terminal verified
artifacts and the manager has dispositioned every direction as tested win/stop/
fail or explicitly blocked. Do not promote or merge source automatically.
