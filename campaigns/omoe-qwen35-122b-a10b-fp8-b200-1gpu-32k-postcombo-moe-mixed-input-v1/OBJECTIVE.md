# OBJECTIVE — Qwen3.5 post-composition MoE activation/down-BMM dataflow on one B200

## Owner authorization

The owner explicitly requested continued PTX-level optimization of the native
OMoE Qwen3.5 model on `verda-b200x4`. This is a new, evidence-backed direction
after the independently verified norm portfolio STOP. It must not reopen,
retry, or reinterpret the O/G/OG norm result. All implementation and
measurement occurs in campaign-dispatched worktrees; never edit `main`, the
oracle, the gate, the benchmark, or installed packages.

## Fixed target and acceptance

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B-FP8`, revision `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Runtime | native OMoE only |
| Hardware | exactly one NVIDIA B200 `sm_100`, physical GPU2; physical GPU3 is forbidden |
| Precision | checkpoint-native block-FP8 weights/scales; BF16 activations, KV, state, and outputs |
| Workload | real post-32768 state; distinct B16/B32 rows; 128 sync-free graph decode steps |
| Accepted source baseline | campaign integration `77c88f4e7002eb660d2b03e59eedb345eb156a72` |
| Frozen paired baseline | aggregate `1118.093460934 tok/s`; B16 `829.910300`; B32 `1352.989070` |
| Latest clean-A reproduction | aggregate `1117.429094`; B16 `830.197441`; B32 `1351.163816`; full FP8 gate PASS |
| WIN bar | stable one-load paired aggregate gain `>=3%`; each B16/B32 row ratio `>=0.98`; full unchanged gate PASS |

The final authorities remain:

```bash
python -m omoe.smoke
ANE_PREFILL_GEMM=fp8 python -m omoe.gate_qwen35_moe --fp8-baseline-attr=checkpoint_native_block_fp8
python -m omoe.bench_qwen35_moe --context 32768 --batch-sizes 16 32 --decode-steps 128 --repeats 5
```

All latency claims require one-model-load, order-balanced paired A/B samples
with every raw sample retained. Microbenchmarks, disassembly, and profiler
replay are filters, not acceptance evidence.

## First-principles direction

The fresh accepted B16 graph profile attributes approximately:

- `3.072985 ms/step` (14.488%) to the FP8/FP8 expert BMM;
- `1.735553 ms/step` (8.183%) to the BF16/FP8 expert BMM;
- `0.429320 ms/step` to the mature MoE activation kernel;
- `0.428508 ms/step` to the mature MoE finalize kernel; and
- `0.536777 ms/step` to the already accepted exact `rcp.rn` activation quantizer.

The tested hypothesis is a dataflow change, not a vendor tactic sweep: determine
whether the MoE down projection can consume BF16 activation directly through
the installed mature mixed-input BF16/FP8 BMM path, avoiding the FP8 activation
materialization/quantization seam. Reuse installed TRT-LLM/FlashInfer/DeepGEMM
primitives before writing a kernel. PTX/Triton work is allowed only for the
small activation/output seam that the mature mixed-input primitive cannot
express, and must preserve BF16 rounding and graph ownership exactly.

## Required experiment order

1. Reconfirm the accepted integration baseline identities, vendor environment,
   exact production MoE token buckets/shapes, graph reachability, and fresh
   profile attribution. Do not load the 122B model merely to rediscover a
   static API fact.
2. On the leased GPU2, probe the installed mature mixed-input expert BMM on the
   exact down-projection shapes. Compare against the accepted activation plus
   FP8/FP8 BMM path with correctness, BF16/FP8 rounding, nonaliasing, workspace,
   CUDA-graph capture/replay, raw samples, and a bytes/time roofline.
3. Continue to model integration only if the production-shape evidence supports
   a credible aggregate `>=3%` gain after accounting for all added casts,
   activation output changes, and finalize traffic. Otherwise record STOP.
4. If admitted, expose one experimental default-OFF selector, run one-model-load
   paired B16/B32 median-of-five against commit `77c88f4e7`, then run the full
   unchanged gate. Enable by default only after independent verification.

## Invariants and stop rules

- The accepted attention-plus-activation-quant composition remains the A
  baseline. Do not compare a candidate only against stock.
- Do not touch the completed norm selectors/direction, and do not use commit
  `0671e6c2a` as the substrate.
- Do not retry fused-MoE token-bucket thresholds, FlashInfer tactic IDs,
  SM-budget sweeps, or prior schedule portfolios; this direction changes the
  activation/down-BMM precision dataflow only.
- No package install/upgrade/edit, no site-package patch, no TP2, no prefill,
  no service-concurrency substitution, no other model, and no physical GPU3.
- Never retain a sub-3% model arm because of a microbenchmark win.
- A first terminal implementation failure is archived without automatic retry.
- At most two dispatched tasks, one active worker, four wall-clock hours, and
  one consecutive STOP before replan.

## Owner correction — final task slot

The first archived STOP is immutable evidence, but its terminal interpretation
is superseded. It omitted installed FlashInfer 0.6.14
`trtllm_fp8_per_tensor_scale_moe`: the C++ launcher accepts BF16 hidden states
with E4M3 GEMM1/GEMM2 weights, and its per-tensor config branch does not require
E4M3 activation. Reopening the same registered direction for the second and
final task is an explicit owner correction of an incomplete required audit,
not an automatic retry or admission of another mechanism.

That task must explicitly determine, at production T=16 and T=32, (1) BF16 /
E4M3 config and invocation availability, including the public autotuner's E4M3
metadata mismatch; (2) checkpoint 128x128 block-scale to per-expert scalar
weight compatibility and faithfulness; (3) the actual GEMM2 activation dtype
and executed path; (4) graph capture, internal workspace/allocation, address
stability, and output ownership; and (5) memory for exact rollback A plus any
converted B representation. It may STOP before a 122B model load if one of
these source/probe gates is exactly falsified. Disproving only the profiler
name or the block-scale entry is not a valid STOP.

This correction does not reopen norm, tactic IDs, token buckets, SM budgets,
scheduling, or any historical search.

## Completion

Archive exact positive or negative evidence. A WIN requires independent guard,
smoke, full FP8 gate, and paired end-to-end verification. Otherwise keep the
accepted baseline default and close STOP with the precise mechanism or
precondition that failed.
