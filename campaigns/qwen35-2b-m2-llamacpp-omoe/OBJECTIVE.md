# OBJECTIVE — Qwen3.5-2B GGUF on Apple M2 via llama.cpp/Metal

Owner-authorized 2026-08-11. This is research-os issue `qhy991/phd-research-os#18`
executed through the OMoE campaign contract. OMoE owns the search and evidence
control plane. The final runtime remains ordinary llama.cpp/Metal and must not
depend on OMoE or KernelEval.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen_Qwen3.5-2B-Q4_K_M.gguf` |
| Model SHA-256 | `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8` |
| Weight source revision | bartowski `7d26695454df6de5fbcce2e58681e62dae06ce43` |
| Hardware authority | This MacBook Air: Apple M2, 10-core GPU, 16 GB unified memory, Metal 3 |
| Engine | qhy991/llama.cpp, base `030ebb558` |
| Candidate seed | llama.cpp commit `dafeb464e`, derived directly from the base |
| Workload | batch 1, prompt 0, generated tokens 128, full Metal offload, flash attention off |
| Primary metric | balanced same-binary paired decode throughput, higher tok/s is better |

## Goal

Produce one independently reproducible, correctness-preserving llama.cpp/Metal
configuration that improves the fixed Qwen3.5-2B Q4_K_M tg128 workload by at
least 5% on this M2, or stop with evidence that the migrated directions do not
survive correctness and thermal-stability gates.

## Invariants

1. The model bytes, source identities, build mode, workload, and device are
   checked before every authoritative gate or benchmark.
2. Native llama.cpp behavior from the same candidate binary, selected only by
   documented kill switches, is the same-quant execution oracle.
3. A faithful candidate requires teacher-forced top-1 agreement >=98% over a
   fixed trajectory, a fixed-output probe, the Paris probe, backend operator
   tests, and a candidate-only negative control that is actually convicted.
4. Candidate workers cannot edit the adapter, oracle, gate, benchmark,
   acceptance thresholds, fixtures, or source/model pins.
5. The performance authority is balanced `3xABBA + 3xBAAB`, raw samples kept,
   per-block ratios reported, no background Metal campaign, and thermal/cooldown
   metadata retained. A single peak or unbalanced ABBA result cannot be a WIN.
6. Every candidate is independently kill-switchable and every non-target shape,
   dtype, batch, and layout remains on native llama.cpp paths.

## Minimum primitive set

- one pinned external-runtime adapter;
- one correctness gate and its negative control;
- one balanced thermal paired benchmark;
- one source/build/model provenance receipt;
- candidate kill switches and a maximum of three candidate directions.

No second runtime, duplicated metric authority, KernelEval runtime dependency,
or model-name special case may be added.

## Phase order

### Phase 0 — acceptance substrate

Owner-review and freeze a registered GGUF + llama.cpp + Metal adapter before an
ordinary performance task is dispatched. A useful implementation can reuse
llama.cpp's `llama-perplexity --save-all-logits/--kl-divergence` path: it is a
fixed-token teacher-forced evaluation and reports `Same top p`. The negative
control must corrupt candidate observations only and drive agreement below the
floor. Phase 0 also calibrates fallback/fallback balanced A/B/A or paired null
behavior so that the board cannot manufacture a 5% win.

### Phase 1 — bounded candidates

After Phase 0 is independently frozen, test no more than three candidates in
measured-headroom order:

1. strict Q4_K single-token projections for exact `(N,K)` pairs
   `(6144,2048)`, `(2048,6144)`, `(2048,2048)`;
2. single-row F32 SwiGLU `float4` path at output width 6144;
3. only if a fresh profile identifies >=5% remaining recoverable e2e headroom,
   one composition/refinement of those primitives. Otherwise record a measured
   SKIP instead of inventing a third path.

KernelEval may be cited as provenance for a schedule idea, but OMoE decides
what to try and llama.cpp contains the final implementation.

## Acceptance

- Correctness: faithful gate `GATE PASS`, top-1 >=98%, fixed-output and Paris
  probes green, operator tests green, negative control `CONTROL PASS`.
- Performance: median paired candidate/fallback throughput ratio >=1.05,
  directionally consistent balanced blocks, no unexplained thermal/order bias,
  and no prompt-processing regression beyond 3%.
- Integration: auto-merge is disabled. A green result preserves a candidate
  branch/patch and waits for explicit owner review in qhy991/llama.cpp.
- STOP: candidate budget exhausted, correctness red, stable gain <5%, or the
  board cannot distinguish candidate from null under the thermal protocol.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 4 (one Phase-0 qualification plus at most three candidates) |
| max_wall_hours | 24 |
| auto_merge | false |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 3 |

## Explicit non-goals

- Changing quantization, weights, tokenizer, prompt, or model quality policy.
- Optimizing prefill, batching, training, CUDA, MLX, or other models.
- Copying the old Qwen3-1.7B model-specific path without shape proof.
- Requiring KernelEval, OMoE, Python, or campaign artifacts in the shipped
  llama.cpp runtime.
- Claiming a speedup from operator tests alone or from thermally unbalanced
  end-to-end samples.

## Escalate only when

- model/source/binary identity cannot be proven;
- the Phase-0 protected adapter needs a broader judge surface than specified;
- a worker attempts to edit acceptance machinery;
- another process makes the Metal board persistently non-identifiable; or
- an accepted candidate requires a cross-repository integration decision.

## Evidence inputs

- `campaigns/qwen35-2b-m2-llamacpp-omoe/SEED-EVIDENCE.md`
- `recipes/decode-m1-gemv-vs-e2e-hbm.md`
- `recipes/weight-only-w8-scoped-by-m-metal.md`
- `docs/OPTIMIZATION-FLOOR-checklist.md`
- `CAMPAIGNS.md`, `BACKLOG.md`, `EXPERIENCE.md`
