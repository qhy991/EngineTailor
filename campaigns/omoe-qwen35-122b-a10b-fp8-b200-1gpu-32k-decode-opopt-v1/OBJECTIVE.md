# OBJECTIVE — native OMoE Qwen3.5-122B-A10B-FP8 / B200 1GPU / 32K decode

## Owner authorization and separation from the SGLang campaign

The owner explicitly requested a second experiment that independently adds
one supported model to the OMoE minimal inference runtime and optimizes its
single-GPU 32K decode performance at batch sizes 16 and 32.

This campaign owns an OMoE-native text-model implementation. It must not call
SGLang's model runner, scheduler, server, or distributed engine. SGLang may be
used only as an external correctness/performance reference and as a source of
mechanism evidence. Reusable kernel libraries such as FlashInfer, DeepGEMM,
CUTLASS, Triton, and `sgl_kernel` are allowed when their exact artifact and
license are disclosed. The runtime composition, checkpoint loading, model
forward, cache/state ownership, CUDA Graph, benchmark, and gate must live in
OMoE.

All campaign agents are Codex-only: manager, workers, and independent verifier
must use model `gpt-5.6-sol` with reasoning effort `high`; Fast mode is
disabled. Claude and every other agent runtime are forbidden.

## Fixed target

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B-FP8` text backbone only |
| Revision | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Checkpoint | `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Hardware | exactly one NVIDIA B200 (`sm_100`) selected from physical GPUs 0, 1, or 2 |
| Forbidden hardware | physical GPU3: never query, select, reset, profile, or use |
| Architecture | 48 layers: 36 Gated DeltaNet and 12 full-attention; hidden 3072; 256 routed experts, top-8, shared expert |
| Precision | checkpoint-native block-scaled FP8 weights and scales; BF16 activations, full-attention KV, and outputs |
| Runtime | OMoE minimal inference runtime; no SGLang/vLLM/TensorRT-LLM model runner |
| Parallelism | single GPU; no TP, PP, EP, or cross-GPU collectives |
| Scope | text generation only; vision tower and MTP tensors are excluded |
| GPU admission | one campaign worker only; fail closed when the selected GPU has any unrelated process |

The checkpoint contains about 115.2 GiB of text-generation weights including
the untied LM head. The B=32, 32K BF16 KV requirement for the 12 full-attention
layers is about 24 GiB. A viable implementation must therefore stream shards,
preserve FP8 tensors and block scales, skip vision/MTP tensors, avoid a second
BF16 weight copy, and bound graph/workspace allocations on a 183 GiB B200.

## Frozen 32K decode benchmark

The only primary workload has an already-populated context of exactly 32768
tokens per request and synchronous decode batch sizes `B=16` and `B=32`.

- use deterministic, distinct token-id sequences for every row;
- populate real full-attention KV plus real GDN convolution/recurrent state;
- exclude prefill from the primary decode timer but report its time and peak
  memory as secondary capacity data;
- capture or otherwise warm compilation/graph state, then restore the exact
  post-32768 state before every timed repeat;
- time 128 sync-free greedy decode steps with on-device feedback;
- collect five repeats after one untimed qualification repeat;
- preserve every raw sample and run order; do not delete outliers;
- primary metrics are CUDA-event median milliseconds per batch step and
  aggregate tokens/s (`B * steps / elapsed`);
- secondary metrics are wall-clock tokens/s, p10/p90, peak allocated/reserved
  memory, and per-token energy when power telemetry is available.

A B=32 OOM is a failed capacity result, not permission to reduce context,
batch, model, precision, or cache fidelity. An external runtime that cannot run
the case is reported as unsupported/OOM, never as zero throughput.

## Correctness and admission

Before performance work can be admitted, the native OMoE model must pass:

1. a manifest audit proving every required text tensor is loaded once with the
   checkpoint dtype/shape and every vision/MTP tensor is absent;
2. operator fixtures for block-FP8 linear, router/top-8 normalization, shared
   expert composition, GDN update, full attention, and LM head;
3. layer and end-to-end logits checked against a frozen SGLang TP2 oracle after
   unloading that oracle, so the comparison does not share execution code;
4. teacher-forced top-1 agreement of at least 98%, plus a convicting negative
   control, on B=1 and distinct-prompt B=16/B=32 cases;
5. eager-versus-CUDA-Graph agreement and state-reset/replay faithfulness at the
   32768-token boundary for both primary batch sizes;
6. deterministic routing counts and finite outputs with no silent expert,
   token, or layer drops.

An implementation that merely invokes an SGLang server, copies SGLang's model
class wholesale, omits the shared expert, uses synthetic zero cache/state for
the headline, or dequantizes the whole checkpoint to BF16 does not satisfy the
objective.

## Mandatory PTX/SASS methodology

Instruction-level optimization begins only after the exact OMoE end-to-end
path is correct and dynamically reached. For each candidate:

1. freeze B=16 or B=32, 32768 context, dtypes, layouts, scale convention,
   warmups, repeats, launch count, and synchronization boundary;
2. record the exact process-local cubin/SO SHA, ptxas resources, PTX excerpt,
   and `nvdisasm`/`cuobjdump` SASS instruction census;
3. collect NCU full+PM and source counters from the same binary;
4. name one primary bottleneck and one secondary limiter;
5. pre-register the predicted SASS, registers/spills, NCU, correctness, and
   latency changes;
6. measure same-session order-balanced A/B, then rerun the complete B16/B32
   gate and memory-capacity check.

PTX expresses intent; executed SASS plus timing decides. Direct binary/hex SASS
patching is forbidden. Inline PTX is allowed only after a source, CuTe/CUTLASS,
or compiler route cannot emit the required instruction, and must be guarded by
`sm_100`, default-off rollback, and exact-SASS verification. Spills or local
memory are rejection signals unless an end-to-end win clearly dominates them.

## Initial direction frontier

### P0 — streaming FP8 checkpoint substrate

Add a shard-indexed loader that reads only the text backbone, retains native
`F8_E4M3` and BF16/F32 scale tensors, validates tensor coverage, and never
materializes the complete checkpoint in CPU or BF16 GPU memory. Add an exact
memory estimator and fail-fast capacity contract for B16/B32 at 32K.

### P1 — native model and oracle gate

Extend the existing OMoE Qwen3.5 hybrid model rather than its dense 2B MLP:
implement router, top-8 normalization, routed experts, shared expert/gate,
48-layer state ownership, untied LM head, and model-specific correctness
fixtures. Produce frozen SGLang-oracle outputs and prove the OMoE execution is
independent.

### P2 — correct block-FP8 MoE baseline

Establish a correct grouped-expert path using an admitted kernel library. Keep
routing, permutation, grouped offsets, expert outputs, shared-expert output,
and weighted reduction explicit in OMoE. Record real per-layer expert-token
histograms for B16 (128 routed rows/layer) and B32 (256 rows/layer), including
empty and hot experts.

### P3 — B16/B32 hybrid-state CUDA Graph decode

Add a batched Qwen3.5 graph decoder whose full-attention KV, GDN convolution
state, GDN recurrent state, routing buffers, expert workspaces, and on-device
greedy feedback are all static-address and resettable. Qualify exact restoration
to the post-32768 state before each repeat.

### P4 — clean baseline and NCU/SASS census

Run the frozen matrix on an uncontended allowed GPU. Attribute complete-step
time across expert GEMMs, routing/permutation/reduction, full-attention KV
streaming, GDN, dense projections, LM head, and graph/launch gaps. Select
hotspots only from this measured Amdahl ranking.

### P5 — MoE PTX/SASS portfolio

Optimize the reached SM100 grouped GEMM and routing composition for the actual
B16/B32 skew. Test supported tile/stage/persistent/CLC/1-CTA/2-CTA variants,
register pressure, spills, tensor-core feed, TMA, barrier waits, and permutation
traffic. A lower register count is not automatically a win.

### P6 — 32K attention and GDN state traffic

At 32K, inspect the 12 full-attention layers for split-K/CTA scheduling, KV
layout/vectorization, redundant conversions, and bandwidth saturation. Inspect
the 36 GDN layers for state-update fusion and graph-safe buffer traffic. Preserve
the exact state and numerical contract.

### P7 — dense tail, graph composition, and dispatch

Profile LM head/top-k repair, shared expert, norms, quantization, sampling, and
graph boundaries. Build a bounded B16/B32 execution-plan dispatch keyed only by
launch-known shape/layout metadata. Avoid a universal megakernel unless measured
boundary economics justify it.

### P8 — final qualification and recipe

Rerun correctness, B16/B32 capacity, five-repeat decode boards, peak memory,
exact SASS hashes, and negative evidence. Curate reusable and model-specific
recipes, then publish only through independent read-only verification.

## Budget and termination

| Knob | Value |
| --- | ---: |
| `max_parallel_workers` | 1 |
| `max_tasks` | 12 |
| `max_wall_hours` | 120 |
| `min_e2e_gain` | 0.03 |
| `max_consecutive_stops` | 4 |
| `auto_merge` | false |

Stop successfully after the native model passes the complete correctness and
capacity gate and a qualified >=3% decode improvement is integrated for at
least one primary batch size without regressing the other by more than 2%, with
all P0-P8 directions dispositioned. Lack of a clean GPU window is a scheduling
wait, not a negative optimization result.
