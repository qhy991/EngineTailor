# OBJECTIVE — SGLang Qwen3.5-122B-A10B-FP8 / B200 TP2 / PTX-SASS optimization

## Owner authorization

The owner explicitly requested that OMoE start and continue optimizing
`Qwen/Qwen3.5-122B-A10B-FP8` with PTX/SASS evidence. This creates a new
manager-led target campaign. The bootstrap agent may establish the target,
baseline and profiling contracts, initialize the campaign, and prepare the
first measurement task. Runtime candidates must be developed only in isolated
`task/<slug>` worktrees and independently verified before integration.

The optimization target in this campaign is the SGLang runtime at the pinned
commit below. OMoE is only the campaign, evidence, and admission orchestrator;
this campaign must not replace SGLang with OMoE's minimal inference runtime.

All campaign agents are Codex-only: manager, workers, and independent verifier
must use model `gpt-5.6-sol` with reasoning effort `high` and Fast mode
disabled. Claude or any other agent runtime is forbidden for this campaign.

## Fixed target

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-122B-A10B-FP8` |
| Revision | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Checkpoint | `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| Hardware | exactly two NVIDIA B200 (`sm_100`) selected from physical GPUs 0, 1, and 2 |
| Forbidden hardware | physical GPU3: never query, select, reset, profile, or use |
| Parallelism | TP2 primary; TP4 out of scope while GPU3 is unavailable |
| Precision | native checkpoint FP8 weights/scales, BF16 KV cache, context 32768 |
| Reference engine | SGLang commit `2a51dee179cb3ebde8cf54185017eba65217203a` |
| Initial MoE backend | FlashInfer TRT-LLM SM100 fused MoE/BMM portfolio |
| Initial linear backend | DeepGEMM SM100 JIT block-FP8 GEMM |
| GPU admission | one campaign worker only; fail closed if either selected GPU has an unrelated process |

The existing OMoE Qwen3.5 path is a dense 2B implementation. This campaign
must add a 122B-MoE-specific loader, model/path contract, TP2 execution plan,
and gate rather than weakening or overloading the dense 2B oracle.

## Frozen workload

Primary decode matrix:

- batch `1, 8, 32, 108`;
- input length 1024, output length 64;
- 108 is the measured hybrid Mamba/KV capacity limit under the fixed memory
  contract; batch 128 is a separate capacity ablation, never a queued-wave
  primary result.

Primary prefill matrix:

- batch 1;
- input lengths `1024, 8192, 32767`;
- output length 1.

Use greedy random-token-id inputs, a common warmup, three interleaved rounds,
and a one-second process-ancestry audit. Any foreign process observed on either
selected GPU rejects the complete case. Preserve raw samples; do not delete
outliers.

## Success and correctness

The scientific goal is a reproducible PTX/SASS-guided improvement of the fixed
TP2 engine, not attractive disassembly.

A runtime WIN requires all of:

1. OMoE teacher-forced top-1 agreement at least 98%, Paris, batch/prefix
   regression, and a convicting negative control;
2. FP8 scale-layout/backend parity against the trusted SGLang path, including
   an explicit DeepGEMM on/off or alternative-backend check for the non-UE8M0
   startup warning;
3. at least 3% paired p50 improvement in one pre-registered workload bucket or
   its bucket geomean, with no representative bucket regressing more than 2%;
4. changed source produces the predicted changed SASS hash and NCU signal;
5. uncontended TP2 end-to-end confirmation using the frozen matrix.

Kernel-only improvements below the end-to-end bar remain evidence or a
conditional portfolio candidate, not a default WIN.

## Mandatory PTX/SASS methodology

Before every instruction-level edit:

1. prove the exact process-local kernel and binary SHA are dynamically reached;
2. freeze shape, dtype, scale layout, toolchain, warmups, repeats, launch count,
   and synchronization boundary;
3. preserve ptxas resources plus compact `cuobjdump`/`nvdisasm` instruction
   counts from the exact measured cubin;
4. collect NCU full+PM and source counters when line information is available;
5. name one primary and one secondary bottleneck;
6. pre-register an optimization card with expected SASS, resource, NCU,
   correctness, and latency signals;
7. use same-session order-balanced A/B and then the full TP2 gate.

PTX is compiler intent; final SASS and timing are executed truth. Direct binary
SASS/hex patching is forbidden. Inline PTX is legal only after source/CuTe/
library routes cannot emit a required instruction, and then only behind an
SM100 compile-time gate with a default-off rollback. New local memory or spills
are rejection signals unless a large measured win justifies them.

## Starting evidence

The SubCUDA bring-up already established:

- TP2 model load and deterministic generation smoke pass;
- FlashInfer BMM reachability at M16/M32 decode and M64 prefill;
- DeepGEMM reachability at M16/M192/M224 decode and M240 prefill;
- exact cubin hashes and SASS resource tables;
- no local/stack allocation in the selected hotspot cubins;
- decode B-side M16 uses 168 registers and 1-CTA `UTCQMMA`;
- DeepGEMM M16 uses 37 registers and 2-CTA `UTCQMMA.2CTA`;
- contaminated traces rank TP communication, expert GEMMs, dense/shared
  linear GEMMs, attention, and GDN as separate optimization lanes.

These traces establish reachability only. Their absolute durations and shares
are not baseline results because unrelated GPU work occurred during capture.

## Initial direction frontier

### P0 — SGLang 122B-MoE execution and OMoE gate substrate

Add a target-local description and gate around the existing SGLang execution:
FP8 checkpoint contract, hybrid GDN/full-attention plus MoE shapes,
router/grouped-GEMM reachability, TP2 collective plan, and hybrid-cache
accounting. SGLang remains the executable model runtime. Do not introduce a
second OMoE model runner in this campaign.

### P1 — clean TP2 baseline and exact-artifact NCU census

Obtain the uncontended matrix, real per-layer expert-token histograms, and full
NCU reports for decode MoE B M16 and DeepGEMM M16. This measurement direction
is the evidence gate for implementation directions.

### P2 — FlashInfer MoE BMM shape portfolio

Replay real routing skew plus uniform/adversarial controls. Compare only
supported M16/M32/M64 scheduler, tile, stage, persistent/static, and `u2`
variants. First diagnose whether the 168-register M16 B-side kernel is
occupancy-, barrier-, TMA-, tensor-feed-, or grid-limited.

### P3 — DeepGEMM small-M cooperative schedule

For the reached M16 kernel, compare supported 1-CTA/2-CTA, tile, and stage
choices. Do not assume lower registers or 1-CTA is faster; require NCU and
paired timing.

### P4 — TP2 communication and composition

Isolate MNNVL, NCCL ring, and custom-all-reduce paths where supported, then
compose the best communication choice with P2/P3. Communication and GEMM
backend knobs remain independent.

### P5 — hybrid-model coverage

Profile and optimize material full-attention and GDN lanes at the same context
buckets. The paper and engine result must report Amdahl coverage and cannot be
MoE-only when other paths remain dominant.

### P6 — workload dispatch, final recipe, and qualification

Build an oracle table keyed only by launch-known stage/shape/layout metadata.
Promote stable variants into a bounded execution plan with rollback. Archive
negative PTX/SASS evidence, curate the conditional recipe, run the complete
gate/matrix, and publish only after final read-only qualification.

## Budget and termination

| Knob | Value |
| --- | ---: |
| `max_parallel_workers` | 1 |
| `max_tasks` | 10 |
| `max_wall_hours` | 96 |
| `min_e2e_gain` | 0.03 |
| `max_consecutive_stops` | 3 |
| `auto_merge` | false |

Stop successfully after a qualified >=3% workload-bucket/geomean WIN is
integrated and the P0-P6 frontier is dispositioned, or after all legal
source-reproducible mechanisms are evidence-closed. Lack of a clean GPU window
is a scheduling wait, not evidence that a kernel direction failed.
