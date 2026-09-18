# OBJECTIVE — Wall-OSS-0.5 / B200 PTX-SASS operator optimization

## Owner authorization

- The owner authorized a new manager-led campaign on 2026-07-29.
- Start it through `orchestrate/campaign/loop_start.sh`; use the persistent
  Codex `/goal` manager and deterministic supervisor.
- This is a new campaign. Preserve the completed
  `walloss05-b200-kernel-megakernel-continuation` campaign and use its runs as
  predecessor evidence.

## Fixed target

| Field | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Checkpoint | `$HOME/walloss/models/wall-oss-0.5` |
| Checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| Prepared Wall-X | `$HOME/walloss/wall-x-prepared-padding-r11` at `334c872832e3a10332054b6044b8a7127194f68e` |
| Environment | `$HOME/walloss/conda-envs/wallx` |
| Hardware | one leased NVIDIA B200, SM100 |
| Workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, native BF16, TF32 off |
| Primary metric | synchronized `e2e_action_chunk_ms`, lower is better |
| Primary interval | already-constructed model inputs through final normalized GPU action |
| Correctness | unchanged `omoe.gate_walloss` faithful gate and negative control |

The oracle, gate, harness, benchmark semantics, external Wall-X checkout,
checkpoint, and stock shared environment are immutable.

## Accepted starting state

The current primary path is the R11-derived
`fixed_index_flat_outer_vision_graph_prepared` selector with the accepted
native-GQA implementation:

- native GQA paired e2e: `80.834248 -> 66.441925 ms`;
- saving: `14.392323 ms / 17.804734%`;
- native-GQA graph: `17,234` children / `56.332766 ms` child busy;
- accepted rollback: `ANE_WALLOSS_NATIVE_GQA=0`;
- accepted D2 result:
  `runs/walloss05-b200-native-gqa-attention-d2/RESULT.md`.

D7 GPU preprocessing is a default-off secondary-input substrate and is outside
the primary model-compute interval. It may be read as experience but must not be
counted as a PTX/SASS primary WIN.

## Scientific question

Can PTX/SASS-guided source optimization recover at least 5% synchronized
Wall-OSS action-chunk latency on B200, beyond native GQA, by improving a
measured instruction, register, memory, synchronization, or fusion bottleneck?

The goal is not attractive disassembly. PTX is compiler intent and SASS is the
executed truth. Paired end-to-end latency and correctness decide every merge.

## Mandatory methodology

Before any instruction-level candidate:

1. freeze the exact benchmark, target architecture, compiled/JIT artifact,
   warmups, repeats, synchronization boundary, launch set, and current baseline;
2. capture ptxas resources with `--ptxas-options=-v` when source build permits;
3. profile the hot kernel and end-to-end path with NCU and a timeline/census;
4. dump PTX and final SASS from the exact binary or JIT cache artifact that was
   benchmarked using `cuobjdump`/`nvdisasm` or an equivalent exact-artifact
   route;
5. classify one primary and one secondary bottleneck;
6. write an optimization card with hypothesis, evidence, minimal change,
   expected SASS/ptxas/NCU/latency signals, risk, verification, and decision;
7. run a same-session order-balanced A/B or AB/BA and preserve raw samples.

Read and apply:

- `docs/WALLOSS-B200-PTX-SASS-OPTIMIZATION-POTENTIAL.md`;
- `$HOME/.codex/plugins/cache/qhy991/kersor/2.3.1+codex.20260728160500/skills/cuda-ptx-sass-optimization/SKILL.md`;
- its relevant metric-to-hypothesis, PTX/SASS audit, experiment, and workload
  policy references.

Inline PTX is allowed only after final-SASS evidence proves that ordinary CUDA
C++, CuTe, or an existing library cannot emit the required instruction shape.
It must be isolated, compile-time gated for SM100, default-off until accepted,
and have a correct fallback. Direct binary SASS patching is out of scope.

## Measurement and acceptance

Every performance candidate must:

- use one resident leased B200;
- use at least two warmups and five synchronized samples per arm;
- record order, all samples, median, range, hot-kernel time, total GPU busy,
  child-kernel count, graph launches, and outside-graph kernels;
- pass guard, smoke, faithful gate, negative control, and a candidate kill
  switch;
- compare the exact measured binary's ptxas/SASS/NCU evidence before and after;
- remain explicit and default-off before independent verification.

A default WIN requires at least 5% lower primary e2e latency and more than
`max(2%, 2 ms)` improvement. A faster micro-kernel below that bar is evidence,
not a campaign WIN. A bounded strategic ENABLE is legal only when it provides a
verified reusable source/disassembly/profiling substrate, has no tip regression,
and names a concrete consumer experiment.

Do not merge because registers fell, occupancy rose, SASS got shorter, or one
NCU stall metric improved. Reject or archive variants that spill into local
memory unless a large paired latency win justifies the trade.

## Initial direction frontier

The manager must register, prioritize, and ultimately disposition at least
these directions. It retains autonomy to add profile-, source-, composition-,
or worker-discovered directions with a hypothesis, falsifier, headroom citation,
and dependency.

### P1 — current native-GQA PTX/SASS/NCU census

Requalify the accepted native-GQA tip and produce the exact-artifact baseline:

- fresh stage/role/kernel census;
- top repeated kernel families and invocation coverage;
- ptxas resource table where available;
- compact SASS instruction table;
- NCU bottleneck classification;
- explicit end-to-end savings required from each candidate family.

This is measurement-only and is the evidence gate for later directions.

### P2 — fixed-index, KV, and layout glue

Audit the highest-coverage repeated gather/copy/fill/cat/layout kernels. Test
only source-reachable mechanisms supported by the census, including safe
32-bit indexing, index hoisting, vectorized aligned movement, reduced predicate
plumbing, cache policy, or dependency-closed fusion.

Expected evidence may include fewer `IMAD/IADD3/LOP3/SHF/MOV`, wider
`LDG/STG`, fewer global round trips or launches, and no new `LDL/STL`.

### P3 — normalization, residual, RoPE, solver, and pointwise portfolio

Isolated roles are likely below the e2e bar. Explore a portfolio or bounded
fusion only when their combined fresh coverage clears the bar. Audit reduction
dependencies, `SHFL`, `BAR/DEPBAR`, `MUFU`, conversions, register pressure,
and fusion-induced spills.

### P4 — exact M=32 BF16 GEMM and epilogue composition

Predecessor D5 measured all exact M=32 roles at `7.261614 ms`; a `1.20x`
blanket improvement saves only `1.210269 ms`. Do not repeat an ordinary
one-role replacement. Reopen only for a source-reachable exact-shape backend or
epilogue/composition seam whose measured aggregate ceiling can reach the
campaign bar.

### P5 — native-GQA FA2 instruction audit

The accepted FA2 family was about `2.316577 ms` over 360 launches in the D2
profile. Audit split-KV/combine, registers, spills, synchronization, and
small-shape policy. Patch or fork the vendor path only when exact SASS/NCU
evidence identifies a specific mechanism with enough aggregate headroom.

### P6 — bounded persistent/action megakernel

Use the census to find one dependency-closed region with sufficient aggregate
headroom. Model register, SMEM/TMEM, occupancy, grid size, synchronization, and
CUDA Graph capture before implementation. Do not retry a whole-model or
whole-call monolith.

### P7 — manager-autonomous discoveries

The manager may register and explore any target-valid direction derived from
fresh evidence. It must explain why inherited directions are adopted,
subsumed, skipped, parked, or abandoned. No direction may silently disappear.

## Required outputs

The campaign must preserve:

- a baseline PTX/SASS/NCU census tied to exact binary hashes;
- one compact per-variant resource and instruction diff table;
- optimization cards for every tested candidate;
- paired hot-kernel and e2e raw measurements;
- negative evidence and do-not-repeat rules;
- a final performance breakdown and a precise statement of whether the result
  is an operator optimization, bounded fusion, graph aggregation, or genuine
  bounded megakernel.

## Execution and termination

- Use Codex manager and Codex workers with `gpt-5.6-sol`, `xhigh`, and Fast mode
  disabled.
- Use one dependent worker at a time on one leased B200.
- Do not install or upgrade the shared environment.
- Prefer vendored/editable source under repository control; never edit stock
  `site-packages`.
- Preserve all rejected variants and archive every tested outcome.
- Repeated STOPs require an evidence-backed replan while budget remains.
- Finish only after every relevant memory item and registered direction is
  tested or evidence-closed, no worker is active, no parked/blocked direction
  remains, and `close-frontier` succeeds.

## Immediate manager action

1. sync and classify memory;
2. write `PLAN.md` and a baseline derivation audit;
3. register P1-P7 with dependencies and measured headroom citations;
4. dispatch P1 as the first bounded worker;
5. continue autonomously through verification, merge/archive, replan, and
   frontier closure.
