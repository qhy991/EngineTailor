# OBJECTIVE — Pi05 strict-BF16 PTX/SASS GEMM R3 below 170 ms

## Fixed target

| Field | Value |
|---|---|
| Model | Pi05 / `pi05_libero_base` |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Hardware | One NVIDIA Jetson AGX Orin, `sm_87`, physical GPU 0 |
| Engine | `omoe` only |
| Workload | B=1, exactly three cameras, one `(1, 50, 32)` action chunk, exactly ten flow steps |
| Precision | Strict BF16 weights and BF16 candidate outputs; quantization OFF |
| Primary metric | Warm full `forward_candidate` CUDA-event median, lower is better |
| Secondary metric | Same-process wall median |
| Current cumulative tip | `3a3b9d99`; accepted Pi05 code at `9515ac0` |
| Accepted current-tip result | **190.276161 ms** CUDA-event median |
| Absolute SLA | **<170.0 ms** |
| Acceptance | Unchanged `python -m omoe.gate_pi05 10`, negative control, two-seed stability |

Every timed call consumes fresh image, language, and noise and recomputes V, L,
all ten A steps, and output. FP16, FP8, INT8, quantization, fewer cameras,
fewer flow steps, stale observation reuse, changed oracle/gate semantics, and a
relaxed quality bar are forbidden.

Manager and workers use Codex `gpt-5.6-sol`, reasoning effort `xhigh`, standard
service tier, with Fast mode disabled. One physical GPU means at most one
worker may own GPU 0.

## Owner authorization and manager boundary

The owner explicitly continues Cell 13 from the merged strict-BF16
**190.276161 ms** tip and asks for direct PTX/SASS-guided optimization. This
opens a distinct R3 successor; it does not reopen any rejected R1/R2 kernel.

The bootstrap owner may create this objective, register the eligible successor,
initialize the campaign, and launch the durable loop. After launch, only the
OMOE manager chooses directions and dispatches workers; workers implement one
bounded TASK in isolated worktrees; the deterministic supervisor verifies and
merges. The bootstrap agent must not implement candidates on `main`.

## Required current-tip evidence

Read before planning:

- `docs/PI05-BF16-QKV-ROPE-MERGE.md`;
- `docs/PI05-BF16-UNDER170-NSYS.md`;
- `docs/PI05-BF16-GEMM-FRONTIER-R2.md`;
- `runs/pi05-bf16-l-down-sm87-mainloop/RESULT.md`;
- `runs/pi05-bf16-l-down-large-tile-r2/RESULT.md`;
- `runs/pi05-bf16-l-geglu-resource-dataflow/RESULT.md`;
- `runs/pi05-bf16-l-geglu-shared-seam-r2/RESULT.md`;
- `runs/walloss05-b200-m32-gemm-epilogue-p4/RESULT.md`;
- recipes `bf16-gemm-nt-largek-sm87-cublas-fallback`,
  `largek-bf16-gemm-occupancy-reload-tradeoff-sm87`,
  `pi05-l-geglu-resource-dataflow-sm87`,
  `pi05-l-geglu-shared-seam-sm87`,
  `header-jit-source-fusion`, and
  `walloss-b200-m32-gemm-portfolio`.

The current L-down contract is exact:

- input `[650,16384]`, weight `[2048,16384]`, output `[650,2048]`;
- contiguous strict-BF16 operands/output and FP32 accumulation;
- 18 distinct frozen `[N,K]` weights;
- incumbent Triton `BM128/BN256/BK64/GM8/W8/S4`;
- 48 CTAs, exactly three waves on 16 SMs;
- real 18-layer chain about **34.15 ms / 22.9 TFLOP/s**;
- admission **≤30.922 ms / ≥25.4 TFLOP/s**.

The archived incumbent binary used 255 registers/thread, 147,456 B shared
memory, no local/spill traffic, and statically contained 128 HMMA, 48 LDGSTS,
48 LDSM, 16 STG, 20 barrier-class instructions, and two DEPBAR instructions.
These are attribution facts, not acceptance metrics.

## Non-repetition boundary

Do not repeat or relabel:

- smaller-BM `{64,32}` CuTe L-down variants;
- same-BM128/BN256 tile-major CuTe S2/S3 mainloops;
- legacy Stream-K, deterministic split-K, hybrid-tail, or tile-only Triton
  configuration sweeps;
- native-layout CUTLASS, TensorRT strict-BF16 L-MLP, global phased GeGLU,
  shared-seam sequential CuTe GeGLU, or BM8 full-MLP ownership;
- direct SASS binary/hex patching without reproducible PTX/CUDA source;
- a candidate justified only by lower registers, fewer instructions, or a
  faster synthetic weight.

R2 already implemented explicit CuTe `cp.async` + BF16 MMA at the same logical
tile. A new inline-PTX kernel is legal only if its pre-implementation card
shows a materially different warp ownership, operand-feed, pipeline, or
epilogue mechanism in generated `sm_87` SASS.

## Initial R3 frontier

The manager may reorder or evidence-close these directions, but it must begin
with a fresh current-tip binary census and may dispatch only a mechanism with a
conservative complete-chain ceiling above the admission bar.

1. **Incumbent generated-code and dependency census.** Reproduce the accepted
   leaf/18-layer timing, export Triton TTIR/TTGIR/LLVM/PTX/cubin and exact
   `nvdisasm` control-flow/dependency listings, and map HMMA issue groups,
   LDGSTS/LDSM placement, barriers, register live ranges, shared-memory stages,
   tail predicates, and epilogue stores. This is measurement-only and must name
   one falsifiable source/codegen lever or evidence-close L-down.
2. **Incumbent-source PTX shaping.** Prefer modifying the accepted Triton
   source or a repo-owned pinned lowering/code-generation surface over replacing
   its proven warp/output mapping. Candidate mechanisms include removing a
   measured redundant dependency/barrier, improving load/MMA overlap, or
   preserving the accepted 16-store epilogue while changing operand feed.
   Generated code must target `sm_87` and remain reproducible from source.
3. **Distinct inline-PTX operand-feed schedule.** Only after direction 1 proves
   a concrete instruction/data-dependency gap, a worker may build one
   source-owned CUDA/inline-PTX candidate that preserves BM128 weight reuse and
   the incumbent's efficient warp/output ownership while using a measurably
   different producer/consumer or software-pipeline schedule. It may not clone
   the rejected CuTe S2/S3 bodies.
4. **Accepted dual-GeGLU codegen shaping.** If L-down is evidence-closed, apply
   the same census-first method to the accepted
   `M=650,K=2048,N=16384` dual-GeGLU kernel. Preserve its dual-accumulator
   dataflow and BF16 projection seam; attack only a measured redundant
   LDSM/movement/barrier or epilogue instruction bucket. Do not reopen phased or
   shared-seam candidates.

Direct DeepGEMM substitution is ineligible unless a worker first proves dense
strict-BF16 `sm_87` support and a stronger instruction path than the incumbent.
The remote B200 M32 result is an ANTI: a lower-resource Triton body that emits a
weaker instruction family is not a candidate.

## Worker protocol and acceptance

Every implementation TASK must:

1. start from the latest merged cumulative tip;
2. pin one exact shape, one mechanism, a candidate cap, wall budget, admission
   bar, and falsifier;
3. run smoke and reproduce incumbent timing before edits;
4. export before/after PTX, cubin, `ptxas` resources, `cuobjdump` resources, and
   `nvdisasm` SASS/control-flow summaries;
5. reject wrong-arch code, local memory, spills, or silent fallback;
6. use exact real tensors and all 18 distinct weights, with frozen preparation
   outside timed intervals;
7. screen exact leaf first, then the complete 18-layer chain;
8. run same-process opposite-order A/B with at least ten warmups and thirty
   measured calls per arm, CUDA-event and wall samples, without outlier deletion;
9. sample clocks, power, and thermal state read-only; never mutate power mode,
   clocks, or governors;
10. run Nsight Systems only for a chain survivor to prove the full-action bucket
    fell without shifting work elsewhere;
11. retain named rejected variants and a literal default-OFF rollback;
12. pass two-seed stability, positive gate, negative control, smoke, guard, and
    strict task-contract handoff before any merge.

Nsight Compute counters are denied on this host and must not be invented.
PTX/SASS counts diagnose a mechanism; CUDA-event chain/e2e timing decides it.
A default-ON incremental WIN requires supervisor-green correctness plus either
at least 1% full e2e or at least 1.5 ms same-process full e2e improvement. The
campaign WIN remains a verified merged strict-BF16 median below 170 ms.

## Floor continuation and budget

This successor begins in Phase 3 with the accepted path/baseline phases recorded
from the cited Pi05 runs. Batched and quantization phases are contract-forbidden.
Three consecutive STOPs trigger manager replan while a distinct legal mechanism
and budget remain.

- Python:
  `/home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/python`
- weights: `/home/wwxq/Projects/models/pi05_libero_base`
- temporary root: `/home/wwxq/anonymous/ane-data/tmp`
- no package installation/upgrade, sudo, stock `site-packages` edits, or
  external repository mutation.

| Knob | Value |
|---|---:|
| `max_parallel_workers` | 1 |
| `max_tasks` | 5 |
| `max_wall_hours` | 96 |
| `min_e2e_gain` | 0.01 |
| `max_consecutive_stops` | 3 |
| `auto_merge` | true |

Stop successfully only after `<170.0 ms` is independently verified and merged,
or after the current-tip census and every legal R3 mechanism are
evidence-closed. Budget exhaustion with unresolved mechanisms is
`stopped_incomplete`.
