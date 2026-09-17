---
slug: pi05-bf16-l-down-codegen-census-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: strict_bf16_forward_candidate_cuda_event_ms
metric_before: 34.124769
metric_after: 34.124769
metric_direction: lower
sla_target: 30.922
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: bf16-gemm-nt-largek-sm87-cublas-fallback=HELD;largek-bf16-gemm-occupancy-reload-tradeoff-sm87=HELD;pi05-l-geglu-resource-dataflow-sm87=NOT_APPLICABLE;pi05-l-geglu-shared-seam-sm87=NOT_APPLICABLE;header-jit-source-fusion=HELD;walloss-b200-m32-gemm-portfolio=NOT_APPLICABLE
direction_id: l-down-incumbent-codegen-census-r3
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact current-tip sm_87 cubin reproduced 34.124769 ms, while static compiler/SASS evidence established no legal source lever with a conservative 3.202769 ms complete-chain recovery to 30.922 ms.
direction_evidence: RESULT.md,runs/pi05-bf16-l-down-codegen-census-r3/evidence/qualification.md,runs/pi05-bf16-l-down-codegen-census-r3/evidence/timing/incumbent-census.json,runs/pi05-bf16-l-down-codegen-census-r3/evidence/compiler/artifact-manifest.json,runs/pi05-bf16-l-down-codegen-census-r3/evidence/compiler/static-census.md,runs/pi05-bf16-l-down-codegen-census-r3/evidence/manifest.sha256
direction_reopen_trigger: A new timing-grounded legal source or repo-owned lowering mechanism whose conservative complete-chain bound is at most 30.922 ms without changing accepted BM128/BN256 ownership.
summary: L_DOWN EVIDENCE-CLOSED; the incumbent is correct and reproducible, but the generated-code census proves no admissible bar-clearing follow-on.
---

# Pi05 BF16 L-down generated-code census R3

## 1. Memory

I read the campaign OBJECTIVE/PLAN and memory hook; the three pinned Pi05
documents; the five local Pi05/R2 results; the remote WallOSS P4 result; and
all six recipes before measuring. The evidence already closes smaller-BM
CuTe, same-tile CuTe S2/S3, Stream-K, split-K, hybrid-tail, and config-sweep
relabellings. The task therefore remained measurement-only: zero optimization
candidates, no product/default/vendor/kernel edits, and no NCU.

Recipe conclusions:

- `bf16-gemm-nt-largek-sm87-cublas-fallback` — **HELD**. The accepted direct
  large-K NT Triton kernel, not cuBLAS fallback, is the reproduced incumbent.
- `largek-bf16-gemm-occupancy-reload-tradeoff-sm87` — **HELD**. The exact
  cubin uses 255 registers and 147,456 dynamic shared bytes for BM128/BN256
  reuse. Lower resource counts alone would not establish a win.
- `pi05-l-geglu-resource-dataflow-sm87` — **NOT_APPLICABLE**. This census is
  the 18-weight L-down GEMM, not the adjacent GeGLU producer/dataflow seam.
- `pi05-l-geglu-shared-seam-sm87` — **NOT_APPLICABLE**. No GeGLU shared-memory
  seam executes inside the measured leaf, though the recipe still constrains a
  separate conditional campaign phase.
- `header-jit-source-fusion` — **HELD** as a reproducibility method. The timed
  JIT object exported source/AST through cubin after timing and was
  byte-identically reassembled; it does not itself imply latency headroom.
- `walloss-b200-m32-gemm-portfolio` — **NOT_APPLICABLE**. Its sm_100 M32
  instruction family and portfolio dispatch do not transfer to this sm_87
  M650 fixed-tile census; its warning against treating resource counts as
  performance evidence remains consistent with this STOP.

## 2. Evidence

### Qualification and correctness

Task/contract hashes were
`4dbe505af0a2fbcc6b851768a1a19dd41802164b238731df8e15a389151c2260`
and
`c92d186f92067cab13485566bb4d21b7e499e82df7e6a04c4395f40f030e2902`.
The measured source state was
`ca2fc4a0a9d37a6d285237eb12411e8916e6109b`, using only leased physical
GPU 0 in the pinned `.venv-gr00t`. The host is Orin sm_87 with 16 SMs. The
vendor probe and smoke passed, quantization was OFF, and the default down
signature selected `BM128/BN256/BK64/GM8/W8/S4`. No system setting or package
was changed.

The literal positive gate printed `GATE PASS`: oracle self-delta `0`,
candidate/oracle relerr `3.906e-3 < 8e-3`, finite `(1,50,32)` action output.
The derived negative control correctly rejected skip-L at relerr `1.169e+00`.

Across all 18 distinct real model weights, both fixed value seeds were finite
and exactly pair-deterministic (`max_pair_abs=0`). Maximum error against the
FP32 reference was:

| Seed | Max absolute error | Max relative error |
|---:|---:|---:|
| 0 | 0.24423218 | 0.00319923 |
| 1 | 0.24421692 | 0.00326737 |

### Exact incumbent timing

The evidence-only driver performed 10 balanced warmups per scope followed by
30 retained CUDA-event and synchronized-wall samples per scope, with no
outlier deletion. Model/weight preparation, allocations, compilation, and
artifact export were excluded (`87.620854 s` setup). The timed object identity
was unchanged before/after timing. No prepack, persistent workspace, or
temporary workspace was used.

| Scope | Clock | Min | Median | p90 | Max | Throughput at event median |
|---|---|---:|---:|---:|---:|---:|
| one real leaf | CUDA event ms | 1.905472 | 1.957760 | 2.001472 | 2.181376 | 22.28095 TFLOP/s |
| one real leaf | wall ms | 1.939016 | 1.998938 | 2.060939 | 2.383506 | — |
| 18-weight chain | CUDA event ms | 34.066048 | **34.124769** | 34.181824 | 34.314945 | 23.00891 TFLOP/s |
| 18-weight chain | wall ms | 34.114406 | 34.170440 | 34.245385 | 34.455309 | — |

The chain executes 48 CTAs on 16 SMs (three waves) for every weight and
reproduces the accepted approximately 34.15 ms range. The current median misses
the 30.922 ms SLA by **3.202769 ms**, requiring **9.385%** chain recovery and
about **25.392 TFLOP/s**. Before/after telemetry remained non-thermal (about
41.7 C before, 44.4 C after); all raw samples, order, and telemetry are in
`runs/pi05-bf16-l-down-codegen-census-r3/evidence/timing/incumbent-census.json`
(SHA256
`b1f83118798a0ffbaafbd31b18a98737ef5411540c9169f15b9bdda8dab1b078`).

### Exact executed-code ladder

The timed cubin is sm_87, 80,096 bytes, SHA256
`2ff1976d8c3e9d57110ea5e2d70b7db9a333a1d7f63ece78679f40a3c7a03c48`.
Reassembly of its exported PTX with the exact Triton-bundled CUDA 12.8 ptxas
produced the same bytes and hash. Resources are 256 threads, 255 registers,
147,456 dynamic shared bytes, zero static shared, zero stack/local/spills, and
17,792 bytes of function text.

The generated code has:

- three 48-KiB shared pipeline slots, 48 static LDGSTS and eight commits;
- a repeated K-loop wait/barrier, 32 mainloop LDSM, and all 128 static
  `HMMA.16816.F32.BF16` issue instructions with explicit old-accumulator
  dependencies;
- 64 FP32-to-BF16 pack instructions;
- a shared-memory output-layout conversion with 16 STS, 16 epilogue LDSM, and
  barriers;
- the accepted 16 vector output stores with M-tail predicates.

The complete compiler ladder, SASS operands/addresses, CFG, resource output,
instruction census, and live-range limitation are mapped in
`runs/pi05-bf16-l-down-codegen-census-r3/evidence/compiler/static-census.md`.
CUDA 12.8 nvdisasm cannot render its optional life-range column for a
255-register cubin, but ptxas, ELF/cuobjdump, PTX SSA, and exact SASS operands
independently prove the resource state, lack of spills, and long accumulator
lifetimes.

## 3. Hypothesis

The testable decision hypothesis was: the exact generated-code ladder might
show avoidable source- or repo-owned-lowering work whose timing-grounded
conservative bound recovers at least 3.202769 ms while retaining BM128/BN256
reuse, accepted warp/output ownership, and correctness.

Because counters are unavailable and the contract permits no candidate, a
static instruction count is not calibrated time. The only defensible
conservative credit for an unmeasured static edit is therefore 0.000 ms; its
complete-chain bound remains the measured 34.124769 ms. Work that is
mathematically required, protects the pipeline, implements the M tail, or is
already a forbidden direction receives no source-reduction credit at all.

## 4. Try — decision card

No optimization candidate was built or timed. The single permitted try was
the exact incumbent census and the following evidence-to-source audit:

| Apparent lever | Exact evidence and mechanism | Is it proven avoidable? | Conservative complete-chain bound | Minimal surface and expected signals | Risk and exact falsifier |
|---|---|---|---:|---|---|
| Exact M/N/K specialization and grouped-CTA simplification | Runtime dimensions lower to substantial entry address math: 264 IMAD, 87 LEA, 82 ISETP, 45 IADD3, 24 SEL across the full function. N and K are exact multiples. | Some generic N/K control is logically unnecessary at this one shape, but M=650 still needs a 10-row tail and no timed evidence isolates the entry/control cost. | **34.124769 ms** (0.000 ms defensible credit) | Current Triton source or repo-owned specialization lowering; expected fewer integer/predicate SASS, unchanged 128 HMMA/48 LDGSTS/16 STG, no worse resources, identical FP32-reference error. | Compile/cache fragmentation and tail drift. Falsified unless paired 18-weight timing reaches <=30.922 ms and SASS proves the intended instructions disappeared. |
| K-mask removal for exact `K/BK=256` | TTIR masked loads at 79/81; TTGIR async masks at 97--174; SASS carries copy predicates. | The exact K value has no partial chunk, but the predicate feeds safe generic cp.async behavior. Static presence does not give its dynamic cost. | **34.124769 ms** (0.000 ms credit) | Shape-specialized source/lowering; expected fewer K predicate ops with identical 48 LDGSTS placement and cubin target/resources. | An off-by-one async read is silent corruption. Falsified by any seed/gate drift or a result above 30.922 ms. |
| Async stage/wait/barrier shaping | Three shared slots; `DEPBAR.LE SB0,4` at 0x2430, commits at 0x2fb0/0x33b0, protective barriers at 0x2450/0x2d60, final `SB0,0` drain. | No wait/barrier is proven redundant. The same-tile S2/S3 family was already slower, and static listings expose no wait duration. | **34.124769 ms** (0.000 ms credit) | Triton pipeline lowering; expected changed wait/commit SASS with the same stage ownership, HMMA count, stores, and correctness. | Shared-slot race or loss of overlap. Falsified by changed output or failure to clear 30.922 ms; S2/S3 relabelling is forbidden. |
| LDSM/HMMA scheduling or feed-chain reorder | 32 mainloop LDSM feed 128 HMMAs at 0x25b0--0x3490; old-accumulator operands expose long repeated/rotated chains. | Operand dependencies are required; no counter or paired schedule shows an avoidable issue gap. Prior same-tile CuTe work did not transfer. | **34.124769 ms** (0.000 ms credit) | Repo-owned lowering/scheduler; expected same instruction multiset but changed addresses/order, no resource increase, identical results. | Longer dependency chains or register growth. Falsified unless exact SASS changes as intended and chain <=30.922 ms. |
| Register/live-range reduction | Ptxas and ELF report 255 registers, with no local memory or spills; accumulator values live from setup through conversion. | Pressure is real, but lower registers are not removed work and can reduce reuse or increase reloads. Three-wave geometry comes from grid size; no occupancy counter proves register headroom. | **34.124769 ms** (0.000 ms credit) | Triton layout/scheduler lowering; expected lower REG with no LDL/STL/spills and unchanged math/store ownership. | Reloads, spills, or slower scheduling. Falsified by any local/spill instruction, error drift, or chain >30.922 ms. |
| Accumulator conversion/shared epilogue simplification | 64 F2FP plus 16 STS, 16 MT88 LDSM, barriers, and 16 STG at 0x34e0--0x44c0. | BF16 conversion and 16 output stores are required. The intermediate layout transform appears costly statically but is required by current MMA-to-output ownership; no calibrated time proves avoidable share. | **34.124769 ms** (0.000 ms credit) | Triton convert-layout lowering while preserving the accepted output owner; expected fewer shared-layout instructions/barriers, same 64 packs/16 stores, no resource regression. | Incorrect lane/output mapping. Falsified by any mismatch or failure to reach <=30.922 ms. |
| Accumulator zero/setup folding | Mutually exclusive setup paths contain accumulator zeroing before `.L_x_4`; HMMAs then consume old accumulators. | A zero initial value is mathematically required. Folding it into first-iteration MMA is only a scheduler hypothesis with no timing calibration. | **34.124769 ms** (0.000 ms credit) | Repo-owned Triton lowering; expected fewer executed setup instructions with unchanged HMMA math and accumulator dependencies after iteration one. | Uninitialized accumulator or new control path. Falsified by either seed mismatch or chain >30.922 ms. |
| M-tail work removal | Six M tiles mean eight of 48 CTAs own the final row tile, where only 10/128 rows store; final STGs are predicated. | The unused output rows are visible, but changing their execution requires smaller-BM or hybrid-tail ownership, both explicitly closed/forbidden. Static row fraction is not a timing ceiling. | **Not legal**; no admissible bound | No permitted surface under this task. Accepted BM128/BN256 ownership must remain. | Relabels a closed family. Any such proposal violates the decision contract before timing. |
| Tile/config, Stream-K, split-K, or alternate mainloop | Prior campaign memory already measured or closed these families. | They are not generated-code cleanup of the accepted incumbent and are expressly forbidden here. | **Not legal** | None. | Contract violation; no result can nominate them. |

No row has a conservative bound at or below 30.922 ms, so no follow-on
mechanism is nominated.

## 5. Judge

**STOP — `L_DOWN EVIDENCE-CLOSED`.**

The current-tip incumbent is correctly dispatched, deterministic, free of
local memory/spills, bound to an exact sm_87 cubin, and reproducibly in the
accepted 34.15 ms range. The remaining 3.202769 ms / 9.385% requirement cannot
be assigned conservatively to any legal source/codegen mechanism without
unavailable dynamic evidence or a forbidden implementation experiment.
Fewer static instructions, speculative lower registers, or a visually simpler
PTX listing would not satisfy the pre-registered bar.

There is no performance WIN, no default change, no source variant, and no
VERDICT docstring to add: the contract allowed zero candidates and the
incumbent variant portfolio remains unchanged. Evidence is intentionally
untracked for supervisor archive; the worker branch carries only the required
empty evidence handoff commit.

TASK-DONE pi05-bf16-l-down-codegen-census-r3
