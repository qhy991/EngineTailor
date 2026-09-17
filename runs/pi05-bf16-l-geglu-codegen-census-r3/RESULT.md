---
slug: pi05-bf16-l-geglu-codegen-census-r3
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: strict_bf16_forward_candidate_cuda_event_ms
metric_before: 61.588335
metric_after: 61.588335
metric_direction: lower
sla_target: 56.921
metric_level: L2
cell: 13
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
recipe_outcomes: geglu-frontend-fusion-sm87-compute-floor=HELD;gemm-swiglu-epilogue-fusion=NOT_APPLICABLE;epilogue-transcendental-lowering=HELD;pi05-l-geglu-resource-dataflow-sm87=HELD;pi05-l-geglu-shared-seam-sm87=HELD;pi05-l-mlp-multiphase-sm87=HELD;header-jit-source-fusion=HELD
direction_id: l-geglu-codegen-census-r3
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact current-tip sm_87 cubin reproduced 61.588335 ms, while static compiler/SASS evidence established no legal source lever with a conservative 4.667335 ms complete-chain recovery to 56.921 ms.
direction_evidence: RESULT.md,runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/qualification.md,runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/timing/incumbent-census.json,runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/compiler/artifact-manifest.json,runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/compiler/static-census.md,runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/manifest.sha256
direction_reopen_trigger: A new timing-grounded legal accepted-source or repo-owned lowering mechanism whose conservative complete-chain bound is at most 56.921 ms without changing dual accumulators, either BF16 seam, exact tanh-GELU, or accepted output ownership.
summary: L_GEGLU EVIDENCE-CLOSED; the exact incumbent is correct and reproducible, but no admissible generated-code lever has a conservative bar-clearing ceiling.
---

# Pi05 BF16 L-GeGLU generated-code census R3

## 1. Memory

I read the campaign OBJECTIVE/PLAN and memory hook; the verified R3 L-down
census; the three pinned Pi05 documents; all required Pi05/R2 and WallOSS
results; and all seven recipes before measuring. The evidence already closes
global phasing, block-interleaved paired MMA, sequential shared-seam CuTe,
BM8 full-MLP ownership, approximate transcendentals, and tile/config sweeps.
The task therefore remained measurement-only: zero optimization candidates,
no product/default/vendor/kernel edits, and no NCU.

Recipe conclusions:

- `geglu-frontend-fusion-sm87-compute-floor` — **HELD**. The accepted fused
  dual projection already sustains 25.50 projection TFLOP/s at the real shape;
  this exact census found no separately calibrated pointwise or generated-code
  share capable of clearing the operator SLA.
- `gemm-swiglu-epilogue-fusion` — **NOT_APPLICABLE**. Its sm_100 long-M
  DeepGEMM mechanism deletes a standalone SwiGLU kernel. This incumbent is
  already one compact GeGLU value-epilogue on sm_87 and has no such adjacent
  round trip to remove.
- `epilogue-transcendental-lowering` — **HELD** as a constraint and diagnostic.
  Exact SASS confirms 64 EX2, 68 RCP, and branch/fixup lowering inside the
  value epilogue, but the recipe's approximate hardware-tanh route is forbidden
  by the accepted exact tanh-GELU contract. Static instruction count alone is
  not timing credit.
- `pi05-l-geglu-resource-dataflow-sm87` — **HELD**. The incumbent's 246
  registers and 81,920-byte shared allocation are high, but the exact kernel is
  spill-free and faster than every measured lower-resource dataflow. Resource
  relief alone remains non-evidence.
- `pi05-l-geglu-shared-seam-sm87` — **HELD**. The current two-accumulator
  SASS has only 32 mainloop LDSM and eight vector stores; the measured
  sequential shared-seam family expanded feed/layout work and remains closed.
- `pi05-l-mlp-multiphase-sm87` — **HELD**. The BM8 ownership family amplifies
  frozen-weight traffic by construction and cannot be relabelled as codegen
  cleanup of this accepted 1,408-CTA kernel.
- `header-jit-source-fusion` — **HELD** only as a reproducibility method. The
  timed Triton JIT object exported source/AST through cubin after timing and
  was byte-identically reassembled; no cross-library header seam exists and
  the recipe does not itself imply latency headroom.

## 2. Evidence

### Qualification and correctness

Task/contract hashes were
`689680205527f57467893b6a78e8cd926e9cbbc1556078145ffc1cba5391d26c`
and
`99838ce1f203219bfb635ea85511d7f453e387cef712b07d6387eaecffadd8eb`.
The measured source state was
`ca2fc4a0a9d37a6d285237eb12411e8916e6109b`, using only leased physical
GPU 0 in the pinned `.venv-gr00t`. The host is Orin sm_87 with 16 SMs. The
vendor probe and smoke passed; strict BF16 and quantization OFF were asserted;
and the direct accepted `BM64/BN128/BK64/GM8/W4/S3` dual-accumulator kernel was
used without fallback. No system setting or package was changed.

The literal positive gate printed `GATE PASS`: oracle self-delta `0`,
candidate/oracle relerr `3.906e-3 < 8e-3`, finite `(1,50,32)` action output.
The derived negative control correctly convicted skip-L at relerr
`1.169e+00`.

Across all 18 distinct real gate/up weight pairs, both fixed value seeds were
finite and exactly pair-deterministic (`max_pair_abs=0`). Maximum errors
against the exact two-projection-BF16-seam reference were:

| Seed | Max absolute output error | Max relative output error | Max gate/up BF16-round abs |
|---:|---:|---:|---:|
| 0 | 0.5 | 0.00335570 | 0.06234169 / 0.12475204 |
| 1 | 1.0 | 0.00342466 | 0.06239891 / 0.12285995 |

### Exact incumbent timing

The evidence-only driver performed 10 balanced warmups per scope followed by
30 retained CUDA-event and synchronized-wall samples per scope, alternating
leaf/chain order with no outlier deletion. Model/weight preparation,
allocations, compilation, and artifact export were excluded (`88.476968 s`
setup). The timed object identity was unchanged before/after timing. No prepack
or workspace was used.

| Scope | Clock | Min | Median | p90 | Max | Throughput at event median |
|---|---|---:|---:|---:|---:|---:|
| one real leaf | CUDA event ms | 3.420704 | 3.494480 | 3.564224 | 3.838304 | 24.96552 TFLOP/s |
| one real leaf | wall ms | 3.452880 | 3.536896 | 3.622705 | 3.918386 | — |
| 18-weight-pair chain | CUDA event ms | 61.439777 | **61.588335** | 63.045120 | 63.897152 | 25.49748 TFLOP/s |
| 18-weight-pair chain | wall ms | 61.486557 | 61.637550 | 63.113829 | 63.972745 | — |

Each leaf launches 1,408 CTAs on 16 SMs (88 one-CTA/SM waves), and the chain
reproduces the accepted approximately 61.9 ms range. The measured median misses
the 56.921 ms SLA by **4.667335 ms**, requiring **7.578%** chain recovery and
about **27.588 TFLOP/s**. Every raw sample, order, model-weight pointer, and
telemetry record is in
`runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/timing/incumbent-census.json`
(SHA256
`aaa581d719739e3eb24461f1420e35dd6bf8f93574bd8f60819fdbedf87b8222`).

### Exact executed-code ladder

The timed cubin is sm_87, 223,536 bytes, SHA256
`9eb26fc93beb65eaf255454af7a2aadb5385add176e906d50257ad916af19d4f`.
Reassembly of its exported PTX with the exact Triton-bundled CUDA 12.8 ptxas
produced the same bytes and hash. Resources are 128 threads, 246 registers,
81,920 dynamic shared bytes, zero static shared, zero stack/local/spills, and
53,504 bytes of function text.

The exact binary contains a two-slot async A/gate-W/up-W pipeline, 60 LDGSTS,
32 mainloop LDSM, and 128 BF16 HMMAs split 64/64 between the two live FP32
accumulator families. It then executes 64 gate plus 64 up BF16 projection
conversions; exact tanh-GELU lowering with 64 EX2, 68 RCP, and 64 branch-join
groups; gate/up multiply; 32 final BF16 packs; an eight-STS/eight-LDS layout
conversion; and eight vector output stores.

The complete compiler ladder, labels, instruction addresses, shared ownership,
control flow, resource data, static counts, and live-range observations are in
`runs/pi05-bf16-l-geglu-codegen-census-r3/evidence/compiler/static-census.md`.

## 3. Hypothesis

The testable decision hypothesis was: the exact generated-code ladder might
show avoidable source- or repo-owned-lowering work whose timing-grounded
conservative bound recovers at least 4.667335 ms while retaining two FP32
accumulators, both BF16 projection seams, exact tanh-GELU, and accepted compact
output ownership.

Counters are unavailable and this contract permits no candidate. A static
instruction count is not calibrated time. The only defensible conservative
credit for an unmeasured static edit is therefore 0.000 ms; its complete-chain
bound remains the measured 61.588335 ms. Required math/movement, protective
pipeline synchronization, tail ownership, or a forbidden direction receives
no source-reduction credit at all.

## 4. Try — decision card

No optimization candidate was built or timed. The single permitted try was
the exact incumbent census and this evidence-to-source audit:

| Apparent lever | Exact evidence and mechanism | Is it proven avoidable while preserving the contract? | Conservative complete-chain bound | Minimal surface and expected before/after signals | Risk and exact falsifier |
|---|---|---|---:|---|---|
| Fixed-shape/grouped-CTA address simplification | Runtime M/N/K lower to 109 IMAD, 159 IADD3, 116 LEA, 71 ISETP, 21 SEL, and associated MOV/SHF/LOP3 across the full function. N/K are exact multiples. | Some generic N/K control is logically unnecessary, but M=650 still needs a 10/64-row tail and no timing isolates entry/address cost. | **61.588335 ms** (0.000 ms defensible credit) | Accepted Triton source or repo-owned specialization lowering; expect fewer integer/predicate PTX/SASS, unchanged 128 HMMA/60 LDGSTS/8 STG, no resource regression, identical seam-reference error. | Cache fragmentation or tail drift. Falsified unless exact SASS proves the intended deletion and paired 18-pair timing reaches <=56.921 ms. |
| Exact-K mask deletion | K=2048 has exactly 32 BK64 chunks, yet TTIR masked loads and TTGIR async masks remain for A/gate/up; SASS copy predicates are retained. | The value tail is absent, but masks also protect generic pipeline prologue/termination. Static presence gives no dynamic cost. | **61.588335 ms** (0.000 ms credit) | Shape-specialized accepted source/lowering; expect fewer K predicate ops with identical two-slot LDGSTS/HMMA schedule and resources. | Async out-of-bounds or final-group corruption. Falsified by any seed/gate drift or chain above 56.921 ms. |
| Async wait/barrier/stage shaping | Two 40-KiB slots, wait `SB0,3` at 0x2a50, drain `SB0,0` at 0x4db0, nine commits, and seven barriers; exact copy ownership is mapped. | No synchronization is proven redundant. S2/S3 shared-seam variants already lost badly, and static listings expose no wait duration. | **61.588335 ms** (0.000 ms credit) | Triton pipeline lowering; expect changed wait/commit/barrier SASS with identical shared owners, 128 HMMAs, seams, stores, and correctness. | Slot race or lost overlap. Falsified by output drift, failure to clear 56.921 ms, or relabelling the forbidden shared-seam family. |
| A/gate/up fragment feed or HMMA reorder | 32 LDSM feed 128 interleaved HMMAs at 0x2b00--0x3a00; source-line mapping proves 64 gate and 64 up issues with old-accumulator dependencies. | Feed and accumulator dependencies are required; no counter or paired schedule identifies an avoidable issue gap. Lower-resource paired schedules were slower. | **61.588335 ms** (0.000 ms credit) | Accepted source or repo-owned scheduler/lowering; expect the same instruction multiset with changed order, no register/shared increase, exact results. | Longer dependency chain or new movement. Falsified unless intended SASS order changes and chain <=56.921 ms. |
| Register/live-range reduction | Ptxas reports 246 registers with no local/spills; `-plr` shows 182 live at loop entry and 197 at the tanh-to-multiply join. Both accumulator families remain live through their BF16 seams. | Pressure is real, but lower registers are not removed work. Measured lower-register dataflows lost tensor throughput. | **61.588335 ms** (0.000 ms credit) | Triton layout/scheduler lowering; expect lower REG with no LDL/STL/spills and unchanged math/output ownership. | Reloads, spills, or lower tensor throughput. Falsified by any local/spill traffic, error drift, or chain >56.921 ms. |
| Projection conversion/packing | `0x3d90--0x4d80` has 64 gate and 64 up `F2F.BF16.F32`, followed by register packing/shuffles. | Both projection rounds are observable, required seams. Only a semantics-preserving scheduling/packing change could remain, and none has calibrated credit. | **61.588335 ms** (0.000 ms credit) | Accepted source or conversion lowering; expect the same 128 BF16 conversions with fewer moves/shuffles, unchanged resources and seam-reference error. | Accidentally fusing away a BF16 round. Falsified by absent seam instructions, error drift, or chain >56.921 ms. |
| Exact tanh-GELU lowering | `0x4d90--0xb5a0` has 64 EX2, 68 RCP, 64 BSSY/BSYNC regions, and threshold/fixup alternatives; multiply continues to 0xc420. | Exact activation is required and approximate GELU is forbidden. Static branch/SFU volume does not establish its executed cost or a legal replacement. | **61.588335 ms** (0.000 ms credit) | Only a bit-faithful accepted-source/libdevice lowering is legal; expect fewer PTX/SASS with identical BF16 output and gate. | Numerical drift or unpriced alternate paths. Falsified by any gate/error change or failure to reach <=56.921 ms. |
| Final output layout conversion | `0xc430--0xd020` has 32 BF16 packs, eight STS, eight LDS, three barriers, and eight `STG.E.128` compact stores. | BF16 conversion and stores are required. The shared layout move is apparent, but no alternate accepted owner is proven or timed; scalar-store expansion was already a large reject signal. | **61.588335 ms** (0.000 ms credit) | Triton convert-layout lowering while retaining the accepted owner; expect fewer executed shared moves/barriers, same 32 packs/8 vector stores, no resource regression. | Incorrect lane/output mapping. Falsified by any mismatch or failure to reach <=56.921 ms. |
| Accumulator-zero/setup folding | Entry initializes two full FP32 accumulator families; each HMMA consumes an old accumulator. | Zero initial values are mathematically required. First-iteration folding is only a scheduler hypothesis with no timing calibration. | **61.588335 ms** (0.000 ms credit) | Repo-owned Triton lowering; expect fewer executed setup instructions and unchanged post-first-iteration dependencies. | Uninitialized values or added control. Falsified by either seed mismatch or chain >56.921 ms. |
| M-tail work removal | Eleven M tiles mean 128 CTAs own a last tile with only 10/64 valid rows; final vector stores are predicated. | Unused rows are visible, but changing their execution requires hybrid-tail or tile/config ownership, explicitly forbidden here. Static row fraction is not a timing ceiling. | **Not legal**; no admissible bound | No permitted surface under this task. Accepted BM64/BN128 ownership must remain. | Relabels a closed family; contract violation before timing. |
| Global phasing, shared seam, multiphase, interleaved prepack, TensorRT, or tile sweep | Prior campaign evidence measured or structurally closed every family; the TASK explicitly denies them. | They are not cleanup of the exact accepted generated path. | **Not legal** | None. | Contract violation; no result can nominate them. |

No row has a conservative bound at or below 56.921 ms, so no implementation
mechanism is nominated.

## 5. Judge

**STOP — `L_GEGLU EVIDENCE-CLOSED`.**

The current-tip incumbent is correctly dispatched, deterministic, free of
local memory/spills, bound to an exact sm_87 cubin, and reproducibly in the
accepted 61.9 ms range. The remaining 4.667335 ms / 7.578% requirement cannot
be assigned conservatively to any legal source/codegen mechanism without
unavailable dynamic evidence or a forbidden implementation experiment. Fewer
static instructions, speculative lower registers, or prettier PTX would not
satisfy the pre-registered bar.

There is no performance WIN, no default change, no source variant, and no
VERDICT docstring to add: the contract allowed zero candidates and the
incumbent variant portfolio remains unchanged. No new transferable lesson was
created beyond the seven consulted recipes, so no recipe draft was padded.
`scripts/bench_progress.sh` was not run because this STOP makes no latency
claim. Evidence is intentionally untracked for supervisor archive; the worker
branch carries only the required empty evidence handoff commit.

TASK-DONE pi05-bf16-l-geglu-codegen-census-r3
