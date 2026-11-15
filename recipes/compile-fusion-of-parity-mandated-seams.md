---
id:          compile-fusion-of-parity-mandated-seams
op:          rmsnorm+rope
technique:   graph-compile-fusion
bottleneck:  launch-bound
hardware:    applegpu_g13s (Apple M1 Pro, 14-core GPU, Metal 4)
regime:      decode, B=1, prompt=512 output=128, max-context=2048
verdict:     WIN
effect:      1748 -> 1071 non-view graph primitives per decode token (-677, -38.7%); product A/B median block B/A 0.874252 (-12.575%); re-proved on the flipped default at 15.181060 -> 13.147868 ms/token (-13.393%) with the reverse-direction A/B at 1.154501 (+15.450%); costs +177.80 MiB peak (2.1470 -> 2.3206 GiB, 19.60% of the recommended working set)
evidence:    GATE PASS with the anchor UNMOVED — teacher-forced 126/128 = 98.438%, sequential B=4 63/64 = 98.438%, split-prefill 2/2, Paris — negative control convicted 0/128 and 0/64; independent supervisor verify ALL GREEN; merged e718f0f, record 5488c48; runs/jev-vision-tower-accept/RESULT.md (Jev vision tower: registered bench ADMITTED at +2.12% suite, 12/12 valid blocks, e2e probabilities byte-identical on all 72 gate rows); runs/jev-vision-tower-2-enable/RESULT.md (the whole pre-block including patch_embed is NOT bit-exact on the 4820-patch grid, so the adopted variant keeps patch_embed and the h+pos add eager and memoizes the interpolated pos/rpe tables)
source:      runs/mlx-compile-parity-seams, runs/mlx-compile-seams-default, runs/mlx-compile-seams-extend
date:        2026-07-25
transfer:    Qwen3-0.6B / Apple M4 / BF16 / synchronized B1 P512 O128 (2026-10-02), runs/m4-compile-parity-seams: 5/5 positive alternating paired blocks, median paired gain 5.211628%; median arm medians 17.588073 -> 16.772755 ms/token (headline median-gain block 17.588073 -> 16.671448); real-question gate 220/222 unchanged, control 0/222 convicted, 16/16 frozen answers identical, supervisor ALL GREEN and campaign integration f9bc609; +99.18 MiB measured peak; no asynchronous product-path claim | same target, runs/m4-attention-consumer-compile: wider pure prefix/input-norm-prefix/mask-free-tail composition DID_NOT_HOLD the predeclared1% median anchor (-0.610710,+0.880049,+0.622836%;1/5,5/5,5/5 positive); restored final source independently green with16 identical pairs, prototype source not admitted; dynamic boolean-mask shapeless capture unsupported | same target (2026-10-03), runs/m4-decoder-block-compile: complete explicit-state decoder block HELD, 5/5 positive alternating pairs median2.095172%; arm medians19.169270->18.722515ms/token;220/222 and16 identical answers, independent ALL GREEN/integration16955ccf;276 boundary cases and6216 real layer states exact; native capacity buckets with array offsets, peak+48bytes; full decode-step scope remains separate | same target (2026-10-03), runs/m4-full-decode-step-compile: explicit-weight and immutable-weight whole-step boundaries DID_NOT_HOLD the immutable old1% anchor: median-0.519142344% (2/5positive), +0.913431309% (5/5positive), all20 arms220/222. Restored accepted block independently green/16 identical answers; prototypes not semantically admitted. OWNER-STABLE-GAIN.md explicitly reopens threshold-only variant for new separate positive confirmations; old STOP remains unchanged | same target accepted16955ccf, dated owner-amended separate confirmations (continuation/bootstrap): full-step median1.329903263693005% but4/5positive fails stability; old prefix/tail alternatives -2.173936135134101%/-2.2009650602989965%,0/5positive each. All30 numeric arms220/222; short cloned/retained full-state screens are not E2E recovery. Block stays selected; no failed redraw | MiniCPM5-2B / Apple M4 / BF16 / agent-v1 B1 ctx4096 o256 (2026-10-04), runs/minicpm-local-parity-compile; combined ordered local compilation plus instance-owned position tables HELD, worker2.498540% and fresh manager3.494724% request gains in separate40-arm v2 sets, upper95%0.979815/0.972367;430/433 EN262/262 ZH168/171, corrupt0/433, all16 complete frozen answers identical; independent quality green, integration b2b69a71, peak+47201228bytes; no separate seam/table gain attribution, no larger-graph or public-delivery qualification claim | Qwen3-0.6B / Apple M1 Pro / 1K-16K ctx tiers 2026-10-24 DID_NOT_HOLD as the admitted lever: replacing the two parity seams with mx.fast norm/RoPE plus an async_eval lookahead cut suite TPOT 64.237->57.228 ms (-10.9 %, p 0.00098, gate 218/218), op probe 44.28 ms faster per 1K prefill, yet the candidate stayed 6.9-9.7 % slower than stock mlx_lm and every 1K TTFT guard fired (see macos-compressor-first-touch-voids-cross-process-ttft), runs/qwen3-m1pro-ctx, m1pro-seams-only, m1pro-seams-blocksoff | MiniCPM-OCR-Jev / M1 Pro / BF16 vision tower 2026-10-30, runs/jev-vision-tower-accept, runs/jev-vision-tower-2-enable: HELD for the tower body compiled on the exact grid-thw values (+2.12% suite, bit-exact); the whole pre-block including patch_embed DID_NOT_HOLD bit-exactness on the 4820-patch grid, because moving the conv3d and the h+pos add across the compile boundary changes rounding - keep the parity-mandated seam eager and memoize the interpolated pos/rpe as verbatim cached arrays
model-scope: dense-transformer, gqa; plus a compiled vision tower whose interpolated position tables and patch_embed add are parity seams (Jev, 2026-10-30)
preconditions: a cross-backend parity seam replaced a fused vendor kernel with an explicit elementwise chain; the decode step is dispatch-bound (measure per-kernel dispatch cost and the elementwise share FIRST); the framework has a graph compiler that preserves the op order it is given; the seam runs on fixed shapes at decode
failure-modes: reverting to the native fused kernel instead of compiling the explicit chain (re-breaks the parity the seam exists to protect); reordering a cast to enable a fusion; assuming every surviving elementwise op is fusable, OR treating a measured barrier as impassable (one CSE barrier here was later defeated); compiling across a shape that changes per step, which thrashes recompilation; claiming e2e proportional to the launch-count cut
code: enginetailor/models/minicpm/candidate.py:LocalSeams,LocalSeams.bind,LocalSeams.table,LocalSeams.norm_call,LocalSeams.rope_call,LocalSeams.close; enginetailor/models/mlx/runner.py:_compiled_rmsnorm_body,_compiled_rope_body,_compiled_weight_rmsnorm,_compiled_table_rope,_assert_order_preserving; enginetailor/models/mlx/candidate_compile_seams.py:install; enginetailor/models/mlx/m4/kernels.py:_compiled_rmsnorm_body,_compiled_rope_body,_compiled_weight_rmsnorm,_compiled_table_rope; enginetailor/models/mlx/m4/kernels.py:_decoder_block_body,_decoder_block_call,install; enginetailor/models/jev/kernels.py:CompiledVisionTower,CompiledVisionTower.install,CompiledVisionTower.preblock_weight,enabled
---

## Mechanism

Cross-backend numerical parity work replaces a vendor's *fused* kernel with an
explicit operation sequence matching a reference's cast and ordering seams. On
this target that is what repaired sequential B=4 from 62/64 FAIL to 63/64 PASS
(`cross-backend-norm-rope-cast-parity`), and memoizing the position-only tables
then recovered the host recompute (`parity-seam-table-memoization`).

Neither of those touched the **kernel count**. The parity seam's standing cost
is that one fused launch became a dozen tiny elementwise launches, and on a
dispatch-bound step that is nearly pure overhead. Measured here before any code
was written: a decode token issued **1748** non-view graph primitives, **1353**
of them tiny elementwise ops (`Multiply` 451, `AsType` 226, `Add` 225, `Square`
113, `Sum` 113, `Rsqrt` 113, `Negative` 56, `Full` 56), at a measured
**2.963 µs** per dependent-chain dispatch (R² 0.9998) — **4.009 ms = 26.0%** of
a 15.427 ms/token step, against a bytes floor of 6.619 ms/token.

**The lever is the graph compiler, not the native fused kernel.** Reverting to
the vendor's fused RMSNorm/RoPE would re-break the parity that the seam exists
to protect — it is a recorded loser, not a shortcut. A graph compiler fuses
*the ops you give it, in the order you give them*, so the oracle's cast order
survives the fusion. That is what makes this safe to apply to a seam whose whole
purpose is parity, and it is why the gate counts came back **identical**
(126/128, 63/64, 2/2, Paris), not merely above threshold.

Existence proof to look for before building: the same graph already contained
**28 compiled primitives** (mlx-lm's own SwiGLU), which shows the compiler
collapses a compiled subgraph into a single primitive on this device.

## Why it is worth measuring the dispatch cost first

The dispatch-cost model turned out to be predictive to **2.3%**: 677 kernels
removed × 2.963 µs = 2.006 ms predicted, against 1.960 ms measured. A model that
accurate is a genuine falsifier — it lets you size the lever before building it,
and it makes a later divergence a signal rather than noise.

It also sets the floor. Dispatch-cutting can never go below the bytes floor, and
each cut makes the remaining dispatch share a smaller fraction of a smaller step
(G7 sub-linearity). Here the step went 15.427 → 13.148 ms while the 6.619 ms
bytes floor went from 42.9% to **50.3%** of it — after one pass, bytes became the
majority term and the lever class changed.

## Where it saturates — measure, do not extrapolate

M4 stateful boundary transfer (2026-10-03), `runs/m4-decoder-block-compile`:
one pure function from input norm through final residual, including explicit
full KV outputs and array-valued moving index, passes the prospective E2E rule
at2.095172% median paired gain (all five positive). Native capacity-specialized
masking reuses traces while offsets change; native growth and Python state
publication remain outside.276 boundary/fallback cases and6,216 real state
comparisons are byte-exact. This broader stateful consumer succeeds where the
earlier narrower prefix/tail failed; their negatives describe those boundaries,
not all compiler scope. Isolated retained-cache gains were only filters. Full
decode-step compilation still needs its own measured source-bound trial.

M4 transfer follow-up (2026-10-02), `runs/m4-attention-consumer-compile`:
larger pure attention prefix, input-norm plus prefix, and that prefix plus a
mask-free compiled tail produced median paired gains -0.610710%, +0.880049%,
and +0.622836%, with 1/5, 5/5 and 5/5 positive blocks. All30 numerical arms
held220/222, but each missed the prospective >=1% median anchor. The restored
final runtime and complete canonical semantic review were independently green;
no rejected prototype source was integrated or semantically admitted. Isolated
prefix construction fell materially, while tail compilation was locally slower.
Dynamic boolean-mask shapeless reuse froze the first context and failed; use
the measured supported mask-free specialization plus the installed fallback.
This is a negative transfer for those wider boundaries, not proof that compiler
or KV-store consumers cannot help. New composition needs new measured recovery
and full E2E admission; do not repeat an almost-threshold draw to change a label.

The obvious follow-up ("fuse the rest") was measured and **stopped without
building a candidate**. Of the 451 elementwise ops surviving the first pass, **339 were measured as
pinned behind the compiler's reduction and CSE fusion barriers** *by the method
that census used*, leaving only **84–112 kernels = 1.83–2.52%** — against a naive
projection of ~15% that simply subtracted counts. A later task defeated one of
those barriers and recovered a 5.73% bucket, so read that 339 as a result about
an approach, not a limit of the compiler.

Two traps, both worth stating plainly:

1. **The first-pass cut is reported in *total* primitives, not elementwise
   ones.** Subtracting it from the elementwise census overestimates what remains.
2. **Presence is not fusability — but "pinned" is a claim about your approach,
   not about the compiler.** A kernel census counts what exists, not what the
   compiler is permitted to merge; reductions and CSE boundaries do pin ops in
   place. **However**, a later task on this same target *defeated* a CSE barrier
   that an earlier one had measured as impassable, clearing a 5.73% bucket the
   first census had written off. Report a barrier as "not passable by the method
   I tried", never as a property of the compiler — and re-test it when the lane
   changes.

Make the re-census a gate that can end the follow-up task before any code is
written. Here it cost one cheap measurement instead of a built-and-benchmarked
candidate.

**And when a census does clear the gate, expect the e2e to come in well under
it.** The one bucket that cleared (5.73% of kernels, measured after defeating the
CSE barrier) was built, removed exactly the modelled 225 kernels bit-identically
— and delivered **~3.7% e2e, a 65% realisation**. That is floor G7 (launch-count
cuts are sub-linear) confirmed a third time on this target, and it is why a
census figure is an upper bound on the lever, never an estimate of it.

## Cost

Compiled graphs hold buffers: peak memory rose **+177.80 MiB** (2.1470 →
2.3206 GiB, 19.60% of the recommended working set). No gate or latency guardrail
moved. On a 16 GiB unified-memory box that traded well for −13.4%, but it is a
real cost and belongs in the RESULT rather than in a footnote — on a tighter
memory budget it could be the deciding term.

## Applicability

Transfers to any target where a correctness-mandated seam rewrite traded fused
kernels for elementwise chains **and** the step is dispatch-bound. Check in this
order: (1) measure per-dispatch cost and the elementwise share; (2) confirm the
compiler preserves op order; (3) confirm decode shapes are fixed so the compiled
function specialises once; (4) size the fusable — not merely the present —
bucket. If the step is already bytes-bound, skip this and go after bytes.

M4 full-step transfer (2026-10-03), `runs/m4-full-decode-step-compile`:
complete embedding/all28 blocks/norm/tied-head compilation is supported and
full logits/all56 KV buffers are exact across222 reference steps per trial.
Immutable-weight instance closure cuts measured packaging0.112979ms; that is
not additive E2E recovery. Median paired0.913431309% and5/5positive missed the
old prospectively fixed1% anchor. This identifies a threshold-only rejection,
not compiler impossibility. The dated owner amendment admits smaller stable
gains only through new exact-source confirmations plus all quality guards.
No old result is relabeled and no failed confirmation may be redrawn.

## A capacity bound can also bound numerical selection

MiniCPM5-2B/M4 long-context transfer (2026-10-28),
`runs/minicpm-decode-compiled-capacity/RESULT.md`, exact rejected43b0e9af:
raising the existing compiled capacity4096->8448 removed all offset-bound
fallbacks, but retained one native growth fallback per cell. Only one of four
long-cell greedy streams matched the accepted tip; both agent outputs changed
financial amounts and damaged continuation. The complete long-context review
failed, so no registered admission benchmark ran and no source was integrated.
Independent supervisor guard/smoke, the two short FP32 gate cells and the
separate16-case agent receipt passed; those checks do not cover away the
long-context rejection.

Source inspection shows why a constant-only edit is not necessarily numerical
identity: the newly reachable compiled body uses the incumbent int8 gate copies,
packed residual and compiled attention boundaries, while the old long-offset
fallback selects native BF16 projections. The experiment did not isolate which
operator caused the first changed argmax. Do not attribute the failure to int8
alone, treat unpaired diagnostic latency as an accepted gain, or conclude that
broader graph compilation cannot help.

Before extending a graph envelope, compare all numerical selections across its
boundary, including existing quantized and fused paths. Exercise the newly
reachable real workload and the task's fixed quality protocol. A distinct
numerical-scope-preserving design requires fresh bounded evidence; an unchanged
failed draw is not a retry candidate. This warning does not apply when both
sides demonstrably retain the same numerical implementation.

## Local envelope separation still needs a workload gain

MiniCPM5-2B/M4 after admitted host-retirement overlap,
`runs/minicpm-decode-attention-longkv/RESULT.md`, exact rejected cc8dd128:
a separate 9216-position single-token RoPE bound keeps the whole-step/block/
quantized bound at 4096. All 18 direct checks and all 768 parent tokens match;
the earlier numerical-envelope coupling can be avoided for this local consumer.
That correctness result does not imply an end-to-end gain. The complete fixed
10-block draw gives TPOT medians sum 310.726427→310.377850 ms (0.112182%),
paired HL 0.081727%, p=0.2158203125: no admission and no integration.

Per-operation barriers expanded a roughly 53–57 ms production step to
219–250 ms. A 3.73–5.05 ms local section reduction at that altered boundary
is not recoverable workload time. The one capture export timed out, leaving
GPU clocks, counters and physical critical-path attribution unknown. Neither
host hiding nor a hardware ceiling was isolated. Preserve the failed draw and
reopen only for new source/consumer evidence, without a fixed effect-size floor
or an unchanged redraw. Broader long-step graph coverage remains incomplete.

## Execution reach and precision policy need separate controls

MiniCPM5-2B/M4 follow-up,
`runs/minicpm-decode-numeric-scope-preserving-capacity/RESULT.md`, rejected
6264780b, separates an 8448-position full-step execution envelope from the
original 4096 numerical envelope. Old eligibility checks both logical offset
and allocated KV capacity: trimming the logical offset below 4096 while
retaining capacity 4352 must still use BF16. Newly covered graph calls pass
explicit None projection leaves; no quantized selection is widened. Off-path
controls retain the old graph bounds. All 768 parent tokens and all state,
semantic and registered numerical checks pass, with 762 compiled/768 physical
forward calls; six native growth calls remain.

Correct scope separation still does not predict useful performance. One full
10-valid-block draw loses 0.977948% in TPOT median sum (310.757733->313.796783ms),
paired HL -0.899284%, with both 8K regression guards failing. The graph's masks,
packed arithmetic and native-capacity/compile costs were not individually
isolated. Treat this as a rejection of these source bytes on this consumer,
not a physical roofline or general compiler limitation. Before another design,
attribute an uninstrumented consumer term; do not repeat this failed draw.

**catalog: clef-mlx-mlp-compile-v2.** Clef-Flash 9B / Apple M1 Pro / affine-Q4 group64, 2026-10-10 (`runs/clef-mlx-mlp-compile-v2`): compiling all 32 complete stock MLP calls with persistent `mx.compile(original.__call__, shapeless=True)` wrappers kept every original module, packed array and operation order and was bit-exact on all 36 output pairs, but DID_NOT_HOLD the pre-registered isolated filter. Median paired gains were layer0 +1.041/+0.206/+0.528% and layer31 +0.950/-0.081/+3.141% at T405/1873/3514 (geometric aggregate +0.475%); every condition contained at least one negative pair, and layer31 T1873 was -0.081%. Host construction fell 0.041 -> 0.026 ms against 58-499 ms of completed work. This target lacked the recipe's parity-expanded pointwise chain and its SwiGLU was already compiled, so the compile lever had little to fuse; exactness plus lower host construction did not establish completed-work recovery. Larger compiler scopes were left untested.

**catalog: tts-predictor-compiled-activation-seam.** Qwen3-TTS predictor layer-0 MLP (M4, MLX 0.32.3, BF16, M in {1,2}) extends the compiled-seam mechanism to a fixed-order elementwise activation: compile only `gate -> FP32 f/(1+exp(-f)) -> BF16 -> BF16 multiply by up`, leaving the three GEMM calls and their shapes unchanged, and pass current gate/up arrays each call without caching activations or outputs. Identical source SHA256 82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040 was independently evaluated twice: 12/12 correctness cases and 7/7 positive pairs at both M, ratios 1.09509/1.10095 then 1.06840/1.08805, confirmed operator gain. The unchanged A/A calibration had no stable gain (M=1 4/7, M=2 1/7 positive). The separate E2E trial had zero valid A/A and zero valid A/B blocks because swap grew by 211.87 MiB and 1098.25 MiB (1,927,144 extra swapouts), so this is an operator result, not a whole-TTS admission.
