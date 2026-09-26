# BACKLOG — the hypothesis queue (EXPERIMENT §5c A4)

Where `NEXT:` levers go instead of becoming the next task by default. Every
item carries its **measured recoverable ceiling** and source — an item without
a measurement is not an item, it's a hunch (go run `profile_ops --calibrate`
first). The orchestrator dispatches only ELIGIBLE items in OPEN cells
([CAMPAIGNS.md](CAMPAIGNS.md)), via a spec carrying WIN bar + budget +
headroom citation (A4).

Statuses:
- **ELIGIBLE** — ceiling ≥5% e2e, cell OPEN, no blocker. May be dispatched.
- **PARKED** — ceiling <5% (auto-parked) or cell closed. Kept for re-scoring.
- **BLOCKED** — ceiling ≥5% but a named dependency (kernel/env) is missing.
  Becomes ELIGIBLE when the trigger fires; never dispatched before.
- **SUPERSEDED** — evidence retired the premise. Kept for the record.

How items enter: worker RESULT.md / EXPERIENCE.md `NEXT:` findings are appended
here by the orchestrator at record time (AGENTS orchestrator step 7), with the
ledger date as provenance.

---

## ELIGIBLE

**QWEN3-M2-METAL-REPRO-P0 — independently requalify the public Qwen3-0.6B
Metal baseline (cell 21). ELIGIBLE 2026-09-26 for one read-only
`correctness_baseline` task.** This is a structural baseline item, not an
optimization candidate: the earlier source's M1-derived default failed the
exact M2 gate at 123/128, while the unmodified `public` path passed 127/128
and a prior stock product path measured 17.829099 ms/token. The current source
has since refactored the model lane. The task must pin model and environment,
rerun the positive gate plus negative control, five-repeat stock product
benchmark and bounded profile, then archive the independent verdict without
runtime edits. Do not dispatch a speedup unless its fresh profile names a
qualifying removable ≥5% product-path share. Prior-source evidence:
`docs/reproduction/qwen3-06b-m2-metal-local-check.md`; current target and
budget: `docs/reproduction/qwen3-06b-m2-metal.json`.

**GLM52-M1-NATIVE-BRINGUP — port GLM-5.2-FP8 into omoe as a standalone engine
(cell 20). ELIGIBLE 2026-09-09.** This is a `correctness_baseline` bring-up item,
so its ceiling is structural rather than profiled: omoe has no tensor-parallel
runtime (`torch.distributed` appears nowhere in the package; `world_size` and
`tensor_parallel_size` are `omoe/engine_plan.py` schema fields only), no MLA, no
sparse indexer, no 256-expert FP8 MoE, and no block-scaled FP8 dequant, while
`GLM-5.2-FP8` is 704 GiB across 141 shards and 118,629 tensors and cannot fit one
288 GB B300. The measured ceiling is therefore the placement floor itself: naive
per-layer device placement serialises the whole ~42 GB/token active-weight read
onto one GPU at a time (floor ~5.3 ms/token), while TP4 gives ~10.5 GB/GPU/token
(~1.31 ms) and TP8 ~5.3 GB/GPU/token (~0.66 ms) at 8 TB/s. The M1->M2 step is
consequently a structural 4-8x, far above the 5% bar, before any kernel work.
M1 delivers loader + eager oracle + `gate_glm52` + the first board; that board
becomes the denominator every later milestone must beat. No milestone may begin
before its predecessor published a `runs/` number. Source:
`campaigns/glm52-b300-bs1-1k10k/{OBJECTIVE.md,PLAN.md}`.

**QWEN35-POSTCOMBO-MOE-MIXED-INPUT — BF16 activation to FP8-weight expert
down-BMM dataflow (cell 18). CLOSED 2026-08-11 — INDEPENDENTLY VERIFIED TESTED STOP.** The accepted source and A
metric are fixed at integration `77c88f4e7002eb660d2b03e59eedb345eb156a72`,
paired aggregate `1118.093461 tok/s`, B16 `829.910300`, and B32 `1352.989070`;
the latest clean-A full-gate reproduction is `1117.429094 / 830.197441 /
1351.163816`. The fresh production B16 graph attributes
`3.072985 ms/step` (14.488%) to the FP8/FP8 expert BMM,
`1.735553 ms/step` (8.183%) to the reached BF16/FP8 expert BMM,
`0.429320/0.428508 ms/step` to MoE activation/finalize, and
`0.536777 ms/step` to the accepted quantizer. These overlapping self-time
buckets are a measured trial envelope, not additive recoverable wall time.
One bounded task must reconfirm source/vendor/shape/reachability identity, then
probe the installed mature mixed-input BMM against the exact down-projection
rows with correctness, BF16 rounding, nonaliasing, workspace, graph replay,
raw timings, and a transfer-size-aware bytes/time roofline. Model integration
is admitted only when the complete candidate, including casts and finalize
traffic, credibly projects the explicit owner SLA of >=3% aggregate with each
B16/B32 row >=0.98x; the final authority remains one-load paired A/B plus the
unchanged full FP8 gate. A failed screen or first terminal implementation
failure STOPs without retry or a default change. Source:
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-moe-mixed-input-v1/OBJECTIVE.md`
and `runs/qwen35-postcombo-redelivery-profile-v2/RESULT.md`.

The sole task then fired the pre-registered static falsifier before model load.
Exact installed-source, API, and ELF-symbol inspection proved that
`bmm_Bfloat16_E4m3E4m3...` denotes E4M3 A x E4M3 B with BF16 D, not BF16 A x
E4M3 B. FlashInfer 0.6.14 and DeepGEMM 0.1.4.post1 expose low-bit/low-bit or
BF16/BF16 expert paths on `sm_100`; the dense FlashInfer BF16/E4M3 surface is
SM90/90a-only and supplies neither grouped dynamic-M execution nor the required
caller-owned workspace seam. Candidate model load, timing, and gate therefore
remain `n/a` by contract. Independent supervisor verification passed the
unchanged full gate with accepted A unchanged; no runtime source, selector,
default, or integration commit changed. Reopen measurement only if an admitted
stack supplies an `sm_100` grouped dynamic-M BF16-A/E4M3-B primitive preserving
the checkpoint's 128x128 FP32 scales, fresh BF16 output, caller-owned stable
workspace, and CUDA graph support; its existence would reopen the exact
real-operand 3% screen, not establish a win. Sources:
`runs/qwen35-postcombo-moe-mixed-input-v1/RESULT.md` and
`runs/qwen35-postcombo-moe-mixed-input-v1/evidence/static-api-audit.md`.

Owner correction, 2026-08-11: the archived STOP above remains immutable
history but is not an adequate disposition. It omitted installed FlashInfer
0.6.14 `trtllm_fp8_per_tensor_scale_moe`, whose launcher accepts BF16 hidden
states with E4M3 GEMM1/GEMM2 weights and whose per-tensor config branch does
not require E4M3 activation. One final corrective task on the same direction
must query exact B16/B32 BF16/E4M3 configs and explicitly close checkpoint
128x128 block-scale to per-expert scalar compatibility/faithfulness, actual
GEMM2 activation dtype, autotuner reachability, graph/workspace/address
stability, and A+B memory. A source/probe falsifier may STOP without loading
the model; disproving only the profiler label or block-scale entry is not a
valid STOP. Source:
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-moe-mixed-input-v1/manager-evidence/owner-correction-per-tensor-moe-20260811.md`.

Final corrected disposition, 2026-08-11: the corrective task and an
owner-side exact-source/physical-GPU2 reproduction explicitly assessed the
omitted callable. Both raw T16/T32 BF16-hidden/E4M3-weight config queries return
zero tactics, and runtime plus borrowed public-metadata tactics execute routing
then fail before GEMM1 because the installed 2,200-entry SM100 registry has no
required mixed descriptor. Source still intends direct BF16 GEMM1/SwiGLU into
GEMM2, but no GEMM executes; capture yields zero replay. Checkpoint block scales
cannot be represented faithfully by expert scalars, and rollback-safe A+B is
47,419,197,952 bytes over capacity before KV/workspaces. The task's dispatch-
pinned verifier failed under a system Python without torch and remains
immutable infrastructure history; independent evidence lawfully records
`tested_stop/MEASURED_STOP`, no model load, no source merge, and accepted A
unchanged. Reopen only for an actual SM100 mixed descriptor plus a faithful,
rollback-safe representation that fits B32 memory. Source:
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-moe-mixed-input-v1/manager-evidence/independent-per-tensor-source-probe-closure-20260811.md`.

**K3-SITU-P0-ABI-CAPTURE — owner-authorized read-only ABI/capture authority
(cell 17). ELIGIBLE 2026-08-11.** The pinned SGLang Kimi-K3 path and lab target
establish a source-derived SiTU ABI, but the lab experiment has no frozen
workload rows and therefore no lawful performance denominator. One
archive-only Phase-0 task must fingerprint the four SiTU lanes, exact source
and loaded artifacts, shapes/strides/scale layouts, the MXFP4-weight-g32 versus
MXFP8-activation-g128 boundary, and zero-token behavior. It must either cite
real pinned-SGLang prefill/decode capture rows and specify the default-off
capture seam, or STOP with an executable capture plan; it may not fabricate
route distributions. The task changes no product source, admits no performance
candidate, and cannot close as a WIN or ENABLE. Its acceptance is the
registered K3 SiTU faithful gate plus convicted negative control, limited to
local operator correctness and ABI reachability. Sources:
`campaigns/templates/OBJECTIVE.kimi-k3-b200-sglang-situ-v2.md`,
`tasks/kimi-k3-situ-p0-abi-capture.md`, and
`$HOME/kimi-k3-kernel-lab/target/target.json`.

**FLUX-VAE-WEB-CONT-R2-P0-SELECTOR-QUALIFICATION — owner-authorized exact-tip
selector-evidence recovery (cell 16). ELIGIBLE 2026-08-08.** The predecessor
campaign integrated its last qualified source win at exact tip
`1e497ab21b1f64cd4f4112d7708c5540aecccade`, but its final read-only
qualification is not authority: although smoke, focused tests, the faithful
gate, convicted control, continuation rollback, median-of-five, two selected
SM100 strided-dgrad launches, and one native SM100 SDPA launch were green, the
task exceeded its 18-minute wall and its emitted profiler ledger omitted the
required physical counts for the accepted up2 and up3 Triton families. The
owner-authorized R2 campaign therefore begins with exactly one source-neutral
Phase-0 task at that immutable tip. It must finish inside a longer registered
wall and emit proof of exactly 18 up2, 21 up3, two selected strided-dgrad, and
one native-SDPA launch while retaining every frozen correctness, provenance,
noise, and no-fallback authority. A green task closes as a measurement STOP;
no product WIN, ENABLE, source/default change, package mutation, or candidate
trial is authorized. Sources:
`campaigns/templates/OBJECTIVE.flux1-vae-b200-web-continuation-r2.md`,
`runs/flux1-vae-b200-web-terminal-qualification/RESULT.md`, and
`runs/flux1-vae-b200-web-terminal-qualification/evidence/qualification.json`.

**FLUX-VAE-WEB-CONT-P0-TIP-REQUAL — owner-authorized successor exact-tip
requalification (cell 16). CLOSED 2026-08-04 — VERIFIED MEASUREMENT STOP.**
The successor starts from integration commit `1aa88078b6485cd7c61a6eb1ac45f1af9b9c7b5e`,
but its accepted paired WIN (`18.285440 ms`), predecessor terminal
qualification (`19.677696 ms`), and strict published-target requalification
(`19.444384 ms`) span `1.392256 ms`, larger than the campaign's 1 ms absolute
bar. That span is measurement drift, not recoverable headroom, so no source
candidate is authorized. One archive-only Phase-0 task must materialize the
exact continuation integration worktree, pin/probe the shared environment, run
smoke, faithful gate, convicted negative control, accepted-overlay rollback
lanes, and one clean median-of-5 `vae_decode_ms@1024`. A green task closes this
item as a measurement STOP and establishes the fresh denominator for a later
current-tip residual-attribution item. Sources:
`campaigns/templates/OBJECTIVE.flux1-vae-b200-web-continuation.md`,
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/RESULT.md`,
`runs/flux1-vae-b200-terminal-qualification/RESULT.md`, and
`campaigns/flux1-vae-b200/manager-evidence/target-publication-hardware-requalification.md`.

The first dispatch was archived verifier-red on 2026-08-04 before the oracle
guard because its immutable integration worktree lacked the registered intake
closure. Its worker-side `19.69353675842285 ms` and green gates are provisional,
not floor authority. This item remains ELIGIBLE for exactly one `-r2` recovery
with the changed precondition proven in
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase0-intake-closure-recovery.md`:
inject the pinned broad snapshot, review, and intake as untracked control
material, prove worktree-root compiled-contract integrity, and otherwise repeat
the same read-only acceptance contract. No performance candidate is admitted.

That `-r2` preflight was itself archived before GPU work: the task also named a
recipe/index pair curated after the historical integration tip, and injecting
tracked recipe inventory would violate the measurement boundary. One final
`-r3` remains ELIGIBLE under
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase0-recipe-contract-recovery.md`.
Its machine contract names only the two recipes already present and indexed at
`1aa88078`; the newer mid-attention recipe remains manager-owned memory linked
to the direction. No model, source, gate, benchmark, environment, or candidate
precondition changes.

The final `-r3` task passed worktree-root contract integrity, faithful/control,
both rollback lanes, selector-execution proof, smoke/guard, and independent
verification. It established the exact-tip denominator at
`19.136512756347656 ms` with a `0.218496 ms` five-sample span and changed no
source/default. Archive:
`runs/flux1-vae-b200-web-p0-tip-requal-r3/`; replan rationale:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase0-third-stop-replan.md`.

**FLUX-VAE-WEB-CONT-P1-CURRENTTIP-ATTRIBUTION — exact-tip production-path
attribution (cell 16). CLOSED 2026-08-04 — VERIFIED MEASUREMENT STOP.**
The independently verified continuation tip is `19.136512756347656 ms`; its 5%
reference is `0.956826 ms`, so the campaign's OR bar admits only a disjoint,
source-reachable consumer with a conservative perfect-deletion ceiling of at
least `0.956826 ms` (or the absolute `1 ms` anchor). Predecessor compiled-tip
attribution mapped 100% of a slower 24.293184 ms tip, but both accepted up3 and
mid-attention overlays subsequently changed the production launch mix and the
fresh denominator moved again. One serial archive-only task must build a
current-tip role/source-reachability ledger covering at least 95% of GPU
activity, prove accepted overlays and no fallback, and distinguish measured
exposure from removable headroom. A single steady-state nsys capture is legal
only if the literal wall-minus-interval-union GPU gap exceeds the campaign bar
or role ambiguity changes direction eligibility; at most one source-mapped NCU
kernel is legal only after a dependency-closed consumer itself clears the bar.
No product source, dependency, environment, default, or ecosystem candidate is
authorized. Sources: `runs/flux1-vae-b200-web-p0-tip-requal-r3/RESULT.md`,
`runs/flux1-vae-b200-compiled-tip-attribution-r2/RESULT.md`, and
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase0-third-stop-replan.md`.

Independent verification accepted a `19.27292823791504 ms` median. The steady
trace mapped all 222 GPU activities into 67 exact dependency groups with 100%
source reachability, one stream, no graph, and no accepted-overlay fallback;
64 groups are below the campaign bar. Only three perfect-deletion ceilings
clear the lower screen: `up1.upsampler0` at `1.036602 ms` (needs `12.994x`),
`up2.resnet0.norm1_silu` at `0.991705 ms` (needs `28.432x`), and
`up2.upsampler0` at `1.159417 ms` (needs `5.723x`). These are exposure bounds,
not measured recoverable headroom, so they do not become backlog items.
Focused public retrieval found no exact implementation with a qualifying
isolated result. Reopen only if an implementation proves the exact-tensor
isolated bound `<=0.079776 ms`, `<=0.034879 ms`, or `<=0.202591 ms`,
respectively, before paired e2e work. Sources:
`runs/flux1-vae-b200-web-p1-currenttip-attribution/RESULT.md`,
`runs/flux1-vae-b200-web-p1-currenttip-attribution/evidence/evidence/nsys/dependency-groups.json`,
and `targets/flux1-vae-b200/ecosystem/review.web-continuation-p1-20260804.md`.

**FLUX-VAE-WEB-UP2-GN-SILU-TRITON — six-site up2 GN32/SiLU portfolio
(cell 16). CLOSED 2026-08-06 — VERIFIED SOURCE WIN AND EXACT-TIP REQUALIFICATION.**
The exact source ledger maps six disjoint up2 norm/nonlinearity chains:
`resnet{0,1,2}.{norm1,norm2}`, with the resnet1 norm1 chain owning its incoming
BF16-rounded residual boundary. Their conservative minima sum to
`2.817902 ms` (`14.621%` of the independently verified `19.272928 ms` tip), so
a candidate at or below `1.854256 ms` saves the current `0.963646 ms` 5% bar and
needs only `1.520x` local speedup. This is a dependency-closed portfolio, not
shared-kernel-name aggregation.

The changed implementation precondition is the accepted repo-owned up3 Triton
GN32/SiLU family: on the same B200/BF16/FP32-statistics semantics it measured
`5.417360 -> 2.712976 ms` (`1.9968x`) across analogous fixed spatial shapes,
including an exact BF16-rounded residual form. The new seam is one C512 plain,
four C256 plain, and one C256 residual-inclusive chain at 512x512; it does not
replay the accepted up3 source sites. The registered ecosystem intake already
admits pinned Triton, selected as candidate id `triton`. One bounded worker must
first project the exact six-site family and use the stricter manager screen of
`<=1.854256 ms`; acceptance still requires the
unchanged gate, rollback, dispatch proof, and same-process paired e2e gain of
`>=5%` or `>=1 ms`. Sources:
`runs/flux1-vae-b200-web-p1-currenttip-attribution/evidence/evidence/nsys/dependency-groups.json`,
`runs/flux1-vae-b200-up3-gn-silu-triton/evidence/projection.md`, and
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-up2-gn-portfolio-admission.md`.

The dispatched candidate independently passed and merged at
`e94efbf9de6a5d13172177f26319f4ee7703eb79`, measuring paired
`18.329392433166504 -> 16.885568618774414 ms` (`7.877095870234807%`). The
direction nevertheless remains open because its exploratory local cutoff was
tightened after dispatch, changing the pinned direction snapshot; event 110
correctly escalated rather than applying a stale `TESTED_WIN`. This item is not
eligible for a repeat source candidate. Event 111 is the explicit owner
correction: one fresh snapshot-pinned, archive-only exact-tip qualification is
now ELIGIBLE against the same active direction. It must verify integrated
default plus rollback, may not apply or reconstruct the stale `TESTED_WIN`, and
closes as a green measurement STOP before post-up2 attribution. Authorities:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-direction-snapshot-escalation.md`
and
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-owner-reopen-up2-tip-requalification.md`.

The owner-threshold recovery on exclusive GPU 3 then passed independent
verification and archived at events 122--124. The literal integrated-tip
median is `17.960447311401367 ms`; paired rollback/default is
`18.746416091918945 -> 17.293231964111328 ms`. The direction is terminal and
must not be redispatched. Duplicate-slug provenance is resolved by
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-up2-tip-requal-attempt-map.md`.

**FLUX-VAE-WEB-CONT-P2-POST-UP2-ATTRIBUTION — fresh algebraic rewrite screen
(cell 16). CLOSED 2026-08-06 — VERIFIED MEASUREMENT STOP.** The independently archived
literal UP2 tip is `D=17.960447311401367 ms`, so the live OR bar is
`B=0.8980223655700684 ms`. One archive-only task must refresh 100% production
source attribution, isolate the attention output-projection GEMM leaf, and
measure aligned `up0/up1/up2.upsampler0` closures. It may run exactly one
five-repeat nsys capture and a bounded real-checkpoint, same-process compiled
PyTorch/Inductor comparison of nearest-2x-plus-Conv2d against the algebraically
equivalent synthesized ConvTranspose2d(k4,s2,p1). No source/default change,
NCU, candidate bundling, or 2048px workload change is authorized. Attention
folding qualifies only if its leaf alone clears `B`; an upsampler portfolio
qualifies only if its conservative measured closure-minus-candidate saving
clears `B` with a distinct executing backend. Sources:
`runs/flux1-vae-b200-web-up2-tip-requal/RESULT.md`,
`$HOME/vae-bakeoff-aligned-20260806.md`,
`targets/flux1-vae-b200/ecosystem/intake.web-continuation-p2-20260806.json`,
and
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-third-stop-post-up2-replan-20260806.md`.

Events 129--131 independently verified and archived the unchanged-tip task.
The exact attention output-projection leaf is only `0.009792 ms` minimum and is
closed below the `0.898022 ms` bar. The raw same-boundary isolated
ConvTranspose arms give conservative per-site incumbent-minus-candidate minima
of `0.986720 ms` for up1 and `0.534288 ms` for up2. Their sum is
`1.521008 ms`, clearing the bar by `0.622986 ms`; the accepted source immediately
materializes channels-last at both consumer boundaries. The nominal up0
addition is excluded because its archived output-layout boundary does not
match the accepted module output. Manager audit:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-post-up2-convtranspose-admission-20260806.md`.

**FLUX-VAE-WEB-CONT-P2-UP1-UP2-CONVTRANSPOSE — replace the two qualified
nearest-2x plus Conv2d upsamplers (cell 16). CLOSED 2026-08-06 — VERIFIED
SOURCE WIN.** Exactly
`decoder.up_blocks[1].upsamplers[0]` and
`decoder.up_blocks[2].upsamplers[0]` are admitted. On exact captured checkpoint
tensors, compiled incumbent and synthesized stock ConvTranspose arms share the
same input and consumer-facing channels-last endpoint and conservatively save
`1.5210080146789551 ms`, above the live `0.8980223655700684 ms` bar. One bounded
candidate may synthesize k4/s2/p1 weights once in FP32, cast once to BF16, cache
ordinary wrapper-owned tensors, and use stock PyTorch/Inductor with explicit
`ANE_FLUX_VAE_UPSAMPLE_CONVTRANSPOSE=0` rollback. Acceptance requires the
unchanged candidate gate/control and rollback gate, distinct kernel
reachability, and same-process paired e2e `>=5%` or `>=1 ms`. Up0, attention
folding, 2048px, custom CUDA/Triton, NCU, and a second candidate are out of
scope. Sources: the manager audit above and
`runs/flux1-vae-b200-web-p2-post-up2-attribution/evidence/evidence/convtranspose/convtranspose-screen.json`.

The first source dispatch archived at events 133--135 as a pre-GPU
`VERIFIER_REJECTED` FAIL: its immutable worktree lacked all seven manager-owned
ecosystem files, so the compiled task contract correctly stopped before smoke,
source, gate, or timing. This is not a scientific result. Exactly one `-r2`
recovery remains ELIGIBLE with an unchanged portfolio and bar; its sole changed
precondition is explicit byte-identical materialization of the canonical intake
and evidence before contract validation. A second closure failure or any
scientific STOP/FAIL closes the item. Evidence:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-convtranspose-intake-closure-recovery-20260806.md`.

The bounded `-r2` recovery passed independent guard, smoke, faithful/control,
rollback, reachability, and timing verification and merged at exact campaign
tip `1e497ab21b1f64cd4f4112d7708c5540aecccade`. Its same-process paired median
is `17.458240509033203 -> 16.214783668518066 ms`, saving
`1.2434568405151367 ms / 7.1224636862560695%`; exactly the two admitted sites
execute distinct SM100 strided-dgrad kernels, while up0 and all accepted
up2/up3/native-SDPA overlays remain intact. Archive:
`runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/`.

**FLUX-VAE-WEB-CONT-P6-TERMINAL-QUALIFICATION — exact-tip continuation
qualification (cell 16). CLOSED 2026-08-06 — VERIFIED FAIL / CAMPAIGN BUDGET
STOP.** All Phase-1 source directions
are terminal at exact integration tip
`1e497ab21b1f64cd4f4112d7708c5540aecccade`, and Phases 2--5 are structurally
inapplicable to the fixed decoder-only BF16 B=1 cell. One final archive-only,
read-only task must prove immutable tip identity, smoke and focused tests,
faithful gate, convicted negative control, combined continuation rollback,
accepted-selector reachability, and one valid median-of-5. It may report a new
above-bar residual but may not change source, defaults, dependencies, workload,
or dispatch another candidate. A green independently archived measurement STOP
is the Phase-6 and lifecycle qualification authority. Sources:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase1-final-closure-20260806.md`,
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase2-5-fixed-target-structural-skips-20260806.md`,
and `runs/flux1-vae-b200-web-up1-up2-convtranspose-r2/RESULT.md`.

The read-only task preserved the exact tip and passed smoke, 101 focused tests,
faithful/control/combined-rollback gates, and independent verification. It is
not qualification authority: it missed the hard worker wall and did not emit
the required selector-specific 18-up2/21-up3 launch-count proof. Event 145 then
exhausted all 12 tasks and selected `stopped_incomplete`. Reopen only with owner
authority for a bounded exact-tip qualification that emits those counters and
finishes inside its wall. Evidence:
`campaigns/flux1-vae-b200-web-continuation/manager-evidence/phase6-budget-terminal-20260806.md`.

**FLUX-VAE-P1-COMPILED-TIP-ATTR — compiled-tip execution-path attribution
(cell 16). CLOSED 2026-08-04 — VERIFIED MEASUREMENT STOP.**
The accepted tip is **24.293184 ms**. Its final compiled CUDA-activity ledger
is **23.594002 ms / 229 launches**: fused norm/glue 11.176829 ms,
convolution 7.420384 ms, attention 3.580193 ms, and SiLU-classified generated
kernels 1.148213 ms. The first three gross buckets each exceed both the 1 ms
absolute anchor and the 5% reference value of 1.214659 ms, but none is assumed
removable. One read-only task must reproduce the fixed tip and gate/control,
measure production nsys wall/busy/no-fallback behavior, source-map the
residual dependency groups, and use bounded NCU only after source mapping.
Success is a conservative, dependency-closed source-reachable consumer that
clears **≥1 ms or ≥5%**, or evidence that closes/parks those buckets; no
source candidate or performance WIN is authorized. Sources:
`runs/flux1-vae-b200-bringup/RESULT.md` and its compiled profile/nsys evidence.
The verified recovery mapped 100% of 23.461406 ms GPU activity and converted
the gross buckets into the three source-backed items below; archive:
`runs/flux1-vae-b200-compiled-tip-attribution-r2/`.

**FLUX-VAE-P1-UP3-GN-SILU-TRITON — fixed-shape up3 GroupNorm/SiLU/residual
family (cell 16). CLOSED 2026-08-04 — VERIFIED WIN.** Seven exact dependency chains exposed
**6.720121 ms** (27.663% of the accepted 24.293184 ms tip). A family-wide
candidate needs **1.175x / 14.9%** local reduction to save 1 ms, or
**1.221x / 18.1%** to clear 5%. NCU on the dominant fused add/GN/SiLU launch
measured 981.152 us, 2.148 GB DRAM reads, 16 load sectors/request, about 91%
excessive sectors, and 77.1% long-scoreboard stalls without spills. One
repo-owned fixed-shape Triton/custom-op family may coalesce the mapped layouts,
retain the incumbent compile path as rollback, and had to pass the frozen
continuous-output gate plus paired e2e timing. Source:
`runs/flux1-vae-b200-compiled-tip-attribution-r2/evidence/attribution.md`.
The independently verified default-on implementation then measured
`24.497120 -> 20.663504 ms`, saving `3.833616 ms / 15.6493%`, with the frozen
gate and rollback green. It merged at campaign integration commit `8accc4fe`;
archive: `runs/flux1-vae-b200-up3-gn-silu-triton/`.

**FLUX-VAE-P1-MID-ATTN-BAKEOFF — long-sequence mid-attention backend bakeoff
(cell 16). CLOSED 2026-08-04 — VERIFIED WIN.** The dependency-closed Q/K/V/SDPA/O region is
**3.672677 ms** (15.118% e2e); it needs **1.374x** to save 1 ms or **1.494x**
to clear 5%. The 3.564831 ms FMHA leaf at `(1,1,16384,512)` is tensor/shared/
scheduler constrained, not DRAM bound. One source-visible Triton or admitted
cuDNN Frontend backend trial is legal, with the compiled SDPA path as rollback
and the tight reduction-order gate as a hard stop. Source: same verified
attribution archive. The up3 WIN moved the accepted tip to `20.663504 ms`, so
the old exposure and dispatch mapping must be refreshed inside the next task;
they justify a trial but are not a current-tip disposition. Installed FA4
`4.0.0b15` does not support this exact SM100 `(512,512)` head contract, leaving
the admitted cuDNN Frontend/Triton routes as the bounded candidate surface.
Manager evidence:
`campaigns/flux1-vae-b200/manager-evidence/post-up3-attention-direction.md`.
The independently verified public cuDNN Frontend route emitted one native
SM100 SDPA kernel and measured `20.967487 -> 18.285440 ms`, saving
`2.682047 ms / 12.7915%`; faithful, control, and rollback gates passed. It
merged at campaign commit `a5c82f10`; archive:
`runs/flux1-vae-b200-mid-attn-currenttip-bakeoff/`.

**FLUX-VAE-P1-CONV-GEOMETRY-BAKEOFF — paired convolution geometry/backend
evidence (cell 16). CLOSED 2026-08-04 — VERIFIED STOP / CEILING BELOW BAR.** Thirteen SM100 s64 convolution sites
expose **4.854768 ms** (19.984% e2e), requiring **1.259x** to save 1 ms or
**1.334x** to clear 5%. The measured up1 3x3 site is already a tensor-active
CUTLASS path, so generic "use CUTLASS" is not a distinct candidate. A bounded
trial must first pair exact repeated geometries against an admitted cuDNN
Frontend/CUTLASS alternative and integrate only a shape whose conservative
portfolio projection clears the campaign bar. Source: same verified
attribution archive. The attention WIN moved the accepted tip to
`18.285440 ms`, where 5% is `0.914272 ms`; both the old percentage and exact
compiled mapping are stale. A newer site-resolved trace at the accepted up3 tip
measured the same thirteen source geometries at `4.917425 ms`; it confirms the
absolute exposure persisted before the attention change but is not a post-merge
disposition. The next bounded task must refresh the current tip,
group the live exact geometries, and require real-tensor kernel/time evidence
before any public cuDNN Frontend or source-visible CUTLASS portfolio is
integrated. Manager evidence:
`campaigns/flux1-vae-b200/manager-evidence/post-attn-conv-direction.md`.

The independently verified current-tip bakeoff refreshed the literal incumbent
to `19.078688 ms` and tested four order-balanced real-tensor cuDNN Frontend
cells across the two largest repeated geometries. All four reported the same
named incumbent SM100 s64 entry point. Even deliberately over-crediting the
best geometry ratios and adding the full disjoint prepack/launch envelope
projects only `0.355123 ms / 1.861%`, versus the `0.953934 ms` 5% bar. The
recurrent immutable-weight pack itself is `0.114234 ms / 0.599%` and is
auto-PARKED below A4. No convolution source remains live. Reopen only when a
distinct kernel/PTX/SASS route plus exact-seam timing projects the then-current
bar, or the measured recurrent preparation envelope grows to that bar. Archive:
`runs/flux1-vae-b200-conv-geometry-currenttip-bakeoff/`.

**FLUX-VAE-P1-HOST-GRAPH-CURRENTTIP — fixed-contract host dispatch and
whole-decode CUDA graph (cell 16). CLOSED 2026-08-04 — VERIFIED STOP.** The post-convolution
production trace measures `19.606045 ms` wall versus `17.226106 ms` kernel
active, with 221 direct launches on one stream and no graph nodes. Each repeat
contains a CUDA-free `1.307473–1.577471 ms` host interval after the benchmark
start event and before the first launch, while internal kernel gaps add
`0.611748–0.918182 ms`. The fresh uninstrumented median is `19.078688 ms`, so
5% is `0.953934 ms`; the host interval alone clears that ceiling. One bounded
two-stage task may cache a fail-closed fixed-contract validation receipt, then
add one warmed whole-body graph replay only if remaining measured headroom still
clears the bar. It must retain the mode-default/up3/mid-attention rollback and
prove any graph with actual graph/node IDs. Source:
`campaigns/flux1-vae-b200/manager-evidence/post-conv-host-graph-direction.md`.

The bounded task proved that Inductor `reduce-overhead` emitted a real graph
with 221 child kernel nodes and reduced internal gaps to `0.140--0.204 ms`.
The fail-closed receipt alone saved only `0.053936 ms / 0.28%`. After fixing a
module-order invalidation hole and a rollback-order mismatch, three clean
same-process pairs saved only `0.580816--0.919904 ms / 3.02--4.67%`; every
pair missed both fixed bars. The graph also retained about 1.97 GiB of reserved
CUDA memory after engine teardown. No runtime source landed. Reopen only when
a current-tip safe same-process projection clears the then-current bar after
charging invariant-state checks, input transfer, caller-owned output, and
graph lifetime. Archive:
`runs/flux1-vae-b200-currenttip-host-cudagraph/`.

**FLUX-VAE-P6-TERMINAL-QUALIFICATION — exact-tip saturation and lifecycle
qualification (cell 16). CLOSED 2026-08-04 — EXACT-TIP QUALIFICATION PASS /
VERIFIED STOP.** Phase 1 accepted up3 and native
mid-attention, moving the post-bring-up tip from `24.293184` to `18.285440 ms`
(`-24.7302%`). Attribution, convolution, and safe whole-decode replay are all
verified terminal, and the source-reachable frontier contains no remaining
consumer at `>=5%` or `>=1 ms`. One read-only task from the exact promotable
integration tip must run smoke, faithful gate, convicted control, rollback
attestations, fresh median-of-5 timing, and one bounded current-tip nsys
ceiling audit. It has zero optimization candidates and may not change source;
a green archived STOP is the required final qualification authority. Sources:
`campaigns/flux1-vae-b200/manager-evidence/phase1-currenttip-closure.md` and
`campaigns/flux1-vae-b200/manager-evidence/integration-promotion-hygiene.md`.

The read-only task ran at exact integration tip `1aa88078`, made zero source
changes, and passed independent guard/smoke/gate verification plus faithful,
convicted-control, native-attention rollback, and full post-bring-up rollback
lanes. Its literal samples retained a `19.677696 ms` median, `0.177376 ms`
span, and `noise_ok=true`. One five-repeat trace retained all 221 direct
kernels, accepted up3/native-attention identities, and no legacy or graph
fallback. No new source-reachable disjoint consumer clears the fresh
`0.983885 ms` 5% or `1 ms` bars. Events 125--127 and
`runs/flux1-vae-b200-terminal-qualification/` are the terminal authority.

**WALL-THOR-P6-POINTWISE-SM110 — B200 residual→next-RMSNorm transfer
(cell 15).** **CLOSED 2026-07-30 — VERIFIED STOP / CEILING BELOW BAR.** The
unchanged arithmetic compiled bit-exact and spill-free for SM110, but the
real-tensor complete-action projection was `5.513280 ms` against a
`5.614959 ms` admission bar. The worker correctly stopped before model
integration; the supervisor independently passed guard, smoke, faithful gate,
negative control, and archive. The SM110 path remains explicit-opt-in and
default-off. Reopen only under the concrete trigger in
`runs/walloss05-thor-phase6-pointwise-sm110-transfer/RESULT.md`. The imported
exact-model B200 candidate
deletes a dependency-closed full-width scatter/add/convert/norm/copy chain and
won `69.480323→58.562442 ms` there, but its current JIT build is hard-coded to
`sm_100` while the shared fixed-index switch defaults enabled. The latest Thor
causal profile measures 2,823 BF16 direct-copy launches / `12.186016 ms`,
1,664 FP32-multiply launches / `12.068360 ms`, 648 residual adds /
`0.914102 ms`, and 657 norms / `2.332007 ms`; these overlap and are ceilings,
so the worker must source-map and project the exact removable chain before
integration. One bounded task may preserve the B200 path, compile the same
arithmetic for SM110, and compare pointwise OFF/ON with layout and all compile
transfers pinned OFF. WIN requires the unchanged gate/control, a same-process
paired result above noise, and either the campaign 5% bar or the
pre-registered `<=275.0 ms` absolute SLA. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-b200-transfer-reopen-plan.md`,
`runs/walloss05-thor-phase6-vision-graph/evidence/profile-current-native-gqa/profile.json`,
and `recipes/walloss-b200-pointwise-portfolio.md`.

**WALL-THOR-P6-LAYOUT-GLUE-SM110 — certified identity-view transfer
(cell 15).** **CLOSED 2026-07-30 — VERIFIED STOP after one wrong-runtime
attempt and one qualified-container retry.** The merged exact-model B200
path deleted 2,610 graph children and won `64.867984→60.992968 ms`. Thor's
fixed executor independently certifies expert 0 empty, expert 1 owning all 32
postfix tokens, and identity permutation, while the last causal trace measures
2,823 BF16 direct copies / `12.186016 ms`. The first worker used the wrong
host venv and supplied no layout evidence. Its one evidence-backed container
retry passed gate/control, proved all identity/alias preconditions, and mapped
972 Q/K/V fills plus 1,314 identity gathers, but their conservative deletion
was only `2.904047 ms` against a `5.614959 ms` admission bar. Candidate-on was
correctly not run; layout remains OFF on Thor. Reopen only below an accepted
`145.202350 ms` denominator at the same deletion or with newly attributable
non-overlapping work. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-b200-transfer-reopen-plan.md`,
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-layout-container-retry.md`,
`recipes/walloss-b200-layout-glue-tiny-grid.md`, and
`runs/walloss05-thor-phase6-layout-glue-container-retry/RESULT.md`.

**WALL-THOR-P6-POSTFIX-COMPILE-SM110 — single-step Inductor transfer
(cell 15).** **ELIGIBLE REPLAN 2026-07-30 — all source-level dependencies are
independently verified terminal.** B200 compiled one fixed postfix step and reused it
inside the accepted outer graph, removing 1,503 graph children and winning
`52.438213→47.158296 ms`. Thor retains a measured `23.764764 ms`
wall-minus-busy ceiling, and the fresh accepted layout-OFF trace contains
2,305 children/replay, 25,687 kernels, and `249.536517 ms` profiler GPU busy;
neither aggregate is compile-recoverable headroom. Pointwise and layout were
individually sub-bar, but leaving both OFF preserves more pure-Torch fragments
for a distinct compiler-fusion portfolio. One task must profile the fresh tip,
prove generated Inductor kernels/no eager fallback, measure an exact
single-step projection above `5.614959 ms` per action, and only then integrate.
Never compile the ten-step unroll. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-three-stop-compile-replan.md`,
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-b200-transfer-reopen-plan.md`,
`recipes/torch-compile-fusion-reopens-graph-replay-stop.md`, and
`runs/walloss05-b200-postfix-compile-fusion-p6/RESULT.md`.

**WALL-THOR-P6-SWIGLU-VERIFY-R3 — qualified-container independent
reverification (cell 15).** **CLOSED 2026-07-30 — VERIFIED WIN.** The exact R2 candidate
passed worker gate/control and measured explicit accepted `292.327354 ms`
versus candidate `278.899020 ms`, saving `13.428334 ms` outside its
`5.846547 ms` noise threshold. It did not merge because the durable loop
started the verifier with host Python while the strict contract named valid
container `/mnt` pins; event 164 failed before model load. The checked-in,
image-pinned container supervisor then independently verified the exact
reconstruction and merged it. Fresh paired medians are explicit accepted
`294.698489 ms` versus candidate `280.747941 ms`, saving `13.950548 ms`
outside the `5.893970 ms` noise threshold; the exact benchmark is
`283.560767 ms`, below the pre-registered `290.0 ms` SLA. Guard, smoke,
gate/control, artifact identity, topology, no-fallback, and rollback are green.
Integration/archive commits are `39d4808` and `55bcc37`. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-sm110-swiglu-container-reverify.md`
and `runs/walloss05-thor-phase6-swiglu-container-reverify/RESULT.md`.

**WALL-THOR-P6-SWIGLU-CONTROL-R2 — corrected-control standalone SwiGLU
requalification (cell 15).** **CLOSED 2026-07-30 — TESTED_FAIL /
VERIFIER_REJECTED.** The first SM110 task
measured a `15.235402 ms` complete-action projection above its `5.859218 ms`
admission threshold and passed the faithful model gate, but a stale
candidate-side count assertion prevented the one-shot negative control from
reaching its judge; paired A/B was therefore never run. Its final archived
source already has the corrected 395-call invariant and focused test. One
bounded R2 task reused exactly commits `cdf715f` and `0fd23e2`; worker
gate/control and paired A/B passed, but independent verification ran the
container contract under host Python and rejected the path before model load.
The exact result is preserved; the flipped supervisor-runtime precondition is
carried only by `WALL-THOR-P6-SWIGLU-VERIFY-R3`. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-sm110-swiglu-control-requalify.md`
and `runs/walloss05-thor-phase6-swiglu-control-requalify/RESULT.md`.

**WALL-THOR-P6-SWIGLU-SM110 — all-reached-scope standalone SwiGLU
requalification (cell 15).** **CLOSED 2026-07-30 — TESTED_FAIL.** The accepted Thor
`fixed_index_capture_native_gqa` profile measures separate BF16 multiply at
`428` launches / `14.045773 ms` and BF16 SiLU at `428` launches /
`13.926967 ms`: `27.972740 ms`, or `9.408530%` of the profiled
`297.312533 ms` wall. The repository already owns a graph-capturable,
torch-free SwiGLU C ABI and CUDA source; B200 D4 proved the exact-model M=32
seam but stopped below its then-current bar. The changed precondition is the
Thor-local cross-scope ceiling. One bounded task may rebuild that existing
source for `sm_110`, prove vision/prefix/action reachability and real-tensor
net headroom, then integrate one named candidate only if the projected saving
exceeds `max(2%,2 ms)`. No FP8 replay, GEMM epilogue, package mutation, or
second kernel is admitted. Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-sm110-swiglu-next.md`,
`runs/walloss05-thor-phase6-vision-graph/evidence/profile-current-native-gqa/profile.json`,
and `runs/walloss05-b200-swiglu-gate-up-epilogue-d4/RESULT.md`.
The run archive is `runs/walloss05-thor-phase6-swiglu-sm110/`; its measured
mechanism is carried only by `WALL-THOR-P6-SWIGLU-CONTROL-R2`.

**WALL-THOR-P0-PIN-R2 — owner-landed Thor BF16 source-pin requalification
(cell 15).** **CLOSED 2026-07-30 — VERIFIED MEASUREMENT / no speed claim.**
Commit `c354103` is an ancestor of current `main`, and its
three protected paths are tree-identical at the current tip. The focused
loader suite passes 11/11 and both host and qualified-container smoke pass.
The original `thor-phase0-pin-bf16` task failed before model construction
because the shared host venv lacked `flash_attn`; the immutable container now
provides pinned FlashAttention `2.7.4.post1` plus hash-pinned read-only
`qwen_vl_utils==0.0.11` and `torchdiffeq==0.2.5` overlays. That exact runtime
has already produced an unchanged faithful `GATE PASS`, convicted
`CONTROL PASS`, and quiet eager/fused BF16 denominators, so the environment
precondition materially flipped. The sole archive-only task then passed
independent guard, smoke, faithful gate, and negative-control verification,
with exact landing/runtime provenance and zero changed source paths. Fresh
quiet medians are eager `632.886274 ms` and explicit `fused_rmsnorm`
`609.650005 ms`. It closes `thor-phase0-pin-bf16` as
`STOP / TESTED_STOP / MEASURED_STOP`; this is not a paired speed comparison,
cannot authorize a performance WIN, and admits no follow-on optimization.
Sources:
`campaigns/walloss05-thor-fp8/manager-evidence/owner-bf16-requalify-reopen.md`
and `runs/walloss05-thor-owner-bf16-requalify/RESULT.md`.

**P0-BF16-REQUAL — Pi05 Orin strict-BF16 OMOE Phase-0 requalification
(cell 13).** **ELIGIBLE 2026-07-28.** Read-only qualification of the current
`main` candidate with `ANE_PI05_QUANT=off` and `ANE_PI05_QUANT_L=off`: freeze
the shared vendor environment, run smoke, record a warm
`forward_candidate` wall/CUDA-event median, pass unchanged
`python -m omoe.gate_pi05 10`, and convict its negative control. Imported
headroom is advisory until reproduced:
`runs/pi05-omoe-orin-bf16-250-integration/RESULT.md` reports an exploratory
202.035 ms strict-BF16 event median versus 193.4–193.6 ms of V+L+A kernel work,
leaving about 8–9 ms in boundaries/dispatch/copies. This item changes no
source; after it closes Phase 0, the dependent flat L→10×A graph
requalification may enter Phase 1. First attempt
`pi05-bf16-phase0-baseline` archived STOP on a missing `flashinfer` import;
manager evidence
`campaigns/pi05-omoe-orin-bf16-under200/manager-evidence/vendor-env-path-probe.md`
shows the objective-pinned PhyAI package exists and the required probe passes
when the mizar site-packages precedes the PhyAI site-packages. Retry r2 is
ELIGIBLE with that immutable path pin; this is not a performance respawn.

**P0 — Pi05 Orin Phase-0 bring-up (cell 10).** **ELIGIBLE 2026-07-23.**
Load + timed B=1 e2e baseline on Jetson Orin via mizar-robo. Weights:
`$HOME/Projects/models/pi05_libero_base`. Spec:
`tasks/pi05-orin-bringup.md`. Headroom citation: Orin tip ~416–432 ms vs
theoretical ~78 ms (`docs` in mizar-robo2 optimizations). WIN stretch =
within 10% of Config E 432.13 ms.

**P1 — Pi05 Orin compile / Config-E ladder (cell 10).** **ELIGIBLE after P0
ENABLE** (dispatch only once P0 median is in RESULT). Attack
`compile_v/l/a_stage` + prefix_cache toward Config E; require explicit
`compile_*=False` when disabling (master `use_compile=False` alone leaves
per-stage True). WIN ≥5% e2e or ≥20 ms vs P0 tip.

**P2 — Pi05 Orin INT8 W8A8 (cell 10).** **ELIGIBLE after P0** (may run after
or parallel to P1 if GPU free — Orin is single-GPU so serialize). sm_87
friendly; FP8 deferred. Headroom: Orin all-stage memory-bound; INT8 halves
weight traffic. Guardrail: LIBERO ≤1 pp when eval available.

> **A5 note (2026-07-18):** B1/B2/B4 are semantic-class (fp8) items — their
> results are merge-eligible via the gate as before, but **claim-eligible**
> (PROGRESS boards, paper, anchor comparisons) only with a quality-eval
> artifact per [docs/QUALITY-EVAL.md](docs/QUALITY-EVAL.md). The bring-up
> task (`tasks/eval-quality-bringup.md`, protocol queue #6) precedes citing
> their numbers.

**M0C — Qwen3-0.6B MLX/Metal public-path correctness blocker (cell 11).**
**CLOSED 2026-07-24 ENABLE.** Exact uniform RMSNorm+RoPE recovery r3 passed the
fresh supervisor guard, smoke, unchanged positive gate, and unchanged negative
control. Main remains **126/128 (98.4375%)** and sequential B4 is repaired from
**62/64 (96.875%, FAIL)** to **63/64 (98.4375%, PASS)**; split-prefill is 2/2,
Paris passes, the deliberate control is convicted at 0/128 plus 0/64, and all
seven preregistered boundary counts are preserved. Campaign event 22 integrated
the verified source as `f1773c9`; archive commit `9b7ba04` preserves the six
raw evidence artifacts under
`runs/qwen3-06b-m1pro-mlx-norm-rope-land-r3/evidence/`. This is correctness
substrate, not a performance WIN. The exhausted projection remedies remain
rejected and are not reopened.

**M1P — stock `mlx_lm.generate_step` product-path attribution (cell 11).**
**CLOSED 2026-07-24 ENABLE / NO QUALIFYING CONSUMER.** The durable stock
profiler merged as `94b063a` and its raw run archive landed as `14074c8`.
The only exact zero-cost boundary measured was the final generation-stream
residual: a conservative `0.928666 ms/request`, just `0.007636%` of the
matching run wall and about 95x below the preregistered `88.592 ms/request`
threshold. All Python call-residence roles overlap useful execution and have
zero demonstrated removable ceiling; GPU-busy/command-buffer and compile-hit
counters are unavailable on the installed host/toolchain. No speed candidate
is authorized.

**M1R — stock timing-boundary and absolute-baseline reconciliation (cell 11).**
**CLOSED 2026-07-24 STOP / UNRECONCILED; no denominator landed.** The sole
paired set mechanically closed all ten endpoint identities at `0.0 ms` error.
Its five exact-attributed samples were `10.670465`, `10.485190`, `11.519379`,
`10.406355`, and `11.487446 ms/token`, observed median `10.670465`; the
all-request residual median was `9.361396 ms/request`. These are rejected
diagnostics, not headroom or baseline: immediately pre-run host load remained
`23.82–32.34` with persistent unrelated CPU/GUI/memory pressure, so the
contract ended `UNRECONCILED reason=host_contention`. Supervisor then
auto-rejected at the first guard because the branch changed protected
`mlx_stock.py`; no independent acceptance gate ran, no source merged, and
event 32 archived the branch. Event 33 exhausted the old 8-task budget but
does not close cell 11 or prove saturation. Any recovery requires an
owner-controlled measurement-surface/guard resolution plus a fresh quiescent
exact-stream set and independent verification; it is not yet an ELIGIBLE
speed backlog item. Sources:
`runs/qwen3-06b-m1pro-mlx-stock-stream-reconcile/{RESULT.md,evidence/}` and
campaign events 30–33.

**M2V — owner-landed exact-v2 quiescent denominator recovery (cell 11).**
**ELIGIBLE 2026-07-24 — measurement-integrity SLA only; not a speed item.**
The prospective blockers from M1R are resolved on `main`: task-contract v2
preflights protected paths (`61b58f0`), the exact public generation-stream
benchmark is owner-landed (`b09138f`), and the protected admission sidecar
owns the Metal lock and validates fresh benchmark output (`2b5de3a`). The
known persistent `AgentSignalLight` contaminator has been removed. Dispatch
exactly one read-only, archive-only worker under
`qwen3-0.6b-m1pro-mlx-recovery`; it may load the model only after the sidecar
admits three calibration windows plus precheck/locked confirmation, and it
must retain all five raw repeats plus runtime/postcheck samples. Success is
the explicit measurement SLA `MEASURED_EXACT_BASELINE` with child
`MEASURED_STOCK_EXACT`, stable CV/MAD/range, complete provenance, unchanged
gate/control, and `BASELINE_TRUSTED`. Every other outcome is STOP /
`BASELINE_UNTRUSTED`. M2V cannot authorize a speed candidate or count as a
performance WIN; role-specific, non-overlapping product headroom of at least
5% remains a separate prerequisite.

**M3F — Qwen3-0.6B MLX product-path host-dispatch fusion lane (cell 11).**
**BLOCKED 2026-07-24 — measurement surface (quiescent host) unavailable; staged
candidate is gate-passing and awaits an authoritative run.** Dispatched
`mlx-v2-fusion-host-dispatch` (STOP `host_contention`, verify_pass ALL GREEN,
archived default-OFF). The `fusion` candidate (`omoe/mlx_candidate_fusion.py`,
bit-exact memoized-RoPE + RMSNorm-weight reduction) is gate-IDENTICAL to
accepted-public and kept on branch `task/mlx-v2-fusion-host-dispatch`. Its
unquiesced-but-stable paired product-A/B dry-run is **~4.70%** (median block B/A
0.9530, bar ≤0.950), i.e. the lever transfers to the product path but sits
**just under** the 5% bar; the authoritative sidecar admitted **0/30** windows
(foreign-CPU/swap/load caps), so WIN(≥5%) vs `PRODUCT_HOST_DISPATCH_HIDDEN`(<5%)
is **unresolved, not falsified**. **Named dependency (unblocks → ELIGIBLE):** an
owner-provided quiescent measurement window (or an owner adjustment of the
protected sidecar calibration to this workstation's floor); then re-dispatch the
*exact staged* fusion sidecar — no code change. **Follow-on (PARKED, needs a
same-target ceiling):** if a quiescent run confirms <5%, the product-path
host-dispatch ceiling is `async_eval` overlap → reclassify M3F to a **GPU-work**
lever (fewer/cheaper Metal kernels per token). **Infra defect (owner):**
`runs/qwen3-06b-m1pro-mlx-stock-path-profile/evidence/stock-product-baseline.json`
is schema-incompatible with the reconciled `profile_mlx_stock` — re-cut before
product-path residence is re-profilable. Original opening authority below.

**M3F opening authority — owner `qwen3-06b-m1pro-mlx-v2` objective**
(`/tmp/qwen3-06b-m1pro-mlx-v2-objective.md`: "continue optimization from that
[RoPE-memoization] tip … use the product A/B boundary … measured host-dispatch
headroom"). Measured ceiling (best available on this hardware): the synchronized
adapter decode step is **79.8% host/control** — `async_schedule` 12.19 ms
(61.3%) + `lazy_graph_build` 3.68 ms (18.5%) of 16.44 ms/token — and a pure
per-token primitive-count reduction already recovered **−6.3%** there
(`parity-seam-table-memoization` WIN, `runs/qwen3-06b-m1pro-mlx-relaxed-exploratory/`).
**Transfer is the hypothesis under test, not assumed:** M1P found the product
`mlx_lm.generate.generate_step` path exposes no zero-cost removable boundary
because its `mx.async_eval` one-token lookahead overlaps host dispatch with
compute, and GPU-busy counters are unavailable on this M1 Pro (no Instruments),
so the paired product-A/B is the only calibration instrument. Lane =
`fusion` → `omoe/mlx_candidate_fusion.py` (absent on `main` by design), measured
via `omoe.bench_mlx_product_ab --candidate-variant fusion` under the quiescence
sidecar. WIN bar: stable ≥5% product-A/B `candidate_speedup_percent` over the
five recomputed B/A ratios **and** an unchanged `omoe.gate_mlx` PASS + convicted
negative control. A sub-5% or async-eval-hidden result is a first-class STOP that
closes the product-path host-dispatch hypothesis and redirects to GPU-work lanes
(`gemv-projection`, `attention-kv`), which stay **PARKED** until a same-target
measured ceiling qualifies them.

**M3G — Qwen3-0.6B MLX product-path GPU-work (decode GEMV/projection) lane
(cell 11, Phase 2 TPOT).** **ENABLE (exploratory) 2026-07-24 — staged, strict
confirmation BLOCKED on quiescence.** Dispatched `mlx-v2-gemv-projection-gpu-work`
→ ENABLE, gate PASS, verify_pass ALL GREEN, default-OFF; bit-exact candidate
(memoized seams + gate/up fusion) clears the <20.08 SLA (synchronized
22.170→18.965, −14.5%) and the unquiesced product dry-run (B/A 0.846, −15.4%,
five blocks −12..−15.5%). **Honest headroom:** the win is the memoized
host-dispatch seams; the gate/up GPU-work fusion adds only ~−1.8% (B=1 projection
GEMV is bandwidth-bound) → **GPU-work at B=1 is thin**. No `MEASURED_PRODUCT_AB`;
% is contention-inflated → exploratory, no strict WIN. Candidate preserved on
branch `task/mlx-v2-gemv-projection-gpu-work` (merge **escalated** on an
artifact-hygiene guard — worker wrote orchestrator-owned `runs/<slug>/`; not on
main). **Consumer (floor: dispatch-or-park) → PARKED:** the quiesced authoritative
re-measure that converts this to a strict ~15% product WIN needs a quiet host
(M3F blocker) — same named dependency; becomes ELIGIBLE on an owner quiescent
window or adjusted sidecar calibration. `attention-kv` (~2% roofline) stays
PARKED (low value given GPU-work is thin). Opening authority below.

**M3G opening authority — owner-directed pivot** ("do
not wait for strict quiescence now … dispatch the next legal GPU-work candidate
… using synchronized runner/product dry-run … toward <20.08 ms/token wall
reference"; Ollama = exploratory normalized anchor only). **Exploratory only:
strict product WIN stays BLOCKED until host quiescence (M3F blocker).** Measured
ceiling: the fusion task established the decode step is only **22.61% GPU-work**
(`sync_wait`) on the *adapter* — but the *product* path hides host dispatch under
`async_eval`, so GPU-work has *more* leverage there (host-dispatch fusion gave
only ~4.7% product; the remaining product headroom is GPU-work). Roofline prior
(all prior targets): weight-GEMV dominates B=1 GPU-busy; so projection/GEMV is
the highest GPU-work lane (> attention-kv's ~2%). Pre-built retained variants are
directly measurable: `fused-gate-up-all`, `fused-qkv-gate-up-all` (SwiGLU/MLP
projection fusion — bit-safety to be gate-verified); `fused-qkv-all` is a
recorded K/V-non-identical loser (reference only). Lane = `gemv-projection` →
`omoe/mlx_candidate_gemv_projection.py`. Bar (exploratory): a **bit-safe**
projection-fusion clearing ~5% on the synchronized runner + unquiesced product
dry-run with a candidate `gate_mlx` PASS is KEPT default-OFF (ENABLE) as staged
substrate for a future quiesced re-measure; <5% or gate-FAIL is STOP. `attention-kv`
stays PARKED (lower roofline) pending this result.

**M3F / M3G status correction (applied 2026-07-25).** Both entries above still
read "BLOCKED on quiescence", which is now false and would misroute a future
dispatch. The `-direct` campaign bypassed the quiescence dependency entirely
(direct `flock`-locked ratio-judged product A/B, no sidecar) and **resolved** the
open WIN≥5%-vs-HIDDEN<5% question → **HIDDEN**: the combined candidate measured
**+4.41%** (median block B/A 0.9560, five blocks all negative, CV 0.53%), gate
PASS, control convicted. That also corrects M3G's exploratory ~15% as
contention-inflated. **M3F → PARKED** (measured <5%; the "owner quiescent window"
trigger is MOOT — the direct surface superseded the sidecar). **M3G → PARKED**
(measured <5%; GPU-work at B=1 confirmed thin: gate/up ~1.8%, attention ~2%).
Branch `task/mlx-direct-gemv-remeasure`, archive `runs/mlx-direct-gemv-remeasure/`,
source `campaigns/qwen3-06b-m1pro-mlx-direct/PLAN.md`. Neither reopens without a
NEW measured lever. The owner has since promoted `gemv-projection` to the tip
default (`69c8fc5`), so the +4.41% is banked into the baseline.

**M4B — Qwen3-0.6B MLX tip-default gate/anchor + acceptance-metric noise floor
(cell 11).** **ELIGIBLE 2026-07-25 — floor Phase-0 item, not a speed item.**
Commit `69c8fc5` flipped `omoe/mlx_runner.py` `DEFAULT_MLX_VARIANT` from
`public` to `gemv-projection`. That variant was gate-verified only as an
external default-OFF candidate on a task branch: it has never been gated **as
the tip default**, has no direct locked absolute baseline on this tip, and —
decisively — `omoe/bench_mlx_product_ab.py:381` loads **arm A** from
`DEFAULT_MLX_VARIANT`, so every A/B from now on is measured against it. Scope:
gate + negative control on the tip default; direct locked absolute anchors vs
the 20.081241 ms/token Ollama exploratory reference; and a **NULL product A/B**
(both arms = tip default, true ratio 1.000 by construction) to measure the noise
floor of the campaign's 5% acceptance bar under real two-worker contention.
Success = gate PASS + control convicted + `|1 − median block B/A| ≤ 0.010` with
all five ratios within ±0.02. A biased null is `UNSTABLE_PRODUCT_AB` and
invalidates later WIN claims until diagnosed. Cannot authorize a speed candidate.

**M4C — order-preserving `mx.compile` fusion of the parity-mandated norm/RoPE
seams (cell 11, Phase 1 path bring-up).** **ELIGIBLE 2026-07-25 — measured
ceiling well above the bar.** Source: `runs/mlx-decode-roofline-attribution/`
(merged `2903088`). A B=1 decode token issues **1748** non-view graph
primitives, **1353** of them tiny elementwise: `Multiply` 451, `AsType` 226,
`Add` 225, `Square` 113, `Sum` 113, `Rsqrt` 113, `Negative` 56, `Full` 56. At the
measured **2.963 µs**/kernel dependent-chain dispatch cost (R² 0.9998) that is
**4.009 ms = 26.0%** of the 15.427 ms/token step; the **provable** core is the
RMSNorm reduction over 113 norm instances (`Square`+`Sum`+`Rsqrt` = 339 kernels
= **1.00 ms = 6.5%**), already above the 5% bar. The step is dispatch-bound
overall (host build+submit 10.407/15.427 ms = 67.5%) while the GEMVs are
bandwidth-bound at M=1 and only 42.9% of it. **Why the kernels exist:** the
accepted `public` variant replaced MLX's native fused kernels with
oracle-ordered seams to repair sequential B4 62/64 → 63/64
(`cross-backend-norm-rope-cast-parity` WIN); memoization
(`parity-seam-table-memoization` WIN) removed the host recomputation but not the
kernel count. **So the lever is `mx.compile`, not `mx.fast.rms_norm`** —
reverting to the native fused kernel re-breaks parity and is a recorded loser.
Mechanism evidence: mlx-lm's own SwiGLU already appears as 28 **compiled**
primitives in the same graph, proving MLX collapses a compiled subgraph into one
primitive on this device. Floor: dispatch-cutting cannot go below the BF16 bytes
floor of **6.619 ms/token**. Lane = `compile-seams` →
`omoe/mlx_candidate_compile_seams.py`, measured against the accepted native
default via `omoe.bench_mlx_product_ab`. Bar: median block B/A ≤ 0.950 with the
gate holding the anchor exactly (126/128, B4 63/64, 2/2, Paris) — a B4 drop to
62/64 is FAIL, not a near-miss.

**M4M — redundant BF16 gate/up copy in the accepted default (cell 11).**
**CLOSED 2026-07-25 — LANDED (`f5ea9f1`).** Freed **exactly 352 321 536 bytes**,
the census figure to the byte, bit-exact with the gate anchor unmoved. Original
entry:
Measured as a side-finding of `runs/mlx-w8-scope-by-m/`: the accepted default
`cached-norm-rope-gate-up-compiled` keeps the original `gate_proj` / `up_proj`
weights resident *alongside* the fused `[1024, 6144]` concatenation the
projection fusion builds — **352.32 MB of redundant BF16**. Quantizing forced it
out, which is why the unscoped W8 lane's peak saving (855 MB) far exceeded the
~413 MB of transformer weight bytes it actually removed; the dual-weight scoped
lane then lands at +115.61 MB because its 468.06 MB packed set only partly
offsets that reclaimed 352.32 MB. Scope: drop or free the redundant originals
after building the fused buffer, keeping the fused weight bit-identical.
Expected: peak 2491.77 -> ~2139 MB on the shipping default with **no numerics
change**, so the gate must reproduce the anchor exactly (126/128, B4 63/64, 2/2,
Paris). Not a latency lever — judge it on peak memory against the anchor, not on
the 5% e2e bar. Bounded by the unified-memory budget it frees for KV and longer
contexts.

**M4Q — weight-only W8 on the transformer roles (cell 11, Phase 2 TPOT / floor
2.4).** **CLOSED 2026-07-25 — LANDED; cell 11 CLOSED-SLA.** Scoped W8 is the
shipping default (native spec, merge `72e1746`) and `w8-lmhead` is a staged
opt-in lane at 11.934547 ms/token gating 127/128 + B4 64/64. Original entry: Opened after Phase 1 closed at a
measured dispatch ceiling (M4X), leaving bytes as the only lever class with a
≥5% measured ceiling: the BF16 bytes floor is **50.3%** of the 13.148 ms step,
and the roofline probe measured W8 realising **85–103%** of its 1.882× byte
reduction on decode-shape GEMVs (W4 only 64–73% of 3.556× — dequant-limited, so
this lane is W8).

**Measured (`runs/mlx-w8-transformer-decode/`, `runs/mlx-w8-confirm/`, merged
`cdf8c2c` as a default-OFF external variant):**
- **Quality razor PASSED** — main **127/128 = 99.219%**, *above* the 126/128
  BF16 anchor; sequential B4 63/64 unmoved; split-prefill 2/2; Paris; control
  convicted 0/128 + 0/64. The campaign's first non-bit-exact candidate did not
  cost top-1 agreement. This answers floor 2.4's quality question for W8 at
  transformer scope on this model.
- Decode **−20.41%** (median block B/A 0.795917, five blocks negative, block CV
  **0.2815%**), **−855 MB** peak, zero dispatch cost.
- **Measured cost:** TTFT **+70.440 ms (+30.51%)** at M=512, against a decode
  gain of −274.082 ms → net request e2e **−12.98%**.
- Scope: per-layer `q/k/v/o` + MLP `gate/up/down` only. `lm_head` and
  `embed_tokens` stay BF16 — `lm_head` produces the logits the gate's top-1
  judges *and* is the cheapest role (5.2% measured), so the risky role and the
  low-value role are the same one.

**Open follow-on (in flight, `mlx-w8-scope-by-m`):** scope by M — BF16 prefill,
W8 decode — per `recipes/blockscaled-fp8-scope-by-M`, which predicted this exact
shape from a different backend. Removing the prefill penalty moves net request
e2e toward ~−17.5% and is the precondition for any default-ON proposal. Unknown
that gates the design: the 855 MB peak saving exceeds the ~413 MB of transformer
weight bytes removed, and the remaining ~442 MB is **unattributed** — it decides
whether a resident BF16 copy stays memory-positive.

**A default-ON flip remains an owner decision** (non-bit-exact shipping path
needs a quality story beyond one gate).

**M4X — extend the order-preserving `mx.compile` fusion (cell 11, Phase 1).**
**PARKED 2026-07-25 — measured sub-bar, cell closed.** The residual bucket was
built bit-identically after defeating a CSE barrier an earlier census had called
impassable: 5.73% of kernels removed delivered **~3.7% e2e** (65% realisation,
floor G7), below the 5% bar and inside the instrument's ±2.6% systematic. Reopen
only if the block-schedule imbalance is fixed so effects that size become
resolvable. Original entry: M4C landed
(merge `e718f0f`): tip default `cached-norm-rope-gate-up-compiled`, **−13.393%**
(15.181060 → 13.147868 ms/token), paired A/B 1.154501 measured from the reverse
direction, gate anchor unmoved, +177.80 MiB peak accepted. It covered **677** of
1748 primitives/token, so ~**676** tiny elementwise kernels remain ≈ **2.0 ms ≈
15%** of the new 13.148 ms step at the measured 2.963 µs/kernel, against a bytes
floor now at 6.619/13.148 = **50.3%** of the step. Scope: re-census with
`scripts/mlx_decode_roofline_probe.py` FIRST; build only if the remaining
fusable bucket clears 5%, else STOP `DISPATCH_BUCKET_EXHAUSTED` and close Phase 1
at a measured ceiling. Lane = `compile-seams-extended`. Expect sub-linearity
(G7): each further cut is a smaller share of a smaller step.

**M4R — balanced-instrument residual MLX decode reopen (cell 14, Phase 1→2).**
**ELIGIBLE 2026-07-28 — owner-directed bounded reopen.** First land an
owner-reviewed protected-infrastructure repair that changes only the product
A/B block schedule from `3×ABBA + 2×BAAB` to `3×ABBA + 3×BAAB`; preserve the
oracle, workload, warmups, metric, and verdict semantics. Its acceptance SLA is
two independent native-default null runs centred within ±1% with their medians
agreeing within 2 percentage points. Then re-score the retained bit-identical
residual elementwise variant from `runs/mlx-w8-elementwise/RESULT.md`: it
removed 225/959 kernels and measured 0.940548 / 0.982210, whose drift-robust
effect was approximately **3.7% e2e** but unresolved under the prior **±2.6%**
schedule systematic. A speed candidate still needs ≥5% same-session e2e or a
newly profiled ≥5% recoverable share; if the balanced instrument confirms the
residual below bar, PARK it again and stop rather than auto-respawn. Current
arm A is the native `w8-lmhead` default, gate 127/128 and B4 64/64,
synchronized 11.934547 ms/token.

**M4T — MLX/Metal command-buffer device timestamps for quant-role
attribution (cell 14, Phase 2).** **PARKED 2026-07-29 — verified device-timer
floor; no legal consumer.** The terminal predecessor parked native
W4 and affine W6 because host-wall role ratios had CVs of **24.06–48.41%** and
**10.23–52.34%**, respectively, despite apparent/ideal incremental ceilings of
**8.980%** (W4 MLP) and **8.65%** (W6 projections) against the 11.117 ms/token
native-default anchor. A read-only M1 Pro capability probe now establishes the
missing measurement surface: `MTLCommandBuffer.GPUStartTime/GPUEndTime`
returns non-zero monotonic durations, but MLX 0.31.2's Python API does not
expose it. Build a measurement-only native extension against the immutable
MLX 0.31.2 wheel headers and `libmlx.dylib`; record their hashes and never
mutate `site-packages`. First require positive device duration no larger than
synchronized wall, five-round timer CV <=5%, and a balanced W8-vs-W8 true-null
ratio in `[0.98, 1.02]` with ratio CV <=5%. Then isolate real packed
`gate_up`, `down`, q/k/v/o, and lm-head role sequences one command buffer per
arm. W4 may reopen only when both `gate_up` and `down` are faster in all five
rounds, each ratio CV <=5%, and their summed device saving projects to >=5% of
the same-session default wall. W6 may reopen only for a non-empty coherent
scope whose every role is faster in all five rounds, each ratio CV <=5%, and
whose summed projection is >=5%. The first task is measurement substrate, not
a product WIN; any consumer is a separate task with the unchanged
gate/control and balanced product A/B authority. Compute ICB is disclosure-only
until timestamps prove >=5% encode/submit headroom.

The bounded successor exhausted this precondition in two independently
verified runs. The single-QMM W8 true-null produced valid timestamps but ratio
CV **25.4709%**. A distinct repeated-role null then kept four complete
28-layer `gate_up` passes (112 real W8 QMMs) on exactly one retained command
buffer per arm and raised the device signal to **4.1085–16.17575 ms**, yet its
ratio median was **1.028903** and ratio CV **13.1992%**, failing the unchanged
`[0.98,1.02]` / 5% SLA. It therefore stopped before W4/W6 attribution; admitted
headroom is 0%, no consumer was dispatched, and the shipping default is
unchanged. Reopen only by owner authorization with a different authoritative
Metal device-timing primitive that first passes the same true-null. Additional
repetitions or host-wall timing are not changed-precondition evidence. Sources:
`runs/mlx-device-timestamp-calibration/RESULT.md` and
`runs/mlx-device-quant-role-attribution/RESULT.md`.

**M4W6 — direct-product native affine W6 discriminator (cell 14, Phase 2).**
**DONE / QUALITY STOP 2026-07-29.**
The W4 product result does not decide W6: the archived affine-W6 search stopped
at an unstable isolated-role profiler and created no model candidate, W6 gate,
or product A/B. Its real group-64 packs establish a measured-derived nominal
all-projection ceiling of **8.65%** against the locked 11.117 ms/token anchor,
while the noisy raw role medians sum to about **0.546 ms/token (4.8–4.9%)**.
Instantiate exactly one group-64 native affine-W6 candidate for all current
M=1 W8 roles (q/k/v/o, fused gate_up, down, tied lm-head), retain BF16 for M>1,
and run gate before one balanced six-block product A/B. No group, role, layer,
or threshold tuning. A stable >=5% product WIN may merge and authorize one
fresh residual profile; a quality failure or sub-5% result closes the campaign.
Sources: `runs/mlx-affine-w6-qmm-search/RESULT.md`,
`runs/mlx-decode-roofline-attribution/RESULT.md`, and
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w6-product.md`.

The fixed product candidate was built once and quality-rejected before speed:
fresh accepted W8 was 127/128 main and 64/64 B4, while all-role W6 was 122/128
and 62/64; split-prefill stayed 2/2, Paris passed, and the negative control
convicted. No product A/B, native graduation, or conditional Metal consumer was
legal. Supervisor verification was green, the default-OFF attempt was archived,
and the shipping W8 default is unchanged. Source:
`runs/mlx-native-w6-all-role-product/RESULT.md`.

**M4W6Q — GPTQ-corrected native affine W6 discriminator (cell 14, Phase 2).**
**DONE / QUALITY STOP 2026-07-29.**
The fixed all-role W6 product attempt rejected public per-group min/max rounding
at 122/128 main and 62/64 B4, but did not test calibration-aware codes. The
runtime ABI is unchanged: MLX accepts externally prepared
packed/scales/biases, and public six-bit packing feeds the same native Metal
QMM. The identical-scope real-weight byte roofline remains **8.65%** against
the locked 11.117 ms/token anchor; noisy isolated medians (4.8–4.9%) and the
predecessor's unpaired −2.30% full-gate timing remain diagnostic, so only one
balanced complete-product draw may decide the 5% bar.

Run exactly one fixed GPTQ/error-feedback artifact at bits=6, affine group=64,
all seven current M=1 W8 roles, with BF16 M>1 unchanged. Freeze the immutable
calibration corpus/hash, seed, sample split, damping, and tied-table objective
before dispatch; gate data may not be used for tuning. Candidate gate must
recover at least four main and one B4 agreement to reach 126/128 and 63/64
before speed. A quality failure, product gain below 5%, instability, or
protected regression closes the direction with no W4/AWQ/mask retry. Sources:
`runs/mlx-native-w6-all-role-product/RESULT.md`,
`runs/mlx-affine-w6-qmm-search/RESULT.md`, and
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w6-gptq.md`.

The sole frozen artifact was built and rejected before speed. It improved body
aggregate held-out normalized output MSE from **4.212845e-4** to
**2.056186e-4** and tied-output MSE from **4.774208e-4** to
**2.391453e-4**, but worsened tied embedding-gather MSE from
**4.453550e-4** to **6.580029e-4**. The complete candidate consequently scored
only **121/128** main and **61/64** B4 versus the accepted W8 arm's 127/128 and
64/64; split-prefill and Paris passed, and the negative control convicted.
No product A/B or native graduation was legal. Supervisor verification was
green, the branch/artifact were archived, no candidate source merged, and the
shipping W8 default is unchanged. Source:
`runs/mlx-native-w6-gptq-product/RESULT.md`.

The fixed output-only objective does not price the tied table's input-gather
consumer, and the one-artifact contract forbids a multi-objective retry in this
direction. Reopen requires an owner-authorized changed numerical/runtime
precondition that explicitly addresses both tied consumers; parameter redraws,
role/layer masks, W4/AWQ, and a MegaKernel remain ineligible.

**M4SC — actual-MLX stage-counter primitive attribution (cell 14, Phase 2).**
**DONE / NATURAL-NULL STABILITY STOP 2026-07-29.**
The prior device timer exercised an owned synthetic command buffer and could
not attribute the shipping MLX graph. A fresh independent capability probe
changes that measurement precondition:

- `MTLDevice.supportsCounterSampling(stage_boundary)` is true on this M1 Pro;
  dispatch/draw/tile/blit boundary sampling is false;
- the device exposes the `timestamp` counter set with `GPUTimestamp`;
- a real concurrent compute pass resolved a positive **10,375 ns** stage
  interval, exactly matching its completed command buffer's **10.375 us**
  `GPUStartTime/GPUEndTime` interval;
- MLX 0.31.2 reads `MLX_MAX_OPS_PER_BUFFER`, and zero makes its existing
  post-primitive commit check isolate one primitive per command buffer, but
  that split perturbs batching/fences/concurrency and is diagnostic-only.

Build one task-local Objective-C++ interposer that attaches timestamp counter
samples to those actual MLX compute passes and records pipeline names plus both
independent device intervals. Natural MLX command-buffer policy must pass a
five-round balanced shipping-default true-null: median B/A in `[0.98,1.02]`
and ratio CV at most 5%. Preserve all samples and report the instrumentation
slowdown separately. Split primitive timing may nominate a bucket but cannot
authorize it. A conditional consumer is legal only if an actual candidate or
pre-registered shape/dependency-preserving counterfactual under the natural
encoder policy reduces the complete stage-counter interval by at least
**0.55585 ms/token**, 5% of the locked 11.117 ms/token product anchor. No
stable bucket closes the cell; no host-wall fallback, private `.gputrace`
parsing, W4/W6 quality retry, generic MegaKernel, or ICB probe is authorized.
Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-stage-counter.md`.

Terminal result: the task-local interposer compiled, attached to the actual
MLX natural encoder schedule, confirmed
`stage_boundary=true`/`dispatch_boundary=false`, and produced 840/840 valid
stage intervals consistent with independent completed-command-buffer GPU
durations. The five-round identical-default B/A median was centered at
**1.0059975**, but population ratio CV was **9.134447%**, above the frozen 5%
ceiling. The task therefore correctly stopped before split attribution,
category nomination, or the natural-policy admission draw; admitted headroom
is **0.0 ms/token** and no product successor is legal. Supervisor guard,
smoke, gate/control verification passed, the run was archived, and tip
defaults remain unchanged. Reopen requires an owner-authorized changed
Metal/MLX counter or scheduling precondition that makes the same frozen
five-round natural-policy null achieve ratio CV at most 5% with complete stage
coverage and independent GPU-duration consistency. More repetitions, retry,
sample deletion, regrouping, host-wall substitution, or split counts do not
qualify. Source: `runs/mlx-stage-counter-attribution/RESULT.md`.

**M4CB — direct-product MLX command-buffer aggregation discriminator
(cell 14, Phase 1).** **DONE / PRODUCT STOP 2026-07-29.** This was admitted
under an owner continuation and a changed scheduling premise. The archived
actual-MLX trace exposed a new
structural fact that did not depend on its failed timing null: every one of 40
shipping decode-token samples contains 1,046 dispatches in 21 command buffers,
with twenty boundaries at approximately 51 dispatches. MLX 0.31.2 selects a
50-op threshold for `applegpu_g13s` and commits when `buffer_ops > 50`, an
exact match. The policy is public and cached at device construction, but
repository history contains no complete-product A/B of a coarser shipping
policy. Prior `MLX_MAX_OPS_PER_BUFFER=0` split mode never ran; prior
`4096/512` use timed only a synthetic owned-role buffer and explicitly made no
product claim.

Measured headroom is the same trace's 3.4201 ms/token wall-minus-device
envelope (12.9571 wall versus 9.5315205 counter median). The fixed
single-variable candidate sets only `MLX_MAX_OPS_PER_BUFFER=100`, leaves
`MLX_MAX_MB_PER_BUFFER` unset, and should remove about ten of twenty
intermediate boundaries. It needs to recover 0.55585 ms/token total, or 55.585
microseconds per removed boundary, to clear 5%. The envelope is an upper bound:
lost CPU/GPU overlap may erase it, so only a clean-child, six-block balanced
direct-product A/B is authoritative. Require B/A <=0.950, six negative blocks,
ratio CV <=3%, unchanged gate/control, actual command-buffer-count reduction,
and default-on graduation with a kill switch. No sweep, retry, MB change, or
MegaKernel is authorized. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-command-buffer.md`.

The fixed process-isolated product discriminator is complete. Gate/control
held at 127/128 main, 64/64 B4, split 2/2, Paris, and 0/128 + 0/64 control.
The mechanism was real: 1,046 dispatches were preserved while command buffers
fell 21 -> 12. The six-block product draw was stable and directionally
consistent (6/6 negative, ratio CV 1.3835%), but B/A was 0.9670403966
(3.295960%), above the frozen 0.950 threshold; TTFT and request-e2e guardrails
passed. Supervisor verification was green, the policy stayed default-OFF, and
the one-STOP budget terminated the campaign. No threshold/MB sweep, retry, or
dependent MegaKernel task is legal. Source:
`runs/mlx-command-buffer-aggregation/RESULT.md`.

**M4CBX — maximal pre-existing MLX command-buffer policy discriminator
(cell 14, Phase 1).** **DONE / PRODUCT STOP 2026-07-29.** The exact
`4096 ops / 512 MiB` policy predates
the 100-op product result: it was fixed in
`runs/mlx-device-quant-role-attribution/RESULT.md` for a synthetic owned-role
timer, but has never received complete-product A/B. The newly archived
100-op draw calibrates the mechanism at product altitude: 21 -> 12 command
buffers, 1,046 dispatches unchanged, and 10.4190116 -> 10.0756052 ms/token
(3.296%, 6/6 negative, CV 1.3835%). That is 38.156 microseconds recovered per
removed boundary. If the historical maximal policy reaches its pre-registered
2–3 command buffers, the measured projection is 0.687–0.725 ms/token, or
6.59–6.96% of the same-session default.

One fixed full-product discriminator is legal. Reuse rejected-branch commit
`216136f`; require 1,046 unchanged dispatches and at most three command
buffers before speed, then the unchanged gate/control and one six-block
process-isolated A/B with B/A <=0.950, six negative blocks, CV <=3%, and
TTFT/e2e <=3%. No 200/256 intermediate value, sweep, retry, or second policy.
Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-command-buffer-max.md`.

The fixed discriminator is complete. Gate/control held at 127/128 main,
64/64 B4, split 2/2, Paris, and 0/128 + 0/64 control. The mechanism reduced
21 command buffers to one with the complete 1,046-dispatch graph unchanged,
but direct product decode regressed `8.375927 -> 8.742152 ms/token`
(`B/A=1.043724`), TTFT regressed 11.436%, and request e2e regressed 10.093%.
The candidate remains REJECTED/default-OFF. Source:
`runs/mlx-command-buffer-max-policy/RESULT.md`.

**M4QK — Q/K RMSNorm→RoPE Metal MegaKernel
(cell 14, Phase 1).** **DONE / VERIFIED WIN 2026-07-29.** This was a distinct
candidate, not a retry of the
archived residual/add-RMSNorm MegaKernel. The actual MLX trace records, in
each of 28 layers, four dispatches for Q RMSNorm, four for K RMSNorm, four for
Q RoPE, and four for K RoPE. Replacing those 16 operations with one combined
Q+K Metal dispatch per layer removes exactly `15 * 28 = 420`
dispatches/token, reducing the shipping graph from 1,046 to 626 dispatches
without touching W8 QMV, V, KV cache copies, SDPA, masks, or cache semantics.

The measured launch calibration is `2.908506 us/dispatch`, giving a
`1.221573 ms/token` structural ceiling: 11.72% of the same-session
10.419 ms/token accepted path. A conservative 65% realization remains 7.62%,
above the 5% admission bar. Reuse only the width-128 TG256 reduction and
parity assets from `task/mlx-metal-megakernel-b4-parity-repair` at
`8b37fad3f4188d8871d908bf6ed496fb3c7b8967`; do not reuse its residual
rewiring. Reuse the process-isolated product protocol from
`task/mlx-command-buffer-max-policy` at
`6ed841d24b861a2e290010de47223f270dc4071f`.

One fixed `metal-qk-norm-rope` candidate is legal. Require the unchanged
gate/control, exactly 28 custom calls, exactly 626 total dispatches, preserved
169 W8 QMV / 28 SDPA / 56 KV-copy dispatches, and zero surviving old Q/K
norm/RoPE grids before speed. Then run exactly one balanced six-block product
A/B with B/A <=0.950, six negative blocks, ratio CV <=3%, and TTFT/e2e
ratios <=1.03. No geometry sweep, retry, residual/KV/SDPA/QMV fusion,
command-buffer policy change, MTL4, function stitching, or ICB experiment.
Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-qk-norm-rope-megakernel.md`.

The sole fixed candidate preserved the accepted BF16 cached RoPE-table
dtype/order, reduced exact dispatches `1,046 -> 626`, retained 169 W8 QMV /
28 SDPA / 56 KV-copy calls, and removed all old Q/K norm/RoPE grids. The
unchanged gate/control passed at 127/128 main, 64/64 B4, split 2/2, Paris, and
0/128 + 0/64 control. The one formal product draw measured
`9.198436516 -> 7.960358760 ms/token` (`B/A=0.865403457`, −13.46%), 6/6
negative blocks, 1.8837% CV, TTFT ratio 1.01311, and request-e2e ratio 0.89403;
the sole default-on confirmation reproduced `B/A=0.863896671`. Supervisor
verification passed and the default-on WIN merged. Source:
`runs/mlx-metal-qk-norm-rope/RESULT.md`.

**M4QR — post-QK residual/RMSNorm Metal MegaKernel
(cell 14, Phase 1 continuation).** **PARKED 2026-07-29 —
`STOP_MECHANISM`, route-inactive implementation.** The old residual/RMSNorm
candidate is not eligible for an
unchanged redraw: its repaired TG128 implementation passed gate but its one
old-base product draw had one positive block and 11.12% ratio CV, and the
subsequent forensics attributed the excess to the balanced instrument floor.
The new task instead starts from the merged `metal-qk-norm-rope` default and
must preserve its Q/K kernel unchanged.

The current exact trace retains 56 residual Adds and 57 non-Q/K RMSNorm
chains, each with cast/copy, square, reduction, and epilogue dispatches:
`56 + 4 * 57 = 284`. Replacing only those roles with 56 fused
residual-add/RMSNorm calls plus one plain initial-RMSNorm call removes 227
dispatches and targets **626 -> 399**. At `2.908506 us/dispatch`, the
structural ceiling is `0.660231 ms/token`, **9.204%** of the current
7.173209 ms/token default-on confirmation. A 65% realization is
`0.429150 ms/token`, **5.983%**, so the direction clears admission.

One fixed `metal-qk-residual-rmsnorm-tg128` candidate is legal. It must install
the current QK default first, reuse only the width-1024 TG128 reduction,
accepted cast/order, and real regression fixture from
`task/mlx-metal-megakernel-b4-parity-repair` at `8b37fad`, and never take over
the width-128 Q/K seams. Before the candidate product draw, a balanced
six-block current-QK true null must pass ratio `[0.98,1.02]` and CV `<=5%`
while recording per-request route/fallback, kernel-create/recompile/cache,
MLX allocator, RSS, load, and memory-pressure fields. Then require exact
626/399 dispatches, 28 preserved Q/K calls, 57 residual/norm calls, 169 W8
QMV, 28 SDPA, 56 KV copies, zero old residual Adds, and zero old non-Q/K norm
grids; the unchanged gate/control must hold at 127/128, 64/64, 2/2, Paris,
and 0/128 + 0/64. Only then may one balanced six-block product A/B run with
B/A `<=0.950`, 6/6 negative, CV `<=3%`, and TTFT/e2e `<=1.03`. No redraw,
sample repair, second geometry/candidate, Q/K/QMV/KV/SDPA/MLP fusion,
command-buffer policy, MTL4, function stitching, or ICB change. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-post-qk-residual-megakernel.md`.

The fixed task passed its A=A instrument floor (`1.002568568`, CV `1.586178%`)
and unchanged quality/control (`127/128`, B4 `64/64`, split `2/2`, Paris,
control `0/128 + 0/64`), but the actual-MLX mechanism remained
`626 -> 626`: residual custom calls were `0`, while the old Add count stayed
`56` and every old non-Q/K norm grid stayed `57`. Formal product timing was
therefore correctly suppressed, the candidate stayed default-OFF, and the
supervisor archived the verified STOP. This does not falsify the calculated
399-dispatch mechanism; it shows that this installer never reached the live
seams. Reopen only with a repository-backed pre-product route probe that
demonstrates candidate activity, then proves exactly `626 -> 399` with all
protected counts unchanged before authorizing any product draw. Source:
`runs/mlx-metal-qk-residual-rmsnorm-tg128/RESULT.md`.

**M4QRR — packed-embedding-aware live-seam residual MegaKernel repair
(cell 14, Phase 1 route repair).** **DONE / PRODUCT STOP 2026-07-29.** The
archived M4QR implementation is
route-inactive for a concrete code-level reason: after installing the accepted
`w8-lmhead` base, its `_model_ready` predicate still requires
`model.embed_tokens.weight.dtype == bfloat16`. The accepted tied table is an
MLX `QuantizedEmbedding` whose resident packed weight is `uint32`; its gathered
activation is BF16. The storage predicate therefore rejects every real decode
call before the live activation can be examined, exactly matching the observed
zero active calls and `626 -> 626` trace.

One distinct candidate,
`metal-qk-residual-rmsnorm-live-seam`, may reuse commit `21b961f` only for the
rejected variant, fixed TG128 arithmetic, fixture, counters, and product
instrument. It must preserve the rejected variant and replace the invalid
storage-dtype assumption with a packed-embedding-aware live-activation route
check. Before any product timing, an actual `mlx_lm.generate_step` route probe
and matched stage-counter trace must show 57 active custom calls, zero candidate
fallbacks for the traced eligible token, and exact `626 -> 399` dispatches with
28 Q/K, 169 W8 QMV, 28 SDPA, and 56 KV-copy calls unchanged. Any route or
mechanism miss is terminal STOP with no repair or redraw.

The measured admission is unchanged and unconsumed: 227 deleted dispatches at
`2.908506 us` give a `0.660231 ms/token` structural ceiling, 9.204% of the
7.173209 ms/token current-default confirmation; 65% realization projects
5.983%. After a fresh balanced A=A null and unchanged gate/control, only one
balanced product A/B may run. Merge/default-on requires B/A `<=0.950`, 6/6
negative blocks, population CV `<=3%`, TTFT and request-e2e ratios `<=1.03`,
then independent supervisor guard/smoke/gate/control verification and one
default-on confirmation. One candidate, one geometry, one product draw, one
STOP; no geometry change, partial scope, quantization change, Q/K/QMV/KV/SDPA
change, command-buffer tuning, or oracle/gate/harness edit.

The fixed live-seam task proved the diagnosis exactly on the pinned model:
the tied `QuantizedEmbedding` stores packed `uint32`, gathers BF16, and every
archived route predicate except resident-storage-is-BF16 held. The actual
`mlx_lm.generate_step` probe reached 57 custom calls, and the matched trace
passed every mechanism condition: `626 -> 399` dispatches, 56 fused plus one
plain residual/norm call, Q/K 28, W8 QMV 169, SDPA 28, and KV copy 56
unchanged, with all replaced grids absent. Gate/control remained 127/128,
64/64, 2/2, Paris, and 0/128 + 0/64.

The sole formal product draw nevertheless moved paired post-first latency
`7.730667 -> 8.107697 ms/token` (`B/A=1.048770653`), with only 4/6 negative
blocks and `8.237930%` ratio CV. TTFT and request e2e guardrails passed, but
the primary metric, sign, and CV bars failed. Supervisor verification was
ALL GREEN; the complete attempt is archived default-OFF with no merge. An
unchanged redraw, more repetitions, sample regrouping, or threshold change is
not eligible. Source:
`runs/mlx-metal-qk-residual-rmsnorm-live-seam/RESULT.md`.

**M4P — direct-product W4 MLP discriminator, then conditional Metal
MegaKernel (cell 14, Phase 2).** **DONE / QUALITY STOP 2026-07-29.** This was
a changed decision level, not a retry of M4T or the noisy host-wall recensus.
The accepted roofline measured W8
transformer-only saving **2.427 ms/token** and W4 **3.350 ms/token** on real
weights, leaving an incremental **0.923 ms/token = 8.30%** against the locked
11.117 ms/token product anchor. The later MLP recensus also observed
**8.07–8.98% apparent** magnitude but could not authorize a role-timer result.
Build exactly one default-OFF, group-64 candidate: accepted W8 q/k/v/o and tied
lm-head stay unchanged, only decode-shape fused `gate_up` and `down` use native
MLX affine W4, and M>1 remains BF16. Judge it directly with the unchanged
teacher-forced gate and one balanced six-block product A/B; no group/scope
retuning or redraw. A stable >=5% WIN may merge. Only after that WIN may a
fresh profile admit a threadgroup-local Metal MLP/subgraph MegaKernel with
another >=5% incremental product ceiling. CUDA cooperative-grid persistence,
atomic grid barriers, archived residual/RMSNorm MegaKernel redraws, and
device-timer retries remain excluded. Sources:
`runs/mlx-decode-roofline-attribution/RESULT.md`,
`runs/mlx-w4-mlp-gap-recensus/RESULT.md`, and
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w4-megakernel.md`.

The fixed candidate was built once with no group/scope tuning. Against a fresh
W8 baseline of 127/128 main and 64/64 B4, W4 produced **117/128** and
**54/64**; split-prefill stayed 2/2, Paris passed, and the control convicted
0/128 plus 0/64. Gate-before-speed therefore stopped the task before product
A/B or native graduation. Independent supervisor verification was green for
the unchanged default/control, the STOP was archived, and no source change
merged. The objective's conditional post-W4 census and Metal MegaKernel are
not eligible. Source: `runs/mlx-native-w4-mlp-product/RESULT.md`.

**M4C — order-preserving `mx.compile` fusion of the parity seams.** **LANDED
2026-07-25 (WIN, default-ON, merge `e718f0f`, record `5488c48`).** −13.393%
e2e by cutting 677 of 1748 decode primitives (−38.7%), gate anchor held at
126/128 / B4 63/64 / 2/2 / Paris, control convicted. Predicted 2.006 ms vs
1.960 ms measured — a 2.3% error against a dispatch model built before the
candidate existed. Transferable lesson (recipe draft pending): a
correctness-mandated seam rewrite that trades fused kernels for elementwise
chains leaves a large *dispatch* bucket that `mx.compile` can reclaim
**order-preservingly** — the fix is compile, never a revert to the native fused
kernel, which is what broke parity in the first place.

**M4I — product A/B instrument inoperable on the new tip default (cell 11).**
**ELIGIBLE 2026-07-25 — acceptance-surface blocker, not a speed item.** Measured
by M4B (`mlx-tip-default-gate-anchor`, verify_pass ALL GREEN, archived):
`omoe.bench_mlx_product_ab` fails closed with `arm A unexpectedly installed an
external candidate`. Structural, reproducible by reading:
`bench_mlx_product_ab.py:1-6` declares "Arm A is always the accepted `public`
MlxRunner variant"; `:381` builds arm A from `DEFAULT_MLX_VARIANT`; `:341`
rejects any arm A carrying `external_candidate_provenance`. Commit `69c8fc5` set
`DEFAULT_MLX_VARIANT = "gemv-projection"`, a key of
`EXTERNAL_MLX_CANDIDATE_MODULES`, so arm A is required to be and forbidden from
being an external candidate. **Consequence: no candidate can be accepted or
rejected on evidence on this tip** — this outranks every speed lever. The
harness is correct and whole-file protected; the fault is packaging (an accepted
product default carried by the external-candidate *staging* protocol).
`omoe/mlx_runner.py` is not protected and the candidate module reimplements
nothing — it installs the runner's own `_cached_table_rope`,
`_cached_weight_rmsnorm`, `_fused_gate_up_mlp`, exactly what the existing
`_VariantSpec` flags drive — so the accepted default can be graduated into a
native variant additively, with bit-identity provable by the recorded gate
counts (126/128, B4 63/64, split-prefill 2/2, Paris, control convicted). Scope
excludes `_variant_external_public_base` (wider semantic change) and keeps
`gemv-projection` registered for archived reproducibility. Alternative on
infeasibility: revert the default to `public`, accepting that every later B/A
then contains the banked +4.41%.

**M4R — Qwen3-0.6B MLX B=1 decode roofline / dispatch attribution (cell 11).**
**ELIGIBLE 2026-07-25 — measured, unattributed 3× gap.**
`runs/profile/qwen3-06b-m1pro-mlx/fused-gate-up-all-direct.json` (2026-07-24,
this box) puts `sync_wait_ms` at **10.872 ms/token = 69.8%** of a 15.571
ms/token decode step and explicitly declines to split it between Metal execution
and queue/command-buffer progress. Against that, a first-principles floor: the
runtime holds **596.05M BF16 params** (measured `active_bytes` 1192099848), so a
decode token streams ~**1.19 GB** of weights (transformer 440.47M = 880.9 MB;
tied lm_head 155.58M = 311.2 MB) plus ~73 MB KV at ctx 640 → ~1.27 GB, i.e.
~**6.35 ms/token** at the M1 Pro's ~200 GB/s. Measured decode is ~19–21 ms/token
— **~3× the bandwidth floor**, an achieved 32–58% of peak, and nothing in the
campaign record attributes the gap (M1P recorded GPU-busy counters as
unavailable). Every lever tried on this target so far has been host-side.
Scope (measurement only, one new `scripts/` probe, no default change, no quality
claim): measured achieved bandwidth + measured µs/dispatch on this box;
per-token byte and dispatch budget by projection role; predicted-vs-measured
reconciliation with the residual named; and the discriminator — **interleaved**
BF16 vs W8 vs W4 `mx.quantized_matmul` ratios at the real decode shapes,
including lm_head. Decides the whole Phase-2 direction: bytes-bound (→ weight-only
quant, role-scoped, floor 2.4) versus dispatch/occupancy-bound (→ fusion /
`mx.compile` / graph shape), or `CLOSED_ROOFLINE` at ≥85% of the achieved
roofline with no ≥5% dispatch bucket.

**LS0 — Llama c16 serving-gap attribution (cell 10).** **ELIGIBLE — owner
opened 2026-07-23.** Measured ceiling is the same-box VibeSys gap:
**C0 — tip saturation survey, Qwen3.5-2B / RTX 5070 (cells 6–7, ASSISTED).**
**CLOSED 2026-07-24 — Phase-6 measurement complete.** Measurement-only:
refresh Kineto decode @4k + prefill role
attribution @4k on tip, plus tip PP bf16 vs opt-in auto A/B under GPU flock.
Ceiling: Board B decode ~4.6% behind SGL fp8 + PP tip 7890 vs SGL 13161
(`runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/`). Spec:
`campaigns/qwen35-2b-rtx5070-beat-sglang/tasks/tip-saturation-survey.md`.

**C1 — SGLang prefill Board-B kernel-diff, Qwen3.5-2B / RTX 5070 (cell 7).**
**CLOSED 2026-07-25 — measured diff fed C4–C7.** Attribute the ~40% PP@4k gap vs same-day SGL fp8
(tip 7890 vs 13161). Identify named SGL prefill kernels / quantization scope
vs omoe bf16(+opt-in gate_up) so the next PP consumer is evidence-backed.
Spec: `campaigns/qwen35-2b-rtx5070-beat-sglang/tasks/sglang-prefill-diff.md`.

**C2 — unlock sgl-kernel / NVRTC for fused fp8 act-quant on sm_120 (cell 7 /
B6 trigger).** **CLOSED/SUBSUMED 2026-07-25 — C6 Triton act-quant removed the
quant overhead and C7 measured the skinny roles at 1.7–2.0x; no NVRTC unlock
was needed.**
Ceiling: gate_up **18–20%** of PP wall (`runs/qwen35-2b-rtx5070-prefill-residual/`);
prior blocker `libnvrtc.so.12` on CUDA 13. Vendor deepen / env pin under
`vendor/` only — no stock site-packages. Spec:
`campaigns/qwen35-2b-rtx5070-beat-sglang/tasks/prefill-sgl-kernel-nvrtc.md`.

**C13r4 — Qwen3.5 prefill fp8 razor unlock, RTX 5070 (cell 7).**
**CLOSED 2026-07-29 — VERIFY PASS, archived default-off.** C7 spent the eligible-kernel MFU lever (skinny
roles 1.7–2.0x bf16 at M=4096) but Board B remains roughly 0.60–0.72x SGLang
fp8 because `full_o`, `mlp_down`, and gate-up layer 15 remain bf16 after
125/128 razor failures. Re-bisect and try at most three gate-safe
mask/repair/role-local-quant candidates. WIN requires Board B ≥0.95x or Board A
≥5% with `gate_qwen35` ≥98%; otherwise STOP. Sources:
`runs/prefill-fp8-onecopy-close-sgl/RESULT.md`,
`recipes/prefill-fp8-role-widen-unblocked-by-triton-actquant.md`, and
`campaigns/qwen35-2b-rtx5070-beat-sglang/PLAN.md`.

**C14 — consume verified C13 into the explicit-fp8 preset, RTX 5070 (cell 7).**
**CLOSED 2026-07-29 — source/gate verified; r1 metadata-archived and r2
strict-performance STOP.** C13 measured
and the supervisor independently accepted C7 + `mlp_down` layers 12–23 at
127/128 with paired PP@4k **+5.86%/+5.35%**, but the composition is not the
no-override default under explicit `ANE_QWEN35_PREFILL_GEMM=fp8`. Integrate it
as that precision board's rollback-safe preset (global bf16 unchanged), then
spend at most three candidates on the lower 12 `mlp_down` layers; the identical
6144×2048 role is **1.93–1.99x** fp8-vs-bf16 in the C7 microbench. Residual
WIN requires ≥5% over C13 or Board B ≥0.95x; otherwise land only the verified
C13 preset and STOP the residual. Sources:
`runs/prefill-fp8-razor-unlock-close-sgl-r4/RESULT.md`,
`runs/prefill-fp8-gemm-vendor-sm120/RESULT.md`.

**C14r2 — exact C14 preset integration recovery (cell 7).**
**CLOSED 2026-07-29 — STOP, gate PASS.** R1 source independently verified
green; its merge was rejected by mis-populated RESULT `sla_target`. The exact
r2 recovery reran the
paired ≥5% C7→preset board and full guards, and leave `sla_target` blank.
One ordering measured +4.9028%, below the strict bar, so tip defaults remain
unchanged. No residual search or new optimization hypothesis. Sources:
`runs/prefill-fp8-preset-consumer-r1/RESULT.md` and
`campaigns/qwen35-2b-rtx5070-beat-sglang/PLAN.md`.

**C15 — profile-led sm_120 FP8/numerics residual, RTX 5070 (cell 7).**
**CLOSED 2026-07-29 — independently verified through C15r2 STOP; no merge.**
The strongest verified C13 board is **11315.5 / 14066.0 = 0.804x** same-day
SGLang FP8 and needs **+18.1%** to reach the 0.95 Board-B target. Before C13,
still-BF16 projections were **38.8% of FP8-board GPU busy**; converting only
`mlp_down` layers 12–23 then produced **+5.35%/+5.86%**, while the exact-shape
rowwise-FP8 kernel measured **1.93–1.99x** BF16. Profile the exact C13
composition first, then spend at most three candidates on a genuinely new
memory-safe sm_120 vendor FP8 GEMM or a mixed-precision/outlier numerics repair.
Do not repeat C13/C14 mask-only searches, residency, DeepGEMM, graph topology,
or silent `auto`. WIN requires ≥5% over exact C13 in both paired orders or
Board B ≥0.95x, gate 256 ≥98%, negative control, and no >3% decode regression.
Direction: `close-sgl-fp8-pp-board-b-residual`. Sources:
`runs/prefill-fp8-preset-consumer-r2/RESULT.md`,
`runs/prefill-fp8-razor-unlock-close-sgl-r4/RESULT.md`, and
`campaigns/qwen35-2b-rtx5070-beat-sglang/REPLAN-2026-07-29-c14-closure.md`.
The worker found a 2.08%-density exact K-column correction, and independent
verification passed, but merge escalated before integration because a valid
owner `EXPERIENCE.md` edit overlapped provenance append. The exact-source
recovery below supersedes the first run's performance claim.

**C15r2 — exact verified sparse-column integration recovery (cell 7).**
**CLOSED 2026-07-29 — STOP, gate PASS, archived default-off.**
Reproduce exactly worker commit `57a6275` from C15; no profiling, candidate
search, parameter change, or new mechanism. Re-run paired exact-C13 versus
candidate in both orders plus the 256-token gate and controls. The prior
independent verification accepted 252/256 and paired **+9.64%/+6.93%**.
WIN requires the same strict ≥5% repeated bar; leave `sla_target` blank because
the relative clause decides integration. Source:
`campaigns/qwen35-2b-rtx5070-beat-sglang/memory-hooks/verify-prefill-fp8-sm120-residual-r1-2026-07-29T12-23-14Z-verify_pass.md`.
The recovery was byte-equivalent and passed at **252/256**, but fresh paired
orderings measured only **+1.24%** and **+3.75%**. Both missed the 5% bar, so
the supervisor archived the STOP and left tip defaults unchanged. C15's
three-candidate cap is exhausted; evidence:
`runs/prefill-fp8-sm120-residual-r2/RESULT.md` and
`campaigns/qwen35-2b-rtx5070-beat-sglang/FRONTIER-2026-07-29-c15-closure.md`.

**C16 — bounded Board-B sm_120 backend/new-numerics mechanism hunt (cell 7).**
**ELIGIBLE — owner reopen 2026-07-30.** The canonical verified explicit-FP8
board remains **11315.5 / 14066.0 = 0.804x** same-day SGLang FP8, below the
0.95 target. C15 measured all current FP8 GEMMs at **131.444 ms / 32.19%** of
GPU busy; replacing that aggregate needs at least **1.193x** kernel speed to
project a 5% e2e gain. C15 also exhausted per-row MSE scales, exact output-row
repair, and exact K-column repair (the only gate-green arm reproduced just
+1.24%/+3.75%). Test at most three integration candidates from only two
classes: a newly supported sm_120 FP8 backend that first clears the 1.193x
microbenchmark projection, or a genuinely new gate-safe numerics mechanism
outside C15's portfolio with replicated paired **>=5%** Board-A gain. Do not
repeat masks, residency, silent `auto`, unsupported DeepGEMM, or K-column-only
repair. Direction:
`close-sgl-fp8-pp-board-b-mechanism-hunt`. Spec:
`campaigns/qwen35-2b-rtx5070-beat-sglang/tasks/prefill-fp8-board-b-mechanism-hunt-r1.md`.
Evidence:
`campaigns/qwen35-2b-rtx5070-beat-sglang/REPLAN-2026-07-30-c16-reopen.md`,
`campaigns/qwen35-2b-rtx5070-beat-sglang/FRONTIER-2026-07-29-c15-closure.md`,
and `runs/prefill-fp8-sm120-residual-r2/RESULT.md`.

**NE1 — Native assemble + multi-op fuse (cell 11).** **ELIGIBLE — owner
2026-07-25.** Predecessor campaign merged torch-free standalone seam ops
(default-OFF). First lever: partial-assembly proof under native flags ON, then
fuse adjacent ops (expected `qknorm+rope_store` or `add_rmsnorm+qknorm`) to
remove intermediate bf16 traffic. Ceiling: non-GEMM decode/prefill tail
(owner expects ≥5% e2e only after a measured fuse; assembly alone = ENABLE).
Spec seed: `campaigns/templates/OBJECTIVE.qwen3-4b-b200-native-fuse.md`.
GEMM/attention deferred unless a fresh profile names a ≥5% guard-safe lever.

**QS5 — Qwen3-4B c16 singleton-prefill/admission consumer (cell 9).**
**CLOSED 2026-07-28 — independently verified STOP (reproduction), default
OFF.** Reusing the accepted fast-prefill seam cut the weighted isolated
CUDA-event span **30.707→9.128 ms**. Both decisive exact c16 pairs cleared the
bar (**+21.996%/+33.813%**) and pooled throughput improved
**3143.612→3960.862 tok/s (+25.997%)**, with gate/control, service accuracy,
path attestation, rollback, guard, and PP/TG green. Acceptance still failed:
the two candidate medians reproduced **10.195%** apart after the sole allowed
complete retry (limit 5%). The named variant is retained at
`ANE_SERVE_QWEN_G1_PREFILL=1`; tip default remains OFF and there is no
auto-respawn. Source:
`runs/qwen3-4b-b200-serve-g1-prefill-fast/RESULT.md`.

**QS5P — Qwen3-4B c16 post-QS5 current-tip residual profile (cell 9).**
**CLOSED 2026-07-28 — INFRASTRUCTURE FAIL / NO PERFORMANCE VERDICT.**
QS5 is terminal and archived with tip defaults unchanged. The first QS5P
dispatch archived FAIL before any c16 sample because its manager-authored
contract required `qwen_g1_prefill=false` even though that health field exists
only in the unmerged QS5 branch. R2 then suffered a worker/process stall and
expired after three hours with zero run evidence. R3 was then dispatched with
`gpt-5.6-sol/xhigh`, Fast disabled, but ran for more than six hours with no
`RESULT.md`, no worker-created file or source change, and no GPU child process.
On the owner's explicit release instruction it was terminated, recorded as a
`worker_timeout`, and archived with the missing RESULT stated in `META.md`.
All three failures are infrastructure failures, not qualified performance
STOPs; QS5 remains the sole measured STOP. Do not respawn QS5P. Sources:
`runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md`,
`runs/qwen3-4b-b200-serve-g1-prefill-fast/RESULT.md`, and
`runs/qwen3-4b-b200-serve-postg1-residual-profile/RESULT.md`,
`runs/qwen3-4b-b200-serve-currenttip-residual-profile-r2/RESULT.md`, and
`runs/qwen3-4b-b200-serve-currenttip-residual-profile-r3/META.md`, and
`campaigns/qwen3-4b-b200-serve-mechanism/OBJECTIVE.md`.

**QS6 — Qwen3-4B c16 prefill↔decode scheduling/process separation (cell 9).**
**BLOCKED — requires QS5P terminal evidence.** S2 attributes the
remaining structural ceiling to ~140k eager launches plus 3.23 s of stream
synchronization in the measured window, while SGLang's process-separated
runtime is 1.93× faster and less host-load-sensitive. This is not yet a
dispatch item: QS5P must first provide a current-tip `omoe.profile`/nsys trace
that names a guard-safe ≥5% residual and a causal overlap/process
discriminator. Source:
`runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md`.

**QS4 — Qwen3-4B c16 fp8 decode gate/up+down transfer (cell 9).**
**PARKED — S2 precondition failed 2026-07-26.** Focused decode touches only
47.5% of wall and historically translates to c16 at ~0.19×; the Qwen fp8
stage-1 prior is 124/128 (96.9%). Reopen only after QS5/6 make the serving
envelope GPU-decode-bound and a fresh profile sizes ≥5% exact-c16 headroom.

**LS18R — Llama c16 non-GEMM bundle recovery/requalification (cell 10).**
**CLOSED 2026-07-28 WIN.** Fresh current-tip reconstruction of combined-KV
single scatter/in-place RoPE plus fused residual-add/RMSNorm passed independent
guard→smoke→gate/control verification and merged default-ON. Exact
opposite-order c16 pairs improved **+7.74%/+6.50%**, pooled throughput improved
**3066.66→3284.88 tok/s (+7.116%)**, and both focused B=16 teacher-forced
batches remained above 98%. The archived `silu_and_mul` arm remains a named
default-OFF reject at 97.93%. Source:
`runs/llama31-b200-serve-nongemm-bundle-recovery/RESULT.md`.

**LS19 — Llama c16 post-LS18 board and mechanism attribution (cell 10).**
**CLOSED 2026-07-28 — MEASUREMENT VERIFIED.** Fresh same-session medians are
omoe **3464.807** versus SGLang **4171.200 tok/s (0.83065×)** with zero request
failures. The three-regime wall/GPU ledger and one valid warmed nsys capture
found exactly one guard-safe mechanism above the campaign floor: the residual
combined-KV scatter costs **0.266425 ms/step**, **1023.072 ms / 5.3491%** of
served wall, for a zero-cost **5.6514% ideal c16 uplift**. Prefill↔decode
overlap and process isolation each cap at 4.0788%; padding-discounted
exact-length attention caps at 2.6274%; the largest exact G≥2 prefill leaf caps
at 2.1072%. Product defaults were unchanged, supervisor verification was ALL
GREEN, and the result was archived. Source:
`runs/llama31-b200-serve-post-ls18-attribution/RESULT.md`.

**LS19C — Llama c16 combined-KV scatter producer fusion (cell 10).**
**CLOSED 2026-07-28 — VERIFIED STOP.** The existing one-launch SGL
RoPE/KV-store producer supported zero-copy combined-buffer views and removed
all 32 residual scatters. Focused A16/K256 improved
**3.528434→3.276312 ms/step**, saving **0.252122 ms (7.1454%)** and recovering
94.63% of the registered ceiling; cache tests, both hard B=16 batches, gate,
control, service semantics, path, rollback, and B=1 TG were green. Exact c16
did not meet the pre-registered acceptance contract: the valid forward pair
was +9.6460%, while the reverse-order pair's sole retry remained timing-invalid
and was only **+4.0229% nominal**. The nominal pooled +6.0274% therefore is not
acceptance evidence. The candidate remains named and default-OFF; supervisor
verification was ALL GREEN and the run was archived. Source:
`runs/llama31-b200-serve-kv-scatter-producer-fusion/RESULT.md`.

**LS21 — Llama c16 terminal saturation scoreboard audit (cell 10).**
**CLOSED 2026-07-28 — VERIFIED TERMINAL STOP / `BENCH_INVALID`.** The
measurement-only task changed no source or default, passed supervisor
guard/smoke/gate verification, and archived at `2ade5d20`. It retained all six
fresh-server arms with zero request failures, but could not produce two valid
opposite-order pairs: pair-1 attempt 0's omoe span was **6.341%**, its sole
whole-pair retry was valid, and pair 2's omoe span was **6.493%** after that
retry budget had been consumed. Therefore there is no valid pooled LS21
throughput, parity, saturation, or regression result; its diagnostic medians
are not headroom. LS19 remains the latest valid authority at **3464.807 vs
4171.200 tok/s (0.83065×)**. The campaign reached its deterministic third STOP
and Phase 6 records a measured SKIP, but cell 10 remains OPEN with no closure
proposal and no new `NEXT:` consumer. LS20 remains BLOCKED at its measured
**2.1072%** ideal ceiling. Source:
`runs/llama31-b200-serve-terminal-saturation-audit/RESULT.md`.

**QS7 — Qwen c16 G=1 prefill bucket-graph leaf (cell 9).**
**CLOSED 2026-07-28 — WIN, independently verified and merged.** The
Wall-OSS-style two-graph scenario added one B=1/T=64 admit/prefill Graph A and
reused the B=16/K=256 decode Graph B. Opposite-order retry pairs improved exact
c16 throughput by **+50.25%/+51.70%**; pooled throughput was
**3078.559→4654.812 tok/s (+51.20%)**, with rollback/candidate reproducibility
**1.49%/0.54%**, `omoe.gate` **126/128 (98.4%) PASS**, negative control,
accuracy/path/guard, and B=1 PP/TG all green. Default `auto` is ON only for the
qualified Qwen3/BF16/capacity-16/max-length-2048 scenario; every contract miss
fails closed to the previous path. Source:
`runs/qwen3-4b-b200-serve-two-graph-r2/RESULT.md`.

Treat megakernel work as a scenario dispatch portfolio, not a universal
backend. The owner explicitly released the evidence-free R3 and authorized
continuation along the megakernel frontier. The task must therefore perform
its fresh current-tip local discriminator before editing: reproduce the G=1
prompt histogram and measure eager wall, CUDA-event GPU time, graph replay,
KV-mirror/store, and fused prelude shares. Implementation is legal only if
that exact B200 evidence conservatively projects ≥5% c16.

The first candidate is the Wall-OSS-style fixed **two-graph scenario**, not a
growing graph table: reuse the already-effective context-256 decode graph as
Graph B and build only the missing fixed-contract admit/prefill Graph A. Graph
A may cover the freshly confirmed prompt envelope (historically 1–62 tokens)
with fixed storage, device lengths/active rows/slot ids, append-only padding,
real-last logits, and direct-to-slot or producer-inclusive KV. All contract
misses route to the exact generic fallback. The 512/1024/2048 decode graphs
remain fallback and are not counted as fast-scenario work. After Graph A,
deepen into `qknorm+RoPE+KV-store` only when its executed GPU self-time remains
part of the ≥5% ceiling. A Blackwell persistent/CLC arm is conditional on at
least ~2×SM output tiles or an independently schedulable multi-problem queue;
G=1 small-M alone is a STOP condition, not justification.

Headroom is the still-unfalsified S2 envelope—52.5% eager prefill, 70.8% G=1
admit groups, ~140k eager launches and 3.23 s synchronization—plus QS5's
verified isolated **30.707→9.128 ms** reduction and two large but
noise-invalid c16 gains. Those numbers justify the discriminator; they do not
accept the candidate. Sources:
`runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md`,
`runs/qwen3-4b-b200-serve-g1-prefill-fast/RESULT.md`,
`docs/WALLOSS-TO-QWEN-LLAMA-TWO-GRAPH-GAP.md`,
`docs/ORIN-TO-B200-MECHANISM-TRANSFER.md`, KernelWiki
`technique-persistent-kernels`, `hw-clc`, and
`recipes/prefill-bucket-graph-capture.md`.

**QS8 — Qwen short-prefill scenario kernel portfolio (cell 9).**
**PARKED 2026-07-28 — QS7 residual precondition failed.** After Graph A, its
entire remaining replay was only **3.430 ms/admit**; even deleting all of it at
the conservative singleton-admit rate projected only **3.53% served wall**.
Direct-to-slot store measured **2.009–2.683 ms/admit**, lower still. Reopen only
if a changed workload or fresh producer-inclusive profile restores a measured
≥5% exact-c16 ceiling. Dispatch only when
one frozen `{phase,dtype,B,T_bucket,live_ctx_bucket}` leaf has both removable
GPU self-time and exposed-wall translation projecting to ≥5% c16. Reuse the
existing header-JIT `qknorm+RoPE+KV-store` consumer first: at B16×512 it cut
the prelude **3.463→1.899 ms** and wall **50.040→48.461 ms (-3.16%)**, proving
the dataflow mechanism while remaining below this campaign's bar alone.
CUDA-graph launch count is not headroom: the old B=1 decode probe removed
**368 launches/token** yet moved **2.80→2.76 ms (~1%)**, so decode stays closed
until a fresh profile proves that precondition flipped. A persistent/CLC leaf
also must show at least ~2×SM output tiles or an independent multi-problem
queue; M=16 alone is not justification. Sources:
`runs/qwen3-4b-b200-bf16-qknorm-rope-store-fuse/RESULT.md`,
`runs/qwen3-4b-b200-layer-megakernel/RESULT.md`, and KernelWiki
`technique-persistent-kernels`.

**LS20 — Llama c16 batched-prefill prelude megakernel leaf (cell 10).**
**BLOCKED — LS19 precondition failed 2026-07-28.** LS19 measured the largest
exact G≥2 prefill leaf (`B=12,T_bucket=12,live_ctx_bucket=256`) at only
**2.0637% served wall / 2.1072% ideal uplift**, below the required 5%.
Reopen only after a fresh current-tip profile measures a guard-safe ≥5% G≥2
prefill leaf. If that precondition flips, reuse the Qwen
stride/position-aware header-JIT RoPE+KV-store consumer for one exact
`{dtype,B,T_bucket}` leaf; Llama has no QK norm, but repeated per-row positions
must be explicit because a flat `arange(N)` is wrong for B>1. Profile
fused-add-norm separately, retain a generic fallback and kill switch, and
require both opposite-order c16 pairs plus pooled gain to clear 5%. Do not add
the rejected `silu_and_mul` arm (97.93% hard-batch top-1). Sources:
`runs/llama31-b200-serve-post-ls18-attribution/RESULT.md`,
`runs/llama31-b200-serve-nongemm-fusion-bundle/RESULT.md`, and
`runs/qwen3-4b-b200-bf16-qknorm-rope-store-fuse/RESULT.md`.

**LS4 — Llama c16 post-LS1 B=16 RoPE consumer (cell 10).** **ELIGIBLE —
owner structural reopen 2026-07-23.** The owner-authorized
`llama31-8b-b200-serve-structural` objective reopens the parked post-LS1
serving gap for a bounded Phase-4 consumer; it does not retry admission,
padding, or KV-mirror work. Fresh final-board throughput is omoe **1526.586
tok/s** versus SGLang **4196.609 tok/s**. The last valid B=16 node attribution
(pre-LS1, so hypothesis evidence only) measured RoPE at **0.743 ms/step,
326 nodes, 13.93% GPU-busy, +6.87% ideal headline ceiling**. Reconfirm that
role on current tip, then implement exactly one Llama-only batched q+k RoPE
reuse/fusion candidate with nonuniform per-row positions, Llama-3 scaling, an
explicit kill switch, and unchanged B=1/oracle paths. Prefer the accepted
FlashInfer cos/sin-cache path or source-visible SGL JIT before custom code.
WIN requires either **>=5%** exact same-session VibeSys c16 throughput, or
**>=0.50 ms/step** focused B=16 decode saving plus **>=3%** exact c16
throughput. Sources:
`campaigns/templates/OBJECTIVE.llama31-8b-b200-serve-structural.md`,
`runs/llama31-b200-serve-final-scoreboard/RESULT.md`, and
`runs/llama31-b200-serve-cbatch-attribution/RESULT.md`.

**CLOSED 2026-07-24 — STOP / AUTO-REJECTED.** Current-tip B=16 measurement
strengthened the GPU premise: RoPE was **0.852 ms/step, 320 nodes, 16.03% of
GPU union**, and one fused FlashInfer q+k call per layer reduced full focused
decode **4.9213 -> 4.3693 ms/step (-0.5521 ms)**. Exact opposite-order c16
throughput moved only **1537.66 -> 1549.98 tok/s (+0.80%)**, below both
registered bars, so the worker kept it default-OFF. Independent verification
then failed the protected module/class-binding guard; the branch is
auto-rejected and was not merged. Archive:
`runs/llama31-b200-serve-b16-rope-fuse/`.

**LS5 — Llama c16 device-resident feedback + retirement-safe overlap (cell
10).** **ELIGIBLE — measured causal experiment 2026-07-24.** The RoPE result
shows that a real **0.5521 ms/step** GPU decode reduction is largely hidden
from the c16 headline while TPOT remains **8.8–9.5 ms** against a **4.4–4.9
ms** focused GPU replay. Earlier step-correlated nsys measured a **3.624
ms/step** live-wall-minus-GPU envelope and exactly one D2H plus two H2D
transfers per step. The D2H API duration is mostly required wait for graph
completion and is not removable memcpy overhead; eligibility is therefore
limited to one causal experiment: determine whether device-resident
next-token/position feedback plus at most one retirement-safe overlapped step
removes inter-replay idle while preserving exact token emission, EOS/length
retirement, FIFO admission, and KV lifecycle. First prove a current-tip
CPU-controlled inter-replay gap of at least **1.0 ms/step**; otherwise STOP
without widening. No `model_llama.py`, oracle, gate, harness, GEMM, attention,
KV-kernel, or quantization edits. Sources:
`runs/llama31-b200-serve-cbatch-attribution/RESULT.md` §§6,9–10 and
`runs/llama31-b200-serve-b16-rope-fuse/RESULT.md` §§2,4–7.

**CLOSED 2026-07-24 — WIN / MERGED (owner-assisted).** The causal razor held:
a step-correlated nsys trace isolated a **p50 3.726 ms/step** CPU-controlled
inter-graph GPU-idle gap (every one of 127 gaps ≥1.0 ms). Feeding the next
input token back on device (off the in-graph argmax) plus retirement-safe
overlap collapsed it to **0.306 ms/step**, lifting exact opposite-order c16
**1558.2 → 2357.6 tok/s (+51.30%)** with byte-identical service semantics
(32/32), GATE PASS, negative control convicting, B=1 TG within x1.01. Default-ON
behind `ANE_SERVE_DECODE_RETIRE_OVERLAP` (`=0` byte-identical rollback). Merged
`1199a107 → 68f9219`, archive `55b8eef`. Merge initially false-blocked by a
mis-set RESULT `sla_target` (parity number) + an archiver pyc FATAL, both
outside the manager edit lane; owner cleared them and landed it. Archive:
`runs/llama31-b200-serve-cbatch-retire-overlap/`. Recipe:
`recipes/decode-retirement-overlap-device-feedback.md`.

**LS6 — Llama c16 post-overlap B=16 decode attribution + guard-safe surface map
(cell 10).** **ELIGIBLE — precondition flip 2026-07-24.** The merged LS5 overlap
WIN causally invalidated the pre-overlap B=16 attribution: the 3.726 ms/step
host-serialized gap that dominated the step is gone (→0.306 ms/step), so the
decode step moved from host-bound toward GPU-bound and every role's *share of
the step* changed. Owner directive: do not re-trust the pre-overlap shares.
First Phase-4 task after the WIN is measurement-only (0 optimization candidates):
on current tip (`55b8eef`, `ANE_SERVE_DECODE_RETIRE_OVERLAP` default-ON), re-derive
the steady-state B=16 decode role breakdown (gate/up, down, qkv, o_proj GEMM;
attention+mask; RoPE; KV write; RMSNorm; sampling/overlap residual) with GPU-time
ms/step and share of the *post-overlap* step; give ideal-headroom ceilings for the
top roles; compare omoe's decode GEMM kernel/layout to SGLang's actual choice at
M=16 (objective ranked-lever #1 precondition); and, per candidate lever, map role
→ exact call site → whether that site is a **frozen guard root** (per
`orchestrate/guard.py` `MODEL_SPECS`: `Llama.forward`, `Llama.forward_batched`,
`Llama._cos_sin`, `Llama._attn`, `linear`, …) or an editable `omoe/backends/*`
surface reachable through an existing dispatch hook — i.e. whether a **guard-safe**
fusion surface exists at all (the exact question that auto-rejected LS4). Deliver
one ranked next-lever recommendation with a measured ceiling clearing **≥5% c16**
or **≥0.50 ms/step** and its guard-safe implementation surface. Verdict STOP =
measurement complete, not a rejection. Sources:
`runs/llama31-b200-serve-cbatch-retire-overlap/RESULT.md`,
`runs/llama31-b200-serve-cbatch-attribution/RESULT.md`, `orchestrate/guard.py`,
`campaigns/templates/OBJECTIVE.llama31-8b-b200-serve-structural.md` (ranked levers).

**LS7 — Llama c16 post-overlap batched RoPE re-land (cell 10, LS4 re-score).**
**ELIGIBLE — precondition flip 2026-07-24.** LS4 measured a faithful (gate PASS)
batched q+k FlashInfer RoPE fusion saving **0.5521 ms/step**, but it STOPped
because the saving was masked by the then-host-bound step (only +0.80% c16) and
its branch auto-rejected on an ambient `model_llama` import. Both blockers are
now gone: LS5 merged the retirement-overlap WIN (step is GPU-bound; LS6 measured
graph GPU union 5.460 ms/step with every role's share inflated ~1.60×), and LS6
mapped the guard-safe surface — the served RoPE site is `Llama.forward_static_batched`,
which is **not** a frozen guard root and is not reached by one, so a body-only
edit with a **function-local** FlashInfer import (no `_cos_sin`/`forward_batched`/
`__init__`/module-level-import/class-data change) is guard-safe. Re-land the same
faithful fusion (preserve Llama-3 scaling + nonuniform per-row positions, consume
the frozen `_cos_sin` cos/sin tables), behind kill switch `ANE_LLAMA_BATCH_ROPE_FUSED`,
B=1/oracle unchanged. WIN requires **≥5%** exact c16, or **≥0.50 ms/step** focused
B=16 decode saving plus **≥3%** exact c16 (opposite-order pairs, all guardrails
green). Measured ~8% post-overlap c16 ceiling. A miss here is a genuine post-WIN
qualified STOP. Sources: `runs/llama31-b200-serve-b16-rope-fuse/RESULT.md`,
`runs/llama31-b200-serve-postoverlap-attribution/RESULT.md`, `orchestrate/guard.py`,
`omoe/backends/rope.py::llama_apply_rope_fused`.

**LS8 — Llama c16 decode-attention context scaling (cell 10).** **ELIGIBLE —
LS6-measured 2026-07-24.** LS6 (`runs/llama31-b200-serve-postoverlap-attribution/RESULT.md`
§§2,4) found the served decode attention runs `F.scaled_dot_product_attention(qh,
kh_full, …)` over the **full `max_len=2048`** key buffer every step regardless of the
~50–350-token live context — **~85% of attention work is wasted**. Attention is
**0.833 ms/step** (~15% of the post-overlap step), ideal ceiling **+12.8% full /
~+8.9% bucket est.** — the largest remaining bf16 lever. Guard-safe surface confirmed:
call site `forward_static_batched:600` (editable, not frozen) + bucketing gate in
`graph_decode.py` (editable); the frozen `Llama._attn` is the oracle/B=1 path only and
stays untouched. Objective ranked-lever #2; clearest structural gap vs SGLang paged
attention. Make decode attention cost **scale with real context** (reuse an
end-to-end-qualified FlashInfer paged/batched decode API or context-bucketed graph
capture — swap only with a qualified API, no custom kernel), guard-safe, behind a kill
switch, with a correctness proof across variable per-row contexts, admission turnover,
retirement, EOS + service-semantic parity. WIN requires **≥5%** exact c16, or **≥0.50
ms/step** focused B=16 decode saving plus **≥3%** exact c16. If no graph-capturable
correctness-preserving surface exists, STOP. Sources:
`runs/llama31-b200-serve-postoverlap-attribution/RESULT.md`,
`campaigns/templates/OBJECTIVE.llama31-8b-b200-serve-structural.md` (lever #2),
`orchestrate/guard.py`, `omoe/graph_decode.py`, `omoe/model_llama.py:forward_static_batched`.

**LS9 — Llama c16 post-attention Phase-6 scoreboard + re-attribution + SGLang anchor
(cell 10).** **ELIGIBLE — Phase-6 audit after 3 merged WINs 2026-07-24.** With
overlap (LS5 +51.30%), RoPE (LS7 +12.11%), and attention-context (LS8 +9.17%) all
merged (board ~2742 tok/s, ~0.65× SGLang), and LS6 showing decode GEMM at SGLang's
cuBLASLt nvjet kernel + KV <0.45 ms/step, the big bf16 structural levers are
near-exhausted. Measurement/report task (0 optimization candidates, verdict STOP,
no default change): (1) fresh same-session exact c16 board — omoe current tip (all
wins default-ON) vs fresh same-box SGLang 0.5.15, opposite-order median-of-5 — the
authoritative post-all-wins parity ratio, refresh `docs/TIP-SCOREBOARD-llama31-8b-b200.md`;
(2) re-derive the now-smaller decode step's role table (ms/step, share, GPU union,
residual); (3) determine the largest remaining bf16 lever with a guard-safe surface
and ≥0.50 ms/step / ≥5% ceiling on the current step (evaluate LS6's noted
`--bf16-gemm-backend cutedsl` TGV opt-in on qkv+o_proj), or state bf16 exhausted;
(4) decompose the residual gap to SGLang into where SGLang runs fp8/quant vs omoe
bf16, so the owner can decide an fp8/Phase-5 reopen on evidence. Do NOT declare
saturation/close the cell from the scoreboard alone (objective out-of-scope). Sources:
`runs/llama31-b200-serve-postoverlap-attribution/RESULT.md`,
`runs/llama31-b200-serve-final-scoreboard/RESULT.md` (SGLang launch + board method),
`docs/TIP-SCOREBOARD-llama31-8b-b200.md`,
`campaigns/templates/OBJECTIVE.llama31-8b-b200-serve-structural.md`.

**LS10 — Llama c16 per-token decode structural gap probe (omoe vs SGLang, cell
10).** **ELIGIBLE — owner-directed deep probe 2026-07-24.** LS9's role-based view
found no single bf16 role ≥bar, but the arithmetic shows an above-bar aggregate:
GEMMs are the identical cuBLAS nvjet kernels (~2.85 ms/step, 67% of the 4.26 ms
union) on both engines, yet omoe TPOT 4.86 vs SGLang 3.48 ms ⇒ omoe carries
~0.78–1.4 ms/step more non-GEMM per-token work (0.550 ms residual/argmax/feedback/
embed/mask bucket; 256-key attention min-bucket floor vs SGLang exact-length
paging; KV management; inter-kernel scheduling / union→TPOT overhead). Measurement/
probe (0 optimization candidates, verdict STOP): kernel-aligned omoe-vs-SGLang
per-token decode decomposition at matched B=16/M=16/bf16 that locates where the
extra ~1.38 ms/step lives kernel-by-kernel (GEMM should ≈0), assesses per
above-noise category a guard-safe omoe change + measured/estimated ceiling, and
delivers a ranked list of reachable structural sub-levers ≥0.50 ms/step / ≥5% c16
with guard-safe surfaces, OR an evidenced irreducibility verdict. Constraints: no
host-sync re-litigation (LS5 consumed it), no D2H/union→TPOT-as-removable, measure
GPU-time under graph (G6), SGLang internals read-only reference (no SGLang/omoe
source edits). Sources: `runs/llama31-b200-serve-postattn-scoreboard/RESULT.md`
§§2-5, `runs/llama31-b200-serve-postoverlap-attribution/RESULT.md`,
`orchestrate/guard.py`, `.agents/skills/nsys-omoe/SKILL.md`.

**Cell 10 CLOSED — BF16-SATURATED (owner park 2026-07-25).** Campaign
`llama31-8b-b200-serve-structural` landed **LS5/LS7/LS8** WINs (c16 1526→2798,
parity 0.364×→0.677×); LS6/LS9/LS10 are measurement-closed. Remaining bf16
fusion bundle (combined-KV + silu_and_mul + fused_add_rmsnorm + sub-128 attn)
is **PARKED — sub-bar** (optimistic ~5.9% c16, realized <5%, fails ≥0.50 ms/step).
**fp8 (Phase-5, gate/up+down weight quant)** is **PARKED — owner-gated** (~0.88
ceiling, razor-risk, needs a Llama B=16 fp8 faithful-at-98% gate). The rest of the
gap is SGLang paged-KV/`trtllm_mha` architecture, irreducible guard-safe at bf16.
See CAMPAIGNS.md cell 10 CLOSED disposition.

**LS11 — Llama c16 fp8 gate/up+down decode-GEMM faithful-at-98% probe (cell 10,
Phase-5).** **ELIGIBLE — owner Phase-5 reopen 2026-07-25.** After 3 bf16 WINs
(0.677× parity, GEMM-dominated step, SGLang also bf16), fp8 weight-quant on the
two large memory-bound roles (gate_up 1.334 + down 0.776 ≈ 2.11 ms/step) is the
only remaining headline lever (~+30% c16 → ~0.88 parity, necessary-not-sufficient),
and it is razor-risk (fp8 98%-floor priors 96.9% FAIL; qwen3 batched-prefill fp8
projection weight-quant PASSED 98.4%). ENABLE-capable gate-qualification probe:
wire fp8 gate/up+down env-gated default-OFF, guard-safe (edit `forward_static_batched`
body + function-local import + **lazy** fp8 weight quant, NOT frozen `Llama.__init__`),
qualify faithful-at-98% via a **focused B=16 fp8-vs-bf16 top-1** (gate_llama does
not exercise the batched path), report the margin + projected decode-GEMM saving.
ENABLE if faithful+wired+no-tip-regression (durable substrate for the consumer);
STOP if razor-blocked. Do NOT default-ON or run the c16 A/B (that is the follow-on
consumer, precision=fp8 with fp8_baseline_attr = this probe's accepted attr). Sources:
`runs/llama31-b200-serve-struct-gap-probe/RESULT.md`, `omoe/backends/fp8_gemm.py`,
`recipes/fp8-b1-stage1-razor-rejects-faithful-fusion.md`, `EXPERIENCE.md` 2026-07-17.

**LS0 — Llama c16 serving-gap attribution (cell 10).** **CLOSED 2026-07-23 —
MEASUREMENT VERIFIED / LS1 TRIGGER FIRED.** Initial ceiling was the same-box VibeSys gap:
omoe Llama cbatch **882.3 tok/s** versus SGLang **4001.6 tok/s** (a 3119.3
tok/s / 78.0% anchor shortfall), TTFT p50 **683.5 vs 36.5 ms**, with only
**39/101** admit groups batched. The first Phase-4 task is measurement-only:
under one exclusive GPU, refresh the exact c16 A/B and attribute decode-step
wall/GPU-busy, active-batch occupancy, admission/prefill/TTFT, pad hit-rate,
and KV mirror traffic. It must nominate one consumer only when the measured
zero-cost ceiling is >=5% headline or >=1 ms and moves the headline. Reuse the
landed Qwen serving substrate; default-skip length reordering, per-admit
multi-GB allocation, indexed-scatter (Qwen +0.5%), and capacity-bucket graphs
(Qwen 98.8% full) unless Llama evidence flips their preconditions. Sources:
`runs/llama31-omoe-vibesys-cbatch-enable-20260723/RESULT.md` and
`runs/llama31-vibesys-protocol-20260723/RESULT.md`. Spec:
`campaigns/llama31-8b-b200-serve-cbatch/tasks/llama31-b200-serve-cbatch-attribution.md`.
Fresh verified LS0 medians are omoe **1464.039** versus SGLang **4140.463
tok/s**. Occupancy is 98.881% at B=16 (capacity buckets remain STOP). The G=1
admission fallback owns **2846.461 ms / 13.91%** of the engine ledger and a
**+16.16% ideal headline ceiling**. Archive:
`runs/llama31-b200-serve-cbatch-attribution/`.

**LS1 — Llama c16 G=1 optimized-prefill reuse (cell 10).** **CLOSED
2026-07-23 — MERGED WIN.**
LS0 measured 74 G=1 admissions taking **2846.461 ms**, 13.91% of the serialized
engine ledger; eliminating the bucket has a +16.16% ideal headline ceiling.
`BatchedGraphDecoder.prefill_slot` currently invokes sacred `m.forward`, while
the accepted engine `m.forward_prefill` path already carries the Llama PP
SwiGLU, RoPE, and last-token optimizations. Route only the serving G=1
fallback through that existing candidate with an explicit kill switch; keep
the oracle untouched. Pre-registered mechanism bar: save at least **13.60 ms
per average G=1 group**, then clear **>=5%** same-session VibeSys c16
throughput with accuracy/gate green and no >1% same-session current-tip B=1 TG
regression. Do not add bucket graphs without a separate in-stream launch-gap
A/B. Current-main TG was above its archived accepted number during LS0 despite
zero product changes, so LS1 must record a clean current-tip baseline rather
than misattribute shared-box drift. Provenance:
`runs/llama31-b200-serve-cbatch-attribution/RESULT.md`.

The Llama-only consumer landed default-ON with
`ANE_SERVE_LLAMA_G1_PREFILL=0` rollback. Weighted G=1 model-plus-mirror wall
fell **33.100 -> 16.330 ms** (−16.770 ms), exact opposite-order VibeSys c16
pairs improved **+5.37% / +6.76%**, and pooled throughput improved
**1429.140 -> 1504.106 tok/s (+5.25%)**. Independent guard/smoke/Llama gate
and negative control are green; the Qwen shared-seam gate and same-session
B=1 TG guards passed. Merge `e4100e8`; archive
`runs/llama31-b200-serve-g1-prefill-fast/`.

**LS2 — Llama c16 post-G1 residual qualification (cell 10).**
**CLOSED 2026-07-23 — BUDGET STOP / NO NEXT.** LS1 is a verified merged WIN,
so the campaign consecutive-STOP counter reset to zero. LS0's pre-LS1 decode
roles had zero-cost ideal headline
ceilings of **+12.10% gate/up** (1.247 ms/step), **+7.80%
attention/mask** (0.836 ms), **+6.88% down GEMM** (0.744 ms), and **+6.87%
RoPE**, but the shares are non-additive and LS0 selected no individual decode
kernel. Re-profile merged tip under the exact c16 protocol and refresh the
same-GPU SGLang anchor. The task may nominate exactly one later reuse consumer
only if a current-tip executable seam has >=5% headline or >=1 ms serving
headroom and a plausible headline route; otherwise record saturation/PARK.
KV mirror, capacity padding, RMSNorm, indexed scatter, length reorder, and
per-admit allocation remain default-skips absent flipped measurements.
Provenance: `runs/llama31-b200-serve-cbatch-attribution/RESULT.md` decode-role
and anchor tables plus the merged LS1 archive above.

The registered three-hour measurement cap expired before a complete fresh
post-LS1 c16 pair, serialized ledger, nsys capture, smoke, or Llama gate was
retained. Independent verification passed and the unchanged run was archived
at `runs/llama31-b200-serve-postg1-residual/`. Interrupted output is invalid;
there is no current-tip metric or eligible consumer, and the fixed task budget
forbids automatic respawn. This preserves the residual as unresolved rather
than converting stale pre-LS1 ceilings into a negative result.

**LS3 — Llama c16 Phase-6 final scoreboard (cell 10).** **CLOSED 2026-07-23
— ARCHIVED STOP / PARK-GAP-UNQUALIFIED.** This measurement-only floor-6.1/6.3
exit task refreshed the exact exclusive board without retrying LS2 or changing
product code. Fresh median-of-5 results are omoe **1526.586 tok/s** versus
SGLang **4196.609 tok/s**: omoe is **36.38%** of anchor and **2670.024 tok/s
(63.62%)** short. Both historical anchors reproduced within 1.5%, VibeSys
accuracy passed on both servers, Llama gate/control passed, and independent
verification is green. No executable seam was measured, so there is no NEXT
and this is explicitly not a saturation/roofline claim.

The TG guard was noise-valid but performance-red at
**4.910837/5.067751 ms/token** versus accepted-tip ×1.01 limits
**4.445773/4.551309**. LS3 made zero product/default changes; the current-main
drift (~0.51/~0.56 ms/token absolute) is below the objective's ≥1 ms threshold
for reopening closed B=1 work, but it prevents a clean parity/closure claim.
Archive: `runs/llama31-b200-serve-final-scoreboard/`.

**S1c — Serve KV indexed-scatter + pad/gather Pareto (cell 9 residual).**
**CLOSED 2026-07-23 STOP-parity.** Indexed scatter GATE PASS (99.2%) and
microbench mirror collapse (576→73 @G=8), but VibeSys c16 same-session A/B
only **+0.5% pooled** (<5% bar). Kept OPT-IN `ANE_SERVE_KV_SCATTER=1`
(default OFF). Archive `runs/qwen3-4b-b200-serve-kv-scatter-pad/`. S1d
capacity-buckets already STOP (98.8% B=16 occupancy).

**B32s — bf16 B=1 QK fuse default-ON salvage (cell 2).** **CLOSED 2026-07-23
WIN MERGED** at `e42c814`. Default-ON `ANE_B1_QK_FUSE` on bf16 board only;
hard-guard OFF under fp8/auto. Same-session bf16 PP **29.2→27.5 (−1.8 ms@4k)
/ 64.8→62.1 (−2.7 ms@8k)**; gate 126/128 both boards; CONTROL PASS. Archive
`runs/qwen3-4b-b200-b1-bf16-qk-fuse-salvage/`.

**B30 — decode weight-only W8/W4/NVFP4 probe (cell 1).** **CLOSED 2026-07-23
STOP.** W4 fast but gate 121/128=94.5%; W8 gate-green but only ~+0.016 ms/step
(lm_head) below 0.15 ms bar. Nothing shipped. Archive
`runs/qwen3-4b-b200-tg-weight-only-probe/`.

**B35 — batched fp8 packed-UE8M0 / quant-tail fusion (cell 3).** **CLOSED
2026-07-23 STOP.** No OPEN class ≥5% recoverable; packer ~0.6% of wall;
0 candidates coded. Archive `runs/qwen3-4b-b200-batched-fp8-quant-tail/`.

**S1b — Pad-to-bucket serve admit (cell 9).** **WIN MERGED 2026-07-23.**
Default-ON `ANE_SERVE_PAD_BUCKET=1` (+11.5–11.9% vs S1 tip; cand median
~1699–1717 tok/s). Artifact:
`runs/qwen3-4b-b200-serve-cbatch-pad/RESULT.md`. Residual S1c → STOP-parity.

**S1 — Serve cbatch TTFT / VibeSys c16 gap (cell 9).** **ENABLE then
superseded by S1b WIN.** FIFO `prefill_slots` default-ON. Artifact:
`runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md`.

**L0 — Llama B=1 exclusive-GPU TG headroom attribution (cell 8).**
**CLOSED 2026-07-22 / L1 TRIGGER FIRED.** Exclusive steady-state `nsys` on
GPU0 measured 1,132 launches/token and only 32.4–32.7% GPU busy. The explicit
kernel-launch API residence is **5.733 ms/token (24.6%) at TG@4k** and **7.846
ms/token (26.4%) at TG@8k**, excluding memcpy and synchronization time. Owner
independent rerun on exclusive GPU2: guard, smoke, `omoe.gate_llama` 126/128,
B=4 64/64, prefix/Paris, and negative controls all green. Artifact:
`runs/llama31-b200-tg-headroom-r2/RESULT.md`.

**L1 — Llama-3.1-8B static CUDA-graph decode path (cell 8).** **CLOSED —
MERGED WIN 2026-07-22.** `Llama.forward_static` landed
default-OFF in `ddad121`; graph teacher forcing is 128/128 at both 4k and 8k,
and full gate/control are green. Directional replay is stable at
**4.450 / 4.598 ms/token**, but eager host jitter invalidated the old
max-minus-min claim. The follow-up exclusive A/B has now qualified the runtime
at **24.442->4.744 ms/token @4k** and **21.634->4.900 @8k**, with graph 128/128
at both depths and full gate/control green. Its branch was not merged because
one unnecessary `forward_prefill` class alias change first triggered the
protected binding guard; the exact recovery restored the original alias and
merged default-ON in `8311b66`. Eager rollback:
`ANE_LLAMA_DECODE=eager`. Provenance:
`runs/llama31-b200-{tg-headroom-r2,cuda-graph-land-r3,graph-decode-winqual}/RESULT.md`.

**L2 — Llama post-graph TG residual attribution + fresh SGLang anchor (cell
8).** **CLOSED — MEASUREMENT COMPLETE / PARITY 2026-07-22.** Fresh exclusive
graph-tip wall is **4.401755/4.506246 ms/token** at 4k/8k versus same-GPU,
same-day SGLang 0.5.15 at **4.385269/4.489926**: a residual of only
**0.016487/0.016320 ms** (0.376%/0.363%), inside the 0.3 ms allowance. Bounded
node traces show 879 device kernels/token and 90.75%/91.86% summed GPU-active
share. Gate/control and owner verification passed. Provenance:
`runs/llama31-b200-postgraph-profile/RESULT.md`.

**L3 — Llama RoPE + K/V-store JIT port (cell 8).** **PARKED — CELL CLOSED.**
The exact 320-kernel seam costs **0.652263/0.656279 ms/token** at TG@4k/8k;
the pinned SGLang source exposes `apply_rope_inplace_with_kvcache`, so the
implementation route is concrete. However, parity is already reached and
even the impossible zero-cost ceiling is below the objective's >=1 ms
post-parity continuation threshold. Reopen only if a fresh same-manifest
anchor creates a >=1 ms TG deficit or the cell owner explicitly broadens the
absolute-latency objective. Provenance:
`runs/llama31-b200-postgraph-profile/RESULT.md`.

**L4 — Llama B=1 BF16 PP@4k/8k attribution + fresh SGLang anchor (cell 8, PP
scope).** **ELIGIBLE — owner reopened cell 8 for PP (2026-07-22).** The
`llama31-8b-b200-pp` OBJECTIVE explicitly broadens the closed-TG objective to
attack the deferred prefill gap (L3-reopen condition "cell owner explicitly
broadens the absolute-latency objective" is met). Measured ceiling: Phase-0
provisional eager-tip PP is **63.3/132.5 ms** vs same-box SGLang **46.7/99.3
ms** (~0.74–0.75× throughput → ~26% / ~34% recoverable e2e), well above the 5%
WIN bar. PP still runs the *preserved eager* forward_fast path (causal-SDPA +
enable_gqa + fused-QKV/gate_up GEMMs), so the launch-vs-compute split is
unknown and must be attributed under an exclusive GPU before any kernel ships.
First task (`llama31-b200-pp-attribution`) is measurement-only: fresh
noise-controlled PP@4k/8k tip wall, fresh same-day SGLang PP anchor, and an
nsys role table (GEMM roles / SDPA prefill attn / RoPE / KV-store / lm_head /
norm / pointwise) with wall-vs-GPU-busy gap and a per-role zero-cost ceiling,
to fork Phase-1 (graph/launch) vs Phase-3 (epilogue/DeepGEMM/selective-fp8)
levers. Provenance: OBJECTIVE `campaigns/templates/OBJECTIVE.llama31-8b-b200-pp.md`,
tip board `docs/TIP-SCOREBOARD-llama31-8b-b200.md`.
**CLOSED-PARITY 2026-07-23.** Attribution (`runs/llama31-b200-pp-attribution/`)
found B=1 BF16 prefill **COMPUTE-BOUND** (busy 96.7/99.0%), tip PP 58.99/124.98
vs SGLang 47.10/98.74 (1.25/1.27×). Three faithful, guard-clean, default-ON
fusions merged: **SwiGLU epilogue** `64a769d` (−13%; DeepGEMM N=28672), **RoPE
q+k** `cc9ff8f` (−9–10%; 320→32 kernels, flashinfer cos/sin-cache), **lm_head
last-token slice** `84dbbe9` (−4.4/−5.0%; bit-identical). Final same-day exclusive
parity (`runs/llama31-b200-pp-final-parity/`): omoe **43.97/94.47 ms** vs SGLang
**45.25/100.85** = **0.97×/0.94× — ahead at both depths**, SLA met; gate 126/128,
TG untouched. Residual saturated (SDPA near-roofline, bf16 GEMMs irreducible, fp8
ANTI at B=1) — no gate-safe ≥1 ms lever. Two merge records were mislabeled
(swiglu-land committed a graph-decode doc, lmhead committed the rope doc); code
correct, records superseded by the postfuse-confirm + final-parity RESULTs.
**Status → PARKED (cell closed).**

**B1 — widen fp8 Linear coverage, batched prefill (cell 3).**
Ceiling: ~12–13% (fairness board `runs/fp8-fairness/20260717T123147Z-omoe-rerun/`:
SGLang-fp8 39.5 vs omoe-fp8 44.6 ms @B16x512; 40.4 vs 45.4 @B64x128). Mechanism:
omoe fp8s 4 projections, SGLang W8A8s all Linears — a coverage gap, not a
kernel gap. Spec ready: `tasks/qwen3-4b-b200-fp8-widen-linears.md`.
Provenance: EXPERIENCE 2026-07-17 fp8-fair-anchors.
**CLOSED 2026-07-18 MERGED-PARTIAL:** k/v (+lm_head) fp8; missed ≤41 hard bar;
archive `runs/qwen3-4b-b200-fp8-widen-linears/`. Residual vs SGL is non-GEMM.

**B2 — B=1 PP fp8 parity vs SGLang-fp8 (cell 2).**
Ceiling: 6–9% (25.72 vs 24.35 ms @4k; 57.01 vs 52.52 @8k). Spec ready:
`tasks/qwen3-4b-b200-pp-fp8-parity.md`. Provenance: EXPERIENCE 2026-07-17
fp8-fair-anchors (claim-downgrade line).
**CLOSED 2026-07-18 STOP / superseded by widen:** archive
`runs/qwen3-4b-b200-pp-fp8-parity/`.

**B3 — batched/long prefill non-GEMM fusion (cell 3).**
Ceiling: ~10% (~5 ms of 49 residual at B16x512, bf16 and fp8 boards alike;
norm/rope/SwiGLU-tail/KV-write slice — GEMMs already ~99% MFU). Spec ready:
`tasks/qwen3-4b-b200-prefill-nongemm-fuse.md`. **Caveat:** the batched-prefill
cycle verdict called this slice "SGLang megakernel fusion, out of reuse-first
scope" — dispatching B3 is an owner decision to widen scope to custom fused
kernels. Provenance: EXPERIENCE 2026-07-16 batched-prefill / 2026-07-17
batched-prefill-residual.
**Dispatched 2026-07-20 (owner):** first concrete lever
`tasks/qwen3-4b-b200-bf16-qknorm-rope-store-fuse.md` (fuse SGL qknorm +
rope_store; WIN bar B16×512 ≤49.2 ms). Sibling reuse task (cell 2, not B3):
`tasks/qwen3-4b-b200-b1-pp-deepgemm-swiglu-port.md` (port DeepGEMM SwiGLU
epilogue to B=1 `forward_prefill`).
**CLOSED 2026-07-21 (MERGED WINs):** qknorm-rope-store-fuse → B16×512
50.04→48.46 ms; b1-pp-deepgemm-swiglu-port → PP@8k 68.2→65.3 ms. Remaining
B3 headroom is add_norm + sdpa (not the q/k prelude).
**Method note (2026-07-20):** see `docs/library-source-fusion.md` —
prefer header-JIT vendor patches over greenfield megakernels; inventory shows
upstream `jit_kernel/fused_qknorm_rope` already exists (still needs gate +
KV-store + stride proof; do not confuse with STOP'd `sgl_kernel` prefill path).

**B13 — pin merged QKV GEMM to cuBLAS/CUTLASS 2×2 cluster (cell 3).**
Ceiling: ~1–2 ms at B16×512 (profile: N=6144 drop 2×2→2×1 ate most of merge
win; same cluster limit as DeepGEMM body STOP). Trigger: explicit cublasLt /
CUTLASS tile+cluster override that keeps epilogue-free QKV at 2×2. Provenance:
EXPERIENCE 2026-07-20 bf16-gemm-tail.
**CLOSED 2026-07-21 STOP:** premise falsified — merged QKV already at cuBLAS
ceiling; archive `runs/qwen3-4b-b200-merged-qkv-cluster-pin/`.

**B14 — attention output → fp8 quant epilogue (cell 2/3).**
Ceiling: ~0.5–1.2 ms (fp8 PP@8k gap ~3 ms partial). Blocked on cuDNN SDPA
having no programmable epilogue — needs FA/CUTLASS backend that beats cuDNN
on these shapes first (FlashInfer ragged previously ~6× slower). Provenance:
docs/library-source-fusion.md + fusion-scout 2026-07-20.
**CLOSED 2026-07-21 STOP:** no SM100 fp8-out attn beats cuDNN;
archive `runs/qwen3-4b-b200-attn-fp8-out-quant/`.

**B15 — stock SGL JIT fused_qknorm_rope drop-in rescore (cell 3).**
Ceiling: subset of B3 (~0.5–1.0 ms). Must not confuse with STOP'd
`sgl_kernel.fused_qk_norm_rope`. Spec:
`tasks/qwen3-4b-b200-sgl-fused-qknorm-rope-rescore.md`.
**CLOSED 2026-07-21 STOP:** correct-but-slower (+2.8 ms); archive
`runs/qwen3-4b-b200-sgl-fused-qknorm-rope-rescore/`.

**B16 — standalone norm extract + add-norm→GEMM prologue (cell 3).**
Ceiling: ~0.5–0.9 ms. Spec:
`tasks/qwen3-4b-b200-standalone-norm-rope-extract.md`.
**CLOSED 2026-07-21 STOP-PARTIAL:** extraction OK, fusion falsified; archive
`runs/qwen3-4b-b200-standalone-norm-rope-extract/`.

**B17 — down_proj epilogue + residual + next RMSNorm (cell 3).**
Ceiling: ~0.5–1.0 ms (research). Spec:
`tasks/qwen3-4b-b200-down-epilogue-add-norm.md`.
**CLOSED 2026-07-21 STOP:** SM100 TMEM N-tile cannot fold RMS; archive
`runs/qwen3-4b-b200-down-epilogue-add-norm/`.

**B18 — attention→O-proj producer/consumer explore (cell 3).**
Ceiling: optimistic 1–2 ms; confidence low. Spec:
`tasks/qwen3-4b-b200-attn-oproj-fuse-explore.md`.
**CLOSED 2026-07-21 STOP:** store not exposed / no fusable backend; archive
`runs/qwen3-4b-b200-attn-oproj-fuse-explore/`.

**B19 — post-WIN scoreboard + non-GEMM reprofile (measurement).**
Re-anchor tip after qknorm-fuse + B=1 SwiGLU merges. Spec:
`tasks/qwen3-4b-b200-post-win-scoreboard.md`. **CLOSED 2026-07-21 SCOREBOARD:** archive `runs/qwen3-4b-b200-post-win-scoreboard/`.

**B20 — FA4/Cute vs cuDNN SDPA bakeoff (cell 3, tier A/B).**
Ceiling: up to ~3 ms (sdpa slice). Precondition flip vs B14/B18: speed bakeoff
not fp8-out / not oproj producer. Spec:
`tasks/qwen3-4b-b200-fa4-sdpa-bakeoff.md`. **CLOSED 2026-07-21 STOP latency / MERGED-DEFAULT FA4:** archive `runs/qwen3-4b-b200-fa4-sdpa-bakeoff/`.

**B21 — SGL CuteDSL TGV bf16 GEMM probe (cell 3, tier A).**
Ceiling: ~0.5–2 ms if merged-QKV recovers 2cta-class throughput. Distinct from
B13 cuBLAS pin STOP. Spec:
`tasks/qwen3-4b-b200-cutedsl-tgv-gemm-probe.md`. **CLOSED 2026-07-21 STOP:** archive `runs/qwen3-4b-b200-cutedsl-tgv-gemm-probe/`.

**B22 — vendor-deepen SGL fused_add_rmsnorm (cell 3, tier A).**
Ceiling: ~0.3–0.8 ms vs stock SGL JIT (not vs FI). Spec:
`tasks/qwen3-4b-b200-add-norm-vendor-deepen.md`. **CLOSED 2026-07-21 STOP:** archive `runs/qwen3-4b-b200-add-norm-vendor-deepen/`.

**B23 — fp8 tip scoreboard + residual profile (measurement, cell 2/3).**
Re-anchor tip ≥`acb5922` vs same-day SGLang fp8; replace stale
`tip-20260718` fp8 kernel table. Spec:
`tasks/qwen3-4b-b200-fp8-tip-scoreboard.md`. **CLOSED 2026-07-21 SCOREBOARD:**
archive `runs/qwen3-4b-b200-fp8-tip-scoreboard/`. Also surfaced FA4+fp8 gate
FAIL → fixed `db3b22b` (fp8 defaults attn to cuDNN).

**B24 — DeepGEMM fp8 dense GEMM probe (cell 3).**
Spec: `tasks/qwen3-4b-b200-deepgemm-fp8-prefill.md`. **CLOSED 2026-07-21 WIN
MERGED:** B16×512 38.94→33.68 ms (−13.5%); batched-only; default-on under
`ANE_PREFILL_GEMM=fp8` (kill `ANE_FP8_GEMM=rowwise`). Archive
`runs/qwen3-4b-b200-deepgemm-fp8-prefill/`.

**B25 — fp8 non-GEMM / quant tail close (cell 3).**
Spec: `tasks/qwen3-4b-b200-sglang-fp8-tail-port.md`. **CLOSED 2026-07-21 STOP /
SCOREBOARD-CLOSE:** omoe fp8 already ~2% ahead of same-day SGL; archive
`runs/qwen3-4b-b200-sglang-fp8-tail-port/`.

**B26 — rowwise-scale DeepGEMM FP8 precision root-fix (cell 2/3).**
Spec: `tasks/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix.md`.
**CLOSED 2026-07-21 STOP (no ROOT WIN):** premise falsified (UE8M0 ~0.3%);
unified cuBLAS rowwise GATE PASSes but ~9% slower; CUTLASS source kernel
stage-1 97.7%; DeepGEMM FP32-epilogue needs `_C.so` rebuild. Archive
`runs/qwen3-4b-b200-fp8-rowwise-deepgemm-rootfix/`. See
`docs/fp8-precision-rowwise-vs-blockscale.md`.

**B27 — fp8 act-quant fusion into norm / GEMM epilogue (cell 3).**
Spec: `tasks/qwen3-4b-b200-fp8-quant-fuse.md`.
**CLOSED 2026-07-21 MERGED-PARTIAL / default-on:** fresh DeepGEMM-tip profile
found quant class 4.80 ms. Vendored SGL-JIT
`fused_add_rmsnorm_group_quant` folds qkv/gate_up input quant into their norm
producer; B16×512 robust −0.68 ms (~2%), B16×128 −1.6%, B64×128 −2.2%.
Missed strict −0.8 ms WIN bar but all cells improve; independent fp8 gate
stage-4 503/512=98.2% PASS. Kill `ANE_BP_FUSED_NORM_QUANT=0`. Archive
`runs/qwen3-4b-b200-fp8-quant-fuse/`. Reopen only for direct packed-UE8M0
output (~0.11 ms packer ceiling) or a new o_proj quant seam.

**B28 — selective DeepGEMM by role/layer for B=1 FP8 prefill (cell 2).**
Spec: `tasks/qwen3-4b-b200-b1-selective-deepgemm.md`.
**CLOSED 2026-07-21 WIN MERGED-DEFAULT:** role matrix found maximal
gate-green SLA-clearing subset is `down` alone. Independent verify:
gate stage-1 126/128=98.4% PASS; same-session A/B PP 23.669/52.836 ms
clears SGLang 24.71/54.92. Multi-role combos gate-red (diffuse margin).
Default ON (`ANE_B1_FP8_DG_ROLES=down`); kill `=0|off|rowwise`. Archive
`runs/qwen3-4b-b200-b1-selective-deepgemm/`.

**B29 — B=1 `gate_up` second-role DeepGEMM accuracy unlock (cell 2).**
Spec: `tasks/qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock.md`.
**CLOSED 2026-07-22 STOP:** accuracy *is* unlockable (`down,gate_up@18:36`
stage-1 127/128 + full GATE PASS) but latency headroom is absent — clean
interleaved ceiling `gate_up@all` = **+0.000 ms @8k** vs down-only (green masks
−0.10/+0.26 ms). Root cause: `gate_up`-DG *adds* group-128 quant (net 0.881×)
while `down`-DG *fuses* swiglu+quant (0.707×); explore-8 ~2.5 ms headroom was
sequential drift. Kept re-scorable `ANE_B1_FP8_DG_ROLES=role@lo:hi` (default
inert). Default stays `down`-only. Reopen if gate_up input quant folds into
producer fused_add_rmsnorm → **dispatched as B33**. Archive
`runs/qwen3-4b-b200-b1-gate-up-dg-accuracy-unlock/`. Independent verify:
guard/smoke/gate PASS (stage-1 127/128) + CONTROL PASS.

**B32 — B=1 `qknorm+RoPE+KV-store` fuse port (cell 2).**
**CLOSED 2026-07-22 STOP (latency proven):** full fuse **−2.6 ms @8k / −1.2 @4k**
but fp8 stage-1 **124/128** (tip 127/128). Kept `ANE_B1_QK_FUSE` default OFF
on fp8. **bf16 salvage → B32s WIN MERGED 2026-07-23.** fp8 unlock still →
**B34** bit-exact FI RMSNorm. Archive
`runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/`.

**B33 — B=1 norm→group-128 quant fold + `gate_up` DG re-score (cell 2).**
**CLOSED 2026-07-22 STOP:** fold GATE PASS but PP@8k gain ≪0.5 ms (ceiling
−0.36 ms). B29 reopen (a) exhausted. Kept `ANE_B1_FUSED_NORM_QUANT` OFF.
Archive `runs/qwen3-4b-b200-b1-norm-quant-fold-gate-up-dg/`.

**B34 — B=1 QK fuse FlashInfer-bitexact RMSNorm (cell 2).** **ELIGIBLE /
DISPATCHED 2026-07-22.** Unlock B32's **−2.6 ms @8k** on fp8 by matching FI
`norm.cuh` reduction (+ intermediate bf16 round) inside
`fused_qknorm_rope_store.cuh`, then default-ON `ANE_B1_QK_FUSE`. Spec:
`tasks/qwen3-4b-b200-b1-qk-fuse-flashinfer-bitexact.md`. GPU pin 1.

**B4 — decode lm_head selective fp8 port, RTX 5070 (cell 6, ASSISTED).**
Ceiling: ~9–13% gen (1.13x/1.09x measured on stale ceiling-branch tip
`89b2711`, GATE 126/128 there; fell to 125/128 after rebase — re-implement
clean on current main, do not merge the stale tip). Spec ready:
`tasks/qwen35-2b-rtx5070-decode-lmhead-fp8.md`. Resolving B4 (merge or STOP)
closes cell 6. Provenance: spec header + EXPERIENCE 2026-07-17 prefill-fp8.

---

## BLOCKED (≥5% ceiling, named trigger)

**B30 — decode weight-only W8A16/W4 on big roles, B200 (cell 1).**
**CLOSED 2026-07-23 STOP** (was briefly ELIGIBLE under owner frontier reopen).
See ELIGIBLE closed entry + `runs/qwen3-4b-b200-tg-weight-only-probe/`.

**B31 — NVFP4 GEMM ceiling microbench, B200 (cell 2/3 probe).**
Ceiling: **unknown — probe to set it**, do not open a WIN task blind. NVFP4
(E2M1) `gate_up`/`down` at M=8192 & M=1 vs current fp8 block-scale. High gate
risk on prefill (Qwen3-4B already on the 98% stage-1 razor → "极可能 gate 红");
decode GEMV is the more natural fit. Trigger: a microbench that sets a credible
ceiling AND a graph-capturable SM100 NVFP4 path that clears B=1 stage-1.
Provenance: explore-8 `sm100-gemm-frontier` §5.2/§6 + `SYNTHESIS.md` #3
(2026-07-21 explore8-watch).

**B5 — M=1 weight-quant GEMV, B200 decode (cell 1).**
Ceiling: ideal ~1.3x (byte-savings only where roles are truly BW-bound —
measured on the B300 twin cycle; B200 gemm-headroom STOP confirmed installed
reuse does not convert: TinyGEMM stalls under gate, FP8 act-quant slower, int8
unsupported sm_100). Trigger: a Marlin-class W8A16 M=1 GEMV importable on
sm_100 — then re-score the kept variants (`omoe/backends/gemm.py` selftest),
don't rebuild. Provenance: EXPERIENCE 2026-07-12 quant-gemm / 2026-07-14
gemm-headroom.

**B6 — RTX 5070 prefill reuse levers (cell 7).**
Ceiling: top buckets mlp.gate_up ~18–20% + mlp.down ~15% + gdn.conv1d ~12% of
PP wall. Triggers: sgl-kernel importable (needs libnvrtc.so.12) or cuDNN with
cudnnCausalConv1dForward; alternatively owner widens scope to custom kernels.
Provenance: EXPERIENCE 2026-07-17 prefill-residual REJECTED-STOP.

---

## PARKED (sub-bar or closed cell)

**Q35-M2-LLAMACPP-METAL — Qwen3.5-2B Q4_K_M / Apple M2 bounded
frontier (cell 19). PARKED 2026-08-11 — VERIFIED STOP.** The independently
verified exact-Q4 path reached `1.026709x` with 3/6 positive blocks and the
F32 SwiGLU path reached `0.999523x` with 3/6. Both passed the frozen
same-quant correctness and prompt guardrails but missed the registered
`>=1.05x` and `>=5/6` bars. Their composition projects only `1.026220x`, so
the third dispatch was ineligible. Defaults and model bytes remain unchanged;
reopen only under a newly profiled direction with at least 5% recoverable
end-to-end headroom. Evidence:
`campaigns/qwen35-2b-m2-llamacpp-omoe/manager-evidence/frontier-closure.md`.

**QWEN35-POSTCOMBO-ADD-RMSNORM — pending-delta residual-add to zero-centered
RMSNorm on the accepted composition (cell 18). PARKED 2026-08-11 after the
owner-bounded v4 attempt.** V4 proved the public inference-mode storage
contract at B16/B32, including exact pointers/offset/span/layout/bytes, shared
mutation, all 96 weights, and captured `A,A,B,B,C,C`. The sole product process
then loaded the model once and completed B16 32K prefill/snapshot, but exited
abruptly before the first A graph-capture report; it produced zero paired
samples, no B32 row, and no gate. Exact `A@77c88f4e7` and defaults remain
unchanged. This is an incomplete implementation, not a latency/correctness or
mechanism-level rejection. Reopen only with fresh owner authority after the
source-A recipe/strict-contract closure is fixed before dispatch and the
capture exit is root-caused or made durably diagnosable; any new product run
needs a new explicit attempt budget. Sources:
`runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/RESULT.md` and
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-add-rmsnorm-v4/manager-evidence/terminal-capture-stop-20260811.md`.

**B7 — B=64 long-context distinct-decode residual (cell 4).** ~1% (6.15 vs
6.10 SLA). Provenance: 2026-07-16 fair-distinct-v2.

**B8 — RTX 5070 decode fragmented tail (cell 6).** rope cat/mul, sigmoid
gating, GDN in-proj reshape/split/cat — each <5%, repeatedly recorded
diminishing-returns. Provenance: 2026-07-16 campaign-arc lines.

**B9 — B200 B=1 decode launch/fusion tail (cell 1).** qk-norm-rope fusion ~1%
at B=1; launch cuts sub-linear under graph (recipe
`qk-norm-rope-fusion-under-graph` CONDITIONAL). Provenance: 2026-07-15
layer-megakernel STOP.

**B10 — B300 mixed ladder (cell 5).** ~7% vs vLLM 2.44 — above bar but cell
PARKED by A3/owner; becomes ELIGIBLE automatically if cell 5 reopens.
Provenance: 2026-07-12 B300 lines + A3.

---

## SUPERSEDED

**B11 — attn.core prefill task.** `tasks/qwen3-4b-b200-attn-core.md` is marked
SUPERSEDED in-file (profile showed prefill busy was norm/rope-dominated, then
prefill-ttft/long-prefill cycles resolved it). Do not dispatch.

**B12 — "cap attended keys to live length", RTX 5070 decode.** Measured
non-lever at bench depths (live≈max_len); the real mechanism was the
full-buffer traffic, closed by split-K flash-decode. Provenance: 2026-07-16
correction + split-K WIN lines.
