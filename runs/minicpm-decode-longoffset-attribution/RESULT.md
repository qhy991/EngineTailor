---
slug: minicpm-decode-longoffset-attribution
candidate_commit: 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
verdict: STOP
gate: n/a
incumbent_gate: PASS
incumbent_control: PASS
execution_inconclusive: true
execution_cleanup_complete: true
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-attention-context-bucket-graph=NOT_APPLICABLE
direction_id: minicpm-decode-longoffset-attribution
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Removable production critical-path cost remains unisolated under available profiling permissions; the distinct public-SDPA GQA query-row screen is slower and changes long tokens, while a controlled old-KV observer alone adds7.679ms at8K. No source candidate was nominated or benchmarked.
direction_evidence: RESULT.md,runs/minicpm-decode-longoffset-attribution/experiment-summary.json,runs/minicpm-decode-longoffset-attribution/attribution-v3-candidate.json,runs/minicpm-decode-longoffset-attribution/attribution-v3-stock.json,runs/minicpm-decode-longoffset-attribution/sdpa-production-v2.json,runs/minicpm-decode-longoffset-attribution/kv-observer-control.json
direction_reopen_trigger: Separately authorized donation-safe production SDPA attribution with usable GPU clocks or an equivalent controlled consumer, followed by a distinct implementation preserving current-tip tokens; no unchanged GQA-layout or window1 graph redraw.
summary: Archive-only STOP on unchanged705aa2a6; clean production growth and observer cost measured, GQA geometry fails nomination, no registered draw or speedup; fresh unchanged-tip gate/control and all6plus16 answer reviews pass.
---

STOP, with source unchanged at dispatch/verified integration
`705aa2a639c2903e4fa2becb5fdd6475c8214ac3`. No performance admission,
source integration or saturation is claimed. The attribution allocation ends
with no trustworthy **removable** single production term. SDPA length is a
supported context-cost hypothesis; retaining old KV is a demonstrated observer
cost. Neither permits calling the barrier sections recoverable time.

No worker-owned source, tests or live variants were added, so there is no source
commit to manufacture. RESULT.md and every runs/** artifact remain untracked or
ignored. Existing runtime VERDICTs, reference/oracles, judges, frozen inputs,
weights, dependencies and precision selections are unchanged. The GQA prototype
exists only as retained diagnostic code under runs/**.

The front-matter `gate: n/a` and `execution_inconclusive: true` describe the
unattempted **new-candidate admission** and unresolved production attribution.
The actual unchanged incumbent gate and control both PASS, recorded separately;
no failed gate is invented. This uses the repository's existing clean unchanged
Humanize STOP handoff exception, without a dummy commit. The overall direction
is PARKED with a reopen condition; the measured GQA screen is locally rejected,
not proof that every attention implementation is impossible.

**Authority and preparation.** Read .task-contract.json first, then TASK.md,
AGENTS.md, CONTRIBUTING.md, philosophy/architecture, the dated OBJECTIVE,
controller PLAN/current audit/prior terminal evidence, recipes/history,
profiling, measurement-design/Metal reference, engine-design, acceptance,
Metal-profile-report and the semantic runbook. Role is bounded WORKER on
`task/minicpm-decode-longoffset-attribution`. Contract v2 has no warnings or
unknown target/metric/repeat/gate fields. No legacy ambiguity required repair.

Trusted `submission_preflight` was run from this worker's permissions and
returned `not_configured`: no external trusted-judge.json or tests/submit.py
best action exists here. The trusted campaign status, integration_head and
independent verify117/merge118 events establish705aa2a6 as best, rather than an
unverified HEAD. Preflight/final trusted guards PASS; the required initial CPU
smoke printed SMOKE PASS. No runtime edit followed. runs/LATEST.md and prior
handoffs were absent initially. Preparation is in `preparation.json`,
`preflight.json`, `host.json` and `preflight-guard.log` under this run directory.
The TASK's launch clarification selects existing controller TRACKING.md and
waives remote issue/Project/PR/push; no out-of-allowlist tracking file was made.

Target remains MiniCPM5-2B official BF16 weights revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4 16GiB, MLX0.31.2/MLX-LM0.31.3,
longctx-v1-b1-ctx8320-o128. The absolute immutable ANE venv interpreter,
snapshot, TMPDIR and SDKROOT are the supplied ones. No CUDA/vendor probe,
GPU reselection, install/download, stock-site-package mutation or judge edit ran.
The original deadline remains **2026-10-29T04:16:31Z**; attribution stopped before
its02:06:31Z cutoff. Unspent change/benchmark allocations do not authorize another
trial. All known stage processes have exited; no model service was started.

**Actual selected path.** Engine owns BF16 weights,36 prepared int8 gate copies,
shared position tables and compiled functions. Session owns fresh native KV,
logical offsets and one pending device-feedback step. Multi-row prefill stays
BF16 with the original4096 RoPE fallback boundary. T1 uses the8448 full-step
execution envelope, native256-row KV growth, a padded-capacity boolean SDPA mask,
packed residual/norm and original head. Short precision requires BOTH offset and
capacity<=4096 and selects gate36. Offsets>=4096 select gate33 omitting0,1,11;
up/down/head and attention projections retain BF16. INT8=0 retains the original
BF16/4096 rollback. No quantization widening or failed subset search ran.

The production controls include the existing Session pipeline, native growth,
state publication, final scalar readback and lookahead drain. Stock uses the
installed generate_step and its generation_stream. One-eval controls retain the
whole forward but intentionally remove pipeline overlap. Their differences are
not GPU-idle measurements.

**Clean production evidence.** `attribution-v3-candidate.json` and
`attribution-v3-stock.json` run one engine in each separate process, sequentially
under both Metal locks. Each offset uses a real frozen document prompt, eight
decode warmups and24 timed consumer calls near1032..1055 or8200..8223. These are
local diagnostic medians, not the six-cell registered metric or stock-floor draw.

| Complete consumer, ms/token | Near1K | Near8K | Growth |
|---|---:|---:|---:|
| Candidate pipelined Session | 44.442167 | 52.842896 | 8.400729 |
| Stock generate_step | 48.735416 | 53.509313 | 4.773896 |

Excess observed growth is3.626833ms. These engines also have different precision
and arithmetic routes; the difference is not automatically a KV-only term.
All clean snapshots have unchanged swap-outs11590034 and thermal0. The two
processes peak at roughly7.24/5.52GiB physical footprint in section observations,
not simultaneous residency. Raw resources are retained with every record.

**Production-order section observer and its limits.** Five samples per offset
follow one diagnostic warmup. The candidate observer follows the actual captured
body in order; stock observes native modules and KV update. Both validate42
attention/rope/KV sections and one head (stock RoPE has84 individual calls), and
all five observed top1s match the corresponding whole-forward controls. Candidate
barriers lose whole-step compiler fusion and keep the states argument alive;
stock barriers split its normal lazy evaluation. Each evaluates every role's
complete outputs. Values below are median sums per role, **wall construction plus
synchronous evaluation/wait**, not sampled device work or GPU-busy shares.

| Instrumented role, ms/step | Candidate1K | Candidate8K | Delta | Stock1K | Stock8K | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Q/K/V projections | 13.520 | 13.629 | +0.109 | 27.730 | 27.253 | -0.477 |
| RoPE | 8.581 | 8.524 | -0.057 | 13.412 | 12.909 | -0.503 |
| KV update | 8.917 | 15.249 | +6.333 | 7.393 | 7.206 | -0.186 |
| SDPA | 8.339 | 15.859 | +7.520 | 8.352 | 14.042 | +5.691 |
| Attention output projection | 12.239 | 12.102 | -0.137 | 11.739 | 11.687 | -0.051 |
| MLP projections and SwiGLU | 37.011 | 38.167 | +1.156 | 57.911 | 57.067 | -0.845 |
| Post-attention residual/norm | 6.412 | 6.521 | +0.109 | 6.094 | 6.296 | +0.202 |
| Input residual/norm | 6.774 | 6.495 | -0.279 | 6.302 | 6.470 | +0.168 |
| Final residual/norm | 0.155 | 0.145 | -0.010 | 0.146 | 0.126 | -0.019 |
| LM head | 5.733 | 5.837 | +0.104 | 5.767 | 5.674 | -0.093 |

Candidate embedding/mask add0.357/0.374ms at1K/8K. Component medians need not
sum exactly to a whole-step median. Whole one-eval controls are46.360834/52.036458ms
candidate and50.355958/55.317270ms stock. Instrumented steps become
108.628458/123.787750ms candidate (2.34x/2.38x) and145.774250/151.037125ms stock
(2.89x/2.73x). This disturbance prevents interpreting those shares as production
headroom. The largest instrumented absolute role is MLP; the largest growing
role is SDPA, followed by the candidate observer's KV update.

Raw per-role construction and evaluation/wait fields are separate in the v3 JSON.
Whole one-eval candidate construction is0.902250/0.465917ms; stock is
1.114855/1.189562ms. Python candidate publication inside the barrier observer is
0.024625/0.026709ms. Stock publication remains inside KV construction and is not
independently resolved. Whole observer construction fields include nested waits
and must not be called host-only work. Device samples, physical bandwidth,
GPU-idle gaps and the remaining host/overlap terms are UNKNOWN.

**A controlled observer mechanism.** `kv-observer-control.json` keeps the same
compiled forward, admitted precision, one eval per step and actual inputs, but
holds old full-capacity KV handles across eval in one arm. ABBA visits use16
steps each and fresh KV. All four token streams per offset match.

| Old handles across eval | Normal ms | Retained ms | Added ms | Extra active bytes | Logical full KV bytes |
|---|---:|---:|---:|---:|---:|
| Near1K | 45.761750 | 46.757136 | 0.995386 | 55,117,588 | 55,050,240 |
| Near8K | 52.573031 | 60.251740 | 7.678709 | 363,025,408 | 363,331,584 |

This intervention supports donation/lifetime interference: approximately one
extra live KV allocation and a6.683323ms larger observer penalty at8K. It does
not directly trace internal donation or memory traffic, establish that all
barrier disturbance has this cause, or identify removable work in the normal
production Session, which does not retain those handles.

**SDPA discrimination and one reuse-first lever.** The scripts reuse installed
public fast SDPA; no custom kernel or backend dependency was added. In
`sdpa-counterfactual.json`, a same-long33 precision diagnostic at both offsets
keeps the8448 execution envelope and does not widen quantization. A tighter
live upper bound yields46.348->46.253ms at1K and52.127->52.658ms at8K; dropping
the mask gives46.187/53.154ms and changes semantics. These ordered one-eval
observations nominate no gain. Native capacity already limits padding to255 rows;
there is no large fixed unused tail as required by the bucket-graph recipe.

`sdpa-production-v2.json` then preserves the actual Session pipeline and
short36/long33 selections, with forward/reverse visits and24 samples each:

| Cell | Cycle | Selected ms | GQA as query rows ms | Ratio | Sampled tokens exact |
|---|---:|---:|---:|---:|---|
| documents1K | 0 | 45.290688 | 45.498125 | 1.004580 | yes |
| documents1K | 1 | 44.841250 | 44.924937 | 1.001866 | yes |
| documents8K | 0 | 52.747501 | 53.094521 | 1.006579 | no |
| documents8K | 1 | 52.760521 | 53.320875 | 1.010621 | no |

Falsifiable lever: reinterpret16 query heads with2 KV heads/Tq1 as2 query heads
with8 query rows, preserving mask and row order but changing public SDPA dispatch
geometry. It is locally slower and changes8 of24 sampled8K tokens in each visit,
first at generated index25 (zero-based), token48 versus376. It fails this task's
tip-token-identity condition before a source candidate is nominated. Complete
meaning/gate results for that prototype are unmeasured; none are fabricated.

A **destructive diagnostic**, keeping actual production scheduling and weights but
limiting SDPA reads to the first1024 keys, lowers8K consumer52.747501->46.273125
and52.760521->46.050209ms. It changes attention/output and is inadmissible. This
supports a context-dependent attention term of roughly6.47–6.71ms under that
intervention; it is not recoverable cost for a correct implementation or an
8K-vs-stock causal decomposition. The distinct legal geometry gave no benefit.
No additional source lever or window1 rejected graph bytes were tried.

**Failed preparation stays visible.** The first string-based observer missed
parentheses in AST output, so its KV bucket included RoPE and its tail included
the head. The corrected observer validates role counts. Initial v1/v2 stock
stages also retained the candidate body closure/weight set while loading stock:
this violated the one-resident-model condition and produced swap-outs. Those
stock timings are INVALID and unused above. Peak observed footprint remained
below12GiB, and swap-use growth stayed below the4GiB runaway stop, but that does
not make them clean timing. v3 fixes the ownership with process exit between
engines; every accepted diagnostic table above names the corrected files.
`attribution-v2-executed.py` preserves the executed pre-correction script; later
edits are separately retained. The first production-layout observer asserted on
multirow prefill before collecting a layout sample; v2 leaves prefill/native
growth unchanged. No registered verdict was redrawn.

The CPU-only Metal doctor starts and lists help successfully. Actual probe
compilation cannot write the Swift module cache and reports an SDK/compiler
mismatch; xctrace aborts in resetAnalysisCoreForPreflight. Thus tool_starts is
true for help, capture_valid/export_parsed/bottleneck_attributed are false.
No permission/install/capability expansion or recapture was attempted. A ps query
was also denied; known launched subprocess completions, not an unavailable global
process census, establish cleanup. `guard.py --help` was initially parsed as an
invalid branch; the correct trusted branch/worktree guard passes before and after.

**Fresh unchanged-tip quality.** `baseline-gate.log` prints GATE PASS on exact705;
`final-control.log` prints CONTROL PASS. Both confident agreement scores are1.0
(103/103 and89/89; floor0.97); RMS0.021166676718/0.019844648415 versus frozen
budgets0.021558138165/0.021161104613. Worst errors0.056196421817/0.041732146453
remain below0.116396103225/0.134706618215. Public anchors and realistic/corrupt
negatives behave correctly. These are unchanged incumbent quality measurements,
not acceptance of the rejected geometry or a new source change.

Fresh `longctx-quality.json` contains all768 production tokens and complete text;
all768 match the independently verified dispatch-tip output. All six original
pairs were read in `longctx-pairs.md`. `longctx-review.json` records3 identical
and3 equivalent verdicts: documents1K removes redundant wording; documents2K
substitutes the supported formal-comparison-plan example while preserving the
no-auto-enable policy and other constraints; agent8K changes only final post-EOS
atonic->ечно. Financial amounts/expressions and selected rows are unchanged.
Existing invalid-JSON/mixed-unit arithmetic, forced post-EOS fragments and
128-token document truncations remain inherited, not factual gold or new regressions.

Fresh trusted `semantic/receipt.json` binds exact705, the frozen campaign public
baselinebc6f948b,16 real agent questions and the original generation protocol.
All full pairs were read:13 identical/3 equivalent. `semantic/review.json` records
full assessments/excerpts for code-zh-fix's extra noun, retrieve-zh-exception's
same scoped rebuild prohibition, and history-en-plan's conditional final docs
update instead of a proposed commit, with the same offline constraint and full
path. Inherited dry_run/falsy-value/path mistakes are unchanged.
`semantic-validation.log` prints SEMANTIC REVIEW ACCEPTED. No source commit
follows collection. This validates binding and review coverage, not an independent
semantic oracle.

Ordinary device stages use lock_run with both existing Metal locks. The trusted
semantic collector already acquires /tmp/enginetailor-metal.lock internally;
its wrapper holds the common ~/.cache lock in the same common-then-/tmp order,
so both locks protect the entire model run without non-reentrant double locking.
The CPU-only lock check confirms separate-open flock is not reentrant. No lock
or trusted collector code was changed. All known model-bearing stages exit0;
the retained failed observer/profiler stages are explicitly distinguished.

**Registered performance remains unrun.** No new source candidate passed the
attribution/token nomination boundary, so the full registered admission command
was not spent, shortened or replaced:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-longoffset-attribution/bench --primary tpot --baseline-ref 705aa2a639c2903e4fa2becb5fdd6475c8214ac3
```

Registered repeat count remains1, minimum10 valid main blocks and3 stock-floor
blocks. Collected main/floor blocks are0/0; registered contaminated blocks0 because
no registered arm ran. Per-cell TTFT/TPOT admission medians, paired HL gains/p-values
for both metrics and candidate/MLX floor ratios are **N/A for every one of the six
cells**. `experiment-summary.json` preserves those explicit nulls. No BENCH ADMIT
or BENCH REJECT, before->after six-cell metric, numerical speedup or TTFT guard
claim is invented from the two-offset diagnostics. The calibration r2 twin is
TTFT-only (HL-0.0768%, SD0.3196%, sign-p0.7539,10 blocks); it supplies no TPOT noise
floor. No new calibration or effect-size minimum was introduced.

**Memory and disposition.** decode-attention-context-bucket-graph is
NOT_APPLICABLE to its large-unused-tail mechanism here; native capacity is already
close to live length and the tight-bound control nominates nothing. The
compile-fusion-of-parity-mandated-seams safeguards held: preserve precision and
avoid repeating rejected wider-graph bytes. The existing
weight-only-w8-scoped-by-m-metal scope is retained, without a new precision trial.
The donation/lifetime result extends the consulted
decode-retirement-overlap-device-feedback lesson only within this intervention;
its proposed transfer is `recipes/decode-retirement-overlap-device-feedback.transfer.md`
under this run directory. No global recipe/index edits exceed the source allowlist.

Measured facts are the clean consumer/section observations, controlled retained-KV
penalty, failed GQA screen and fresh incumbent quality outputs. The inference is
that attention context work warrants better production attribution; physical
bottlenecks, recoverable cost and broader common coverage remain incomplete.
Reopen only with separately authorized donation-safe evidence and distinct
current-token-preserving source. A missing capture is not hardware saturation.
The manager owns independent verification, archival, disposition and final compose;
this worker does not self-dispatch, publish or promote.

TASK-DONE minicpm-decode-longoffset-attribution
