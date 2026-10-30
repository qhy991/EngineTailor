---
slug: minicpm-decode-attention-longkv
candidate_commit: cc8dd1286bb6e08f1dfa088cc9878d8bb3225d97
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_before: 310.7264273344836
metric_after: 310.37784957095033
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-attention-context-bucket-graph=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD;parity-seam-table-memoization=DID_NOT_HOLD
direction_id: minicpm-decode-attention-longkv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The one local single-token RoPE extension preserves all768 parent tokens and passes exact-source quality, but its full10-valid-block TPOT test gives HL gain0.081727percent and p0.2158203125; BENCH REJECT, no stable workload gain and no integration.
direction_evidence: RESULT.md,runs/minicpm-decode-attention-longkv/bench/bench-longctx.json,runs/minicpm-decode-attention-longkv/bench.log,runs/minicpm-decode-attention-longkv/post-bench-gate.log,runs/minicpm-decode-attention-longkv/post-bench-control.log,runs/minicpm-decode-attention-longkv/longctx-review.json,runs/minicpm-decode-attention-longkv/semantic/receipt.json,runs/minicpm-decode-attention-longkv/semantic-validation.log
direction_reopen_trigger: A separately authorized source-bound diagnostic must expose recoverable cost in the uninstrumented long-offset consumer and nominate a distinct candidate; preserve this rejected draw and the4096 numerical envelope with the complete acceptance set.
summary: STOP at cc8dd128 after one complete unchanged draw; TPOT median-sum310.726427->310.377850ms but paired HL0.081727percent/p0.2158203125 fails admission, both cell guards hold and all quality reviews pass; accepted source remains c354c14a.
---

# Rejected local long-offset RoPE trial

**STOP; do not integrate this source.** The complete registered draw printed
**BENCH REJECT reasons=TPOT verdict not admitted**. The sum of six TPOT medians
is **310.726427 → 310.377850 ms**, a descriptive reduction of **0.112182%**.
The prospective paired Hodges–Lehmann gain is **+0.081727%**, exact one-sided
Wilcoxon **p=0.2158203125**. A positive point estimate does not establish stability.
No draw was shortened or repeated. All10 admission blocks and all3 stock-MLX
comparison blocks are uncontaminated. Both registered cell guards pass.

The rejected source is committed at cc8dd1286bb6e08f1dfa088cc9878d8bb3225d97;
only candidate.py changed (+13/-2). Preserve its exact diff for archival, not
integration. The independently accepted source remains
c354c14a779ee2a0f767674799a45d7fd284a5bd. Worker quality/review PASS does not
establish independent supervisor acceptance, source promotion or target delivery.

## Authority and preparation

Read compiled contract first, then TASK, AGENTS, CONTRIBUTING, PHILOSOPHY,
ARCHITECTURE, OBJECTIVE's2026-10-28 13:30Z amendment, trusted readiness and archived
pipeline/capacity conclusions. Role WORKER on task/minicpm-decode-attention-longkv.
No runs/LATEST.md or prior local handoff existed at entry. Applied profiling,
engine-design, measurement-design including Metal, hillclimb, acceptance and
Metal-profile-report including collection/analysis references. Read recipe INDEX,
MiniCPM EXPERIENCE and current controller compile/table warnings directly.

Submission preflight is not_configured: no external evaluator best/preflight
action exists in this package, and none was invented. Trusted controller status
identifies c354c14a as integration head and immutable dispatch parent; its green
independent pipeline receipt binds5bc57e7a, followed by merge c354c14a. See
controller-status.json and trusted-best.json. The absolute trusted oracle guard
ran from worker permissions before device work: PASS. Prior capacity43b0e9af is
a terminal correctness reject and was not replayed/imported. New worker HEAD
was never treated as verified best.

Fixed target: MiniCPM5-2B f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4
16GiB, six frozen longctx cells, B1/fresh KV/128 fixed greedy outputs including
continuation after EOS. Compiled longctx workload controls; intake's older
agent-v1 metadata is not substituted. There are no legacy-contract warnings or
unknown metric/repeat/gate fields. BF16 is unchanged, including incumbent int8
gate projections inside the original compiled envelope. No oracle, gate, bench,
frozen corpus, template, generation setting, dependency or stock site-packages
changed. No CUDA vendor/profiling command or alternative device was used.

Pinned-venv python, model directory, TMPDIR and SDKROOT follow TASK. Corrected
inventory matches45/45 environment-ane.lock pins. The first CPU-only inventory
used Homebrew python3 because the prescribed PATH puts it before the venv;
preserve environment-check.json and its correction. Every device command uses
the correct python; no runtime import failed or package installation occurred.
host.json identifies M4/macOS27.0.1, boot2026-10-25.

Calibration r2 is **TTFT-only**: historical twin HL−0.0768%, SD0.3196%, two-sided
sign-p0.7539 on10blocks (runs/minicpm-ctx-calibration-r2/RESULT.md). It establishes
no TPOT noise budget. No calibration or --twin was dispatched. Only the unchanged
paired Wilcoxon/HL verdict can admit TPOT; no fixed positive effect-size floor
or historical point threshold was substituted.

## Evidence, hypothesis and one source change

diag/collect.py retains production Session/generate_step output collection,
then observes one physical lookahead step per cell at live KV=prompt+129.
Short candidate cells select the4096-bounded compiled step: their Python role
wrappers are opaque, not evidence of zero role cost. Long cells use native BF16
projections/live KV slices, ordered compiled norms and explicit recomputed RoPE.
SDPA reads live4225/8321 rows against4352/8448 allocated rows. Thus the B200
context-bucket recipe's large masked-capacity waste is absent here.

Per-operation barriers change execution: long production medians52.96–56.62ms
become219.17–249.71ms for the instrumented step. These are diagnostic wall
intervals, **not GPU-busy shares or additive recoverable ceilings**.

| cell | parent production TPOT ms | stock TPOT ms | parent/stock RoPE section ms | trial RoPE section ms |
|---|---:|---:|---:|---:|
| documents-4096 |53.523|51.883|25.746 / 16.922|20.694|
| documents-8192 |56.621|54.523|26.800 / 19.251|21.981|
| agent-4096 |52.962|51.773|23.690 / 18.654|19.963|
| agent-8192 |56.064|54.753|22.392 / 15.445|18.405|

RoPE is the largest positive synchronized-role excess versus stock at long
offsets (5.04–8.82ms at this altered boundary). Other long role ranges are MLP
BF16 projections65.45–67.97ms, attention projections47.45–51.79ms,
SDPA13.69–17.55ms, norm15.86–19.77ms, KV update/fetch11.94–16.61ms and head
5.89–6.20ms. SDPA has the largest shared4K→8K increase, but stock grows similarly.
This does not establish an attention-specific residual or a physical kernel
ceiling. Short-cell int8 cost, GPU idle gaps and physical kernel shares remain
unknown. Full data and disturbance: diag/attribution-summary.json and raw JSON.

The one8K capture API returned a7,483,063,152-byte bundle in authorized TMPDIR,
outside runs. Its sole90s gpudebug open/export timed out with empty output.
The producer's capture_valid flag means API return/bundle existence, not validated
trace contents. No parsed performance tree, GPU clock or counters exist. Xcode/
xctrace are unavailable; CLI help proves starts only. The job's process group
was terminated; pgrep found no matching gpudebug/GPUReplayer. A session-list
query hung and was interrupted. No global termination, install, second capture
or replay was used. Preserve manifest/timeout and the interpretation correction
in REPORT-MATERIAL.md; a failed export is not a source performance verdict.

**Falsifiable claim:** extend only the existing ordered single-token RoPE table/
compiled consumer beyond4096, remove position-only recomputation, preserve all
numerical selections and768 parent tokens, and achieve stable registered TPOT
gain. The last clause failed. Synchronized RoPE wall moved3.73–5.05ms; this did
not establish stable workload benefit. Original plan/build-cost range1.34–2.06ms
understated the full baseline maximum2.68ms. Observed build savings0.27–1.01ms
did not reach stock's roughly0.2ms level. Keep the original forecast in
diag/plan.json and distinguish it from the completed observations.

Compared full-step capacity widening (prior numerical reject), context buckets
(little live/capacity waste), and this local consumer. One causal edit separates
rope_capacity9216 from full-step/block capacity4096. It affects T1 only; long
multirow prefill, projection precision, masks, residuals, KV ownership and the
admitted pipeline/pending-capacity rules retain their original paths. Tables are
position/base/dtype-only, never activation or answer caches. Engine-owned tables
grow in1024-row buckets; final logical pair4,718,592bytes versus initial2,097,152,
with the old4096 pair potentially retained by the unchanged whole-step closure.
This is logical storage accounting, separate from RSS/allocator observations.
rope_call carries VERDICT. No new permanent runtime variant was introduced.

## Complete registered benchmark

Exact command, repeats1 (one full draw, not one timing sample):

python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-attention-longkv/bench --primary tpot --baseline-ref c354c14a779ee2a0f767674799a45d7fd284a5bd

Both common Metal locks are held through lock_run; one fresh model process per
visit. Bench source is clean cc8dd128, baseline c354c14a. Elapsed5341.501s
(89.025min); queued16:09:35Z and completed17:40:06Z, within100min including lock
wait. All10/10 admission and3/3 MLX blocks valid, zero contaminated, no resource
stop or contention flag. tokens_ok and all native-Session checks are true; all
six candidate/parent warmup token hashes agree. Raw bench/bench-longctx.json;
derived timing-summary.json.

Parent/candidate medians use10 admission blocks. MLX medians use its separate
3-block cohort. Ratios are the bench's paired floor estimates, not ratios formed
from these mixed-cohort medians.

### TTFT medians, ms

| cell | parent | candidate | MLX | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|
| documents-1024 |1269.402|1266.268|1278.706|0.991140|
| documents-2048 |2661.962|2661.875|2621.476|1.018096|
| documents-4096 |5917.461|5925.194|5824.615|1.018495|
| documents-8192 |14073.772|14072.406|13482.922|1.044740|
| agent-4096 |5991.904|5968.419|5817.299|1.029367|
| agent-8192 |14111.242|14088.504|13527.157|1.042830|

### TPOT medians, ms/token

| cell | parent | candidate | MLX | candidate/MLX paired ratio |
|---|---:|---:|---:|---:|
| documents-1024 |45.457544|45.556746|48.803646|0.932617|
| documents-2048 |46.732384|46.669119|49.600290|0.943552|
| documents-4096 |53.336965|52.979795|50.880317|1.040255|
| documents-8192 |56.131604|56.192690|53.602571|1.046624|
| agent-4096 |52.892805|52.722100|51.016603|1.036186|
| agent-8192 |56.175125|56.257399|53.648834|1.046958|

TPOT: **HL+0.081727%**, **p_faster0.2158203125**, p_slower0.8125,
no_cell_regression=true, admitted=false. TTFT: **HL+0.086573%**,
**p_faster0.3125**, p_slower0.7216796875, no_cell_regression=true.
TTFT median sums44025.743854→43982.665666ms are descriptive, not the paired HL.

The8K document median is slightly slower56.131604→56.192690ms; its paired
cell gain−0.318949%, p_slower0.0419921875 does not meet corrected alpha0.05/6
and1% slowdown guard. A favourable4K agent cell cannot admit the equal-cell
workload. Do not cherry-pick4K, redraw, or infer8K causality from point shifts.
The four long floor ratios remain about3.6–4.7% slower than stock; the residual
is open. The stable-workload prediction failed, not a physical impossibility proof.

## Quality and complete-answer reviews

Smoke before/after source edits and final smoke PASS. Relevant trusted CPU tests:
45 passed. All18 direct RoPE checks (heads2/16; offsets0/4095/4096/4097/8191/
8192/8319/9215/9216) are exact, including fallback. Initial dirty trial and a
fresh clean-commit production collection each preserve768/768 parent tokens.
The initial report's base-commit field is not clean candidate identity;
diag/trial-source-binding.json binds those source bytes. Final committed data:
diag/final-candidate.json.

Read all six complete original/parent/trial answer triples and confirm final
clean tokens/text match the read trial. Four long answers equal frozen originals;
two short answers retain parent wording/cutoffs. No new amounts, commands,
omissions, contradictions or truncation. Existing JSON expressions/EOS noise and
fixed-length incomplete summaries are unchanged. Reviewer Codex worker /root
(agent), PASS: longctx-review.json; full pairs longctx-pairs.json. Frozen originals
SHA73e1153079942be7a6d3d9eec62bd6f2301c7c96bc1787bff50c72d27e36b374
was not regenerated, overwritten or progressively replaced.

Baseline, final-source and fresh post-benchmark registered gate print GATE PASS.
Confident agreement stays1.0 on103+89 positions (floor0.97). RMS unchanged:
1K0.021166676717740182/budget0.021558138164575476;
2K0.019844648415486745/budget0.021161104612505248. Worst errors unchanged
0.056196421816700516 and0.04173214645315714. Fresh post-benchmark control prints
CONTROL PASS: public anchor passes, gross and realistic corruptions fail. See
baseline-gate.log, post-bench-gate.log, post-bench-control.log. These anchors cover
the two short cells; the separate six-cell answer review remains mandatory.

Fresh trusted16-agent collection/review binds cc8dd128, frozen public661ca2b5,
suite/template/settings/checkpoint. Read all complete pairs:13 identical and3
equivalent, all EOS, no new garbling/truncation. Changed answers: code-zh-fix
adds only “function” to the same sorted-copy explanation; retrieve-zh-exception
preserves Mira/restored-snapshot/checksum/no-rebuild meaning; history-en-plan
replaces “Finalize and commit” with “Update docs if needed”, retaining three
future steps, offline validation and /workspace/atlas/docs/cache.md, with no
actual edit or unrequested commit. Full excerpts and reasoning in review.json.
Identical cases preserve original wrong dry_run/None-equivalence/path/owner
omissions; these are not new regressions. Trusted check prints
**SEMANTIC REVIEW ACCEPTED**: semantic-validation.log, semantic/receipt.json.

Initial collector deadlocked before inference by reopening its wrapper's common
lock. Interrupted; exact failed receipt/log retained in semantic-lock-failure.json
and semantic-collection.log. A corrected fresh collection holds both common locks
in lock_run and uses an additional private internal lock. No common lock bypass
or judge edit. Raw new collection remains semantic-complete/; semantic/ contains
byte-for-byte canonical copies for the existing supervisor. semantic-publication.json
records hashes and the preserved failed receipt. No failed run was relabeled as
completed, and no file was moved/deleted. Quality PASS cannot override BENCH REJECT.

## Lessons, remaining scope and delivery

- decode-attention-context-bucket-graph=NOT_APPLICABLE: native live slices leave
  no demonstrated large masked-capacity waste or transferable B200 gain.
- compile-fusion-of-parity-mandated-seams=DID_NOT_HOLD: ordered local reuse is
  correct and section time moves, but this exact complete TPOT draw fails stability.
- parity-seam-table-memoization=DID_NOT_HOLD: position-only reuse preserves quality
  but yields no admitted workload gain under the selected pipeline.

Run-local recipes/local-table-envelope-without-graph-widening.md drafts the
transferable numerical-scope mechanism: a local table bound can grow without
activating quantized/fused selections guarded by a common bound. Its performance
claim remains conditional and this worker result is STOP. Root recipes and all
out-of-scope source are unchanged. Long-offset graph/fallback coverage, physical
attention/GEMV attribution and GPU-idle costs remain incomplete, not saturation.

Observers/bench enforce12GiB memory,4GiB swap growth and8GiB disk floor. Diagnostic
active+cached memory stays below7.22GB; capture RSS4.09GB. Host-monitor snapshots
show thermal0 and unchanged swap-outs; benchmark block checks are the authority.
Bulky capture stays in authorized TMPDIR; retained run files are well below50MB.
No model service remains. Stage-budget.json retains the original18:54:01Z
deadline and bounded accounting. No extra candidate, calibration, acceptance-set
reduction, retry draw or campaign renewal occurred. Reopen only through a new
authorized source-bound diagnostic exposing recoverable uninstrumented cost and
a distinct candidate under the full protocol. Host hiding/overlap is a hypothesis,
not a measured explanation for the missed forecast.

GitHub Project API returned403 rate-limit denial and web fallback was restricted.
No issue/PR/Project checkpoint or remote publication is claimed. Source commit
succeeded despite a packed-refs.lock EPERM housekeeping warning. Only candidate.py
is committed; root RESULT.md and all runs evidence remain uncommitted. The
supervisor owns independent verification, archival and safe cleanup. No source
promotion or CUDA/Qwen progress benchmark is claimed for this M4-only contract.

TASK-DONE minicpm-decode-attention-longkv
