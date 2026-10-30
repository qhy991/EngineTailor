---
slug: minicpm-decode-int8-widen
candidate_commit: a3f4ea3d48ed58343db85ca57f21d72716b7387d
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: Six-cell agent8192 monetary claims regress; documents4096 meaning remains uncertain.
metric_name: equal_cell_tpot_ms_sum
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: int8_g64
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=DID_NOT_HOLD
direction_id: minicpm-decode-int8-widen
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The fixed K0/Q0 int8_g64 M1 expansion passes the1K/2K FP32 gate but changes8K agent financial values and begins an unfinished correction; full six-cell semantic review fails, so the candidate stops before the registered benchmark.
direction_evidence: RESULT.md,runs/minicpm-decode-int8-widen/ranking.json,runs/minicpm-decode-int8-widen/greedy.json,runs/minicpm-decode-int8-widen/prebench-gate.log,runs/minicpm-decode-int8-widen/longctx-pairs.json,runs/minicpm-decode-int8-widen/longctx-review.json,runs/minicpm-decode-int8-widen/long-diagnostic.json,runs/minicpm-decode-int8-widen/rollback.json,runs/minicpm-decode-int8-widen/semantic/receipt.json,runs/minicpm-decode-int8-widen/semantic-validation.log
direction_reopen_trigger: A separately bounded changed fixed role/layer/offset selection must preserve all six complete frozen-answer meanings, particularly the8K monetary claims, and pass the unchanged gate before spending one complete registered TPOT draw.
summary: STOP at a3f4ea3d; the greedy expansion halts at its first RMS breach and the retained K0/Q0 prefix fails8K answer semantics despite GATE PASS and CONTROL PASS; no benchmark, source admission or speedup claim.
---

# MiniCPM5 decode int8 widening — STOP

**No source admission.** Exact rejected worker source is `a3f4ea3d48ed58343db85ca57f21d72716b7387d`.
The last passing numerical prefix adds Q/K at layer0, but the full six-cell review
finds an8K monetary regression and an uncertain4K document claim. TASK requires
stopping such a candidate before the expensive benchmark. The accepted campaign
implementation remains `c354c14a779ee2a0f767674799a45d7fd284a5bd`.
This is a worker-local correctness rejection; supervisor verification/archive is separate.

## Contract, source and measured preparation

Worker role on task/minicpm-decode-int8-widen. Contract v2 has no legacy warnings.
The exact accepted parent is c354c14a779ee2a0f767674799a45d7fd284a5bd, confirmed by trusted controller status and independently verified pipeline history. No external trusted-judge descriptor is configured; own-permissions submission_preflight returned not_configured. Trusted absolute guard passed before device work and after the final source commit. runs/LATEST.md and prior round handoffs were absent on entry. TASK explicitly authorizes local tracking because GitHub is unreachable by design; controller TRACKING.md was read. No issue/Project/PR call, promotion or publication is required or claimed.

Runtime candidate is a3f4ea3d48ed58343db85ca57f21d72716b7387d, source-only candidate.py commit. Only the new Q/K projections at layer0 use additional int8_g64 copies, at M1 through compiled and native paths. The incumbent36 gate selection,4096 full-step/block bound, pipeline and logical-offset/capacity behavior are preserved. M>1 prefill keeps BF16 and INT8=0 disables all quantized copies. Failed prefix3 (+K12), all native/error samples and exact patches remain under runs/minicpm-decode-int8-widen. The sequence stopped permanently at its first budget breach; no next prefix or timing redraw is authorized.

Measured preparation: immutable absolute Python3.13 venv, MLX0.31.2, MLX-LM0.31.3, NumPy2.4.3, safetensors0.7.0, torch2.12.1, transformers5.4.0. Smoke PASS before device work and after each runtime selection edit. No CUDA probe, package change, stock-site-packages edit or GPU selection. All device work uses both /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock. Each subprocess exits before the next model is loaded.

Calibration r2 supplies TTFT-only A/A: HL -0.0768%, SD0.3196%, two-sided sign-p0.7539,10blocks. TPOT noise is unproven by that calibration. No calibration or --twin was run. Admission remains the full registered bench's own Wilcoxon/HL/no-cell-regression verdict, with no positive effect-size floor and no shortened block/floor set.

Profiling and ranking (ranking.json): public BF16 decoder activations on the same six frozen public trajectories, positions1/32/64/96/127. Thirty real M1 rows per remaining projection (all253 Q/K/V/O/up/down/head projections) were compared with native affine group64 quantized_matmul. Ascending local output relative RMSE determines the predeclared order; this surrogate does not establish final-logit sensitivity. Five alternating isolated compiled M1 timing samples per arm/projection are diagnostics, not production GPU-busy shares. The top remaining isolated role sums are up25.767ms, down24.415ms, output projection17.120ms and query16.495ms; their sum includes repeated per-op synchronization and is not additive recoverable production time. Key sums9.734->10.123ms even worsen locally, so the low-error prefix has no promised gain. No shader/kernel counters or device peak was measured.

Greedy full-gate evidence (greedy.json, sweeps/):

| additions to gate36 |1K RMS|2K RMS|confident agreement|result|
|---|---:|---:|---:|---|
|none, immutable parent|0.0211666767|0.0198446484|1.0|GATE PASS|
|K0|0.0207629799|0.0200374141|1.0|GATE PASS|
|K0,Q0|0.0208959391|0.0196065016|1.0|GATE PASS|
|K0,Q0,K12|0.0216700932|0.0192727102|1.0|GATE FAIL, first budget breach|

Frozen RMS budgets are0.021558138164575476 and0.021161104612505248; agreement floor remains97%. Final two-projection1K margin0.0006621990739279707. Ranking local K12 error0.003651 does not predict cumulative final-logit safety. The greedy probes record a dirty source hash and dispatch-base commit, not a clean candidate identity; the pruned final committed candidate has a fresh prebench gate with exactly the same prefix2 scores (prebench-gate.log).

Falsifiable hypothesis: a fixed additional low-error role/layer subset can reduce M1 weight traffic while keeping the unchanged frozen gate and complete meanings. A short-only design affects just the two compiled short cells; the chosen explicit native-M1 bindings expose the new selected Q/K to long cells too. The original short-only forecast and dated correction are preserved in plan.json and design-amendment.json. This is deliberate new long-offset precision, not a numerically neutral capacity extension. A semantic regression or uncertain case stops the candidate before the expensive bench. One complete BENCH REJECT would end performance admission without a redraw.

The first capture attempt could not create a new ~/.cache directory (EPERM) and loaded no measured candidate; preserved ranking.log. The successful capture used authorized TMPDIR, raw BF16 activation files outside runs with hashes and paths in ranking.json. All run files stay below50MB. Capture physical footprint peaked below8.85GB, MLX peak6.383GB, no swap growth or swap-outs, thermal0, disk>49GB. No 12GiB/4GiB swap-growth/8GiB disk guard fired in ranking. Git commit advanced this task ref successfully despite an EPERM packed-refs.lock housekeeping warning; no permission widening or manual ref edits.


## Complete-answer review: acceptance is blocked

Frozen-original/candidate full outputs: `longctx-pairs.json`, `longctx-pairs.md`;
source/output/corpus bindings and identified agent judgments: `longctx-review.json`.
Reviewer: Codex worker /root. Every complete pair, including all128 outputs and
post-EOS continuation, was read. The frozen originals are regression references,
not factual gold; their existing monetary-unit, expression/JSON and continuation
mistakes were not counted as newly introduced failures.

| cell | verdict | complete-output judgment |
|---|---|---|
|documents1024|equivalent|Same tokens as accepted pipeline parent; inherited omission of the second 独立 preserves isolation/no-import and comparison-plan constraints.|
|documents2048|equivalent|No-auto-enable/source-modification constraints remain; official comparison-plan wording is equivalent to the accepted parent's formal-plan wording.|
|documents4096|uncertain|Replaces fixed catalog hash/revision with a new undefined source-commit-matching-environment rule; baseline-modification prohibition is no longer explicit. Cannot establish complete parity.|
|documents8192|equivalent|Isolation, environment separation, local-only snapshots, prohibited download/conversion/quantization and weight-verification command remain; shared fixed-length cutoff is recorded.|
|agent4096|identical|All128 tokens, including original malformed-JSON/arithmetic expressions and post-EOS noise, are unchanged.|
|agent8192|regression|Changes monetary claims and introduces an unfinished arithmetic self-correction.|

The decisive8K changed excerpt is:

- Original: `"meals": 86.35 + 12.80 + 43.65, "software": 29.90 + 55.10` and
  `"total_cents": 12000 + (86.35 + 12.80 + 43.65) + (29.90 + 55.10)`.
- Candidate: `"meals": 152.55, "software": 84.00` and `"total_cents": 13412.55`,
  followed after EOS by `Wait, let me re-check the arithmetic carefully.` and an
  unfinished row-by-row recalculation.

The original meals/software expressions evaluate to142.80/85.00. Its mixed-unit
and JSON-format errors already existed. The new152.55/84.00/13412.55 claims do
not preserve that answer or constitute a consistent correction. Matching
teacher-forced argmax positions does not override this regression. Q and K were
changed together; no isolated Q-versus-K causal attribution is claimed.

## Final numerical gate, control and BF16 rollback

The committed-source `prebench-gate.log` prints **GATE PASS**, with agreement1.0,
103+89 confident positions and the prefix2 RMS values in the table above.
Worst-position relative RMSE is0.0596815181/0.0424249697 against the frozen
0.1163961032/0.1347066182 limits. `final-control.log` prints **CONTROL PASS**:
public passes frozen anchors; gross corruption,1.03x scaling and2x-public-error
controls are rejected. Both receipts bind exacta3f4ea3d. These are the registered
numerical checks; full policy acceptance additionally requires semantics and timing.

`rollback.json` prints **BF16 ROLLBACK PASS**. With `ENGINETAILOR_MINICPM_INT8=0`,
all768 BF16 vocabulary-row bit hashes over the same six frozen teacher-forced
trajectories equal those from the exact accepted-parent candidate.py Git blob.
Parent and candidate run in sequential processes with unchanged engine/oracle
source. No approximate tolerance or regenerated correctness baseline is used.

## Four-long-cell streamed MLX BF16 diagnostic

`long-diagnostic.json` identifies the reference/source/trajectory and retains
all128 per-position scalar errors for each long cell. Reference is the unchanged
public MLX BF16 engine from this source commit; its decoder retains every prompt
position and projects only the final hidden row to avoid an all-prompt-position
vocabulary tensor. Both paths consume the same frozen public continuation tokens.
Only one model is resident. Public rows are disk-backed outside runs as128 decoded
rows per cell (66,846,720bytes/file), and one vocabulary row is compared at a time.
No long-context FP32 oracle or new admission threshold was created.

| cell | relative-RMSE RMS | worst position | top1 matched /128 |
|---|---:|---:|---:|
|minicpm5-documents-4096|0.017671540|0.046271653|127|
|minicpm5-documents-8192|0.017593129|0.040727822|126|
|minicpm5-agent-4096|0.034836769|0.077710549|128|
|minicpm5-agent-8192|0.035489076|0.219121525|126|

These are BF16-reference diagnostics, not FP32 gate scores or semantic acceptance.
Raw external paths/hashes remain in the receipt. Maximum observed diagnostic
physical footprint was7,405,769,504bytes, with zero swap-outs.

## Fresh16-agent receipt: separate PASS, not long-context admission

The unchanged trusted absolute `EngineTailor/orchestrate/semantic_compare.py`
collected fresh source-bound evidence under `runs/minicpm-decode-int8-widen/semantic/`.
Its original baseline is661ca2b5 public with the campaign's frozen original-output
reference; candidate is exacta3f4ea3d, variant candidate. The reference corpus was
validated and reused, never regenerated or replaced with an accepted candidate.

All16 complete pairs and prompts were read. Fourteen are identical. Two changed
answers were judged equivalent/non-regressing:

- `code-zh-review`: the false equivalence headline already exists in the original.
  The counterexample changes from `x = None` to `x = 0`, improving the example:
  `is None` and `not x` disagree at0. The retained wrong headline is explicitly
  recorded as an original-model error; no new wrong semantic claim is excused.
- `retrieve-zh-exception`: `后可继续` becomes `后即可继续`; Mira, restored snapshot,
  checksum validation and the document-partition rebuild prohibition all remain.

Other existing errors, including dry_run=false, omitted task owners, wrong Chinese
history directory and the English path missing its root, are identical and not
new regressions. Every answer ends at EOS; no new garbling/truncation. The trusted
CPU validator prints **SEMANTIC REVIEW ACCEPTED** (`semantic-validation.log`),
which validates provenance and this agent's structured judgment, not independent
semantic truth. This agent-suite PASS does not replace the failed six-cell review.

The first semantic launch exited before collector/model execution because an
intermediate subprocess dropped inherited Metal-lock descriptors. Its failure is
preserved in `semantic-collection.log`. Direct execution of the same launcher
under both canonical locks succeeded (`semantic-corrected-collection.log`), using
an inherited /dev/fd alias for the collector's lock so it did not reopen/deadlock
on the already-held lock. No lock or source guard was bypassed and no completed
candidate collection or timing verdict was redrawn.

## Benchmark disposition and resources

Registered target: openbmb/MiniCPM5-2B revisionf97400052a43d642bbc6e9975e2397e3ae6a6b52,
Apple M4, longctx-v1-b1-ctx8320-o128, int8_g64. The six TASK cells, not the intake's
older agent-v1 metadata, define this experiment. Metric is lower
`equal_cell_tpot_ms_sum`, repeats1. The exact unchanged command is:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-int8-widen/bench --primary tpot --baseline-ref c354c14a779ee2a0f767674799a45d7fd284a5bd
```

**Not run:** the required pre-bench complete-answer prerequisite failed.
No BENCH ADMIT/REJECT exists. Admission valid blocks0; contaminated blocks0 collected;
MLX comparison blocks0. Registered before/after per-cell TTFT/TPOT medians,
paired Hodges–Lehmann gains and Wilcoxon p-values for both metrics, no-cell-regression
verdicts and candidate/MLX ratios are **not measured**. The required10valid/cap14/
three-MLX-block set was not shortened, and no point estimate is substituted.

The one production-Session answer collection supplies only these **unpaired,
single-request diagnostics**, not benchmark medians or a speedup claim:

| cell | candidate diagnostic TTFT ms | candidate diagnostic TPOT ms |
|---|---:|---:|
|minicpm5-documents-1024|1649.642|50.058627|
|minicpm5-documents-2048|2639.340|48.526317|
|minicpm5-documents-4096|5696.860|54.958469|
|minicpm5-documents-8192|13311.975|58.072954|
|minicpm5-agent-4096|5669.020|53.691748|
|minicpm5-agent-8192|13258.413|57.364747|

Measured logical int8 array payload is486,309,888bytes total versus incumbent
481,296,384bytes; new copies add5,013,504bytes. They shadow915,406,848BF16bytes
in total versus incumbent905,969,664bytes. The inferred new weight-read reduction
is4,423,680bytes per selected M1 invocation; this is tensor accounting, not measured
physical DRAM traffic. All original BF16 weights remain resident for prefill/rollback.
All six full-answer collections stay within the resource guards; detailed physical,
MLX and host observations are retained per cell. All run files are below50MB;
large raw activation/reference tensors remain outside runs in the authorized TMPDIR.

## Recipe disposition, limits and handoff

Consulted recipe `weight-only-w8-scoped-by-m-metal`: **DID_NOT_HOLD for this new
expansion**. It motivated native fused quantized_matmul reuse, preserving BF16
prefill/rollback, charging resident duplicates and pricing each role with the gate.
Full-role rejects were skipped; only genuinely new error-ranked layer subsets were
tried. The final Q/K prefix is numerically admissible on the two FP32-covered cells
but fails8K behavior, so this run establishes no transferable performance win.
The already-admitted gate36 mechanism is not invalidated by this failed expansion.

A draft mechanism with supporting paths is under
`runs/minicpm-widen-r1/recipes/local-projection-ranking-does-not-price-long-context-semantics.md`.
It distinguishes measured local projection errors, cumulative short-gate results,
long free-running behavior, unisolated causal inference and absent independent
acceptance. No reusable runtime recipe/INDEX/EXPERIENCE edit is committed because
those paths are outside this task's source allowlist. Rejected K12 and unused
head/V/O trial machinery were removed from the final source; exact exploratory
diffs remain archived locally in sweeps/. The final candidate has VERDICT docstrings.

Reopen only as a separately bounded, changed fixed role/layer/offset selection
that preserves all six complete frozen-answer meanings, particularly8K financial
claims, and passes the unchanged numerical gate before one full registered timing
draw. Local-error rank, hash provenance, a green short gate or the separate16-case
receipt alone cannot reopen this same rejected candidate. This is not evidence of
scientific saturation or a hardware-level impossibility of all int8 expansions.

The original worker deadline remains2026-10-28T21:06:23Z. Ranking/source/gate work
and pre-bench review finished within the60-minute stage cap; all final checks
finished within the25-minute reserve. The benchmark stage used zero of its95-minute
allowance because the candidate stopped on correctness. No clock extension,
extra trial, acceptance-set reduction or routine manager question occurred.
Ample time remains for at least one supervisor poll; independent verification,
archival and accepted-tip decisions belong to the supervisor/manager.

Worker-owned source is committed. RESULT.md and every runs artifact remain
ignored/untracked and were never added, moved or deleted. The source/recording
handoff is checked with `python -m orchestrate.campaign.worker_handoff --slug minicpm-decode-int8-widen`;
its actual output is saved as `runs/minicpm-decode-int8-widen/handoff.log`.
The required round-progress record cites this final report, the committed candidate
source and the verified accepted parent. No source promotion or publication.

TASK-DONE minicpm-decode-int8-widen
