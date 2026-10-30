---
slug: minicpm-decode-compose
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_cell_tpot_ms_sum
metric_before: 322.3331614171052
metric_after: 312.0848812317791
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
target_id: minicpm5-2b-m4-bf16-agent-v1
gate_module: enginetailor.models.minicpm.gate_ane
precision: mixed
fp8_baseline_attr:
candidate_commit: c354c14a779ee2a0f767674799a45d7fd284a5bd
successful_source_qualification: true
qualification_sla_met: true
recipe_outcomes: ceiling-estimates-expire-when-the-tip-moves=HELD
direction_id: minicpm-decode-compose
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Read-only exact accepted c354c14a qualification completes10valid paired blocks and3valid stock-floor blocks, BENCH ADMIT, TPOT HL3.248195percent/p0.0009765625, both guards green, final gate/control and fresh6+16 meaning reviews; archive-only with no source admission or scientific saturation claim.
direction_evidence: RESULT.md,runs/minicpm-decode-compose/qualification-evidence.json,runs/minicpm-decode-compose/bench/bench-longctx.json,runs/minicpm-decode-compose/final-gate.log,runs/minicpm-decode-compose/final-control.log,runs/minicpm-decode-compose/longctx-review.json,runs/minicpm-decode-compose/long-diagnostic.json,runs/minicpm-decode-compose/semantic/receipt.json,runs/minicpm-decode-compose/semantic-validation.log
direction_reopen_trigger: Changed source, environment, suite or generation/measurement protocol requires a separately authorized exact-source qualification; physical long-offset attribution requires new bounded evidence and is not authorized by this report.
summary: Unchanged c354c14a completes worker source qualification; fresh TPOT median-sum322.333161->312.084881ms (-3.179406percent), paired HL3.248195percent/p0.0009765625; all13blocks clean, GATE PASS, CONTROL PASS and6+16 meaning reviews pass; independent supervisor verification pending.
---

# Read-only composed-tip qualification

**Worker qualification complete on exact `c354c14a779ee2a0f767674799a45d7fd284a5bd`.** The single fresh registered
draw prints **BENCH ADMIT**. TPOT median sums are **322.333161 -> 312.084881ms**
(3.179406% lower). Final **GATE PASS**, **CONTROL PASS**, all six long-cell
meaning reviews and the fresh16-agent **SEMANTIC REVIEW ACCEPTED** are complete.
`successful_source_qualification:true` describes these worker checks; independent
verification/archive remain the supervisor's authority.

`STOP`/`default_on:false` are the ordinary **measurement/archive_only**
disposition: this worker admits no source or new default. The qualification SLA
is met; no new optimization WIN is claimed. The existing default pipeline and
36-gate policy stayed enabled. No source or report-only commit was made.
No promotion/publication or target-delivery `hardware_qualified` claim.

## Authority, source and environment

Read the compiled contract first, then TASK/AGENTS, PHILOSOPHY/ARCHITECTURE and
CONTRIBUTING; read the OBJECTIVE13:30Z amendment and current trusted terminal
events before acting. Applied profiling, engine-design, measurement-design
(including Metal) and hillclimb skills. Skimmed MiniCPM memory/recipes and reused
accepted source; rejected capacity, local-RoPE, scoped-long-graph and widened-int8
implementations were not redrawn. No prior handoff/LATEST existed in this new
dispatch workspace.

`source-identity.json` and `source-final.json` prove **HEAD == .task-base ==
accepted controller integration tip == c354c14a**, tracked source clean. The
controller's pipeline verify/merge events122/123 and owner replan establish
verified best; HEAD was not assumed to be best. The worker invoked trusted
`submission_preflight` itself: external judge status **not_configured**, so
no external best action was configured. The actual campaign controller state
and independently verified merge receipts supplied the accepted-source interface.
Final trusted source guard: **PASS**.

The v2 contract has no legacy warnings or unknown command/repeat/metric/gate.
Its six-cell longctx workload governs over older agent-v1 intake metadata.
Fixed performance baseline: **661ca2b5b9a0ce344e236ad505e09bf9950f60e6**.
Correctness remains the frozen originals. Neither reference was advanced.
Every current performance number comes from this draw; no old gains are added
and no different candidates' best cells are combined.

Pinned absolute interpreter:
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv/bin/python`.
MiniCPM5 BF16 snapshot **f97400052a43d642bbc6e9975e2397e3ae6a6b52**, Apple M4/16GiB,
macOS27.0.1, MLX0.31.2, mlx-lm0.31.3; provided model directory/TMPDIR/SDKROOT/PATH.
No install/upgrade, stock-site-packages edit, CUDA probe, device selection or
lease override. Initial/prepared/final **SMOKE PASS**; final `smoke-final.log`.
TASK explicitly authorizes local TRACKING and no remote issue/Project/PR/push.
The checkpoint copy is under this run. All source and maintained recipes remain
unchanged; RESULT and every run artifact remain untracked/ignored.

## Fresh performance evidence

Exactly once under both Metal locks, using the pinned absolute interpreter:

```sh
python -m enginetailor.models.minicpm.bench_longctx run --out runs/minicpm-decode-compose/bench --primary tpot --baseline-ref 661ca2b5b9a0ce344e236ad505e09bf9950f60e6
```

B1/freshKV, all six frozen cells,128fixed greedy outputs, EOS ignored, unchanged
warmup and first-token-to-token128 TPOT boundary, unchanged untimed lookahead
drain. **10/10 main blocks and3/3 MLX-floor blocks valid;0contaminated**.
All128-token/session/warmup checks are true. No cap, invalidation or sample rule
changed. `bench/bench-longctx.json` is raw evidence; `timing-summary.json`
recomputes the original judge exactly and preserves per-cell CVs/tests.

| Metric | Paired HL gain | Exact p_faster | Exact p_slower | Cell guard |
|---|---:|---:|---:|---|
| TPOT | 3.248195116% | 0.0009765625 | 1.0 | PASS |
| TTFT | -0.005972946% | 0.615234375 | 0.4228515625 | PASS |

HL gain is `expm1(HL(log(baseline/candidate)))`, distinct from median-sum latency
reduction. Every TPOT cell has p_faster0.0009765625. TTFT has no established gain.
The unchanged guard uses the original1% margin and0.05/6 cell correction.
The equal-cell primary metric and original stock-floor reporting rule remain.
No stock-floor admission threshold is added.

## TPOT medians (ms)
| cell | window-start baseline | accepted tip | stock MLX | tip in floor blocks |
|---|---:|---:|---:|---:|
| minicpm5-documents-1024 | 46.382430 | 45.721083 | 48.870431 | 45.324189 |
| minicpm5-documents-2048 | 47.344152 | 46.965038 | 49.715267 | 46.665699 |
| minicpm5-documents-4096 | 55.966208 | 53.486785 | 50.777920 | 53.407154 |
| minicpm5-documents-8192 | 58.669412 | 56.484058 | 53.773719 | 56.280739 |
| minicpm5-agent-4096 | 55.574804 | 53.120246 | 50.904900 | 53.002222 |
| minicpm5-agent-8192 | 58.396156 | 56.307671 | 53.688755 | 56.003844 |

## TTFT medians (ms)
| cell | window-start baseline | accepted tip | stock MLX | tip in floor blocks |
|---|---:|---:|---:|---:|
| minicpm5-documents-1024 | 1269.815292 | 1267.038208 | 1285.289583 | 1264.423688 |
| minicpm5-documents-2048 | 2668.435167 | 2662.057750 | 2625.505959 | 2658.696625 |
| minicpm5-documents-4096 | 5929.905812 | 5939.024166 | 5836.377855 | 5948.828291 |
| minicpm5-documents-8192 | 14111.228083 | 14090.707437 | 13471.102875 | 14108.016833 |
| minicpm5-agent-4096 | 5980.023875 | 5993.957333 | 5809.307105 | 6001.870438 |
| minicpm5-agent-8192 | 14138.712521 | 14128.764583 | 13503.790896 | 14124.274959 |

## TPOT ratio versus stock MLX
| cell | before: baseline/main ÷ MLX/floor, descriptive | after: tip/main ÷ MLX/floor, descriptive | after: paired tip/MLX floor ratio |
|---|---:|---:|---:|
| minicpm5-documents-1024 | 0.949090 | 0.935557 | 0.927728 |
| minicpm5-documents-2048 | 0.952306 | 0.944680 | 0.938397 |
| minicpm5-documents-4096 | 1.102176 | 1.053347 | 1.051876 |
| minicpm5-documents-8192 | 1.091042 | 1.050403 | 1.045239 |
| minicpm5-agent-4096 | 1.091738 | 1.043519 | 1.037605 |
| minicpm5-agent-8192 | 1.087679 | 1.048780 | 1.044332 |

The before/after median ratios compare different blocks within this session; they are descriptive, not a paired baseline/MLX test. The final column is the registered median of per-block geometric tip/MLX ratios from the separate stock-floor blocks. The stock floor sets no admission threshold.


| Cell | Paired tip/MLX TTFT ratio |
|---|---:|
| minicpm5-documents-1024 | 0.980255 |
| minicpm5-documents-2048 | 1.015283 |
| minicpm5-documents-4096 | 1.023086 |
| minicpm5-documents-8192 | 1.048678 |
| minicpm5-agent-4096 | 1.032592 |
| minicpm5-agent-8192 | 1.045250 |


Noise provenance: **20261027b calibration r2**, archived
`runs/minicpm-ctx-calibration-r2/RESULT.md` section1 and its preserved r0 twin
statistics: TTFT HL-0.0768%,SD0.3196%,sign-p0.7539. **That calibration contains no
TPOT twin statistics; TPOT noise remains unproven by it.** No calibration was
dispatched, no effect-size floor invented. The unchanged registered benchmark
verdict judges this draw.

Evidence altitude: no speedup source or fresh kernel profile in this read-only
task. Registered phase medians give decode48.140865% before and47.344144% after
of `sum(TTFT)+127*sum(TPOT)` across the six requests. This is a descriptive
**host wall-share**, not GPU-busy attribution, recoverable kernel cost or a
separately timed whole-workload statistic. Shader costs, clocks, physical
bandwidth and the cause of the remaining long-cell gap remain unknown.

## Actual default execution and state

`longctx-pairs.json` records the default Engine/Session, outputs, resource
observations and existing counters on every cell. All6prefills use the accepted
final-row head; each session observes127pending outputs and consumes126pending
inputs. Logical offsets/KV publication are asserted throughout. Each request
performs128physical decode forwards for127consumed decode outputs, including one
unused lookahead row. Drain timing is unchanged.

| Cell | Evaluated compiled-step calls | Native decode fallback | Pipeline observed/consumed |
|---|---:|---|---|
| minicpm5-documents-1024 | 127 | growth_or_state:1 |127/126|
| minicpm5-documents-2048 | 127 | growth_or_state:1 |127/126|
| minicpm5-documents-4096 | 0 | offset_bound:128 |127/126|
| minicpm5-documents-8192 | 0 | offset_bound:128 |127/126|
| minicpm5-agent-4096 | 0 | offset_bound:128 |127/126|
| minicpm5-agent-8192 | 0 | offset_bound:128 |127/126|


The36int8_g64 gate copies occupy481296384bytes; tables2097152bytes.
The original4096graph envelope executes the quantized gate path on the short
cells' compiled calls. Long cells execute native BF16 fallback despite int8 ON.
Routing follows inspected source predicates, evaluated step/fallback counters
and explicit qweight inputs; these are not measured shader counts. No ANE,
expanded graph, wider quantization or unused candidate entry was selected.
All existing VERDICT docstrings remain unchanged.

## Quality and complete-answer review

Exact final commands in `final-gate.log` and `final-control.log`:

```sh
python -m enginetailor.models.minicpm.gate_ane --variant=candidate
python -m enginetailor.models.minicpm.gate_ane --variant=candidate --negative-control
```

**GATE PASS / CONTROL PASS**, exactc354c14a. Frozen FP32 coverage is documents1K/2K
only: **192/192 confident positions agree**, overall/en1.0 versus unchanged0.97.
One nonconfident flip per cell is permitted.

| FP32-covered cell | Candidate RMS | Frozen RMS budget | Worst error | Worst budget |
|---|---:|---:|---:|---:|
| documents-1024 |0.021166676718|0.021558138165|0.056196421817|0.116396103225|
| documents-2048 |0.019844648415|0.021161104613|0.041732146453|0.134706618215|

Public passes its frozen anchors; corruption, public-x1.03 and2x-public-error
controls are rejected. No oracle, anchors, suite or originals were changed or
regenerated. Gate logs retain the oracle content identity.

For the four uncovered4K/8K cells, `long-diagnostic.json` streams one vocabulary
row at a time against the unchanged public **BF16** path on frozen trajectories.
All512positions match top1 and all logit differences are0. This diagnostic is
not an FP32 oracle, admission threshold or factual-accuracy claim.

I read every complete original/candidate answer. `longctx-review.json` binds
source, corpus/original hashes and paired output hash; `longctx-pairs.json/md`
retain all actual answers:

| Cell | Verdict | Meaning review |
|---|---|---|
| documents-1024 | equivalent | Drops redundant 独立 while retaining explicit no-import isolation, packaging and comparison constraints; 同一 to 同一台 advances the already truncated ending. |
| documents-2048 | equivalent | Replaces the research citation with the source prompt's formal COMPARISON-PLAN reference. No-auto-enable/no-source-mutation, isolation, environment and read-only doctor constraints survive. The omitted citation is nonessential here; neither incomplete doctor bullet loses a completed required step. |
| documents-4096 | identical | Full summary, claims and existing truncation unchanged. |
| documents-8192 | identical | Full summary, constraints and existing truncation unchanged. |
| agent-4096 | identical | Amounts, included rows, expressions and post-EOS continuation unchanged. |
| agent-8192 | identical | Amounts, included rows, expressions and post-EOS continuation unchanged. |

Changed long excerpts: documents1K “在 Apple Silicon 上独立运行 MLX baseline”
to “在 Apple Silicon 上运行 MLX baseline”; documents2K “uses fixed source versions
from `research/community-optimizations.md`” to “follows the formal comparison
plan in `COMPARISON-PLAN.md`.” Both references were checked in the actual prompt.
Original expense answers already contain non-JSON expressions and continuation
noise; preserving them is not an introduced format/factual regression.

The fresh **16-case agent-suite** receipt is `semantic/receipt.json`. The absolute
trusted controller collected against frozen original-output, public661ca2b5 and
candidatec354. Full pairs are in `semantic/pairs.json/md`; `semantic/review.json`
records reviewer identity and all case judgments: **13identical/3equivalent**,
no pending/uncertain/regressed case. Changed pairs:

- `code-zh-fix`: “This returns a new sorted list” to “This function returns a new
  sorted list”; the entire `return sorted(items)` implementation and immutability
  claim are unchanged.
- `retrieve-zh-exception`: “无法进行文档分区的重建” to “无法进行任何重建操作，直到该异常解除”;
  within the blocked local-index context both retain Mira, snapshot restoration,
  checksum validation and no rebuild before the exception clears.
- `history-en-plan`: “Finalize and commit” to “Update docs if needed”; both retain
  three proposed steps, completeness/offline validation and the absolute
  `/workspace/atlas/docs/cache.md` destination. The unrequested commit is removed;
  no actual edit is claimed. Existing missing proposal restatement is not worsened.

Every other complete tool/JSON/code/retrieval/history answer was read. Original
dry_run:false, wrong falsy-equivalence, omitted task owners and path/correction
mistakes are explicitly assessed as unchanged model errors. No new garbling,
refusal, broken native XML call or damaging truncation was introduced.

Trusted CPU provenance/coverage validation prints **SEMANTIC REVIEW ACCEPTED**
(`semantic-validation.log`). This validates binding and completed structured
review; equivalence remains my recorded judgment, not an independent semantic
oracle. `qualification-evidence.json` binds artifacts; hashes prove provenance
rather than semantic truth.

## Resources, budget and disposition

Benchmark interval **2026-10-28T21:05:46.854426+00:00 to 2026-10-28T22:35:43.492207+00:00**:
**89.944minutes**, below100.
`bench-budget.json` confirms exited_before_budget. Final quality collection:
**2026-10-28T22:35:43.518002+00:00 to 2026-10-28T22:41:24.633299+00:00**, all5stages
exit0. Meaning review/validation completed before22:43:20Z, inside the25-minute
quality/review budget. Report generated **2026-10-28T22:47:11.005749+00:00**. Original worker
deadline **2026-10-28T23:34:13Z** still includes handoff and a supervisor poll.
No clock reset or extension.

Every device stage used `orchestrate.lock_run` with both canonical Metal locks;
the trusted semantic collector reused inherited descriptors to avoid nesting.
Only one model owner was resident at a time. Benchmark swap-outs
11400370 to11400370, swap1128.38 to1120.38MiB, all thermal samples0,
`contended:false`, free disk48.540 to48.497GB. Original12GiB/4GiB-swap/8GiB-disk
guards remained and never stopped a stage. Largest recorded default-collection
physical footprint7540888736bytes (about7.02GiB); this is a recorded guard
observation, not an inferred whole-run physical peak. Both lock files have no
holder after collection (`source-final.json`); no model service remains.

Mandatory recipe `ceiling-estimates-expire-when-the-tip-moves`: **HELD** as
source-bound accounting discipline. Fresh c354performance/selection replace
historical ceilings/gains; no old estimate closes a direction. The run-local
`recipes/*.transfer.md` preserves a mechanism and supporting evidence for owner
curation. No live recipe/index or runtime source changed.

**Search remains incomplete.** Local/block/full-step graph support past the
original4096envelope and physical long-cell attribution remain unresolved.
Rejected extensions were not retried. An enabled flag does not establish
long-cell precision/graph coverage. A3.76-5.19% paired long-cell TPOT gap to stock
remains; this is not a causal explanation, recoverable ceiling, scientific
saturation or public delivery qualification.

Next authorized action: supervisor independently verify exactc354 evidence and
unchanged source, then archive this read-only result. No worker self-dispatch,
source admission, ref mutation, report commit or remote push. Changed source,
environment, corpus or protocol requires a separately bounded qualification.
New attribution belongs to the manager under the original clock.

TASK-DONE minicpm-decode-compose
