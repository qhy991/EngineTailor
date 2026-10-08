---
slug: minicpm-astra-target-eval-roots
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_gain
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-astra-renewal-target-eval-roots
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: Mandatory first25-minute consumer screen timed out with 11 of20 complete arms and81 warmup records in arm11; the complete statistical decision is unavailable and runtime remains unchanged.
direction_evidence: RESULT.md,runs/minicpm-astra-target-eval-roots/eval-root-screen.json,runs/minicpm-astra-target-eval-roots/final-audit.json,runs/minicpm-astra-target-eval-roots/resource-forecast.json
direction_reopen_trigger: A separately registered task with the helper and retention audit prepared before dispatch and an evidence-backed forecast fitting all20 complete arms and support checks within its prospective screen budget; no continuation or statistical pooling of this partial draw.
summary: Incomplete pre-edit screen STOP at the fixed cutoff; all retained completed calls match full content/state, no source change or performance admission, one empty bookkeeping commit.
---

## Decision, source and clock

STOP under TASK's mandatory first25-minute pre-edit rule. This is an incomplete
preparation/collection result, not a measured rejection, positive gain, or proof
of architectural impossibility. No runtime file was edited and no second
variant was tried. Phase1 remains incomplete; this task does not authorize
packing, default-ON DSpark, integration, or delivery qualification.

Dispatch base is `df22b0b8cf10bd820643a0b5325a33b53b99b32b`. The sole permitted
empty bookkeeping commit is `b8552b7d78e59a32f77fc69f4af5ef406c66c806`. Both
have tree `d71b0071da63053eee098a89e86465a2690148e3`; committed and working
source diffs are empty. No helper, recipe, report or evidence is committed.
The measured source was the exact dispatch base, before this metadata-only
commit. No runtime candidate or live variant is being retained.

The dispatch-pinned deadline remains **2026-10-08T14:24:04Z**. The stricter
derived screen cutoff was **12:49:04Z**, using deadline minus120 minutes as
the clock origin; `.task-started` says12:24:06Z and the campaign dispatch receipt
says12:24:05Z. Neither later timestamp extended the cutoff. Collection received
the deadline signal at12:49:04Z and cleanup finished12:49:04.453799Z. No new
invocation or measurement was started after cutoff. Final reporting and
supervisor polling retain more than an hour before the worker deadline.

The compiled contract has no legacy warnings. Its machine authority and the
actual running dispatch take precedence over TASK's retained prospective-draft
heading. Only the allowed pre-edit STOP exception is used.

## Memory, evidence and hypothesis

Read PHILOSOPHY, ARCHITECTURE, recipes/INDEX.md, relevant MiniCPM EXPERIENCE
entries, `native-fragment-reachability-gates-fuse`, the manager's
`preparation/after-ffn-options/REVIEW.md`, the repository profiling skill and
Metal KernelWiki workflow/execution guidance. The registered recipe is HELD:
prove the selected consumer and its complete cost before claiming gain. Its
CUDA counts or effect sizes were not transferred. Prior graph, MSL, row-grid,
norm-padding, tap-reuse, whole-draft, Markov and packed-M7 outcomes remain intact.
No new transferable mechanism was established, so no recipe was drafted.

The nominated host cost is construction of native `KVCache.state` prefix views
after complete tapped target verification. On the fixed historical census,
141 of142 width8 calls reach that getter branch: 11,844 source-level views.
Call76 is exact capacity; calls68 and77 grow2048→2304. These are source and
consumer facts, not GPU dispatch counts, physical copies or measured savings.
Physical busy share and removable production wall share remain UNKNOWN;
recoverable lower bound is zero. No biased historical observer timing was used
as a new A/B sample. The target is Apple M4, so no CUDA vendor probe was run.

Falsifiable claim: using the already-published full `(c.keys,c.values)` roots
on non-prefill tapped `Session.verify_top1` reduces the complete consumer's
latency while preserving every output and state publication, with R<1 and
one-sided95 U<1 over the prospectively fixed five quartets and all stratum
guards. The untracked prototype differs only in this conditional root
expression. It retains fresh-prefill state roots, the same single `mx.eval`
position, logits/taps/top1, all84 KV roots and Python-list readback. Reverse
AST comparison recovers the original method. Whole runtime hashes prove OFF
and reference helpers unchanged. No installed package or global evaluator
was patched; `screen.py` carries a diagnostic-only VERDICT.

## Reuse and protocol bindings

All paths below are relative to `runs/minicpm-astra-target-eval-roots/`.

`reuse-audit.json` passes14,175 CPU checks. It verifies the committed archive
retention spec, raw capture and summary, census, external state manifest,
environment provenance and reproduction supplement. All142 external state
files retain exact SHA256, size, canonical URI and86 BF16 tensor headers;
their total is4,555,256,366bytes. `input-content-audit.json` additionally verifies
every full BF16 value via exact FP32 expansion against the captured input
hashes and nonfinite counts, without a GPU observer.

The runtime pins remain:

- engine.py: `3b6d55cca433dc4a03e45c3be6be3b5153e7f57e4a65d379ca169d38e7a17b13`
- candidate.py: `d484caa5ddabd95a267d655eecdb6654435b4b12d80c7f6688feb4d4faf93ee2`
- dspark.py: `7ae5b34d631a8ccef1df757943bca583f3b87d5ba6f691ce4389a9481c82136b`
- frozen OFF original: `118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`
- historical calibration: `c7ad6a004ff530a1a0f12e1af6ca0d2af78eda2e359101f375d1c8ff997ed1f5`

The pinned41-package inventory,53 RECORD files and577 installed runtime source,
binary and shader files pass. Exact native cache/getter and MLX declaration
pins pass. The immutable target snapshot, official draft, suite, frozen corpus,
template, generation/EOS settings and macOS27.0.1/Python bindings pass.
`environment-final.json` confirms library and RECORD bytes still match.
No package installation, upgrade, download, stock-source mutation, original
answer regeneration, calibration redraw or historical observer execution occurred.

`screen-manifest.json` was frozen12:39:32.918282Z before model load, fixtures
and timing. It binds helper/prototype/source/input hashes, all142 original
members in order, support identities, strata, cutoff and reduction. Its
571-second screen forecast field was the available window, not a validated
full-collection estimate. `resource-forecast.json` preserves that preparation
defect explicitly: the first three arms average49.258269seconds, forecasting
985.165373seconds for20 arms before additional setup. The manifest was not
retroactively edited or the clock extended.

One common-lock job used one actual DSparkEngine with its target, official
network and all62 loaded BF16 draft tensors resident throughout. Each call
restored one independently owned full cache state, all42 offsets/steps,
Session.offset and logits/taps; restoration/materialization was outside timing.
All86 full output hashes, returned tokens, prefix preservation, offsets,
capacity/step, nonfinite counts and owned host copies were checked outside
the complete method-call timer. Raw warmups receive the same checks.

The sole job was:

```sh
source runs/minicpm-astra-target-eval-roots/env.sh
python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py \
  --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- \
  python -P /Users/haiyan-mini/Agent4Kernel/enginetailor-minicpm-astra-target-eval-roots/runs/minicpm-astra-target-eval-roots/screen.py
```

The recorded lock supervisor99350 and model child99354 have exited; the common
lock is available. The first helper-writing shell command was rejected by an
automated static-target hook before execution. An explicit file patch then
created the ordinary task-local helper; no protected hook was invoked.

## Partial screen and correctness boundary

All12 support fixtures pass full paired content/state comparison:
widths1–7, call76 exact capacity, calls68/77 growth, fresh prefill, and the
trusted repeated-real-prompt4087 fixture reaching4096 then rejecting overflow.
They are support fixtures, not fabricated observed requests or model gates.

The required chronological sequence remains ABBA/BAAB/ABBA/BAAB/ABBA, each arm
with one complete142-call warmup immediately before its complete142-call
measured sweep. These are the retained arm sums in milliseconds:

| Arm | Role | Warmup records | Measured records | Measured full-census sum ms |
|---|---|---:|---:|---:|
| 0 | A | 142 | 142 | 9295.052704 |
| 1 | B | 142 | 142 | 9723.800620 |
| 2 | B | 142 | 142 | 9124.611209 |
| 3 | A | 142 | 142 | 9150.299088 |
| 4 | B | 142 | 142 | 9165.124669 |
| 5 | A | 142 | 142 | 9165.428461 |
| 6 | A | 142 | 142 | 9165.732747 |
| 7 | B | 142 | 142 | 9174.102419 |
| 8 | A | 142 | 142 | 9163.349626 |
| 9 | B | 142 | 142 | 9116.822424 |
| 10 | B | 142 | 142 | 9191.265747 |
| 11 | A | 81 | 0 | unavailable |

`arm-00.json` through `arm-11.json`, `screen.log` and `eval-root-screen.json`
retain the ordered partial draw and timeout. There are1,643 complete checked
warmup calls and1,562 measured calls, totaling3,205 calls and275,630 full-array
hash comparisons. All retained completed rows agree with the frozen source
outputs; completed measured sweeps have zero retraces and no new fallback.
Initial required width/capacity compilation remains recorded in the counters.
No negative arm, sample or case was trimmed or redrawn.

The signal interrupted arm11 warmup index81 during post-call hashing. That
invocation did not finish its checks and has no retained completed row or
timing; the exact traceback is retained. Do not treat it as a passing sample.
Arms12–19 were never started. Five complete quartets, R/U and all directional
stratum decisions are **unavailable**, not inferred from completed subsets.

Resident target+draft active allocation after load was5,683,162,122bytes; actual
MLX peak was6,627,585,254bytes, below16GiB. Final ordinary cleanup is8 active,
0 cached bytes. Paging counters remain valid and monotonic; their complete
before/after raw telemetry and CPU audit are retained. These are allocation
measurements, not a claim of full OS resident-memory attribution.

## Acceptance, retention and handoff

Registered request-latency before→after: **not collected**. Teacher-forced
OFF/T1/block overall and per-language checks,22 state edges, corrupt control,
32 canonical answer reviews and1,280 actual performance-occurrence reviews
were **not run** after this failed nomination. The full worker40 and separate
independent40 protocols remain unchanged and unfulfilled; no source is eligible.
No screen token/hash agreement substitutes for those authorities. Default
DSpark remains OFF. `regressions: none` describes the unchanged runtime, not
a newly passed semantic or numerical gate.

`ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1` remains enabled. Trusted MAIN
`gate_semantic_performance.py --check-review` exits1 with the expected missing
fresh `semantic/receipt.json` refusal, retained in `semantic-refusal.log`.
No receipt or meaning verdict was fabricated or copied. Gate is honestly n/a.

CPU smoke passes initially, after helper edits and on the final tree. Final
contract integrity and trusted guard pass. `final-audit.json` proves the
partial-record counts/content, source/tree equality, original state retention,
cleanup and paging. `evidence-index.json` binds sealed evidence without altering
raw files; its correction records that the audit's embedded hash of its own
still-open stdout log was premature. Use the sealed index for that log.
Archive-intake passes and all artifacts fit the unchanged128MiB aggregate and
50MiB per-file limits; no new external-retention schema or omission is used.
RESULT.md and all runs artifacts remain untracked. No new recipe or source
change is committed. Worker handoff is checked after this final report; the
supervisor's independent terminal disposition remains its own authority.

TASK-DONE minicpm-astra-target-eval-roots
