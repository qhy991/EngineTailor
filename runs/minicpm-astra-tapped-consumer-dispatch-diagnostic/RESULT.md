---
slug: minicpm-astra-tapped-consumer-dispatch-diagnostic
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in unchanged runtime; native observer has measurable latency bias
metric_name: complete_tapped_verification_consumer_latency_ms
metric_before: 8844.650659996396
metric_after: 9002.043297635013
metric_direction: lower
metric_level: L1
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD
direction_id: minicpm-astra-renewal-tapped-consumer-dispatch-diagnostic
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete unchanged-source native-dispatch census succeeds but observer ratio 1.017795 has lower95 1.011488 above one, so observer timing is biased and provides no production headroom.
direction_evidence: RESULT.md,runs/minicpm-astra-tapped-consumer-dispatch-diagnostic/consumer-screen.json,runs/minicpm-astra-tapped-consumer-dispatch-diagnostic/completion-analysis.json
direction_reopen_trigger: A separately registered lower-overhead native instrument passes the full-consumer perturbation rule and measures the specific physical copy or execution interval on the production schedule.
summary: Completed read-only diagnostic with green quality/control/32 meaning reviews and all20 full-census arms; native observer bias prevents production attribution, source remains unchanged.
---

# Outcome and immutable scope

Completed diagnostic STOP, archive only. HEAD and dispatch base both remain
`df22b0b8cf10bd820643a0b5325a33b53b99b32b`; tracked diff is empty. Candidate source
SHA-256 remains `d484caa5ddabd95a267d655eecdb6654435b4b12d80c7f6688feb4d4faf93ee2`.
No source/test/recipe change or bookkeeping commit was made: this measurement
contract explicitly prohibits commits. All helpers and measurements remain
uncommitted under `runs/minicpm-astra-tapped-consumer-dispatch-diagnostic/`.
All evidence paths below are relative to that directory unless stated otherwise.

The dispatch authority fixes 10:35:43–11:20:43Z on 2026-10-08. Collection finished
at **10:59:32.844335Z**, before the 11:10:43Z collection cutoff and ten-minute
report/handoff reserve. The stale TASK rationale heading “NOT DISPATCHED” and
later campaign ceiling do not override the compiled task or dispatch deadline.
There are no legacy-contract warnings or unknown benchmark parameters.

Environment: Apple M4, 16 GiB, macOS 27.0.1 (26A434), immutable portable venv,
MLX 0.31.2 / MLX-LM 0.31.3. The pinned MiniCPM5 BF16 checkpoint and official BF16
DSpark weights are unchanged. No installation, download, native build, CUDA
probe, precision change, source40 draw or repeated calibration occurred. Every
model job held the specified Metal lock once; semantic collectors owned their
lock and the benchmark used the exact registered outer lock command.

# Quality and complete answers

Trusted main `acceptance_runner.py` executed the exact registered
`gate_performance_final` authority against this worktree, then its separately
registered corrupt control. Raw stdout/stderr and process/telemetry records are
in `gate.log`, `control.log` and their status files; extracted complete payloads
are `gate.json` and `control.json`.

| Registered path | Overall | English | Chinese |
|---|---:|---:|---:|
| Untapped OFF | 430/433 (99.3072%) | 262/262 (100%) | 168/171 (98.2456%) |
| Tapped T1 | 430/433 (99.3072%) | 262/262 (100%) | 168/171 (98.2456%) |
| Tapped block | 430/433 (99.3072%) | 262/262 (100%) | 168/171 (98.2456%) |

All **22** registered DSpark state/acceptance/EOS edges were retained. The
corrupt control was convicted (zero teacher-forced matches on the three paths)
and printed `CONTROL PASS`; unchanged-source quality printed `GATE PASS`.
This is retained-source quality, not a speedup or candidate admission.

Fresh canonical OFF/ON collection used trusted `gate_semantic_performance.py`
against the same immutable original corpus. I read every complete original and
candidate answer: OFF **16 identical**; ON **12 identical + 4 non-regressing
changes**. Named reviewer, individual reasons and complete excerpts are in
`semantic/review.json` and `semantic-off/review.json`; both `--check-review`
commands passed (`semantic-check.log`, `semantic-off-check-retry.log`).

The four ON changes were:

- `code-zh-fix`: “This returns a new sorted list” → “This function returns a new
  sorted list”; identical `sorted(items)` code and nonmutation meaning.
- `code-zh-review`: “反例输入：x = None。” → “反例输入：x = 0。” The original false
  equivalence claim remains; the changed example actually distinguishes the
  expressions and adds no new false claim. It is an improvement in the example,
  not a correction of the existing erroneous equivalence assertion.
- `retrieve-zh-exception`: “无法进行文档分区的重建” → “无法进行任何重建操作，直到该异常解除”.
  Within this document-partition log, both preserve Mira, restored snapshot,
  checksum validation and prohibition on rebuilding until resolution.
- `retrieve-zh-table`: `["B", "C"]` →
  `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; same unfinished tasks, now with the
  requested correct owners; completed A/D remain excluded.

Existing original errors (including dry_run false and missed path corrections)
remain documented rather than relabeled as optimization regressions. No answer
was shortened or original regenerated.

The initial ON collector child lacked inherited safe-path and imported the gate
directory's `profile.py` instead of Python's standard module, causing the
AutoTokenizer import to fail before any answer. CPU diagnosis proved the
installed dependency imports with safe-path. A local `PYTHONSAFEPATH=1` retry
used the unchanged trusted collector. Every failed-attempt byte is preserved
in `semantic/attempt-1-setup-failure/`, the complete retry in `semantic/complete/`,
and byte-identical completed artifacts were copied to the required canonical
`semantic/` directory with an audited `semantic-canonicalization.json` mapping.
No evidence was moved or deleted. An initial OFF review-check command contained
a mistyped baseline SHA; its rejected log is retained beside the successful
exact-SHA check. Neither administrative retry redrew valid model measurements.

# Fixed capture and twenty-arm result

Falsifiable claims and exact observer/warmup/statistical rules were frozen in
`protocol-frozen.json` before collection. `capture.json` and `census-frozen.json`
fix all **142 actual manual-ON verification calls from all 16 real requests**.
Every captured call is width 8. Actual widths 2–7 are absent and were not
manufactured; separate registered gate edge coverage was not shortened.
All captured complete generated token sequences equal the fresh canonical ON
sequences. Input snapshots preserve tokens, offsets, capacities, full KV values,
previous logits/taps and pending-context ownership. External snapshot hashes
were checked again after the cohort.

The exact registered benchmark command was:

```sh
python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python -P runs/minicpm-astra-tapped-consumer-dispatch-diagnostic/screen.py --runtime-worktree . --output runs/minicpm-astra-tapped-consumer-dispatch-diagnostic/consumer-screen.json
```

A is the unchanged complete consumer without the native observer. B is the same
consumer with the archived, hash-validated native Metal observer enabled.
Five fixed quartets **ABBA / BAAB / ABBA / BAAB / ABBA** contain 20 arms. Each
arm performs one full-census warmup and one full-census measured replay. Each
timer directly encloses original `Session.verify_top1`, including input-array
creation, the complete selected graph, native growth/publication, logits/taps,
all42 cache-state pairs, top1 evaluation and list readback. Restore, hashing and
cleanup are outside timing. No timed barriers, arithmetic/layout substitutions,
shape selection, trimming, pooling with history or redraw occurred.

| Complete-census metric | Value |
|---|---:|
| A geometric mean of full 142-call totals | 8844.650660 ms |
| B geometric mean of full 142-call totals | 9002.043298 ms |
| Five-quartet geometric B/A | 1.017795235074 |
| One-sided 95% lower / upper, Student-t df4 | 1.011487747045 / 1.024142055665 |
| Relative observer increase | 1.779524% |
| Perturbation qualification | **FAIL: interval excludes 1** |

The magnitude is within 3%, but the independently recomputed interval excludes
one. Both prospective conditions are required. The observer is biased; its
timings cannot establish unobserved production shares or headroom. The before
and after fields above describe observer perturbation, not a source gain.
All 20 full totals, 2,840 measured calls, 2,840 warmup calls, chronology, full-value
hashes, per-width and per-case summaries are retained in `arm-00`–`arm-19`
JSON/log/status files, `consumer-screen.json` and `completion-analysis.json`.
No full-root, top1 or state-offset mismatch occurred in **488,480 array
comparisons** (86 roots × 142 calls × 40 warmup/measured replays); all were finite.

# Native paths, state, layouts and limits

Every one of the **1,420 observed measured B calls** encodes **295 GEMV + 84
attention GEMM** dispatches. The native pipeline names are BF16 GEMV bm4/bm8
and Steel fused NT/NN BF16 GEMM, with actual arguments and grids preserved in
`native-dispatch-census.json` and all raw B logs. Encoded vector batch strides
are **2049/6145**, matrix batch stride **0**, with row-batch width **8**.
These are native Metal encoder observations, not inferences from Python flags.
The existing observer's source/binary hashes match the reviewed archive; exact
installed MLX extension/dylib/metallib hashes are retained in
`final-source-and-environment.json`.

The real capture records **142 selected step hits, four traces, zero block hits,
16 fresh prefills**, and 672 shape/dtype decoder-block fallbacks during native
prefill. Tapped verification uses its own bounded `LocalSeams.verify` path;
zero step-fallback counts do not prove that untapped/native regimes never fall
back. Two actual growth crossings occur: call68, English exception at offset2044,
and call77, Chinese exception at offset2041, both **2048→2304** capacity. The
first crossing traces the larger capacity; the second reuses it.

The separate line-traced capture has four first-trace and 138 warmed calls.
Median construction/growth/publication envelopes are **22.020708 / 1.835063 ms**;
required evaluation envelopes **67.887812 / 57.729666 ms**; list-readback
envelopes **0.048020 / 0.055542 ms**, respectively. These are altered-observer
host walls, not pure GPU regions, not additive, and not qualified by the native
observer's perturbation test. `capture-regions.json` retains all raw boundaries.

`measurement-scope.md` records the source/import path, owned K+1 padding bounds,
all42-layer roots, pending-context references, restore/reset/growth/publication,
and attribution limits. All replay roots match; ordinary cleanup leaves at most
**8 active bytes / 0 cached bytes**. MLX allocation peaks are **6,518,426,766 bytes**
for actual capture and **5,174,702,270 bytes** for replay; the largest registered
gate/control peak is **8,691,526,926 bytes**, below 16 GiB. These are MLX allocation
peaks, not a claim of independently sampled total OS physical RSS. All 26 stage
before/after paging records have monotonic counters; raw paging/swap data and
the complete audit remain in status files and `paging-audit.json`.

The native observer filters GEMV/GEMM: it does not establish physical pad/copy
traffic, private storage aliases, donation, GPU-busy share, or all other-kernel
dispatch counts. Restored consumer replay excludes the resident drafter used
during actual capture and changes the surrounding cache/memory schedule. Thus
**production recoverable lower bound remains 0; physical share and removable
headroom remain UNKNOWN**. No graph/host/state floor is auto-closed, no packing
candidate is nominated, no default changes and no saturation is claimed.

# Memory, reuse and handoff evidence

Consulted `recipes/INDEX.md`, `EXPERIENCE.md`, the declared
`native-fragment-reachability-gates-fuse` recipe, repository profiling skill,
Metal KernelWiki measurement/layout guidance, and the source-bound profile and
manager review named in TASK. The profile-summary / profile-consumers hashes
match `7ec2404a…961e8a` / `b418c24f…7d28`. Historical 895.763/570.526 ms verify
envelopes remain descriptive, not a measured recoverable share. The archived
86-root capture helper hash matches `0d1b6376…67047`; only its capture/replay
method was reused, without its rejected intervention. The recipe **HELD** as
actual-regime/native-reachability discipline. No new transferable mechanism
warrants a duplicate recipe or source commit.

Source guard PASS (`guard-final.log`), CPU smoke PASS before and after helper
edits (`smoke-*.log`), and archive-intake PASS. `audit_analysis.py` independently
reduced all20 arms, checked the complete census/source bindings, all state
snapshot digests, native records and monotonic paging. External binary objects
and 142 snapshots (4,555,256,366 bytes total) remain outside Git with required
URI/SHA/size/producer/reproduction manifests; all raw measurement logs remain
under runs. The pinned source, oracle, frozen originals and environment are
preserved. The supported worker handoff is recorded in `worker-handoff.log`;
supervisor observation is recorded separately when its poll consumes this report.

TASK-DONE minicpm-astra-tapped-consumer-dispatch-diagnostic
