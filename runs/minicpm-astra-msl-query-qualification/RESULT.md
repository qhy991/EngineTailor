---
slug: minicpm-astra-msl-query-qualification
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1100.5023213937347
metric_after: 1102.2455324652296
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_gain
precision: bf16
fp8_baseline_attr: ''
candidate_commit: ee7c257512e999414cb9ad08692310971ea2ccfa
recipe_outcomes: cross-backend-norm-rope-cast-parity=HELD;qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;mlx-shapeless-draft-geometry-partition=NOT_APPLICABLE
direction_id: minicpm-astra-msl-query-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete forty-arm source draw has ratio 1.001584013989 and upper95pct 1.004486708454, missing stable positive gain despite passing quality, state, control and semantic checks.
direction_evidence: RESULT.md,runs/minicpm-astra-msl-query-qualification/faithful.log,runs/minicpm-astra-msl-query-qualification/control.log,runs/minicpm-astra-msl-query-qualification/source-pair.json,runs/minicpm-astra-msl-query-qualification/performance-source-review.json,runs/minicpm-astra-msl-query-qualification/performance-validation.json
direction_reopen_trigger: New measured consumer headroom or materially changed implementation under a separately registered manager task; no redraw of this unchanged failed pair.
summary: Measured STOP; full40 latency 1100.502321 to 1102.245532 ms fails gain admission, with quality/control/32 canonical and1280 actual output reviews complete; DSpark remains default OFF.
---

# Complete worker study: measured STOP

The single faithful registered invocation printed **GATE FAIL** because its
complete performance study failed the positive-gain anchor. Numerical quality,
state edges, corrupt control, semantic reviews and resource/latency guardrails
passed. This is a measured performance STOP, not a numerical failure or timeout.
No source admission, independent confirmation or campaign saturation is claimed.
The failed candidate stays on this task branch for archival; DSpark remains OFF
by default.

The comparison is immutable **df22 ON → ee7c ON**. Equal-category geometric
request latency was **1100.5023213937347 → 1102.2455324652296 ms**: ratio
**1.0015840139885275**, or **0.1584014% slower** (1.7432111 ms). The one-sided
95% Student-t upper bound on ten quartet log ratios, df=9, is
**1.0044867084535496**. Both required `<1` conditions fail. Five quartets favor
each source. No trimming, optional stopping, redraw, shortened answers or
acceptance-set reduction occurred.

## Source, environment and deadline

- Base: `df22b0b8cf10bd820643a0b5325a33b53b99b32b`.
- Candidate: `ee7c257512e999414cb9ad08692310971ea2ccfa`.
- Exact restoration from `025aa56a345c4211582236448d848a57a711f55a` of only
  `enginetailor/models/minicpm/dspark.py`, SHA256
  `b5117f95d5eb138550be0d358e79ec59e07b2e8e995d742aa6f612136a8bfd42`.
  No tuning, other runtime change or later source commit. The preserved
  `_make_query_norm_rope` VERDICT docstring names the query-only trial, native
  unsupported-input fallback and default-OFF scope.
- Apple M4/16 GiB, macOS **27.0.1**, Python 3.14.3; pinned
  `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`, MLX 0.31.2,
  MLX-LM 0.31.3, torch 2.12.1 and transformers 5.4.0. No installs, package
  edits, OS changes, downloads, weight changes or frozen-answer changes.
- Target revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, official BF16
  drafter revision `114a20fdbf53220712c7fbdd7dccddbf1dedebb4`.
  Batch1/context4096/max256, native template, greedy non-thinking, normal EOS,
  fresh KV, all16 bilingual requests and four equal-weight categories retained.
- Dispatch start **2026-10-08T05:29:19Z**, shell marker `05:29:21Z`, immutable
  deadline **2026-10-08T07:59:19Z**, handoff reserve from `07:49:19Z`.
  Faithful gate ran `05:36:03Z–06:14:28Z`; the complete draw took 2172.0567 s.
  Corrupt control ran `06:15:08Z–06:17:23Z`. The larger campaign ceiling was
  never substituted for the worker deadline.
- Contract v2 has no legacy warnings or unknown parameters. TASK explicitly
  pins the replacement OS27.0.1 calibration; the historical intake's OS27.0
  label did not authorize an environment change.

[Preflight](runs/minicpm-astra-msl-query-qualification/preflight.json),
[dispatch authority](runs/minicpm-astra-msl-query-qualification/dispatch-state-observed.json)
and [final integrity](runs/minicpm-astra-msl-query-qualification/final-integrity.json)
bind these facts. The full draw matches calibration identity, environment, base
runtime, producer hashes and timing scope. Pinned calibration SHA256 remains
`c7ad6a004ff530a1a0f12e1af6ca0d2af78eda2e359101f375d1c8ff997ed1f5`;
it was validated and reused, never rerun.

## Reuse, headroom and hypothesis

Before restoration, I read the archived result, timeout preservation, complete
source diff and campaign preparation audit, and independently rehashed all43
retained artifacts. I consulted `recipes/INDEX.md`, `EXPERIENCE.md`, the three
named recipes, `skills/enginetailor-profiling/SKILL.md`, and Metal KernelWiki's
measurement/layout guidance. Retained upstream MLX Metal sources and primitive
evidence were reused. No redundant kernel search, whole-drafter graph, row-grid,
norm-pad or tap-reuse trial was run. No CUDA vendor probe or Qwen profiler ran.

The retained df22 profile reached B1/L7/H16/D128 query consumers60 times in12
proposals. One illustrative tool-search request had prefill459.038 ms,
verify822.893 ms, draft297.234 ms and total1579.905 ms. These are observed request
phases, not universal shader shares. The native query descriptive serial envelope
is **11.05125 ms**, with **production recoverable lower bound zero**; it is not
additive removable GPU cost.

Archived exact-array primitive medians were native **196083.5→176854 ns** and
compiled **173666.5→161312.5 ns**. The primitive report predates its source
commit and labels HEAD df22; its source SHA matches the restored candidate.
That precommit provenance is preserved. These are exploratory screens, not
model-quality or speedup admission.

Falsifiable hypothesis: the exact32-thread query RMSNorm128/native-order RoPE
fusion, retaining staged BF16 casts and fallback, produces a stable positive
full-request gain under manual ON while preserving all acceptance checks.
The complete study does not support the gain hypothesis. It does not isolate
the cause of the flat E2E result or prove hardware/direction impossibility.

## Quality, state and control

CPU smoke passed [before](runs/minicpm-astra-msl-query-qualification/smoke-before.log)
and [after](runs/minicpm-astra-msl-query-qualification/smoke-after.log) the sole
source edit. The trusted guard passed before collection and at the
[final audit](runs/minicpm-astra-msl-query-qualification/guard-final.log).
Oracle, gate, benchmark and scorer bytes remain untouched.

| Registered path | Overall | English | Chinese | Quality |
|---|---:|---:|---:|---|
| Untapped OFF | 430/433 (99.3072%) | 262/262 | 168/171 (98.2456%) | PASS |
| Tapped T1 | 430/433 (99.3072%) | 262/262 | 168/171 (98.2456%) | PASS |
| Block | 430/433 (99.3072%) | 262/262 | 168/171 (98.2456%) | PASS |

All22 state edges ran: accepted-prefix0/3/7; replacement-EOS at accepted0/3;
all-accepted bonus EOS; budget tails1..9; model-derived EOS slots0/1/3/7;
fresh/reversed/repeated isolation; valid4096 span; overflow rejection.
The separate registered corrupt invocation printed **CONTROL PASS**, with
**0/433 overall, 0/262 English, 0/171 Chinese** on every OFF/T1/block path,
all22 edges retained, and no performance draw.

Complete raw stdout/stderr are in
[faithful.log](runs/minicpm-astra-msl-query-qualification/faithful.log) and
[control.log](runs/minicpm-astra-msl-query-qualification/control.log);
[gate-summary.json](runs/minicpm-astra-msl-query-qualification/gate-summary.json)
retains exact markers, exit codes and numerical counts.

## Full performance evidence

One trusted MAIN `acceptance_runner.py . --timeout-seconds 6600` resolved the
registered `python -m enginetailor.models.minicpm.gate_performance_gain --selection=on`
with its supported runtime-worktree injection. The runner was wrapped once by
MAIN `lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`.
The [exact launcher](runs/minicpm-astra-msl-query-qualification/collect-acceptance.sh)
and log retain all arguments. No separate duplicate benchmark command was run.
The corrupt invocation used the same runner with `--negative-control`.
Semantic collectors owned their lock. No overlapping model job or resident
service was introduced.

Exactly40 fresh arms ran, each with16 full warm and16 full measured requests.
Below are all40 primary arm values in occurrence order within each source,
A=base and B=candidate. Full precision, all individual request latency samples,
complete outputs, counters and telemetry remain in the unabridged log and
[source-pair.json](runs/minicpm-astra-msl-query-qualification/source-pair.json).

| Quartet | Order | A1 ms | A2 ms | B1 ms | B2 ms | B/A |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ABBA | 1070.263590143 | 1099.351037886 | 1089.016783658 | 1103.983169746 | 1.010845871898 |
| 2 | BAAB | 1102.764966603 | 1104.166047839 | 1099.882024836 | 1105.880604656 | 0.999467089350 |
| 3 | ABBA | 1099.820670524 | 1106.093595891 | 1104.736430158 | 1101.017075489 | 0.999929744293 |
| 4 | BAAB | 1100.936294720 | 1096.426861654 | 1105.168540169 | 1106.697854322 | 1.006602170911 |
| 5 | ABBA | 1103.735082104 | 1106.398324360 | 1104.778951251 | 1103.711333784 | 0.999257159752 |
| 6 | BAAB | 1103.264050980 | 1104.372703436 | 1096.085415794 | 1102.783696108 | 0.996023998273 |
| 7 | ABBA | 1100.942256987 | 1096.024209814 | 1103.675091081 | 1099.650130473 | 1.002895173475 |
| 8 | BAAB | 1094.779937280 | 1101.692778506 | 1107.394053351 | 1101.679429218 | 1.005738434989 |
| 9 | ABBA | 1105.274009675 | 1099.776579430 | 1102.049761424 | 1104.693189426 | 1.000769885562 |
| 10 | BAAB | 1105.267916727 | 1109.260784371 | 1100.949074875 | 1101.225657850 | 0.994423009206 |

ABBA ratio1.002730658013; BAAB ratio1.000438681177. Lower one-sided95%
endpoint0.998689707524; upper1.004486708454. There is no effect-size floor;
the unchanged stability rule failed. Every case-median guard passes1.03:

| Case | Median B/A |
|---|---:|
| code-en-fix | 1.001947723448 |
| code-en-test | 1.002333342430 |
| code-zh-fix | 1.001066971860 |
| code-zh-review | 1.007130028718 |
| history-en-correction | 1.000754398647 |
| history-en-plan | 0.998217799291 |
| history-zh-correction | 0.995202386916 |
| history-zh-plan | 0.997806332394 |
| retrieve-en-exception | 1.000277254789 |
| retrieve-en-summary | 1.003637919318 |
| retrieve-zh-exception | 0.999912625766 |
| retrieve-zh-table | 1.003266068639 |
| tool-en-read | 1.001087495436 |
| tool-en-route | 1.001103984649 |
| tool-zh-json | 1.003357260578 |
| tool-zh-search | 1.000661725516 |

Internal TTFT ratio **1.000854803398** and completion-normalized internal TPOT
proxy ratio **1.001896528260** both pass1.03, with all16 cases available.
These are native internal timings, not client-visible or HTTP timings.
Maximum actual MLX allocator lifecycle peaks are **6,631,591,054 bytes base →
6,631,591,062 bytes candidate**, below16 GiB; this is not whole-system memory.
All80 paging snapshots are monotonic: Swapins1097505→1141195 (+43690),
Swapouts2280091→2280091 (+0). Paging remains telemetry, not a veto.
[Report numbers](runs/minicpm-astra-msl-query-qualification/report-numbers.json)
preserve these exact calculations.

## Complete meaning review

Reviewer: **Codex /root, MiniCPM MSL qualification worker**. I read all complete
original answers and all32 fresh candidate answers, plus the complete prompts
for the four changed ON cases. Frozen original SHA256 remains
`118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`.
No historical review booleans were copied.

OFF16/16 identical; ON12 identical and4 equivalent/non-regressing. Both
canonical `--check-review` invocations printed **SEMANTIC REVIEW ACCEPTED**.
Complete pairs and named per-case reasoning are in
[OFF pairs](runs/minicpm-astra-msl-query-qualification/semantic-off/pairs.md),
[OFF review](runs/minicpm-astra-msl-query-qualification/semantic-off/review.json),
[ON pairs](runs/minicpm-astra-msl-query-qualification/semantic/pairs.md), and
[ON review](runs/minicpm-astra-msl-query-qualification/semantic/review.json).

- `code-zh-fix`: “This returns a new sorted list” → “This function returns a new
  sorted list”. The same nonmutating `return sorted(items)` and explanation.
- `code-zh-review`: “反例输入：x = None。” → “反例输入：x = 0。” Both retain the
  original false equivalence assertion. None is not a distinguishing example;
  0 correctly distinguishes `x is None` from `not x`. The example improves;
  no new erroneous claim or loss of a valid original claim occurs.
- `retrieve-zh-exception`: “无法进行文档分区的重建” → “无法进行任何重建操作，直到该异常解除”.
  Mira, restoration/checksum conditions and the log's rebuild prohibition remain.
- `retrieve-zh-table`: `["B", "C"]` →
  `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`. Correct requested descriptions
  and owners are added to the same unfinished tasks, excluding completed A/D
  and retaining valid JSON. This repairs the original omission.

Every **1280 actual occurrence** (640 warm +640 measured) maps by case and exact
complete token/raw-text/finish identity to these read answers. The ledger has32
source-bound payload decisions and1280 ordered quartet/position/occurrence/source
mappings:960 occurrences identical to original,320 non-regressing. No unseen
payload was automatically approved. Trusted `check_header`, `decisions`,
`worker_review` and full `bench.decide` recomputation validated the saved draw.
Exactly one [performance-source-review.json](runs/minicpm-astra-msl-query-qualification/performance-source-review.json)
is beside the raw draw. [Validation](runs/minicpm-astra-msl-query-qualification/performance-validation.json)
and [the mapping helper](runs/minicpm-astra-msl-query-qualification/finalize-performance-review.py)
retain complete binding details.

Raw pair SHA256: `799db93625019e908916504161635c0e534bfb1b0a8cee5e8556d4dccd3385f1`.
Occurrence review SHA256: `a7acd2bbb712b9d239b3d5ce1c5daf59bd464e45d56b5640d553aaf783a96712`.

## Recipes and disposition

- **cross-backend-norm-rope-cast-parity — HELD:** retained model-specific staged
  casts/native order; archived exact-array screen and fresh full quality pass.
  This does not claim universal bit parity.
- **qk-norm-rope-fusion-under-graph — NOT_APPLICABLE:** its SGL joint-QK/CUDA
  graph preconditions do not describe this query-only native Metal drafter.
  Its warning against primitive-to-E2E inference informed the full study;
  no graph transfer or isolated GPU-busy reduction is claimed.
- **mlx-shapeless-draft-geometry-partition — NOT_APPLICABLE:** no whole-drafter
  compilation or shape/state partition change; the rejected composition was
  consulted and not retried.

The flat E2E result reinforces an existing measurement boundary but does not
isolate a new transferable mechanism, so no new recipe is invented. Reopening
requires materially changed source or new measured consumer headroom under a
separate registered task, never a favorable redraw of this pair.

No independent40 is claimed or self-launched. Separate same-pair independent
qualification remains the supervisor's authority before integration; this failed
worker draw is already ineligible. No strategic fallback or default-ON promotion
is requested. Only authorized source was committed; RESULT.md and every task
runs artifact remain untracked/ignored for orchestrator archival.

TASK-DONE minicpm-astra-msl-query-qualification
