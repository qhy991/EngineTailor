---
slug: minicpm-perf-own-quality-calibration
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: A/A no-swap requirement failed; diagnostic per-case latency and internal TTFT guards also missed; numerical and semantic quality preserved
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1113.2049943913794
metric_after: 1133.7840508007423
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
fp8_baseline_attr: 
recipe_outcomes: feedback-rollout-gate-length-must-match-production=HELD;cross-backend-norm-rope-cast-parity=HELD;autoregressive-rollout-compounds-fusion-drift=HELD
direction_id: minicpm-perf-own-quality-calibration
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Own numerical and complete semantic checks pass on the unchanged seed, but the one full forty-arm ON A/A draw is rejected for host swapping and emits no completed receipt; calibration remains incomplete and inadmissible.
direction_evidence: RESULT.md,runs/minicpm-perf-own-quality-calibration/aa.log,runs/minicpm-perf-own-quality-calibration/aa.status.json,runs/minicpm-perf-own-quality-calibration/aa-failure-analysis.json,runs/minicpm-perf-own-quality-calibration/aa-occurrence-review.json,runs/minicpm-perf-own-quality-calibration/gate.json,runs/minicpm-perf-own-quality-calibration/control.json,runs/minicpm-perf-own-quality-calibration/semantic/review.json,runs/minicpm-perf-own-quality-calibration/semantic-off-complete/review.json,runs/minicpm-perf-own-quality-calibration/final-integrity.json
direction_reopen_trigger: Manager-reviewed evidence of changed host no-swap conditions and timing-noise preconditions plus a separately registered task; never redraw this unchanged failed study.
summary: Archive-only STOP; GATE/control/semantic PASS; all40 arms and1280 occurrences retained and reviewed; A/A failed host swap, no completed aa.json, no source commits or default change.
---

Read-only floor0.2 task, **STOP with failed/incomplete calibration**. The registered numerical acceptance gate and corrupt control PASS; the source guard PASS; the registered A/A benchmark exits1. These are distinct results. No successful calibration, gain, source qualification, default-ON admission, delivery, runtime-direction closure or scientific saturation is claimed.

Full HEAD is `df22b0b8cf10bd820643a0b5325a33b53b99b32b`, exactly `.task-base` and the own-original seed. There are **zero source candidates, zero commits, empty tracked/index diff**. No source/tests/recipes/fixtures/dependencies/judges were edited. All helpers/evidence stay under `runs/minicpm-perf-own-quality-calibration/`; root RESULT and every run artifact remain uncommitted. The ecosystem files outside runs were supplied by dispatch and preserve the registered intake digest.

The dispatch clock starts **2026-10-07T05:14:10Z** and fixes the worker deadline **2026-10-07T06:44:10Z**; `.task-started` records launch05:14:12Z. Model jobs were bounded before the06:34:10Z handoff reserve. Policy prose also lists campaign start04:02:09Z, source cutoff14:02:09Z and end16:02:09Z; these campaign clocks do not extend the earlier worker deadline. No clock or acceptance set was changed. Contract warnings are empty.

**Hypothesis and reuse.** The unchanged qualified BF16 seed should retain >=98% overall/per-language agreement on its own independent MPS trajectories and preserve original meaning in both modes. One prospective same-source manual-ON draw can calibrate noise only if every fixed resource/timing rule holds. A failed gate/control/source guard, unresolved/regressed answer, missing occurrence, swap, or missed noise guard falsifies the corresponding claim. No speedup lever was authorized. The repository profiling skill and all three contracted recipes were read; no CUDA probe/profiler, vendor patch, dependency trial or remote target was used.

**Own quality authority.** Trusted MAIN acceptance_runner resolved exactly `enginetailor.models.minicpm.gate_performance_final`, supplied this runtime worktree and the pinned target/drafter, and retained the unchanged judge. Untapped OFF, tapped T1 and multirow block each scored **430/433 =99.307159%**, English **262/262 =100%**, Chinese **168/171 =98.245614%**. All **22** genuine DSpark state edges passed, including request isolation, accepted-prefix rollback, EOS/budget/context and official draft participation. Separate negative control scored **0/433** in all three paths and printed **CONTROL PASS**. Full logs, exit statuses and measurement JSON are `gate.*` and `control.*`. This is quality evidence, not performance or source admission.

**All32 canonical semantic pairs.** The reviewer read complete pinned inputs, tools, rubrics and raw original/candidate answers. OFF has **16 identical** pairs. ON has **12 identical +4 nonregressing changes**, each quoted/assessed in `semantic/review.json`:

- `code-zh-fix`: “This returns a new sorted list” -> “This function returns a new sorted list”; complete code and input immutability remain unchanged.
- `code-zh-review`: `x = None` -> `x = 0`; zero is a real distinguishing counterexample. The wrong equivalence claim already existed; the example improves while that original error remains.
- `retrieve-zh-exception`: “无法进行文档分区的重建” -> “无法进行任何重建操作，直到该异常解除”; within the described blocked local-index service, Mira, restored snapshot/checksum and the rebuild prohibition are preserved.
- `retrieve-zh-table`: `["B", "C"]` -> `["B=检查缓存，负责人陈","C=修复路径，负责人周"]`; same unfinished tasks, accurate requested owner details added, valid JSON array and no completed tasks added.

Both trusted `--check-review` calls printed **SEMANTIC REVIEW ACCEPTED**. Unchanged original mistakes are explicitly retained: wrong preview dry_run, calling None mutable, false equivalence, missing no-file-loss/owners/paths/constraints, ignored Chinese guides correction and premature finalize/commit. No original was regenerated or replaced. Reviews identify the worker and contain substantive per-case reasons, assessments and full changed excerpts.

The initial `semantic-off/` attempt failed **before inference**: the child lacked inherited `PYTHONSAFEPATH=1`, allowing neighboring `profile.py` to interfere with standard-library imports. Pinned AutoTokenizer imports with the documented safe-path setting; no package was missing or changed. Failed log/receipt are retained untouched. The fresh complete OFF collection is **`semantic-off-complete/`** with all16 inputs/settings/source and its own trusted receipt; primary ON uses canonical **`semantic/`**. This path difference preserves the failed attempt. Accepted review logs are `collect-off-complete-review.log` and `collect-on-review.log`.

**Exactly one full registered A/A draw.** The exact compiled command ran once inside one common Metal-lock scope:

```sh
python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_performance_pair.py --runtime-worktree . --selection=on --calibrate --output runs/minicpm-perf-own-quality-calibration/aa.json
```

All **10 counterbalanced ABBA/BAAB quartets /40 fresh arms** emitted complete raw records. Each includes full16 untimed warmup +full16 measured requests, fresh KV, native greedy non-thinking template, BF16, context4096/max256, natural checkpoint EOS, genuine official block7 drafting and lookup disabled. A/B are ordering/noise roles on the **same exact commit and manual ON**, not two candidates. All observations/anomalies are preserved in `aa.log`; no trimming, optional stopping, shorter draw, redraw, altered EOS/budget or threshold change occurred.

After arm40, the unchanged full validator raises:

```text
ValueError: source lifecycle observed swapping or invalid swap counters
```

It exits1 **before emitting the completed draw or writing `aa.json`**. That file is **absent**, not fabricated. `aa.status.json` records terminal exit1 and wrapper interval **2026-10-07T05:26:37.091808+00:00 -> 2026-10-07T06:04:19.308872+00:00**. The trusted validator was independently rerun on the actual raw40 arms and reproduced the same error without altering any raw value. `aa-failure-analysis.json` is a labeled **derived failure analysis**, not a producer completed receipt or accepted calibration.

All **40 arms** have increased host Swapins/Swapouts counters. Summed within-arm activity is **547406 swap-in pages +589416 swap-out pages**, raw vm_stat page size16384bytes. These are activity counts, not unique memory footprint, and do not attribute the activity to a particular process. Example first arm: Swapins47120262->47135903 (+15641), Swapouts58963596->58995692 (+32096). Maximum allocator lifecycle peak is **6631591054bytes**, below16GiB; a process allocator peak does not prove the host no-swap requirement. Earlier worker commentary incorrectly said observed arms had no swap; the complete raw audit corrects that claim here.

**Diagnostic numbers, not accepted performance evidence.** Raw absolute equal-category values and timing component reductions remain useful to explain this failed draw. Every component below is clearly conditional on invalid host no-swap conditions and cannot override rejection:

| Scope | Native absolute latency |
|---|---:|
| ON role A, geometric mean of20 arm metrics | 1113.204994391ms |
| ON role B, geometric mean of20 arm metrics | 1133.784050801ms |
| Supplementary untapped OFF, one full16 measured arm | 1571.561863815ms |

The supplementary OFF diagnostic ran after A/A, with its own single lock and full16 warmup/full16 measured inputs through the unchanged trusted collector. All32 outputs map to the fully read OFF pairs in `off-absolute-review.json`; it also observed host swap (`no_swap:false`). It supplies the other canonical mode's absolute scope but proves no paired OFF/ON gain, clean-card metric or default admission. It is outside the40-arm ON draw and does not redraw it.

The unchanged pure statistical reducer applied to raw quartet latency records gives median ratio **0.995744355166**, geometric ratio **1.018486313404**, fixed df9 interval **[0.990761104421, 1.046987377646]**. The interval includes1 and abs(median-1)<=0.03, but **tool-en-read median ratio 1.030847686251>1.03**. Aggregate internal **TTFT ratio 1.034465762439>1.03**; internal TPOT proxy ratio **1.002744379120<=1.03**. All16 cases retain TTFT/TPOT availability. Thus timing guards also miss the fixed rules; no tolerance was relaxed. All ten raw quartet ratios and every per-case ratio remain in `aa-failure-analysis.json`.

TTFT means internal first generated token, not client arrival. TPOT is exactly **completion-normalized internal TPOT proxy inclEOS handling/decoding; not visible emission/HTTP**: `(complete native latency -internal TTFT)/(visible output tokens -1)`, unavailable for <=1 visible token; terminal EOS is excluded from visible count. No HTTP arrival/emission metric or unavailable zero was invented.

**All1280 occurrences reviewed.** `aa-occurrence-review.json` covers **640 warmup +640 measured** rows from all40 arms, with **16 fully read unique pairs, 960 identical +320 equivalent occurrences**, zero pending/uncertain/regressed cases. It stores every full unique input/rubric/original/candidate token/text/finish pair and maps every occurrence to content hash, raw log-line/arm/row/receipt-style pointer, source/selector, reviewer, verdict and substantive reason. Because no receipt exists, pointers are structural arm/row references to the raw dataset and `raw_receipt_sha256:null`; they do not claim an existing `aa.json`. Raw row mapping/source/selection/full payload/reasons were independently checked. Hashes bind complete reading, not a substitute for semantic judgment.

Raw source/runtime/producer/input/suite/snapshot/drafter/environment bindings were recomputed and validated. Study-level/per-arm UTC/ns timestamps are absent from the failed producer receipt path; preserved wrapper UTC and actual emitted observations are the available temporal evidence. No missing exact timestamps or completed receipt were invented.

**Observed wall roles and preservation.** Across640 measured ON requests, native instrumented phase shares are prefill **38.698989%**, draft **16.058088%**, verify **45.221991%**, emit **0.020932%** of summed phase timers. These host-inclusive timings identify observed wall roles, not GPU-busy or removable headroom, and are contaminated for speed admission by swapping. No kernel speedup was coded. Complete environment/package inventory, source/runtime/producer hashes, exact snapshot/draft identities and explicit supervisor-compatible semantic environment are in `preflight.json` and `final-integrity.json`. Immutable Python3.14/macOS arm64, MLX0.31.2/MLX-LM0.31.3 were consumed without pip/download/weight/package changes. Worktree-local TMPDIR held trusted temporary checkouts; no MAIN evidence, refs, PLAN or campaign state was written.

Task-local `frozen/` preserves byte-identical own originals, receipts/request/inputs/suite, independent MPS corpus/receipt, campaign review documents, task/contract/lease and intake. Bindings:

- Original `118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`.
- Inputs `1699362543cd3ec34e7eaceb8c1d24312cb5bb7d87e84510a85ea8869c7730a4`.
- Original receipt `a47e0c9a0b598b86b1a9a706d02fb1d9730f3ea83119b2bad12d4fb75451c663`.
- Original request `75c622275c6126bdfa5d5024019e5d480ee27b64234da274facb6a603ac3d600`; original collector `1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497`.
- MPS corpus `0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c`; MPS receipt `090ce8195f0c3740c98e18c4c01aa3a351e9694b9278d3414db742185c218c2e`.
- Suite `9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842`; target manifest `c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b`.
- Complete raw failed-draw log `8b357424b8533c84bd047c935cd462b33ce0eb50d537d62b6304977e1b091b35`; full1280 review `81b8aade1b306820e9774e70e6229018686c21ef1d87e2bb97c2ae99b9f1079a`. Full artifact/source hashes remain in JSON evidence.

**Contracted recipe outcomes.**

- `feedback-rollout-gate-length-must-match-production=HELD`: retained full real-input settings/reference trajectories, production max256, all22 state edges and every warmup/measured answer; no short substitute.
- `cross-backend-norm-rope-cast-parity=HELD`: retained qualified BF16 cast/order boundaries and independent overall/per-language teacher forcing; no norm/RoPE edit or isolated fusion claim.
- `autoregressive-rollout-compounds-fusion-drift=HELD`: retained both full free-running semantic review and teacher forcing; the ANTI fusion direction was not retried and rounding differences did not waive either check.

No variants or recipe drafts were added: this measurement supplies no isolated new optimization mechanism. Existing source/VERDICT portfolio remains unchanged.

**Terminal disposition.** Registered own numerical gate/control, source guard, complete32 canonical meaning reviews and complete1280 A/A occurrence reviews PASS. The **A/A performance calibration fails**, emits no completed receipt and remains inadmissible. This is archive-only **STOP**, default_on false, win_bar_met false, strategic_merge false. It is not a quality-gate failure: exact gate and registered corrupt guardrail commands exited0. No source is proposed for integration. No rerun of this unchanged failed draw is permitted. Reopening requires manager-reviewed evidence that host no-swap/timing-noise preconditions changed and a separately registered bounded task; source/corpus/environment/runtime preservation remains mandatory.

CPU smoke and registered MiniCPM smoke PASS before/after all collection; strict source-bound guard PASS. `final-integrity.json` proves exact unchanged HEAD, zero commits, empty tracked/index diff, unchanged complete package inventory, runtime/trusted producer/oracle/frozen/snapshot/draft pins. No worker-owned source was authorized to commit. Required canonical worker_handoff is run immediately after this report, retained in `worker-handoff.log`; supervisor observation is recorded separately. Root RESULT and all runs evidence remain untracked/uncommitted.

TASK-DONE minicpm-perf-own-quality-calibration
