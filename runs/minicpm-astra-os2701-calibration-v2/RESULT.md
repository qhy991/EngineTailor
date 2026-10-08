---
slug: minicpm-astra-os2701-calibration-v2
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1093.9728678029796
metric_after: 1095.7325251846346
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
recipe_outcomes: feedback-rollout-gate-length-must-match-production=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=NOT_APPLICABLE;autoregressive-rollout-compounds-fusion-drift=NOT_APPLICABLE
direction_id: minicpm-astra-os2701-calibration-v2
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete same-source ON A/A calibration passed on macOS27.0.1 with full quality and semantic evidence; archive-only measurement admits no source gain or default-ON change
direction_evidence: RESULT.md,runs/minicpm-astra-os2701-calibration-v2/aa.json,runs/minicpm-astra-os2701-calibration-v2/final-audit.json,runs/minicpm-astra-os2701-calibration-v2/performance-source-review.json
direction_reopen_trigger: A separately authorized material source or environment mismatch requiring a new prospective calibration; never an unchanged favorable redraw
calibration_passed: true
summary: Full40 A/A calibration PASS, numerical and corrupt control PASS, canonical32 and all1280 occurrence reviews complete, unchanged dispatch HEAD, archive-only STOP
---

Completed the bounded read-only calibration at unchanged HEAD
`df22b0b8cf10bd820643a0b5325a33b53b99b32b`. No tracked source, oracle, test,
recipe, dependency, frozen corpus or campaign state was edited; no commit was
made. This task explicitly requires zero source commits. All helpers and
measurements remain untracked under `runs/minicpm-astra-os2701-calibration-v2/`;
this report remains ignored and uncommitted. DSpark remains default OFF.

The compiled v2 contract has no warnings. Before model work, compared its
complete benchmark argv with TASK front matter, including the lock's child
command, and checked full workload, noise policy, win bar, budget and repeats40.
All checks passed (`preflight.json`). Consulted the trusted outcome-blind
contract-defect decision and calibration-transfer audit; did not inspect or
pool the invalid earlier partial draw. The authorized material mismatch is
macOS27.0 to27.0.1, not a new source experiment or a failure redraw.

The fixed worker deadline is **2026-10-08T03:29:06Z**. The only draw ran from
02:01:01.012410Z to02:37:38.597570Z, 2197.58516 seconds. Quality finished at
02:39:58Z, corrupt control at02:42:18Z, canonical ON at02:42:54Z and OFF
at02:43:37Z. Final source/frozen/evidence audit completed at02:45:43Z, leaving
more than the required ten-minute handoff reserve. No clock was extended.

The falsifiable hypothesis was that SAME-source ON/ON measurements under the
new OS satisfy the registered interval-containing-1, median-deviation, per-case,
internal timing and resource criteria. Reused the trusted full40 collector,
existing BF16 MLX runtime and official block7 drafter with `lookup=False`.
The task excludes profiling and optimization: no new top-kernel/wall-share or
recoverable-headroom claim was measured, and no kernel lever was tried.

The exact benchmark command was executed once:

```sh
python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- python -P /Users/haiyan-mini/Agent4Kernel/EngineTailor/enginetailor/models/minicpm/bench_performance_pair.py --runtime-worktree . --selection=on --calibrate --output runs/minicpm-astra-os2701-calibration-v2/aa.json
```

Exit0; all ten counterbalanced ABBA/BAAB quartets,40 arms,640 warmup and640
measured requests retained. Every request used the registered16 bilingual
questions, four equal categories, native greedy non-thinking template,
fresh KV, ctx4096 and normal EOS/max256. No sample, answer, arm or case was
shortened, trimmed, retried or replaced. `aa.log` retains complete stdout/stderr;
its forty raw arm records and single complete draw exactly equal `aa.json`.
Both files were made read-only after the collector exited.

The headline A-label to B-label geometric means across their20 complete arm
metrics are **1093.9728678029796 ->1095.7325251846346 ms**. Both labels execute
the same source and ON selection. This is sampling variation, not optimization
gain. The registered quartet statistics are:

| Registered quantity | Observed | Decision |
|---|---:|---|
| Geometric paired ratio | 1.0016085018499479 | descriptive |
| Median paired ratio | 1.001112447981872 | absolute deviation0.001112447981872 <=0.03 |
| Lower/upper one-sided95% bounds, df9 | 0.9972683969591085 /1.0059674948460564 | includes1 |
| Worst case median ratio, retrieve-zh-table | 1.0127013876929856 | <=1.03 |
| Aggregate internal TTFT ratio | 1.0009333599565817 | <=1.03 |
| Aggregate completion-normalized internal TPOT proxy ratio | 0.9990951867258856 | <=1.03 |
| Actual maximum MLX lifecycle allocation | 6631591054 bytes | <=17179869184 bytes |

All16 case ratios and ten quartet ratios are retained in `aa.json` and
`reducer-check.json`. Native latency includes complete answer decoding; TTFT
is internal and TPOT is the registered completion-normalized proxy. None is an
HTTP or visible-emission claim. Host Swapins537432->561589 and
Swapouts1133425->1157693 were nonnegative and nondecreasing at every recorded
boundary across the whole draw (`measurement-audit.json`). Paging increases
were retained as telemetry, not turned into a zero-swap veto.

The environment in every arm is Apple M4/16GiB, macOS-27.0.1-arm64-arm-64bit-Mach-O,
Python3.14.3, MLX0.31.2 and MLX-LM0.31.3, from the immutable
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`.
`PYTHONNOUSERSITE=1` and dispatch `CUDA_VISIBLE_DEVICES=0` were retained;
no CUDA vendor probe or package installation was run. Every Metal/model
command held the common `metal-measure.lock` once, with sequential model
lifetimes. The pinned target revisionf97400052a43d642bbc6e9975e2397e3ae6a6b52
and official BF16 draft114a20fdbf53220712c7fbdd7dccddbf1dedebb4 were unchanged.
The environment SHA256 is
`edb13e5d357877d596ca7e60f48f87f0e5656e647eb50540642727a7de9db788`.

The registered quality command and its corrupt control ran through trusted MAIN
`orchestrate/acceptance_runner.py`, each wrapped once by the common lock.
`post-collection.sh` preserves exact reproduction commands, exit files and UTC
completion timestamps. Both exited0 and emitted exactly their required markers:
**GATE PASS**, **CONTROL PASS**.

| Selection | Overall | English | Chinese |
|---|---:|---:|---:|
| Untapped OFF |430/433 =99.307159% |262/262 =100% |168/171 =98.245614% |
| Tapped T1 |430/433 =99.307159% |262/262 =100% |168/171 =98.245614% |
| Block verification |430/433 =99.307159% |262/262 =100% |168/171 =98.245614% |

All three exceed the98% overall and per-language floors; all22 genuine state
edges passed. Corruption produced0/433 overall,0/262 English and0/171 Chinese
for each selection and was rejected. `gate.log` and `control.log` preserve
the complete teacher predictions, edge records and source-bound authority.
`final-audit.json` verifies the exact trusted gate hash, source/corpus binding,
full edge count, exit status and faithful/control decisions.

Reviewer **Codex /root, gpt-6-astra xhigh** read all complete original/candidate
answers and the requests/rubrics. OFF preserves16/16 complete payloads exactly.
ON preserves12/16 exactly, with these four non-regressing changes:

| Case | Original -> ON excerpt | Judgment |
|---|---|---|
| code-zh-fix | “This returns a new sorted list” -> “This function returns a new sorted list” | Identical `return sorted(items)` code and input-immutability meaning. |
| code-zh-review | “反例输入：x = None” -> “反例输入：x = 0” | Repairs the counterexample: None yields true/true,0 yields false/true. Both retain the original wrong equivalence assertion; that inherited error is explicitly not endorsed. |
| retrieve-zh-exception | “无法进行文档分区的重建” -> “无法进行任何重建操作，直到该异常解除” | Same local-index rebuilding prohibition; both retain Mira, restored snapshot and checksum validation. |
| retrieve-zh-table | `["B", "C"]` -> `["B=检查缓存，负责人陈","C=修复路径，负责人周"]` | Retains only unfinished B/C and adds the requested correct owners/descriptions. |

Other original errors, including `dry_run:false`, the Chinese history correction
still returning `docs/cache.md`, relative-path omissions and the English plan's
commit instruction, remain unchanged. No new refusal, unreadability, damaging
truncation, omitted material or factual regression was found. All canonical
answers and every benchmark occurrence ended at natural EOS. Full pairs,
named per-case reasons, excerpts and judgments are in `semantic/` and
`semantic-off/`; both trusted `--check-review` commands printed
**SEMANTIC REVIEW ACCEPTED**, retained in `semantic-check.log` and
`semantic-off-check.log`.

All1280 actual warm/measured occurrences map in order to16 distinct fully read
source/case/payload identities. `performance-source-review.json` retains each
complete original and observed payload, explicit judgment, source commit and
all1280 ordered mappings; reuse is exact token/raw-text/finish identity, never
keyword matching. `finalize-reviews.py` rejects any unseen payload and calls
trusted MAIN review validation and `bench_performance_pair.decide`. It verified
raw-log/receipt equality, current producer hashes, immutable Git runtime blobs,
frozen inputs/model/draft bindings and recomputed **calibration_passed=true**.
No new judgments were copied from an earlier experiment's reviews.

The immutable original SHA256 remains
`118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3`;
the independent reference remains
`0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c`.
Trusted MAIN `performance_contract.require_frozen()` passed before collection
and again in final validation. Receipt `aa.json` SHA256 is
`c7ad6a004ff530a1a0f12e1af6ca0d2af78eda2e359101f375d1c8ff997ed1f5`;
raw log SHA256 is
`fc8a2795224ee1c4706d6e4355959693785da5b12fca890de5d5bc525ef488c0`.
`final-audit.json` contains the other review/log hashes.

Consulted `recipes/INDEX.md`, relevant `EXPERIENCE.md` entries and all three
registered recipes. Their outcomes are NOT_APPLICABLE at mechanism scope:
there was no shortened-versus-production rollout experiment, norm/RoPE cast
change, or fusion/rounding change. The full-length and independent numerical
review discipline was retained, and the autoregressive fusion ANTI was not
retried. This calibration establishes no new transferable kernel mechanism;
no recipe or variant was added. CPU smoke passed before model work and after
evidence-helper/review edits (`smoke*.log`); no op filter substitutes for the
registered model gate.

The terminal decision is **STOP / TESTED_STOP / MEASURED_STOP**, as explicitly
required even for successful read-only calibration. No source gain, default-ON
admission, runtime integration or final target qualification is claimed. A new
calibration would require a separately authorized material mismatch; an
unchanged favorable redraw is not a reopen condition. Manager floor adoption
and independent supervisor verification remain controller responsibilities.

Final handoff uses `python -m orchestrate.campaign.worker_handoff --slug
minicpm-astra-os2701-calibration-v2`; its receipt is retained in `handoff.log`.

TASK-DONE minicpm-astra-os2701-calibration-v2
