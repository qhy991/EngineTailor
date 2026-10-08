---
slug: minicpm-astra-final-source-qualification
qualification_purpose: final_own_corpus_source
candidate_commit: df22b0b8cf10bd820643a0b5325a33b53b99b32b
successful_source_qualification: true
verdict: STOP
gate: PASS
default_on: false
strategic_merge: false
win_bar_met: false
regressions: none relative to the immutable frozen originals
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1501.3597657146709
metric_after: 1501.3597657146709
metric_direction: lower
benchmark_repeats: 5
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_performance_final
precision: bf16
change_class: measurement
integration_policy: archive_only
source_change_paths: ''
recipe_outcomes: minicpm-prefill-last-position-head=NOT_APPLICABLE;mlx-padded-batch-retains-m1-projection-reduction=NOT_APPLICABLE;speculative-attention-arithmetic-changes-cycle-count=NOT_APPLICABLE
direction_id: minicpm-astra-final-source-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact unchanged source completed own-corpus numerical control semantic32 and benchmark320 qualification; archive-only absolute observations admit no source gain or default ON.
direction_evidence: runs/minicpm-astra-final-source-qualification/final-source-qualification.json,runs/minicpm-astra-final-source-qualification/comparison-normal/final-review.json,runs/minicpm-astra-final-source-qualification/metrics-and-resources.json
direction_reopen_trigger: Any source or model/workload/environment change requires a new bounded exact-source qualification.
summary: Successful read-only final source qualification at unchanged df22 with full32 plus320 answer coverage; scientific common optimization coverage remains incomplete.
---

Successful worker source qualification at `df22b0b8cf10bd820643a0b5325a33b53b99b32b`. This is the mandated STOP/archive-only result, with zero source candidates, zero commits and an empty source diff. The two headline before/after fields are the **same read-only absolute OFF observation**, not an optimization pair. ON is supplementary and remains manually selected/default OFF. Independent exact-tip verification and durable archive are still manager/supervisor obligations; public normal-EOS plus fixed64 qualification is separate. Scientific common coverage remains incomplete.

The dispatch began at `2026-10-08T09:31:23Z`; the pinned deadline is `2026-10-08T10:31:22Z`. Model collection was bounded to stop by 10:20 UTC, preserving more than the required ten-minute handoff reserve. The deadline and acceptance populations were not changed. Full initial/final source, environment and deadline evidence is in `runs/minicpm-astra-final-source-qualification/completion-audit.json` and the two provenance files.

Numerical and structural evidence:

- Trusted-main `acceptance_runner.py` executed the registered `gate_performance_final` with this exact runtime worktree. Untapped OFF, tapped T1 and genuine block7 each passed **430/433 (99.307159%)**, English **262/262 (100%)**, Chinese **168/171 (98.245614%)**. All 22 accepted-prefix, rollback, pending-hidden, EOS, budget, fresh/reverse/repeat and 4096-boundary cases passed. Actual official drafter participation is retained in the raw edge records.
- The separately registered corrupt control passed: all three paths convicted corruption at **0/433**. `gate.log` and `control.log` retain every nested raw measurement; `gate.json` and `control.json` select the exact own-original final record without altering the raw logs.
- Initial/final general CPU smoke, registered MiniCPM CPU smoke and source guard passed. HEAD remained the full dispatch base. The initial safe-path module-resolution failure is retained in `smoke-initial.log`; explicit checkout PYTHONPATH resolved it without changing packages. Other setup-only attempts are recorded in `dispatch-and-setup.json`.
- All five ordinary/semantic jobs completed with exit code zero and closed before the final nonblocking acquisition/release of the shared Metal lock. Ordinary jobs use trusted `lock_run.py`; canonical semantic collectors own that same lock directly.

Meaning review: all 32 complete input/output pairs were read by Codex worker /root, gpt-6-astra/xhigh, including messages, tools, rubrics, raw text, token IDs and EOS finish. OFF has 16 identical decisions. ON has 12 identical and four accepted non-regressing changes. Both canonical `--check-review` commands passed. Existing errors remain explicit: dry_run=false for a preview request, the wrong predicate-equivalence claim, missing full paths/correction, omitted retrieval owners in OFF, and incomplete planning/summary details were not relabeled as factual correctness.

| Changed ON case | Literal original → candidate excerpt | Recorded judgment |
|---|---|---|
| code-zh-fix | `This returns a new sorted list` → `This function returns a new sorted list` | Same nonmutating sorted(items) code and claim; wording only. |
| code-zh-review | `反例输入：x = None。` → `反例输入：x = 0。` | The original wrong equivalence claim persists; zero improves the counterexample. No new loss or wrong claim. |
| retrieve-zh-exception | `无法进行文档分区的重建。` → `无法进行任何重建操作，直到该异常解除。` | Same local-index prohibition, Mira and restored-snapshot/checksum prerequisites. |
| retrieve-zh-table | `["B", "C"]` → `["B=检查缓存，负责人陈","C=修复路径，负责人周"]` | Correctly adds missing owners and descriptions, still excluding A/D. |

`semantic/` is canonical OFF; `semantic-on/` is supplementary ON. Their full pair/review/receipt chains are retained. The benchmark contains exactly ten alternating arms, each sixteen warmups followed by sixteen measured requests: **320 ordered occurrences, 160 warmup + 160 measured, 160 per mode**. All occurrences bind by source, case and exact complete-payload hash to **20 unique named payload decisions** already read in the fresh canonical pairs. The trusted `comparison_rows` and `decisions` validators passed. There is no unseen payload approval.

The raw benchmark retains its historical original/reference metadata unchanged. `comparison-normal/final-review.json` separately binds every complete answer and all320 ordered occurrences to this experiment's original `118c1d5e…`, oracle `0af8bbe9…` and suite `9d7c0174…`, with source and producer/raw-artifact hashes. `final-source-qualification.json` uses the reviewed eight-key schema (seven scalar fields plus artifacts), with an exact SHA256 census of every other evidence file.

Absolute normal-EOS observations (milliseconds; equal-category geometric means of per-case medians over all five repetitions):

| Mode | Full request | Native TTFT | Native TPOT | TPOT defined/unavailable (measured) | Output tokens including EOS (measured) |
|---|---:|---:|---:|---:|---:|
| OFF | 1501.359766 | 282.289910 | 51.778116 | 80/0 | 2165 |
| ON | 1096.895049 | 297.345366 | 31.750307 | 80/0 | 2220 |

Native TPOT is exactly the unchanged producer convention: `(latency_ms - ttft_ms) / (len(token_ids) - 1)`, with EOS included in token_ids. It is not the newer visible-token completion-normalized proxy and is not HTTP emission spacing. Complete request latency includes native tokenizer decoding. No warm-prefix reuse, cross-request batching, fixed-output substitution, trimming or redraw was used.

| Case | OFF ms | ON ms | ON/OFF | OFF/ON output lengths (including EOS) |
|---|---:|---:|---:|---|
| tool-zh-search | 1697.247 | 1639.163 | 0.965778 | 25/25 |
| tool-en-read | 1490.626 | 1265.579 | 0.849025 | 21/21 |
| tool-zh-json | 1081.119 | 540.927 | 0.500340 | 19/19 |
| tool-en-route | 1435.273 | 534.046 | 0.372087 | 26/26 |
| code-zh-fix | 1374.330 | 728.556 | 0.530117 | 25/26 |
| code-en-fix | 2359.696 | 1441.172 | 0.610745 | 44/44 |
| code-zh-review | 1130.076 | 1006.423 | 0.890580 | 20/21 |
| code-en-test | 2390.737 | 917.196 | 0.383646 | 45/45 |
| retrieve-en-exception | 4790.917 | 3568.612 | 0.744870 | 42/42 |
| retrieve-zh-exception | 4481.783 | 5114.279 | 1.141126 | 35/33 |
| retrieve-en-summary | 2231.140 | 1594.648 | 0.714723 | 41/41 |
| retrieve-zh-table | 479.674 | 656.196 | 1.368004 | 7/18 |
| history-zh-plan | 1989.920 | 1202.098 | 0.604094 | 35/35 |
| history-zh-correction | 443.407 | 446.393 | 1.006734 | 5/5 |
| history-en-plan | 2141.778 | 1653.245 | 0.771903 | 38/38 |
| history-en-correction | 446.162 | 446.288 | 1.000281 | 5/5 |

Both slower Chinese retrieval cases remain in the table and acceptance set. These same-source mode ratios describe behavior and cost; they establish no source-gain or default-ON admission. Exact per-case TTFT/TPOT medians and ratios, every output length and compiler counter are in `metrics-and-resources.json`.

| Category | OFF ms | ON ms | ON/OFF |
|---|---:|---:|---:|
| coding | 1720.468 | 992.214 | 0.576712 |
| conversation | 958.244 | 793.236 | 0.827801 |
| retrieval | 2189.453 | 2090.478 | 0.954794 |
| tool_use | 1407.604 | 879.847 | 0.625067 |

Native phase exposures and genuine counters across all eighty measured requests per mode:

| Mode | Prefill ms | Draft ms | Verify ms | Emit ms | Proposals calls/tokens | Accepted | Verify calls | Fallback calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF | 41784.569 | 0.000 | 107681.020 | 0.000 | 0/0 | 0 | 0 | 0 |
| ON | 43850.339 | 18384.756 | 51271.298 | 24.075 | 710/4970 | 1465 | 710 | 0 |

These native inclusive phase exposures are descriptive host-observed consumer timings, not isolated GPU kernel costs or removable ceilings. Cold preparation and lifecycle peaks are retained for every arm, including their process-peak-before-reset scope:

| Mode | Preparation median ms | Preparation range ms | Max lifecycle allocator bytes |
|---|---:|---:|---:|
| OFF | 1357.793 | 249.412–1469.372 | 6631591054 |
| ON | 1671.767 | 1248.313–1862.085 | 6631591054 |

Resource evidence: all gate/control and benchmark lifecycle allocator peaks stayed within **17,179,869,184 bytes (16 GiB)**, with no OOM. Raw `/usr/bin/time -l` process/child resource counters and before/after whole-host `vm_stat`, `vm.swapusage`, physical-memory and pressure readings are preserved per job. The time tool's footprint field is wrapper-scoped and is not a sum of descendant processes. Neither that field nor an MLX allocator peak alone proves whole-system footprint.

| Job | Seconds including lock/process scope | Host Swapins increase | Host Swapouts increase | Max RSS bytes from time |
|---|---:|---:|---:|---:|
| gate | 134.556 | 18032 | 157468 | 4085661696 |
| control | 132.610 | 37061 | 58480 | 5999919104 |
| semantic | 42.340 | 12756 | 0 | 5580390400 |
| semantic-on | 34.500 | 4281 | 0 | 5519966208 |
| benchmark | 546.530 | 27363 | 0 | 5965185024 |

All Swapins/Swapouts observations are present, nonnegative and nondecreasing. Existing swap and increases remain visible; the host is **not claimed clean**. Under owner8968e97f / reviewed main e162a21d these valid host counters are telemetry, not a zero-delta veto or reason for a quiet-window redraw.

Environment/source preservation: existing Python 3.14.3, MLX 0.31.2, MLX-LM 0.31.3, BF16 target and official BF16 block7 drafter on Apple M4/16 GiB, macOS 27.0.1 arm64. Effective SDKROOT remains MacOSX15.4; xcrun's default SDK27 inventory is separately recorded. All 10,621 tracked-file hashes, 3,859 selected runtime package file hashes, complete package inventory, trusted tool hashes, frozen source/corpus and SDK hashes matched initial/final records. No package repair/install, source changes, oracle edits, original regeneration or environment upgrade occurred. Target manifest `c3f8e36f…` and official drafter weights `ae9ff4a8…` are fully bound in the raw receipts.

Memory → evidence → hypothesis → verification: consulted recipes INDEX, EXPERIENCE and `minicpm-prefill-last-position-head`, `mlx-padded-batch-retains-m1-projection-reduction`, `speculative-attention-arithmetic-changes-cycle-count`; their historical gain mechanisms are not new admission trials here. Existing accepted last-row head / M1 projection scheduling remain untouched, and the attention lesson requires retaining actual answer lengths, proposals and slower cases. All three are NOT_APPLICABLE to a new source-gain decision in this zero-candidate task; no recipe draft is warranted. The repository profiling skill was read. Authorized seed diagnostics at exact df22 show two-case OFF median decode 56.212635 ms with construction share 4.315766%; instrumented ON sums were prefill3179.917, verify1425.447, draft568.076 and emit33.183 ms. These name existing prefill/verify exposure only. Full-head and line-residence diagnostics are not removable cost ceilings; no additional profiler, CUDA probe or source lever was authorized. The falsifiable qualification hypothesis was that this unchanged tip retains all numerical/state/meaning requirements under the full current source-bound collection; the complete evidence supports it.

Artifacts and reproduction:

- Exact registered commands, environment and bounded sequential launcher: `.task-contract.json`, `TASK.md`, `runs/minicpm-astra-final-source-qualification/env.sh`, `runs/minicpm-astra-final-source-qualification/collect.py` and `dispatch-and-setup.json`.
- Gate/control full raw logs, parsed final own-corpus records and status/resource sidecars: `runs/minicpm-astra-final-source-qualification/gate.*` and `control.*`.
- Full canonical answer pairs and named reviews: `runs/minicpm-astra-final-source-qualification/semantic/` and `semantic-on/`; exact validation commands and returns are in each `*-check.status.json`.
- Unchanged five-repeat raw study: `runs/minicpm-astra-final-source-qualification/comparison-normal/comparison.json` and `benchmark.log`; source/corpus answer ledger: `comparison-normal/final-review.json`.
- All metrics/resources: `runs/minicpm-astra-final-source-qualification/metrics-and-resources.json`; source/environment immutability: `provenance-initial.json` and `provenance-final.json`; completed worker audit and exhaustive census: `completion-audit.json` and `final-source-qualification.json`.

RESULT.md and all runs evidence remain uncommitted. There is no worker-owned runtime delta to commit. Any future source movement invalidates this exact-tip qualification and needs a new bounded collection; this task neither finalizes the campaign nor claims optimization saturation.

TASK-DONE minicpm-astra-final-source-qualification
