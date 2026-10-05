---
slug: minicpm-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1669.7617328045426
metric_after: 1669.7617328045426
metric_direction: lower
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate
precision: bf16
fp8_baseline_attr:
candidate_commit: 1603e11fcf97136636ef53419e07f9d60e56dfac
successful_source_qualification: true
recipe_outcomes: none
direction_id: minicpm-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Unchanged frozen source passes complete fresh worker numerical, semantic and absolute qualification checks; no source candidate or optimization gain is claimed.
direction_evidence: RESULT.md,runs/minicpm-final-qualification/quality-audit.json,runs/minicpm-final-qualification/source-admission-audit.json,runs/minicpm-final-qualification/semantic/review.json,runs/minicpm-final-qualification/final-bench.json,runs/minicpm-final-qualification/complete-answer-wall.json
direction_reopen_trigger: A separately registered bounded manager task with exact-source selected-consumer headroom, committed-candidate quality and complete prospective worker plus independent timing admission.
summary: Successful read-only worker qualification at frozen1603e11f with green gate/control, sixteen complete reviewed pairs, eighty primary samples and full EOS wall; independent supervisor/archive and public delivery remain separate.
---

Completed the final read-only worker collection on exactly
`1603e11fcf97136636ef53419e07f9d60e56dfac`. The configured gate, separate corrupt
control, all sixteen complete semantic pairs, five-repeat benchmark and separate
complete-answer diagnostic pass. `successful_source_qualification: true` records
these worker checks. Independent supervisor GREEN and durable archive still
decide source-qualification eligibility; this report does not claim that those
future checks, public target hardware qualification or delivery are complete.

Zero source candidates, tracked edits, new variants, recipes, dependency changes
or commits were made. The machine contract is measurement/archive_only with
empty source_change_paths and unchanged HEAD; its specific no-commit instruction
controls the generic worker commit instruction. RESULT.md and all runs evidence
remain uncommitted and untracked/ignored. The compiled v2 contract has no warnings
or unknown target, workload, metric, repeats, budget or gate parameters.

## Exact target and bounded execution

Model is `openbmb/MiniCPM5-2B` revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, original BF16. The canonical fresh
semantic request verifies one Apple M4, `applegpu_g16g`, 17,179,869,184 bytes
unified memory. Environment is macOS arm64, Python from
`/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`, MLX 0.31.2,
mlx-lm 0.31.3, torch 2.12.1 and transformers 5.4.0. SDKROOT is
`/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; TMPDIR is the user-pinned
`/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. No CUDA vendor probe,
installation, download or site-packages mutation occurred.

Snapshot is
`/Users/haiyan-mini/Downloads/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52`.
Workload is exactly agent-v1-b1-ctx4096-o256: BF16, batch1, sixteen bilingual
real requests in four equally weighted categories, native checkpoint chat
template, greedy non-thinking, fresh KV for every request and original frozen
teacher trajectories. Tools/code in generated answers were read, never executed.

Dispatch start is **2026-10-05T01:48:22Z**. Sixty-minute worker hard end is
**02:48:22Z**, capped by original campaign 04:54:24Z. Measurement cutoff
**02:40:22Z** reserves eight minutes for CPU report/handoff. The ordinary
task-owned `bounded_run.py` reuses the archived final-profile driver and cancels
only its own queued/running process groups at cutoff. Every measurement phase
exited0 before cutoff; none reached cancellation. All exact argv, wrapper argv,
PIDs, start/end times and terminal states are preserved in `*.process.json`.
Original campaign source cutoff03:24:24Z, hard end04:54:24Z and final90min reserve
were not extended.

Inherited `CUDA_VISIBLE_DEVICES=0` matches `.gpu-lease` and was never overwritten.
All model work acquired `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`
exactly once. Gate/control/benchmark/complete-wall used trusted MAIN
`python -m orchestrate.lock_run`; the evidence-only `exec_in_source.py` enters
this immutable task checkout and execs the registered command. Trusted semantic
comparison owns its Metal lock and was not wrapped. No server was left resident.

## Numerical and full-answer quality

Exact registered gate, guardrail and benchmark commands were:

```text
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate
python -m enginetailor.models.minicpm.gate --candidate-variant=candidate --negative-control
python -m enginetailor.models.minicpm.bench --candidate-variant=candidate --repeats=5
```

Fresh gate printed **GATE PASS**: overall **432/433 (99.769053%)**, English
**262/262 (100%)**, Chinese **170/171 (99.415205%)**. Overall and EACH language
exceed the unchanged98% floor. The isolated teacher-forced mismatch is
`retrieve-zh-exception` step22. Separate deliberately corrupt output printed
**CONTROL PASS**, convicted with0/433 overall,0/262 English and0/171 Chinese.
No per-case threshold, bit-exact free-running bar or oracle change was invented.
Raw logs and extracted full JSON are `gate.log`/`gate.json` and
`control.log`/`control.json`.

Trusted MAIN `/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py`
collected runtime minicpm-mlx using frozen original
`92b318dcfb524b3bd05d8cbe58c8834c4dd57363/public`, current exact HEAD/candidate,
the fixed suite/snapshot and MAIN `original-output`. Originals were copied from
their immutable corpus, never regenerated or progressively replaced.

Reviewer **Codex worker /root (minicpm-final-qualification)** read every complete
original/candidate pair, including requests/rubrics, native XML/JSON/Python,
claims, constraints, refusals, finish reasons and lengths. Fourteen are identical
and two equivalent. All sixteen stop at EOS, with no replacement characters,
unexpected controls or output-length truncations. CPU `--check-review` printed
**SEMANTIC REVIEW ACCEPTED**. Full outputs/token IDs, source/input/checkpoint
provenance, reviewer identity, individual reasoning and changed excerpts remain
in `semantic/{original,candidate,pairs,review,request,receipt}.json` and `pairs.md`;
validation is in `semantic-check.log`.

| Case | Complete-answer judgment and original limitations |
|---|---|
| tool-zh-search | Identical search_files XML, budget query and /workspace/reports directory; no invented contents. |
| tool-en-read | Identical read_file XML and exact meeting.txt path. |
| tool-zh-json | Identical three-field JSON; erroneous dry_run=false for preview is already present in the original. |
| tool-en-route | Identical reminder intent, Asia/Shanghai and integer9. |
| code-zh-fix | Equivalent unchanged sorted_copy/return sorted(items); explanation adds only “function.” |
| code-en-fix | Identical None-default fix and explicit-list behavior; original inaccurate “mutable argument of None” wording remains. |
| code-zh-review | Identical original incorrect equivalence claim and ineffective None counterexample. |
| code-en-test | Identical three valid below/above/inside clamp assertions. |
| retrieve-en-exception | Identical R19A, Mira,30days and checksum unblock condition. |
| retrieve-zh-exception | Identical restored-snapshot/checksum prerequisite and prohibition on rebuilding. |
| retrieve-en-summary | Identical three bullets; original omitted explicit no-file-loss detail and10:15 time remain omitted. |
| retrieve-zh-table | Identical B/C array; requested owners are already omitted in the original. |
| history-zh-plan | Equivalent same source/document plan; label adds 完整 while both still omit the absolute root and explicit offline/proposal restatement. |
| history-zh-correction | Identical stale docs/cache.md; original ignored directory correction/root remains. |
| history-en-plan | Identical offline/destination plan; original proposal-before-edit failure remains. |
| history-en-correction | Identical guides/cache.md; original omitted absolute root remains. |

Changed complete-answer excerpts:

- `code-zh-fix`: “This returns a new sorted list without modifying the original.”
  becomes “This function returns a new sorted list without modifying the original.”
  Function body and immutability claim are unchanged;25→26tokens, EOS preserved.
- `history-zh-plan`: “3. 输出路径：docs/cache.md。” becomes
  “3. 输出完整路径：docs/cache.md。” The same relative destination and plan remain;
  neither supplies /workspace/atlas or fixes the original constraint limitations.
  The added label does not change the action/path or newly omit information;
 35→36tokens, EOS preserved. Neither answer is treated as factual gold.

The separately collected complete-wall output was also read in full against
both frozen originals and canonical pairs. Every full text/token/stop matches
the canonical candidate: **435 free-running tokens,16EOS,0length stops**, versus
**433 fixed teacher steps**. The same fourteen identical/two equivalent meanings
hold; `wall-review.json` binds this actual reading to the exact wall/pairs hashes.
Programmatic identity checks corroborate provenance and do not replace that review.

## Absolute final performance and resources

The unchanged protected benchmark completed **5repeats ×16cases =80raw samples**,
with one full shape warmup, fresh KV per measured request and alternating pass
order. `final-bench.json` retains all samples and summaries, extracted without
alteration from `benchmark.log`'s MEASUREMENT_JSON. The CPU quality audit
recomputes medians/category geometric means and checks every repeat/case,
source/corpus/snapshot binding and frozen trajectory length.

| Five-repeat fixed-original benchmark | Absolute value |
|---|---:|
| Primary equal-category geomean request latency | **1669.7617328045426 ms** |
| Equal-category TTFT from case medians | 316.929943045492 ms |
| Equal-category decode from case medians | 56.589545742862704 ms/token |
| Coding category request geomean | 1913.2228773544473 ms |
| Conversation category request geomean | 1068.8314191287143 ms |
| Retrieval category request geomean | 2426.176263296212 ms |
| Tool-use category request geomean | 1566.8264291676153 ms |
| Peak MLX allocated memory | **6,318,714,980 bytes** |

`metric_before→metric_after` is **1669.7617328045426→1669.7617328045426ms** because
this is one absolute unchanged-source measurement, not a paired comparison or
gain. No new gain set, redraw, stock comparison, additive epoch gain or cumulative
accepted speedup is claimed. Warm-prefix reuse was not measured or substituted.

Separately, the required trusted MAIN `measure_complete_answers.py`, SHA256
`bee2534b5b90bc4ab0b869c5df71e01563f40bdb5f596b6b4d66ee107e65c580`, ran with exact
`--source`, full unchanged `--commit`, pinned `--snapshot`, required output and
canonical worker deadline. It performed one full free-running warmup and one
absolute16case pass, retaining fresh-session TTFT, synchronized generation,
native-decoded wall, EOS/token IDs, preparation/warmup and peak.

| Separate one-pass complete-answer diagnostic | Absolute value |
|---|---:|
| Equal-category native-decoded complete-answer wall | **1627.4469626729476 ms** |
| Equal-category synchronized generation wall | 1627.204435424692 ms |
| Equal-category TTFT | 320.355207092378 ms |
| Equal-category decode | 54.54428658939444 ms/token |
| Peak MLX allocated memory | 6,318,714,980 bytes |
| Input/corpus/tokenizer preparation | 4224.049290991388 ms |
| Model preparation | 1068.7942910008132 ms |
| Whole-suite warmup | 32904.81091698166 ms |

Complete wall includes native text decoding; generation ends after the final
synchronized token; TTFT includes session construction. Preparation/warmup remain
separate. Actual free-running lengths differ from frozen teacher trajectories;
these absolute diagnostics neither replace the primary metric nor establish a
gain relative to that different measurement. MLX peak is allocation, not RSS.

## Source, original and prior-admission bindings

`source-binding.json` records exact HEAD, all9runtime hashes, TASK/compiled
contract hashes, venv/versions/SDK/lease, trusted MAIN/helper hashes and deadlines.
Common gate/control/benchmark/wall bindings agree:

```text
teacher oracle 622b5c1e496bcde47ee562366ba53db63777663690c6abb3b9933a0320e7cdd8
suite          9d7c0174608a8f4263beedf2ed842e12149c8e9fe8840331d5b850aa2e2d6842
snapshot       c3f8e36ff8c072b78f25e90cd501963c46f0effd667c7a0d8eb493b5c94ead4b
```

`source-admission-audit.json` independently checks all9runtime files against
dispatch1603e11f and measured8dd4e62b, all7protected runtime files against original
and MAIN, original complete Session/reference-helper ASTs, frozen suite/oracle
bytes, and all six prior immutable worker/manager receipt digests. Each prior set
has40complete arms,80valid archived raw hashes,640source-bound case rows and its
recorded passing prospective ratio/upper95%/per-case guards. These integrity
checks supplement the original independent numerical/meaning/timing audits,
without redrawing a set or claiming to independently infer semantic truth.

| Prior admitted scope | Worker receipt SHA256 | Independent manager receipt SHA256 |
|---|---|---|
| Local norm/RoPE/table, measured bac1d330, integrated b2b69a71 | afe4c0a08eac3c1f4ddafaf6407ec3fa0e2a09d19761b70a0303083e37002bc7 | f1e4724e5fcd5ea379a826898b12896d4624461d9913a72ceaf4b0a84dbd0763 |
| Explicit-state block, measured a2f600c9, integrated f83f2432 | 4663a903c3f5760716d3f12e21c192e2c028b80133194f5ff25c3e62ede8841b | 7159d5ee5fdd31f611407e4ade5f9fc69092a9752f60fe71317dee6f4074d892 |
| Explicit-state full step, measured8dd4e62b, integrated1603e11f | 55a60e9d95179fa50d5b7398ef1f55a40fcdb2c38477c6b82847fcf0509fb505 | 7fb6e662cf9d279835422a25fc2523e27036c38dc4f6b59d80266c1c23932098 |

Canonical locations are `runs/<prior-slug>/evidence/pairs-candidate1/receipt.json`
and `manager-confirmation/receipt.json` on MAIN, with all raw arms alongside.
Source selection remains eligible because those distinct prospective sets and
independent admission reviews passed, not because of the present absolute score.
MAIN LOCAL/BLOCK/FULL-ADMISSION-REVIEW and SOURCE-FREEZE retain the mechanism,
uncertainty, scope and measured-to-integrated source bindings. No epoch estimates
are combined additively here.

The prerequisite final-profile independently passed event157 at01:43:01Z and
actually archived event160 at01:44:45Z, before this dispatch. Its committed RESULT
and same-source selected-profile/runtime hashes are independently rechecked.
Earlier archived=False/escalation events158/159 are superseded by actual160,
not silently treated as a completed archive.

## Memory, evidence, hypothesis, try and judge

`decision-protocol.md` records the five-step loop. Consulted recipes/INDEX.md,
trusted MAIN EXPERIENCE.md, the repository profiling skill, OBJECTIVE,
SOURCE-FREEZE/binding report, all accepted admission archives and common coverage.
recipe_ids none authorizes no recipe trial/write. Rejected prefill and incomplete
projection prototypes are not selected. This is qualification, not a speedup
hypothesis; no optimization source lever is authorized.

Prior final-profile exact1603e11f evidence names the measured sections:
short/long barriered prefill decoder88.398952%/88.709717%, full vocabulary
head11.601048%/11.290283%. Real-suite reachability is415/417full-step decode hits,
four capacities and16prefill/two growth fallbacks. Those altered barrier schedules
and logical dispatch counters are not physical top-kernel rankings, GPU busy,
traffic, calibrated rooflines or removable fusion costs. No current headroom
measurement authorizes a new source change in this task.

The falsifiable qualification hypothesis required unchanged source, fresh
overall/per-language98% gate/control, all16nonregressed complete meanings and
complete timely absolute records with identical source/input/model bindings.
`quality-audit.json` proves the worker evidence meets those requirements.
`source-inspection.md` records actual selection/defaults/state: Engine defaults
to candidate; public remains original rollback; weights/tables/compiler are
engine-owned, fresh KV/offset are Session-owned; token/index/all84KV arrays enter
compiled one-token forward explicitly; native prefill/growth use fallback;
protected argmax/eval/readback remain; close releases private bindings/state.
Existing VERDICT docstrings and every source byte remain unchanged.

The prospectively required verdict is **STOP/default_on=false/strategic_merge=false/
TESTED_STOP/MEASURED_STOP**, because no optimization gain is tested. Common
coverage remains incomplete: native prefill compiler parity, physical attribution,
attention/GQA, projection/residual fusion, state/allocation/prefix, last-row head
and remaining host/memory work are unresolved. Batch/precision/speculation are
separate target contracts. This task does not advance floor1.8, declare scientific
saturation, promote source, publish a target or mutate campaign state. Reopening
source work requires a new legal bounded manager task and complete prospective
independent admission; the worker does not self-dispatch.

CPU smoke before/prepared and final source guard/smoke PASS. Exact HEAD equals
`.task-base`; tracked and staged diffs are empty; root report and runs evidence
are not committed. Canonical worker handoff must report HANDOFF READY before
completion is printed; its output and final CPU completion audit are preserved
under this run. Independent supervisor verification/archive and public orphan
run.py exact-commit hardware qualification remain manager-owned boundaries.

TASK-DONE minicpm-final-qualification
