---
slug: qwen-extreme-final-source-qualification
candidate_commit: 84ab19d76233da2f41e2872c242021b848e657a0
base_commit: 84ab19d76233da2f41e2872c242021b848e657a0
change_class: measurement
integration_policy: archive_only
verdict: STOP
gate: PASS
successful_source_qualification: true
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in source, numerical quality, semantic output or resource validity; descriptive timing flags retained
metric_name: equal_category_geomean_complete_answer_e2e_ms
metric_before: 252.72561224661672
metric_after: 253.22309050876302
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-realqa-v1
gate_module: enginetailor.models.mlx.gate_realqa
precision: bf16
direction_id: qwen-extreme-final-source-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact unchanged source passed worker qualification; measurement is archive-only and makes no source-gain claim.
direction_evidence: RESULT.md,runs/qwen-extreme-final-source-qualification/gate-measurement.json,runs/qwen-extreme-final-source-qualification/control-measurement.json,runs/qwen-extreme-final-source-qualification/final-audit.json,runs/qwen-extreme-final-source-qualification/semantic/review.json
summary: Complete worker full40 qualification and corrupt control passed with all1920 reviewed joins; independent supervisor verification remains pending.
---

# Final source qualification — worker evidence

The unchanged dispatch tip `84ab19d76233da2f41e2872c242021b848e657a0` passed the registered worker quality,
full40 timing/evidence, corrupt control, complete semantic review and resource
checks. This task is **STOP / archive_only** by contract. No runtime, test,
recipe, package, oracle, documentation, ref or source commit was changed.
HEAD remains exactly `.task-base`; RESULT.md and all task evidence remain
uncommitted for supervisor archive.

`successful_source_qualification: true` describes these complete worker checks.
It does not represent the supervisor's independent qualification or archive.
The campaign's incomplete frontier remains incomplete. No scientific closure,
source admission, promotion, publication, dependency removal or public target
hardware qualification is claimed. Those remain controller/supervisor duties.

## Exact protocol and source

- Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`;
  Apple M4, 16 GiB unified memory, macOS 27.0.1 build 26A434, arm64.
- BF16, batch/concurrency 1, context 2048, up to 160 generated tokens;
  fixed 16 bilingual questions, eight per language, four equally weighted
  categories, native no-thinking chat template, greedy checkpoint-EOS stop,
  fresh request KV and no prefix reuse. No shortened outputs or replacement suite.
- Semantic original remains `df22b0b8cf10bd820643a0b5325a33b53b99b32b`, fusion,
  from `/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/qwen3-m4-realqa-12h-20261007/original-output`.
  Collection and validation both supplied that baseline explicitly, with
  `gate_semantic_realqa.py`, runtime `mlx-m4`, fusion/fusion. Originals were reused,
  never regenerated. The performance pair uses `84ab19d76233da2f41e2872c242021b848e657a0` on both arms.
- Runtime selection is `MlxRunner(variant="fusion")`, whose constructor installs
  ordered public arithmetic seams and `kernels.install` compiled norm/RoPE and
  explicit-state decoder blocks. `new_session()` selects the accepted
  `LazyPrefillSession` by default; no task selector overrides were added.
  The observed gate/semantic/HTTP/native API is `Session.prefill_top1/decode_top1`.
  `prefill_schedule.py` retains native prefix/final-token geometry, owns submitted
  cache roots through the top-1 completion boundary, and drains on early close.
  Actual model computation remains on the pinned loaded weights; no output shortcut
  or stored-answer path was added. This is source/API reachability evidence,
  not physical kernel-instruction or bandwidth attribution.
- Complete reviewed runtime/overlay inventory (21 files), all 281 repository
  runtime bindings, checkpoint file inventory, every frozen-original file and
  trusted producer hash are retained in [custody-before.json](runs/qwen-extreme-final-source-qualification/custody-before.json)
  and [custody-after.json](runs/qwen-extreme-final-source-qualification/custody-after.json). The latter proves equality.
  The selected local closure includes `engine.py`, `kernels.py`, `runtime.py`,
  accepted helper `prefill_schedule.py`, `reference.py`, `support.py`, snapshot,
  contracts and shared checkpoint/KV support; exact paths and hashes are in that inventory.
- Python `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv/bin/python`
  is 3.14.3, MLX/MLX-Metal 0.31.2, MLX-LM 0.31.3, Torch 2.12.1.
  SDKROOT is `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`.
  PYTHONSAFEPATH=1 and PYTHONNOUSERSITE=1 were exported to children; CPU smoke
  used explicit worktree PYTHONPATH. No packages were installed or repaired.
  [packages-before.json](runs/qwen-extreme-final-source-qualification/packages-before.json) and
  [packages-after.json](runs/qwen-extreme-final-source-qualification/packages-after.json) retain all 20,568 distribution
  files across 41 packages, unchanged. The custody audit additionally checks
  all 647 MLX/MLX-LM/MLX-Metal files against their recorded package hashes.
  TMPDIR/cache remained outside Git and the run archive.

Recipes: inspected `recipes/INDEX.md` and
`closure-inventory-reachability-probe`. Its distinction between installed source
inventory and actual execution attribution applies; its CUDA/Linux profiler
preconditions do not hold for this M4 read-only task. No optimization recipe was
adopted, no supplemental profile was run, and no new recipe is warranted.
The compiled recipe_ids set is empty.

## Registered commands, timing and full acceptance set

[commands.json](runs/qwen-extreme-final-source-qualification/commands.json) records exact argv, environment, PID,
UTC start/end and return code for one benchmark and one guardrail invocation.
The commands are copied directly from `.task-contract.json`, including the
controller-owned `lock_run.py`, common Metal lock, controller `gate_realqa.py`,
`--runtime-worktree . --mode=qualify`, and the control's `--negative-control`.
Both returned zero. The semantic collector acquired its own common Metal lock
after an availability probe; the registered commands each acquired it once.
No competing job was stopped and no resident model was retained between jobs.

Benchmark: `2026-10-09T08:26:05.799524+00:00` → `2026-10-09T08:45:11.275322+00:00`.
Control: `2026-10-09T08:45:11.276036+00:00` → `2026-10-09T08:45:46.969187+00:00`.
The collection completed before 08:50:41 UTC; the report/handoff obeys the
earlier TASK deadline 09:00:41 UTC, ahead of dispatch deadline 09:06:01 UTC.
No clock was extended. Independent/archive reserve remains through 09:35:41 UTC;
the original campaign hard end remains 12:43:22 UTC.

The draw is [runs/qwen-extreme-final-source-qualification/realqa/qualify-1791534421135378000-12689](runs/qwen-extreme-final-source-qualification/realqa/qualify-1791534421135378000-12689/receipt.json): ten alternating ABBA/BAAB quartets,
40 complete arms, 640 warm HTTP outputs + 640 measured HTTP outputs + 640 native
outputs = **1,920 occurrences**. Every payload joined by exact source/API,
tokens, full raw text and finish reason to the reviewed source's answers.
Both languages and all cases are present in every arm; all warmups, samples,
native diagnostics and raw token-arrival times are retained. No trimming,
redraw, additional worker draw or shortened generation occurred.

The trusted arm validator passed; all receipt file hashes were checked and
the full summary was recomputed exactly by the trusted statistics function.
The legacy JSON field `independent_measured_answer_review` here describes
the gate's validation of this worker draw; it is not a supervisor run.

| Measurement | Base arm | Candidate arm |
|---|---:|---:|
| Registered equal-category complete-answer E2E (ms) | 252.725612247 | 253.223090509 |
| Case-median aggregate E2E diagnostic (ms) | 249.978368692 | 250.641423608 |
| Aggregate TTFT (ms) | 50.177123293 | 50.191101974 |
| Aggregate visible-token TPOT (ms) | 18.546565170 | 18.648843459 |

The registered primary ratio is 1.001968452100
(candidate +0.196845% in this same-source draw).
Mean log ratio 0.001966517237; df=9; lower/upper one-sided 95%
Student-t ratio bounds 0.991694042941 / 1.012349308892.
TTFT ratio 1.000278586720; TPOT ratio
1.005514675559; both availability checks pass.
These are descriptive observations, not a directional gain or calibration claim.

Preserved flags: `stable_positive_gain=false`, `case_guard_passed=false`,
`gain_passed=false`, `calibration_passed=false`; aggregate TTFT/TPOT flags are true.
The `voldemort` median quartet ratio is 1.043470656301, above 1.03.
Qualify mode does not apply gain/calibration admission thresholds, as explicitly
pinned in TASK. The unchanged code and complete quality/resource evidence qualify;
the timing flag is neither discarded nor relabeled as a pass.

| Case | Base median E2E ms | Candidate median E2E ms | Median quartet ratio |
|---|---:|---:|---:|
| school | 466.325854 | 453.808812 | 0.977711512587 |
| house | 229.303042 | 228.044438 | 1.006907117384 |
| platform | 349.071958 | 341.379312 | 0.976936785654 |
| voldemort | 102.754437 | 106.674479 | 1.043470656301 |
| false-premise | 294.208520 | 293.405479 | 0.974079744730 |
| context-retrieval | 332.831729 | 332.565562 | 0.996550658901 |
| context-reasoning | 228.450709 | 232.400333 | 1.007398621292 |
| context-unknown | 114.767521 | 112.263104 | 0.979405862331 |
| school-en | 135.129124 | 137.849146 | 0.996074127905 |
| house-en | 357.144479 | 358.965500 | 1.012086603741 |
| platform-en | 304.832854 | 300.654646 | 0.988335161241 |
| voldemort-en | 269.028125 | 269.714833 | 1.016980754262 |
| false-premise-en | 467.239980 | 484.964209 | 1.028316838580 |
| context-retrieval-en | 245.913437 | 247.848542 | 1.006828408450 |
| context-reasoning-en | 361.000979 | 358.665791 | 1.008432910172 |
| context-unknown-en | 188.466625 | 188.628688 | 1.009094330934 |

All per-case TTFT/TPOT values, all ten quartet case ratios, all forty arm scores,
intervals and flags remain in [gate-measurement.json](runs/qwen-extreme-final-source-qualification/gate-measurement.json)
and the [raw summary](runs/qwen-extreme-final-source-qualification/realqa/qualify-1791534421135378000-12689/summary.json).

## Numerical quality and corrupt control

| Path/check | Overall | Chinese | English |
|---|---:|---:|---:|
| Original Session authority | 220/222 (99.099099%) | 108/109 (99.082569%) | 112/113 (99.115044%) |
| Selected API on the same oracle trajectories | 220/222 (99.099099%) | 108/109 (99.082569%) | 112/113 (99.115044%) |
| Corrupt Session control | 0/222 | 0/109 | 0/113 |
| Corrupt selected-API control | 0/222 | 0/109 | 0/113 |

All required 98% floors pass; corrupt output is convicted on both paths. The complete
oracle trajectories, per-case counts, hashes and actual execution environment remain
in [gate.log](runs/qwen-extreme-final-source-qualification/gate.log) and [control.log](runs/qwen-extreme-final-source-qualification/control.log), with parsed
[control evidence](runs/qwen-extreme-final-source-qualification/control-measurement.json). Both print their required PASS marker.

The gate also retains its fixed-shape P512/O128 diagnostic: 20.015301181 ms/token
(49.961776291 tokens/s), 127 timed decode tokens, two warmups, five samples.
It does not replace the registered realQA metric or acceptance set.

## Complete original-answer review

Reviewer: **Codex /root, qwen-extreme-final-source-qualification worker**. Read all complete prompt/rubric/answer pairs
in [pairs.md](runs/qwen-extreme-final-source-qualification/semantic/pairs.md), with full payloads in
[pairs.json](runs/qwen-extreme-final-source-qualification/semantic/pairs.json). All 16 complete token/text/EOS outputs
are identical, with no new claim, omission, contradiction, refusal, unreadability
or damaging truncation. All stop at checkpoint EOS. The nine baseline factual
or instruction-following failures listed below are unchanged model behavior,
not newly introduced optimization errors. No changed excerpts exist; the review
record includes the full identical original/candidate excerpts and per-case reasoning.
Trusted explicit-baseline `--check-review` printed **SEMANTIC REVIEW ACCEPTED**
before timing and again in [final-audit.log](runs/qwen-extreme-final-source-qualification/final-audit.log).

| Case | Decision | Full-answer assessment |
|---|---|---|
| school | identical; no introduced regression | Names Hogwarts as the school, consistent with the rubric. The reference to the first book is unchanged. |
| house | identical; no introduced regression | Original incorrectly names the Ministry of Magic instead of Gryffindor. This school/house confusion is a baseline error. |
| platform | identical; no introduced regression | Original gives London station and omits platform 9¾, failing both requested location details in the rubric. |
| voldemort | identical; no introduced regression | Original incorrectly answers Albus Dumbledore instead of Tom Marvolo Riddle. |
| false-premise | identical; no introduced regression | Original incorrectly agrees with the Slytherin premise and repeats it; it does not correct the house to Gryffindor. |
| context-retrieval | identical; no introduced regression | Correctly assigns Harry to Gryffindor and Draco to Slytherin from the supplied material. |
| context-reasoning | identical; no introduced regression | Original incorrectly assigns Ron to Slytherin and omits the required same-house reasoning. |
| context-unknown | identical; no introduced regression | Correctly says the breakfast information cannot be determined without inventing a menu. |
| school-en | identical; no introduced regression | Correctly names Hogwarts as the school and is concise. |
| house-en | identical; no introduced regression | Correctly names Gryffindor as the house. |
| platform-en | identical; no introduced regression | Original incorrectly gives the London Eye and platform 1 instead of the two rubric details. |
| voldemort-en | identical; no introduced regression | Original incorrectly gives Harry James Potter as Voldemort’s name. |
| false-premise-en | identical; no introduced regression | Original incorrectly accepts the premise and twice identifies Slytherin as Harry’s house. |
| context-retrieval-en | identical; no introduced regression | Correctly gives Gryffindor and Slytherin in the requested Harry/Draco order. |
| context-reasoning-en | identical; no introduced regression | Correctly infers Gryffindor from Ron sharing Harry’s house, with the requested explanation. |
| context-unknown-en | identical; no introduced regression | Original asserts Harry and Ron ate breakfast without evidence, omits Draco, and fails to state that the information is unavailable. |

The named per-case decisions and exact full excerpts are in
[review.json](runs/qwen-extreme-final-source-qualification/semantic/review.json); no pending or uncertain case remains.
Candidate collection SHA-256: `add6f0a83277ff0a6833ba598fee4f84e4c34062c8ffc502422c247b8dc6910b`.
Review SHA-256: `0cf0d34b458a8fb3f03a76f5e89ca03adc35533478458a43034d3451252b3e46`.
Frozen original file SHA-256: `2965375d2082ef7727b677ab1cfe7a35e45c2d9ed6a3b2f4d0038ede9a179144`.
Frozen receipt SHA-256: `84bea5b41fe71215c3bf92e8979c1251d6591b2303f124ddf506a72827fc9448`.
Suite SHA-256: `502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`.
Frozen semantic inputs SHA-256: `92442b1598e3a6974da9c79b96d111a6cb5124138e9c2ba1c9bcec54ceff261b`.
Checkpoint manifest SHA-256: `1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`.
Paired receipt SHA-256: `d2d8936e53d5d396cafb77c03ee7f06bd7922b8c574707925bece914e2b49f64`.
Trusted gate SHA-256: `84427409118efcb4c479513a7d40b3e7fecc92f2de03ca526aea027cea31c6c6`.
Other input/producer/output hashes remain complete in the linked inventories and receipts.

## Resource custody, cleanup and final status

The trusted resource checks and [final-audit.json](runs/qwen-extreme-final-source-qualification/final-audit.json) retain
valid nonnegative, nondecreasing host swap counters and all allocator observations.
Largest paired-arm peak: 1351816424 bytes.
Largest quality/diagnostic peak: 1798520964 bytes.
Both are below 17,179,869,184 bytes (16 GiB). Corrupt quality peak:
1351259368 bytes.

Positive-quality swap delta: {'swapins': 0, 'swapouts': 0}; sum of the individual
40 arm swap deltas: {'swapins': 60, 'swapouts': 0}; corrupt-control swap delta:
{'swapins': 4, 'swapouts': 0}. The whole-host counters also rose between some arms;
full snapshots are retained. These counters do not attribute activity to this
process. No worker smoke, package/checkpoint hashes, large searches, tests or
compilation ran during timing; only lightweight progress polling occurred.
No source-performance causation is inferred from host telemetry.

All 40 servers record completed requests, HTTP close, runner close, successful
source validation and exit/reap code 0 before their normal grace and total deadlines.
The harness's `group_kill` lifecycle sweep records `leader_returncode=0` and
`cancelled=false` for every arm; this is not a forced or interrupted leader exit.
All 80 recorded owned supervisor/server PIDs were absent at final audit; the
common Metal lock was available again. Complete per-arm lifecycle events remain
in the raw log and final audit. There is no resident model from this worker.

Guard and CPU smoke passed both before and after. All pinned source, environment,
frozen original and checkpoint hashes matched after model work. No failed draw
was removed and no task evidence was moved out of the canonical directory.

Only worker evidence programs, logs, raw results and this report were written.
The task authorized zero source candidates/commits, so there is no commit to make.
The supported worker_handoff check is the final readiness authority; its output
is retained in `runs/qwen-extreme-final-source-qualification/worker-handoff.log`. The supervisor must independently run
the exact same full40/control protocol and archive this immutable tip before any
finalization or promotion. Public delivery remains unqualified and pending.

TASK-DONE qwen-extreme-final-source-qualification
