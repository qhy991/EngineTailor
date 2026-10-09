---
slug: asr-m2-op-final-qualification
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1182.6107087483554
metric_after: 1182.6107087483554
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_ids: none
recipe_outcomes: none
direction_id: asr-m2-op-final-qualification
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact stock dispatch source passes quality with all thirty original benchmark rows retained; zero source delta and no paired gain or noise qualification.
direction_evidence: runs/asr-m2-op-final-qualification/evidence/pre-handoff-audit.json,runs/asr-m2-op-final-qualification/evidence/gate.json,runs/asr-m2-op-final-qualification/evidence/control.json,runs/asr-m2-op-final-qualification/evidence/bench.json,runs/asr-m2-op-final-qualification/semantic/receipt.json,runs/asr-m2-op-final-qualification/semantic/review.json,runs/asr-m2-op-final-qualification/evidence/provenance.json,runs/asr-m2-op-final-qualification/evidence/manager-final-delivery-boundary.json
direction_reopen_trigger: A separately registered source or measurement task with a prospectively qualified paired protocol and independent confirmation; this fixed context must not be redrawn.
summary: Stock exact-source quality PASS; complete original benchmark and six frozen-original reviews retained; STOP defaultOFF archive_only with unresolved search and public delivery boundaries.
---

Exact dispatch tip `5be0df6839ed6bceebcf290a5d40d73a1602598c` passes this worker's quality qualification. Registered gate, corrupt control, all six complete frozen-original semantic reviews, source guard, contract integrity and CPU smoke pass. The original five-repeat benchmark records **1182.610708748 ms**. This is one unpaired current context. It does not establish an optimization gain, noise qualification, scientific saturation or public-entry hardware qualification. The supervisor still owns independent verification and archival.

HEAD, index and tracked source remain unchanged. No commit was created because TASK explicitly requires this read-only measurement boundary and forbids an empty commit. RESULT.md and all runs/asr-m2-op-final-qualification/ artifacts remain uncommitted. The selected `candidate` and `public` builders both call `enginetailor.models.qwen3_asr.mlx_model.load_official_qwen3_asr` in engine.py. Native MLX BF16 SDPA, linear projections, normalization and activation paths remain selected. No archived custom MSL prototype is enabled. `default_on: false` records no default-path change.

## Identity and decision protocol

Model is Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16. Actual device is Apple M2, applegpu_g14g, 17179869184 bytes unified memory, macOS 15.7.3. Python is 3.12.14 in the specified immutable venv; MLX/MLX-Metal 0.31.2, Torch 2.12.1, Transformers 4.57.6 and qwen-asr 0.0.6. Only dispatch-owned CUDA_VISIBLE_DEVICES=0 was retained. This is a Metal run.

The six fixed real clips use batch one, three Chinese and three English inputs, supplied language, empty context, greedy max256, checkpoint EOS 151643/151645 and fresh request KV. The official numerical corpus SHA256 is `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite is `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`; model manifest is `c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301`. The frozen semantic original SHA256 is `6a23c35fe27041d832bf7dd60e539f09a0bab910e5310397a620ac2f2f2e221f`, from this campaign's original-output directory, source 5be0df6839ed6bceebcf290a5d40d73a1602598c/public. Provenance binds all source, task, original and audio bytes, full package inventory, Python, hardware and selected runtime. Manager OBJECTIVE, PLAN, OPTIMIZATION-COVERAGE and delivery-boundary copies retain read-time hashes. Mutable PLAN and coverage are context, not immutable acceptance authorities.

1. Memory: consulted recipes/INDEX.md, EXPERIENCE.md, current manager context and actual Metal KernelWiki query/retrieval. Task recipe_ids is none; no new recipe or runtime variant was created.
2. Evidence: exact stock source selection, previous negative controls and unadopted source results govern this qualification. Prior asr-m2-path-profile reported decode host-wall shares 76.216% and 71.954% in its two old contexts; those are historical diagnostics, not this run's baseline or GPU attribution.
3. Hypothesis: the immutable stock tip preserves the official quality floor and complete frozen-original transcripts. No speedup hypothesis is authorized.
4. Try: pre-smoke, one registered gate, one separate corrupt control, one original full-suite warmup plus five benchmark repeats, first canonical semantic collection with --timeout=1500, named review, --check-review, guard/contract check and final smoke.
5. Judge: all quality and collection requirements passed. STOP/TESTED_STOP/MEASURED_STOP, defaultOFF, archive_only. No paired performance admission or frontier closure follows.

The detailed decisions and Wiki commands are in `runs/asr-m2-op-final-qualification/evidence/decision-protocol.json`. Query and both --follow-sources outputs are retained. Observed Wiki revision is 3187b040f81d98873446cd7e9a8e1ea919eb802a. Measurement/mlx-execution pages provide documented methods; newer MLX docs and M4/M5 observations do not certify M2 performance. Installed 0.31.2 and the unchanged target code own this run. No new profile, package installation, source candidate, system-setting change or extra timing draw was made.

## Quality and complete original timing

| Check | Observed result |
|---|---|
| Registered numerical gate | GATE PASS, 134/135 = 99.259259%; zh 27/27 = 100%; en 107/108 = 99.074074% |
| Per-case mismatch | qwen-en step 0, 44/45; the registered floor applies overall and per language |
| Separate actual corrupt control | CONTROL PASS; corrupted predictions score 0/135 and are rejected |
| Frozen-original semantic review | Six identical complete raw/decoded outputs, token sequences and EOS records; SEMANTIC REVIEW ACCEPTED |
| Source and contract | guard PASS; task contract PASS; unchanged dispatch HEAD and index |
| CPU smoke | SMOKE PASS before and after collection |
| Original benchmark | One six-case warmup and 5 repeats, all 30 measured rows retained |
| Measured trajectory scoring | Every repeat passes the unchanged scorer; no failed or omitted sample |

The benchmark retains request preparation, encoder, prefill, complete official fixed-trajectory decode and completion synchronization. Asset validation, model load and warmup are outside the measured request. The unchanged trusted benchmark executes six warmup requests before the recorded thirty; its CLI does not emit warmup rows. Source and successful completion establish that execution. No timing hooks or candidate substitutions were added.

| Case | n | Median request ms | Min ms | Max ms | Median TTFT ms | Median decode ms |
|---|---:|---:|---:|---:|---:|---:|
| qwen-zh | 5 | 600.992541 | 568.798417 | 646.395000 | 222.942667 | 369.645166 |
| funasr-zh | 5 | 795.757417 | 754.271541 | 850.766625 | 234.628417 | 553.514125 |
| wenet-aishell-zh | 5 | 517.119958 | 508.708459 | 580.917625 | 210.745959 | 306.848291 |
| qwen-en | 5 | 2874.337917 | 2644.364625 | 3041.082291 | 535.377541 | 2248.063250 |
| whisper-jfk-en | 5 | 1782.677583 | 1690.303541 | 1945.584416 | 451.988666 | 1342.415209 |
| wenet-librispeech-en | 5 | 2158.734041 | 2013.531250 | 2203.951791 | 407.578250 | 1753.114250 |

Equal-language geomean is 1182.610708748 ms; Chinese 627.692624329 ms and English 2228.109801260 ms. Peak measured MLX allocation is 4307249672 bytes, not total process RSS. Raw measured request durations sum to 43.565334 seconds. Their host-wall shares are preparation 0.981%, encoder plus prefill 23.462%, and decode 75.557%. These sums do not decompose the geometric headline or prove a GPU bottleneck. Median phase values need not add to median request latency.

Both front-matter metric fields use the same datum. There is no historical before/after comparison, confidence interval, gain claim or noise acceptance. Host load is an observation in provenance, not a causal explanation. Full rows, predictions and phase fields are in `runs/asr-m2-op-final-qualification/evidence/bench.json` and bench.log; the CPU row/scorer audit and ranges are in analysis.json. Commands, timestamps and exit codes are retained in each *-command.json. The registered benchmark and independent complete outputs rule out partial-work timing within this scope.

## Complete semantic review

Reviewer is Codex /root, thread 01a1207c-64cd-7b90-8292-72e44e62600f. Every complete original/candidate raw transcript, decoded transcript, token sequence and stopping record was read. All six are identical and end at EOS 151645, with zero replacement characters and unexpected controls. The review judges regression against the frozen original; it does not independently certify audio truth. Full paired artifacts and case-specific reasons/excerpts are in `runs/asr-m2-op-final-qualification/semantic/pairs.json`, pairs.md and review.json.

| Case | Tokens | Original and candidate excerpt | Judgment |
|---|---:|---|---|
| qwen-zh | 8 | 甚至出现交易几乎停滞的情况。 | Qualifier and complete claim preserved |
| funasr-zh | 12 | 欢迎大家来体验达摩院推出的语音识别模型。 | Institution, invitation and model description preserved |
| wenet-aishell-zh | 7 | 广州市房地产中介协会分析。 | City, organization and attribution preserved |
| qwen-en | 46 | He wasn't even that big ... his solo music didn't do overly well ... writing for other people. | Both negations, chronology, opening filler and complete final clause preserved |
| whisper-jfk-en | 27 | ask not what your country can do for you. Ask what you can do for your country. | Negation and both contrasted clauses preserved |
| wenet-librispeech-en | 36 | It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. | Negated emphasis and complete final list preserved |

The free-running frozen MLX qwen-en answer has 46 tokens; the independent official teacher-forced trajectory has 45. The gate preserves its fixed 45-token trajectory and the semantic check preserves the full original 46-token output. No corpus was regenerated to force them equal. The tokenizer emitted its existing regex warning; logs retain it and the frozen tokenizer/settings were unchanged. Trusted --check-review revalidated token decoding, inputs, checkpoint hashes and corpus/source binding.

## Remaining campaign and public delivery boundaries

Current optimization coverage remains incomplete. Whole-step graph source stability and same-source calibration are unresolved; host schedule/synchronization lacks a proven safe removed wait; attention/GEMV backend work remains open. Local and decoder-block compilation capability exists in previous archives but has no admitted gain. KV/state reuse, constant/weight preparation, norm/RoPE fusion and encoder/prefill candidates retain their measured rejections. Batching/prefix reuse and quantization/speculation are outside this fixed B1 BF16 greedy workload.

Prior custom MSL and compiled source belongs to the separate archives cited in manager-OBJECTIVE.md and manager-OPTIMIZATION-COVERAGE.md, including residual/rms ceffcb74, whole-step 19b7f552, and this campaign's final down/residual 91276a79. They are not selected here and their measurements are not added to this stock metric. All earlier failed controls, incomplete comparisons and unadopted outcomes remain historical evidence. The vec4 archive's missing claimed handoff/audit and the head-receipt archive's actual BLOCKED handoff remain separate gaps; this task did not create replacement historical receipts.

`runs/asr-m2-op-final-qualification/evidence/manager-final-delivery-boundary.json` records the promotion blocker. The accepted seed contains the protected `campaigns/qwen3-asr-m2-12h-20261007/reference/oracle.json`, while current promotion policy rejects campaigns/ paths in the promoted delta. This is a source-inspected policy conflict, not an attempted canonical promotion failure. The protected bytes remain unchanged. Public delivery also lacks the reviewed audio interface/adapter needed by its text-oriented contract. No target publication, remote push, optimized default or hardware_qualified status is claimed.

## Custody and handoff

Dispatch began 2026-10-09T11:46:18Z. The authoritative 90-minute deadline is 13:16:18Z, earlier than the fixed 14:47:03Z limit. Model-bearing commands completed at 2026-10-09T11:50:22.060914+00:00, before the 12:56:18Z model cutoff. No extra model process or service remains; every trusted Engine uses finally-close, and all recorded phase PIDs are terminal. Existing global Metal locking serialized gate, control and benchmark; semantic_compare owned the same lock itself without an outer nested lock.

No new binary device objects were produced. Existing checkpoint and audio objects remain outside Git and are bound by the retained manifests/hashes. The only worker outputs are compact text/JSON and reproduction helpers under runs/. No source/recipe commit is permitted for this measurement task. Reproduction commands are in collect.py and *-command.json; they describe this fixed draw and do not authorize a redraw.

The finalizer publishes `runs/asr-m2-op-final-qualification/evidence/pre-handoff-audit.json`, checks every direction-evidence path, publishes RESULT, invokes canonical worker_handoff and captures its actual stdout in `runs/asr-m2-op-final-qualification/evidence/worker-handoff.log`, then writes `runs/asr-m2-op-final-qualification/evidence/completion-audit.json`. It runs through the required orchestrate.lock_run on this campaign's .state.lock, with no model command or campaign mutation inside the lock. The final audit records the actual exit code, receipt hash, report hash, deadline and remaining requirements. Independent supervisor verification/archive is a subsequent owner action, not a worker PASS claim.

TASK-DONE asr-m2-op-final-qualification
