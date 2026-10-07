---
slug: asr-m2-aa-case-balanced
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_language_geomean_fixed_trajectory_request_latency_ms
metric_before: 1989.2928213703017
metric_after: 1986.663149108219
metric_direction: lower
metric_level: L2
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: growing-window-ramp-cost-is-first-touch=HELD
direction_id: asr-m2-aa-case-balanced
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Complete valid forty-arm same-source balanced-position control fails five unchanged per-case bands; aggregate and interval pass but calibration remains failed.
direction_evidence: RESULT.md,runs/asr-m2-aa-case-balanced/evidence/analysis.json,runs/asr-m2-aa-case-balanced/evidence/audit.json,runs/asr-m2-aa-case-balanced/semantic/receipt.json
direction_reopen_trigger: A separately registered prospective diagnostic or apparatus control with cited mechanism and unchanged bands; no redraw of this set or source-gain claim from it.
calibration_status: FAIL
measurement_validity: complete valid fixed set
summary: Forty same-source arms and all 480 warmup/measured rows retained; calibration FAIL, numerical/control/semantic/smoke PASS, zero source candidates and unchanged dispatch HEAD.
---

# Balanced case-position calibration — STOP

Completed the bounded measurement task. Calibration **FAIL**: five of six case medians violate the prospectively fixed band. The aggregate and its interval satisfy their conditions, but acceptance requires all conditions. Labels A/B are the same unchanged candidate implementation. The metric front-matter values are label aggregates, not source before/after, a speedup or source acceptance. No source integration, campaign saturation, hardware qualification or target delivery is claimed.

## Fixed contract and source custody

HEAD remains `67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b`, tree `fa57b9ce8f77d836ca5d532ad8d7bd7a6db120dd`, branch `task/asr-m2-aa-case-balanced`. Tracked/index state and dispatch-base diff are clean. No source, recipe, oracle, gate, benchmark, suite, frozen originals, installed environment or knowledge checkout was edited. **No commit was made**: the exact measurement TASK requires unchanged HEAD and zero source candidates. Root RESULT.md and runs/** remain uncommitted for supervisor collection. No new variant or recipe was created.

Target: Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; original BF16; Apple M2 / one Metal GPU / 17179869184 unified-memory bytes / macOS15.7.3. Actual device and OS output, Python identity and packages are retained in provenance.json and each arm. Package versions: `{"mlx": "0.31.2", "mlx-metal": "0.31.2", "numpy": "2.4.3", "qwen-asr": "0.0.6", "torch": "2.12.1", "transformers": "4.57.6"}`. Venv is /Users/haiyan-infiniai/Agent4Kernel/enginetailor/tmp/qwen3-asr-20261007/venv; model directory is /Users/haiyan-infiniai/Agent4Kernel/enginetailor/weights/Qwen3-ASR-1.7B; only dispatch CUDA_VISIBLE_DEVICES=0 was retained. No CUDA probe or device substitution occurred.

The six real clips retain zh3/en3, batch1, supplied language hint, empty context, greedy generation, max_new_tokens256, checkpoint EOS151643/151645 and fresh request KV. Intake path targets/qwen3-asr-17b-m2-bf16-offline-v1/ecosystem/intake.json / sha25665969b9bd717f85fc53c0d6c0acd777c8207e6d41e5713232bfa3d0e5c4828c0 / selected candidate ids none remain unchanged.

## Five-step decision and actual collection

Memory: read recipes/INDEX.md and growing-window-ramp-cost-is-first-touch; applied full original-order prewarming to every arm. Prior worker-handoff guidance was used only to locate the lifecycle requirements; the actual current contract and handoff code were inspected. Evidence: read trusted-main AA-CASE-BALANCED-PROTOCOL-20261007.md, asr-m2-path-profile/RESULT.md, owner Wiki/MSL instructions, project philosophy/architecture and the installed Wiki skill/workflow. Prior same-source stock contexts1132.128776/1226.782171ms and TTFT/order associations motivate a prospective control, not a proven cause. They remain historical context; no fresh optional stock five-repeat CLI was added to this fixed control.

Hypothesis: balancing case positions inside every quartet could remove a label-position association under the selected serial single-Engine lifetime. Try: exactly ten alternating even ABBA / odd BAAB quartets in one bounded interpreter, one newly loaded candidate Engine per arm. For quartet i, positions0/1 use left_rotation(S,i mod6), positions2/3 use its reverse. Before any arm loaded, balance-proof.json proved identical A/B position distributions for every case in every quartet. audit.json confirms actual stored orders and positions match the proof. Judge: the complete set fails the existing case-band criterion despite balanced positions; no gain or causal attribution is established. No normalization, trimming, optional stopping, reset, redraw, extra set or self-dispatch occurred.

Collector PID `78212` imported original task-worktree contract.validate_corpus, bench.measure_case, bench.summarize and gate.score, recording source/function/collector/contract identities. Validation ran once before the arms. Each Engine warmed ORIGINAL S once, then measured its declared order once (repeats1). Every original measure_case creates fresh Session/KV and retains audio decode/features, encoder, prefill and full fixed-trajectory decode inside its original timing boundary. Required scalar predictions and original synchronization remain unchanged. No timing/scoring implementation copies, patches, compile flags, dual resident model, audio/answer/KV cache or moved measured work exist.

Original Engine.close synchronized/released/cleared before the next load; all forty models are recorded closed, with active MLX memory26 bytes afterward. All40 warmup scores and all40 measured scores pass. The collector kept all240 measured and240 warmup rows, prediction lists, order/slot, preparation/TTFT/decode, model/source identities and host observations. Raw rows in raw.jsonl bind exactly to their arm files.

## Unchanged estimator and every criterion

Within each quartet, log(B/A)=mean(log of its two B primaries)-mean(log of its two A primaries). Across n10, df9, critical t1.8331129326536335: mean log ratio `-0.0013227876088424573`, sample SD `0.15657077589674595`, SE `0.04951202668535094`. audit.json independently recomputes the estimator from all40 arm primaries. Case ratio is median20 B / median20 A. No observations are dropped.

- Label aggregates: A **1989.292821370ms**, B **1986.663149108ms**; B/A **0.998678086889**.
- 90% two-sided log interval **[-0.092083924048, 0.089438348830]** contains0: **PASS**. Ratio interval [0.912028605201, 1.093559911986].
- Absolute geomean deviation<=3%: **PASS** (-0.1321913% label deviation; not a source gain).
- Every case median B/A in [1/1.03,1.03]=[0.970873786408,1.03]: **FAIL**.
- Complete40 arms with unchanged source, correct position distributions and numerical score: **PASS**.
- Separate registered gate, corrupt control, complete frozen-original semantic review and final CPU smoke: **PASS**.

| Case | A median ms | B median ms | B/A | Band |
|---|---:|---:|---:|---|
| qwen-zh | 980.223375 | 1034.326417 | 1.055194604 | FAIL |
| funasr-zh | 1213.573500 | 1170.129626 | 0.964201695 | FAIL |
| wenet-aishell-zh | 869.700562 | 1018.675146 | 1.171294110 | FAIL |
| qwen-en | 3938.748000 | 4364.935792 | 1.108203874 | FAIL |
| whisper-jfk-en | 2705.950208 | 2661.833479 | 0.983696400 | PASS |
| wenet-librispeech-en | 3233.137542 | 3130.861667 | 0.968366371 | FAIL |

All per-case preparation/TTFT/decode medians, quartet log ratios, arm primaries and raw samples are in analysis.json, arm-*.json and raw.jsonl. They are descriptive observations, not an additive device-time or recoverable-cost decomposition.

## Host conditions and measurement limits

Collected1120 passive host snapshots. One-minute load min/median/max **4.131/63.813/131.618**; swap-used range **8935.25–11362.50MiB**; observed system free-memory percentage **24–70%**. Setup median 2.513005s, close median 1.603270s. Peak MLX memory range 4261617042–4307249672 bytes. Full vm_stat, swap, power/thermal query outputs, process lists and UTC/elapsed observations remain in raw/arm files; host-summary.json retains derived ranges.

Observer subprocesses run outside trusted measure_case timing, but their influence and unrelated system work are not isolated. High load/swap are observed conditions, not proof of the cause of failed bands. GPU temperature/frequency, physical page attribution and non-cooperating GPU activity remain unknown. pmset thermal output does not prove GPU thermal control or quiescence. No unrelated application was stopped or setting changed.

## Actual Wiki use and recipe outcome

Executed the installed wiki.py query "同步 测量 生命周期" --limit3, then get measurement, mlx-execution and mlx-kv-cache with --follow-sources before authoring collect.py. Full retrieval, registered sources/revisions/scope, actual repository identity and page-specific use/rejection are retained in metal-kernelwiki/{query,measurement,mlx-execution,mlx-kv-cache}.txt, identity.json and applicability.md. Repository HEAD3187b040f81d98873446cd7e9a8e1ea919eb802a was clean.

measurement used registered mlx-eval-api / mlx-synchronize-api at live MLX0.32.3 documentation for completion/setup discipline, with installed0.31.2 original functions governing execution. mlx-execution used documented lazy/eval/synchronize discipline and source-reported v0.31.2 compiler/custom-kernel context; compilation/custom-Metal candidates are outside this task. mlx-kv-cache used request-state ownership discipline, with mutable MLX-LM main and live0.32.3 guide metadata as scoped context, not this target cache defaults. CUDA/cuDNN256, rotation, quantization and prefix reuse were rejected. No M4/M5 timing or unpublished primitive gain is transferred to M2, and registered source metadata is not a claim of new live upstream verification.

Recipe growing-window-ramp-cost-is-first-touch=**HELD** for its measurement instruction: every newly loaded arm gets the same complete original shape/trajectory warmup, with warmup separated from primary. This does not verify the original B2002.8x mechanism on M2 or prove that warming removes the observed M2 variation. Even after this disciplined warming and balancing, calibration remains failed. No source recipe or knowledge change is warranted by this zero-candidate control. Owner MSL source execution remains a manager obligation for a separately registered legal task; this measurement does not fulfill that campaign method requirement.

## Numerical and complete semantic correctness

Separate original registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`: **GATE PASS**,134/135=99.259259%, zh27/27=100%, en107/108=99.074074%, both above98%. The sole mismatch is qwen-en teacher step0, also observed in every arm and the prior unchanged baseline. Separate `--control`: **CONTROL PASS**, corrupted predictions0/135; unchanged negative control rejected. Logs bind the same source, suite, reference and model snapshot. CPU smoke-first and smoke-final both print SMOKE PASS.

Trusted-main semantic_compare.py collected runtime qwen3-asr-mlx, configured suite/snapshot, original67687ff/public and candidate67687ff/candidate, reusing the exact frozen original-output directory. Originals were copied/validated, never regenerated. All six complete decoded/raw transcripts, token IDs and EOS/finish reasons are identical. I read all six complete pairs and recorded identified reviewer/reason/excerpts in semantic/review.json; `--check-review` prints **SEMANTIC REVIEW ACCEPTED**. It validates evidence and the structured judgment, not independent transcription truth. Qwen-en free-running original/candidate each have46 tokens; the separately frozen official teacher trajectory has45. These are the existing distinct protocols, not a modified corpus.

| Case | Review | Complete-pair reason |
|---|---|---|
| qwen-zh | identical | Read both complete statements: the trading-almost-stopped claim, degree, punctuation and EOS are identical. No changed claim, omitted phrase or new truncation. |
| funasr-zh | identical | Read both complete welcomes: Damo Academy, its speech-recognition model and the invitation to try it are identical, including punctuation and EOS. No entity substitution or omission. |
| wenet-aishell-zh | identical | Read both complete association-analysis fragments: Guangzhou and the real-estate intermediary association are preserved. The original fragment is unchanged, without new shortening or an added assertion. |
| qwen-en | identical | Read both full transcripts: opening interjections, the initial-popularity negation, solo-music success negation and later success writing for other people are identical. The awkward original phrase but and remains; no clause was lost, contradicted or newly damaged. |
| whisper-jfk-en | identical | Read both complete country-and-citizen clauses: ask not and its negation remain identical, followed by the reciprocal citizen clause. No negation reversal, omitted clause or new assertion; punctuation and EOS match. |
| wenet-librispeech-en | identical | Read both complete sentences: first great sorrow and the not-so-much contrast between cotton loss and the fantasy, hopes and dreams are identical. No omission, contradiction or new truncation; punctuation and EOS match. |

## Evidence binding, reproduction and handoff

All completed raw/review artifacts are enumerated with full sha256 in **runs/asr-m2-aa-case-balanced/evidence/artifacts.sha256**, whose sha256 is `843d29ae357e9aa70fc17c309527431eafa97cb3e7b6e9d8962170e4856a476a`. The index binds every arm, raw rows, plan, analysis/audit, source/contract/function identities, host data, smoke/gate/control logs, Wiki retrieval and immutable semantic outputs/receipt plus review. The post-report handoff log is a separate terminal artifact, not measurement data.

Reference hash `6589229586b89a4d59e4545dd3c4bd86121399d178cf7380c002920ee4d5fb0e`; suite hash `fa896d53846e1799d01b9432bb328f1fc78ebbb2d42825743c90c742c10b293b`; snapshot manifest c754ccc03f265167f9d2620bcc593b2637f096ce5276fb57c602341a940be301. Original model file inventory/hash identity is in validation.json. Collector hash `5a45e23a4493c69d4b94f2010195517575e114b9b2f8ca609159be7f42c85316`; contract hash `0946c15394c2191132cfb61117a8832bc52366cbd2dfa17ceef2cf836fea80c1`.

Model-bearing collection, gate and control each ran through `python -m orchestrate.lock_run --lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- <command>` using the pinned venv/model environment. Semantic collection acquires that same explicit environment lock itself; no nested locks. Exact inner collection command is `python runs/asr-m2-aa-case-balanced/evidence/collect.py`; gate/control commands are above. The create-only collector refuses an existing set; these frozen observations must not be overwritten or redrawn.

Semantic command: trusted-main orchestrate/semantic_compare.py with `--runtime qwen3-asr-mlx --suite $ENGINETAILOR_SEMANTIC_SUITE --candidate-worktree <this-worktree> --baseline 67687ffbc7423bbaa5fc6eb2362d3e7c0c711c2b --snapshot $ENGINETAILOR_MODEL_DIR --baseline-variant public --candidate-variant candidate --reference $ENGINETAILOR_SEMANTIC_REFERENCE --output <this-worktree>/runs/asr-m2-aa-case-balanced/semantic`; the review check repeats those arguments with `--check-review` and does not load a model.

Collector terminal elapsed **1448.224832s**, ended `2026-10-07T14:24:16.874915+00:00`. Task started2026-10-07T13:50:15Z; all checks/report/handoff complete within60 minutes and well before21:45:56Z. Models are closed and no model-bearing process remains. Supervisor must independently verify/archive; the worker does not claim that later authority. Source remains unchanged; zero source candidates and zero source gain. Handoff is run after this final marker, with its exact output retained in evidence/handoff.log.

TASK-DONE asr-m2-aa-case-balanced
