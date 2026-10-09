---
slug: asr-m2-op-encoder-quartet
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality pass; AA fails 15 state bands and AB fails 2 upper guards; no performance gain admitted
metric_name: complete_audio_attention_consumer_latency_ms
metric_before: 2.039273375
metric_after: 1.9150518124999998
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;sdpa-layout-dispatch=HELD
direction_id: asr-m2-op-encoder-quartet
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact restored encoder QKV source passes full quality and all complete outputs, but moving CPU validation and logging to quartet end fails AA in 15 of 27 state bands and AB in 2 upper guards, so the arrangement is unqualified.
direction_evidence: runs/asr-m2-op-encoder-quartet/evidence/analysis.json,runs/asr-m2-op-encoder-quartet/evidence/collection-audit.json,runs/asr-m2-op-encoder-quartet/evidence/reuse-binding.json,runs/asr-m2-op-encoder-quartet/evidence/memory-audit.json,runs/asr-m2-op-encoder-quartet/evidence/semantic-check.log
direction_reopen_trigger: A separately registered task with new measured evidence for a changed apparatus or source; preserve this complete failed draw without replay or threshold changes.
local_control: FAIL
incomplete_requirements: none
summary: Finished exact source restoration, fresh 27-state prechecks, all 19008 fixed calls, full quality and semantic review; quartet-end validation does not qualify local neutrality.
---

STOP, default OFF, archive only. The implementation is correct for the tested contract. The changed measurement arrangement fails A/A neutrality in 15/27 state bands. Its A/B ratio 0.918103875955 is exploratory, and 2/27 A/B upper guards also fail. Whole-request performance remains unknown. The result does not admit source, add operator savings, qualify public delivery, or close the campaign frontier.

Worker commit `ed9d60fac0c4135e0d107eb16a1c73d1bb0dc705` restores only `enginetailor/models/qwen3_asr/engine.py` and `mlx_model.py` from `f73b9262a22c3fd1befa95f34c53bbbb2e379e3d`. It is one commit after dispatch `5be0df6839ed6bceebcf290a5d40d73a1602598c`. The entire tracked Git tree equals the historical candidate, and every other runtime blob equals dispatch. The original AudioAttention callable and original text, KV and audio ordering ASTs are unchanged. Public construction remains original. Candidate construction selects the existing packed encoder QKV implementation, with its existing STOP VERDICT docstring and native fallback. No new runtime variant, shader, graph, precision change or parameter reassignment was introduced.

All current evidence paths below are under `runs/asr-m2-op-encoder-quartet/evidence/`; semantic evidence is in its sibling `semantic/`. Historical evidence copied under `reuse/` retains its original source, times and failed calibration. The old draw is not pooled, relabeled or repeated. `reuse-binding.json` checks exact runtime equality, the official model files, six-clip suite, audio bytes, official trajectory, every external object size/hash, original shape/stride/bit records and archived producer hashes. The 27 stock captures and 216 native replay calls remain historical evidence. The 216 evaluated candidate consumers, 3780 text-layer calls and fresh-KV records are reused execution observations after exact source/model binding. They are not new model-path measurements.

The five-step decision protocol is in `decision-protocol.txt`. Memory supplied the previous encoder's correct outputs and failed 13-state A/A control. The task-specific evidence was the old collector's per-cycle CPU numerical validation and per-call log flush, together with the manager's position/order diagnostic. Its A/A ABBA contrasts were all negative, BAAB contrasts all positive, and position 0 median was 1.7235 ms versus 1.530458, 1.5183955 and 1.495312 ms. Those associations supported the prospective hypothesis that retaining a whole quartet before CPU validation might qualify neutrality. They did not establish a hardware cause or an admitted speed gain. The try changed that boundary once, with all source, input, count, label and statistical rules retained. The judge is the unchanged fixed control, followed by fresh quality. It rejects the apparatus qualification.

The source-bound complete consumer comprises original QKV projections or the exact packed alternative, split/layout, native SDPA and original output projection. The preceding layer norm remains outside its input boundary. Historical captures cover nine real audio windows at layers 0/11/23, lengths 10, 39, 55, 56, 72, 92 and 104. Prior synchronized complete-consumer walls and the manager diagnostic identify the measured boundary, but do not isolate QKV cost, GPU busy time or an additive request share. No new profiler or historical model-observation replay was run.

Fresh checks use one candidate Engine with the same 707 original parameter owners for A and B. All original values, BF16 dtypes, shapes and strides match the saved inventory. Packing preserves every owner and adds 48 private tables whose Q/K/V segments match the originals exactly. Private regions are disjoint from every original region and from each other. The private payload is 150994944 weight bytes plus 147456 bias bytes, or 151142400 logical bytes. Preparation completed in 0.121161459 seconds and increased active allocation by exactly 151142400 bytes. Its reset peak was 4227276040 bytes. Tables remain resident for both labels. This apparatus does not measure bare-stock request memory.

Every actual input layout was restored, including singleton-axis strides. Fresh A replays reproduce all 27 captured stock outputs bit for bit. Fresh B replays reproduce all 27 saved f73b9262 candidate outputs bit for bit and pass the unchanged filter: BF16 shape, finite values, relative L2 <= 0.005, cosine >= 0.9999 and every absolute error <= 0.03 + 0.01 * abs(reference). Candidate versus original is bit-exact for 1/27 states. Worst relative L2 is 0.000437901586376, minimum cosine 0.999999904225, and maximum absolute error 0.03125. The saved inputs/full outputs and fresh precheck outputs remain external. `output-audit.json` recomputes the full output comparisons on CPU and binds all 19008 timed hashes to complete saved outputs. Every timed output also received a full numerical comparison after its quartet.

The collector was copied from the immutable original with SHA256 `643b7deccaa2cb0af19e924edb47d7e1b6cfd41ab74d5c11e870bffcc87ae1cd`. Its final SHA256 is `80e01a92486338fc8266cb7202dd329ec14a6ae02d08815dbc6b1ba1aa3671f0`. `collector.diff` contains the complete change, including new source/task identities, reuse prechecks, the required cutoff, memory accounting and the one changed validation/logging boundary. `local-plan.json` and `frozen-artifacts.json` freeze source, apparatus and schedule before sampling. The registered command is `python runs/asr-m2-op-encoder-quartet/evidence/collect.py`, run through `orchestrate.lock_run` with the global Metal lock.

The one draw kept the original 27-state order and A/A then A/B for each state. Each series has four logical ABBA warmup arms and ten alternating ABBA/BAAB quartets. Positions 0/1/2/3 each execute once per cycle, for eight cycles per quartet. Every arm mean contains eight calls. All 19008 calls remain: 17280 measured and 1728 warmup, giving 2376 arm means and 594 complete quartets. Each interval constructs and evaluates the complete consumer and synchronizes its completion. Input preparation is outside. All 32 outputs and times remain in memory through the entire quartet, with no output check, serialization or log write between its eight cycles. There was no pilot, redraw, trimming, normalization, optional stopping, count change or partial-set resume.

Each quartet retained 16 complete outputs per label. `retained-memory.jsonl` verifies this for all 594 quartets. Per-label logical payload ranges from 327680 to 3407872 bytes; combined payload ranges from 655360 to 6815744 bytes. Relative to four outputs, 32 outputs require eight times the output payload for a given state. The measured aggregate active-allocation delta ranges from 1048576 to 6815744 bytes, with peak 4242332936 bytes. The first quartet's before reading includes the final precheck output, which is released when timing starts. Logical payloads are exact per label. Allocator observations are aggregate values, not physical per-label attribution.

Collection began with 2609.320 seconds before the 08:53:00 UTC cutoff, exceeding the full 1920-second allowance. It completed at 2026-10-09T08:13:19.017643+00:00 in 228.337421 seconds, with 60.000344230 seconds in arithmetic timed calls. No geometric headline was used for budgeting. The source/collection phase finished within dispatch+50 minutes, leaving the required quality/report/handoff reserve and preserving the campaign's final reserve.

For each state and quartet, the estimator subtracts mean log A arm time from mean log B arm time, then averages equally over 27 states. Its interval uses n=10, df=9, sample SD, and t=1.8331129326536335. Each state ratio uses the median of all 20 measured arm means per label. `analyze.py` reconstructs every order, raw call and arithmetic arm mean before calculating these values.

| Fixed quantity | A/A | A/B |
|---|---:|---:|
| Aggregate B/A | 1.007711676591 | 0.918103875955 |
| Mean log ratio | 0.007682093606 | -0.085444740128 |
| Sample SD across ten contrasts | 0.044412997606 | 0.022318250782 |
| Lower log bound | -0.018063286477 | -0.098382210691 |
| Upper log bound | 0.033427473689 | -0.072507269564 |
| A/A state-band failures | 15/27 | not its acceptance rule |
| A/B upper-guard failures | not its acceptance rule | 2/27 |
| Judgment | FAIL | exploratory only |

A/A's interval contains zero and its aggregate ratio is inside [1/1.03, 1.03], but every state must pass. A/B's upper log bound is negative, but neither A/A nor every upper guard passes. The report headline contains pooled A/B arm medians 2.039273375 and 1.915051812 ms. Their ranges are [0.954557375, 32.315078125] and [0.854682625, 17.373984375] ms. These descriptive medians are not the equal-state estimator or an accepted speedup.

| State | A/A B/A | A/A band | A/B A median ms | A/B B median ms | A/B B/A |
|---|---:|---|---:|---:|---:|
| qwen-zh-W0-L0 | 1.008463 | PASS | 1.171984 | 1.034286 | 0.882509 |
| qwen-zh-W0-L11 | 1.034722 | FAIL | 1.320503 | 1.107346 | 0.838579 |
| qwen-zh-W0-L23 | 1.016874 | PASS | 1.088495 | 1.008820 | 0.926803 |
| funasr-zh-W0-L0 | 0.988424 | PASS | 1.706747 | 1.675784 | 0.981858 |
| funasr-zh-W0-L11 | 0.957075 | FAIL | 1.397940 | 1.355531 | 0.969663 |
| funasr-zh-W0-L23 | 0.998312 | PASS | 1.451573 | 1.500601 | 1.033776 |
| wenet-aishell-zh-W0-L0 | 0.987218 | PASS | 1.926878 | 1.584620 | 0.822377 |
| wenet-aishell-zh-W0-L11 | 1.128354 | FAIL | 1.361685 | 1.206906 | 0.886333 |
| wenet-aishell-zh-W0-L23 | 1.003806 | PASS | 1.359052 | 1.243255 | 0.914796 |
| qwen-en-W0-L0 | 0.967339 | FAIL | 1.350982 | 1.355872 | 1.003620 |
| qwen-en-W0-L11 | 0.970446 | FAIL | 2.473182 | 2.521120 | 1.019383 |
| qwen-en-W0-L23 | 1.022691 | PASS | 1.652917 | 1.579570 | 0.955626 |
| qwen-en-W1-L0 | 0.996149 | PASS | 4.320755 | 3.611708 | 0.835897 |
| qwen-en-W1-L11 | 1.070914 | FAIL | 2.359916 | 2.118865 | 0.897856 |
| qwen-en-W1-L23 | 1.094737 | FAIL | 6.110750 | 4.211583 | 0.689209 |
| whisper-jfk-en-W0-L0 | 1.031899 | FAIL | 2.561500 | 2.270456 | 0.886377 |
| whisper-jfk-en-W0-L11 | 1.175439 | FAIL | 2.329195 | 2.245602 | 0.964110 |
| whisper-jfk-en-W0-L23 | 1.006912 | PASS | 3.334141 | 2.665234 | 0.799377 |
| whisper-jfk-en-W1-L0 | 1.005405 | PASS | 5.474083 | 4.345659 | 0.793861 |
| whisper-jfk-en-W1-L11 | 0.970046 | FAIL | 2.536539 | 2.382203 | 0.939155 |
| whisper-jfk-en-W1-L23 | 1.021672 | PASS | 4.439406 | 4.473159 | 1.007603 |
| wenet-librispeech-en-W0-L0 | 0.934770 | FAIL | 2.964951 | 2.552906 | 0.861028 |
| wenet-librispeech-en-W0-L11 | 1.082186 | FAIL | 1.762391 | 1.818589 | 1.031887 |
| wenet-librispeech-en-W0-L23 | 0.648571 | FAIL | 1.815695 | 1.847729 | 1.017643 |
| wenet-librispeech-en-W1-L0 | 1.082970 | FAIL | 3.289219 | 3.084010 | 0.937612 |
| wenet-librispeech-en-W1-L11 | 1.052176 | FAIL | 1.982708 | 1.803484 | 0.909606 |
| wenet-librispeech-en-W1-L23 | 0.974470 | PASS | 4.030482 | 3.801964 | 0.943302 |

The descriptive A/A position medians are 2.0874585, 2.0546460, 2.0528955, 1.9654375 ms. Position 0 divided by the other-position median has median 1.016540791. The first cycle's position-0 median is 2.7706045 ms versus 1.9801255 ms in later cycles. The previous strict alternating sign pattern is absent, but A/A still fails. This is a different time window on a shared host, so the association does not prove a causal noise reduction. No sample or threshold was adjusted. `host-before.json` retains load and process observations without causal attribution or intervention.

Fresh registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate` printed GATE PASS on `ed9d60fac0c4135e0d107eb16a1c73d1bb0dc705`: 134/135 overall, Chinese 27/27 and English 107/108. The separate `--control` command printed CONTROL PASS with 0/135 corrupt agreement. These match the historical quality score, not a performance before/after. The registered ASR gate measures quality. Whole-request comparative latency was not collected by this operator-only task. Smoke before restoration, after restoration and at finish passed. Source guard passed against the immutable dispatch base. The first guard invocation omitted `--worktree` and compared against an old shared ancestor; `guard-wrong-base-invocation.log` preserves that failed invocation. Correcting the invocation bound it to `.task-base` before any device work. No source was changed to obtain the pass.

Canonical semantic collection binds this final commit to the campaign's frozen original outputs at dispatch source. The original corpus was reused unchanged. All six full raw/decoded transcripts, generated token sequences and EOS records were read. Reviewer `Codex /root worker asr-m2-op-encoder-quartet` recorded the following judgments in `semantic/review.json`; canonical `--check-review` printed SEMANTIC REVIEW ACCEPTED. Full pairs, model/suite/source hashes and receipts remain in `semantic/`.

- qwen-zh: identical. Original: 甚至出现交易几乎停滞的情况。 Candidate: 甚至出现交易几乎停滞的情况。 Review: Both complete transcripts preserve 甚至 and 几乎 in the statement that transactions nearly stagnate. No qualification, claim or phrase is added or omitted. All eight tokens and the EOS ending match.

- funasr-zh: identical. Original: 欢迎大家来体验达摩院推出的语音识别模型。 Candidate: 欢迎大家来体验达摩院推出的语音识别模型。 Review: Both complete transcripts retain the invitation to experience the speech recognition model released by 达摩院. The institution, invitation and model type are unchanged, with no extra claim or missing phrase. All twelve tokens and EOS match.

- wenet-aishell-zh: identical. Original: 广州市房地产中介协会分析。 Candidate: 广州市房地产中介协会分析。 Review: Both complete transcripts retain 广州市房地产中介协会分析 and its final punctuation. The original attribution is a short fragment in both outputs; the candidate introduces no new truncation or entity substitution. All seven tokens and EOS match.

- qwen-en: identical. Original: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Review: Both full transcripts retain the initial Uh huh and Oh yeah, his limited popularity when the speaker started listening, the negation about solo music succeeding, and the contrast with successful writing for other people. The original awkward but and phrase remains. No clause, negation or relationship changes. All 46 greedy tokens and EOS match; the official teacher trajectory separately contains 45 tokens.

- whisper-jfk-en: identical. Original: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Review: Both complete clauses retain the address to fellow Americans, ask not what the country can do for you, and ask what you can do for the country. Negation and acting roles are unchanged. Neither clause is omitted or reversed. All 27 tokens and EOS match.

- wenet-librispeech-en: identical. Original: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Review: Both complete sentences preserve the first great sorrow of his life and the distinction between the loss of cotton itself and the fantasy, hopes and dreams built around it. The not so much qualification and final clause remain intact. No interpretation, omission or truncation is introduced. All 36 tokens and EOS match.

The installed Metal KernelWiki skill, knowledge README and optimization workflow were read. Actual query `MLX measurement synchronization host overhead --limit 5` and `get --follow-sources` for `measurement`, `mlx-execution` and `mlx-async-evaluation` are retained in `wiki-retrieval.json` and full text outputs. Observed revision 3187b040f81d98873446cd7e9a8e1ea919eb802a matches the reviewed revision. `wiki-applicability.json` preserves registered source IDs, versions and evidence classes. Relevant IDs include mlx-eval-api, mlx-synchronize-api, mlx-lazy-evaluation, mlx-async-eval-api, mlx-eval-implementation-0312 and local-mlx-boundaries-20261007. Documented completion boundaries support explicit evaluation and synchronization. The source-reported v0.31.2 scheduling description does not prove a local wait cause. The M4 local records have external unpublished artifacts and do not qualify M2 performance. No async submission, deferred device completion, M5 feature, newer 0.32.3 API option or package/Wiki update was used.

`projection-weight-fusion=HELD` applies to the conditional mechanism and its warnings about original ownership, BF16 accumulation and complete downstream consumers. The restored implementation preserves the owners, yet candidate outputs differ numerically from stock, so algebraic equivalence was not treated as bit identity. `sdpa-layout-dispatch=HELD` applies to verifying actual layouts against pinned dispatch conditions. Fresh SDPA inputs retain last stride 1, and the reused source-bound split/reshape/transpose proof remains valid. No CUDA recipe speed ratio, physical shader count or internal-copy attribution transfers to this M2 result. Existing recipes cover these constraints. This failed apparatus trial supports no additional general hardware rule, so no duplicate recipe was added.

Target and environment remain Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g, 17179869184 unified-memory bytes, macOS 15.7.3, MLX 0.31.2, Torch 2.12.1, Transformers 4.57.6 and qwen-asr 0.0.6. The prescribed qwen3-asr-20261007 venv and existing model directory were used with only dispatch CUDA_VISIBLE_DEVICES=0. Six real clips, supplied language hints, empty context, greedy max256, EOS151643/151645, fresh request KV and official trajectories remain unchanged. Every manual device command held `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock` through `orchestrate.lock_run`. Canonical semantic collection owned its lock. One model process ran at a time, with no nested device locks or external intervention. `quality-commands.json` records exact argv, process IDs, source and exit status.

`external-objects.json` accounts for 297 objects totaling 46976544 bytes: 270 reused objects and 27 fresh candidate precheck objects. Each has URI, size, hash, source, producer and reproduction information. Archived producer paths resolve under `reuse/`; original provenance fields remain unchanged. Tensor binaries stay outside Git. `consulted-evidence.json` records read-time hashes for mutable campaign PLAN and coverage, which are context rather than measurement authority. `collector.diff`, source binding, fixed schedule, complete raw logs, independent output audit and semantic receipts provide the reproduction evidence. The completed draw must not be rerun or resumed. Another draw requires a new registered task and destination.

No required worker experiment item is incomplete. Local neutrality failed; physical dispatch/copy attribution and whole-request performance remain unknown by scope. Independent supervisor verification/archive and campaign delivery are later lifecycle actions. Worker-owned runtime source is committed once. RESULT.md and all runs evidence remain uncommitted for supervisor custody. There is no new runtime abstraction or duplicated parameter authority: original modules own the weights and the private tables are the unchanged candidate preparation. The routine reject is preserved for archive, not nominated for the live runtime portfolio.

The CPU pre-handoff audit verifies frozen files, exact source scope, original/fixture bindings, sample completeness, memory, fresh quality, six named reviews, external custody and process closure. Under the campaign's existing `.state.lock`, `finalize.py` publishes this report, invokes canonical worker_handoff, saves its actual stdout to `worker-handoff.log`, and writes `completion-audit.json`. Actual HANDOFF READY and both final artifacts are required before reporting completion. The final lock section is bounded to 30 seconds and the task's 90-minute cap.

TASK-DONE asr-m2-op-encoder-quartet
