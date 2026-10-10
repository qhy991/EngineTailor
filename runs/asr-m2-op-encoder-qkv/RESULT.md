---
slug: asr-m2-op-encoder-qkv
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: numerical and semantic quality pass; local AA fails 13 state bands; no speed gain admitted
metric_name: complete_audio_attention_consumer_latency_ms
metric_before: 1.7073176875
metric_after: 1.611611875
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=HELD;sdpa-layout-dispatch=HELD
direction_id: asr-m2-op-encoder-qkv
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: One native encoder QKV consolidation preserves all original owners and passes complete outputs and full quality; complete 19008-call comparison fails AA in 13 of 27 state bands, so AB remains exploratory and no local or request gain is admitted.
direction_evidence: runs/asr-m2-op-encoder-qkv/evidence/analysis.json,runs/asr-m2-op-encoder-qkv/evidence/collection-audit.json,runs/asr-m2-op-encoder-qkv/evidence/ownership.json,runs/asr-m2-op-encoder-qkv/evidence/execution.json,runs/asr-m2-op-encoder-qkv/evidence/semantic-check.log
direction_reopen_trigger: A manager-registered new task with a justified prospective control arrangement, valid local neutrality, full quality and independently confirmed whole-request gain; preserve this completed draw unchanged.
local_control: FAIL
incomplete_requirements: none
summary: Completed one default-off native QKV candidate, all 27 captures and 19008 fixed calls, 216 selected full consumers and fresh gate/control/semantic quality; AA failure prevents a performance claim.
---

# Encoder QKV consolidation result

STOP, default OFF, archive only. The implementation is correct for the tested contract. The complete fixed comparison does not qualify a local speedup because AA fails 13 of 27 state bands. The descriptive AB ratio is 0.931004036574; its negative upper log bound and all 27 upper guards cannot override AA. Request performance remains unknown. No source integration or campaign saturation is claimed.

Candidate `f73b9262a22c3fd1befa95f34c53bbbb2e379e3d` is one commit after dispatch `5be0df6839ed6bceebcf290a5d40d73a1602598c`. Only `engine.py` and `mlx_model.py` changed. Original AudioAttention remains verbatim; public construction and unsupported regimes call the native path. Candidate construction selects PackedAudioAttention and prepares one BF16 weight and bias per layer. The variant has an archive-only STOP VERDICT docstring. No later source edit occurred. RESULT.md and runs/** remain uncommitted for canonical supervisor archival.

Evidence links below are relative to `runs/asr-m2-op-encoder-qkv/evidence/`. Independent supervisor verification, archival and cleanup remain subsequent lifecycle actions.

## Decision protocol and prior evidence

Memory -> evidence -> hypothesis -> try -> judge is recorded prospectively in `decision-protocol.txt`. Read the compiled contract before TASK, philosophy/architecture, campaign OBJECTIVE/PLAN/coverage, encoder review, recipe index and the two full declared recipes. `consulted-evidence.json` retains read-time hashes. PLAN and coverage are mutable manager context, not frozen authorities.

The source-bound prior profile observed nine B1 windows through 24 layers, lengths 10, 39, 55, 56, 72, 92 and 104. Its complete-layer medians at 0/11/23 were 3.944834/3.452666/2.329667 ms, without isolated projection cost or device attribution. The earlier text M1 gate/up source pair had B/A 1.012052143, and the whole-encoder compilation pair had B/A 1.011921624; both remain rejected, unqualified comparisons. The previous head diagnostic failed seven state bands. This trial changes a different complete encoder consumer and does not repeat or relabel those draws.

Fresh evidence before source editing is `capture.json`, `native-calls.jsonl` and `native-prerequisite.json`: six complete official trajectories, 27 actual inputs/full outputs, and exactly 216 native calls, with three warmups plus five measured calls per state. Every replay reproduced original BF16 output bits, inputs stayed unchanged, and all 707 parameter owners remained unchanged. The pooled 135 measured-call median was 4.625500 ms; state medians ranged 1.479333 to 47.148666 ms. These synchronized complete host walls name the measured consumer. They do not isolate QKV cost, pure GPU time or an additive request share.

Hypothesis: one larger native addmm over the same input may reduce complete-consumer cost while preserving original SDPA and output projection. Wider N can change BF16 accumulation and split layout. Try: one concatenation method only, committed before checks/timing. Judge: full correctness passes; the fixed neutrality criterion fails. No redraw, trim, normalization, threshold change, second variant or self-dispatch occurred.

## Native reuse, ownership and layouts

Installed MLX 0.31.2 Linear uses `mx.addmm(bias, x, weight.T)` for all three original biased projections. Candidate concatenates their BF16 rows and biases once during Engine construction, executes one addmm, splits Q/K/V, then uses the original reshape/transpose, scale 0.125, native full SDPA and original output projection. It applies only to B1 BF16 width 1024, 16 heads of dimension 64 and the seven captured lengths. No graph, custom shader, activation, precision or text/KV mechanism was added.

`source-audit.json` checks immutable capture source blobs and unchanged ASTs for original attention, audio ordering, text attention/decoder/cache and Session. `source-binding.json` binds the original callable used for A to its immutable AST. One model owns identical original parameters for both timed arms. No weights were reassigned or replaced by packed views. Candidate tables remain resident for both AA and AB labels. This apparatus does not establish bare-stock request memory or performance.

`ownership.json` checks all 707 public entries against baseline bits/shape/strides, preserves their identities before and after packing, and records all 48 private arrays and their original Q/K/V segments. Every packed segment matches original BF16 bits. The CPU audit checks private regions against all public regions and against each other. `private-inventory.json` recursively enumerates arrays that Module.parameters excludes. No private table is omitted from accounting.

| Observation | Result |
|---|---:|
| Private weight payload, 24 layers | 150,994,944 bytes |
| Private bias payload, 24 layers | 147,456 bytes |
| Retained active-memory increase | 151,142,400 bytes |
| First preparation, completed wall | 0.335162375 s |
| Separate observation preparation wall | 0.786006375 s |
| Active bytes before / after packing | 4076133640 / 4227276040 |
| Preparation peak, reset immediately before packing | 4227276040 bytes |
| Earlier engine-load lifetime peak | 4698463496 bytes |

These are MLX allocator observations and logical payloads, not OS physical-page attribution. Preparation outputs were evaluated before requests. No per-request packing was observed. Original public and private bits/owners also stayed unchanged after the full draw and separate model-path observation.

Actual split Q/K/V shape is [1,L,1024] with strides [3072L,3072,1]. Reshape [1,L,16,64] has [3072L,3072,64,1]; actual SDPA inputs [1,16,L,64] have [3072L,64,3072,1]. Recorded offsets from packed storage are 0/2048/4096 bytes. Split outputs and SDPA inputs share the recorded packed backing. The reshape layout is recovered from the inverse transpose of each actual SDPA input and checked against its actual split bits. These observations prove the split/layout views do not copy their data.

Pinned MLX full-attention source checks `strides(-1)==1` at lines 671–672 and applies it to Q/K/V at 755–757. Every observed length exceeds 8 and every last stride is 1, so source reasoning predicts no SDPA input copy at that predicate. No profiler measured internal physical copy counts or shader dispatches. Source eligibility and observed view aliasing are separate from that unknown.

## Complete-output checks and fixed comparison

All 27 restored inputs reproduce native captured outputs exactly, including original singleton-axis strides. All candidate outputs retain shape and BF16 dtype, are finite and pass relative L2 <= 0.005, cosine >= 0.9999 and every-element absolute tolerance `0.03 + 0.01*abs(reference)`. Only 1/27 candidates are bit-exact. Worst relative L2 is 0.000437901586376, minimum cosine 0.999999904225, maximum absolute error 0.03125, and maximum ordered BF16 ULP distance 28922. The largest ULP distance crosses zero from -0.00016498565673828125 to 0.000024437904357910156. Its absolute error is 0.0001894235610961914 against tolerance 0.03000164985656738; `ulp-detail.json` records the state and element. The ULP distance is retained without replacing the specified mixed absolute/relative filter. Algebraic equivalence did not imply bit identity.

`output-audit.json` independently recomputes the saved 27 complete output pairs on CPU. Every one of the 19,008 timed hashes matches its saved native or candidate output. `prechecks.json` preserves per-state equality, ULP and numerical metrics; no failed state was dropped.

Collection started 2026-10-09T06:48:27.831881+00:00 with 2849.168 seconds before the dispatch+60-minute cutoff, exceeding the fixed 1,920-second allowance. It finished 2026-10-09T06:50:33.025928+00:00. The full prospective schedule in `local-plan.json` ran once: suite/window/layer order, AA then AB per state, four ABBA warmup arms, then ten alternating ABBA/BAAB quartets. Positions 0/1/2/3 execute once per cycle, eight cycles per quartet. Every arm mean uses all eight times. Four complete outputs stay alive through each cycle, then are checked and released outside the four intervals.

There are exactly 19,008 calls: 1,728 warmup and 17,280 measured, yielding 2,376 arm means. The timed interval includes graph construction, complete QKV/layout/SDPA/output projection, full output evaluation and synchronization. Inputs are already evaluated. `calls.jsonl`, `arms.jsonl`, `output-checks.jsonl` and `collection-audit.json` retain and reconstruct all orders, samples, arithmetic means, source labels, hashes and numerical checks. No interrupted draw was resumed.

For each q, average equally over 27 states the difference between mean log B arm means and mean log A arm means. The interval uses n=10, df=9, sample SD and t=1.8331129326536335. State ratios use all 20 measured arm means per label.

| Fixed criterion | AA | AB |
|---|---:|---:|
| Aggregate B/A | 1.000384037856 | 0.931004036574 |
| Mean log B/A | 0.000383964133 | -0.071491665974 |
| Sample SD across 10 q contrasts | 0.076097023969 | 0.074203568478 |
| Lower log bound | -0.043728050613 | -0.114506080154 |
| Upper log bound | 0.044495978878 | -0.028477251794 |
| State band failures, [1/1.03,1.03] | 13/27 | descriptive only |
| AB upper-guard failures, <=1.03 | not its acceptance rule | 0/27 |
| Final local judgment | FAIL | exploratory only; AA failed |

The headline fields contain pooled measured AB arm medians A=1.707317688 ms and B=1.611611875 ms. Their ranges are [0.66453125, 23.127000125] and [0.6286405, 13.609135625] ms. These summaries are not the equal-state log estimator and are not an accepted gain. High host load was observed; no causal hardware/OS explanation was isolated. No unrelated process, system setting, package or environment was changed.

| State | AA median B/A | AA band | AB A median ms | AB B median ms | AB median B/A |
|---|---:|---|---:|---:|---:|
| qwen-zh-W0-L0 | 0.992400 | PASS | 1.175872 | 1.097885 | 0.933677 |
| qwen-zh-W0-L11 | 0.896217 | FAIL | 1.574643 | 1.392174 | 0.884120 |
| qwen-zh-W0-L23 | 1.046976 | FAIL | 1.415688 | 1.213276 | 0.857022 |
| funasr-zh-W0-L0 | 0.993054 | PASS | 2.458365 | 2.520669 | 1.025344 |
| funasr-zh-W0-L11 | 1.069001 | FAIL | 1.441291 | 1.447307 | 1.004174 |
| funasr-zh-W0-L23 | 1.048792 | FAIL | 2.520836 | 2.428880 | 0.963522 |
| wenet-aishell-zh-W0-L0 | 0.974057 | PASS | 2.061979 | 1.848565 | 0.896500 |
| wenet-aishell-zh-W0-L11 | 1.067218 | FAIL | 1.199654 | 1.150336 | 0.958890 |
| wenet-aishell-zh-W0-L23 | 1.014613 | PASS | 1.186641 | 1.085930 | 0.915129 |
| qwen-en-W0-L0 | 0.986927 | PASS | 2.521917 | 2.408477 | 0.955018 |
| qwen-en-W0-L11 | 0.960426 | FAIL | 1.754008 | 1.763075 | 1.005170 |
| qwen-en-W0-L23 | 0.970623 | FAIL | 1.712128 | 1.686232 | 0.984875 |
| qwen-en-W1-L0 | 1.027341 | PASS | 1.845411 | 1.636904 | 0.887013 |
| qwen-en-W1-L11 | 1.032837 | FAIL | 3.164445 | 2.954263 | 0.933580 |
| qwen-en-W1-L23 | 0.933858 | FAIL | 2.156503 | 1.962287 | 0.909939 |
| whisper-jfk-en-W0-L0 | 1.036198 | FAIL | 0.771060 | 0.722560 | 0.937099 |
| whisper-jfk-en-W0-L11 | 0.988942 | PASS | 1.071766 | 0.979138 | 0.913575 |
| whisper-jfk-en-W0-L23 | 1.011705 | PASS | 0.844393 | 0.837305 | 0.991605 |
| whisper-jfk-en-W1-L0 | 0.993655 | PASS | 3.243656 | 2.935070 | 0.904865 |
| whisper-jfk-en-W1-L11 | 1.016230 | PASS | 2.794885 | 2.622143 | 0.938193 |
| whisper-jfk-en-W1-L23 | 0.990422 | PASS | 2.226078 | 2.173773 | 0.976504 |
| wenet-librispeech-en-W0-L0 | 1.050812 | FAIL | 1.079279 | 1.101172 | 1.020285 |
| wenet-librispeech-en-W0-L11 | 1.010779 | PASS | 1.136008 | 1.121052 | 0.986835 |
| wenet-librispeech-en-W0-L23 | 0.905627 | FAIL | 0.863385 | 0.828583 | 0.959691 |
| wenet-librispeech-en-W1-L0 | 1.019992 | PASS | 2.305284 | 2.198534 | 0.953693 |
| wenet-librispeech-en-W1-L11 | 1.057169 | FAIL | 1.887724 | 1.768635 | 0.936914 |
| wenet-librispeech-en-W1-L23 | 1.028244 | PASS | 3.182982 | 3.061305 | 0.961773 |

## Actual execution and full quality

The separate six-trajectory observation records all 216 selected encoder attention calls in `execution.json`. Each reaches one packed addmm, native SDPA and one original output-projection addmm, with complete outputs explicitly evaluated. All split layouts and backing offsets were checked. Saved dependency graphs bind the operations to the complete consumer; API/graph counts are not physical kernel counts. All 3,780 original text-layer calls and KV before/after offsets, fresh caches, growth and final offsets are retained. Audio case/window order matches the original captures. This observation is not performance evidence.

The exact registered candidate gate printed GATE PASS: 134/135 (99.25925926 percent), Chinese 27/27 and English 107/108. The registered corrupt control printed CONTROL PASS, rejecting 135/135 corrupted predictions. The original capture and separate candidate observation also score 134/135 on the complete official trajectories. Source guard and smoke before edits, after edits, before commit and at finish pass. The Qwen3-ASR gate checks quality; this task collected no paired whole-request performance before/after.

Canonical semantic collection used this campaign's immutable frozen public originals at 5be0df6839ed6bceebcf290a5d40d73a1602598c, candidate f73b9262a22c3fd1befa95f34c53bbbb2e379e3d, runtime qwen3-asr-mlx and the prescribed six-clip suite. Originals were copied and verified, never regenerated. Read all six complete raw/decoded transcripts, token sequences and stopping records. Reviewer is Codex /root worker asr-m2-op-encoder-qkv. The canonical review check printed SEMANTIC REVIEW ACCEPTED. Full pairs and bindings are in `../semantic/`, with named case judgments below.

- qwen-zh, identical. Original: 甚至出现交易几乎停滞的情况。 Candidate: 甚至出现交易几乎停滞的情况。 Review: Both complete transcripts preserve 甚至 and 几乎 in the statement that transactions nearly stagnate. No qualification, claim or phrase is added or omitted. All eight tokens and the EOS ending match.

- funasr-zh, identical. Original: 欢迎大家来体验达摩院推出的语音识别模型。 Candidate: 欢迎大家来体验达摩院推出的语音识别模型。 Review: Both complete transcripts retain the invitation to experience the speech recognition model released by 达摩院. The institution, invitation and model type are unchanged, with no extra claim or missing phrase. All twelve tokens and EOS match.

- wenet-aishell-zh, identical. Original: 广州市房地产中介协会分析。 Candidate: 广州市房地产中介协会分析。 Review: Both complete transcripts retain 广州市房地产中介协会分析 and its final punctuation. The original attribution is a short fragment in both outputs; the candidate introduces no new truncation or entity substitution. All seven tokens and EOS match.

- qwen-en, identical. Original: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Candidate: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Review: Both full transcripts retain the initial Uh huh and Oh yeah, his limited popularity when the speaker started listening, the negation about solo music succeeding, and the contrast with successful writing for other people. The original awkward but and phrase remains. No clause, negation or relationship changes. All 46 greedy tokens and EOS match; the official teacher trajectory separately contains 45 tokens.

- whisper-jfk-en, identical. Original: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Candidate: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Review: Both complete clauses retain the address to fellow Americans, ask not what the country can do for you, and ask what you can do for the country. Negation and acting roles are unchanged. Neither clause is omitted or reversed. All 27 tokens and EOS match.

- wenet-librispeech-en, identical. Original: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Candidate: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Review: Both complete sentences preserve the first great sorrow of his life and the distinction between the loss of cotton itself and the fantasy, hopes and dreams built around it. The not so much qualification and final clause remain intact. No interpretation, omission or truncation is introduced. All 36 tokens and EOS match.

## Actual recipe and Wiki use

The installed Metal KernelWiki skill, knowledge README and optimization workflow were read. Actual query `QKV projection fusion layout --limit 5` and `get --follow-sources` calls for fusion, gemm-moe, attention, msl-matrix and measurement are retained in `wiki-retrieval.json` and full `wiki-*.txt` outputs. Observed revision is 3187b040f81d98873446cd7e9a8e1ea919eb802a, matching the reviewed revision. `wiki-applicability.json` retains every page/source identifier and its version/evidence metadata.

Used fusion/layout cautions, installed native addmm/Linear source, the pinned full-attention copy predicate and complete-output completion rules. Relevant registered IDs include mlx-metal-matmul-host-0312, mlx-steel-gemm-fused-0312, mlx-steel-mma-0312, mlx-sdpa-api, mlx-eval-api and mlx-synchronize-api. Documented and source-reported mechanisms guide this inference; only this run supplies M2 observations. M4 locally measured records have unpublished external artifacts and do not establish M2 speed. M5 NAX/SplitK, MoE, CUDA and newer 0.32.3 API options were not adopted. No Wiki, package or runtime dependency was updated.

`projection-weight-fusion=HELD` applies to the conditional same-input mechanism and its BF16/layout/ownership warning. Here actual outputs change despite preserved packed bits; the recipe does not predict a qualified speedup. `sdpa-layout-dispatch=HELD` applies to checking actual layouts and pinned dispatch conditions. No per-head norm follows encoder Q/K, and last stride remains one; the recipe's CUDA speed ratio does not transfer. Existing recipes already cover these conditions, so no duplicate recipe is added and no new causal hardware lesson is claimed.

## Scope, custody and handoff

Target remains Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec, original BF16, Apple M2 applegpu_g14g, 17179869184 unified-memory bytes and macOS 15.7.3. The prescribed qwen3-asr-20261007 venv supplies MLX 0.31.2, Torch 2.12.1, Transformers 4.57.6 and qwen-asr 0.0.6. Existing weights were used. Only dispatch CUDA_VISIBLE_DEVICES=0 was retained. Six real clips, language hints, empty context, greedy max256, EOS151643/151645, fresh request KV and frozen official trajectories are unchanged.

Every model-bearing manual command used orchestrate.lock_run with `/Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock`; canonical semantic collection owns that lock itself. One resident model at a time; no nested locks. `quality-commands.json` records actual argv, PIDs, source and exit statuses. All owned model processes exited before finalization.

`external-objects.json` binds 270 external NPZ objects, 43061778 bytes, to URI/hash/size, producer script/common hashes, source and reproduction records. They contain original BF16 capture bits, candidate prechecks and all 216 complete model-observation outputs. They are read-only and outside Git. Timed outputs are bound by all saved hashes to independently checked saved complete outputs. Frozen snapshot/export proofs and exact source checks are under `reuse/` and `observer-source-checks.json`.

Reproduce with the prescribed environment, exact source and original assets. Required native capture is `python runs/asr-m2-op-encoder-qkv/evidence/capture.py` at dispatch HEAD. Registered fixed benchmark is `python runs/asr-m2-op-encoder-qkv/evidence/collect.py` at candidate HEAD; both run under the Metal lock. The collector refuses a pre-existing draw and must never resume or repeat this completed set. A new experiment requires a separately registered contract and destination. `quality.py`, `analyze.py`, `output_audit.py`, `custody.py` and `pre_handoff_audit.py` preserve executable checks.

No required experiment item is incomplete. Physical copy/dispatch attribution, bare-stock request memory, qualified local speed and whole-request gain remain explicit unknowns. The private candidate representation is necessary for this bounded trial; public parameter ownership is canonical, and no routine reject is nominated for the maintained runtime.

Finalization prepares and checks the CPU audit before publishing this report's terminal marker. Under the campaign's existing .state.lock, `finalize.py` writes the report, invokes canonical worker_handoff, saves actual stdout in `worker-handoff.log`, and writes the actual final `completion-audit.json`. Both final artifacts and HANDOFF READY are required before TUI completion. The bounded CPU section must finish within 30 seconds and the 90-minute task cap.

TASK-DONE asr-m2-op-encoder-qkv
