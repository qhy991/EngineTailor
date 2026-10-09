---
slug: asr-m2-op-head-tm8
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: no output regression observed; local AA and AB state guards fail
metric_name: complete_output_head_consumer_latency_ms
metric_before: 30.5429895625
metric_after: 27.1528698125
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD
direction_id: asr-m2-op-head-tm8
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Fixed TM8 head is exact on 12 full-logit fixtures and passes fresh full quality; the complete prospective local draw fails AA state bands and an AB state guard. Mandatory archive-only defaultOFF; no local or E2E speed admission.
direction_evidence: RESULT.md,runs/asr-m2-op-head-tm8/evidence/analysis.json,runs/asr-m2-op-head-tm8/evidence/collection-audit.json,runs/asr-m2-op-head-tm8/evidence/prechecks.json,runs/asr-m2-op-head-tm8/evidence/execution.json,runs/asr-m2-op-head-tm8/evidence/gate.log,runs/asr-m2-op-head-tm8/evidence/control.log,runs/asr-m2-op-head-tm8/semantic/review.json
direction_reopen_trigger: A new manager-registered mechanism or prospectively changed apparatus justified by new evidence; preserve this draw unchanged. Any integration needs a NEW full-request admission task, qualified controls, complete paired timing and independent confirmation.
summary: One committed TM8/BM4/TG128 MSL head; 12 exact fixtures, all 8448 full outputs exact, 135 selected ASR head calls, gate/control/semantic PASS; AA fails 5 states and AB fails one state guard; STOP with stock public path retained.
---

Completed the bounded task on **7e10c46e0b50a6f1c522d26affb77482d51566fc**, child of immutable dispatch
**5be0df6839ed6bceebcf290a5d40d73a1602598c**. The implementation is correct in the tested scope. Final disposition:
**STOP / default OFF / archive_only**. No local speed gain or whole-request
performance improvement is admitted. The selected public engine remains stock;
only explicit candidate construction enables this archived source.

All evidence references below are relative to `runs/asr-m2-op-head-tm8/evidence/`,
except `../semantic/`. Only the three authorized runtime files are committed.
RESULT.md and runs/** remain uncommitted for independent supervisor verification
and archival. This worker does not integrate, publish or self-dispatch.

## Memory -> evidence -> hypothesis -> try -> judge

Memory: read the compiled contract first, TASK, philosophy/architecture, campaign
OBJECTIVE/PLAN, manager head reviews/protocol, the complete prior head and MLP
results and required recipe. Required Metal KernelWiki retrieval and repository
profiling guidance were actually used. Current files, rather than memory-derived
metrics, govern this result. `consulted-evidence.json`, `decision-protocol.txt`,
`wiki-retrieval.json` and `wiki-applicability.json` preserve the evidence trail.

Evidence: the old native head draw has 4224 full calls, descriptive pooled block
median 28.2159323125 ms and seven failed state bands. `prior-control-audit.json`
recomputes all old block means/state ratios and preserves that failure. The old
source and fixtures match dispatch; its timings are not this trial's baseline.
Pinned native MLX source routing selects TM4/BM8/TG256 for this
M1/K2048/N151936 shape and observed layout, with
622329856 logical weight bytes. Stable recoverable share and measured DRAM
headroom remain unknown. The head already consumes only the last row in prefill.

Hypothesis: one TM8/BM4/TG128 mapping reuses each four-element input fragment
across eight rows rather than four, exchanging fewer threads/repeated input work
for more live accumulators. It leaves full weight bytes unchanged and might hurt
latency hiding or spill. No preferred sign or source-operation-count speed claim
was assumed. The archived e696d1d67d31e3f39e178686dcd88e5f163d95cb MLP code was
read for reduction/BF16 patterns only; no MLP path was restored.

Try: one candidate commit precedes all candidate prechecks, timing and quality.
No later source edit, compile repair, second mapping, pilot, sweep, redraw, trim,
normalization, optional stop, resume or count change occurred. The frozen shorter-gap
call ordering is the manager's new prospective arrangement; the old blocked-call
control remains failed. Run fresh full-quality evidence on the exact same commit.

Judge: all 12 full candidate logits and scalars are bit-exact, and every one of
8448 timed outputs remains bit-exact. Fresh gate, corrupt control and complete
semantic review pass. The new AA control fails 5 state bands; AB also
fails 1 state upper guard. No performance admission follows, even
though its aggregate log contrast is negative. Quality PASS requires STOP under
this TASK regardless of local promise. Neither saturation nor hardware
impossibility is established.

## Source, environment and full path

Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,
original BF16; Apple M2 / applegpu_g14g, 17179869184 unified-memory bytes,
macOS 15.7.3, MLX 0.31.2, Torch 2.12.1, Transformers 4.57.6 and qwen-asr 0.0.6.
The prescribed venv/checkpoint and dispatch-owned CUDA_VISIBLE_DEVICES=0 were used.
All model/device commands used the existing global Metal lock through lock_run;
canonical semantic collection owned its own lock. No nested lock, parallel model
residency, package update, system tuning or unrelated-app termination occurred.
`environment.json` and command receipts retain actual paths, PIDs and exits.

The fixed workload remains six real clips in zh3/en3 suite order, batch one,
supplied language hint, empty context, greedy/max256, EOS151643/151645 and fresh
request KV. The original processor, final norm, tied input embedding, complete
151936 logits, indexing, argmax/item, audio/text layers and generation remain.
`source-scope-proof.json` verifies unchanged complete ASTs for Session, preparation,
audio, attention, MLP and cache classes. The canonical oracle guard passes.

The cached custom kernel uses BM4/BN1/SM1/SN32/TM8/TN4, 4748 groups,
32 rows/group, requested grid (607744,1,1), TG(128,1,1), K128 stride and 16
iterations. Each row preserves FP32 accumulation order, shuffle-down16/8/4/2/1
and final BF16 cast. `authored.metal`, `generated.metal` and `geometry.json`
retain source/signature/template/geometry. Generated input/weight pointers are
device BF16; input strides are constant int64. `ensure_row_contiguous=False`
prevents implicit layout conversion. Weight indexing reaches at most311164927,
within signed32; input stride indexing uses signed64.

Construction binds the original row-major [151936,2048] BF16 weight owner after
checking strides [2048,1] through a same-itemsize CPU view. No numeric conversion,
packing, weight copy or persistent tensor is added: **0 added persistent tensor
bytes**. Unsupported shape/dtype/weight layout or a replaced weight owner uses
the original bound native operation. Supported M1 input views use their actual
last-axis stride and offset; singleton leading axes are not indexed. Public
construction selects the original native path.

`execution.json` separately observes **6 prefill and129 decode MSL calls** over
all six complete frozen teacher trajectories. All full logits are evaluated;
each observed API call uses the requested geometry and original weight object.
All28 layer cache offsets match prompt length plus step, with fresh request
caches. Untimed .dot graphs preserve CustomKernel connectivity. API launch
descriptors and evaluated execution are observed; no physical instruction,
register/spill report, independent GPU dispatch counter or DRAM traffic is claimed.

## Reused fixture and layout proof

`reuse-binding.json` checks all12 original URI/hash/size/producer/audio bindings,
the original source against dispatch blobs, installed module hashes and pinned
native source. `prechecks.json` revalidates model/suite/oracle/prompt identity,
restores original logical uint16 BF16 bits, and records original and new pointers
separately. New backing storage retains original [1,1,2048] strides: prefill
leading spans149504,184320,151552,438272,329728,270336; decode2048.

The last-row offset is span-2048, as fixed by original last-row selection. Actual
pointer differences and strides prove that offset in valid new backing. Each
consumer accesses exactly2048 BF16 values/4096bytes. Unconsumed prefix storage is
zero filler, not restored original hidden states and not an original-backing
measurement. No layout normalization is silently substituted. Complete native
replay matches every original logit and scalar before candidate timing.

All12 candidate outputs have correct full shape/BF16, are finite, and match every
bit: relativeL2=0, max absolute error=0, maxULP=0, cosine within FP64 rounding of1,
and the original scalar. This is stronger than the frozen numerical filter.
Input snapshot/alias mutation checks and final postchecks prove input bits,
pointers/layout and original weight owner remain unchanged. Both arms share the
same model and weight object; no baseline weights were reassigned.

## Complete fixed local result

The exact primary metric is `complete_output_head_consumer_latency_ms`, L1.
Every timed call constructs original norm -> native or committed full head ->
complete logits/indexing -> original argmax/item -> explicit completion.
Default-stream synchronization is inside each interval. Four full outputs remain
alive until the cycle ends; full-bit/scalar checks and metadata export occur
outside all four intervals, then outputs are released equally for both arms.

For each state in original order, AA precedes AB. Warmup is eightABBAcycles.
Each measured quartet alternates ABBA/BAAB by q and executes positions0,1,2,3
once per cycle, repeated eight times. Every logical arm uses all eight durations
as an arithmetic mean. Total **8448 calls =768warmup+7680measured**, **1056arms**.
Expected schedule was frozen before collection. `collection-audit.json` checks
every row/order, all arm means and output hashes against external prechecks.

Per q/state: mean(log twoB armmeans)-mean(log twoA armmeans). Average equally
across12states for q; n10,df9,t1.8331129326536335; mean±tSD/sqrt10.

| Series | Mean log B/A | exp(mean) | 90% log interval / upper one-sided95 | Decision |
|---|---:|---:|---|---|
| Native AA | -0.003816318417 | 0.996190954471 | [-0.044694263021, 0.037061626187] | FAIL: 5 state bands |
| Native/candidate AB | -0.050236959384 | 0.951004048465 | [-0.094821162834, -0.005652755935] | Not admitted: AA FAIL and 1 state guard |

The AA interval contains zero and aggregate band passes; the conjunctive state
criterion fails. AB upper95log is negative, but the failed control and state
guard prohibit a local speed claim. Pooled measured AB arm medians are
**30.542989563 -> 27.152869813 ms**, recorded as descriptive before/after fields,
not the prospective acceptance statistic or an E2E measurement.

| State | AA median B/A | AA band | Native AB median ms | Candidate AB median ms | AB median B/A | AB upper guard |
|---|---:|---|---:|---:|---:|---|
| qwen-zh-prefill | 1.234907942 | FAIL | 35.366476 | 29.522432 | 0.834757524 | PASS |
| qwen-zh-firstdecode | 0.990140424 | PASS | 36.015602 | 25.008555 | 0.694381147 | PASS |
| funasr-zh-prefill | 0.994413878 | PASS | 29.786581 | 27.585117 | 0.926092102 | PASS |
| funasr-zh-firstdecode | 1.029820393 | PASS | 32.365190 | 27.939943 | 0.863271401 | PASS |
| wenet-aishell-zh-prefill | 0.996029425 | PASS | 32.850575 | 29.576198 | 0.900325117 | PASS |
| wenet-aishell-zh-firstdecode | 1.088041403 | FAIL | 31.999711 | 28.401729 | 0.887562051 | PASS |
| qwen-en-prefill | 1.002162409 | PASS | 33.837211 | 29.919531 | 0.884219781 | PASS |
| qwen-en-firstdecode | 1.083985627 | FAIL | 31.862755 | 26.651500 | 0.836446808 | PASS |
| whisper-jfk-en-prefill | 1.140716036 | FAIL | 28.195859 | 26.515466 | 0.940402845 | PASS |
| whisper-jfk-en-firstdecode | 0.916024658 | FAIL | 17.454812 | 26.116698 | 1.496246268 | FAIL |
| wenet-librispeech-en-prefill | 1.028758200 | PASS | 15.214338 | 14.268664 | 0.937843202 | PASS |
| wenet-librispeech-en-firstdecode | 1.008626617 | PASS | 20.989622 | 19.396260 | 0.924088103 | PASS |

All per-state ranges and q contrasts are retained in analysis.json. Actual
arithmetic timed-call sum is 269.513806883seconds.
These are completed host walls, not pure GPU time, physical DRAM traffic or
additive request savings. No root cause is inferred from the variation.

## Fresh quality and semantic review

Fresh registered `python -m enginetailor.models.qwen3_asr.gate --variant=candidate`
prints **GATE PASS134/135 (99.259259%)**, zh27/27 and en107/108. The sole
qwen-en prefill disagreement is unchanged from stock. Fresh same command with
`--control` prints **CONTROL PASS**: corrupted actual predictions0/135 rejected.
CPU smoke before/after/final and oracle guard pass. Gate has no qualified request
latency metric; no request before/after comparison was authorized or claimed.

Canonical semantic collection uses this exact candidate and THIS campaign's
frozen public5be0df6 original-output, without regeneration. Reviewer **Codex /root
worker asr-m2-op-head-tm8** read all six complete text/raw/token/EOS pairs.
All are identical; canonical check-review prints **SEMANTIC REVIEW ACCEPTED**.
The official qwen-en45token teacher trajectory remains separate from its46token
greedy original/candidate outputs. Original ASR truth is not independently
certified; the review judges introduced regression.

- **qwen-zh — identical.** Read both complete utterances: 甚至 and 几乎 retain the emphasis and near-stagnation qualifier on transactions. The candidate neither converts this to an absolute halt nor drops a qualification; punctuation and the complete ending are unchanged. Full shared transcript: 甚至出现交易几乎停滞的情况。

- **funasr-zh — identical.** Both complete transcripts invite everyone to experience the speech recognition model introduced by 达摩院. The institution, invitation, model type and closing phrase are preserved; there is no entity substitution, added claim or omission. Full shared transcript: 欢迎大家来体验达摩院推出的语音识别模型。

- **wenet-aishell-zh — identical.** Both full outputs give the same short attribution to 广州市房地产中介协会 followed by 分析. The fragmentary original wording remains unchanged; the candidate adds no claim or new truncation and preserves the named institution. Full shared transcript: 广州市房地产中介协会分析。

- **qwen-en — identical.** Read all clauses in both outputs: the opening Uh huh and Oh yeah, the artist not yet being that big when listening began, the negative assessment of solo music, and the contrasting success writing for other people. Each negation, time relationship and final clause is unchanged. The awkward original but and is preserved. Both greedy outputs have 46 tokens and the same EOS; the official 45-token teacher trajectory is a separate reference. Full shared transcript: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.

- **whisper-jfk-en — identical.** Both complete sentences preserve the address to fellow Americans and the contrast between what the country can do for you and what you can do for the country. Ask not retains its negation; the actor roles are not reversed, and neither clause nor the ending is omitted. Full shared transcript: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.

- **wenet-librispeech-en — identical.** Both sentences preserve the first great sorrow and the qualification not so much the loss of the cotton itself. The contrast with the fantasy, hopes and dreams built around it remains complete and in the same order. No new interpretation, missing final clause or altered negation appears. Full shared transcript: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.

## Skill, custody and closeout

Wiki revision3187b040f81d98873446cd7e9a8e1ea919eb802a was observed unchanged.
The actual query `GEMV MSL SIMD memory bandwidth --limit5` and get --follow-sources
for gemm-moe,msl-programming,msl-optimization,msl-matrix,measurement are retained
in full. Applicability records preserve all page/source IDs, versions and classes,
including mlx-custom-metal-guide-0312,mlx-custom-metal-impl-0312,
mlx-metal-matmul-host-0312,mlx-eval-api,mlx-synchronize-api and Apple MSL sources.
Documented API rules/source-reported mechanisms guide implementation; the TM8
resource tradeoff was a hypothesis. M4 local examples,M5/NAX,CUDA numbers,split-K,
MoE and quantization were rejected as evidence or mechanisms for this contract.

`single-launch-bytes-set-the-bandwidth-roofline=HELD` for measurement discipline:
logical payload and host walls do not prove DRAM bandwidth/headroom. Its B200
values are not transferred to M2. This draw does not isolate a new generalizable
hardware mechanism, so no recipe is padded or new runtime alternative added.

`external-objects.json` binds12 reused original fixtures and12 newly saved
full native/candidate precheck archives outside Git, with URI/hash/size/producer
and reproduction instructions. All8448 timed outputs were verified in memory;
their full-bit hashes/scalar judgments are retained, not separate timed binaries.
Source, generated MSL, launch observations, raw samples, analysis, quality commands
and semantic evidence remain under this run. Current source hashes match the
single committed candidate; raw original records remain unchanged.

Dispatch was2026-10-09T04:35:49Z. Fixed-draw start had
2079.428s until the40minute cutoff, satisfying
the required15minute allowance plus final20minute reserve. Prospective arithmetic
was8448*100ms=844.8s; prior4224call sum123.995840621s projected247.991681242s,
never a geometric headline multiplied by count. Collection finished
2026-10-09T04:46:39.802410+00:00, before the cutoff. Peak recorded MLX memory was
4698463496bytes. Source/model commands are closed, and required
worker stages are complete within the60minute hard cap.

Reproduction: use the committed source, prescribed venv/model, CUDA_VISIBLE_DEVICES=0
and `python -m orchestrate.lock_run --lock /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock -- python runs/asr-m2-op-head-tm8/evidence/collect.py`.
The collector refuses existing draw artifacts; do not resume/redraw this terminal
set. New experiment collection requires a separately registered destination and
contract. quality.py preserves exact fresh observation/gate/control/semantic argv.

The complete report was prepared privately. Finalization publishes this report,
runs canonical worker_handoff with stdout in worker-handoff.log, then runs the
current-state completion audit in one uninterrupted execution. Actual
**HANDOFF READY** and **completion-audit.json** are required before the final TUI
marker. Independent supervisor verification/archive remains separate; public
target qualification or source promotion is not claimed.

TASK-DONE asr-m2-op-head-tm8
