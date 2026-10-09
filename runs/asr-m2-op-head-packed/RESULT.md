---
slug: asr-m2-op-head-packed
verdict: FAIL
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: no output regression observed; local control FAIL
metric_name: complete_output_head_consumer_latency_ms
metric_before: 18.201950437500003
metric_after: 20.7204295
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=HELD
direction_id: asr-m2-op-head-packed
direction_outcome: TESTED_FAIL
direction_reason_code: VERIFIER_REJECTED
direction_reason: Numerical gate and control pass and successor semantic outputs are exact, but the canonical semantic directory retains the failed600-second receipt. Its required verifier cannot accept that path; artifacts are preserved under the no-move/no-delete rule. Terminal FAIL/incomplete custody report, no source admission.
direction_evidence: RESULT.md,runs/asr-m2-op-head-packed/evidence/analysis.json,runs/asr-m2-op-head-packed/evidence/collection-audit.json,runs/asr-m2-op-head-packed/evidence/execution.json,runs/asr-m2-op-head-packed/evidence/gate.log,runs/asr-m2-op-head-packed/semantic/receipt.json,runs/asr-m2-op-head-packed/semantic-r2/review.json
direction_reopen_trigger: A new manager-registered mechanism or prospectively justified apparatus; never redraw this fixed set unchanged. Any source admission requires a new complete-request task with qualified controls and independent confirmation.
summary: FAIL/incomplete canonical semantic delivery; completed8448-call draw fails AA and AB, numerical gate/control PASS, successor semantic collection complete with six identical outputs; preserve both receipts, source defaultOFF and archive_only.
---

Finished the bounded custody report on `a06248615d59e643efd41118e99bc308075c1b3f`, child of stock dispatch `5be0df6839ed6bceebcf290a5d40d73a1602598c`.
The numerical implementation is correct in the tested scope. Final disposition is **FAIL/incomplete, default OFF, archive_only** under the manager finish directive. The canonical semantic receipt remains failed; no full acceptance or verifier pass is claimed. The public engine remains
stock. No local or whole-request performance improvement is admitted.

Only the three authorized runtime paths are committed. Root RESULT.md and runs/**
remain uncommitted for supervisor verification and archive. Evidence below is
relative to `runs/asr-m2-op-head-packed/evidence/`; the failed canonical semantic attempt is in `../semantic/`, and the separate completed successor is in `../semantic-r2/`. No source was changed after the candidate commit.

## Memory, evidence, hypothesis, try, judge

Memory: read compiled contract before TASK; read philosophy/architecture, campaign
OBJECTIVE/PLAN/coverage, both prior head reports, manager packed-head review,
pinned native GEMV source, recipe index/EXPERIENCE and profiling guidance.
`consulted-campaign.json` binds read-time snapshots of mutable PLAN and coverage.
Prior failed head and TM8 controls remain unchanged. They confer no AA PASS here.

Actually queried Metal KernelWiki and retrieved msl-programming, msl-optimization,
msl-matrix and measurement with --follow-sources. Observed revision is
3187b040f81d98873446cd7e9a8e1ea919eb802a. Full text and source metadata are in
wiki/ and wiki-applicability.json. Address spaces, packed alignment, storage versus
accumulation precision and completed-wall measurement inform this implementation.
Documented and source-reported rules are distinguished from inferred mechanisms
and unpublished, locally measured M4/M5 examples. Those examples and newer MSL4.1
metadata are context, not M2 performance evidence. No Wiki or package was updated.

Evidence: prior complete native head pooled median was28.2159323125ms, with failed
control bands. Current96-call stock prerequisite ran3 warmups plus5 measured calls
for each real state before source edits. All full logits, selected scalars and
input bits were exact. Its pooled measured median is14.858146000ms;
all96 samples and per-state ranges are preserved. These complete host walls are
not pure GPU time. The large tied output projection is the selected consumer;
stable recoverable share, DRAM traffic, GPU-busy share and a causal limiter remain
unknown. Logical622329856 weight bytes do not establish bandwidth headroom.

Hypothesis: native TN4 scalar source loads might compile differently from one
explicit packed_ushort4 representation expanded through uint4<<16 and bit-cast
to float4. The native compiler may already emit equivalent instructions. Keep
stock BM8/BN1/SM1/SN32/TM4/TN4 and the same arithmetic. No speed sign was assumed.
Input eligibility checks add CPU work and completion of normalization; all of that
work stays inside the candidate complete-consumer interval.

Try: one source candidate, committed before candidate prechecks or timing. One
fixed draw, no pilot, alternate load variant, TM8 restoration, tuning sweep,
trimming, normalization, optional stopping, resumed draw or favorable repeat.
All12 prechecks and all8448 timed complete outputs are exact. The changed
whole-quartet validation arrangement is prospective and does not inherit control
qualification from any prior head, encoder or decoder draw.

Judge: local AA is FAIL, with11 failed state bands.
AB has10 failed upper state guards and is not qualified as a local gain.
Fresh numerical and corrupt-control checks pass. Successor semantic evidence is reviewed separately, but the canonical required semantic location retains its failed receipt. The operator result alone is STOP; unresolved canonical semantic delivery makes the terminal report FAIL/incomplete. No source enters the campaign lane here.

## Source and execution contract

Original Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,
original BF16, Apple M2/16GiB, MLX0.31.2 and the specified venv/checkpoint.
Lease remains CUDA_VISIBLE_DEVICES=0. Every device command holds the shared
metal-measure.lock; semantic collection owns its lock. No nested locks, parallel
model jobs, package changes, system tuning, unrelated-app termination or remote
mutation occurred. High host load was observed; it is not assigned as a cause.

The kernel keeps32rows/group,4748groups,1215488threads, TG256,16 K128 blocks,
four sequential FP32 multiply-add terms, shuffle16/8/4/2/1 and final BF16 rounding.
No vector dot reduction or reassociation is authored. Maximum logical accesses are
weight311164927 and input2047, within signed32 bounds. Packed words require2-byte
alignment and consume8bytes per load. The installed BF16 header and compiled
static assertions establish2-byte storage and packed size/alignment.
`generated.metal` shows device BF16 input/weight pointers; no address-space cast
crosses domains. `access-proof.json` retains the bounds and logical byte counts.

Construction preserves all707 parameter owners and values, including the tied
embedding. It creates one kernel object and no persistent tensor, packed weight
copy or table. Same-itemsize CPU views expose actual layout without a numeric cast
or contiguous copy. Unsupported shape/dtype/weight owner/layout or input stride
uses native MLX. Public construction does not bind the candidate.

The original last-row normalization, complete vocabulary projection, indexing,
argmax/item and synchronization remain. Candidate layout checks complete the
normalized input before launch; this extra completion/CPU cost is measured.
A single4-int geometry output allocates16bytes per invocation inside candidate
scope. Untimed evaluated output records show [256,8,2,2], representing threadgroup
width, SIMD groups, BF16 bytes and packed alignment bytes. The32 retained logits
use9723904 logical bytes before allocator effects; diagnostic output work and
allocation are not omitted from the candidate path.

Source preparation/load took4.838621s.
The first candidate call with compilation and completion took
1.983121s, separately from warm timing.
Active model memory after preparation was4076133640bytes;
peak then was4698463496bytes. Final collection peak is retained in
local-terminal.json. These are MLX allocator observations, not total process RSS.

`execution.json` separately observes one complete official suite:6prefill plus
129decode selected MSL calls, one kernel construction, full151936 logits and scalar
for each call, fresh request KV and28 expected cache offsets per step. All135 full
arrays and geometry records have external URI/hash/size/producer manifests.
execution-custody.json binds the top-level observer as well as its serialization
helper. All135 predictions equal archived stock predictions.
The CPU binary audit reads all of them, verifies finite BF16 values and recomputes
argmax. API calls and evaluated geometry are observed. Physical dispatch counts,
vector memory instructions, register residency, spills and DRAM traffic are unknown.

## Exact fixtures and completed measurement

Reused12 stock captures only after source, model, suite, official trajectory,
audio/prompt, producer, URI/hash/size and layout verification. Original state order
and input bits remain. Restored hidden views retain original [1,1,2048] strides
and offset. New backing has zero filler in unconsumed prefix storage; this is not
original-backing residency. The accessed2048 BF16 values and all original logits
are exact. Before/after checks preserve input bits, strides and pointers.
All707 original parameter owners remain unchanged. No frozen answer was regenerated.

One resident model serves both labels with the same original weights. AA runs
native/native; AB runs native/committed packed consumer. Each state has AA then AB,
4 ABBA warmup arms,10 alternating ABBA/BAAB quartets,8 interleaved cycles per
quartet and4positions per cycle. Each arm is the arithmetic mean of8 full calls.
Total8448calls =7680measured +768warmup,1056arm means. Every interval creates a
fresh graph and completes the entire consumer. All32 outputs remain alive through
the quartet. Full CPU comparison, hashing, serialization and logging follow all32
intervals. Matching hashes are bound to actual full-byte comparisons and saved
external precheck arrays. No already-materialized output is timed.

For each state/quartet, contrast is mean(log B arm means) minus mean(log A arm
means). Average equally over12states for each quartet. Use n10,df9 and
`t=1.8331129326536335`, sample SD and mean +/- t*SD/sqrt10. State ratios use
medians of all20 measured arm means per label. AA needs interval containing zero,
aggregate B/A in [1/1.03,1.03], and every state in that band. AB additionally needs
upper95log<0 and every state B/A<=1.03. No positive effect-size floor is applied.

| Series | Mean log B/A | Aggregate B/A | 90% log interval | Decision |
|---|---:|---:|---|---|
| Native AA | 0.000047047500 | 1.000047048607 | [-0.045759088555600284, 0.04585318355518806] | FAIL |
| Native/packed AB | 0.151773591220 | 1.163896690169 | [0.07741791157619361, 0.2261292708643729] | not qualified as a local gain |

Pooled measured AB arm medians are **18.201950438 -> 20.720429500ms**.
They populate the report's descriptive before/after fields, not an E2E metric or
an alternative acceptance statistic. Arithmetic sum of all timed calls is
337.873119s. The full collection and schedule audit retains
all rows, recomputes every eight-call mean and checks each full-output binding.

| State | AA median B/A | AA band | Native AB median ms | Packed AB median ms | AB median B/A | AB upper guard |
|---|---:|---|---:|---:|---:|---|
| qwen-zh-prefill | 0.970357001 | FAIL | 14.943737 | 20.848529 | 1.395134879 | FAIL |
| qwen-zh-firstdecode | 1.533610342 | FAIL | 67.926477 | 106.774081 | 1.571906657 | FAIL |
| funasr-zh-prefill | 0.869983439 | FAIL | 12.632437 | 13.027888 | 1.031304385 | FAIL |
| funasr-zh-firstdecode | 1.129940658 | FAIL | 18.880919 | 20.413289 | 1.081159700 | FAIL |
| wenet-aishell-zh-prefill | 0.969944398 | FAIL | 19.000024 | 20.720430 | 1.090547572 | FAIL |
| wenet-aishell-zh-firstdecode | 1.044104095 | FAIL | 15.864245 | 16.273216 | 1.025779442 | PASS |
| qwen-en-prefill | 0.885358138 | FAIL | 31.942229 | 31.356901 | 0.981675420 | PASS |
| qwen-en-firstdecode | 0.720865274 | FAIL | 31.735656 | 53.238651 | 1.677565789 | FAIL |
| whisper-jfk-en-prefill | 1.165824957 | FAIL | 20.079016 | 33.238922 | 1.655405949 | FAIL |
| whisper-jfk-en-firstdecode | 0.856415061 | FAIL | 16.254375 | 17.339890 | 1.066782958 | FAIL |
| wenet-librispeech-en-prefill | 1.001959592 | PASS | 15.548724 | 23.739120 | 1.526756782 | FAIL |
| wenet-librispeech-en-firstdecode | 0.881822973 | FAIL | 11.415888 | 11.958315 | 1.047515094 | FAIL |

## Fresh quality and full semantic review

Exact registered candidate gate prints GATE PASS. Separate --control corrupts
actual model predictions and prints CONTROL PASS. Archived exact-stock quality was134/135; fresh candidate quality is134/135 (99.259259percent), with zh27/27 and en107/108. Corrupt actual predictions score0/135. Both full receipts identify the
same committed source. The unchanged gate is the numerical authority; local
bit-exact output checks do not replace it. Gate quality and correctness do not
qualify request performance. No request timing comparison was authorized here.

The first canonical semantic worker reached its600-second timeout after one saved
answer. Its failed receipt and all partial files remain byte-exact under
semantic-failed-600s/, bound by semantic-failed-attempt.json. The original failed directory also remains intact. A separate
1500-second-bounded successor uses the same commit, originals and generation
settings. The fixed timing draw was never repeated. No successor files replace
the failed canonical attempt. verify.sh fixes its output path to runs/<slug>/semantic;
that path still has status failed. Changing acceptance machinery or moving/deleting
these orchestrator-owned artifacts is outside this finish directive. Missing evidence
is an accepted receipt at the canonical path, not a numerical mismatch. The actual canonical --check-review exits1 with `SEMANTIC EVIDENCE REJECTED: collection must have a completed receipt`; see semantic-canonical-check.log and semantic-canonical-check-command.json. The completed successor review prints `SEMANTIC REVIEW ACCEPTED` in semantic-r2-check.log. Both exact
paths, receipts and source bindings remain available for manager-owned recovery.

Canonical semantic collection uses this campaign's frozen public originals and
this final commit. The named reviewer read all six complete text/raw/token/stopping
pairs. The successor --check-review result is retained in semantic-r2-check.log; it does not override the failed receipt at the canonical path. The official
teacher-forced trajectory is separate from free-running semantic outputs.
The review judges introduced regression, not independent truth of the ASR original.

- qwen-zh: identical. Both full utterances preserve 甚至 and 几乎, including the near-stagnation qualification on transactions. There is no added absolute halt, omission or altered ending. Original excerpt: 甚至出现交易几乎停滞的情况。 Candidate excerpt: 甚至出现交易几乎停滞的情况。

- funasr-zh: identical. Both full utterances invite the audience to experience the speech recognition model introduced by 达摩院. The named institution, invitation and model type are unchanged. Original excerpt: 欢迎大家来体验达摩院推出的语音识别模型。 Candidate excerpt: 欢迎大家来体验达摩院推出的语音识别模型。

- wenet-aishell-zh: identical. Both outputs preserve the exact attribution fragment 广州市房地产中介协会分析. The original fragment remains a fragment; the candidate adds no claim or new truncation. Original excerpt: 广州市房地产中介协会分析。 Candidate excerpt: 广州市房地产中介协会分析。

- qwen-en: identical. Both complete transcripts preserve the initial acknowledgments, the artist not yet being that big, the limited success of solo music and later success writing for other people. All negations and time relationships remain. The original awkward but and is unchanged; both greedy outputs have46tokens and EOS. Original excerpt: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. Candidate excerpt: Uh huh. Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people.

- whisper-jfk-en: identical. Both full sentences retain the address to fellow Americans and both halves of the contrast between what the country can do for the listener and what the listener can do for the country. Negation and ending are unchanged. Original excerpt: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. Candidate excerpt: And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.

- wenet-librispeech-en: identical. Both full sentences preserve the first great sorrow and distinguish the cotton loss from the fantasy, hopes and dreams built around it. The contrast, nouns and final clause are complete and unchanged. Original excerpt: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it. Candidate excerpt: It was the first great sorrow of his life. It was not so much the loss of the cotton itself, but the fantasy, the hopes, the dreams built around it.

## Recipe disposition and finish

single-launch-bytes-set-the-bandwidth-roofline=HELD for measurement discipline.
Its recommendation prevented treating logical weight bytes divided by host time
as measured DRAM bandwidth or importing B200 transfer-size ceilings onto M2.
No general hardware lesson or causal instruction result follows from this one
apparatus, so no duplicate recipe is drafted. This is not hardware saturation.

Stock public runtime remains selected. Reopening requires a new manager-registered
mechanism or evidence-backed prospective apparatus; do not repeat this fixed draw
unchanged. A complete-request admission task with qualified controls and independent
confirmation is required before source adoption. The worker does not self-dispatch.

The complete failure report and custody audit were prepared privately. finish_incomplete.py uses
the existing campaign state lock for CPU-only publication, canonical worker_handoff,
actual worker-handoff.log and completion-audit.json. The final audit distinguishes completed measurements and numerical quality from the missing canonical semantic acceptance. HANDOFF READY is a custody check, not a quality pass. It binds source, preserved evidence, uncommitted artifact boundary and the actual handoff output. No model command or campaign CLI runs inside that critical section.

TASK-DONE asr-m2-op-head-packed
