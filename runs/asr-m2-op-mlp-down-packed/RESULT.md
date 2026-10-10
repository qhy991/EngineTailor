---
slug: asr-m2-op-mlp-down-packed
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: none observed in the fixed quality scope; local AA and AB fail
metric_name: complete_mlp_consumer_latency_ms
metric_before: 2.4071840911863336
metric_after: 2.478530811059933
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-op-mlp-down-packed
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The single packed-load down candidate is correct on the fixed tested scope, but AA fails 11 state bands and AB fails its directional criterion and 9 state guards. Mandatory archive-only defaultOFF STOP; request gain remains unknown.
direction_evidence: runs/asr-m2-op-mlp-down-packed/evidence/pre-handoff-audit.json,runs/asr-m2-op-mlp-down-packed/evidence/analysis.json,runs/asr-m2-op-mlp-down-packed/evidence/collection-audit.json,runs/asr-m2-op-mlp-down-packed/evidence/custody-audit.json,runs/asr-m2-op-mlp-down-packed/evidence/execution.json,runs/asr-m2-op-mlp-down-packed/evidence/gate.log,runs/asr-m2-op-mlp-down-packed/evidence/control.log,runs/asr-m2-op-mlp-down-packed/evidence/semantic-check.log,runs/asr-m2-op-mlp-down-packed/semantic/review.json
direction_reopen_trigger: A new manager-registered task needs concrete changed implementation or measurement evidence, qualified controls and separate full-request admission with independent confirmation. Never redraw this fixed set unchanged.
summary: One committed down-only MSL mechanism; 18 exact filters and 12672 exact complete MLP calls; 3612 evaluated selected down outputs; gate/control/canonical semantic review PASS; no admitted performance gain.
---

Completed the bounded experiment on `9a02417be61951033ac5f2fd796d0ced54d60942`, a child of immutable stock
`5be0df6839ed6bceebcf290a5d40d73a1602598c`. The implementation is correct for the tested contract. The required
verdict is **STOP, default OFF, archive_only**. A/A is unqualified and A/B does not
meet its fixed conditions. No local speed gain, causal slowdown, request gain,
source promotion, hardware optimum or scientific saturation is claimed.

Only the three authorized runtime files are committed. RESULT.md and runs/**
remain uncommitted for the supervisor. Evidence paths below are relative to
`runs/asr-m2-op-mlp-down-packed/evidence/`, except the canonical `../semantic/` directory.

## Memory, evidence, hypothesis, try, judge

Memory: read the compiled contract first, TASK, philosophy, architecture, campaign
OBJECTIVE/PLAN/coverage/third replan and manager down review. Consulted historical
MLP, packed-head and head-receipt reports, provenance and exact a062 source. Old
e696 fused gate/up and activation while leaving down native; it was not restored.
Old a062 timing and its historical FAIL remain unchanged. Its independently
qualified source does not transfer speed or repair the old worker-handoff gap.
The prior-run reminder that green gates do not establish delivery is implemented
by the actual locked finalizer and receipts. Mutable campaign files have read-time
hashes in consulted-campaign.json, not invented immutable identities.

Evidence: 18 original stock cases at layers 0/13/27 passed source/model/suite,
official-trajectory, producer and external-object binding checks. Original complete
MLP replay and newly captured real down inputs precede candidate edits. All 144
native prerequisite calls, three warmups plus five measurements per state, are
exact with unchanged input. Their pooled measured median is 1.610667 ms,
range [1.319833, 3.507417] ms. These are complete host-observed MLP walls,
not down-only latency or additive recoverable request headroom. The historical
1.464583..1.481625 ms full-MLP envelope remains historical diagnostic context.

Hypothesis: explicit packed ushort4 reads and exact BF16 expansion may change
code generation compared with native scalar source loads. Native compilation may
already emit equivalent instructions. Down logically reads 25,165,824 weight
bytes per layer; neither this size nor a vendor bandwidth number proves headroom.

Try: adapted only the a062 down shape/native mapping and committed before candidate
filters or sampling. No second geometry, alternate load, old producer, graph,
weight pack, precision change, sweep or new runtime dependency was added. The one
fixed set ran to completion without redraw, trimming, normalization, resumption,
threshold changes or optional stopping.

Judge: all 18 full-consumer and direct-down filters pass bit-exact comparison,
as do all 12,672 timed/warmup full outputs. A/A fails 11 state bands; A/B fails the
directional criterion and nine state guards. Quality passes below. These results
support a finished archive-only STOP and no performance admission.

## Implementation and execution boundary

Target is Qwen/Qwen3-ASR-1.7B revision d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,
original BF16, Apple M2 applegpu_g14g with 17,179,869,184 bytes unified memory,
macOS 15.7.3, MLX 0.31.2, Torch 2.12.1, Transformers 4.57.6 and qwen-asr 0.0.6.
The prescribed venv and model directory are recorded in environment.json.
Every device command used lease CUDA_VISIBLE_DEVICES=0 and the existing Metal
lock. Semantic collection owns its lock. No package, Wiki, system, oracle, suite,
original answer or unrelated process was changed.

Only explicit candidate construction installs one shared kernel callable on the
28 original MLPs. B1/M1 BF16 input [1,1,2048] selects it. Public construction and
other regimes use the original return expression. AST proof confirms original
gate/up, existing compiled SiLU, multiplication and their BF16 seams are unchanged.
The kernel receives each layer's original [2048,6144] down weight. A is the original
stock TextMLP method extracted from immutable Git AST, bound to the same resident
model and parameter owners. All 707 owners, pointers, shapes, dtypes, layouts and
value hashes match before and after the draw.

Native mapping is BM4/BN1/SM1/SN32/TM4/TN4, TG128, 16 rows/group, 128 groups,
grid (16384,1,1), 48 K128 blocks. Every lane accumulates four sequential FP32
terms per block; shuffle-down 16/8/4/2/1 precedes final BF16 rounding. Access proof
covers all 2048 rows and 6144 columns, maximum weight index 12,582,911 and input
index 6,143, within signed 32-bit indexing. The a062 packed load/uint4 shift/bit-cast
expansion and MIT/Apple attribution are preserved. Generated pointers are device
BF16 pointers. No vector dot, reassociation, split-K or half accumulator was added.

The real down inputs have strides [6144,6144,1] and weights [6144,1]. Observed
logical pointers satisfy two-byte packed alignment. layout-boundary.md defines
zero offset as the exported tensor's logical origin, not an unobserved allocator
base offset. The selected ensure_row_contiguous=True boundary retains native
handling and any copy cost inside the complete MLP. Pinned custom_kernel.cpp
347..359 reports unchanged row-contiguous inputs and otherwise same-stream copies.
All observed inputs are eligible for the no-copy branch; physical copies were not
counted. No CPU/DLPack probe, eval or scalar readback occurs between MLP operations.

The evaluated sibling record is exactly [128,4,2,2], one four-int output per call.
Its 16-byte allocation and write are part of candidate work. It shares the custom
primitive with the consumed full output. One kernel object preparation took
9.525375 ms in the untimed observer and added zero active
MLX array bytes at that point. There is no persistent private tensor, packed
weight, cached intermediate or owner replacement. Preparation excludes later JIT.
The draw retains 32 complete outputs, 131,072 logical bytes, through each quartet.
Peak allocator memory was 4698463496 bytes; active memory at the
reported endpoints was 4076207368 bytes. Cache occupancy is
recorded separately. These allocator counters are not RSS, DRAM traffic or a
physical instruction/dispatch count.

## Complete comparison and fixed statistics

Each of the 18 frozen states runs AA then AB. Each series uses four ABBA warmup
arms followed by ten alternating ABBA/BAAB quartets. Positions 0/1/2/3 run once
per cycle for eight cycles. Each arm mean contains eight calls. All 32 outputs
stay alive through the quartet; full-byte comparisons, input checks, hashes and
log writes occur only after all intervals. Timing includes fresh full graph
construction, original gate/up/activation/multiply, selected down, complete output
evaluation and synchronization. No down input is cached outside those calls.

The complete set has 12,672 calls, comprising 11,520 measured and 1,152 warmup calls,
and 1,584 arm means. raw.jsonl and arms.jsonl retain every state/label/index/cycle/
position/source and validation. Native/candidate precheck arrays are external;
every timed output was actually byte-compared and its hash bound to those complete
arrays. CPU analysis independently reconstructs the exact schedule and arm means.

For each state and quartet, the statistic is mean(log B arm means) minus
mean(log A arm means). Each quartet weights all 18 states equally. The interval
uses n=10, df=9, t=1.8331129326536335 and sample SD/sqrt(10). Each state ratio uses
all 20 measured arm means per label in the same geometric/log metric. No positive
effect-size floor is imposed.

| Series | Aggregate A ms | Aggregate B ms | B/A | 90% log interval | Result |
|---|---:|---:|---:|---|---|
| AA | 2.332394279 | 2.395141644 | 1.026902555 | [-0.007016389, 0.060110475] | FAIL, 11 state bands |
| AB | 2.407184091 | 2.478530811 | 1.029639079 | [-0.012705605, 0.071122269] | FAIL, AA prerequisite, upper95log and 9 state guards |

The A/A interval includes zero and its aggregate ratio is inside the 3% band,
but every state must also pass. A/B upper95log=0.071122269 is positive.
Its point estimate is descriptive only. Host-before.txt retains observed high load;
that observation does not establish a thermal, scheduling or other causal limiter.
No whole-request speed was measured under this operator contract.

| State | AA B/A | AB A ms | AB B ms | AB B/A |
|---|---:|---:|---:|---:|
| funasr-zh-L0 | 1.084196 | 1.378815 | 1.353977 | 0.981986 |
| funasr-zh-L13 | 1.017678 | 2.021653 | 1.953345 | 0.966212 |
| funasr-zh-L27 | 0.972933 | 2.050406 | 1.905648 | 0.929400 |
| qwen-en-L0 | 0.950501 | 2.455060 | 2.716438 | 1.106465 |
| qwen-en-L13 | 0.939681 | 3.973844 | 4.560315 | 1.147583 |
| qwen-en-L27 | 1.072049 | 1.957238 | 1.884966 | 0.963075 |
| qwen-zh-L0 | 0.981519 | 2.656968 | 2.914631 | 1.096976 |
| qwen-zh-L13 | 1.006033 | 2.058711 | 2.015606 | 0.979062 |
| qwen-zh-L27 | 1.174744 | 2.237994 | 2.197079 | 0.981718 |
| wenet-aishell-zh-L0 | 1.081310 | 2.480151 | 2.625064 | 1.058429 |
| wenet-aishell-zh-L13 | 0.981641 | 2.162023 | 2.352151 | 1.087940 |
| wenet-aishell-zh-L27 | 0.837990 | 2.484757 | 2.362146 | 0.950655 |
| wenet-librispeech-en-L0 | 1.161227 | 2.477178 | 2.194841 | 0.886025 |
| wenet-librispeech-en-L13 | 1.009814 | 2.567054 | 2.675010 | 1.042054 |
| wenet-librispeech-en-L27 | 1.013059 | 3.989157 | 4.095735 | 1.026717 |
| whisper-jfk-en-L0 | 1.233160 | 3.493721 | 3.789858 | 1.084763 |
| whisper-jfk-en-L13 | 0.925819 | 1.998646 | 2.434092 | 1.217870 |
| whisper-jfk-en-L27 | 1.121096 | 2.335812 | 2.535127 | 1.085330 |

## Full-model quality and selected work

The separate untimed official suite retained 3,612 complete evaluated selected
down outputs, all geometry records and 168 native prefill calls. The observer
proves the complete MLP returns the same selected output objects. DOT dependencies
connect the original producer to CustomKernel; committed source/callable identity
is recorded separately because DOT does not print the kernel's name. The saved
arrays and source dependency audit passed. API output counts do not prove physical
dispatch count or packed vector machine instructions.

Fresh registered gate prints GATE PASS: 134/135 top-1 agreement, 99.259259%,
Chinese 27/27 and English 107/108. The same qwen-en step-0 mismatch exists in the
stock reference result; no oracle change was made. Separate corrupt control
prints CONTROL PASS and rejects 0/135 matched corrupted predictions. Smoke passes
before and after the source edit and at finish; source guard passes.

One canonical semantic collection used the exact final commit, frozen campaign
originals, six real zh3/en3 clips, supplied language, empty context, greedy max256,
EOS151643/151645 and fresh KV. Its initial timeout was 1500 seconds. No successor
directory or frozen-answer replacement was used. I read all six complete text,
raw-text, token-ID and stopping pairs and recorded a named case-specific review.
The trusted canonical --check-review prints SEMANTIC REVIEW ACCEPTED. Complete
pairs, the immutable receipt and review are in ../semantic/; semantic-review-notes.md
records the human-readable review. This judgment addresses introduced regression,
not independent transcription truth. Numerical verification remains separate.

## Knowledge, limitations and delivery

Actually queried the installed Metal KernelWiki and retrieved msl-programming,
msl-optimization, gemm-moe, mlx-swiglu and measurement with --follow-sources.
Observed revision is reviewed 3187b040f81d98873446cd7e9a8e1ea919eb802a. Full commands,
outputs, source IDs, versions, evidence classes and M2 applicability are retained
in wiki/ and wiki-applicability.json. Address-space/alignment rules and pinned
MLX 0.31.2 source inform the implementation. Existing compiled SiLU and BF16 seams
remain unchanged. MSL 4.1/newer API metadata, unpublished M4 primitive results and
M5 capabilities provide no M2 speed claim. No external unpublished run was replayed.

single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE to quantitative M2
headroom. Its measurement warning is followed: no B200 transfer-size curve or
vendor peak is imported. Failed control and the absence of physical profiling
leave the cause of timing differences unknown. Existing guidance covers this
result; no unsupported new recipe or runtime integration is proposed.

The 60 external tensor objects total 15552012 bytes and have verified
URI/hash/size/source/producer/reproduction bindings. Binary data stays outside Git.
Reproduction and CPU audits are documented in reproduction.md. Initial CPU tool
errors are preserved: guard --help was interpreted as a branch; a later correct
branch invocation passed. An inefficient first CPU analysis was stopped and its
immutable HEAD lookup cached. The first custody audit expected a DOT name that
MLX does not emit; it now checks actual labels with separate source proof. None
changed source, samples, statistics, thresholds or model observations.

Source and fixed collection finished at 2026-10-09T11:06:35.666006+00:00, before dispatch+50
minutes. Full thirty-minute sampling allowance fit when sampling began. The
canonical quality/report/handoff phase stays inside the original ninety-minute
cap. Source and experiments are finished before terminal publication.

The CPU finalizer holds the existing campaign .state.lock. It publishes all
pre-handoff/direction evidence, then RESULT, invokes actual canonical worker_handoff
and captures stdout, then writes completion-audit.json with the real exit code,
receipt and remaining requirements. The direction evidence list cites only paths
that already exist when RESULT is published. worker-handoff.log and the final
audit distinguish completed custody from performance admission. The supervisor
still owns independent verification and archival; this report does not claim those
later actions have already run.

TASK-DONE asr-m2-op-mlp-down-packed
