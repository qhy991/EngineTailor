---
slug: asr-m2-op-mlp-residual
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: no quality regression; complete operator latency increased by 0.8242 percent in this fixed draw
metric_name: complete_post_attention_mlp_residual_latency_ms
metric_before: 1.1709520156606368
metric_after: 1.1806025659821087
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-op-mlp-residual
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The native scalar down/residual candidate is correct on the fixed tested scope. AA passes, but AB upper95log is positive at 0.010831397102876686; the local gain criterion fails. Mandatory defaultOFF archive_only STOP.
direction_evidence: runs/asr-m2-op-mlp-residual/evidence/pre-handoff-audit.json,runs/asr-m2-op-mlp-residual/evidence/analysis.json,runs/asr-m2-op-mlp-residual/evidence/collection-audit.json,runs/asr-m2-op-mlp-residual/evidence/custody-audit.json,runs/asr-m2-op-mlp-residual/evidence/execution.json,runs/asr-m2-op-mlp-residual/evidence/source-dependency-proof.json,runs/asr-m2-op-mlp-residual/evidence/gate.log,runs/asr-m2-op-mlp-residual/evidence/control.log,runs/asr-m2-op-mlp-residual/evidence/semantic-check.log,runs/asr-m2-op-mlp-residual/semantic/review.json
direction_reopen_trigger: A new manager-registered task requires concrete changed implementation or workload evidence and its own fixed controls. Never redraw this completed set unchanged; request admission requires a separate end-to-end task.
summary: One committed residual epilogue;18exact states and12672exact full-consumer calls;AA PASS,AB no gain;3612 evaluated selected outputs;gate/control/canonical semantic review PASS;STOP.
---

Completed the bounded experiment on `91276a79bece3b6371661e8574b876bbc10ed25f`, a child of immutable stock
`5be0df6839ed6bceebcf290a5d40d73a1602598c`. The implementation is correct for the tested contract. The result is
STOP, default OFF, archive_only. A/A qualifies, but A/B fails the gain criterion.
The measured complete-consumer latency increases by 0.824163% in this
fixed local draw. No request speed, physical bottleneck cause, hardware optimum,
source adoption or scientific closure is claimed.

Only the three authorized source files are committed. RESULT and runs remain
uncommitted for the supervisor. Paths below are relative to
`runs/asr-m2-op-mlp-residual/evidence/`, except the canonical `../semantic/` directory.

## Memory, evidence, hypothesis, try, judge

Memory: read the compiled contract first, TASK, philosophy, architecture, campaign
OBJECTIVE/PLAN/coverage, manager residual review and down-packed terminal audit.
The previous 9a02417b packed-down result and failed control remain unchanged.
Reused its indexing scaffold with native scalar loads; its packed reader and old
fused gate/up producer are excluded. Actual Wiki query and five required pages
with source metadata are in wiki/. The reviewed and observed Wiki revision is
3187b040f81d98873446cd7e9a8e1ea919eb802a. Mutable manager documents have read-time
hashes in consulted-campaign.json. Prior completion guidance informed the actual
handoff sequence, not an assumption that a report establishes delivery.

Evidence: capture.py observed fresh actual stock post-attention residual h,
normalized input,6144-wide down input and complete final output for the first decode
of each official case at layers 0, 13, 27. Capture order is funasr-zh,qwen-en,qwen-zh,
wenet-aishell-zh,wenet-librispeech-en,whisper-jfk-en and ascending layers. Actual
stock methods compute every captured tensor. All hooks are removed before timing.
The 144 native prerequisite calls pass full BF16 byte equality and unchanged h.
Their pooled measured median is 1.1501875 ms, range
[1.084208,1.465666]ms. This is the complete
norm+MLP+residual boundary. It does not isolate residual cost or prove recoverable
request headroom. All 707 original parameter owners, pointers, values, shapes,
dtypes and layouts remain unchanged within the baseline and comparison runs.

Hypothesis: fusing the residual into native-mapped down GEMV may save separate
add work or submission while preserving both BF16 rounding boundaries. Custom
kernel/dispatch/resource costs may offset that saving. Neither logical weight
bytes nor fewer source operations establish physical instructions or bandwidth.

Try: committed one source mechanism before exact candidate filters and sampling.
One original resident model owns both labels. The single fixed 12672-call collection
ran once to completion, without a pilot, redraw, trimming, normalization, resumed
partial set, changed count/threshold or alternate geometry.

Judge: all 18 complete/direct filters and all 12672 full outputs are exact and finite.
A/A passes the interval, aggregate band and every state band. A/B has a positive
upper95log, so the gain rule fails. Full quality passes below. The task mandates
STOP/defaultOFF/archive_only regardless of any local promise. No new recipe is
justified: the measured result lacks a new generalizable hardware mechanism.

## Implementation, layouts and selected execution

The fixed target is original BF16 Qwen/Qwen3-ASR-1.7B revision
d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec on Apple M2 applegpu_g14g with 17179869184 bytes
unified memory, macOS 15.7.3, MLX 0.31.2, Torch 2.12.1, Transformers 4.57.6,qwen-asr 0.0.6.
The prescribed venv, model directory, lease 0 and shared Metal lock are recorded
in environment.json. No package, Wiki, system, oracle, suite, frozen original,
unrelated process or acceptance machinery changed.

Engine public remains stock. Explicit candidate construction installs one shared
callable on the 28 original MLPs. Only BF16 B1/M1 [1,1,2048] selects the fused result.
The real residual passes through TextDecoderLayer to TextMLP. The layer directly
returns the selected fused result. Public, native prefill and other shapes retain
the original expression. Source AST checks prove unchanged attention/KV, norm
construction, gate/up, existing compiled SiLU and multiply. The original down
weight [2048,6144] is passed on each call. There is no weight pack, private table,
persistent intermediate, owner replacement, added graph or normalization fusion.

Mapping is BM4/BN1/SM1/SN32/TM4/TN4,TG128,16 rows/group,128 groups,
grid16384 threads and48K128blocks. Scalar BF16 loads and FP32 conversions retain
four sequential terms per lane, shuffle16/8/4/2/1, then BF16 down rounding.
The epilogue adds real residual first to that rounded down value and rounds again
to BF16. access-proof.json covers all rows/columns and signed32 bounds:
maximum weight12582911,activation6143,residual2047. No reassociation, vector dot,
split-K, half accumulation, packed reader, geometry sweep or alternative exists.
MIT/Apple source attribution and exact native source hashes are retained.

A uses the immutable stock layer return and stock MLP extracted from Git AST,
with the same resident norm and original parameter owners. B uses the exact
committed post-attention branch and selected MLP. Both construct a fresh complete
graph on every timed call, including norm, gate/up, SiLU, multiply, down, residual,
full evaluation and synchronization. Attention/KV precede and are outside this
boundary. No down input or norm result is cached outside timing.

Actual residual/input layouts are contiguous [2048,2048,1] and [6144,6144,1];
weights are [6144,1]. ensure_row_contiguous=True applies to all three kernel inputs,
with handling/copy costs inside the complete call. layout-boundary.md distinguishes
observed logical origin/pointer alignment from unknown backing-base offset.
No CPU DLPack probe, eval or scalar readback occurs between model operations.
No profiler counted copies or physical memory traffic.

The one 4-int evaluated geometry record is [128,4,2,2]. Its allocation and work
remain inside candidate timing. The observer measured one kernel-object setup at
2.515084 ms with zero added active array bytes at that point; later JIT is excluded.
Thirty-two full outputs remain live per quartet,131072 logical bytes. Peak allocator
memory is 4698463496 bytes; endpoint active memory is
4076207368 bytes. These counters are not RSS or DRAM traffic.

The separate official-suite observer retains all 3612 complete evaluated selected
outputs and their geometry, with 168 native prefill layer calls. It verifies that
the actual residual seen by norm is the same object consumed by the fused kernel,
and that each decoder layer returns the exact selected fused output object with
no second add. execution.json, external NPZ arrays, generated.metal, callable source
and DOT dependencies bind that execution. API counts do not prove machine instruction
counts, register residency, occupancy or physical launch count.

## Fixed statistics

Each state runs AA then AB. Every series has 4 ABBA warmup arms and 10 alternating
ABBA/BAAB quartets. Positions 0/1/2/3 run once per cycle for 8 cycles. Each arm mean
contains 8 calls. All 32 outputs stay live until the quartet ends; full-byte validation,
hashing, serialization and logging are deferred until all 32 intervals finish.
Total 12672 calls comprise 11520 measured, 1152 warmup and 1584 arm means.
raw.jsonl and arms.jsonl retain every index, state, series, quartet, cycle,
position, label, source, output hash and unchanged-input check. The CPU audit
reconstructs the schedule, means and binding to actual retained precheck arrays.

For each state/quartet use mean(log B arm means)-mean(log A arm means), then
average equally across 18 states. The interval uses n=10, df=9, t=1.8331129326536335
and sample SD/sqrt(10). State ratios use all 20 measured arm means per label.
No minimum positive effect size is imposed.

| Series | Aggregate A ms | Aggregate B ms | B/A | 90% log interval | Result |
|---|---:|---:|---:|---|---|
| AA | 1.165986827 | 1.166843174 | 1.000734440 | [-0.003367181,0.004835521] | PASS; all 18 state bands pass |
| AB | 1.170952016 | 1.180602566 | 1.008241627 | [0.005584304,0.010831397] | No gain; all 18 upper guards pass |

A/B upper95log=0.010831397102876686 is positive. The fixed set measures a small
local latency increase; no physical cause is established. The unchanged native
producer and all original weight work remain inside the timed consumer. Their
separate wall shares were not measured here. Host load is retained in host-before.txt and does
not prove a thermal or scheduling cause. No complete-request gain was measured.

| State | AA B/A | AB A ms | AB B ms | AB B/A |
|---|---:|---:|---:|---:|
| funasr-zh-L0 | 1.006277 | 1.297901 | 1.317048 | 1.014752 |
| funasr-zh-L13 | 1.000300 | 1.186558 | 1.205528 | 1.015988 |
| funasr-zh-L27 | 0.995883 | 1.157413 | 1.157958 | 1.000470 |
| qwen-en-L0 | 1.011879 | 1.154335 | 1.164512 | 1.008817 |
| qwen-en-L13 | 0.997511 | 1.138891 | 1.146310 | 1.006515 |
| qwen-en-L27 | 0.985914 | 1.155801 | 1.174355 | 1.016054 |
| qwen-zh-L0 | 0.988701 | 1.152949 | 1.169315 | 1.014196 |
| qwen-zh-L13 | 1.001073 | 1.168345 | 1.200667 | 1.027665 |
| qwen-zh-L27 | 1.009772 | 1.148077 | 1.156795 | 1.007594 |
| wenet-aishell-zh-L0 | 0.996994 | 1.147218 | 1.157951 | 1.009355 |
| wenet-aishell-zh-L13 | 1.017114 | 1.171797 | 1.182282 | 1.008948 |
| wenet-aishell-zh-L27 | 0.985407 | 1.165878 | 1.181890 | 1.013734 |
| wenet-librispeech-en-L0 | 1.003245 | 1.144325 | 1.148005 | 1.003216 |
| wenet-librispeech-en-L13 | 1.005621 | 1.146285 | 1.151914 | 1.004910 |
| wenet-librispeech-en-L27 | 0.994482 | 1.181394 | 1.184838 | 1.002915 |
| whisper-jfk-en-L0 | 1.005431 | 1.166101 | 1.168188 | 1.001790 |
| whisper-jfk-en-L13 | 1.004263 | 1.205215 | 1.174661 | 0.974648 |
| whisper-jfk-en-L27 | 1.003987 | 1.197974 | 1.219279 | 1.017784 |

## Quality, evidence limits and custody

Fresh registered GATE PASS has 134/135 top-1 matches,99.259259%, with Chinese 27/27
and English 107/108. qwen-en step 0 is the sole mismatch. The separate corrupt
control produces zero matches out of 135, rejects the corrupted predictions and prints CONTROL PASS. The independent Torch
trajectory remains the numerical judge; no oracle or threshold changed.
Smoke passes before edits, after edits and at finish. The source guard passes.

Canonical semantic collection ran once at ../semantic with timeout 1500 from its
first attempt, exact final commit and frozen campaign originals. I read every
complete raw/text/token/stopping pair. All six are identical, including qwen-en's
46-token free-running answer; the independent official teacher trajectory has 45
steps and is a separate authority. The named case-specific review preserves the
trading-stagnation statement, DAMO model invitation, Guangzhou association,
solo-music versus songwriting contrast, JFK negation/contrast and cotton versus
hopes/dreams contrast. No new omissions, claims, unreadability or truncation appear.
Full pairs and the review are retained. Canonical --check-review prints SEMANTIC
REVIEW ACCEPTED. This is a regression judgment, not independent transcription truth.
The pinned tokenizer warning remains recorded and was not changed in this task.

Wiki commands, full outputs, source IDs, revisions, evidence classes and M2
applicability are in wiki-retrieval.json and wiki-applicability.json. Pinned native
MLX 0.31.2 source informs the actual scalar implementation. MSL 4.1/newer APIs,
M4 local experiments, M5 features and unpublished artifact_refs provide no M2 speed
claim. No unpublished raw run was replayed. The byte/roofline recipe is
NOT_APPLICABLE to quantitative M2 headroom; its warning against vendor-peak and
isolated-launch extrapolation applies. No B200 bandwidth curve is imported.

All 42 external tensor objects total 15629796 bytes and have verified URI/hash/size,
source and producer/reproduction bindings. Complete arrays remain external to Git.
collection-audit.json and custody-audit.json bind all 12672 full-output hashes to
the retained exact arrays. The first CPU custody audit used the wrong capitalization
for the DOT label RmsNorm; actual graphs say RMSNorm. Its failed log is retained,
and only that audit string was corrected. No source or measurement was rerun.

Source and fixed collection finished at 2026-10-09T11:33:39.272819+00:00, well before
dispatch + 50 minutes. The full 30 minute sampling allowance fit before the draw began.
The original 90 minute cap and campaign reserve/deadline are unchanged.
reproduction.md records the exact environment, commands and audit procedures.
Existing duplicated historical representations are evidence only; no new maintained
runtime abstraction or policy owner was added.

The finalizer holds the existing campaign .state.lock for a short CPU-only section.
It publishes pre-handoff-audit and every direction path before RESULT, invokes
actual canonical worker_handoff, captures stdout to worker-handoff.log, then writes
completion-audit.json with the real exit, receipt and remaining requirements.
The final receipt/audit distinguish completed worker custody from performance
admission. Supervisor independent verification and archival remain subsequent work.

TASK-DONE asr-m2-op-mlp-residual
