---
slug: asr-m2-op-mlp-bm8
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
integration_policy: archive_only
regressions: No observed quality regression; registered local AB latency is 1.439371 percent higher and one state guard fails
metric_name: complete_post_attention_mlp_residual_latency_ms
metric_before: 1.1855937834647312
metric_after: 1.2026588756032632
metric_direction: lower
metric_level: L1
cell: qwen3-asr-m2-offline-v1
gate_module: enginetailor.models.qwen3_asr.gate
precision: bf16
fp8_baseline_attr:
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE
direction_id: asr-m2-op-mlp-bm8
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: BM8 scalar down is correct on the tested scope. AA passes all18states but AB upper95log is positive and qwen-zh-L0 exceeds1.03. Mandatory STOP/defaultOFF/archive_only.
direction_evidence: runs/asr-m2-op-mlp-bm8/evidence/pre-handoff-audit.json,runs/asr-m2-op-mlp-bm8/evidence/analysis.json,runs/asr-m2-op-mlp-bm8/evidence/collection-audit.json,runs/asr-m2-op-mlp-bm8/evidence/custody-audit.json,runs/asr-m2-op-mlp-bm8/evidence/execution.json,runs/asr-m2-op-mlp-bm8/evidence/source-dependency-proof.json,runs/asr-m2-op-mlp-bm8/evidence/gate.log,runs/asr-m2-op-mlp-bm8/evidence/control.log,runs/asr-m2-op-mlp-bm8/evidence/semantic-check.log,runs/asr-m2-op-mlp-bm8/semantic/review.json
direction_reopen_trigger: A new manager-registered task must cite a changed implementation or workload mechanism and declare its own fixed controls. Never redraw this completed set unchanged; any request admission needs separate end-to-end qualification.
summary: One BM8/TG256 source;18exact full/direct filters;12672exact full-consumer calls;AA PASS,AB fails;3612evaluated down outputs;fresh gate/control/semantic review PASS;STOP.
---

Completed the bounded experiment on `3aeac28600b50aa237b6d6124b1cf0379c60d37c`, from exact stock `5be0df6839ed6bceebcf290a5d40d73a1602598c`.
The implementation is correct on the tested contract. The result is STOP, default OFF,
archive_only. The fixed local comparison gives 1.185593783 ms for stock and
1.202658876 ms for the candidate, a 1.439371% increase.
A/A qualifies. A/B fails both the directional criterion and one state guard.
No request gain, physical cause, source adoption or scientific closure is established.
Only the three authorized runtime files are committed. RESULT and runs remain
uncommitted for supervisor custody.

Evidence paths below are relative to `runs/asr-m2-op-mlp-bm8/evidence/`. Canonical semantic
files are under `../semantic/`.

Memory: read the compiled contract, TASK, philosophy, architecture, campaign
OBJECTIVE/PLAN/coverage, prospective budget amendment, BM8 review, residual and
packed-down results and manager audits. context.json records read-time hashes
for mutable manager material. Actual Wiki query and five requested pages with
registered source metadata are saved in wiki-*.txt. Observed and reviewed Wiki
revision is3187b040f81d98873446cd7e9a8e1ea919eb802a. wiki-applicability.json distinguishes
documented and source-reported methods from M4 local observations and M2 evidence.
No package or Wiki update occurred. The declared byte/roofline recipe warns against
vendor-peak and isolated-launch extrapolation. Its B200 curve is NOT_APPLICABLE as
an M2 quantitative ceiling. No new transferable hardware lesson justifies a recipe.

Evidence: reused the18immutable stock captures from the residual task, produced
at5be before91276 edits. baseline.py checks source/model/suite/corpus, audio, prompt,
trajectory, teacher token, position, producer hash and every external URI/hash/size.
Original proof bytes are copied with reuse-manifest.json. BF16 h, normalized input,
down input and final output are restored in the original case/layer order with
actual strides and complete-byte checks. Native prerequisites ran before edits:
3warmups plus5measurements per state,144fresh complete calls, all exact with unchanged h.
Their measured median is1.1325000ms and range
[1.0471250,1.5410000]ms. Historical complete-consumer cost and native
BM4 geometry justify testing this bounded mechanism, not a recoverable request share.
Fresh native direct-down arrays come from actual captured down inputs. No residual
subtraction or candidate output is used to reconstruct a golden intermediate.

Hypothesis: changing only BM4/TG128 to BM8/TG256 may alter grouping and scheduling
while preserving per-output arithmetic. Custom-call overhead may offset any benefit.
The mapping changes no logical weight bytes. The physical limiter, register residency,
occupancy, memory traffic and machine instructions were not profiled.

Try: committed final source before exact candidate filters or timing. Reused the
native scalar91276 scaffold without its residual epilogue. The full original
TextDecoderLayer AST is unchanged. source-dependency-proof.json verifies unchanged
attention/KV, norm, gate/up, compiled SiLU, multiplication and native fallback.
Only explicit candidate BF16[1,1,2048]TextMLP selects the custom down. Public construction,
prefill and other regimes remain stock. One kernel callable is shared by28MLPs,
using each layer's original down weight at invocation. There is no prepack, private
weight table, parameter replacement, persistent intermediate or new dependency.

Mapping is BM8/BN1/SM1/SN32/TM4/TN4,TG256,32rows/group,64groups,16384threads,
48K128blocks. Each SIMD group computes4rows with scalar BF16 loads, FP32 conversions,
four sequential terms per lane, shuffle16/8/4/2/1 and final BF16 down rounding.
Original residual addition follows outside the kernel. access-proof.json verifies
all2048rows and6144columns and signed32bounds: maximum weight12582911,activation6143,
output2047. The generated signature has device BF16 inputs and int32[4]info output.
No packed load, vector dot, reassociation, split-K, half accumulator, geometry sweep,
norm/residual fusion or old packed candidate is composed.

Both labels share one resident model and707original parameter owners. Values, owners,
pointers, shapes, dtypes and layouts are unchanged before/after each run. A uses
stock MLP/residual methods extracted from immutable Git AST and the unchanged norm.
B uses the committed candidate in the same complete consumer. Norm, gate/up, SiLU,
multiply, down, final add, fresh graph construction, evaluation and sync are timed.
Attention/KV precede this boundary. No cached intermediate or capture hook remains
in timing. ensure_row_contiguous=True handling remains inside the consumer.
Observed h strides are[2048,2048,1], down-input[6144,6144,1], down-weight[6144,1].
No CPU DLPack probe, eval or readback occurs between model operations.

Judge: all18complete outputs match saved stock finals. All18direct-down outputs
match both fresh native results and the saved pre-edit direct-native arrays.
Outputs are bit-exact BF16, finite and correctly shaped, with unchanged inputs.
The evaluated geometry is[256,8,2,2]. Its allocation/work remains timed. The one fixed
set retains32outputs through each quartet,131072logical output bytes, and defers
full-byte checks, hashing and logging until all32intervals finish.

Each state runs AA then AB. Each series has4ABBA warmup arms and10alternating
ABBA/BAAB quartets. Positions0..3 execute once per cycle for8cycles, giving8calls
per arm. Total12672calls comprise11520measured and1152warmup,1584arm means.
raw.jsonl and arms.jsonl retain every state/index/series/quartet/cycle/position/label,
source,time and output/input check. collection-audit.json reconstructs the complete
schedule and mean values and binds output hashes to retained complete arrays.
No redraw, trimming, normalization, resumption or changed threshold/count occurred.

Per-state quartet contrast is mean(log B arm means) minus mean(log A arm means).
Average18states equally per quartet. The fixed interval uses n10,df9,t1.8331129326536335
and sampleSD/sqrt10. State ratios use all20measured arm means per label.

| Series | A ms | B ms | B/A | 90% log interval | Decision |
|---|---:|---:|---:|---|---|
| AA | 1.182515067 | 1.182338217 | 0.999850446 | [-0.0028352354763717287, 0.0025361043474257444] | PASS;18/18state bands |
| AB | 1.185593783 | 1.202658876 | 1.014393709 | [0.01081261280399681, 0.017769593545739364] | FAIL;positive upper bound and one state guard |

A/B upper95log is0.017769593545739364. qwen-zh-L0 has B/A=1.0453549514478266.
No minimum positive effect floor is imposed. Per-arm medians/ranges remain in analysis.json.
The causal explanation of the increase and complete-request effect remain unknown.
benchmark-scope.md preserves the post-measurement host observation and its limits.

| State | AA B/A | AB A ms | AB B ms | AB B/A |
|---|---:|---:|---:|---:|
| funasr-zh-L0 | 0.990867 | 1.184587 | 1.199823 | 1.012862 |
| funasr-zh-L13 | 1.000666 | 1.196732 | 1.198905 | 1.001815 |
| funasr-zh-L27 | 0.995051 | 1.180263 | 1.188681 | 1.007132 |
| qwen-en-L0 | 1.006627 | 1.163386 | 1.188688 | 1.021749 |
| qwen-en-L13 | 1.009284 | 1.163320 | 1.166012 | 1.002314 |
| qwen-en-L27 | 1.011955 | 1.158885 | 1.173669 | 1.012757 |
| qwen-zh-L0 | 1.000763 | 1.407615 | 1.471457 | 1.045355 |
| qwen-zh-L13 | 0.985812 | 1.164913 | 1.184666 | 1.016957 |
| qwen-zh-L27 | 1.007282 | 1.170442 | 1.180484 | 1.008580 |
| wenet-aishell-zh-L0 | 1.006465 | 1.191852 | 1.193908 | 1.001725 |
| wenet-aishell-zh-L13 | 0.995087 | 1.156115 | 1.180253 | 1.020878 |
| wenet-aishell-zh-L27 | 0.991947 | 1.172963 | 1.183908 | 1.009331 |
| wenet-librispeech-en-L0 | 0.994311 | 1.224085 | 1.250990 | 1.021980 |
| wenet-librispeech-en-L13 | 0.996737 | 1.156355 | 1.171847 | 1.013397 |
| wenet-librispeech-en-L27 | 0.997774 | 1.182165 | 1.200480 | 1.015493 |
| whisper-jfk-en-L0 | 1.003690 | 1.173007 | 1.173774 | 1.000654 |
| whisper-jfk-en-L13 | 0.993046 | 1.144426 | 1.172127 | 1.024205 |
| whisper-jfk-en-L27 | 1.010438 | 1.171483 | 1.198322 | 1.022910 |

The fresh registered gate prints GATE PASS:134/135matches,99.259259%, Chinese27/27,
English107/108. qwen-en step0 is the sole mismatch against the official trajectory.
The separate corrupt control rejects all135corrupted predictions and prints CONTROL PASS.
These logs and exact commands are bound to the final commit. Smoke passes before
edits, after edits and at finish. The source guard passes with judges untouched.

The full official-suite observer retains3612evaluated selected down outputs,
3612complete post-attention consumer outputs, actual residual operands and geometry.
It observes168native prefill down calls and no native down calls during decode.
The selected down object is exactly the TextMLP return. The norm input is exactly
the observed post-attention residual. Unchanged layer source and DOT edges prove
that selected down and the residual feed the original final Add and its layer return.
All saved outputs also match a CPU BF16-rounding check of their actual residual+down.
No API count alone is used as execution proof. Peak allocator memory is
4698463496bytes and final active memory is4076207368bytes.
These values do not measure RSS or physical traffic.

Canonical semantic collection ran once with timeout1500from its first attempt,
exact final commit and frozen campaign originals. I read all six complete raw/text/
token/stopping pairs and wrote the named case-specific review. The trading-stagnation
statement, DAMO invitation, Guangzhou association, solo-music/songwriting contrast,
JFK negation/contrast and cotton/hope/dream contrast remain identical. qwen-en's
46-token free-running answer is separate from its45-step official teacher trajectory.
No new claim, omission, unreadability or truncation appears. Canonical --check-review
prints SEMANTIC REVIEW ACCEPTED. Full pairs, receipt and review remain in ../semantic.
This regression judgment does not independently establish transcription truth.
The existing tokenizer warning is retained without changing the frozen environment.

All60external tensor objects total45300672bytes and have verified
URI/hash/size/source/producer/reproduction records in external-objects.json.
The first CPU custody audit incorrectly expected a kernel-specific DOT label.
MLX uses CustomKernel. The failed log and script remain, and the corrected audit
checks actual CustomKernel-to-final-Add and residual-to-Add edges. It passes.
No candidate source, timing sample or device collection was changed or rerun.
An initial source-authoring helper also had a Python reserved-keyword syntax error
before any write; the subsequent attempted add failed on the absent file. No candidate
or sample came from that command. implement.py is the successful source constructor.

Fixed target and environment are original BF16 Qwen3-ASR1.7B revision
 d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec,Apple M2/16GiB/macOS15.7.3,MLX0.31.2,
Torch2.12.1,Transformers4.57.6,qwen-asr0.0.6. All six real clips use supplied language,
empty context,greedy,max256,EOS151643/151645,fresh KV and frozen official trajectories.
The prescribed venv/model directory,lease0 and global Metal lock were used.
No system,unrelated-process,package,Wiki,oracle,suite or frozen-original change occurred.

Source and draw finished at2026-10-09T12:21:50.911437+00:00, before dispatch+30minutes.
The full10minute draw allowance fit when local-plan.json froze at2026-10-09T12:21:32.166780+00:00.
The90minute cap and campaign absolute deadline remain unchanged. The short finalizer
holds the prescribed campaign .state.lock, publishes all direction evidence before
RESULT, invokes actual worker_handoff, saves stdout, then writes completion-audit.json.
No future audit path appears in direction_evidence. The final receipt proves worker
custody only. Independent supervisor verification/archive remain subsequent work.
Existing historical evidence copies are provenance, not a second runtime authority.

TASK-DONE asr-m2-op-mlp-bm8
