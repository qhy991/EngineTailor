---
slug: m4ctx-fused-decode-r1
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: none in correctness; performance screen stability failed
metric_name: suite_tpot_ms
metric_before: 69.7099834291093
metric_after: 66.05961778740041
metric_direction: lower
metric_level: L2
metric_scope: diagnostic screen only; not registered acceptance evidence
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: residual-add-norm-fusion=DID_NOT_HOLD;qk-norm-rope-fusion-under-graph=NOT_APPLICABLE;walloss-b200-pointwise-portfolio=NOT_APPLICABLE;fused-expert-glue-kernel-count-floor-sm87=NOT_APPLICABLE;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4ctx-fused-decode-kernels
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: Exact residual-add/RMSNorm fusion improved only 3 of 6 paired 4K TPOT samples versus C, below the fixed 5 of 6 requirement.
direction_evidence: RESULT.md,runs/m4ctx-fused-decode-r1/screen-decision.json,runs/m4ctx-fused-decode-r1/exactness.json,runs/m4ctx-fused-decode-r1/screen-summary.json
direction_reopen_trigger: Changed implementation or consumer with measured recoverable seam cost and a newly authorized fixed comparison; no redraw of this candidate.
summary: One bit-exact residual-fusion candidate failed the mandatory screening rule; no registered benchmark or source admission.
---

# Result

STOP. Candidate D reduced the suite TPOT point estimate against C from
65.924440 to 65.794661 ms, or 0.196860%, but won only 3/6 paired differences
at 4K. The task requires at least 5/6 at both 1K and 4K. No registered
benchmark, retry, or alternative candidate ran. This result does not establish
a hardware ceiling or close the general fusion direction.

Front-matter metrics describe the separately corrected comparison against the
dispatch base. That larger gain includes C's reused changes and cannot be
attributed to residual fusion or override the failed C-versus-D rule.

## Source and fixed target

Final candidate is `25c5075f91f5b3725b34226c717ee2b9fb31aac0` on
`task/m4ctx-fused-decode-r1`. The first commit, `8bc55a126`, imported the three
allowed source/test files from `5715eccb` exactly; the path-scoped Git diff
between them is empty. C remains a rejected research start explicitly required
by TASK, not an independently admitted best. The native campaign integration
incumbent remains `bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada`.

The target is Qwen3-0.6B BF16 revision
`c1899de289a04d12100db370d81485cdf75e47ca`, Apple M4, the pinned real-document
1024/4096/16384-token prompts, 128 greedy output tokens, B1 and fresh KV.
`default_on: true` describes this task branch only. STOP admits no source to
campaign/main. All worker-owned changes are committed in the three permitted
paths; reports and `runs/**` evidence remain untracked/ignored.

The v2 contract has no legacy warnings. TASK's phrase "all four recipes"
conflicts with its compiled five-item list; all five are classified below.

## Evidence and one hypothesis

Before optimization, C was profiled under both Metal locks with
`python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --steps 128 --max-context 2048 --output runs/m4ctx-fused-decode-r1/profile-C.json`.
Five synchronized decode samples had median 16.691944 ms/token and range
16.401104 to 16.962597. Warm prefill was 328.955 ms. The 16-step barriered
wall ledger measured sync wait 10.727729 ms/token (64.68%), async scheduling
4.475146 (26.98%), and graph construction 1.380888 (8.33%). These are coarse
wall phases, not shader durations or production recoverable GPU time.
No new kernel-level capture is claimed.

The manager's prior `campaigns/qwen3-m4-ctx-20261025-s02/DEVICE-HEADROOM.md`
and TASK cite an approximately 3-microsecond dependent-dispatch cost. The
hypothesis estimated about 0.17 ms/token from removing 56 residual/norm
operation boundaries. This is a forecast, not an observed launch count or
proof of critical-path savings. The manager's measured 16K attention read
floor also limits how much this small seam can affect the whole request.

D reuses C's reduction layout, rounds the residual add to BF16, then performs
the same FP32 squares, reduction, normalization and weight multiplication.
The kernel emits both the sum and normalized row. One private model call
carries those arrays across 28 blocks, preserving the original attention,
MLP, mask and KV-cache operations. Unsupported batch/dtype/width/cache
geometry uses the original call. `ENGINETAILOR_FUSION_RESIDUAL=0` selects C
for diagnostic rollback. No Q/K fusion or direct KV-store candidate ran.

The alternative of passing tuples through per-layer overrides was rejected
because it spreads a changed block-output ABI. The Model the Domain principle
kept residual ownership in one model loop. Sequence Verifiable Units required
smoke and exactness before timing. See `runs/m4ctx-fused-decode-r1/design.md`
and its append-only `decisions.tsv`.

## Exactness and correctness

`runs/m4ctx-fused-decode-r1/exactness.json` contains 616 real-activation
comparisons across all 28 layers, with zero uint16 mismatches in both outputs.

| Phase / shape | Cases |
|---|---:|
| Prefill [1,1023,1024] | 56 |
| Prefill [1,2047,1024] | 112 |
| Prefill [1,2048,1024] | 112 |
| Final prefill token [1,1,1024] | 168 |
| Decode near 1K/4K/16K [1,1,1024] | 168 |

Both candidate session-loop and `generate_tokens` outputs equal all 128 public
tokens at every tier. Real-activation comparisons use C's unfused sequence
on identical inputs. Exactness collection preceded the commit with unchanged
source bytes; `exactness-binding.json` binds those hashes to the final commit.
Timing and semantic collection used the committed source.

All 45 tests pass, including bitwise kernel checks, install/rollback,
retirement order and fresh-cache behavior. Initial and post-edit smoke pass.
`guard.log` reports judges and oracle untouched.

The declared gate ran once and printed
`GATE PASS top1=220/222 median_ms_per_token=15.892808`.
Chinese agreement is 108/109 and English 112/113. The one negative-control
run printed `CONTROL PASS`, convicting 0/222 agreeing corrupt predictions
(Chinese 0/109, English 0/113). Evidence is `gate.json`, `control.json` and
their logs. Gate timing uses the separate 512-token engineering workload and
is not compared to the 1K profile or context-tier primary metric.

## Original C-versus-D screen

These are medians. TPOT is ms/token and TTFT is ms. Raw paired samples are
in `runs/m4ctx-fused-decode-r1/screen.json`.

| Tier | C TPOT | D TPOT | Negative D-C pairs | C TTFT | D TTFT |
|---|---:|---:|---:|---:|---:|
| 1024 | 14.401433 | 14.351938 | 5/6 | 330.463 | 330.725 |
| 4096 | 18.254803 | 18.198804 | 3/6 | 1642.795 | 1644.948 |
| 16384 | 33.268204 | 33.243919 | 1/2 | 14268.978 | 14241.393 |

C TPOT ranges are 14.256195 to 14.751703, 18.108043 to 18.281309 and
33.170696 to 33.365713. D ranges are 14.240705 to 14.682638,
18.128878 to 18.276802 and 33.233394 to 33.254443. The positive point
estimate does not meet the prospective stability rule.

## Corrected dispatch-base comparison

The first screen mistakenly used eager `greedy_tokens()` as the base stream.
Its base "TTFT" is full request time and "TPOT" is list iteration. Those
phase numbers are invalid and excluded. C/D generator timing is unaffected.
The fault was identified while that screen was running.

`screen_base_correction.py` collected only the missing D/base comparison,
using the actual streaming base session loop. It ran six alternating pairs
at 1K/4K and two at 16K with one model in one process. It collected no C
samples and replaced none of the original C/D decision samples. This
supplement cannot change STOP. Raw evidence remains separate in
`screen-base-correction.json`.

| Tier | Base TPOT | D TPOT | Base TTFT | D TTFT |
|---|---:|---:|---:|---:|
| 1024 | 15.634613 | 14.299068 | 329.495 | 331.782 |
| 4096 | 19.601922 | 18.238374 | 1722.022 | 1641.984 |
| 16384 | 34.473448 | 33.522176 | 15116.520 | 14232.710 |

Corrected suite medians sum to 69.709983 -> 66.059618 ms. Ranges and all raw
samples are retained in `screen-summary.json` and the collection receipts.
Fresh cache/prefill and first-token delivery define TTFT; the remaining 127
deliveries define TPOT. Requests synchronize before and drain after timing.
C/D tokens match public trajectories; base tokens are stable within its own
arm. Base and C/D outputs differ, so cross-arm token equality is not claimed.

## Registered benchmark status

Zero registered benchmark runs. The fixed 4K screen forbids the bench.
`bench-context.json`, ABBA/BAAB valid blocks, twin usability, registered
`tokens_ok`, rank-statistical TPOT/TTFT verdicts, stock MLX medians and per-tier
`tpot_mlx_ratio`/`ttft_mlx_ratio` were not collected. None is recorded as PASS.
The prepared but unused authorized launcher SHA256 is
`99a832b701595d092bdf71bed68f3ff74385322333c70ef6a1b7e33253816c45`.

## Frozen original answer review

The trusted absolute `orchestrate/semantic_compare.py` collected after the
final commit against the frozen campaign `original-output`, public baseline
`bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada`. Originals were not regenerated.
Codex gpt-6-astra /root read all 16 complete pairs, finish reasons and token
counts, and recorded case-specific reasons in `semantic/review.json`.
All 16 are identical, finish at EOS, and introduce no contradiction, omission,
refusal, unreadability or damaging truncation. No pair is uncertain.

Existing mistakes, including the Chinese house answer "霍格沃茨的**魔法部**",
the English "London Eye, platform 1", and false Slytherin affirmations are
unchanged. The Chinese platform answer also preserves its original incomplete
station response without the extra destination claim from the earlier rejected
fast-seam path. `semantic/pairs.md` retains every complete comparison.
`semantic-review-check.log` prints `SEMANTIC REVIEW ACCEPTED`. This validates
provenance/review structure, not independent semantic truth or source admission.

## Recipe outcomes

| Recipe | Outcome | Decision changed by consultation |
|---|---|---|
| residual-add-norm-fusion | DID_NOT_HOLD | Prior M4 rejects required a changed measured consumer. C's single-pass parity and pipelined generation justified this bounded trial, but D still failed the fixed stability rule. |
| qk-norm-rope-fusion-under-graph | NOT_APPLICABLE | Its caution against launch-count-only claims was read; no Q/K candidate ran. |
| walloss-b200-pointwise-portfolio | NOT_APPLICABLE | Its BF16-rounded residual arithmetic was reused, but this dense target lacks the expert scatter/convert/copy removal that supplied the B200 gain. |
| fused-expert-glue-kernel-count-floor-sm87 | NOT_APPLICABLE | No iterative expert denoising or CUDA graph exists in this trial; no speedup was transferred. |
| cross-backend-norm-rope-cast-parity | HELD | Exact cast/reduction/weight order preserved real activations and all frozen answers. |

`recipes/INDEX.md` and related M4 `EXPERIENCE.md` entries were read. No new
public recipe is justified by an unstable performance observation. A local
transfer draft is at `runs/m4ctx-fused-decode-r1/recipes/residual-parity-transfer.md`.
The actual kernel-cost difference remains un-attributed. Reopening requires
a changed implementation or consumer with measured recoverable seam cost and
a new authorized fixed comparison, not another draw of this candidate.

## Environment, budget and limitations

One candidate and one hypothesis. The original screen took 308.571 s and the
correction 208.799 s, totaling 517.370 s below the 20-minute limit. All model
processes were sequential under both Metal locks. Semantic collection used
the outer `/tmp/enginetailor-metal.lock` and the trusted collector's internal
per-user measurement lock. No resident model was kept between commands.
Peak MLX memory during exactness/screens was 3,794,665,512 bytes, under 12 GiB.
Swap did not grow in either screen; disk stayed above 100 GB decimal.

The shared venv and stock packages were unchanged; no downloads, CUDA probe,
device selection changes, oracle edits or clock extensions occurred. The
deadline remains 2026-10-25T17:49:02Z. No closure marker was created/modified.

Trusted worker preflight returned `not_configured` in `preflight-worker.json`.
`trusted-judge.json` and `tests/submit.py` are absent, so an external evaluator
`best` action is unavailable. Native campaign state/incumbent were read and
TASK's explicit C start was followed. GitHub policy retrieval via authenticated
CLI was attempted but returned HTTP403 rate limiting; tracking updates remain
unavailable. Git warned about `packed-refs.lock` permission at both commits,
but both commits succeeded and their actual HEAD/source state was checked.
No permissions were widened. One profile invocation rejected wrong CLI flags
before any model load, and one exactness launch needed `PYTHONPATH=.` to locate
the checkout. Neither was a missing dependency or an additional candidate.

The supervisor owns independent verification and archival of this STOP. No
new task, source promotion, PR, or scientific frontier closure is proposed.
Worker source remains reconstructable on this branch and must not enter live
integration merely because its numerical gate passes.

TASK-DONE m4ctx-fused-decode-r1
