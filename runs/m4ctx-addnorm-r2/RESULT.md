---
slug: m4ctx-addnorm-r2
verdict: STOP
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: no correctness regression; required 16K screen stability failed
metric_name: suite_tpot_ms
metric_before: 66.77988204728894
metric_after: 66.70328674407233
metric_direction: lower
metric_level: L2
metric_scope: diagnostic paired screen only; not registered acceptance evidence
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: residual-add-norm-fusion=DID_NOT_HOLD;walloss-b200-pointwise-portfolio=NOT_APPLICABLE;ceiling-estimates-expire-when-the-tip-moves=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4ctx-fused-decode-kernels
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact residual fusion improved only one of the two registered 16K paired TPOT samples, so the required screen forbids the benchmark.
direction_evidence: RESULT.md,runs/m4ctx-addnorm-r2/screen.json,runs/m4ctx-addnorm-r2/exactness.json,runs/m4ctx-addnorm-r2/gate.json,runs/m4ctx-addnorm-r2/control.json
direction_reopen_trigger: A separately authorized task after a changed implementation or consumer exposes measured recoverable seam cost; do not redraw this spent candidate screen.
summary: One bit-exact residual-fusion candidate failed the prospective 16K screen; numerical and semantic checks pass, but no benchmark or source admission is justified.
---

# Result

STOP. The suite TPOT point estimate decreased from 66.779882 to 66.703287 ms,
or 0.114698%, but only one of two 16K paired differences was negative. The
screen requires both. Five of six combined 1K+4K pairs improved and every
tier's median TTFT stayed within 1%, which cannot override the failed 16K
condition. No registered benchmark, second candidate, part-wise trial or
screen redraw ran. This result does not establish a hardware ceiling or close
the general fusion direction.

## Candidate and starting authority

The final candidate is `64d43f569a595944626bdf3276e3e6903f8494fb` on
`task/m4ctx-addnorm-r2`. The immutable dispatch base and native campaign
integration head both identify `f6691d814fb26a98e79973d0bcaf942a907c7853`.
The preceding task's independent receipt at
`../EngineTailor/campaigns/qwen3-m4-ctx-20261025-s02/independent-verification/m4ctx-surround-r3/20261025T185623.156328Z-81b4eb8f/receipt.json`
reports complete, green, return code 0, and unchanged source/tools. The live
campaign was running when inspected. No local `runs/LATEST.md`, HANDOFF or
prior round existed at entry.

The target remains Qwen3-0.6B BF16 revision
`c1899de289a04d12100db370d81485cdf75e47ca`, Apple M4 16 GB, real-document
1024/4096/16384-token prompts, 128 greedy output tokens, B1 and fresh KV.
The v2 compiled contract has no legacy warnings or unknown benchmark fields.
`default_on: true` describes this task branch only. STOP admits no source to
the campaign or main. All worker-owned changes are committed in the three
allowed source/test files. Reports and measurements remain untracked/ignored.

## Measured bottleneck and one hypothesis

Before source edits, the dispatch base ran under both Metal locks with:

```sh
python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --steps 128 --max-context 2048 --output runs/m4ctx-addnorm-r2/profile-base.json
```

Five synchronized decode samples had median 16.478437 ms/token and range
16.395053 to 16.993143. Warm prefill was 326.728 ms. The 16-step barriered
wall ledger measured synchronization wait 12.740698 ms/token, 69.20% of
diagnostic wall; asynchronous scheduling 4.355917 ms, 23.66%; and lazy graph
construction 1.306836 ms, 7.10%. These are coarse wall roles, not shader
durations or production recoverable time. No kernel-level capture is claimed.

The task forecasts approximately 0.13 ms/token from 56 dependent residual/norm
boundaries at about 2.3 microseconds each. This is a hypothesis, not a measured
launch count or critical-path saving. The falsifiable claim was a stable
suite TPOT gain after rebasing the exact residual fusion from `25c5075f` onto
the integrated tip, with unchanged bits, state, outputs and TTFT guardrails.

The candidate rounds `residual + delta` to BF16 before FP32 squares and the
same reduction/normalization/weight order. One kernel emits the sum and its
normalized consumer. One private model loop carries those values across 28
blocks. The integrated Q/K kernel, per-request KV pre-sizing, prefill schedule
and generator remain unchanged. `ENGINETAILOR_FUSION_RESIDUAL=0` restores
the tip model loop for the paired screen. Unsupported geometry uses the
original call. Every retained implementation has a VERDICT docstring.

The Model the Domain principle kept the two arrays in the existing private
loop instead of changing every block's output ABI. Sequence Verifiable Units
required smoke and exactness before timing. The bounded task fixes one
implementation and forbids background agents, so skill delegation and a
multi-agent design contest were skipped. The supervisor owns independent
verification. Design and decision records are `runs/m4ctx-addnorm-r2/design.md`
and `decisions.tsv`.

## Exactness before timing

`runs/m4ctx-addnorm-r2/exactness.json` binds the final commit and records 560
real-activation comparisons across all 28 layers. Both fused outputs have zero
uint16 mismatches against the tip's unfused add followed by parity RMSNorm.

| Real activation shape | Compared seams |
|---|---:|
| [1,1023,1024] | 56 |
| [1,4095,1024] | 112 |
| [1,4096,1024] | 56 |
| [1,1,1024], final prefill and decode | 336 |

There are also 420 full-prefix KV comparisons across all 28 layers, with zero
key/value mismatches and equal offsets. Checkpoints cover all prefill chunks,
first decode and last decode. Observed offsets are 1023, 1024, 1025, 1151,
4095, 4096, 4097, 4223, 8192, 12288, 16383, 16384, 16385 and 16511.
Both the candidate session loop and `generate_tokens` match all 128 public
tokens at each tier. Full token lists are retained.

The focused test file passes all 70 tests, including residual BF16 rounding,
preserved Q/K installation and rollback, generator retirement order and fresh
cache ownership. Initial and post-edit smoke pass. `smoke-final.log` records
SMOKE PASS, and `guard.log` records judges and oracle untouched.

## Fixed paired screen

One process shared one model and alternated the tip and fused model classes.
Both arms used the unchanged production generator, fresh request cache,
per-request pre-sizing and cache-only prefill. First-token delivery defines
TTFT; the remaining 127 token deliveries define TPOT. Each request synchronizes
before timing and drains afterward. Warmups are separate from the measured
samples. Every sample emits 128 tokens matching the exact public trajectory.

Six alternating pairs ran at 1K and 4K, and two at 16K. Full samples, arm
order, warmups, token hashes, resources and source identity are in
`runs/m4ctx-addnorm-r2/screen.json`. The complete screen took 206.460828 seconds,
below the 20-minute device budget.

| Tier | Tip TPOT ms | Candidate TPOT ms | Tip TTFT ms | Candidate TTFT ms | TTFT ratio |
|---|---:|---:|---:|---:|---:|
| 1024 | 14.774862 | 14.674414 | 321.721250 | 321.696355 | 0.999923 |
| 4096 | 18.624151 | 18.574942 | 1689.194042 | 1689.457750 | 1.000156 |
| 16384 | 33.380869 | 33.453930 | 14520.623938 | 14542.202792 | 1.001486 |

Tip TPOT ranges are 14.735630 to 14.808409, 18.569479 to 18.912421 and
33.367638 to 33.394100 ms. Candidate ranges are 14.502150 to 15.094415,
18.421528 to 19.008986 and 33.367546 to 33.540314 ms.

The six paired 1K+4K differences, candidate minus tip in ms/token, are:

```text
 0.317173882, -0.241013118, -0.160108913,
-0.167431764, -0.038994079, -0.204886819
```

The two 16K differences are `-0.026553480` and `+0.172675197`. Therefore
`bench_permitted` is false. The small positive suite point estimate does not
satisfy the prospective stability rule.

## Registered benchmark status

Zero registered benchmark runs. The failed screen forbids the benchmark.
The exact compiled command remains:

```sh
python -m enginetailor.models.mlx.bench_context run --out runs/m4ctx-addnorm-r2/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

The task-authorized, untracked Seatbelt launcher was prepared but never used.
Its SHA256 is
`7e4fa045785cdb9e448bdd40c88667d9ee9c7174d91c8cb4b2ceba0e446604fc`.
`bench-context.json`, valid ABBA/BAAB blocks, twin usability, registered
`tokens_ok`, rank-statistical TPOT/TTFT verdicts, stock MLX medians and per-tier
`tpot_mlx_ratio`/`ttft_mlx_ratio` were not collected. There is no BENCH verdict
to quote, and none of these missing fields is represented as PASS.

## Numerical and semantic correctness

After the screen rejected bench eligibility, the exact registered gate ran
once on the committed candidate and printed:

```text
GATE PASS top1=220/222 median_ms_per_token=15.951069
```

Chinese agreement is 108/109 and English is 112/113. The negative control ran
once and printed `CONTROL PASS`, with 0/222 corrupted predictions agreeing,
including 0/109 Chinese and 0/113 English. Evidence is `gate.json`, `gate.log`,
`control.json` and `control.log`. Gate timing uses a separate P512 engineering
workload and five repeats. It is not compared with the P1024 diagnostic profile
or the context-tier primary metric as a speedup.

The trusted absolute `orchestrate/semantic_compare.py` collected the final
commit against frozen campaign `original-output`, public original
`bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada`. The original corpus was never
regenerated or overwritten. The preserved original output SHA256 is
`f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8`.
`semantic/receipt.json` binds suite, inputs, source request, original, candidate
and full pairs.

Codex /root read all 16 complete answer pairs, finish reasons and token counts,
then recorded case-specific reasons in `semantic/review.json`. All 16 are
identical and terminate at EOS. There are no new claims, omissions, refusals,
unreadable text or damaging truncations, and no uncertain pair. Existing errors
remain unchanged, including the Chinese house answer "霍格沃茨的**魔法部**",
the English "London Eye, platform 1", both false Slytherin affirmations and
the unsupported English breakfast answer. These are model errors already in
the frozen original. `semantic/pairs.md` retains every complete pair, and
`semantic-review-check.log` prints `SEMANTIC REVIEW ACCEPTED`. This validates
provenance and review structure, not independent semantic truth or admission.

## Recipe outcomes

| Recipe | Outcome | Decision affected |
|---|---|---|
| residual-add-norm-fusion | DID_NOT_HOLD | Reused the exact archived implementation, but required the current tip's E2E screen. Its 16K stability condition failed. |
| walloss-b200-pointwise-portfolio | NOT_APPLICABLE | Preserved BF16 residual rounding, but this dense seam lacks the expert scatter/convert/copy removal that supplied the B200 gain. No B200 performance claim transfers. |
| ceiling-estimates-expire-when-the-tip-moves | HELD | The integrated Q/K and cache changes justified this separately authorized retest. A fresh source-bound profile and paired screen replaced historical timing assumptions. |
| cross-backend-norm-rope-cast-parity | HELD | Exact cast/reduction/weight order preserved all tested real activations, cache contents, generated tokens and frozen answers. |

`recipes/INDEX.md`, relevant `EXPERIENCE.md` entries and all four task recipes
were read. A local transfer note is retained at
`runs/m4ctx-addnorm-r2/recipes/residual-parity-composition.md`. No new public
recipe or additional runtime variant is justified by this failed screen. The
actual critical-path kernel saving remains un-attributed. Reopening requires
a changed implementation or consumer, fresh headroom evidence and a separate
authorization; it does not mean redrawing these samples.

## Environment and execution limits

All model processes ran sequentially under both Metal locks. Semantic
collection held the outer `/tmp/enginetailor-metal.lock` and the trusted
collector's internal per-user lock. No model remained resident between steps.
Screen peak MLX allocations, reset by tier, were 1,853,751,400 bytes at 1K,
2,435,186,728 at 4K and 3,886,940,276 at 16K. The two-session exactness check
reached 5,639,610,424 bytes, below 12 GiB. Its final per-tier fields are
cumulative upper bounds after the 16K check; they are not separate tier peaks.

Swap used stayed at 2653.62 MiB with no swapout increase throughout exactness
and screening. Free disk stayed above 101 GB decimal. The initial host load
was about 3.25 on 10 logical CPUs; the screen's one-minute load began at 2.739
and ended at 2.590. No sample was discarded or replaced.

The shared venv and stock packages were unchanged. No download, package
installation, CUDA probe, GPU selection change, protected source edit or clock
extension occurred. The absolute deadline remains 2026-10-25T21:29:42Z and the
bounded session remains within 120 minutes. No closure marker was created or
modified. This task reports a local STOP and does not close the campaign.

Own-permission trusted worker preflight returned `not_configured` in
`preflight-worker.json`. No `trusted-judge.json` is present, so an external
evaluator `best` action is unavailable. Native state and the preceding green
independent verification receipt establish the pinned parent best.

GitHub tracking-policy retrieval through `gh api graphql` returned HTTP 403
rate limiting, so tracking updates were unavailable. A generic shell hook
rejected a combined dynamic-path edit before execution; explicit patch targets
then performed the authorized edits. The archived patch did not apply directly
across the new Q/K function and was rebased explicitly. Git warned that it
could not create `packed-refs.lock`, but the commit succeeded and actual HEAD
and clean source state were checked. No permissions were widened.

One attempted `orchestrate.guard --help` was interpreted as a branch name and
failed to resolve that nonexistent ref. The correct branch/worktree invocation
subsequently reported guard PASS. This was a CLI-usage error, not a source
violation or a model trial. No result from that invocation is used as evidence.

The round-progress handoff records this as one experiment, with the screen
receipt as measured evidence. HANDOFF.md names supervisor verification and
archival of STOP as the next action. The supervisor owns independent review,
archive and cleanup. No new task or source promotion is proposed.

TASK-DONE m4ctx-addnorm-r2
