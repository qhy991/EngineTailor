---
slug: r2-prefill-tail-merge
verdict: STOP
gate: n/a
default_on: true
win_bar_met: false
strategic_merge: false
regressions: full numerical and frozen-answer regression status unmeasured
metric_name: suite_ttft_ms
metric_before:
metric_after:
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_ids: none
recipe_outcomes: none
direction_id: r2-prefill-tail-merge
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The sole trusted semantic collection rejected the frozen original worker digest before candidate generation; the mandatory semantic prerequisite prevents screening and benchmark admission.
direction_evidence: RESULT.md,runs/r2-prefill-tail-merge/semantic/receipt.json,runs/r2-prefill-tail-merge/semantic-provenance-block.json,runs/r2-prefill-tail-merge/numerics.json,runs/r2-prefill-tail-merge/tier-review.json
direction_reopen_trigger: Root must review and reconcile the amended trusted collector with the unchanged frozen corpus, then authorize a fresh bounded package; preserve the original answers and do not retry this task.
summary: One committed prefill-tail candidate passed smoke, 82 focused tests and the source guard, then stopped on a frozen-reference collector provenance mismatch before any timing screen or registered benchmark.
---

# Prefill tail merge stopped at the semantic prerequisite

Candidate c63debe737b74338f7173373da51e3a296e67b7a is preserved on
task/r2-prefill-tail-merge for archival. This is an input-preparation STOP,
not a measured rejection of the mechanism. No speedup, gate PASS, semantic
acceptance, independent verification or source admission is claimed.
The candidate defaults to the new path in this experimental branch and
ENGINETAILOR_FUSION_PREFILL_TAIL=0 restores the exact dispatch tail schedule.

## Trusted state and scope

The compiled v2 contract has no legacy warnings. Its dispatch base is
12f417ac73cf119dd906272d4d6043b48d0a9c56, also the trusted campaign integration
head at turn start. The preceding CPU/GPU split has an independently green
receipt at campaigns/qwen3-m4-ctx-20261026-r2/independent-verification/
r2-prefill-cpu-gpu-split/20261026T042403.442272Z-bf93d022/receipt.json in the
main checkout and was integrated as efc82492. The dispatch base incorporates
that runtime and owner amendment f40b584e4.

The own-permission submission_preflight returned not_configured, matching
the launch receipt. No trusted-judge.json or evaluator best API exists for
this worker. The existing trusted local_experiment preflight passed on Apple
M4 with 17179869184 bytes and pinned packages. This is recorded in
runs/r2-prefill-tail-merge/preflight.json. No dependencies or site-packages
were changed. No CUDA probe or device selection was performed.

At turn start the task and campaign were running, with no prior worker
handoff or caller-owned closure marker. The original deadline remains
2026-10-26T07:51:51Z. This turn tested one hypothesis and one candidate.
No inner campaign loop, background agent, new task or closure marker was
created.

GitHub tracking could not be read or updated. The CLI returned HTTP 403
rate limiting, its local remotes did not identify a GitHub repository, and
the web request failed to connect. Credentials were not inspected.
Commit creation printed a packed-refs maintenance permission error but
successfully created c63debe73; HEAD and clean tracked state were checked.

## Evidence and falsifiable hypothesis

The worker read the profiling and engine-design skills, applicable source,
recipes/INDEX.md, EXPERIENCE.md and the prior CPU/GPU split result and
verification receipt. The inspected installed Qwen3 model computes its body,
including final norm, then uses embed_tokens.as_linear for the tied head.
The fusion selection installs no separate head wrapper.

The local pre-edit diagnostic ran the unchanged dispatch selection under both
Metal locks. It measured one warmed barriered decomposition per tier.
Extra barriers distinguish these numbers from production timing.
The bottleneck attacked is the repeated 28-layer M=1 tail, not the whole
prefill. No shader-level attribution or physical bandwidth ceiling is claimed.

| Tier | Cache-only rows | Sum of chunk evaluation ms | Tail build ms | Tail evaluation ms |
|---|---|---:|---:|---:|
| 1024 | 1023 | 297.097333 | 1.384000 | 14.807667 |
| 4096 | 4095 | 1525.698750 | 1.284042 | 32.295417 |
| 16384 | 4096, 4096, 4096, 4095 | 13269.147709 | 1.332708 | 43.092000 |

Raw evidence and reproducer are baseline-decomposition.json and
baseline_profile.py under runs/r2-prefill-tail-merge. The manager's earlier
tail evaluation measurements were approximately 15.3/27.0/45.7 ms, cited in
TASK.md; they motivated a 1.0 to 1.5 percent suite TTFT hypothesis, not an
observed candidate gain.

The candidate chunks every prompt token in at most 4096 rows, evaluates earlier
chunks cache-only, then projects only the normalized final row of the last
chunk. Request-owned KV, tokens_seen, pre-sizing, CPU split, precision and
decode schedule are retained. The competing design is the exact separate-tail
rollback. Computing the output head for every row would add unused work and is
outside the task's selected mechanism.

Model the Domain kept state in the existing request session and avoided a new
runtime abstraction. Sequence Work into Verifiable Units put baseline evidence,
smoke/tests, numerical outputs and the frozen semantic prerequisite in order.
Skill-requested delegation and PR work yield to this worker's explicit
single-chaser and supervisor-integration boundary.

Consulted minicpm-prefill-last-position-head. Its one-row-head mechanism is
reused, while its prior Qwen3 per-case failure is not treated as acceptance.
Consulted mlx-row-pruning-shape-fidelity. Its shape-dependent rounding risk
motivates the explicit logit and complete-output checks. Neither recipe is a
declared contract recipe, and no runtime recipe is promoted from this STOP.
Earlier r2 schedule and CPU-split-tune failures were not redrawn.

## Numerics and complete tier outputs

All 19 first-token choices matched the tip. Each case used the same BF16
runner, request cache capacity and prompt, with the kill switch selecting the
tip or candidate. The exact same working-tree source was then committed with
no further source edit. numerics-binding.json records that sequence.
Raw tokens and complete decoded texts are retained in numerics.json.

| Case | Prompt tokens | Max absolute first-logit deviation | Tip top-1 | Candidate top-1 |
|---|---:|---:|---:|---:|
| 1024 | 1024 | 0.375 | 16 | 16 |
| 4096 | 4096 | 0.625 | 16 | 16 |
| 16384 | 16384 | 0.25 | 785 | 785 |
| school | 32 | 0.28125 | 112597 | 112597 |
| house | 37 | 0.375 | 104681 | 104681 |
| platform | 40 | 0.1875 | 104681 | 104681 |
| voldemort | 34 | 0.25 | 2101 | 2101 |
| false-premise | 50 | 0.25 | 32664 | 32664 |
| context-retrieval | 70 | 0.25 | 112597 | 112597 |
| context-reasoning | 68 | 0.1875 | 100349 | 100349 |
| context-unknown | 79 | 0.25 | 101068 | 101068 |
| school-en | 30 | 0.28125 | 41298 | 41298 |
| house-en | 31 | 0.31640625 | 785 | 785 |
| platform-en | 34 | 0.421875 | 785 | 785 |
| voldemort-en | 32 | 0.36328125 | 53 | 53 |
| false-premise-en | 46 | 0.3125 | 33092 | 33092 |
| context-retrieval-en | 72 | 0.5 | 38 | 38 |
| context-reasoning-en | 71 | 0.25 | 53825 | 53825 |
| context-unknown-en | 88 | 0.3125 | 41298 | 41298 |

| Tier | Output count per arm | Equal | First difference, zero-based | Tip top-1 / top-2 at first difference | Tip logit margin |
|---|---:|---|---:|---|---:|
| 1024 | 128 | False | 35 | 15592 / 16102 | 0.125 |
| 4096 | 128 | False | 23 | 10954 / 2473 | 0.0 |
| 16384 | 128 | False | 63 | 33975 / 2 | 0.0 |

Reviewer is Codex gpt-6-astra. All full 128-token output pairs were read.
These observations are a local tier-output review, not the mandatory
sixteen-case frozen-original semantic acceptance.

- 1024 tokens. Both three-sentence summaries describe shared target-governed infrastructure, reuse without private copies, and Foundry/Capsule/Host. The candidate changes examples from runtime/host/service control to host/catalog/service control and makes ABI/lifecycle/deployment rules explicit. Both have a complete answer before EOS and both continue into an invented quiz because this workload ignores EOS. The final truncation affects that continuation, not the requested summary.
- 4096 tokens. Both summaries retain shared platform architecture, immutable qualified capsules and infrastructure milestones. The candidate moves Runtime Host into the component list, retains shared service/deployment control and catalog, and summarizes milestone examples instead of naming paged KV and service hardening. These are sound three-sentence summaries, with no contradictory rule. Both continue after EOS and truncate an unsolicited follow-up.
- 16384 tokens. The complete requested summary through EOS is identical. The first difference is in post-EOS continuation at index 63, where the tip top-two margin is zero. The tip repeats source text and the candidate invents a follow-up question and answer. Both have this fixed-length post-EOS artifact; the candidate summary itself is unchanged.

Changed excerpts include 1K tip "runtime, host, service control plane" versus
candidate "host, catalog, service control plane", and tip "consistency and
compatibility" versus candidate "ABI, lifecycle, and deployment".
At 4K, the tip names "shared paged KV memory runtime and service hardening",
while the candidate summarizes "milestones covering infrastructure evolution
and key features". The complete 16K summary before EOS is unchanged.
No tier summary introduced an unsound claim or damaging answer truncation.
Teacher-forced correctness for this candidate remains unmeasured.

## Frozen semantic collection blocked

The trusted absolute-path collector ran once, after commit, with the exact
campaign original source b0dec95a782145b3df9451d3a27fd34dbf53921f, public baseline,
fusion candidate and existing original-output directory. The outer process
held /tmp/enginetailor-metal.lock; the collector owns the second Metal lock.
It failed at 2026-10-26T05:30:39Z before any candidate answer collection.

The failed receipt is runs/r2-prefill-tail-merge/semantic/receipt.json.
The error is "frozen original source, variant, suite, model, inputs, or trusted
worker mismatch". Field-by-field comparison of the validator's exact keys found
only worker_sha256 different.

- Frozen worker digest is 7dc4650322c3dbe5d5088665e99465f39cdd153fe8dbe49503160ef369ca2ca2.
- Current trusted worker digest is 7b380e1c728ad08344c0efda866189b768b20fd041e11cac0fd0c1965a67eb3d.
- Source commit, baseline variant, snapshot manifest, suite, input IDs,
  generation settings and schema all match.
- The collector hashes its entire script as worker_sha256. Owner amendment
  f40b584e4 changed that script to collect a variant's generate_tokens path.
  This code history explains the changed digest; the failing validator
  establishes the actual blocking condition.
- No frozen answer, receipt, protected judge or metadata was changed. No second
  collection was attempted. A missing review is not relabeled as accepted.

## Unmeasured acceptance set

The semantic prerequisite was not accepted, so the fixed screen did not start.
There are no paired screen samples, d_r values or TPOT guard results.
The registered foreground benchmark was not started. There are no baseline,
candidate, twin or MLX medians, TTFT/MLX or TPOT/MLX ratios, rank_stats verdicts,
tokens_ok/tokens_match_session results, valid/void blocks or benchmark
contention label for this candidate. The headline suite_ttft_ms before/after
fields remain empty rather than substituting historical or diagnostic values.

| Supported case | Logit and 128-token local collection | Screen | Registered benchmark | Frozen semantic review | Gate/control |
|---|---|---|---|---|---|
| ctx-1k | Complete | Not run | Not run | Blocked before collection | Not run |
| ctx-4k | Complete | Not run | Not run | Blocked before collection | Not run |
| ctx-16k | Complete | Not run | Not run | Blocked before collection | Not run |

2K, 8K and 32K remain excluded exactly as declared in the contract.
The numerical gate and negative control were not run after the prerequisite
block. Guard PASS establishes source integrity, not model quality.

## Resource and verification record

Numerics peak RSS was 3085631488 bytes; peak MLX memory was 5143134320 bytes. Swap stayed at 1065.0 MiB and swapouts stayed at 1106169. Free disk after collection was 98685145088 bytes. Thermal pressure was zero in the recorded snapshots. Host load changed during collection and is retained in numerics.json; no latency claim depends on those requests.


Initial and post-edit enginetailor.smoke both printed SMOKE PASS.
All 82 tests in tests/test_mlx_candidate_fusion.py passed in 2.61 seconds,
including rollback, chunk boundaries, one-row head, request cache state and
tiny-model generation. The device tests held both Metal locks.
git diff --check and the source guard passed. Only candidate_fusion.py and
test_mlx_candidate_fusion.py changed and were committed. No source was edited
after semantic collection. RESULT.md and runs/** remain untracked/ignored.

## Disposition

The performance hypothesis remains untested. Local numerical differences and
sound tier summaries cannot replace the frozen-suite review, registered gate
or paired benchmark. Archive this exact candidate and its evidence; do not
admit its runtime source.

Reopening requires a root-reviewed reconciliation of the amended trusted
collector's provenance with the unchanged frozen corpus and a newly authorized
bounded package. The original answers must remain immutable. This is not
permission to retry collection, restart the current task or extend its deadline.
No next optimization direction is recommended or ranked.

TASK-DONE r2-prefill-tail-merge
