---
slug: m4ctx-prefill-r1
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 69.27034137800898
metric_after: 65.72441798026396
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: prefill-bucket-graph-capture=NOT_APPLICABLE;sdpa-layout-dispatch=HELD;cross-backend-norm-rope-cast-parity=HELD
direction_id: m4ctx-prefill-ttft
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The screened 4096-token schedule plus reused parity and decode path clears the registered paired gain and TTFT guards with usable twins, GATE PASS, CONTROL PASS and 16 identical frozen answers.
direction_evidence: RESULT.md,runs/m4ctx-prefill-r1/bench-context/bench-context.json,runs/m4ctx-prefill-r1/quality-closure/closure.json,runs/m4ctx-prefill-r1/semantic/review.json
summary: Worker WIN under the compiled floor amendment; suite TPOT 69.270341 to 65.724418 ms, 10 valid blocks, gate 220/222, control 0/222 and 16 identical answers; independent supervisor verification pending.
---

# Worker WIN on the registered M4 context workload

The complete candidate reduced the sum of tier TPOT medians from 69.270341 to
65.724418 ms/token. The registered paired HL gain was 5.454623%, with exact
one-sided p=0.0009765625. TTFT had no cell regression, both A/A twins were
usable, and benchmark tokens passed. The raw benchmark rejected only the
stock-MLX floor, which the compiled task amendment explicitly admits.

The declared gate now prints GATE PASS at 220/222. Its negative control prints
CONTROL PASS with 0/222 agreement. All 16 complete frozen-original/candidate
answer pairs are identical and the trusted review validator accepted the review.
This is the worker's terminal verdict. Source integration, independent reruns
and final target qualification remain the supervisor and manager's work.
No merge, deployment or campaign saturation is claimed.

The candidate is 84639e756b989baf6359f3ca58fddd10e68439c6.
The dispatch base and latest trusted campaign incumbent are
bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada.
Source commit 05762187d450e613526712c8aac14cb5dba97587 imported the three
allowed files exactly from C at 5715eccb46b46eef82567b0c7ffb6b29ed4c196d.
Commit 84639e756b989baf6359f3ca58fddd10e68439c6 applies the bounded schedule
change and tests. C's rejected trial remains rejected. This quality-closure
turn changed no runtime source, tests, protected files, dependencies or commits.
All worker-owned source and tests were already committed before the benchmark.
The existing VERDICT docstrings remain on that exact measured commit; this
source-bound report supplies the final result without invalidating collection.

## Quality closure on the exact measured commit

The single declared gate and the single negative control ran sequentially
under /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock.
Both exited 0. Gate evidence is quality-closure/gate.json, and control evidence
is quality-closure/negative-control.json beneath this run.

| Check | Result |
|---|---|
| Chinese teacher-forced agreement | 108/109, 99.083%, PASS |
| English teacher-forced agreement | 112/113, 99.115%, PASS |
| Aggregate agreement | 220/222, 99.099%, GATE PASS |
| Corrupt Chinese agreement | 0/109 |
| Corrupt English agreement | 0/113 |
| Corrupt aggregate agreement | 0/222, CONTROL PASS |
| Complete semantic pairs | 16/16 identical, all EOS |
| Protected-source guard | PASS |

The gate's synchronized engineering-prompt timing was 16.149714 ms/token,
median of five samples, range 15.892500 to 16.306284. It is a separate diagnostic
metric, not a paired baseline or the registered suite TPOT. Its measured MLX
peak was 1,647,182,056 bytes. The two differing teacher-forced steps occur in
platform and voldemort-en. They remain within the unchanged language and
aggregate thresholds; no candidate-specific exception was introduced.

Trusted main's absolute orchestrate/semantic_compare.py collected the candidate
with runtime mlx-m4ctx, public baseline at the dispatch SHA, fusion candidate,
the pinned BF16 snapshot and fixed optimization-qa.json suite. The collector
held the per-user Metal lock internally while lock_run held /tmp's lock.
It reused the campaign's original-output corpus without regenerating it.
The receipt binds the candidate to the same commit as the benchmark.

Reviewer Codex /root read all 16 complete pairs and filled each case's analysis
in semantic/review.json. The Prove It Works principle required reading those
answers and validating the real artifacts instead of accepting the prior
handoff's expectation. Exact token, text and EOS comparisons also pass.
Original factual errors remain, including the Chinese Ministry-of-Magic house
answer, London-station answer, and both false-premise answers. The earlier
candidate-only destination claim is absent. No claims, omissions, refusals,
unreadability or truncation changed. This is regression parity, not factual
accuracy certification. There are zero changed, uncertain or regressed pairs.

The full answer pairs, immutable outputs and binding receipt are in semantic/.
Frozen original SHA256 is
f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8.
Paired output SHA256 is
948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a.
The trusted --check-review command exited 0 and printed
SEMANTIC REVIEW ACCEPTED. That checks provenance and review structure; the
semantic judgments remain the reviewer's responsibility.

## Exact registered collection

The benchmark ran foreground in one chaser turn from
2026-10-25T16:14:56Z through 2026-10-25T16:53:50Z and exited 0.
It retained all three tiers, 128 outputs, 10 required valid blocks, 14-block
cap, both Metal locks, the baseline twin, and stock MLX arm.
It completed exactly 10 attempted blocks, all uncontaminated, in
2333.113 seconds. No other model or profiler ran during collection.
The candidate receipt records dirty=false and the exact committed source.

The initial launcher invocation failed before importing bench_context because
the script directory, rather than the repository root, was on Python's import
path. Zero model loads, benchmark directories or samples resulted. Setting
process-local PYTHONPATH to the repository root fixed local module discovery.
No package was installed or shared venv modified. The one registered benchmark
then ran once. This is not a repeated statistical draw.

The exact TASK launcher was used directly, without lock_run. Its SHA256 is
92ba8f9759b8b10e902cbaa2c334723b58654714a5a1ad7e4088c876175ecb51.
The command was:

```sh
PYTHONPATH="$PWD" python runs/m4ctx-prefill-r1/bench_launcher.py run --out runs/m4ctx-prefill-r1/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion
```

The preflight receipt records 286195 free 16-KiB pages immediately before
launch and swap usage 1841.25 MiB. The benchmark ended at 1901.94 MiB swap,
a 60.69 MiB increase. Free disk remained about 100 GB, thermal pressure was
zero at recorded snapshots, no resource stop fired, and contended=false.
The shared environment remains MLX 0.31.2 and mlx-lm 0.31.3.
CPU smoke passed in the benchmark turn before collection.

## Registered performance decision

The raw tool printed this exact terminal decision:

```text
BENCH REJECT reasons=candidate TPOT slower than MLX at 1024,4096,16384
```

That is the sole rejection reason. The compiled contract explicitly admits a
BENCH REJECT whose only reason is the MLX floor. Applying that prospectively
registered owner amendment makes the performance component eligible.
The benchmark JSON is unchanged; this interpretation does not alter its raw
verdict or establish quality acceptance.

The sum of per-tier TPOT medians was 69.270341 -> 65.724418 ms/token,
a 5.118963% latency reduction by that descriptive summary.
The registered paired statistic was a 5.454623%
Hodges-Lehmann baseline-over-candidate ratio gain, one-sided exact Wilcoxon
p=0.0009765625. These are different summaries. rank_stats computes
its gain by exponentiating the HL estimate of paired log ratios.
All three TPOT tiers had p=0.0009765625 for improvement, no_cell_regression=true,
and tpot.admitted=true. TTFT no_cell_regression=true. Both TPOT and TTFT A/A
twins were usable. tokens_ok=true. No gate or semantic result is inferred
from token stability inside the performance harness.

Every table entry below is the median of 20 timed visits for that arm and tier.
All raw paired blocks are retained in bench-context.json. Per-tier min/max
ranges and observation counts are in benchmark-analysis.json.

| Arm | Tier | TPOT ms | TTFT ms |
|---|---:|---:|---:|
| baseline | 1024 | 15.482063 | 318.522041 |
| baseline | 4096 | 19.468879 | 1734.299520 |
| baseline | 16384 | 34.319399 | 15109.741917 |
| candidate | 1024 | 14.246500 | 317.231958 |
| candidate | 4096 | 18.231713 | 1666.638791 |
| candidate | 16384 | 33.246205 | 14023.749563 |
| twin | 1024 | 15.480214 | 318.498916 |
| twin | 4096 | 19.493395 | 1735.215479 |
| twin | 16384 | 34.355852 | 15119.171021 |
| mlx | 1024 | 14.223661 | 320.736312 |
| mlx | 4096 | 18.067913 | 1681.275334 |
| mlx | 16384 | 32.669286 | 14273.953646 |

The following are the registered medians of per-block arm/MLX ratios.
They differ from ratios formed from the table's independent medians.

| Metric | Arm | 1K ratio | 4K ratio | 16K ratio |
|---|---|---:|---:|---:|
| tpot | baseline | 1.088703582 | 1.078540109 | 1.050299749 |
| tpot | candidate | 1.000062574 | 1.006789728 | 1.016786063 |
| ttft | baseline | 0.993626332 | 1.033268093 | 1.058347316 |
| ttft | candidate | 0.987913682 | 0.994168690 | 0.982591859 |

The registered comparison measures the complete E path against the dispatch
base. It includes inherited parity kernels, token-only asynchronous decode,
and the 4096-token prefill schedule. It does not attribute the full TPOT gain
to increasing the chunk size. The earlier same-process C/E screen isolates
the schedule change and remains the evidence for that narrower hypothesis.
The coarse C profile named synchronization/scheduling wall phases; no shader
counter or production GPU-busy ceiling was collected. The Explain the Number
principle prevents turning either wall phases or FLOP estimates into a causal
speedup claim. The benchmark consumes every generated token inside timing,
checks token hashes and uses fresh request KV. It is an end-to-end measurement,
not an unconsumed lazy graph or an operator-only result.


## Evidence before the schedule edit

The trusted MLX profiler ran under both Metal locks on reused C:

```sh
python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --steps 128 --max-context 2048 --output runs/m4ctx-prefill-r1/screen-4096/profile-c.json
```

Warm synchronized session prefill was 327.519 ms. Five synchronized decode
samples had median 16.561586 ms/token and range 16.488595 to 16.720950.
The barriered diagnostic ledger measured sync wait 10.763229 ms/token, 64.70%;
async scheduling 4.474542 ms/token, 26.90%; and lazy graph construction
1.394461 ms/token, 8.38%. These are coarse wall phases, not shader durations.
The profiler uses the public session schedule rather than C's pipelined
generator. It cannot establish production recoverable GPU time.

TASK supplies C's prior registered TTFT of 325.9/1714.9/14851.6 ms and an
attention FLOP estimate at 16K. Those motivate the chunk-size hypothesis;
the FLOP estimate is not a measured latency ceiling. PLAN.md distinguishes
the observation, hypothesis, falsifier, and remaining uncertainty.

The installed mlx-lm Qwen3 forward calls mx.fast.scaled_dot_product_attention
through the native KVCache path. Runtime observation of E confirmed BF16
Q shaped [1,16,L,128], K/V shaped [1,8,S,128], causal-string masks for every
multi-token chunk, and None for one-token calls. At 16K the four cache-only
chunks were 4096, 4096, 4096, and 4095 tokens, followed by the final token.
No materialized mask was observed. Native shader identity was not collected.

## Exactness and resource checks

Smoke passed before reuse, after reuse, after the candidate edit, and before
running the probe. All 48 focused tests passed. They include 20 bitwise
RMSNorm cases across widths 128/1024, 10 bitwise RoPE cases, generator ordering,
fresh-cache behavior, and chunk-boundary tests. All bitwise comparisons had
zero mismatches. The oracle guard passed against the dispatch base.

The exactness probe collected the public session loop on all three context
tiers, then compared the fusion session loop, pinned C generator, and E
generator. Every comparison had 0/128 token mismatches at each tier. These
context-tier reference outputs are probes, not replacements for the campaign's
frozen 16-answer semantic corpus. The latter remains untouched and its completed review is recorded above.

E's peak MLX allocations were approximately 1.72/2.108/3.554 GiB at
1K/4K/16K. The paired screen's maximum active-plus-cache snapshot was
5,243,093,368 bytes, below the 12 GiB bound. Swap stayed at 1841.25 MiB,
swapouts stayed at 912331, and all thermal-pressure readings were zero.
Free disk remained above 100 billion bytes. Every model process held both
/tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock.
All such processes exited before this handoff.

## Fixed paired screen

One process loaded one model with the same parity seam objects for C and E.
Each request used fresh KV. The probe loaded C's exact generator from its Git
blob, then alternated CE and EC pair order. It collected six pairs at 1K and
4K and two at 16K. Each timed arm followed one untimed 1K request using that
arm's schedule, matching the registered benchmark's warmup rule. Both arms
were warmed on each tier first. TTFT includes prefill through first token
materialization; TPOT covers the remaining 127 returned tokens. No work or
output count was removed from timing. All measured and warmup outputs matched
the public tokens.

| Tier | Pairs | C TTFT ms | E TTFT ms | E TTFT change | C TPOT ms | E TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 6 | 320.168896 | 318.803813 | -0.426% | 14.274020 | 14.286316 |
| 4K | 6 | 1689.542229 | 1680.518750 | -0.534% | 18.218013 | 18.195560 |
| 16K | 2 | 14282.525146 | 14010.896563 | -1.902% | 33.368556 | 33.287917 |

These are medians of the specified diagnostic samples. Raw ranges and every
sample are retained in paired-samples.jsonl and screen.json. Suite TPOT, the
sum of tier medians, changed from 65.860588 to 65.769793 ms, or -0.137860%.
This small point-estimate change does not establish an accepted gain.

All four prospective eligibility conditions passed:

- E had lower TTFT in 5/6 paired 4K requests.
- E had lower TTFT in both paired 16K requests.
- E's median 1K TTFT did not regress by more than 1%.
- E's suite TPOT did not regress by more than 0.5%.

The screen took 261.35 seconds including warmups. It authorized the single
registered collection documented above. Screen measurements alone did not
establish acceptance. No additional schedule candidate or screen was run.


## Recipe decisions and scope

- prefill-bucket-graph-capture is NOT_APPLICABLE. This experiment changes
  neither CUDA graphs nor MLX compilation scope. Whole-step graph coverage
  remains a separate campaign obligation.
- sdpa-layout-dispatch HELD as an inspection rule. The screen checked actual
  4-D native GQA shapes and causal masks before timing. It does not identify
  a Metal shader or isolate synchronization cost from matrix geometry.
- cross-backend-norm-rope-cast-parity HELD. C's ordered seams were retained,
  bitwise tests and context-tier token comparisons passed, the declared gate
  passed, and all 16 frozen answers are identical.

The compiled recipe list contains three ids. TASK's prose says four. The
compiled list controls and each id is classified exactly once. There are no
legacy-contract warnings or unknown workload parameters.

The provisional mechanism is preserved in screen-4096/recipes/ and extended
in quality-closure/recipes/. These distinguish the hypothesis, local screen,
complete-path worker evidence and pending independent acceptance. No new
maintained recipe or broader direction closure is claimed. Larger chunks,
whole-prompt prefill and overlap were not tried; this task stops after its
single eligible candidate rather than consuming further trials.

## Execution and delivery record

This turn performed one bounded action, quality closure. It did not repeat a
benchmark, screen, or candidate. Trusted submission_preflight from this
execution context returned not_configured because trusted-judge.json is absent.
There is no external best endpoint. The trusted running campaign state and
its incumbent remain authoritative; the candidate is not called a verified best.
The original deadline is 2026-10-25T18:23:44Z and was not extended.

The initial generic command wrapper was rejected before execution by KerSor's
static-target check. Explicit ordinary gate commands then ran once each without
changing any hook or permission. The optional CUDA DeepGEMM warning is the
unchanged reference's fallback on this Metal task; no CUDA probe or dependency
installation ran. Swap remained 1861.94 MiB during quality checks and free disk
was 93 GiB. Both Metal locks were released after collection. No resident model
or background agent remains from this action.

The GitHub Project GraphQL read again returned HTTP 403 rate limiting.
Tracking metadata remains blocked under identity github-project-api-http-403;
no credentials were printed and no remote mutation occurred. The prior benchmark
and screen reports remain in quality-closure/result-before-quality-closure.md.
Their pending-state statements describe the earlier turns and are superseded
by this report. Raw benchmark, screen and frozen semantic evidence are retained.

RESULT.md, HANDOFF.md and runs/** remain untracked or ignored. No source commit
was added after collection. Worker handoff and the native round record are the
last delivery checks. The supervisor owns independent verification and archival.
The task prohibits background agents, so no separate pstack reviewer was spawned.
The worker's own artifact audit does not substitute for that independent review.
No campaign.closed marker was created or modified.

Final CPU smoke passed with exit 0 after report preparation. The receipt is
quality-closure/smoke-final.json. git diff --check passed, tracked source is
clean, and git ls-files confirms RESULT.md, HANDOFF.md and this run's evidence
are not tracked. lsof found no holders of either Metal lock after collection.
The final worker handoff outcome is recorded separately in
quality-closure/worker-handoff.json, so no source-bound evidence is invalidated.

TASK-DONE m4ctx-prefill-r1
