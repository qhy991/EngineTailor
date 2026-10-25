---
slug: m4ctx-pipelined-generate
verdict: FAIL
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: false
regressions: One rejected answer adds an inaccurate terminal-station claim relative to the frozen public original; scheduling causation is unestablished.
metric_name: suite_tpot_ms
metric_before: 70.746840947
metric_after: 67.509132783
metric_direction: lower
metric_level: L2
cell: qwen3-06b-m4-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
recipe_outcomes: decode-retirement-overlap-device-feedback=HELD;prestage-across-the-guard-drain=HELD;host-constant-hoist-unblocks-denoise-capture=NOT_APPLICABLE;per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE
direction_id: m4ctx-pipelined-generate
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The committed token-only pipeline preserves the screened context tokens, but the mandatory frozen-original semantic comparison rejects the added terminal-station assertion. No source admission.
direction_evidence: RESULT.md,runs/m4ctx-pipelined-generate/bench-context/bench-context.json,runs/m4ctx-pipelined-generate/semantic/review.json,runs/m4ctx-pipelined-generate/semantic-check.json
direction_reopen_trigger: An owner-reviewed source-bound resolution of the failed semantic comparison against the same frozen original, followed by separately authorized full qualification. No retries within this task.
summary: One scheduling candidate completed its screen, registered benchmark, numerical gate, negative control and semantic review. Semantic rejection blocks acceptance.
---

The terminal worker verdict is FAIL because the mandatory semantic correctness check is red. The gate field records the separate numerical gate, which is PASS. No code is eligible for integration from this result. The candidate branch changes the fusion benchmark's default generator, hence default_on is true, but this is not a recommendation to enable or merge it.

The exact candidate is 956c66f0bae1d37f8128edfa98d32f3413f71977. Its parent and immutable dispatch subject are bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada. Only enginetailor/models/mlx/candidate_fusion.py and tests/test_mlx_candidate_fusion.py changed. The oracle, judges, suite, runtime, dependencies and frozen original corpus are untouched. This report and all runs evidence remain uncommitted.

## Evidence and hypothesis

Before source edits, the MLX profiler ran under both Metal locks with fusion, B1, BF16, a 1024-token engineering prompt and 128 output steps. The exact command was `python -m enginetailor.models.mlx.profile --candidate-variant fusion --prompt-tokens 1024 --steps 128 --max-context 2048 --output runs/m4ctx-pipelined-generate/profile-before.json` inside the task's lock_run wrapper.

The five steady samples were 15.793469, 15.636401, 15.925857, 15.748385 and 15.764251 ms/token. Median was 15.764251 ms/token. Sixteen barriered diagnostic steps attributed 10.754331 ms/token to synchronization wait, 4.273341 to async submission and 0.755411 to graph construction, respectively 68.13%, 27.07% and 4.79% of diagnostic wall. These are mixed wall phases, not measured GPU kernels or a removable CPU ceiling. Submission may contain backpressure. The artifact retains a stale M1 Pro label, while its actual device manifest identifies M4. No Nsight or CUDA probe was run.

The task's earlier P1 records established session-to-stock gaps of about 1.45/1.29/2.00 ms/token. Its cache-evaluating lookahead lost every pair. That failed evidence was reused rather than repeated. The hypothesis here was that token-only device feedback, with the first token yielded before the second forward, can reduce steady decode TPOT without changing prefill or tokens. The claimed KV donation explanation remains an inference; this trial does not measure KV copy traffic or isolate donation from overlap.

The selected iterator owns a fresh session and native per-layer KV. It keeps the existing 512-token cache-only prefill, feeds argmax arrays to the same model forward, and submits the next decode before reading the preceding token. It evaluates no separate decode cache views and submits no step beyond the requested final token. Direct reuse of stock generate_step was considered but would also change prefill size, streams, log-probability work and trailing lookahead. Public MLX APIs and the installed mlx-lm scheduling pattern were reused without adding those changes. No prefill-size, constant-hoisting or additional hypothesis was tested.

## Paired screening

One process loaded one runner. It used the pinned real-document prompts, six alternating pairs at each tier, fresh KV, B1 and exactly 128 greedy outputs. The 16K tier ran only after positive 1K and 4K paired medians. All 36 timed requests and six warmups matched their trusted session tokens. All eighteen paired TPOT differences were positive. Screen elapsed was 369.779927 seconds, below the 1500-second device allowance.

Median session to candidate TPOT was 15.903738 to 14.730121 ms at 1K, 19.813216 to 18.796693 at 4K, and 34.959126 to 33.699590 at 16K. TTFT was 322.325208 to 321.203625 ms, 1720.722667 to 1720.990208 ms, and 15290.360688 to 15283.980500 ms. These are exploratory request measurements, not acceptance results.

Screen peak process RSS was 1,794,965,504 bytes. Peak MLX allocation was 3,510,306,900 bytes, and maximum observed active plus cache memory was 4,987,498,892 bytes. There was no swap-out increase and no positive swap-used growth. Maximum observed one-minute load was 4.135742, so idle hardware is not claimed. Raw samples, all token IDs and per-request resources are in screen.json. The complete paired table follows.

| Tier | Repeat | Session TTFT ms | Candidate TTFT ms | Session TPOT ms | Candidate TPOT ms | TPOT saving ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0 | 323.409708 | 321.537667 | 15.970624 | 14.815062 | 1.155562 |
| 1024 | 1 | 322.130000 | 321.839250 | 15.858680 | 14.631245 | 1.227435 |
| 1024 | 2 | 321.035083 | 320.869583 | 15.776875 | 15.096234 | 0.680640 |
| 1024 | 3 | 322.520416 | 320.486583 | 15.867927 | 14.617647 | 1.250279 |
| 1024 | 4 | 322.864334 | 320.827833 | 15.939550 | 14.645179 | 1.294370 |
| 1024 | 5 | 320.877125 | 324.152958 | 16.250560 | 14.830410 | 1.420149 |
| 4096 | 0 | 1720.551125 | 1721.511917 | 19.680532 | 18.906668 | 0.773864 |
| 4096 | 1 | 1715.265208 | 1717.061542 | 19.827218 | 18.514470 | 1.312747 |
| 4096 | 2 | 1720.894209 | 1722.703167 | 19.799214 | 18.686718 | 1.112496 |
| 4096 | 3 | 1724.131750 | 1726.558542 | 20.013883 | 18.959192 | 1.054691 |
| 4096 | 4 | 1720.358000 | 1720.468500 | 20.513057 | 19.036048 | 1.477009 |
| 4096 | 5 | 1721.547958 | 1717.146125 | 19.681939 | 18.455340 | 1.226599 |
| 16384 | 0 | 15307.588250 | 15344.322916 | 35.689397 | 34.268659 | 1.420739 |
| 16384 | 1 | 15319.948208 | 15313.920917 | 34.765089 | 33.718022 | 1.047067 |
| 16384 | 2 | 15232.582166 | 15273.855875 | 35.050262 | 33.640341 | 1.409921 |
| 16384 | 3 | 15278.352875 | 15235.550166 | 35.004080 | 33.681158 | 1.322923 |
| 16384 | 4 | 15244.254542 | 15269.779375 | 34.914173 | 33.778469 | 1.135704 |
| 16384 | 5 | 15302.368500 | 15294.105125 | 34.897732 | 33.579526 | 1.318206 |

Screen elapsed 369.779927 seconds. The 1500-second allowance was not exhausted.


## Registered benchmark

Exactly one run used TASK section 1d's launcher with the complete unchanged arguments. It was launched directly, outside lock_run, and the protected benchmark acquired both Metal locks. The launcher changes only `_ancestors` to the current PID, as explicitly authorized for the sandbox. Its SHA-256 is 185a82275cbd3cee93fc8644130e6c1750a2d5ad280e61e67fd8dd236dd873a5. The module and statistical judge were not edited.

`python runs/m4ctx-pipelined-generate/bench_launcher.py run --out runs/m4ctx-pipelined-generate/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`

The receipt binds the baseline to .task-base and the candidate to the clean committed source. It records 10 total blocks, 10 valid blocks, tokens_ok=True, and contended=False. Resource stop is None. The A/A twin is a second visit label on the baseline process, as implemented by the protected benchmark. There are three model processes, not four independent models.

Host observations across collection are {"collection_seconds": 2381.3434307575226, "max_one_minute_load": 3.927734375, "max_swap_used_growth_mb": 0.0, "max_thermal_pressure": 0, "min_disk_free_bytes": 101824720896, "swapouts_end": 857791, "swapouts_start": 847181}. The protected arms enforce their 12 GiB guard after each request, but the receipt only retains each arm's initial memory snapshot; it does not establish a recorded peak RSS for the entire registered run. The screen retains its own measured memory peaks separately.

Swap-outs rose from 847181 at startup to 857791 before the first measured block, during loading and warmup. They stayed at 857791 throughout all ten measured blocks and shutdown. No observed swap-used value exceeded the run's start value. The protected calibration marked all blocks uncontaminated. This does not assert that startup was free of swap activity.

Suite TPOT before and after are 70.746841 and 67.509133 ms. Each value is the median across valid blocks of the sum of the three per-tier geometric means of that arm's two visits. The registered Hodges-Lehmann gain and Wilcoxon result are reported separately below. No contaminated block is used in those headline values.

Per-tier medians from the protected receipt follow. If no valid blocks exist, the protected summary falls back to all collected blocks and must be treated as descriptive only.

### TPOT in milliseconds

| Context | Baseline | Candidate | Twin | Stock MLX |
|---:|---:|---:|---:|---:|
| 1024 | 15.780187 | 14.559211 | 15.805703 | 14.534065 |
| 4096 | 19.844615 | 18.569082 | 19.980717 | 18.474743 |
| 16384 | 35.047713 | 33.766043 | 35.002036 | 33.372032 |
### TTFT in milliseconds

| Context | Baseline | Candidate | Twin | Stock MLX |
|---:|---:|---:|---:|---:|
| 1024 | 321.135292 | 320.773272 | 320.552188 | 324.189333 |
| 4096 | 1727.780813 | 1724.229209 | 1728.791958 | 1668.241708 |
| 16384 | 15040.297771 | 15008.531271 | 15098.673334 | 14461.836604 |

### MLX ratios

| Context | Baseline TPOT/MLX | Candidate TPOT/MLX | Baseline TTFT/MLX | Candidate TTFT/MLX |
|---:|---:|---:|---:|---:|
| 1024 | 1.080694 | 0.998812 | 0.988994 | 0.991579 |
| 4096 | 1.069964 | 1.007516 | 1.034879 | 1.033405 |
| 16384 | 1.051659 | 1.011992 | 1.045425 | 1.046860 |

The verdict reasons are preserved verbatim.

> candidate TPOT slower than MLX at 4096,16384

```json
{
  "valid_blocks": 10,
  "required_blocks": 10,
  "reasons": [
    "candidate TPOT slower than MLX at 4096,16384"
  ],
  "tpot": {
    "blocks": 10,
    "workload_gain": 0.055239202300675805,
    "p_faster": 0.0009765625,
    "p_slower": 1.0,
    "cells": {
      "1024": {
        "baseline_ms": 15.783951240340143,
        "candidate_ms": 14.583051415513404,
        "baseline_cv": 0.010188130623966294,
        "candidate_cv": 0.018709871179784163,
        "median_gain": 0.08442110396868788,
        "p_faster": 0.0009765625,
        "p_slower": 1.0
      },
      "4096": {
        "baseline_ms": 19.867700506548765,
        "candidate_ms": 18.574157048088622,
        "baseline_cv": 0.013496199526345941,
        "candidate_cv": 0.011344463456623577,
        "median_gain": 0.07049032909857507,
        "p_faster": 0.0009765625,
        "p_slower": 1.0
      },
      "16384": {
        "baseline_ms": 35.024084471265425,
        "candidate_ms": 33.919233400247144,
        "baseline_cv": 0.01828064057025095,
        "candidate_cv": 0.013591057298740827,
        "median_gain": 0.03746729874680151,
        "p_faster": 0.0009765625,
        "p_slower": 1.0
      }
    },
    "no_cell_regression": true,
    "admitted": true
  },
  "tpot_twin": {
    "blocks": 10,
    "workload_gain": -0.0036968788027039734,
    "p_faster": 0.7841796875,
    "p_slower": 0.24609375,
    "cells": {
      "1024": {
        "baseline_ms": 15.783951240340143,
        "candidate_ms": 15.873414562419327,
        "baseline_cv": 0.010188130623966294,
        "candidate_cv": 0.028349630441507703,
        "median_gain": -0.002175896843223954,
        "p_faster": 0.8837890625,
        "p_slower": 0.1376953125
      },
      "4096": {
        "baseline_ms": 19.867700506548765,
        "candidate_ms": 20.077467786482785,
        "baseline_cv": 0.013496199526345941,
        "candidate_cv": 0.01893400597049494,
        "median_gain": -0.00565008719377351,
        "p_faster": 0.947265625,
        "p_slower": 0.0654296875
      },
      "16384": {
        "baseline_ms": 35.024084471265425,
        "candidate_ms": 35.02981003647457,
        "baseline_cv": 0.01828064057025095,
        "candidate_cv": 0.023040202531760107,
        "median_gain": 0.0041255853518430315,
        "p_faster": 0.1611328125,
        "p_slower": 0.8623046875
      }
    },
    "usable": true
  },
  "tpot_mlx_ratio": {
    "baseline": {
      "1024": 1.0806943754642129,
      "4096": 1.0699644030670123,
      "16384": 1.051659458677624
    },
    "candidate": {
      "1024": 0.9988120075252427,
      "4096": 1.007516166635031,
      "16384": 1.0119924386879942
    }
  },
  "ttft": {
    "blocks": 10,
    "workload_gain": -0.001466922811186655,
    "p_faster": 0.7841796875,
    "p_slower": 0.24609375,
    "cells": {
      "1024": {
        "baseline_ms": 320.9594419425145,
        "candidate_ms": 321.34396687004084,
        "baseline_cv": 0.004132528198524022,
        "candidate_cv": 0.014089954763589284,
        "median_gain": -0.0012882555165800158,
        "p_faster": 0.7841796875,
        "p_slower": 0.24609375
      },
      "4096": {
        "baseline_ms": 1728.9296029828074,
        "candidate_ms": 1725.4223315797235,
        "baseline_cv": 0.00732914237647614,
        "candidate_cv": 0.015960272163559722,
        "median_gain": -0.0007125477530009717,
        "p_faster": 0.7216796875,
        "p_slower": 0.3125
      },
      "16384": {
        "baseline_ms": 15019.591270194209,
        "candidate_ms": 15018.586291841271,
        "baseline_cv": 0.00822105478947914,
        "candidate_cv": 0.009532872995092393,
        "median_gain": -0.0012566329490499076,
        "p_faster": 0.7841796875,
        "p_slower": 0.24609375
      }
    },
    "no_cell_regression": true,
    "admitted": false
  },
  "ttft_twin": {
    "blocks": 10,
    "workload_gain": -0.001307299092532604,
    "p_faster": 0.75390625,
    "p_slower": 0.2783203125,
    "cells": {
      "1024": {
        "baseline_ms": 320.9594419425145,
        "candidate_ms": 320.59005042655497,
        "baseline_cv": 0.004132528198524022,
        "candidate_cv": 0.0074792783583755755,
        "median_gain": 0.0005815831436771352,
        "p_faster": 0.5771484375,
        "p_slower": 0.4609375
      },
      "4096": {
        "baseline_ms": 1728.9296029828074,
        "candidate_ms": 1731.8377803799128,
        "baseline_cv": 0.00732914237647614,
        "candidate_cv": 0.013828677712607849,
        "median_gain": -0.004128634340670519,
        "p_faster": 0.947265625,
        "p_slower": 0.0654296875
      },
      "16384": {
        "baseline_ms": 15019.591270194209,
        "candidate_ms": 15072.397691312057,
        "baseline_cv": 0.00822105478947914,
        "candidate_cv": 0.00958762264798547,
        "median_gain": -0.000575600468788511,
        "p_faster": 0.7216796875,
        "p_slower": 0.3125
      }
    },
    "usable": true
  },
  "ttft_mlx_ratio": {
    "baseline": {
      "1024": 0.9889935893880433,
      "4096": 1.0348785639359934,
      "16384": 1.045424987453889
    },
    "candidate": {
      "1024": 0.9915790995261726,
      "4096": 1.0334047638156303,
      "16384": 1.0468601999256426
    }
  },
  "admitted": false
}
```

The protected benchmark printed `BENCH REJECT reasons=candidate TPOT slower than MLX at 4096,16384`. This is the only reason, and TASK's dated amendment explicitly waives it. The performance portion therefore satisfies the task: ten valid blocks, TPOT admitted with registered paired gain 0.0552392023 and p=0.0009765625, no TTFT cell regression, usable TPOT and TTFT twins, and tokens_ok. The TTFT admitted=false field means no significant TTFT improvement; the task requires its no_cell_regression=true field, not a TTFT speedup. The paired gain estimator and the ratio of the two headline medians are different summaries and must not be interchanged.

The task's MLX floor waiver does not waive TTFT, sample count, twin usability, tokens, or semantic review. Passing the performance portion cannot clear this task's failed semantic comparison. The single run was not repeated.

## Numerical and semantic quality

The unchanged dispatch subject's earlier task reported 222/222 numerical agreement and a 0/222 corrupt control. This committed candidate again produced GATE PASS at 222/222, Chinese 109/109 and English 113/113. CONTROL PASS convicted corruption at 0/222 in both languages. Each was run once under both locks. Raw per-question counts and all five timing samples are in gate.json and control.json. The gate's synchronized engineering timing was 15.335052 ms/token at a 512-token prompt. It uses the session path and is not the new generator's suite performance.

The trusted semantic collector reused the original corpus exactly. It compared original public source bce1c8167b2e0b3f4a5379c93dc95e5fb8d8aada with candidate fusion source 956c66f0bae1d37f8128edfa98d32f3413f71977. The reference is the campaign's original-output directory. The request and receipt pin suite, inputs, checkpoint, source and original-output hashes. No original was regenerated, overwritten or replaced.

The semantic suite SHA-256 is 502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a; the original-output SHA-256 is f6ac662ace80412bce28e927b87f6c3186cbafe56365b6975fe081d6284c85b8; the paired-output SHA-256 is 9ffe5fb956f684f3f791cabe567fb60e6c358b24b842dc2afbde33e3cb00f99f. Full output pairs, finish reasons, provenance and the rejected review remain beside this receipt. The unchanged-function AST audit is source-scope.json.

Reviewer Codex gpt-6-astra /root read all sixteen complete paired answers and finish/readability records. Fourteen are identical. The English Voldemort answer changes “Voldemort's full name is **Harry James Potter**.” to “Voldemort's original full name is **Harry James Potter**.” The false identity is unchanged, and the added qualifier follows the question, so that pair is equivalent relative to the original error.

The Chinese platform answer changes “霍格沃茨特快列车从伦敦的**伦敦站**出发。” to “霍格沃茨特快列车从伦敦的**伦敦站**出发，终点站是**霍格沃茨**。” Both already miss the requested correct departure details. The candidate additionally names Hogwarts as the terminal station. The [official Hogsmeade station entry](https://www.harrypotter.com/fact-file/locations/hogsmeade-station) identifies Hogsmeade as the final stop. This additional concrete station claim is a regression relative to the frozen original, not a correction of its old mistake. No truncation or unreadable text was observed.

The validator exited 1 with `SEMANTIC EVIDENCE REJECTED: platform: unresolved or regressed semantic review (regression)`. The failed review remains in semantic/review.json. The collector invokes the unchanged session forward, not generate_tokens. Its original and candidate variants differ, so this evidence does not establish that the new generator caused the answer difference. That causal limitation does not authorize changing the frozen corpus or relabeling the rejected pair as equivalent.

## Recipe decisions and verification

decode-retirement-overlap-device-feedback=HELD for local screening transfer only. It led to device token feedback and deferred scalar retirement. No CUDA graphs, serving throughput claim or independent acceptance is transferred.

prestage-across-the-guard-drain=HELD for local screening transfer only. It led to submitting the next decode before the current item read, while preserving first-token retirement and the final-step bound. The numerical magnitude from the B200 recipe is not transferred.

host-constant-hoist-unblocks-denoise-capture=NOT_APPLICABLE. No constant hoist or capture work was needed for the one scheduling hypothesis, and no value-dependent host scalar was reclassified as constant.

per-call-orchestration-cache-fixed-contract=NOT_APPLICABLE. Every request retains fresh KV. No cross-request mask, state or graph cache was introduced. Its warning about component sums prevented claiming the profile's mixed spans as a recoverable host ceiling.

A conditional transfer note is under runs/m4ctx-pipelined-generate/recipes/. It explicitly distinguishes the source mechanism, local timing evidence and failed acceptance. No new runtime variant or root recipe was added outside the source allowlist.

CPU smoke passed initially and after every source/test edit, including the final documentation change. All thirteen focused tests passed under both Metal locks. They cover submission order, first-token behavior, exact output counts, no extra final step, and fresh-cache token parity on a tiny BF16 Qwen3 case including a 515-token prefill. The oracle guard passed on the worktree and final committed branch. The final diff is restricted to the two allowed paths.

The pstack Model the Domain principle kept the generator state request-owned. Sequence Work into Verifiable Units put smoke and focused checks before model screening. Explain the Number kept the screen, engineering profile, registered timing and semantic verdict separate. Prove It Works required reading all full answer pairs, which exposed the acceptance blocker. The user forbids background agents, so exploration and review were sequential. No independent reviewer or supervisor acceptance is claimed by this worker.

## Preparation, boundaries and handoff

The v2 compiled contract has no legacy warnings. The native campaign and worker were running at entry. No prior local LATEST.md or handoff existed. Trusted submission_preflight returned not_configured, and trusted-judge.json was absent, so no external best-action endpoint was available. The immutable dispatch seed equaled the trusted campaign integration head and was used as the fixed subject, not described as a newly verified best.

The Project README GraphQL request returned HTTP 403 rate limiting. Tracking metadata could not be updated. The immutable shared venv was consumed without installing or changing packages. Installed MLX was 0.31.2, mlx-lm 0.31.3 and torch 2.12.1. The observed OS was macOS 27.0.1 while the intake's broad stack label says 27.0. Gate output's optional deep_gemm fallback warning belongs to the unchanged reference path on this non-CUDA target; no required MLX import was missing or repaired.

An initial guard.sh path attempt found no file, and a --help attempt was interpreted as a branch by guard.py. Neither was a source violation. The documented branch/worktree invocation subsequently passed. Git commit reported a packed-refs.lock housekeeping permission warning but exited zero; HEAD and its committed source were checked independently. No refs were force-updated and no remote push was attempted.

The native turn contains one hypothesis, one screening candidate, one registered benchmark, one numeric gate, one corrupt control and one frozen-original semantic comparison. The original worker deadline remains 2026-10-25T13:03:48Z. The task and acceptance set were not shortened or extended. The supervisor owns independent verification, archival and any integration decision. The worker did not create or modify campaign.closed.

Reopening requires an owner-reviewed, source-bound resolution of the failed semantic comparison against the same frozen original and full authorized qualification. This is not a closed hardware frontier or proof that pipelining cannot help. No next task is recommended. Archive this failed worker result and preserve its exact source diff, raw measurements and rejected interpretation.

TASK-DONE m4ctx-pipelined-generate
