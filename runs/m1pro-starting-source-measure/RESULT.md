---
slug: m1pro-starting-source-measure
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_tpot_ms
metric_before: 52.667
metric_after: 52.705
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen3-06b-m1pro-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: compile-fusion-of-parity-mandated-seams=HELD;parity-seam-table-memoization=HELD
direction_id: m1pro-starting-source-measure
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The unchanged dispatch tip (2ea2907b, fusion) measures 11.103/14.395/27.168 ms TPOT and 400.2/2083.4/18178.3 ms TTFT medians at 1K/4K/16K on this M1 Pro and is now FASTER than stock mlx_lm at every tier (tpot_mlx_ratio 0.9893/0.9864/0.9846; ttft_mlx_ratio 0.9881/0.9722/0.9536), with GATE PASS 216/218 and CONTROL PASS, but the registered bench's token_equal clause fails: the fusion generator's greedy tokens differ from the engine's own trusted session loop at every tier (first divergence token 16/59/5), so bench-context.json records tokens_ok=false and the win bar's "tokens equal to the trusted session loop" item is not met by the unchanged source.
direction_evidence: RESULT.md,runs/m1pro-starting-source-measure/bench-context/bench-context.json,runs/m1pro-starting-source-measure/gate/gate.log,runs/m1pro-starting-source-measure/gate/control.log,runs/m1pro-starting-source-measure/profile-1k.json,runs/m1pro-starting-source-measure/profile-16k.json,runs/m1pro-starting-source-measure/semantic/review.json,runs/m1pro-starting-source-measure/probes/token_divergence.json,runs/m1pro-starting-source-measure/probes/divergence_cause.json
direction_reopen_trigger: A source change that makes candidate_fusion.generate_tokens token-identical to the trusted session loop on this chip (probe points at the 4096-token _prefill_logits chunk boundary versus prefill_logits' 512-token chunks; pre-sizing and the direct decode call are neutral), then a fresh 10-valid-block registered bench on the changed candidate plus the unchanged gate/control and semantic review. Timing of the unchanged tip is already recorded here and does not need re-measuring.
summary: Read-only A/A measurement of the M1 Pro starting source; complete 10-valid-block bench (3 of 13 blocks void, contended), gate and control green, 1K/16K profiles and a 16/16-identical semantic review, base table recorded — but the tip's fusion generator is not token-equal to its own trusted session loop (16/59/5), so the bench's tokens_ok and therefore the registered win bar are not met.
---

# RESULT — m1pro-starting-source-measure (read-only base measurement on M1 Pro)

## 0. What this is and what was not touched

`change_class: measurement`, `integration_policy: archive_only`. Dispatch HEAD
is `.task-base` `2ea2907bf5d004e9ff88937de035a8a26199db0e` and stays there; no
tracked file was edited (`git status --porcelain --untracked-files=no` is
empty). No candidate source was built or admitted. `python -m enginetailor.smoke`
printed **SMOKE PASS** before the experiments.

Arms and provenance, as bound by the bench receipt:

| arm | source commit | variant | dirty |
|---|---|---|---|
| baseline | `2ea2907b` (`.task-base`, `git archive`) | fusion | — |
| candidate | `2ea2907b` (this checkout) | fusion | false |
| mlx | stock `mlx_lm.load` + `mlx_lm.generate.generate_step`, same weights | — | — |
| twin | second A/A visit label of the baseline process | fusion | — |

Both engine arms report the same `candidate_fusion.py` sha256
`453c596cf48fd9b500799426ad2aaa169937f4cf9569a6e507a16103d7652ea8`,
mlx 0.31.2 / mlx-lm 0.31.3, BF16 weights and BF16 KV.

### Host accommodation required to run the registered command (no judge change)

This worker session has no audit session and the host denies *every* setuid
exec with EPERM; macOS 27 ships `/bin/ps` setuid, so the registered
`bench_context run` died in `hold_locks() -> _ancestors()` with
`PermissionError: [Errno 1] Operation not permitted: '/bin/ps'` (direct
`/bin/ps`, `os.execv`, nested `sandbox-exec`, and `osascript` all fail;
`sudo`/`su`/`login` fail identically; `pgrep`/`lsof`/`vm_stat`/`sysctl` work).
Full evidence: `runs/m1pro-starting-source-measure/env-ps-shim/BLOCK.md`.

The registered argv was run unmodified with a `sitecustomize.py` on
`PYTHONPATH` that answers only `['/bin/ps','-o','ppid=','-p',<pid>]` from the
same kernel structure ps reads (`libproc.proc_pidinfo`, `pbi_ppid`) and passes
everything else through. Arms are launched with `-P` and `PYTHONPATH` removed,
so no measured process imported it; Metal locks are still real `flock(2)`
locks. It touches no timing, token, gate or semantic path.

## 1. Registered bench — A/A, 10 valid blocks (contended)

Command (exact contract argv):
`python -m enginetailor.models.mlx.bench_context run --out runs/m1pro-starting-source-measure/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`

13 blocks ran, 3 were contaminated (swap/thermal/load), 10 valid — meets
`--blocks 10`. Host load was 4.56–4.84, so the run is **contended**
(`contended: true`); rules unchanged. Swap 920 MB → 1334 MB, below the 4 GiB
stop. `tpot_twin.usable=true` and `ttft_twin.usable=true` (noise calibration
A/A workload gain +0.00021 ms, p=0.46).

Per-tier medians over the 10 valid blocks (`bench-context.json` → `medians`):

| tier | arm | TTFT ms | TPOT ms | TPOT / MLX | TTFT / MLX |
|---:|---|---:|---:|---:|---:|
| 1024 | baseline (base) | 400.199 | 11.1033 | 0.9893 | 0.9881 |
| 1024 | candidate (same) | 399.748 | 11.0935 | 0.9881 | 0.9872 |
| 1024 | twin (A/A) | 400.610 | 11.0844 | — | — |
| 1024 | stock MLX | 404.969 | 11.2511 | 1.0000 | 1.0000 |
| 4096 | baseline | 2083.422 | 14.3953 | 0.9864 | 0.9722 |
| 4096 | candidate | 2081.408 | 14.4131 | 0.9878 | 0.9689 |
| 4096 | twin | 2084.046 | 14.4010 | — | — |
| 4096 | stock MLX | 2144.829 | 14.5880 | 1.0000 | 1.0000 |
| 16384 | baseline | 18178.283 | 27.1680 | 0.9846 | 0.9536 |
| 16384 | candidate | 18167.468 | 27.1987 | 0.9845 | 0.9527 |
| 16384 | twin | 18173.537 | 27.1713 | — | — |
| 16384 | stock MLX | 19312.659 | 27.5688 | 1.0000 | 1.0000 |

Suite TPOT (equal-weight sum of tier medians, lower is better):
**baseline 52.667 ms, candidate 52.705 ms, twin 52.657 ms, stock MLX 53.408 ms.**
The A/A difference is noise (per-block cells, `tpot.median_gain` +0.0018 /
−0.0013 / −0.0013 ms; workload gain −0.00033 ms, p_faster 0.65; no cell
regression). `BENCH REJECT reasons=TPOT verdict not admitted; engine tokens
unstable or differ from the trusted session loop`. The first reason is
expected and explicitly not required for an A/A baseline; the second is a
real win-bar miss, explained in §1b.

Full verdict block from `runs/m1pro-starting-source-measure/bench-context/bench-context.json`:

```json
{
 "valid_blocks": 10,
 "required_blocks": 10,
 "primary": "tpot",
 "weights": {
  "tpot": {
   "1024": 1,
   "4096": 1,
   "16384": 1
  },
  "ttft": {
   "1024": 1,
   "4096": 1,
   "16384": 1
  }
 },
 "reasons": [
  "TPOT verdict not admitted",
  "engine tokens unstable or differ from the trusted session loop"
 ],
 "tpot": {
  "blocks": 10,
  "workload_gain": -0.00033456427359513334,
  "p_faster": 0.65234375,
  "p_slower": 0.384765625,
  "cells": {
   "1024": {
    "baseline_ms": 11.113701858099276,
    "candidate_ms": 11.089542372863114,
    "baseline_cv": 0.006189685756935534,
    "candidate_cv": 0.006025278138915043,
    "median_gain": 0.0017624203272907865,
    "p_faster": 0.0068359375,
    "p_slower": 0.9951171875
   },
   "4096": {
    "baseline_ms": 14.394703853092643,
    "candidate_ms": 14.418767335522379,
    "baseline_cv": 0.005360967596556407,
    "candidate_cv": 0.007509829172906504,
    "median_gain": -0.001293359797531763,
    "p_faster": 0.75390625,
    "p_slower": 0.2783203125
   },
   "16384": {
    "baseline_ms": 27.19773712245687,
    "candidate_ms": 27.20313157776517,
    "baseline_cv": 0.0053934982095488445,
    "candidate_cv": 0.0035155248375380753,
    "median_gain": -0.0012778635918080012,
    "p_faster": 0.7841796875,
    "p_slower": 0.24609375
   }
  },
  "no_cell_regression": true,
  "admitted": false
 },
 "tpot_twin": {
  "blocks": 10,
  "workload_gain": 0.0002092362703465479,
  "p_faster": 0.4609375,
  "p_slower": 0.5771484375,
  "cells": {
   "1024": {
    "baseline_ms": 11.113701858099276,
    "candidate_ms": 11.042397985803188,
    "baseline_cv": 0.006189685756935534,
    "candidate_cv": 0.0028747579044976533,
    "median_gain": 0.003826914170890768,
    "p_faster": 0.052734375,
    "p_slower": 0.9580078125
   },
   "4096": {
    "baseline_ms": 14.394703853092643,
    "candidate_ms": 14.430513653976256,
    "baseline_cv": 0.005360967596556407,
    "candidate_cv": 0.0049972664810488225,
    "median_gain": -0.0018441061873181333,
    "p_faster": 0.8388671875,
    "p_slower": 0.1875
   },
   "16384": {
    "baseline_ms": 27.19773712245687,
    "candidate_ms": 27.194032012191236,
    "baseline_cv": 0.0053934982095488445,
    "candidate_cv": 0.005827848752435534,
    "median_gain": 0.00119736421919472,
    "p_faster": 0.4609375,
    "p_slower": 0.5771484375
   }
  },
  "usable": true
 },
 "tpot_mlx_ratio": {
  "baseline": {
   "1024": 0.9893031830275569,
   "4096": 0.9864285161359451,
   "16384": 0.984556575705051
  },
  "candidate": {
   "1024": 0.9881186596951483,
   "4096": 0.9878300440381835,
   "16384": 0.9844611897621058
  }
 },
 "ttft": {
  "blocks": 10,
  "workload_gain": 0.00107731033101377,
  "p_faster": 0.0654296875,
  "p_slower": 0.947265625,
  "cells": {
   "1024": {
    "baseline_ms": 400.83465432887385,
    "candidate_ms": 399.55275151363435,
    "baseline_cv": 0.0055565474855593,
    "candidate_cv": 0.0033447759390748985,
    "median_gain": 0.00303493802461704,
    "p_faster": 0.34765625,
    "p_slower": 0.6875
   },
   "4096": {
    "baseline_ms": 2086.0597279757517,
    "candidate_ms": 2083.722796297424,
    "baseline_cv": 0.0048049213189501165,
    "candidate_cv": 0.0038064042289620986,
    "median_gain": 0.0016315184605693496,
    "p_faster": 0.1875,
    "p_slower": 0.8388671875
   },
   "16384": {
    "baseline_ms": 18183.143761316536,
    "candidate_ms": 18166.01073970888,
    "baseline_cv": 0.0021926599066438702,
    "candidate_cv": 0.0012396558034628643,
    "median_gain": 0.0009093737320659969,
    "p_faster": 0.0654296875,
    "p_slower": 0.947265625
   }
  },
  "no_cell_regression": true,
  "admitted": false
 },
 "ttft_twin": {
  "blocks": 10,
  "workload_gain": 0.0006220814743624982,
  "p_faster": 0.2158203125,
  "p_slower": 0.8125,
  "cells": {
   "1024": {
    "baseline_ms": 400.83465432887385,
    "candidate_ms": 400.1117523387903,
    "baseline_cv": 0.0055565474855593,
    "candidate_cv": 0.002209726496290688,
    "median_gain": 0.0017004980340131093,
    "p_faster": 0.4228515625,
    "p_slower": 0.615234375
   },
   "4096": {
    "baseline_ms": 2086.0597279757517,
    "candidate_ms": 2085.1454403227644,
    "baseline_cv": 0.0048049213189501165,
    "candidate_cv": 0.004354726451103759,
    "median_gain": -0.0011368717346993606,
    "p_faster": 0.75390625,
    "p_slower": 0.2783203125
   },
   "16384": {
    "baseline_ms": 18183.143761316536,
    "candidate_ms": 18173.428613505384,
    "baseline_cv": 0.0021926599066438702,
    "candidate_cv": 0.002779000680429914,
    "median_gain": 0.0007602487984524957,
    "p_faster": 0.24609375,
    "p_slower": 0.7841796875
   }
  },
  "usable": true
 },
 "ttft_mlx_ratio": {
  "baseline": {
   "1024": 0.9880952365503726,
   "4096": 0.9722119612423348,
   "16384": 0.9535861806637347
  },
  "candidate": {
   "1024": 0.9872424066961193,
   "4096": 0.9688755943761138,
   "16384": 0.9527159061580511
  }
 },
 "admitted": false
}
```

### 1b. Why `tokens_ok` is false — the tip is not token-equal to its own trusted loop

`bench_context` requires each engine arm's `run` tokens to equal that arm's
`reference` tokens (`greedy_tokens(runner.new_session, ids, 128)`, i.e. the
512-token-chunk trusted session loop) at warmup, and to stay stable across
visits. On this chip the unchanged tip fails that comparison at every tier.
Read-only probes (`probes/token_divergence.json`, `probes/divergence_cause.json`):

| tier | fusion generator vs trusted session loop | first differing token |
|---:|---|---:|
| 1024 | differ | 16 |
| 4096 | differ | 59 |
| 16384 | differ | 5 |

The generator is deterministic (`gen_deterministic: true`, byte-identical over
repeated runs), and the two engine arms agree with each other; the mismatch is
strictly generator-vs-session-loop. An ablation of the generator's unqualified
pieces at 1K isolates it to prefill chunking, not pre-sizing or the direct
decode call:

| generator variant | equals trusted loop? | first diff |
|---|---|---:|
| presize + 4096-chunk prefill + direct decode (production path) | no | 16 |
| no presize + 4096-chunk prefill + direct decode | no | 16 |
| presize + session `prefill_top1` (512 chunks) + direct decode | **yes** | — |
| presize + 4096-chunk prefill + `decode_top1` | no | 16 |

`candidate_fusion._prefill_logits` chunks at 4096 (and only `mx.eval`s the
cache state between chunks); the trusted loop's `prefill_logits` chunks at 512
and `mx.synchronize()`s. Different chunk boundaries select different Metal
attention tilings, so the logits move by a few ULP and a near-tie argmax flips
at decode step 5–59; greedy decoding then diverges. This is exactly the
"4096-token cache-only prefill … unqualified until the composed r3 screen"
note in the source docstring, now measured: it is a **numeric non-equality,
not a crash or a wrong-answer class**, and the 98 % gate still passes. But the
registered win bar asks for token equality with the trusted loop, so the
unchanged starting source does not meet it.

## 2. Gate and negative control (unchanged source)

`python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
(under both Metal locks):

- **GATE PASS** — 216/218 top-1 (99.083 %), zh 103/105 (98.095 %), en 113/113
  (100 %), 16 independent requests, suite sha256 `502afb11…`.
- Timing record: median 12.908390 ms/token, 77.47 tok/s, 127 timed tokens,
  peak 1.94 GB. (`runs/m1pro-starting-source-measure/gate/gate.log`)

`--negative-control`: all 218 corrupted predictions mismatch (zh 0/105, en
0/113) → **CONTROL PASS** (`runs/m1pro-starting-source-measure/gate/control.log`).

## 3. Profiles at 1K and 16K (fusion, both locks)

`profile-1k.json` (`--prompt-tokens 1024 --max-context 1152`):

- prefill synchronized wall: cold **1252.020 ms**, warm **446.614 ms**
  (cold−warm 805.406 ms first-use cost).
- steady synchronized decode: **13.531 ms/token** (5 repeats; 73.90 tok/s).
- 16 barriered diagnostic steps: `sync_wait` 9.552 ms (69.4 %),
  `async_schedule` 2.391 ms (17.4 %), `lazy_graph_build` 1.820 ms (13.2 %);
  host/control zero-cost ceiling 4.215 ms (30.6 %).
- peak active+cache 2.05 GB.

`profile-16k.json` (`--prompt-tokens 16384 --max-context 16512`):

- prefill synchronized wall: cold **22051.972 ms**, warm **20716.236 ms**
  (cold−warm 1335.736 ms).
- steady synchronized decode: **30.094 ms/token** (5 repeats; 33.23 tok/s).
- diagnostic steps: `async_schedule` **20.169 ms (63.1 %)**, `sync_wait`
  10.090 ms (31.6 %), `lazy_graph_build` 1.689 ms (5.3 %); zero-cost ceiling
  21.863 ms (68.4 %). At 16K the submit/queue-backpressure phase, not host
  graph building, is the dominant wall term in both window-1 and this run.
- peak active+cache 3.93 GB (no arm approached the 12 GiB guard).

Profile steady decode is deliberately not the bench TPOT: the profiler uses a
synthetic exact-length prompt, 5 synchronized repeats, and includes its own
prefill policy; the registered TPOT numbers above are the authority.

**Does window-1's residual attribution still describe the tip?** No. Window 1
measured fusion **slower** than stock `mlx_lm` (ratios 1.0946/1.0762/1.0684 at
1K/4K/16K) and split that residual into padded-KV masked SDPA ≈42 % (16K) and
the session/seam host path ≈49 %. On this tip the residual is gone: fusion is
**faster than stock MLX at every tier** (0.9893/0.9864/0.9846), and the 16K
barriered ledger puts 63 % of diagnostic wall in `async_schedule` (Metal queue
backpressure) versus the earlier host-path attribution. There is no positive
residual left to attribute at these tiers; what remains is ~1.1–1.6 % of
headroom *over* stock MLX.

## 4. Semantic review

`orchestrate/semantic_compare.py` with the frozen reference
`campaigns/qwen3-m1pro-ctx-20261026-r3/original-output`, baseline `2ea2907b`
(public) vs candidate `2ea2907b` (fusion), suite
`targets/qwen3-06b-m4-bf16/optimization-qa.json`, runtime `mlx-m1pro`.
Collection in `runs/m1pro-starting-source-measure/semantic/`:
**16/16 pairs identical** (exact text/token/stop output, including the
original's own factual errors), so no changed-answer judgment was required.
`--check-review` → `SEMANTIC REVIEW ACCEPTED`. The 216/218 gate and 16/16
identical semantic pairs are consistent: the bench token mismatch is against
the engine's *own* session loop on different prefill chunking, not against the
frozen original answers.

## 5. The measured base table later tasks should cite

Unchanged source `2ea2907b` (fusion), M1 Pro 16 GB, BF16, batch 1, fresh KV,
128 greedy tokens, 10 valid ABBA/BAAB blocks, contended host:

| tier | TPOT median ms | TTFT median ms | TPOT/MLX | TTFT/MLX |
|---:|---:|---:|---:|---:|
| 1024 | 11.103 | 400.20 | 0.9893 | 0.9881 |
| 4096 | 14.395 | 2083.42 | 0.9864 | 0.9722 |
| 16384 | 27.168 | 18178.28 | 0.9846 | 0.9536 |
| suite (Σ TPOT) | 52.667 | — | 53.408 ms stock MLX | — |

Caveats later tasks must carry: (a) the host was contended (load ~4.6–4.8),
3/13 blocks void — absolute numbers may shift a percent on a quiet host;
(b) `tokens_ok=false` for the unchanged tip (generator vs trusted loop, §1b),
so any later candidate must re-establish token equality, not merely inherit
this base; (c) the MLX floor is now *below* 1.00, i.e. the engine is ahead of
stock MLX on this chip by ~1.1–1.6 %.

## 6. Hypothesis and decision

Falsifiable claim tested by this measurement: "the M4-merged tip reproduces or
improves window-1's TPOT/MLX ratio on this chip **and** its fusion generator is
token-equal to the engine's trusted session loop."

- First clause **confirmed** (and better than the owner's 1.04–1.07 forecast:
  measured 0.989/0.986/0.985).
- Second clause **falsified** at 1K/4K/16K (first divergence 16/59/5), caused by
  the 4096-token prefill chunk boundary, not by KV pre-sizing or the decode
  call.

Decision: **STOP** for this direction as dispatched. The measurement is
complete and its timing evidence stands, but the registered win bar requires
`tokens_ok` and the unchanged source cannot supply it. This is a measured
source property, not an implementation block and not a gate failure; the gate,
control and semantic review are all green. Reopen with a source change that
makes the generator token-identical to the trusted loop (align the prefill
chunk boundary to 512 or prove the 4096 schedule bit-equal), followed by a
fresh 10-valid-block registered bench and the unchanged gate/control/semantic
review. No source was admitted here (`integration_policy: archive_only`).

## 7. Deviations and notes

- `/bin/ps` is EPERM-blocked host-wide; the registered bench argv was run
  unmodified with the documented `libproc` ancestor-walk accommodation
  (`env-ps-shim/`). Everything else ran exactly as dispatched.
- Profiles were produced with explicit `--prompt-tokens 1024/16384` and
  matching `--max-context 1152/16512` because the task's single profile
  command pins `--output` but not tiers; two JSON receipts are kept instead of
  one, per the win bar's "a 1K and 16K profile JSON".
- Raw per-arm outputs were not kept (arms are resident subprocesses); only the
  bench JSON, logs, profiles, probes and semantic pair files are retained.
- One failed attempt of the registered command created an empty
  `bench-context/`; it was removed before the successful run (the bench
  requires a non-existent out dir). No evidence was deleted.

TASK-DONE m1pro-starting-source-measure
