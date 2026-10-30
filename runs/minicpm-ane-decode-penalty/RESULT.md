---
slug: minicpm-ane-decode-penalty
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: equal_category_geomean_request_latency_ms
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-decode-penalty-diagnostic
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: In two independent fresh-process ANE replicates the short-probe decode ratio after one and two ANE-bound long prefills was 0.984/0.995 and 0.996/0.989 (all <= 1.02), and the loaded-but-GPU-routed control was 0.999/0.999, so the supervisor's +6.6..+8.7% post-ANE decode penalty did not reproduce under isolated per-phase control on the unchanged HEAD; the attribution rule returns "not reproduced".
direction_evidence: RESULT.md,runs/minicpm-ane-decode-penalty/evidence/phase-analysis.json,runs/minicpm-ane-decode-penalty/evidence/ane-R1.json,runs/minicpm-ane-decode-penalty/evidence/ane-R2.json,runs/minicpm-ane-decode-penalty/evidence/control.json,runs/minicpm-ane-decode-penalty/evidence/ane-use.json,runs/minicpm-ane-decode-penalty/evidence/gate-qualify.json,runs/minicpm-ane-decode-penalty/evidence/gate-negative-control.json,runs/minicpm-ane-decode-penalty/semantic/receipt.json
direction_reopen_trigger: A fresh phase-controlled screen in which p_S2 or p_S2b exceeds 1.02 in both ANE replicates while the GPU-routed control stays <= 1.02, or a whole-pass paired screen that reproduces the +6.6..+8.7% decode delta and localizes it to the post-ANE segment with per-phase host state recorded.
summary: A registered read-only phase diagnostic on the unchanged HEAD did not reproduce the MLX decode slowdown after an ANE-bound prefill (ANE p_S2 0.984/0.996, p_S2b 0.995/0.989; GPU-routed control 0.999/0.999; ANE-use-only 0.993/0.995); host swap-outs were flat and thermal 0 throughout, and the registered qualify GATE PASS plus negative CONTROL PASS on 5f38bc4e.
---

# minicpm-ane-decode-penalty — why does decode slow after an ANE-bound prefill? (STOP: not reproduced)

Read-only diagnostic. HEAD stayed the immutable `.task-base`
`5f38bc4e8ba8a8874a41ec8827ffa0105192a57a` (`git status --untracked-files=no` empty at
start; no commit, no tracked edit). Target: openbmb/MiniCPM5-2B at
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, BF16, Apple M4 16 GiB, workload
agent-v1-b1-ctx4096-o256, fresh KV per request, frozen original trajectories, DSpark OFF.
`python -m enginetailor.smoke` -> **SMOKE PASS**. The lock check
(`lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- true`) returned 0.
Environment: `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv` (CPython 3.13.3,
coremltools 9.0, torch 2.12.1, macOS 27.0.1), `TMPDIR` = the inherited private temp dir
whose `enginetailor-minicpm-ane-v1/` cache already held the 12 compiled K=12 programs
(`cache_hit=12 cache_miss=0`, 4.6 s of loads, `rerolls=0 fallbacks=0`,
`own_fp16_bytes=905,969,664` in every process).

## 1. Harness (TASK 1d stage 1)

`runs/minicpm-ane-decode-penalty/scripts/phase_probe.py`; the ANE wrapper is the
**unmodified** archived `ane_prefill.py` extracted from
`<controller>/runs/minicpm-ane-prefill-k12/diff.patch` into
`runs/minicpm-ane-decode-penalty/extracted/ane_prefill.py`
(sha256 `b03171e661ddb1ecf81e4f7e9ce40d7ccb70d694c01184ec366ed0f3678a7350`, 535 lines,
identical bytes to the archived file). It binds through the same per-instance class swap
the archived candidate used (`ANEPrefill(engine.local_seams, engine.model)`); there is no
tracked edit. Short probes: `code-en-fix` (83 prompt / 44 output tokens) and
`history-en-plan` (168 / 38), each through the trusted `bench.measure_case(engine, case)`;
long trigger: `retrieve-en-exception` (2029 / 42). One untimed `measure_case` of each short
case ran first. Every phase is 3 repeats of both short cases with fresh KV each time.

Each device stage ran as its own process under
`python <controller>/orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- ...`;
no lock was nested and no Core ML or MLX process was left alive between stages.
One script error occurred before any device work (a host-probe JSON indexing bug in my
harness, `rc=1`, 0 s, no model load) and was fixed; the first *device* attempt then failed
immediately at the `ps` host probe because this sandbox denies exec of `/bin/ps`
(0 s, no engine load); host probes were made best-effort and the stage was re-run once.
No replicate was selected or discarded by its result: all recorded runs below are single
attempts after those two pre-device script fixes.

Attribution ratios are fixed by TASK 1c: p_X = median decode ms/token of the short probes
in phase X divided by that in S0 of the same process, threshold 1.02.

## 2. ANE process — R1 and R2 (phases S0..S4)

Command (per replicate, `--process ane`), output `evidence/ane-R1.json`, `evidence/ane-R2.json`.
`decode` lists are the three repeat values of each short case in ms/token. Host columns are
the phase-boundary `vm_stat`/`sysctl`/thermal/load; `swap used` is
`sysctl vm.swapusage` after the phase. `free` is pages (16 KiB).

### R1 (113 s)

| phase | code-en-fix decode (r0,r1,r2) | history-en-plan decode (r0,r1,r2) | median | p_X | latency med | free pages | wired | compressor | swapouts | swap used | thermal | load1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 no Core ML | 51.184, 50.382, 52.218 | 50.963, 51.471, 51.633 | 51.327 | 1.0000 | 2232.7 | 5573->5278 | 423927 | 36312 | 11,784,878 | 1030.00 MB | 0 | 2.47->2.92 |
| S1 12 loaded+bound, unused | 51.023, 51.729, 51.342 | 52.146, 51.714, 51.555 | 51.635 | **1.0060** | 2262.0 | 5134->5559 | 420753 | 42013 | 11,784,878 | 1030.00 MB | 0 | 2.92->2.87 |
| S2 after ANE long prefill | (see S2_short) | | | | | | | | | | | |
| S2_short | 50.518, 50.160, 51.053 | 50.467, 50.532, 51.005 | 50.525 | **0.9844** | 2218.4 | 5413->7335 | 419571 | 40571 | 11,784,878 | 1030.00 MB | 0 | 2.88->2.67 |
| S2b after 2nd ANE long prefill | (see S2b_short) | | | | | | | | | | | |
| S2b_short | 51.049, 50.857, 50.964 | 51.098, 51.671, 51.317 | 51.073 | **0.9951** | 2243.3 | 5797->8839 | 419500 | 40021 | 11,784,878 | 1030.00 MB | 0 | 2.45->2.36 |
| S3+S4 release, 20 s idle | 51.048, 51.900, 51.154 | 51.474, 51.391, 51.287 | 51.339 | **1.0002** | 2251.4 | 154727->133372 | 419361 | 39170 | 11,784,878 | 1022.00 MB | 0 | 2.10->2.07 |

Long prefill rows (one `measure_case` each, ANE path counted):

| phase | TTFT ms | decode ms/token | latency ms | ANE counters | peak MLX |
|---|---|---|---|---|---|
| S2 retrieve-en-exception | 2551.1 | 54.021 | 4765.9 | ane_calls 12, tiles 12, rows 24348, fallbacks 0, guard 0 | 5.86 GB |
| S2b retrieve-en-exception | 2520.8 | 52.696 | 4681.3 | ane_calls 24, tiles 24, rows 48696, fallbacks 0, guard 0 | 5.86 GB |

### R2 (112 s)

| phase | code-en-fix decode (r0,r1,r2) | history-en-plan decode (r0,r1,r2) | median | p_X | latency med | free pages | wired | compressor | swapouts | swap used | thermal | load1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 no Core ML | 51.633, 51.605, 51.474 | 51.598, 51.285, 50.381 | 51.536 | 1.0000 | 2259.0 | 5573->6071 | 418694 | 41467 | 11,784,878 | 1022.00 MB | 0 | 2.51->2.75 |
| S1 12 loaded+bound, unused | 51.009, 52.090, 52.117 | 51.315, 51.612, 51.736 | 51.674 | **1.0027** | 2274.0 | 6354->10988 | 419874 | 42397 | 11,784,878 | 1022.00 MB | 0 | 2.93->3.30 |
| S2_short | 50.709, 51.340, 51.739 | 50.785, 51.344, 51.964 | 51.342 | **0.9962** | 2248.3 | 5708->7899 | 418844 | 42211 | 11,784,878 | 1022.00 MB | 0 | 3.19->2.94 |
| S2b_short | 50.669, 50.910, 51.146 | 50.942, 51.120, 51.020 | 50.981 | **0.9892** | 2231.3 | 6052->8077 | 418776 | 42106 | 11,784,878 | 1022.00 MB | 0 | 2.70->2.47 |
| S3+S4 release, 20 s idle | 51.197, 51.159, 50.290 | 51.045, 50.560, 51.010 | 51.027 | **0.9901** | 2225.1 | 153674->135390 | 418649 | 41951 | 11,784,878 | 1022.00 MB | 0 | 2.51->2.96 |

| phase | TTFT ms | decode ms/token | latency ms | ANE counters | peak MLX |
|---|---|---|---|---|---|
| S2 retrieve-en-exception | 2495.6 | 54.302 | 4722.0 | ane_calls 12, tiles 12, rows 24348, fallbacks 0, guard 0 | 5.86 GB |
| S2b retrieve-en-exception | 2587.4 | 52.676 | 4747.1 | ane_calls 24, tiles 24, rows 48696, fallbacks 0, guard 0 | 5.86 GB |

## 3. Control process — 12 programs loaded and bound, routing disabled, long prefill on GPU

Same harness, `--process control`; `ANEPrefill` constructed with `bind_all=True` and its
`route` replaced by the incumbent call, so all 12 compiled programs are resident but every
MLP row runs on the GPU (`ane_calls 0` in every phase, including both long prefills).

| phase | code-en-fix decode (r0,r1,r2) | history-en-plan decode (r0,r1,r2) | median | p_X | latency med | free pages | wired | compressor | swapouts | swap used | thermal | load1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 51.501, 50.921, 51.050 | 51.218, 50.515, 51.872 | 51.134 | 1.0000 | 2250.0 | 5680->6288 | 418852 | 40923 | 11,784,878 | 1022.00 MB | 0 | 2.13->2.23 |
| S1 | 50.735, 51.084, 51.144 | 51.462, 50.979, 51.260 | 51.114 | **0.9996** | 2245.4 | 5739->9712 | 420036 | 40520 | 11,784,878 | 1022.00 MB | 0 | 2.29->2.56 |
| S2_short after GPU long prefill | 50.461, 50.686, 51.483 | 50.956, 51.177, 51.502 | 51.066 | **0.9987** | 2231.3 | 7588->6825 | 418821 | 40474 | 11,784,878 | 1022.00 MB | 0 | 2.44->2.20 |
| S2b_short after 2nd GPU prefill | 50.343, 51.531, 50.844 | 51.282, 51.321, 50.874 | 51.078 | **0.9989** | 2226.1 | 6637->13028 | 418842 | 40370 | 11,784,878 | 1022.00 MB | 0 | 2.10->1.95 |

| phase | TTFT ms | decode ms/token | latency ms | ANE counters | peak MLX |
|---|---|---|---|---|---|
| S2 retrieve-en-exception (GPU) | 2633.7 | 54.102 | 4851.9 | ane_calls 0 | 5.84 GB |
| S2b retrieve-en-exception (GPU) | 2650.4 | 54.145 | 4870.3 | ane_calls 0 | 5.84 GB |

Whole-process wall: 78 s.

## 4. Optional ANE-use-only variant (TASK 1d stage 4; >15 min remained)

`--process ane-use`: S0, S1, then a 2048-row Core ML predict loop of 42 calls cycling the 12
loaded programs (1.4 s; again 1.3 s before S2b), with **no MLX long prefill at all**. This
separates ANE use from the long MLX prefill.

| phase | code-en-fix decode (r0,r1,r2) | history-en-plan decode (r0,r1,r2) | median | p_X | latency med |
|---|---|---|---|---|---|
| S0 | 50.960, 50.361, 50.944 | 50.614, 51.062, 50.810 | 50.877 | 1.0000 | 2221.2 |
| S1 | 50.294, 51.758, 51.345 | 51.352, 51.497, 51.073 | 51.348 | **1.0093** | 2254.1 |
| S2 after predict loop | 50.046, 50.152, 50.952 | 50.018, 50.888, 51.339 | 50.520 | **0.9930** | 2222.0 |
| S2b after 2nd predict loop | 50.195, 50.669, 50.563 | 50.559, 51.028, 50.655 | 50.609 | **0.9947** | 2226.5 |

Host state in this variant: swapouts 11,784,878 in every phase, thermal 0, load 2.97-3.34,
wired ~419k pages, compressor ~42k pages. Wall 71 s.

## 5. Attribution verdict (TASK 1c, fixed before data)

Applying the rule in its stated order:

- "use-specific" — needs ANE p_S2 > 1.02: **no** (R1 0.9844, R2 0.9962).
- "residency" — needs p_S1 > 1.02 in both process types: **no** (ANE 1.0060 / 1.0027,
  control 0.9996).
- "long-prefill (not ANE)" — needs p_S2 > 1.02 in both the ANE and the control process: **no**
  (control p_S2 0.9987).
- "not reproduced" — every phase <= 1.02 in both ANE replicates: **yes**.

**Attribution: "not reproduced".** No phase in either ANE replicate exceeded 1.02; the largest
ANE phase ratio was 1.0060 (R1 S1, programs loaded and unused). The GPU-routed control stayed
at 0.9987-0.9996, and the ANE-use-only variant stayed at 0.9930-0.9947 after 42 and 84
2048-row Core ML predicts.

**S3/S4 recovery answer:** there was nothing to recover. p was already <= 1.02 in every
phase, including before release; after unbinding, releasing every Core ML model (`del`, `gc`,
`mx.clear_cache()`) and 20 s of idle, p was 1.0002 (R1) and 0.9901 (R2). Release and idle did
not change decode beyond noise.

Host state was clean in all four device processes: swap-outs were **constant at 11,784,878**
across every phase boundary (no paging at all), thermal pressure level 0 at every boundary,
1-minute load 1.95-3.34, and wired/compressor pages moved only by MLX buffer churn. The one
visible effect of releasing the programs is free pages rising from ~5-9k to ~154k and swap
use falling 1030 -> 1022 MB (R1), i.e. the 0.91 GB payload is genuinely resident while bound.
The `aned` RSS could not be recorded: this sandbox denies exec of `/bin/ps`
(`Permission denied`), so the column is null in every host record (TASK: "if `ps` allows it").

## 6. What this implies for an ANE prefill design on this host (inference, labelled)

Measured: at K=12 (0.91 GB of FP16 Core ML programs beside the 5.4 GB MLX engine) on an
otherwise quiet 16 GiB M4, an ANE-bound long prefill leaves the following short-case decode
ms/token within 0.98-1.01 of the same process's no-Core-ML baseline, for up to two ANE long
prefills and up to 84 pure ANE predicts.

Inference (not admission): the +6.6..+8.7% decode penalty seen in the supervisor's independent
K=12 registered gain gate
(`runs/minicpm-ane-prefill-k12/evidence/gate-v2-final/paired-gain-1792647482359938000`) is not
a durable per-request property of the ANE-bound prefill path at this payload. It did not
appear when the phases were isolated in their own processes with a same-process S0 baseline,
nor in the GPU-routed control that carries the same resident programs. That points away from
"ANE use" and "Core ML residency" as the cause, and toward a whole-pass, cross-arm or
order/memory-history effect in the paired gate (for example accumulated pass-level memory
pressure or an arm-order artefact), which this diagnostic did not reproduce and therefore
cannot confirm. Because the earlier gate's decode delta was part of its futility case, this
result means the K=12 design should not be closed on a decode-penalty argument: its measured
stop reason is the pre-registered D2 long-case TTFT floor (68-113 ms saved vs the 130.8 ms bar
on retrieve-en-exception), which this task did not test.

Unknowns: whether a longer whole-pass workload (16 cases in one process, as in the paired gate)
builds a different memory/compression history; whether the effect depends on the exact order in
which long and short cases interleave; and whether the ANE predict loop's own outputs (zeros /
random inputs here) matter for any power-state effect. None of these was measured here.

## 7. Registered qualify gate and negative control (TASK 1d stage 5)

Semantic collection on the unchanged HEAD (candidate and baseline are the same commit
`5f38bc4e`), 42 s:

`python <controller>/orchestrate/semantic_compare.py --runtime minicpm-mlx --candidate-worktree <worktree> --suite targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json --baseline 5f38bc4e8ba8a8874a41ec8827ffa0105192a57a --baseline-variant public --candidate-variant candidate --reference <controller>/campaigns/minicpm5-m4-ane-20261021/original-output --snapshot <snapshot> --output runs/minicpm-ane-decode-penalty/semantic`

All 16 pairs are `identical` (byte-identical text and token ids, same finish reason);
`review.json` was read pair-by-pair and completed, and `--check-review` printed
**SEMANTIC REVIEW ACCEPTED**. Pre-existing original quirks are unchanged and are not
regressions: code-zh-review still calls `not x` equivalent to `x is None`;
history-zh-correction still returns `docs/cache.md` despite the `guides` correction;
history-en-correction still returns the relative `guides/cache.md`; retrieve-zh-table still
omits the owners.

Then, each once, under the common lock:

- `python <controller>/orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- python <controller>/orchestrate/acceptance_runner.py <worktree>` -> **GATE PASS** (73 s).
  `mode=qualify`, `runtime_source_commit 5f38bc4e8ba8a8874a41ec8827ffa0105192a57a`,
  numerics passed on all 16 cases, max rms/budget **0.9524**, no confident flip; semantic accepted.
- the same command with `--negative-control` -> **CONTROL PASS** (71 s); corrupt candidate and
  realistic degradations rejected, public passes anchors.

Evidence: `evidence/gate-qualify.json`, `evidence/gate-negative-control.json`,
`logs/gate-qualify.log`, `logs/gate-negative-control.log`, `semantic/receipt.json`.

## 8. Recipe

`resident-dense-layer-gain-needs-model-lifetime-bound` — **HELD** (capacity/lifetime clause
only). Its prescription is to bound the prepared representation's lifetime and total payload
before transferring an operator design. Here the bounded 0.91 GB payload stayed resident while
bound, every phase of every device process was swap-out flat (11,784,878 -> 11,784,878) and
thermal 0, and releasing it returned ~0.9 GB of free pages; no paging or decode penalty
appeared. The recipe's forecast of a per-layer gain is not addressed by this diagnostic.

## 9. Commands and elapsed times

All device stages ran under
`python <controller>/orchestrate/lock_run.py --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- <cmd>`
from the worktree, with `ENGINETAILOR_MODEL_DIR=<snapshot>` and
`TMPDIR=/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`.

| stage | command tail | window (UTC 2026-10-22) | elapsed |
|---|---|---|---|
| 0 CPU checks | `python -m enginetailor.smoke`; lock `-- true`; git/versions | 06:27-06:28 | ~1 min |
| 1 harness | extract `ane_prefill.py` from `diff.patch`; `phase_probe.py` | 06:28 | ~2 min |
| 2 R1 | `phase_probe.py --process ane --tag R1` | 06:28:50-06:30:43 | 113 s |
| 3 control | `phase_probe.py --process control` | 06:30:50-06:32:08 | 78 s |
| 2 R2 | `phase_probe.py --process ane --tag R2` | 06:32:20-06:34:12 | 112 s |
| 4 ane-use | `phase_probe.py --process ane-use` | 06:34:41-06:35:52 | 71 s |
| 5 semantic | `semantic_compare.py ... --output runs/.../semantic` | 06:36:10-06:36:52 | 42 s |
| 5 gate | `acceptance_runner.py <worktree>` | 06:40:49-06:42:02 | 73 s |
| 5 control | `acceptance_runner.py <worktree> --negative-control` | 06:42:06-06:43:17 | 71 s |

Device time total 560 s (9 min 20 s), within the TASK's <= 25 min device allowance.
One semantic collection, one registered qualify gate, one negative control; no benchmark
timing was run (qualify mode runs no timing and the win bar admits no source or speed).

## 10. Verdict

**STOP** (direction `minicpm-ane-decode-penalty-diagnostic`, TESTED_STOP / MEASURED_STOP).
Receipts are complete: two ANE replicates, the GPU-routed control, the optional ANE-use
variant, the completed answer review and the registered qualify gate with its negative
control. The pre-registered attribution rule returns **"not reproduced"**: no phase exceeded
1.02 in either ANE replicate, so the decode penalty the K=12 gain gate observed is not a
per-request property of the ANE-bound prefill at 0.91 GB on this host. No source or speed is
admitted and the tip default path is unchanged.

Reopening evidence: a fresh phase-controlled screen in which p_S2 or p_S2b exceeds 1.02 in
both ANE replicates while the GPU-routed control stays <= 1.02, or a whole-pass paired screen
that reproduces the +6.6..+8.7% decode delta and localizes it to the post-ANE segment with
per-phase host state recorded.

TASK-DONE minicpm-ane-decode-penalty
