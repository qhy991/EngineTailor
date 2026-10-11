---
slug: clef-reference-order-control-r4
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: screen6_geomean_request_ms
metric_direction: lower
cell: clef-flash9b-m1pro-text-b1-4k
gate_module: enginetailor.models.clef_flash.explore_gate
precision: mlx_affine_q4_g64
recipe_outcomes: single-launch-bytes-set-the-bandwidth-roofline=NOT_APPLICABLE;growing-window-ramp-cost-is-first-touch=NOT_APPLICABLE
direction_id: clef-reference-order-control-r4
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At GDN T405 the recorded schedule had 4/6 positive second-slot gains and deferred bookkeeping had 5/6; this mixed outcome is inconclusive about removing the prior order effect.
direction_evidence: RESULT.md,runs/clef-reference-order-control-r4/audit.json,runs/clef-reference-order-control-r4/observations.json,runs/clef-reference-order-control-r4/raw-manifest.json
direction_reopen_trigger: A separately registered diagnostic with new mechanism evidence; this draw is exhausted and does not authorize an automatic follow-up.
complete_model_requests: 0
model_acceptance: NOT_RUN
candidate_gain: n/a
summary: Completed the fixed 28-call reference-only control; all matching outputs exact; R signature absent and D signature present; mixed diagnostic outcome, no optimization accepted.
---

# Result

STOP, with the bounded diagnostic completed. R had 4 of 6 positive second-slot gains and a median gain of 5.053835%. D had 5 of 6 and a median gain of 5.496633%. Only D meets the preregistered descriptive signature of at least 5 positive pairs and a strictly positive median. This is a mixed result, inconclusive about removing the prior recorded-schedule slot effect. It does not establish a cache, clock, allocator or disk-I/O cause. All historical STOPs remain unchanged.

There is no candidate gain or end-to-end before/after measurement. The configured `screen6_geomean_request_ms` metric, `explore_gate`, teacher-forced checks, real-question semantic review, corrupt-output control, independent anchor and model acceptance were all NOT_RUN, as this TASK prohibits complete-model requests and gate calls. No optimization can be accepted from these measurements.

## Memory, evidence and hypothesis

Read the task contract first, then the philosophy and architecture, declared recipes and INDEX, local and archive-main EXPERIENCE, canonical `REPLAN-01.md` and `evidence/ORDER-EFFECT-REVIEW.md`, and archived r3 `probe.ready.py` and `session.py`. The prior evidence favored the second slot in all 5 r3 GDN pairs and all 5 r3 attention pairs; r2's eight-row T405 block favored the opposite slot. No universal mechanism was established.

The tested hypothesis was that identical complete GDN calls can show an order effect that depends on the combined bookkeeping/output-lifetime schedule. No recoverable E2E headroom, top-kernel share or bottleneck was claimed. This task explicitly required a schedule control without profiling or calibration.

- `single-launch-bytes-set-the-bandwidth-roofline`: NOT_APPLICABLE to this diagnostic's mechanism. Its calibrated-bandwidth warning prevented treating nominal hardware bandwidth or isolated milliseconds as recoverable model headroom. No B200 numbers were transferred and no bandwidth probe ran.
- `growing-window-ramp-cost-is-first-touch`: NOT_APPLICABLE to its shape-ladder mechanism, since this run has one fixed shape. Its measurement advice led to separate warmup pairs, preserved warmup samples and exclusion of those samples from the signature. This run does not prove first-touch causation.

Also consulted `enginetailor-profiling`, `benchmark-checklist` and the owner Metal KernelWiki skill, `measurement` and `mlx-execution` pages. Their guidance requires explicit MLX evaluation/synchronization and limits microbenchmark claims. The task forbids extra profiler, calibration and E2E calls, so those broader benchmark-checklist steps were intentionally unrun. Wiki retrieval output is retained beside the evidence.

## Fixed execution

The worker stayed at dispatch base `ef0b4421f2ffef73dc40dda7a6384415fa799e39` on `task/clef-reference-order-control-r4`. No tracked runtime, oracle, judge, package, measurement-framework or recipe files changed. This measurement contract requires no source commit.

One checkpoint load through unchanged `engine.load` selected the accepted engine with a 1,073,741,824-byte allocator cache limit. Only `layers.0.linear_attn` was called, with `[1,405,4096]` BF16 inputs, original VLM scalar recurrence, original affine Q4/group64 QuantizedLinear projections, `mask=None`, `cache=None` and inference mode. All backbone/head parameter objects, GDN parameter bytes and projection classes were preserved.

The [preregistration](runs/clef-reference-order-control-r4/PREREGISTRATION.md) and [probe](runs/clef-reference-order-control-r4/probe.py) were SHA256-bound before loading or calling the consumer. A fresh-input graph was constructed for each call. Each timer included the complete consumer, `mx.eval(output)` and synchronization on the default stream.

R reproduced r3's per-call CPU conversion, output save/hash, input/output release and GC/synchronization, plus pair input generation/save, error calculation/difference save and progress reporting. D deferred output conversion/checking/writes and inter-call GC until after both calls, retaining both outputs. D released each input after its timer and created a fresh input for the next call. The intervention changes output lifetime and scheduling together, not disk I/O alone. Required timestamps and compact memory metadata add instrumentation outside both timers.

One warmup pair per mode used seed 20265060. Six blocks used seeds 20265061 through 20265066, with mode orders RD, DR, RD, DR, RD, DR. Matching values were used within pairs and across modes; each block had different values. Exactly 28 calls were attempted and completed: 4 warmup and 24 measured calls. Runtime/output failures: 0. No replacement, adaptive warmup, extra shape, candidate, profiler or complete-model call ran.

Provider work used `clef-flash-env/bin/python` through `orchestrate.lock_run --lock /tmp/enginetailor-metal.lock`, then a 480-second bounded child after lock acquisition. The child exited 0 after 12.224306 seconds including the checkpoint load. The dispatch-owned `CUDA_VISIBLE_DEVICES=0` was preserved; the target was Apple M1 Pro, 16 GiB, MLX 0.32.3, MLX-LM 0.32.0 and MLX-VLM 0.7.4. No dependency installation or site-packages edit occurred. The protected campaign binding was not altered or bypassed.

## All timed samples

The ratio is second-slot latency divided by first-slot latency. Gains are `1 - ratio`, not candidate speedups.

| Block | Order | R first ms | R second ms | R ratio | R gain % | D first ms | D second ms | D ratio | D gain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | RD | 35.662542 | 35.038500 | 0.982501472 | 1.749853 | 36.068625 | 33.734125 | 0.935276158 | 6.472384 |
| 2 | DR | 34.651833 | 36.523875 | 1.054024328 | -5.402433 | 36.111000 | 33.670584 | 0.932419041 | 6.758096 |
| 3 | RD | 43.948083 | 34.793084 | 0.791686045 | 20.831396 | 35.883458 | 34.261209 | 0.954791174 | 4.520883 |
| 4 | DR | 38.158583 | 33.983916 | 0.890596907 | 10.940309 | 39.008875 | 33.808958 | 0.866699129 | 13.330087 |
| 5 | RD | 36.868666 | 33.787250 | 0.916421820 | 8.357818 | 35.419708 | 34.399084 | 0.971184856 | 2.881514 |
| 6 | DR | 34.137375 | 34.376125 | 1.006993801 | -0.699380 | 35.316125 | 36.398542 | 1.030649371 | -3.064937 |

| Mode and slot | Median ms | Min ms | Max ms | Samples |
|---|---:|---:|---:|---:|
| R first | 36.265604 | 34.137375 | 43.948083 | 6 |
| R second | 34.584605 | 33.787250 | 36.523875 | 6 |
| D first | 35.976042 | 35.316125 | 39.008875 | 6 |
| D second | 34.035084 | 33.670584 | 36.398542 | 6 |

Warmups, excluded from the decision: R first/second 98.974500/33.593292 ms; D first/second 37.635584/34.224750 ms. The first R warmup was slower, but this alone does not identify its cause.

All six matched contrasts are reported without filtering or a new decision threshold.

| Block | D minus R gain, percentage points | D minus R first ms | D minus R second ms |
|---|---:|---:|---:|
| 1 | 4.722531 | 0.406083 | -1.304375 |
| 2 | 12.160529 | 1.459167 | -2.853291 |
| 3 | -16.310513 | -8.064625 | -0.531875 |
| 4 | 2.389778 | 0.850292 | -0.174958 |
| 5 | -5.476304 | -1.448958 | 0.611834 |
| 6 | -2.365557 | 1.178750 | 2.022417 |

R's measured inter-call gap had median 47.924875 ms, range 46.125542–50.207167 ms. D's had median 0.269146 ms, range 0.172667–0.722166 ms. Full preparation, timer, conversion/write, release/GC, pair-check and reporting timestamps are in [observations.json](runs/clef-reference-order-control-r4/observations.json). These measurements confirm the intended schedule intervention occurred; they do not establish a unique causal mechanism.

The pre-run host load average was 10.03/8.36/7.48 on 8 CPU cores during initial inspection. `host-before.txt` records the immediate run preflight. WindowServer, system indexing and other background processes were active. Unrelated services were left running, and the fixed interleaving was retained. Device cache, frequency, power and thermal state were not instrumented. The small isolated sample supports the stated descriptive result only.

## Output and memory checks

The saved CPU audit rehashed all 56 external NPY files and regenerated every input from its fixed seed. It checked every element of all 28 full BF16 output arrays, their signed differences, shape/dtype, finiteness and all seven matching-input groups, including warmups. All outputs were exact with zero changed elements and zero error. This is reference self-consistency, not independent model qualification.

Memory readings cover the loaded process and isolated consumer only. Initial active allocation was 6,194,253,296 bytes; final active allocation was 6,194,253,298 bytes, a 2-byte increase. Maximum sampled peak was 6,243,552,772 bytes; maximum sampled cache was 42,660,862 bytes. Final cache was 49,312,766 bytes. The 1 GiB cache policy was preserved. Every per-call active/cache/peak reading remains in the observations. No full-target memory claim is made.

Full raw inputs, outputs and differences total 232,250,368 bytes under `/Users/haiyan/Documents/Infinity/Agent4Kernel/experiment-artifacts/clef-reference-order-control-r4/`. The [local raw manifest](runs/clef-reference-order-control-r4/raw-manifest.json) is identical to the external manifest; its digest is in `raw-manifest.sha256`. Local scripts, provenance, timing and manifests remain below 128 MiB. The external directory is required for CPU replay; the compact run archive alone does not contain the arrays.

## Validation and handoff

Generic smoke passed before artifact creation and before execution using `qwen-tts-env/reference-venv/bin/python`. The final smoke, oracle guard and worker handoff receipts are retained in this run directory. [audit_saved.py](runs/clef-reference-order-control-r4/audit_saved.py) is CPU-only and reproduces the saved-data checks and statistics without model requests. [audit.json](runs/clef-reference-order-control-r4/audit.json) records PASS. See [REPRODUCE.md](runs/clef-reference-order-control-r4/REPRODUCE.md) for the exact command and evidence boundary.

RESULT.md and runs/** stay untracked. HEAD remains the immutable dispatch base. No source, test or recipe commit is appropriate for this measurement-only task. The fixed question is answered with a mixed observation, so the direction outcome is TESTED_STOP rather than incomplete execution. No automatic follow-up is requested. Reopening requires new mechanism evidence and a separately registered task; any complete-model acceptance still requires owner repair of the protected campaign bindings.

TASK-DONE clef-reference-order-control-r4
