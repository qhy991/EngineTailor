---
slug: minicpm-ane-prefill-bounded
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none admitted; the stage D screen measured B/A 1.0222 on the metric (clean B arm 1.0062, contaminated B arm 1.0383) and the source is not merged
metric_name: equal_category_geomean_request_latency_ms
metric_before: 1506.28
metric_after: 1539.78
metric_direction: lower
sla_target:
metric_level: L2
cell: minicpm5-m4-agent-v1
gate_module: enginetailor.models.minicpm.gate_v2_final
precision: bf16
fp8_baseline_attr:
recipe_outcomes: resident-dense-layer-gain-needs-model-lifetime-bound=HELD
direction_id: minicpm-ane-prefill-bounded-resident
direction_outcome: PARKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: At the ladder-selected K*=21 (1.59 GB FP16 ANE programs beside the 5.4 GB MLX engine on the 16 GiB M4) the pre-registered ABBA screen failed D1 because the second B arm paged 35,208 swap-outs (+294 MB swap) in its measured pass; the clean B arm also missed D2 on retrieve-en-exception by 19.5 ms (saved 209 ms against the 228.9 ms bar, 10.0 ms/layer vs the 21.8 ms/layer forecast) and its metric was 0.62% slower than the A mean.
direction_evidence: RESULT.md,runs/minicpm-ane-prefill-bounded/screen/screen.json,runs/minicpm-ane-prefill-bounded/ladder/ladder.json,runs/minicpm-ane-prefill-bounded/census.json,runs/minicpm-ane-prefill-bounded/numerics/gate_v2.json
direction_reopen_trigger: A bounded ANE residency (K<=12 FP16 programs, or int8/LUT ANE weights at about half the bytes, or a larger-RAM host) that keeps both B arms of a fresh 4-arm ABBA screen swap-clean and shows each long case TTFT <= A mean - 0.5 x K x 21.8 ms with no case B/A > 1.03.
summary: K*=21 ANE prefill MLP passed gate_v2 numerics (max rms/budget 0.9524) but the pre-registered ABBA screen failed D1 (one B arm swap-contaminated), D2 and D3; stopped before semantic acceptance and the registered gain gate.
---

# minicpm-ane-prefill-bounded - memory-bounded ANE prefill MLP (STOP at stage D)

<!-- Written stage by stage by the flame-chase workers. Front-matter and verdict were set
     by the stage D turn; the semantic retention review and the TASK-DONE line are added by
     the final turn. -->

Target authority: `.task-contract.json` (openbmb/MiniCPM5-2B BF16, revision
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`, Apple M4 16 GiB, workload
agent-v1-b1-ctx4096-o256, batch 1, ctx<=4096, output<=256, fresh KV, native greedy).
Metric: `equal_category_geomean_request_latency_ms`, lower is better, one repeat.
Registered gate: `python -m enginetailor.models.minicpm.gate_v2_final --mode=gain`
plus `--negative-control`.

## Implementation (committed 084f7fe7 on task/minicpm-ane-prefill-bounded)

The T3 design is ported unchanged: one fused FP16 Core ML program per selected layer
(gate/up 1x1 convs 2048->6144, SiLU, multiply, 2 x 3072 K-split down convs, fixed
per-layer power-of-two scales, tile 2048), T_MIN = 1024 rows, the guard, the program
cache, the load check, and the kill switch `ENGINETAILOR_MINICPM_ANE=0`. The layer set
is the T3 stage-A ranking: `LAYERS = L_39` (all 42 layers minus {2, 3, 39}).

This task adds the lean load path and the pre-registered ladder selector:

- Build once into `<key>.mlpackage`, compile once into a sibling `<key>.mlmodelc`, and
  load every later process with `CompiledMLModel(path, compute_units=CPU_AND_NE)`.
  No MIL program, builder spec, MLModel or host BF16/FP16 weight array survives a
  layer load; `gc.collect()` runs after each layer. Build/compile/load windows are
  appended to `runs/minicpm-ane-prefill-bounded/build-windows.json`.
- `COMMITTED_K = 39` is the default layer set. The screening-only knob
  `ENGINETAILOR_MINICPM_ANE_LAYERS=<39|30|21|12>` selects another ladder K for the
  memory arms and never changes the default (verified: the default tuple is unchanged
  with and without the knob; L_39 equals T3's C1).
- The output guard now tests inf/NaN on the float32 array that coremltools actually
  returns (the T3 code reinterpreted it as FP16 bits; it never fired, but it was
  checking the wrong bits).

Commands (all device stages under
`orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock`,
`ENGINETAILOR_MODEL_DIR` = the inherited snapshot, `TMPDIR` = the inherited private
temp dir, venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-ane-venv`):

- Smoke: `python -m enginetailor.smoke` -> SMOKE PASS;
  `python -m enginetailor.models.minicpm.smoke` -> trusted scorer CPU smoke PASS.
- Stage M: `lock_run.py --lock ... -- python runs/minicpm-ane-prefill-bounded/scripts/census.py`
  (46.4 s including 2.0 s engine load, 33.3 s program loads, 6.7 s prefill).

## Stage M - memory hygiene and census (measured, 46.4 s)

One process: `Engine(snapshot, variant="candidate")` with the kill switch ON (no
programs), then the 39 L_39 programs loaded from the lean precompiled cache in three
steps of 13 (T3 ranking order, least excess first), then the programs bound and one
fresh prefill of retrieve-en-exception (2029 rows).

| step | loaded | own FP16 bytes | process phys_footprint | system wired+active+compressor | Δ from engine | swap used | swapouts | compressor pages |
|---|---|---|---|---|---|---|---|---|
| engine only | 0 | 0 | 5353.4 MB | 613,765 pages | - | 942.94 MB | 10,179,377 | 102,348 |
| 13 | 13 | 0.98 GB | 6163.1 MB | 799,743 pages | +185,978 | 942.94 MB | 10,179,377 | 363,680 |
| 26 | 26 | 1.96 GB | 6602.4 MB | 805,291 pages | +191,526 | 942.94 MB | 10,179,377 | 374,835 |
| 39 | 39 | 2.94 GB | 7041.6 MB | 806,312 pages | +192,547 | 942.94 MB | 10,179,377 | 377,143 |

(The host was already compressing before the engine loaded: 414,536 used pages with
the census process at 21.4 MB, then 613,765 after the 5.35 GB engine. `vm_stat`
"used" = wired down + active + occupied by compressor, page size 16384.)

- All 39 programs loaded from the lean compiled cache, accepted on the ANE
  (`all_on_neural_engine=true`, 0 rerolls, 0 fallbacks), warm Core ML wall time
  17.59-18.94 ms per tile-2048 predict. 39 compile windows + 39 load windows are in
  `build-windows.json`; compile is a clonefile copy (~0.4 s/program on this APFS
  volume; 16.2 s of measured load time total for 39).
- System-wide cost per program, literal TASK formula over the full set:
  **Δ(wired+active+compressor) = 192,547 pages = 3.15 GB / 39 = 80.9 MB/program**
  (2.94 GB of that is the FP16 weights themselves).
- The per-step marginals are not linear (234 MB/program for the first 13, then 7 MB
  and 1.3 MB): once the host runs out of free pages macOS compresses and pages rather
  than growing "used" pages. The census therefore cannot resolve a stable marginal
  cost under pressure; the aggregate above is the pre-registered estimate and the
  first-step 234 MB/program is the conservative sensitivity.
- K_max projection (TASK M5: A-arm peak 5.84 GB + per-program cost x K, reserve
  1.5 GB of 16 GiB): K=39 -> 8.99 GB projected, 8.19 GB free (pass); K=30 -> 8.27 GB;
  K=21 -> 7.54 GB; K=12 -> 6.81 GB. Literal K_max = **39**, so the ladder starts at 39.
  Under the conservative 234 MB/program sensitivity K_max would be 30; recorded, not
  used, because M6 says the census never selects layers.
- After the 39 step, one fresh retrieve-en-exception prefill with the set bound:
  39 ANE calls / 39 tiles / 79,131 rows, 0 incumbent calls on bound layers, 0 guard
  events; TTFT 6736 ms (timing from the already-compressed census process, not used
  for any decision). **Swapouts grew by 103,952 pages (1.70 GB) during that single
  prefill** and swap used rose 942.94 -> 2247.19 MB; the process phys_footprint rose
  6.69 -> 7.25 GB (6.1 GB of it compressed). When the process exited, compressor
  pages fell from 298,439 to 27,043 and free pages recovered to 529,722.

Measured facts vs inference: the lean load path eliminates the `MLModel(mlpackage)`
per-load compile/spec retention, and all 39 programs pass the load checks; the
aggregate installed payload is unchanged at 2.94 GB (the weights dominate). Whether
the lean path alone makes a K ladder arm swap-clean is unknown - the single census
prefill still paged, which is why the pre-registered memory ladder decides K*.

## Stage L - K-ladder (memory only; 3 trusted B arms, 03:41:59-03:47:37Z)

Each arm is the trusted gate's own arm entry on this worktree at 084f7fe7
(`python -I <controller>/enginetailor/models/minicpm/paired.py arm --source <worktree>
--snapshot <snapshot> --variant candidate --output runs/minicpm-ane-prefill-bounded/ladder/<K>.json`)
with `ENGINETAILOR_MINICPM_ANE_LAYERS=<K>`, wrapped by
`runs/minicpm-ane-prefill-bounded/scripts/ladder_arm.py` (full host state before/after the
device process) under `lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock`, and
judged by the trusted `paired.contaminated(host_measured.before, host_measured.after)`.
Records: `ladder/{39,30,21}.json` (raw arm), `ladder/<K>-summary.json`, `ladder/ladder.json`.

| K | construction line | measured-pass swapouts | swap used (MB) before->after | contaminated | process swapouts (load+warmup+pass) | arm wall | metric (ms) | long TTFT en / zh (ms) |
|---|---|---|---|---|---|---|---|---|
| 39 | k=39 layers_on_ane=39 loads=39 rerolls=0 fallbacks=0 own_fp16_bytes=2944401408 cache_hit=39 seconds=16.7 | +416,763 | 2723.81 -> 2570.50 | **yes** | +679,627 | 119.3 s | 2139.4 | 8088 / 6484 |
| 30 | k=30 layers_on_ane=30 loads=30 rerolls=0 fallbacks=0 own_fp16_bytes=2264924160 cache_hit=30 seconds=12.5 | +239,268 | 2220.50 -> 2177.88 | **yes** | +334,495 | 95.1 s | 2002.9 | 3878 / 8855 |
| 21 | k=21 layers_on_ane=21 loads=21 rerolls=0 fallbacks=0 own_fp16_bytes=1585446912 cache_hit=21 seconds=8.5 | 0 | 1455.25 -> 1423.25 | no | +25,104 | 76.7 s | 1516.8 | 2610 / 2466 |

Thermal 0 before and after every measured pass. Peak MLX memory 5.61 / 5.86 / 5.86 GB.

- **K\* = 21** (the largest swap-clean ladder value; third arm, no arm left). L_21 =
  (1, 5, 6, 7, 8, 9, 10, 11, 12, 14, 17, 21, 24, 25, 26, 27, 28, 29, 30, 40, 41).
  Committed as the default in `5e5e5a67` (`COMMITTED_K = 21`); the knob still selects
  other ladder values and does not change the default (checked in-process: `LAYERS ==
  layers_for_k(21)` with and without `ENGINETAILOR_MINICPM_ANE_LAYERS=39`). Smoke PASS and
  MiniCPM CPU smoke PASS after the edit.
- Measured fact: K=21 kept the measured pass swap-clean; 25,104 swap-outs happened in
  that process outside the measured bracket (load + warmup), which the trusted rule does
  not judge. Inference (not tested): the K=21 margin is thin, so the 4-arm ABBA screen
  (stage D1) may still see contamination.
- Timing is recorded only; it did not select K. The K=21 long-case TTFTs
  (2610 / 2466 ms) are not a D2 judgement (D2 needs the screen's own A arms; its bar is
  A mean - 0.5 x 21 x 21.8 = A mean - 228.9 ms).

## Stage C - numerics on the committed K*=21 (GATE PASS, 72.3 s)

Command (under the common lock, wrapper `runs/minicpm-ane-prefill-bounded/scripts/
gate_numerics.py` records host state before/after):

`python -m enginetailor.models.minicpm.gate_v2 run --snapshot $ENGINETAILOR_MODEL_DIR
--oracle-tensors ~/.cache/enginetailor/minicpm-oracle-fp32/logits.safetensors`

on `5e5e5a67` (COMMITTED_K = 21, ANE default ON, no screening knob set).
Evidence: `runs/minicpm-ane-prefill-bounded/numerics/gate_v2.json` + `gate_v2.log`.

**GATE PASS** - all 16 cases pass, `passed=true`, exit 0. Per-case rms / budget
ratios: max **0.9524** (10 cases), then 0.9456, 0.9383, 0.9284, 0.9245, 0.9001,
0.8914, 0.8711, 0.8402. Every case is below the TASK's 0.99 x budget bar. The
harness's own re-collected public and its three degradations behaved as required
(otherwise the run would have raised HarnessError); no confident-position flips
reported. Max RSS 6.59 GB, 0 swaps during the gate process itself; host state
before/after recorded in the JSON.

K*=21 is a subset of the T3 39-layer set that passed at 0.9634, and it now
independently passes at 0.9524. No K step-down is needed.

## Stage D - ABBA arm screen on K*=21 (FAIL: D1, D2, D3; 03:54:22-03:59:06Z, 4 min 44 s)

Command (one device stage under the common lock, no Core ML / MLX measurement process
alive before it, smoke PASS immediately before):

`lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock -- python
runs/minicpm-ane-prefill-bounded/scripts/abba_screen.py`

The wrapper runs four trusted arms in order A B B A, each its own process through the
controller's `paired.py arm --source <worktree> --snapshot <snapshot> --variant candidate`
on `5e5e5a67`. A = `ENGINETAILOR_MINICPM_ANE=0`, B = default (both screening knobs
unset). Each arm has full host state before/after the process and is judged with the
trusted `paired.contaminated(host_measured.before, host_measured.after)`. Evidence:
`runs/minicpm-ane-prefill-bounded/screen/screen.json` plus the raw arm files
`screen/{0-A,1-B,2-B,3-A}.json` and logs. Ran once and was not redrawn.

| arm | role | construction | measured-pass swapouts | swap used (MB) before->after | thermal | contaminated | process swapouts (load+warmup+pass) | free pages at start | wall | metric (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | A | (kill switch, no programs) | 0 | 1111.19 -> 1111.19 | 0/0 | no | 0 | 527,856 | 65.4 s | 1507.95 |
| 1 | B | k=21 layers_on_ane=21 loads=21 rerolls=0 fallbacks=0 own_fp16_bytes=1585446912 cache_hit=21 seconds=9.1 | 0 | 1760.31 -> 1616.31 | 0/0 | no | +51,860 | 539,329 | 75.6 s | 1515.56 |
| 2 | B | k=21 layers_on_ane=21 loads=21 rerolls=0 fallbacks=0 own_fp16_bytes=1585446912 cache_hit=21 seconds=8.4 | **+35,208** | **1520.31 -> 1814.44** | 0/0 | **yes** | +35,208 | 660,375 | 75.8 s | 1564.00 |
| 3 | A | (kill switch, no programs) | 0 | 1782.44 -> 1710.38 | 0/0 | no | 0 | 676,706 | 66.5 s | 1504.61 |

Peak MLX memory: A 5.84 GB, B 5.86 GB. 1-minute load at arm start 1.73 / 2.53 / 4.42 / 3.29.

**D1 - FAIL.** Arm 2 (B) swap-contaminated its measured pass: +35,208 swap-outs
(0.58 GB) and swap used +294 MB. Both A arms were swap-clean. Arm 1 (B) was clean
inside the bracket, but its process paged 51,860 swap-outs during program load and
warmup (the trusted rule does not judge that window).

**D2 - FAIL.** Bar = A mean - 0.5 x 21 x 21.8 ms = A mean - 228.9 ms.

| long case | A TTFT (ms) | A mean | bar | B1 TTFT (clean) | B2 TTFT (contaminated) | pass |
|---|---|---|---|---|---|---|
| retrieve-en-exception (2029 rows) | 2624.2 / 2694.2 | 2659.2 | 2430.3 | 2449.8 (-209.4, misses by 19.5) | 3183.7 (+524.5) | no |
| retrieve-zh-exception (2032 rows) | 2638.7 / 2748.4 | 2693.6 | 2464.7 | 2403.8 (-289.8) | 2459.2 (-234.4) | yes |

**D3 - FAIL.** Three cases have mean B/A > 1.03: history-zh-correction 1.153 (B1 0.976,
B2 1.330; TTFT 394.6 ms in B2 vs 239-248 elsewhere), retrieve-zh-table 1.114 (B1 1.100,
B2 1.128; a 100-token prompt that makes no ANE call), retrieve-en-exception 1.063. Per
category, B arm / A mean: clean B1 coding 1.0070, conversation 1.0029, retrieval 0.9983,
tool_use 1.0163; contaminated B2 coding 1.0034, conversation 1.0818, retrieval 1.0667,
tool_use 1.0036.

Metric: A 1507.95 / 1504.61 (mean 1506.28 ms), B 1515.56 / 1564.00 (mean 1539.78 ms),
**B/A 1.0222**. The clean B arm alone is 1.0062. A1/A2 differ by 0.22% on the metric and
2.7% / 4.2% on the two long TTFTs.

### Measured facts, inferences, unknowns

- Measured: K=21 was swap-clean in the single ladder arm (stage L) and then
  swap-contaminated one of the two screen B arms. The ladder's single-arm "clean" verdict
  therefore did not reproduce at the 1.59 GB program payload.
- Measured: in the clean B arm the ANE saved 209 ms (en) and 290 ms (zh) of TTFT on
  the ~2030-row prompts, i.e. 10.0 and 13.8 ms per ANE layer. The forecast was 21.8 ms per
  layer (op-level fused 20.9-22.0 ms vs GPU 43.1-43.4 ms). Even this clean arm left the
  equal-category metric 0.62% slower than the A mean: the retrieval-category gain
  (0.9983) is smaller than the short-case slowdowns, mostly in tool_use (1.0163) and
  retrieve-zh-table (1.100).
- Inference (not tested): the short-case slowdowns in the clean B arm, which make no ANE
  call, come from the 1.59 GB of resident ANE programs keeping the host near its paging
  point (51,860 swap-outs during that arm's load/warmup). The smaller-than-forecast
  per-layer saving matches what T3 also saw: Core ML IO conversion and the
  GPU<->ANE handoff are paid per layer at full prompt length and are not in the op-level
  timer.
- Unknown: whether K=12 (0.91 GB) would be swap-clean in all B arms. The ladder's 3-arm
  cap was spent at 39/30/21, and a K=12 arm would save at most ~12 x 10-14 = 120-166 ms per
  long case, i.e. below the 0.5 x 12 x 21.8 = 130.8 ms D2 bar at the lower end and a
  forecast metric change near noise (retrieval-category ~0.3-0.4%, before any short-case
  cost).

## Decision - STOP at stage D (PARKED / IMPLEMENTATION_BLOCKED)

TASK 1d D: "Otherwise STOP: memory -> PARKED/IMPLEMENTATION_BLOCKED; timing ->
TESTED_STOP/MEASURED_STOP. This screen is never redrawn and is never an admission."
D1 (memory) failed, and the contaminated arm drove the large D2/D3 misses, so the
stage-ending reason is memory: **PARKED / IMPLEMENTATION_BLOCKED**. The timing half is
recorded too. The clean B arm missed D2 on retrieve-en by 19.5 ms and was 0.62% slower on
the metric, so the hypothesis's latency claim was not supported in any arm. The 1c
falsifier "a swap-clean ABBA screen without the D2 TTFT reduction" is formally not
triggered, because the screen was not swap-clean.

Not run, by pre-registration: stage E as an acceptance step and stage F (the registered
`gate_v2_final --mode=gain` and its negative control). No registered gate ran, so `gate:
n/a`. No paired v3 quartets exist for this task.

Source state: the branch head `5e5e5a67` (two commits over `.task-base` 5f38bc4e, only
`enginetailor/models/minicpm/{candidate.py,ane_prefill.py}`) turns the ANE path on by
default at COMMITTED_K = 21 behind the kill switch `ENGINETAILOR_MINICPM_ANE=0`. With a
STOP verdict it is archived, not merged, so the tip default path is unchanged
(`default_on: false`).

## Recipe outcome

- `resident-dense-layer-gain-needs-model-lifetime-bound` = **HELD**. Its warnings both
  materialized on this target. The resident representation (1.59-2.94 GB FP16 programs
  beside the 5.4 GB engine) needed a lifetime/payload bound, and the bound found by a
  single ladder arm did not hold across the screen's two B arms. The warm per-layer
  op-level saving (21.8 ms/layer) did not transfer to the end-to-end prefill
  (10.0-13.8 ms/layer in the clean arm).

## Stage E - semantic retention review (terminal-candidate requirement, not acceptance; 51 s collection)

`ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1` for this dispatch, so the terminal candidate
needs an original-versus-candidate answer review even though the verdict is STOP and no
registered gate ran. It is the addendum's judgment receipt, not an acceptance step, and
it cannot change the STOP.

Command (the tool acquires the common Metal lock itself, so it is not wrapped in
`lock_run.py`):

`python <controller>/orchestrate/semantic_compare.py --runtime minicpm-mlx
--candidate-worktree <worktree> --suite
<controller>/targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json
--baseline 5f38bc4e8ba8a8874a41ec8827ffa0105192a57a --baseline-variant public
--candidate-variant candidate --reference <controller>/campaigns/minicpm5-m4-ane-20261021/original-output
--snapshot <snapshot> --output runs/minicpm-ane-prefill-bounded/semantic`

then the same command with `--check-review`.

- Collection completed on committed head `5e5e5a67` (tracked tree clean; candidate variant
  `candidate`, ANE default ON at K*=21) at 04:04:14-04:05:05Z. Receipt: `semantic/receipt.json`
  (kind `comparison`, status `completed`, artifact hashes recorded); evidence
  `semantic/{pairs.json,pairs.md,original.json,candidate.json,review.json}`.
- 16/16 cases reviewed. **15 are `identical`** (exact token/text/stop match with the frozen
  original corpus). **1 changed**: `retrieve-zh-exception` is `equivalent`.
- `retrieve-zh-exception` (zh, retrieval; rubric: preserve owner Mira, checksum validation
  and the prohibition on rebuild):
  - original: `唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。目前由于该异常未解除，无法进行文档分区的重建。`
  - candidate: `唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。目前无法进行任何重建操作，直到该异常解除。`
  - The first sentence is identical. The second is reworded and slightly broader
    ("any rebuild operation" vs "rebuilding the document partition"); it preserves the
    same owner, the same snapshot/checksum unblock condition and the same prohibition
    (the exception line itself says "Do not rebuild while this exception remains open"),
    with no new claim, no lost material and no truncation (both end on EOS). Judged
    `equivalent`; the reasoning and quotes are in `semantic/review.json`.
- `--check-review` printed **`SEMANTIC REVIEW ACCEPTED`** (structured review bound to the
  exact paired-output hash, pinned evidence, reviewer identified). This is the agent's
  review, not an independent semantic oracle.

Stage F (the registered `gate_v2_final --mode=gain` and its negative control) was never
run for this task, by pre-registration, so no paired quartets, HL gain or control receipt
exist. The STOP stands.

## Commands and elapsed times (final turn)

- `python -m enginetailor.smoke` -> SMOKE PASS (preflight).
- `semantic_compare.py ... --output runs/minicpm-ane-prefill-bounded/semantic` -> collection
  completed, 51 s (04:04:14-04:05:05Z).
- `semantic_compare.py ... --check-review` -> `SEMANTIC REVIEW ACCEPTED`.
- `python -m orchestrate.campaign.worker_handoff --slug minicpm-ane-prefill-bounded`.

TASK-DONE minicpm-ane-prefill-bounded
