---
slug: native-stage2-timeline-a
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: suite_request_latency_s
metric_before: 432.18
metric_after: 432.18
metric_direction: lower
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: native-stage2-timeline
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "On tip e02a1307 the MTP verify cycle is GPU-paced (about 91% GPU busy) but runs at 2.5-2.8x its byte floor at the measured 1.08 TB/s (e1k 24.1 ms vs 8.6 ms, e100k 29.3 ms vs 11.6 ms); the gap is the GPU efficiency of the in-chain expert qmv (9.2 ms, floor 3.6 ms) and dense multirow gemv (8.3 ms, floor 2.8 ms), not host time and not glue (residue at most 3.3 ms); prefill is within 1.40x of its floor."
direction_evidence: RESULT.md,runs/native-stage2-timeline-a/timeline-summary.json
summary: "Read-only Stage-2 tip roofline (in-process, xctrace blocked in the worker): decode verify 2.5-2.8x above its byte floor, driven by GPU kernel efficiency in experts + dense gemv; prefill 1.40x; roofline upper bound 253 s (58%) of the 432 s suite, about 112 s (26%) if the verify reaches 60% of achievable bandwidth."
---

# native-stage2-timeline-a: Metal timeline and roofline of the Stage-2 tip (read-only)

The tip is `e02a1307ba8f5c3a05f3eb4457152f2e6608d42a`. The source tree is unchanged and nothing was committed.
The host is an M5 Ultra (80 GPU cores, 96 GB). The engine interpreter is oMLX CPython 3.11 with MLX 0.32.4. The default
path has MTP on at depth 2. Every model process ran under `lock_run.py --lock /tmp/enginetailor-metal.lock`.

## Gate

The trusted restatement is `PYTHONSAFEPATH=1 …/.venv/bin/python …/gate_native_judge.py --runtime-worktree .`. It printed:

> `GATE PASS: native judge trial 40 ADMITTED e02a1307… at full tier: suite 432.18 s (-38.59% vs oMLX MTP-off), semantic PASS, 0 garbled`

This task made no judge request. The `metric_before` and `metric_after` fields are trial 40's suite; this task does not
move it.

## Instrument: what I could measure, and the deviation from TASK §1-§2

- **xctrace is blocked inside this worker.** The stable blocker ID is `xctrace-blocked-in-hmz-worker-seatbelt`, and the
  details are in `runs/native-stage2-timeline-a/xctrace-blocker.txt`.
  - Every `xctrace record` (Xcode 27.2, with `DEVELOPER_DIR` set) aborts with
    `Assertion failed: (_coreForNextRun != core) … XRAugmentationManager resetAnalysisCoreForPreflight`. The output is
    0 B, even with `env -i` and with `/bin/sleep` as the target.
  - `xctrace` cannot resolve the built-in template "Time Profiler".
  - In the same shell, `ps` is "operation not permitted" and `mkdir` under
    `/Users/infini-studio/Research/inkling2-native-external-evidence/` is "Operation not permitted", even with the tool sandbox
    off.
  - So the worker runs under an inherited seatbelt. The host itself is not broken: the manager shell records with the same
    binary (`XRTRACE-VERIFICATION-manager-20261125.md`).
  - The `metal_profile.py doctor` preflight also could not write its output directory, which is outside the worktree.
- **Fallback instrument: in-process timing**, following `metal-profile-report` and `enginetailor-profiling` §4b, plus the
  timed-unit rules in `enginetailor-measurement-design/references/metal.md`. It ran in three processes, sequentially,
  under the lock:
  1. **`prod`** (production environment):
     - the roofline micro-benchmarks;
     - byte and FLOP accounting from the loaded model's shapes and dtypes;
     - e1k 256-token requests (twice, as an A/A check) and one e100k 128-token request, with the production cycle split
       into build / `async_eval` encode / wait / host;
     - one e100k prefill (2048-row chunks, production loop), timed per chunk.
  2. **`gpu1cb`** (`MLX_MAX_OPS_PER_BUFFER = MLX_MAX_MB_PER_BUFFER = 1e6`, so each eval is one command buffer):
     - the same decode requests;
     - in this mode `async_eval` measures pure host encode and the following wait measures GPU time. This is the s2u6/s2u7b
       instrument.
     - Its prefill used 256-row chunks. The first attempt prefilled 1023 rows in one command buffer and failed with
       `kIOGPUCommandBufferCallbackErrorOutOfMemory` (`inproc-gpu1cb-attempt1-oom.log`).
  3. **`ablate1cb`** (one command buffer per eval, e1k only): an in-chain class ablation of the exact verify. Experts,
     dense multirow gemv (router kept), attention and lm_head are each replaced in turn by zeros, with a full rollback
     after each, as in `s2u4-salvage/r0/price.py`. The draft is timed alone.
- **Not measurable with this instrument:**
  - command buffers and encoders per cycle in production;
  - host gaps between command buffers;
  - GPU time by kernel name.

  These need the Metal System Trace this worker cannot record. GPU time is attributed by class (ablation) and by context
  delta instead.
- **Boundary note.** The `gpu1cb` process's e100k request, prefilled through 256-row one-command-buffer chunks, reported
  an MLX `get_peak_memory` of 94.3 GB. That is above the TASK's 84 GB footprint ceiling. It is an allocator peak, not a
  measured `phys_footprint`. Swap grew 0.70 GB (3.15 → 3.84 GB used), which is within the 2 GB limit. The production
  process peaked at 38.8 GB with swap growth 0. The ablation stayed at e1k (24.4 GB) to avoid repeating the e100k
  one-command-buffer prefill.
- Trace files: none. The probe outputs were 0 B. `runs/native-stage2-timeline-a/evidence-manifest.json` lists sha256 and
  bytes for every evidence file. The largest is 22 KB, so every file is under 50 MiB.

## Per-phase timeline (in-process, tip e02a1307, MTP depth 2)

| phase | unit | production wall | GPU per unit (one command buffer) | host encode (one command buffer) | production split build / encode / wait / host (ms) | GPU busy (estimated) | host-exposed per unit |
|---|---|---|---|---|---|---|---|
| (a) e1k decode, 256 tokens | verify cycle (1.846 tokens) | **24.08 ms** (A/A repeat 24.01); TPOT 13.11 ms | verify **19.35** + draft **2.66** = 22.02 ms | 8.30 ms (+4.43 ms build) | 3.76 / 17.80 / 2.18 / 0.42 | **0.91** | 2.07 ms |
| (b) e100k decode, 128 tokens | verify cycle (2.0 tokens) | **29.27 ms**; TPOT 14.81 ms; TTFT 26.85 s | verify **24.24** + draft 2.66 = 26.90 ms | 8.47 ms | 3.74 / 23.11 / 2.10 / 0.41 | **0.92** | 2.37 ms |
| (c) e100k prefill chunk 48 (2048 rows, S = 98304) | chunk | **609.3 ms** (chunks 47 / 49: 613.2 / 618.7) | not isolated: the one-command-buffer prefill runs out of memory. The chunk is GPU-paced: `async_eval` returns only after 569 ms, the wait is 34 ms, the build 6.2 ms | n/a | 6.2 / 569.1 / 34.0 / n/a | about 0.99 (host is only the 6 ms build) | about 6 ms |

How these columns were derived:
- GPU busy = (one-command-buffer verify GPU + draft GPU) / production cycle. This assumes the kernels are identical in both
  modes; only the command-buffer batching differs.
- Draft GPU is the e1k value from `ablate1cb`, and it is applied to e100k too.
- Production encode (17.8 ms) is larger than pure encode (8.3 ms) because the command buffers commit while the GPU runs.
  The cycle is paced by the GPU.
- The whole e100k prefill took 24.84 s in the manual loop; the judge TTFT is 25.16 s. Chunk walls rise from 381 ms at
  S ≈ 0 to 609 ms at S ≈ 98k.

### GPU of the exact verify by class

One command buffer, serialized, e1k, median of 45 k = 2 cycles. File: `ablate1cb-e1k.json`.

| class | GPU ms per cycle | share of verify GPU (20.54 ms serialized) | byte floor (ms) | GPU / floor |
|---|---|---|---|---|
| routed experts (dedup qmv w13 + swiglu + w2, L = 3) | **9.24** | 45% | 3.56 (3.85 GB) | 2.6× |
| dense multirow gemv (q/k/v/o, `gate_attn`, `wr`, loop controllers; 62 MB per visit × 48) | **8.30** | 40% | 2.77 (2.99 GB) | 3.0× |
| attention, e1k | 1.86 | 9% | 0.19 | 9.8× (latency-bound) |
| attention, e100k (= 1.86 + e100k−e1k verify GPU delta of 4.89) | **6.75** (estimate) | about 28% of 24.24 | 3.26 (3.53 GB KV) | 2.1× |
| lm_head (ablation is non-additive at −2.16 ms, as in s2u4; s2u4 replay 0.99 ms used) | 0.99 | 5% | 0.86 | 1.15× |
| residue: glue, norms, conv, loop messages | **0.15** with the lm_head replay; **3.30** if the ablation is taken at face value | 1–16% | about 0 | n/a |
| draft (separate command buffer) | 2.66 | n/a | 1.22 (0.39 GB module + 0.93 GB lm_head) | 2.2× |

Caveat: ablations are not strictly additive. Zeroing a class also removes the latency of its dependency chain. Read the
residue as a range.

## Confirm / correct the Stage-2 claims (TASK §0)

| claim | prior value | this tip, measured | verdict |
|---|---|---|---|
| MTP verify cycle is GPU-paced (`s2u6-salvage/price-tail.json`) | e1k: host encode ≈ 9 ms vs GPU ≈ 20 ms | e1k: encode **8.30** vs GPU **19.35** ms (serialized 20.54). e100k: **8.47** vs **24.24** ms. Production GPU busy ≈ 91–92%; host-exposed 2.1–2.4 ms per cycle | **confirmed** |
| Unattributed in-chain time in the e100k verify (`s2u4-salvage/r0/price-verify.json`) | ≈ 12.8 ms of ≈ 32.8 ms (before units 6–8) | e100k verify GPU is now **24.24 ms**. The in-chain class attribution (table above) leaves a residue of **0.15–3.3 ms**. Prior residue = serialized eval minus isolated class replays (experts 6.38 + dense 1.68 + router 0.24 + lm_head 1.00 + attention 10.69 = 19.99 ms). In-chain, dense costs **8.30 ms vs 1.92 ms** replayed and experts **9.24 vs 6.37 ms**: the same kernels issued one at a time in the 48-visit dependent chain run far below bandwidth. Units 6–8 have since removed about 1.2 ms of glue and cut verify attention (unit 8, e100k TPOT −15.6%) | **corrected.** The 12.8 ms was mostly the in-chain under-utilization of the dense and expert kernels (plus attention, since cut by unit 8). Hidden glue or host gaps were not the cause |
| GPU cost per removed glue launch (`s2u6-salvage/worker-RESULT.md`) | ≈ 1.2 µs | no named-kernel timeline and no source variant in a read-only task. The residue bound of 3.3 ms per cycle is consistent with it | **not measurable** here |
| e100k prefill chunk at S ≈ 98k (`s2u7b-salvage/worker-RESULT.md`) | GPU-paced, ≈ 590 ms GPU per chunk after the glue kernels | chunk 48 wall **609 ms** (neighbours 613 / 619). The host cannot run ahead: `async_eval` blocks 569 ms, wait 34 ms | **confirmed**, within 3% of 592 ms. The GPU-only time was not isolated |

## Trace overhead

Not applicable: no trace could be recorded. Instrument perturbation instead:
- One-command-buffer mode adds **+8.4 / +8.2 ms per cycle** (e1k / e100k), because encode is serialized before the GPU
  starts. The GPU times above come from the wait and exclude this.
- e1k tokens are identical across modes (sha `4fc07771b6869e8f`).
- The e100k one-command-buffer trajectory differs (sha `7d24cafc…` vs `4793b2c9…`, 1.984 vs 2.0 tokens per cycle)
  because that process prefilled with 256-row chunks.
- Production A/A: e1k cycle 24.08 vs 24.01 ms (0.3%).

## Roofline

Achievable rates, measured in the same process, untraced, best of 5:

| quantity | measured | how |
|---|---|---|
| copy bandwidth (bf16 negation, 4 GiB read + 4 GiB write) | 1070 GB/s | timed MLX op |
| read bandwidth (sum over 4 GiB) | **1081 GB/s** | timed MLX op |
| bf16 matmul | **110.8 TFLOP/s** at 2048×2304×9216; 105.0 at 8192³ | timed MLX op |
| routed experts at prefill shape (real layer weights, 2048 rows × 8) | **74.5** (nvfp4) / 71.4 (mxfp8) TFLOP/s | timed MLX op |
| `mx.fast.scaled_dot_product_attention` (q 2048 × 24 heads, KV 100352 × 8, d 128) | **96.4 TFLOP/s** | timed MLX op |

Bytes, from the loaded model:
- dense non-expert weights: **2.988 GB per forward** (48 visits; the 12 core layers count 3×);
- 8 active experts: **1.839 GB per token** (44 nvfp4 visits at 4.48 MB per expert, 4 mxfp8 visits at 8.21 MB);
- lm_head: **0.926 GB**;
- draft module: 0.390 GB;
- KV: 4 KiB per position per visit. 8 visits use full attention and 40 visits use the 1024-token sliding window.

| phase | measured wall | measured GPU | floor | GPU / floor | wall / floor | assumptions |
|---|---|---|---|---|---|---|
| e1k verify cycle (MTP depth 2) | 24.08 ms | 22.02 ms | **8.60 ms** (9.29 GB) | **2.56** | **2.80** | every byte read once from DRAM per cycle (12 core layers × 3 passes ≫ SLC); experts = 3 rows × 0.698 unique (s2u4, not re-measured); KV read once for the 3 rows; draft lm_head counted separately (−0.86 ms if fused) |
| e1k per token | TPOT 13.11 ms | 11.93 ms | 4.66 ms | 2.56 | 2.81 | at the measured 1.846 tokens per cycle (acceptance held fixed) |
| e100k verify cycle | 29.27 ms | 26.90 ms | **11.56 ms** (12.49 GB) | **2.33** | **2.53** | as above, plus 3.53 GB KV at S ≈ 102.5k; experts 0.676 unique |
| e100k per token | TPOT 14.81 ms | 13.45 ms | 5.78 ms | 2.33 | 2.56 | 2.0 tokens per cycle |
| MTP-off decode step (reference floor) | n/a | n/a | e1k 5.51 / e100k 8.59 ms | n/a | n/a | 1 row, 8 experts per visit: MTP's floor per token is already below MTP-off's |
| e100k prefill chunk (2048 rows, S = 98304) | 609 ms | ≈ 609 (GPU-paced) | **435 ms** compute (dense 5.36 TF at 110.8, 48 ms; experts 12.52 TF at 74.5, 168 ms; attention 21.0 TF at 96.4, 218 ms). 351 ms at uniform bf16 peak. Bytes floor 33.5 ms (36.2 GB) | **1.40** (1.73 vs bf16 peak) | 1.40 | 38.9 TFLOP per chunk; lm_head not evaluated in prefill; causal triangle approximated by S_avg = 99328; attention floor uses the stock SDPA rate (the NAX kernel adds relative bias and sink) |

Uncertainty:
- The floors are lower bounds. Small M = 3 gemv cannot reach the 1.08 TB/s of a 4 GiB stream.
- The unique-expert fraction (0.68–0.70) is re-used from s2u4.
- If the system-level cache retained part of a loop pass, the floor would be lower still, so GPU / floor would be larger.
  This assumption only widens the gap.
- The class GPU numbers come from serialized one-command-buffer ablations at e1k; the e100k attention is a context delta.
  Expect about ±1 ms per class.

## The three largest open GPU-time classes (successor input)

1. **Routed experts in the verify: 9.24 ms per cycle (45% of verify GPU) against a 3.56 ms floor.** About 5.7 ms per
   cycle is above floor. In prefill, MoE is about 171 ms per chunk (s2u7b), already at MLX's gather_qmm achievable rate
   (168 ms) but 1.5× the bf16 peak (113 ms).
2. **Dense multirow gemv: 8.30 ms per cycle (40%) against a 2.77 ms floor.** About 5.5 ms per cycle is above floor. That
   is about 360 GB/s effective: per visit, roughly 14 MB and 4.7 MB matrices are read one dependent kernel at a time.
3. **Attention: 6.75 ms per cycle at e100k against a 3.26 ms floor** (about 3.5 ms above floor), and 1.86 ms at e1k. In
   prefill, attention is about 280 ms per chunk at S ≈ 98k (s2u7b) against a 218 ms SDPA-rate floor.

Next after those:
- the draft: 2.66 ms of GPU against a 1.22 ms floor;
- host-exposed time: 2.1–2.4 ms per cycle, about 8–9% of the decode wall;
- residual glue: 0.15–3.3 ms per cycle.

## Answer to the owner: where the remaining gap is, and is it worth continuing?

The remaining gap is almost entirely **GPU kernel efficiency in decode**. Host time is a small share and the bytes moved
are not the limiter.

- **Decode verify.** At the measured 1.08 TB/s the cycle's bytes need 8.6 ms (e1k) and 11.6 ms (e100k). The GPU spends
  22.0 and 26.9 ms, and the wall is 24.1 and 29.3 ms: **2.5–2.8× the floor**, with the GPU busy about 91% of the cycle.
  The excess sits in the routed-expert qmv (9.2 ms against a 3.6 ms floor) and the dense multirow gemv (8.3 ms against
  2.8 ms). These kernels are already the deduplicated, glue-fused Stage-2 versions. Each one is small and issued one at a
  time along the 48-visit dependent chain, so it reaches only about 35–40% of bandwidth.
- **Prefill.** It is close to roofline: 1.40× the per-class achievable floor (1.73× against bf16 peak). Recovering all of
  it is worth at most **16–23 s (3.6–5.4%)** of the suite.

Pricing against trial 40's 432.18 s suite, where TTFT is 54.9 s and decode is 377.3 s:
- **Hard roofline upper bound:** about **253 s (58%)**, i.e. a suite of about 179 s. Of that, decode is 237 s and prefill
  16 s.
- **Realistic bracket:** if the verify reached 60% of achievable bandwidth with the current host time, the suite would
  save about **112 s (26%)**.
- **Approaches already in use have little left:**
  - host-side work is worth at most about 32 s (7.3%);
  - more glue fusion is worth about 1–12% (residue 0.15–3.3 ms per cycle); unit 6's −3.6% suite already took the easy
    part.

**My recommendation is to keep optimizing, but only with a structural lever.** Candidates:
- per-visit fused or persistent decode kernels: concatenating the projections that share an input into one gemv (a
  hypothesis to check), or fusing w13 → swiglu → w2 in one expert kernel;
- a decode megakernel over a visit;
- raising MTP acceptance above 1.85–2.0 tokens per cycle.

Another round of small-kernel and glue fusion is unlikely to clear the campaign's 3% suite bar per task. Evidence that
would change this verdict:
- a named-kernel Metal timeline (needs xctrace outside the worker seatbelt) showing large inter-kernel GPU idle inside the
  verify command buffers, which would make launch fusion the lever;
- an M = 3 gemv microbenchmark at these matrix sizes reaching more than 70% of bandwidth in isolation but not in the
  chain.

## Skills, wiki, recipes

- **Skills:**
  - `skills/metal-profile-report/SKILL.md` with `references/analysis.md` and `references/shader-timeline.md`;
  - `skills/enginetailor-profiling/SKILL.md` (§1 ladder, §4b in-process decomposition);
  - `skills/enginetailor-measurement-design/SKILL.md` and `references/metal.md` (timed unit, one eval per unit).

  The `apple-ane` skill was not used (no ANE work).
- **Metal KernelWiki:** `mwiki query 'MoE decode GPU-bound gap to memory bandwidth roofline command buffer idle'`
  returned `fusion` (wiki/fusion.md), `mlx-deployment`, `llamacpp-deployment`, `gemm-moe` (wiki/gemm-moe.md) and
  `measurement` (wiki/measurement.md). I used them as hypotheses only: separate the expression, kernel and submit costs;
  measure prefill and decode separately.
- **Recipes:** none (`recipe_outcomes: none`).
- **Missing capability:** xctrace inside hmz workers (seatbelt). `metal_profile.py doctor` could not write outside the
  worktree.

## Environment and smoke

- Smoke fails on the shared venv, and the cause is the environment, not this task. `python -m enginetailor.smoke` exits
  with rc=1 at step [2/3]. The shared venv is Python 3.9.6: modules fail to import with no `torch`, no `tomllib` and no
  `itertools.pairwise` (`runs/native-stage2-timeline-a/smoke.log`).
- No source was edited and nothing was installed, as the immutable-venv policy requires.
- The model runs used the oMLX CPython 3.11 + MLX 0.32.4 interpreter, as in prior tasks.
- Host: thermal pressure 0 throughout. Swap was 3.15 GB used at start (pre-existing).

## Evidence (untracked, `runs/native-stage2-timeline-a/`)

| file | contents |
|---|---|
| `timeline-summary.json` | per phase, roofline, class split, suite pricing |
| `inproc-prod.json` / `.log` | production run |
| `inproc-gpu1cb.json` / `.log` | one-command-buffer run |
| `ablate1cb-e1k.json` / `.log` | class ablation |
| `inproc-*-attempt1-*.log` | the failed first attempts (int32 shape overflow; one-command-buffer prefill OOM) |
| `xctrace-blocker.txt` | the xctrace failure details |
| `evidence-manifest.json` | sha256 and byte size for every file |
| `smoke.log` | smoke output |
| `scripts/timeline.py`, `scripts/ablate1cb.py`, `scripts/summarize.py`, `scripts/run*.sh` | the scripts, each with a VERDICT docstring |

TASK-DONE native-stage2-timeline-a
