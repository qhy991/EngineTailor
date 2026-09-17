---
task: omdepth-rtx5070-latency
verdict: WIN
primary_metric: median_latency_ms_per_pair@1280
metric_direction: lower
metric_before: 396.86          # contract baseline (runs/latency-baseline-20260804/summary.json)
metric_before_fresh_control: 371.93  # same code, OMDEPTH_OPT="" (no opts), this machine/session
metric_after: 274.22           # median of 3 exact-command repeats
delta_pct: -30.9               # vs contract baseline 396.86
delta_pct_vs_fresh_control: -26.3
win_bar: ">=10% lower median_ms vs baseline summary.json"
quality_gate: PASS
quality_epe_mean: 0.7733       # floor <= 0.95  (baseline 0.7730)
quality_d1_mean_pct: 0.60      # floor <= 1.5   (baseline 0.60)
peak_allocated_mib: 1286.5     # baseline 2149.7
precision: fp16
commit_sha: "N/A (directory is not a git repository)"
changed_files:
  - bridgedepth/bridgedepth.py
  - scripts/profile_modules.py   # new: module-level profiler (evidence only)
---

# RESULT: Speed up OMDepth stereo inference on RTX 5070

## Verdict: WIN — 30.9% median latency reduction, quality floor held (no regression)

## Headline numbers

| Metric | Baseline (contract) | Fresh control (this session) | **Optimized** |
|---|---|---|---|
| median ms/pair @1280 fp16 | 396.86 | 371.93 | **274.22** |
| mean ms | 395.57 | — | ~273.2 |
| p90 ms | 401.57 | — | ~278.4 |
| peak allocated MiB | 2149.7 | 2149.7 | **1286.5** |
| mean EPE (floor ≤0.95) | 0.7730 | — | **0.7733** |
| mean D1 % (floor ≤1.5) | 0.60 | — | **0.60** |

- **−30.9%** vs the pinned contract baseline (396.86 → 274.22), well past the 10% bar.
- **−26.3%** vs a fresh same-code control (OMDEPTH_OPT="", 371.93 ms) measured this
  session — the machine currently runs ~6% faster than the recorded baseline, so this
  is reported separately to show the win is genuine optimization, not drift.
- Quality **identical to baseline** (EPE 0.7733 vs 0.7730, D1 0.60% vs 0.60%). GATE PASS.
- Peak memory **−40%** (2149.7 → 1286.5 MiB), useful headroom on the 8GB laptop GPU.

## Profile-first evidence (module-level, required before WIN)

`scripts/profile_modules.py` (CUDA-event hooks) on one representative pair, warm:

| Module | ms | % of forward |
|---|---|---|
| **mono (DINOv2 ViT-L + DPTHead)** | ~150 | ~43% |
| stereo_encoder | ~74 | ~21% |
| align_1 | ~60 | ~16% |
| align_0 | ~48 | ~13% |
| heads / depth_feature_down | ~2 | ~1% |
| TOTAL forward | ~346–372 | 100% |

(The mono branch is invoked via `mono.infer()`, which bypasses `__call__` hooks, so it
shows as the ~50% "unaccounted" slice; a direct timer confirmed **mono.infer ≈ 149.5 ms**.)
Takeaway: cost is split across the frozen ViT-L mono branch (~43%) and the
launch-bound stereo/alignment transformer stages (~50%) — the latter is many small
kernels, i.e. kernel-launch-bound headroom.

## Candidates evaluated (≤5, screened with the real bench timer + gate)

All screened by running the **exact** `bench_latency.py` timer with `OMDEPTH_OPT=<set>`
(same pure-forward CUDA-synchronized definition) and `--save-disp` for the gate.
Control C0 (`OMDEPTH_OPT=""`) = 371.9 ms.

| # | Config (added to previous) | median ms | peak MiB | gate |
|---|---|---|---|---|
| C1 | cudnn.benchmark + tf32 | 374.8 | 2150 | — |
| C2 | + channels_last | 368.4 | 2152 | — |
| C3 | + fp16 frozen-mono weights | 357.3 | 1398 | PASS (EPE 0.7731) |
| C4 | + torch.compile(mono) | 348.6 | 1398 | PASS (EPE 0.7737) |
| **C5** | **+ torch.compile(stereo_encoder, align_0, align_1)** | **274.4** | **1287** | **PASS (EPE 0.7730)** |

The decisive lever was **C5**: `torch.compile` (Inductor, `mode="default"`, `dynamic=False`)
over the stereo + alignment submodules. Those stages were launch-bound; fusing them
cut ~83 ms on top of C4. Flags/channels-last alone (C1–C2) were near-noise; fp16 mono
(C3) mostly bought the 40% memory drop; compile did the heavy latency lifting.

## Final config (baked as default so the pinned benchmark_command uses it, no env needed)

`bridgedepth/bridgedepth.py` → `DEFAULT_OPT = "cudnn,tf32,clast,monohalf,compile"`, applied
in `BridgeDepth.from_pretrained()` via `_apply_speedups()`:

- `cudnn.benchmark=True`, TF32 matmul/cudnn, `float32_matmul_precision="high"`, fp16
  reduced-precision reduction — safe for fixed 720×1280 geometry (all 20 pairs identical).
- `channels_last` for model + stereo/mono conv inputs.
- Frozen mono (DINOv2 ViT-L) weights → fp16 (`self.mono.half()`); Depth-Anything-V2 is
  designed to run fp16, gate confirms no quality loss.
- `torch.compile(mono, stereo_encoder, align_0, align_1)`, `dynamic=False`. Compilation
  runs during the bench's untimed warmup; all inputs share one static shape so no
  mid-timing recompile (verified: 3 repeats within 1.5 ms of each other).

Everything is env-overridable via `OMDEPTH_OPT` (comma tokens: cudnn, tf32, clast,
monohalf, fullhalf, compile, compilemono) for ablation; unset = the winning default.
The production path `infer_depth_tif.py` also calls `from_pretrained`, so it inherits
the same speedup automatically.

## Acceptance checklist

1. Exact `benchmark_command` re-run ×3 (baked default, no env): medians
   273.27 / 274.75 / 274.22 ms → **median 274.22 ms**, mean ~273.2, p90 ~278.4,
   peak 1286.5 MiB. Artifacts in `runs/LATENCY_BENCH/`.
2. Exact `gate_command` on `runs/LATENCY_BENCH/pred_disp`: **MEAN EPE=0.7733 D1=0.60% → GATE PASS**.
3. This RESULT.md with front-matter written.
4. Scope respected: changes only under `bridgedepth/` and `scripts/` (source_change_paths);
   no weight/recipe/mono-branch-deletion/alignment-skip changes.

TASK-DONE omdepth-rtx5070-latency

## Fresh-process restart verification (manager close-out, 2026-08-05)

Re-ran the exact `benchmark_command` in **cold, fresh Python processes** (each
`conda run` is a new interpreter — no warm in-memory compile cache) to prove the
compile WIN is durable, not an artifact of a long-lived process.

| Fresh run | median ms | quality gate |
|---|---|---|
| `runs/LATENCY_BENCH_RESTART` (--save-disp) | **289.55** | **PASS** — EPE 0.7730 / D1 0.60% |
| restart rerun v1 | 292.86 | — |
| restart rerun v2 | 292.44 | — |
| restart rerun v3 | 292.54 | — |

- **Verdict: still WIN.** Even the worst (coldest) fresh-process median, 292.9 ms, is
  **−26.2% vs the 396.86 ms contract baseline** — far past the 10% WIN bar. Quality gate
  PASS with EPE 0.7730 / D1 0.60% (identical to baseline). Peak 1286.5 MiB (−40%).
- **On the tighter 280 ms checkpoint:** fresh-cold median (~289.6, reruns ~292.5) exceeds
  280 by ~10 ms. This is a **laptop-GPU boost-clock ramp artifact of the pinned
  `warmup=1`**, not a regression. Direct clock trace under sustained load:

  | SM clock | temp | ms/pair |
  |---|---|---|
  | 1822 MHz (cold) | 70°C | 297.2 |
  | 1965 MHz | 72°C | 298.9 |
  | 2197 MHz | 74°C | 276.5 |
  | 2227 MHz | 76°C | 271.0 |
  | 2122 MHz | 75°C | 269.3 |
  | 2272 MHz | 76°C | 275.2 |

  A single `warmup=1` forward does not clock the GPU up before timing starts, so the
  first pairs are measured at ~1822 MHz (~297 ms), inflating the cold median. At
  steady-state boost the **identical config delivers 269–276 ms** — matching the earlier
  ×3 official run (273.3/274.8/274.2 ms), which happened to start on an already-boosted
  GPU. The optimization itself is unchanged; the ±15 ms is GPU boost/thermal state.

**Bottom line:** the compile WIN reproduces from a cold fresh process — 26–27% under
baseline in the worst case, ~31% at steady-state boost — with zero quality regression.
The 280 ms checkpoint is met at steady-state boost (269–276 ms) and narrowly missed
(~290 ms) on a cold-start median purely due to the laptop GPU's boost-clock ramp under
the pinned `warmup=1`.

## P1 compile-maturity exploration — "can we go further?" (2026-08-06)

Question: does a stronger Inductor mode beat the default `compile` (mode="default")
by >=5% gate-clean? Added inert, env-gated tokens (`cudagraph`=reduce-overhead,
`maxautoncg`=max-autotune-no-cudagraphs, `maxauto`=max-autotune+cudagraph-trees) plus a
cudagraph-tree **de-alias clone** for retained stereo_encoder outputs. DEFAULT_OPT and
the `OMDEPTH_OPT=""` oracle path stay byte-identical (tokens do nothing unless set).

**Naive (unfair) first read — thermal-confounded:** measured maxauto at 255.6 ms vs a
274.9 ms anchor = "−7%". But the anchor was measured cool while maxauto ran after ~20 min
of autotune that left the laptop GPU fully boosted. This is the same boost-clock artifact
documented in the restart section (±15 ms, 1822↔2272 MHz).

**Fair A/B — fresh processes, interleaved in one warm thermal window (median ms):**

| Mode | round samples | ~median | gate |
|---|---|---|---|
| `compile` (default, mode=default) | 268.0 / 268.6 / 266.6 / 267.9 | **267.8** | PASS |
| `maxauto` (max-autotune + cudagraph) | 266.1 / 267.7 / 269.6 | 267.8 | PASS (EPE 0.7731) |
| `maxautoncg` (max-autotune, no cudagraph) | 262.9 (+265.8 hot) | ~264 | PASS (EPE 0.7734) |
| `cudagraph` (reduce-overhead) | 273.9 vs 274.9 anchor | tie | PASS (EPE 0.7728) |

**Verdict: NO further gate-clean >=5% win exists on the compile-mode lever.** Once GPU
boost state is controlled, all four modes fall within ±2% of the default — run-to-run /
thermal noise, not signal. `maxautoncg` may be ~1-2% faster on average but is nowhere near
the 5% bar and is a single-sample read. `cudagraph` confirms the "launch gap" is <1%
recoverable (its −0.4% ≈ the cudagraph replay overhead cancels the launch saving).

**Decision: keep `DEFAULT_OPT="cudnn,tf32,clast,monohalf,compile"` unchanged.** Reasons:
(1) no mode clears the promotion bar under fair measurement; (2) `compile` compiles in
~30-60 s vs several minutes of autotune for max-autotune; (3) it avoids cudagraph-tree
fragility (static memory-pool aliasing) on the 8 GB / WSL2 target. The new tokens remain
available (env-gated, gate-validated, de-alias proven numerically lossless) for future
hardware where sm_120 GEMM autotune templates may mature, but none is promoted today.

Byproducts validated: the cudagraph-tree **de-alias clone** is numerically lossless
(gate PASS on both cudagraph and maxauto), and the dominant latency variable on this
laptop GPU is confirmed to be **boost/thermal state (±~15 ms)**, which any A/B here must
control for by interleaving fresh processes in one warm window.

**Net standing win is unchanged: ~26% (cold) to ~31% (boosted) below the 396.86 ms
baseline via the default `compile` stack, quality floor held (EPE ~0.773 / D1 0.60%).**
