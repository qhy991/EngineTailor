---
slug: omdepth-rtx5070-p1-compile-cudagraph
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: median_latency_ms_per_pair@1280
metric_before: 271.04
metric_after: 267.12
metric_direction: lower
sla_target:
metric_level: L2
cell: omdepth-rtx5070-latency
gate_module: omoe.gate_omdepth
precision: fp16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: omdepth-torch-compile-maturity
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: At the sm_120/WSL2/8GB tip no mature torch.compile mode beats mode="default" by >=5%; both cudagraph-enabled modes (reduce-overhead, max-autotune) abort with CUDA-graph-trees output-aliasing at NMRF.py:177 and max-autotune-no-cudagraphs is 267.12 vs 271.04 ms same-session (-1.44%, inside the 5% noise budget), so the cited 56.5% sm_80-fallback GEMM headroom is not autotune-recoverable here.
direction_evidence: RESULT.md,runs/omdepth-rtx5070-p1-compile-cudagraph/summary-baseline.json,runs/omdepth-rtx5070-p1-compile-cudagraph/summary-maxautoncg.json,runs/omdepth-rtx5070-p1-compile-cudagraph/ab_portfolio.log
direction_reopen_trigger: a torch/inductor release that resolves cudagraph-trees output-aliasing for the OMDepth forward (or a manual cudagraph-safe capture that clones the compiled submodule outputs), or a larger-VRAM box enabling max-autotune+cudagraphs capture — either reopens reduce-overhead/max-autotune to recover the still-open 5.6% launch gap.
summary: Compile-maturity STOP at this tip — cudagraph modes crash on output-aliasing (NMRF.py:177) and max-autotune-no-cudagraphs is -1.44% (noise); gate-safe mode-selection tokens wired default-OFF (ENABLE), DEFAULT_OPT unchanged.
---

# RESULT — OMDepth P1 compile maturity (CUDA-graph + max-autotune)

**Verdict: ENABLE** — gate-safe `torch.compile` mode-selection tokens wired into the
engine's compile branch, **default-OFF** (`DEFAULT_OPT` unchanged). No mode cleared the
`>=5%` same-session paired bar, so the tip default path is byte-identical to before.

## Target / contract

- Model `BridgeDepth/OMDepth-modelv3`, 1× RTX 5070 Laptop 8GB WSL2 **sm_120**, B=1 stereo
  @1280×720 fp16, dataset `20260616train_test_random20`.
- Primary metric `median_latency_ms_per_pair@1280` (lower), noise budget 5%, repeats 3.
- Win bar: `>=5%` lower vs **pinned 289.56 ms** on a same-session paired A/B, GATE + CONTROL
  + guardrail (EPE<=0.95, D1<=1.5) PASS.
- GPU lease `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`), honored throughout under
  `flock /tmp/ane-rtx5070-gpu.lock`.

## (1) MEMORY

- `recipes/INDEX.md`: `torch-compile-fusion-reopens-graph-replay-stop` (WIN) — inductor
  fusion fires even under the "Not enough SMs for max_autotune_gemm" warning, and
  `reduce-overhead` **silently skips cudagraphs when an input is mutated / a compiled
  output is retained**. `EXPERIENCE.md` L290 (pi05 torch.compile) corroborates:
  `reduce-overhead` can't cudagraph a body whose output aliases a persistent tensor, so
  `default == RO` there. No prior OMDepth compile-mode entry (op-class first attempt).
  recipe_ids for this task: **none** → `recipe_outcomes: none`.
- Prior bringup (OMDepth `RESULT.md`): `compile` mode="default" was the decisive lever
  (396.86→274.22, −30.9%); current pinned tip `DEFAULT_OPT="cudnn,tf32,clast,monohalf,compile"`
  = **289.56 ms**.

## (2) EVIDENCE (headroom cited by dispatch)

Contract `headroom_citation` (profile `runs/omdepth-rtx5070-p1-prodpath-profile`, orchestrator-archived):
- **Launch gap 15.29 ms / 5.6%** — 2311 launches/iter, WSL2 `Command Buffer Full` →
  recoverable by **CUDA graphs** (`reduce-overhead` / `max-autotune` cudagraph trees).
- **GEMM 146.6 ms / 56.5%** on Ampere `cutlass_80`/`sm80_xmma` kernels (sm_120→sm_80
  fallback) → hypothesised recoverable by **max-autotune** sm_120 tiles.
- Attention already flash, channels-last a no-op — untouched, per scope.

## (3) HYPOTHESIS (falsifiable)

Upgrading the four compiled submodules (`mono`, `stereo_encoder`, `align_0/1`) from
`mode="default"` to a cudagraph mode recovers the 5.6% launch gap, and/or `max-autotune`
recovers a meaningful slice of the 56.5% GEMM bucket, for a `>=5%` same-session median win.
**Falsifier:** best gate-clean candidate is `<5%` below the same-session baseline arm.

## (4) TRY — same-session paired A/B portfolio

Engine edit (`bridgedepth/bridgedepth.py`, capture model = shared edit + gated tokens):
added **inert** compile-mode tokens `cudagraph→reduce-overhead`,
`maxauto→max-autotune`, `maxautoncg→max-autotune-no-cudagraphs`. Tokens change nothing
when absent — `DEFAULT_OPT` (`...,compile`, mode="default") and the `OMDEPTH_OPT=""`
oracle path are byte-identical (verified: inertness unit-check + gate self-consistency
max|Δ|=0.000e+00). Bench honors `OMDEPTH_OPT`; exact contract `benchmark_command`
(`--max-width 1280 --precision fp16 --warmup 1 --retain 3`, 20 pairs → median of 60).

| arm | `OMDEPTH_OPT` token | mode | median ms | vs pinned 289.56 | vs same-session base | peak MiB | status |
|---|---|---|---:|---:|---:|---:|---|
| **baseline** | `compile` | default | **271.04** | −6.40% | ref | 1286 | REF (drift: box ~6% fast this session) |
| cudagraph | `cudagraph` | reduce-overhead | — | — | — | — | **RUNTIME FAIL** |
| **maxautoncg** | `maxautoncg` | max-autotune-no-cudagraphs | **267.12** | −7.75% | **−1.44%** | 1288 | GATE+GUARD CLEAN |
| maxauto | `maxauto` | max-autotune | — | — | — | — | **RUNTIME FAIL** |

Both cudagraph-enabled modes abort identically at first replay:

```
RuntimeError: Error: accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run.
  File ".../bridgedepth/stereo/NMRF.py", line 177, in forward
```

The OMDepth forward retains a compiled submodule's output tensor and reads it in NMRF
*after* the next cudagraph-trees replay overwrites the static buffer — the classic
cudagraph-trees aliasing hazard (matches the `torch-compile-fusion-reopens-graph-replay-stop`
recipe's "RO can't cudagraph a retained/mutated output" note). Not tunable from the
compile-path token surface without cloning submodule outputs (out of the bridgedepth.py
compile-branch budget). Per the TASK WSL2 note ("if a mode breaks/OOMs, record it and
move on"), both are recorded FAIL.

**Acceptance authority (run on the unchanged `DEFAULT_OPT` = pristine compile path):**
- `GATE PASS` — oracle self-consistency max|Δ|=0.000e+00; candidate vs oracle **EPE=0.0137
  D1=0.03%** (bars EPE≤0.05, D1≤1.0); shape/finite OK `(1,720,1280)`.
- `CONTROL PASS` — broken stereo path convicted (EPE=49.23, D1=100%).
- Guardrail on the `maxautoncg` disparities: **MEAN EPE=0.7731 D1=0.60%** (bars ≤0.95,
  ≤1.5) — quality identical to the baseline tip (0.7730 / 0.60%). So the token is not
  merely gate-safe but quality-clean; it simply isn't a ≥5% win.

## (5) JUDGE

**Falsifier fired.** Best gate-clean candidate `maxautoncg` is **−1.44%** vs the
same-session baseline (271.04→267.12) — inside the 5% noise budget, so no drift-controlled
win. Judged against the pinned 289.56 it reads −7.75%, but the same-session baseline arm is
already 271.04 (the box runs ~6% fast this session, matching the prior bringup's 274.22);
crediting that drift to the lever would be dishonest — the paired A/B exists precisely to
remove it. The 56.5% sm_80-fallback GEMM bucket is **not** autotune-recoverable at this tip
(inductor's default already selects near-optimal kernels; exhaustive autotune buys only
noise), and the 5.6% launch gap is **blocked** by cudagraph-trees output-aliasing.

→ **ENABLE, not WIN.** The compile-mode token machinery is durable, gate-safe, default-OFF
substrate: it makes selecting `reduce-overhead` / `max-autotune[-no-cudagraphs]` a
one-token change the moment the direction reopens (upstream cudagraph-aliasing fix, a
cudagraph-safe capture that clones the submodule outputs, or a larger-VRAM box). Merges
with `DEFAULT_OPT` unchanged → zero tip regression by construction. **STOP** was the
alternative (leave unmerged); ENABLE is chosen because the TASK verdict contract
pre-authorizes "gate-safe compile-mode scaffolding wired but <5%" as ENABLE and the tokens
are reusable scaffolding, not dead code.

### Variant VERDICTs (kept in `bridgedepth.py`, env-gated OFF)

- `cudagraph` (reduce-overhead) — **FAIL/OFF**: cudagraph-trees output-aliasing at
  NMRF.py:177. Reopen: upstream fix or clone-on-output capture.
- `maxauto` (max-autotune) — **FAIL/OFF**: same aliasing (cudagraphs enabled by mode).
- `maxautoncg` (max-autotune-no-cudagraphs) — **ENABLE/OFF**: gate+guardrail clean,
  −1.44% (noise). Reopen: a fresh profile showing the GEMM bucket re-widened, or a
  sm_120 tile family autotune can actually beat.

## Delivery

- Worker-owned commit: `campaigns/omdepth-rtx5070-latency/patches/omdepth-p1-compile-cudagraph.patch`
  (git-style unified diff of the `bridgedepth.py` compile branch relative to
  `$ANE_OMDEPTH_ROOT`; round-trip-verified `patch -p1` reproduces the edit).
- `DEFAULT_OPT` left pristine `cudnn,tf32,clast,monohalf,compile` (no tip default change).
- Untracked (orchestrator-owned): this `RESULT.md`, `runs/omdepth-rtx5070-p1-compile-cudagraph/**`
  (per-arm `summary-*.json`, `ab_portfolio.log`, `guardrail-maxautoncg.log`, driver scripts).
- Env: conda `ane`, `ANE_OMDEPTH_ROOT=/home/anonymous/depth/OMDepth`,
  `ANE_OMDEPTH_DATA=/home/anonymous/depth/20260616train_test_random20`, `CUDA_VISIBLE_DEVICES=0`.
- `python -m omoe.smoke` PASS before and after the edit.

TASK-DONE omdepth-rtx5070-p1-compile-cudagraph
