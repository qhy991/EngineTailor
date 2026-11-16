---
slug: ane-layer-mlp-scoring
verdict: STOP
gate: not-run
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
measurement_only: true
archive_only: true
ticket: f5d9cd06095bcd97a898a2fe19e15000
source_trigger: a274c219cd302b5f05115de0dd6aa0e6
---

# RESULT — P005 ANE whole-layer MLP G2/G6 scoring (measurement-only)

Read-only diagnostic. No source file was changed, no campaign was created, no
`main`/`campaign`/`target` ref was moved, no package was installed, and no
performance win is claimed. The deliverable is the issue comment on
[#176](https://github.com/qhy991/EngineTailor/issues/176). No archive PR was
opened because the assignment makes the issue comment the required deliverable
and the `runs/` PR is optional.

## Scope and inputs

Target: `Qwen/Qwen3.5-4B` rev `851bf6e8` + `SJTU-DAI-Sys/Qwen3.5-4B-DLite`
rev `bf98d74a` on the Mac mini (Apple M4, 16 GiB, macOS 27.0.1), serial BF16
decode. Per the issue clarification, the decode-side `runs/dlite-*` admitted
results are outside this score; this ticket covers only whether ANE whole-layer
MLP / wavefront is transferable (G2/G6). Only layer 0's real MLP weights were
used:

| tensor | shape | source dtype |
|--- | --- | --- |
| `model.language_model.layers.0.mlp.gate_proj.weight` | `[9216, 2560]` | BF16 |
| `model.language_model.layers.0.mlp.up_proj.weight` | `[9216, 2560]` | BF16 |
| `model.language_model.layers.0.mlp.down_proj.weight` | `[2560, 9216]` | BF16 |

The FP16 program payload is **141,557,760 bytes** = **141.56 MB decimal** =
**135.00 MiB**; the saved `.mlpackage` is **141,565,917 bytes** = **135.01
MiB**.

No frozen activation was available. Both cells use seeded Gaussian inputs with
target RMS 1.0 (declared): `M=1` for single-token decode and `M=8` for DLite
verification. Inputs, weights, and outputs are synthetic/unit-level only; this
is not a model or workload measurement.

Environment: `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`
(Python 3.12.10), coremltools 9.0, MLX 0.32.3, NumPy 2.5.4. Both Metal locks
were held for every device stage via `orchestrate/lock_run.py`, in one timing
process and in separate fresh processes for the residency check. Host state:
Apple M4, 16 GiB, macOS 27.0.1, AC power, thermal pressure 0 (nominal),
load average about 1.8–2.3, no lock contention. See
`evidence/host-check.json`.

## Timing

5 warmups + 15 timed calls per arm; median and p25–p75 (min–max in
parentheses). The GPU arm is MLX BF16 MLP in the same process; the ANE arm is
one fused FP16 Core ML program with tanh-form SiLU and a 3-way 3072-wide K
split for the down projection.

| M | ANE wall ms | GPU wall ms | ANE / GPU | ANE Core ML ms | Core ML / wall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **2.332** (2.299–2.345; 2.256–2.569) | **1.700** (1.652–1.959; 1.620–2.488) | **1.371** | 2.301 | 0.987 |
| 8 | **2.433** (2.408–2.451; 2.381–2.513) | **1.715** (1.686–1.744; 1.594–2.262) | **1.419** | 2.410 | 0.990 |

ANE placement: `MLComputePlan` reports **all non-const ops on
`MLNeuralEngineComputeDevice` for both programs** (`off_ane_ops=[]`,
`all_on_neural_engine=true`). The process CPU-time / wall-time ratio over 5
predicts is 0.081 (M=1) and 0.074 (M=8), so the runs are not CPU fallbacks.
The compile/load/build cost was 0.76 s / 1.18 s for M=1 / M=8.

Both arms are dominated by fixed call/graph overhead at these tiny row counts:
the GPU gains almost no wall time from M=1 to M=8, and the ANE gains only
0.10 ms. The ANE is nevertheless slower in both cells, by 37% and 42%.

## Residency and paging

Fresh-process check, one compiled program loaded then predicted once, with
`vm_stat` before load, after load, after predict, and after releasing the model
object (`evidence/residency-m1.json`, `evidence/residency-m8.json`):

| program | package bytes | load wired Δ | load resident Δ* | predict wired Δ | swap used Δ | swap-outs Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M=1 | 141,565,917 | **+156.34 MiB** | +296.48 MiB | +0.34 MiB | 0 MiB | 0 |
| M=8 | 141,565,917 | **+137.56 MiB** | +280.47 MiB | +0.27 MiB | 0 MiB | 0 |

\* resident Δ = wired + active + inactive + compressor-stored + compressor-
occupied; it includes file-cache/page-in activity and is an upper bound on the
program's own footprint. The process RSS delta on load was only 11.2–11.3 MiB
because the compiled program is largely file-backed/shared; the system-wide
wired delta is the relevant G2 quantity.

The saved package alone bounds 32 programs at **32 × 135.01 MiB = 4.22 GiB**
(4.53 GB decimal of weight bytes per token). The measured wired delta bounds
32 programs at **4.30–4.89 GiB** (`M=8` 4.299 GiB, `M=1` 4.886 GiB), consistent
with the prediction's ≥4.2 GiB lower bound and with the 5.53 GiB fitted wired
figure (185.4 MB × 32). During both the main timing run and the fresh
residency runs, `Swapouts` and `Pageouts` deltas were **0** and swap used stayed
at **972.94 MiB**; there was no paging in this probe.

The target's own calibration records a BF16 engine peak of **11.9 GB at 32K**
(`targets/qwen35-4b-dlite-m4-bf16-v1/CALIBRATION.md`), leaving roughly 12 GiB
of host budget. Adding the 4.22–4.89 GiB program footprint to that measured
engine peak is already over the budget before any per-layer handoff, KV, or
compiled-program overhead is counted. A full 32K engine-peak run was not
performed here because this ticket is a unit-level measurement-only probe and
the frozen activation input was unavailable; the calibration number is cited,
not re-measured.

## P005 score

### G6 — unit economics: **CONFIRM**

The ANE does not beat the GPU on either decode-shaped cell:

- `M=1`: ANE 2.332 ms vs GPU 1.700 ms = **1.371× slower**.
- `M=8`: ANE 2.433 ms vs GPU 1.715 ms = **1.419× slower**.
- Effective weight-stream rate from the unit medians is **60.7 GB/s (ANE)**
  vs **83.2 GB/s (GPU)** at M=1, and **58.2** vs **82.6 GB/s** at M=8. The
  ANE number sits at its expected ~64 GB/s ceiling rather than at the system's
  ~120 GB/s ceiling.

A naïve serial extrapolation of the measured M=1 medians across 32 layers
(forecast, not a model measurement) is **74.6 ms/token on the ANE** vs
**54.4 ms/token on the GPU**, for 4.53 GB of MLP weights per token. That is
close to the predicted ANE floor of **70.8 ms** (4.53 GB / 64 GB/s) and well
above the predicted system floor of **37.7 ms** (4.53 GB / 120 GB/s). Under the
specified unit arms the ANE is not a faster whole-layer MLP for this decode
pairing.

### G2 — resident program footprint: **CONFIRM**

The compiled FP16 program is 135.01 MiB (141.56 MB), so 32 distinct programs
are at least **4.22 GiB** of weight/package bytes. The measured system wired
increment for one program is 137.6–156.3 MiB, or **4.30–4.89 GiB for 32
programs**, with no swap-out in the isolated check. Against the target's
measured 11.9 GB (≈11.08 GiB) 32K BF16 engine peak and the ~12 GiB host
budget, the whole-layer offload does not fit even on the most favorable
measurement.

### One-line conclusion

**P005 G6 = confirm (ANE is 1.37–1.42× slower than the GPU on M=1/M=8 and its
effective weight-stream rate is only ~58–61 GB/s); G2 = confirm (one program is
135 MiB / 137.6–156.3 MiB wired, so 32 programs cost 4.22–4.89 GiB and cannot
coexist with the measured 11.9 GB engine peak).**

## Evidence

- `PLAN.md` — pre-registered shapes, arms, metrics, and stop rule.
- `evidence/host-check.json` — host facts and lock state.
- `evidence/probe.json` — full timing, placement, `vm_stat` snapshots, and
  input/output declarations for both cells.
- `evidence/residency-m1.json`, `evidence/residency-m8.json` — fresh-process
  single-program load/predict/release residency receipts.
- `scripts/probe.py`, `scripts/residency_single.py` — task-owned measurement
  scripts (not repository source).

## Limitations

- Synthetic Gaussian inputs, not captured activations; the timing conclusion
  is about the specified unit arms and decode shapes, not end-to-end model
  quality.
- No 26-case workload, no wavefront, no gate, no admission, and no model-level
  ANE run.
- No full 32K engine-peak rerun; the 11.9 GB figure is the target's existing
  calibration.
- The 32-layer ms/token figures are unit-median extrapolations, explicitly not
  a model measurement.

TASK-DONE ane-layer-mlp-scoring

## Archive note (2026-11-17, #463)

This finished measurement-only run was still living only in worktree
`ane-layer-mlp-scoring-f5d9cd06095b` (HEAD `e5587d8a`, an ancestor of
`origin/main`). It is archived here in the round-97 worktree cleanup; the
verdict above is unchanged and no source file was ever modified. Evidence
(PLAN, 6 evidence files, 2 scripts, 144 KiB) is in
`runs/ane-layer-mlp-scoring/evidence/` with `SHA256SUMS`.
