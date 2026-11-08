# op-atlas-20261107 — RESULT

Measurement-only ANE × GPU operator capability/cost atlas vertical slice
([issue #211](https://github.com/qhy991/EngineTailor/issues/211)).
**Advisory data only — no runtime change, no campaign, no gate, no admission, no performance win is claimed.**
Host: Apple M4, 16 GB, macOS 27.0.1 · MLX 0.31.2 · coremltools 9.0 · Python 3.13.3
(pins in `manifest.json` and every cell; a version or host change ⇒ re-run).

## Cell count and failures

- **179 cells OK, 0 failed** (requirement was ≥24). Families: `mlp_gate_up_down`
  (96), `qkv` (48), `norm` (12), `rope` (12), `sdpa` (8), `conv` (3). Full table
  in `index.md`; per-cell JSON in `cells/`.
- Nothing skipped by placement failure except by design: the **SDPA family has no
  ANE arm** (issue #211 excludes it), `conv1d` covers only T1408 (optional scope).
- **CPU-fallback flags inside otherwise-OK families** (not failures — the atlas
  records them as flags, never as ANE numbers): `norm` and `rope` at M1/M8
  (tiny programs, lessons L27 reconfirmed on M4), `k_proj`/`v_proj` at M1 only
  (N=256, T=1). Everything else placed fully on the ANE.

## What the numbers show (wall medians, same process, same seeded input)

**MLP projections (m5 = 2048/6144, q35 = 2560/9216, real layer-20 weights).**
ANE fp16 beats GPU bf16 at *every* bucket, including decode: m5 gate 1.40× (M1),
2.16× (M8), 1.36× (T512), 1.54× (T1408); m5 down 1.15-1.34×; q35 1.60×
(gate/up) and 3.11× (down — the K=9216 GEMM is slow on MLX 0.31.2 bf16,
36.7 ms). GPU **fp16** is the better GPU tier at small M (m5 gate M1: 0.50 ms
fp16 vs 0.75 bf16). ANE fp16 error (4.1-4.4e-4) is ~5× *better* than GPU bf16
(2.3e-3); down's K-split adds accumulation error (1.26e-3). At M1 the ANE runs
at ~50 GB/s — weight-bandwidth-bound, matching the 64 GB/s ANE fact.

**Attention projections (MiniCPM5 geometry).** ANE wins big where the GPU is
dispatch-bound: q_proj 5.0× (M1), 7.3× (M8), 3.3× (T512), 1.6× (T1408); o_proj
3.5-4.9× (M1/M8). k_proj at T512: ANE 0.50 ms vs GPU 5.52 ms (11×) — MLX 0.31.2
sends N=256 K=2048 shapes into a slow split-K region at that M (cf. L49's
dispatch-switch note on 0.32.3). k/v at M1 are CPU-placed (0.047 ms — not an
ANE number).

**Norm / RoPE.** Winner flips by bucket. At M1/M8 the ANE program is CPU-placed
(faster than GPU but flagged). At T512/T1408 both place on the ANE and are
**3-4× slower than the GPU** (norm 0.24×, rope 0.34-0.40×) — prefill norms/rope
belong on the GPU.

**SDPA (GPU-only by design).** MiniCPM5 GQA causal: M1 0.174 ms, M8 0.494,
T512 0.965, T1408 2.783 (bf16). The fp16 tier is both faster and ~8× more
accurate (3.9e-4 vs 3.1e-3) than bf16 at every bucket on this MLX build.

**conv1d (optional cell, Qwen3.5 DeltaNet short-conv, depthwise K=4, T1408).**
Places on the ANE (2 ops) but the GPU is 1.5× faster (ANE 9.09 vs GPU 6.2 ms).

**int8 per-channel (MLP family only).** Compiled program bytes halve (24→12 MB
m5). Speed vs fp16-ANE: 1.5-1.6× at M1/M8, 1.01-1.06× gate/up at prefill,
1.25-1.29× down. Error 9.9e-3..1.1e-2 ≈ 4.3× the GPU-bf16 error and ~8.5× the
ANE-fp16 error at the same inputs.

**Resident memory.** `program_bytes` (deterministic) is the stable per-program
residency proxy: one m5 MLP op-program = 24 MB fp16 ⇒ a 42-layer op-level set
= 3.0 GiB, matching the L50 compiled-size bound (2.95 GiB). Per-program
`vm_stat` wired deltas in this session range −734…+2084 MiB — dominated by a
shared-host memory pressure event (free pages fell to ~15 MB at session end;
session swap used actually fell 2712→2639 MiB). Treat this session's
`wired_delta_mib`/`extrapolated_xN_gib` as unreliable and re-measure on a quiet
host before G2 arithmetic; `program_bytes × N` is the robust bound meanwhile.

**Handoff (T=1408, ANE output → GPU bf16 consumer).** m5: 3.08 ms median
(5.77 MB); q35: 1.84 ms (7.21 MB) — i.e. **~40% of the ANE down_proj op time**
(7.34/11.80 ms) per copy/join. Feed (GPU → ANE layout): 1.63/2.09 ms. Any
composition price must add these (lessons L16/L41/L43).

## Anchor consistency check (issue #211's required cross-check)

The issue's named receipts are not on this host (`runs/jev-int8-ane-probe`,
`runs/minicpm5-wf-probe-7`, `runs/jev-vision-wavefront`, `runs/jev-m4-vision-ane-probe`
absent); the checks below use this slice's measurements against the anchors'
*claims*, with the ANE lessons ledger (`.claude/skills/apple-ane/references/lessons.md`)
and locally present runs as the accessible record.

1. **Jev int8 MLP — "unit faster, semantics PASS".** Direction partially holds:
   our int8pc MLP cells are faster than fp16-ANE only at decode buckets
   (1.5-1.6×) and ≈1.0-1.3× at prefill — "unit faster" is bucket-dependent, not
   blanket. The "semantics PASS" half is invisible to this slice: local RMSE is
   ~1e-2 (4.3× GPU bf16), and per the probe-4/probe-7 lesson **local error ≠
   free-running semantics**. Recorded as: unit-price confirmed, semantics
   unverifiable here.
2. **MiniCPM5 int8 — "unit faster but semantics non-linguistic ⇒ 需 G5，不构成可用".**
   Our cells support the unit-level premise with the same caveat as #1; every
   `int8pc` cell therefore carries **需 G5，不构成可用** in its notes, as the
   issue requires. Error ratio (4.3× GPU bf16 at layer 20) sits inside L37's
   measured 2.9-6.9× band — the anchor's error story reproduces.
3. **Vision ANE — "local RMSE normal, free-running fails".** Standing caveat,
   not re-measured (no vision cell in the minimal slice beyond the optional
   conv1d). It is exactly why anchors #1/#2's PASS labels are treated as
   reported-not-verified: this atlas records no semantic capability.
4. **ANE attention ~14× slower (`runs/jev-m4-vision-ane-probe`, 007).** Not
   re-measured — no ANE SDPA arm was built, per the issue. Recorded as
   task-stated context for the GPU-only SDPA family.
5. **Known M4 numbers.** (a) L17's ANE 6-7.8 TF/s: our gate T1408 runs 10.4 TF/s
   Core-ML-internal / 5.5 TF/s wall at 2048→6144 — different (smaller) shapes,
   direction consistent (ANE above GPU's 3.4-3.65 TF/s). (b) L49's MiniCPM5
   fused-MLP unit ~1.9× GPU at PAD1024: our *op-level* m5 MLP sums to 1.33×
   (T512) / 1.46× (T1408) vs GPU bf16 — op-level prices sit below the fused
   program's, as expected. (c) L50's compiled-size bound 2.95 GiB for 42
   layers: our 3×24 MB × 42 = 3.0 GiB reproduces it. (d) L27's tiny-program
   CPU placement: reconfirmed on M4 for norm/rope at M1/M8 and k/v proj at M1.

No anchor contradicted; two anchors (#1 PASS label, #4) are recorded as
reported-but-not-locally-verified by design of this measurement-only slice.

## int8 MLP annotation (required by the issue)

Every `precision=int8pc` MLP cell: **本地误差 ≠ free-running 语义；需 G5，不构成可用**
until the owning target's gate and a real-input free-running review say
otherwise (probe-4 vs probe-7; L37; L23/L39 for how ANE error moves
near-threshold decisions).

## What this atlas cannot decide

1. **Semantics / free-running correctness** — local RMSE ≠ language-level
   behavior; the target's registered gate and real-input review decide
   (L23/L39). Anchor #3 is the standing counterexample to "RMSE looks fine".
2. **Hidden-fraction and composition effects** — unit prices change under
   column splits, fusion and per-layer synchronization (L13/L19/L21/L43/L50).
3. **Admission** — nothing here is an acceptance result.
4. **Cross-host/version transfer** — placement and timing move with chip, OS,
   coremltools and MLX (L26/L29/L31); this table is M4 + MLX 0.31.2 +
   coremltools 9.0 only.
5. **Resident-memory extrapolation** — `extrapolated_xN_gib` from this session
   is host-noise-dominated (see above); use `program_bytes × N` as the bound
   and re-measure wired deltas on a quiet host.

## Reproducibility and budget

- One locked session (both Metal locks held throughout, queued behind the
  active qwen35-dlite round — no preemption): smoke + 9 groups + handoff in
  ~2 min of device time; finalize (file IO) outside the locks. Total wall for
  the measurement session ≈ 1 h including queueing — well inside the ≤6 h
  device / ≤2 days budget. First pass of the same suite caught and fixed a
  vm_stat-parsing bug before any ANE cell was measured (smoke now hard-fails
  on cell failure and exercises every MIL builder).
- Runner committed: `atlas_probe.py`, `run_groups.sh`, `run_all.sh`;
  compiled packages/caches gitignored. All cells carry versions, host, seed
  and input declaration.
