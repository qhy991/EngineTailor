# Phase G: the pre-registered rule applied (manager, 2026-11-28T15:50Z)

**Outcome: C1 holds and C2 fails, so G STOPs.** int8-QK attention at K2 numerics is recorded as a **measured
falsification under the pre-registered rule**.

- Rule: `evidence/G-DECISION-RULE-20261128.md`, committed `25500b5c` before the dispatch.
- The rule is applied exactly as written. Nothing in it was changed after the data were seen.

## Inputs

**Source.** Task `oracle-gate-discriminators-a`.
- The host finalized it as *inconclusive*: the worker ended without writing its RESULT or restoring its tree.
- Part A (M2) had completed. Its raw outputs are copied to `evidence/oracle-gate-discriminators-a/results/`.

**Manager verification**, done without the worker's prose:
- **Validity checks the rule requires** (`results/rule-table.txt`, `results/zero-floor.json`). All pass:
  - zero floor: stock reproduces `out-k` byte for byte at k ∈ {0, 6, 13, 19}, both modalities;
  - n1 reproduces G2a (video 0.0808788, audio 0.133663);
  - q1 reproduces G2a;
  - d(stock, R_attn) reproduces G2a at every step.
- **Re-derivation from `results/m2.json`** (`controls.<id>.per_step.<k>.<v|a>.R_attn.excess`, max over the 4 steps).
  It is identical to the worker's `rule-table.txt`.
- **Implementation check** (`patches/instrument-discriminators-a.patch`):
  - **k2f:** Q unsmoothed and K smoothed (per-head, per-channel token mean); per-(head, 64-token) amax/127; round,
    clamp ±127; dequantize to FP32; then `h3_gpu_sdpa_f32`. This is route-matched to R_attn.
  - **k1 (p6):** the substrate's `attn_nax_bf16`, compiled into the engine's `h3_shaders.metal` and dispatched at
    the DiT SDPA call site.
  - **Op-level BF16-class check of that exact compiled kernel** (`results/m4-engine-k1.json`): at all 9 stock dump
    points, its rel-L2 vs FP32 is within 1e-5 of MPSGraph's (criterion ±1e-4), and the layout pin is byte-exact.
  - **r0 and hm** are byte-identical to stock, so they contribute 0.

| modality | P = max(p6, r0, hm, 1e-3) | N = n1 | K = k2f | N / P | C1: N ≥ 3P | √(P·N) | K / √(P·N) | C2 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| video | 0.0209097 (p6) | 0.0808788 | 0.0321458 | 3.87 | **true** | 0.0411236 | 0.78 | **true** |
| audio | 0.00130002 (p6) | 0.133663 | 0.0351646 | 102.8 | **true** | 0.0131820 | **2.67** | **false** |

**Robustness.** On audio the "continue" branch needs P_a ∈ [K²/N, N/3] = [0.0093, 0.0446]. The measured P_a is
0.0013.
- With a positive that small, C2 fails.
- A positive large enough to pass C2 (≥ 0.0093) is plausible: the gain-control floor reaches about 0.046 on audio.
  But a positive at that floor would fail C1 (0.1337 < 3 × 0.0458).
- So no attention-side positive in the plausible range yields "continue". The STOP does not hinge on p6's exact
  value.

## Consequences

**Phase G** → STOP. `oracle-gate-calibration` → tested_stop.

**O phase** (OBJECTIVE STOP rule): byte-identical candidates only, then an early close.

| direction | disposition | reason |
|---|---|---|
| `int8-attention` | tested_stop (MEASURED_STOP) | the candidate numerics land on the harmful side on audio under the registered gate |
| `bf16-flash-attention` | skip_contract_forbidden | non-byte-identical, so no admission route; no faster kernel exists anyway (MPSGraph 103 TF/s; best known BF16 flash 94) |
| `small-levers-bundle` (video VAE decode BF16 route) | held for an owner scope ruling | non-byte-identical; see below |

**Exact headroom left** (census, `evidence/m4-kernel-census-a/`):
- glue is 0.98% of the m4 step and already fused;
- idle is 0.002%;
- int8 GEMMs run at 91.7% of peak and cannot be re-tiled exactly;
- MPSGraph SDPA cannot be changed exactly;
- fixed costs are < 1% of p362.

No exact lever clears noise.m4 (1%).

## Reported, not in the rule (facts the owner may use; they do not change the outcome)

1. **The audio k = 0 statistic has a perturbation floor.**
   - g0, a gain of ×1.0001 on one block's int8 o-proj scales (a 0.01% weight change), has an audio excess of
     **0.0458** at k = 0. That is above k2f's 0.0352.
   - p6's audio excess at k = 0 is −0.0057.
   - k2f's audio maximum comes from k = 0 (per step: 0.0352, −0.0226, 0.0098, 0.0121).
   - So the candidate's failing audio number is the same size as a response that a numerically negligible GEMM-side
     perturbation also produces. The review predicted this ("a draw, not a dose", REVIEW §b).
2. **Post-hoc, not applied:** over the late steps k ∈ {13, 19} only, the numbers would have read:
   - P_a 1.3e-3, N_a 0.134, K_a 0.0121, bar 0.0132: C2 passes, narrowly;
   - video: P floored at 1e-3, N 0.054, K 0.0019: passes.

   Choosing that statistic now, on this deterministic data, would be optional stopping. It could be legitimate
   only as an **owner recalibration**, pre-registered and confirmed out of sample on another cell (s2 or p362),
   following skill `enginetailor-acceptance` §3.
3. **q1 vs k2f.** The power-of-two proxy q1 over-states the audio excess by about 3.3× (0.116 vs 0.035). The real
   K2 numerics are much closer to faithful than G2a's proxy suggested.
4. **Not measured:**
   - the M4 per-segment split (the harness reported zeros);
   - part B's QDQ emulations through K0;
   - M1 and D6 PNGs for n1 and k2f;
   - the R_gemm column for the attention modes.
