# Video VAE decode: pre-registered ceiling rule (manager, 2026-11-28T16:55Z)

Committed **before** `vae-decode-ceiling-a` is dispatched. Nothing here changes after its results are seen.

**Owner ruling (2026-11-28, verbatim excerpts).**
- The post-DiT video VAE decode route is in scope.
- The first step is "a CEILING AND ATTRIBUTION measurement in the shape of m4-kernel-census-a, no kernel written".
- "If the ceiling is under about 2% of m4, close without building a gate and without a candidate task … If it is
  clearly above that, say so and we discuss the gate."

## Facts already on disk (inputs, not the decision)

**Decoder profile lines.** These are `h3 profile: video VAE decoder total`. wall = D, GPU wait = G, host = H = D − G.

| shape | run | D (s) | G (s) | H (s) | submissions | linear calls | attention calls |
|---|---|---:|---:|---:|---:|---:|---:|
| s2 896×512×22 | G1 `census-stock` (local) | 7.803 | 3.820 | 3.983 | 8 | 1160 | 288 |
| s2 896×512×22 | stage-1 judge trial 14 (`video-vae-decode-a` RESULT §1b) | 5.151 | 3.859 | **1.292** | — | — | — |
| m4 1344×768×107 | `m4-kernel-census-a` `census-m4-off-r1` | 58.208 | 53.240 | 4.968 | 90 | 13050 | 3240 |
| p362 1344×768×362 | stage-1 p362 pricing `run1` | 190.648 | 186.545 | 4.103 | 315 | 45675 | 11340 |

**Process walls.**
- W_m4 = 549.17 s: the lane tip, `census-m4-off-r1`.
- W_p362 = 4711.57 s: stock pricing. The tip is about 16 s shorter, so using stock is conservative.

**m4 census VAE window (CPU re-analysis of `census-m4-r1/r2`).**
- GPU window: 54.10 s.
- Direct dispatches: 2.303 s (glue: QK-norm/RoPE 1.08, SwiGLU 0.77, scale-add 0.26, RMSNorm 0.19).
- MPSGraph spans (linear + SDPA): 51.80 s.
- Idle: ≈ 0.
- The linear and SDPA spans cannot be separated, because adjacent MPSGraph calls have no sampled encoder between
  them.

**Structure** (`vendor/h3c/h3_video_vae.c:423-452`).
- Per pass, 36 layers × {QKV 2048→6144, out 2048→2048, FF1 2048→16384, FF2 8192→2048}, plus 1 output linear.
- Each layer also has one FP32 SDPA with 32 heads × dim 64.
- Every op is FP32 through `h3_gpu_linear_f32` → `h3_gpu_linear_mps(…, MPSDataTypeFloat32)` and `h3_gpu_sdpa_f32`.
- Tiles are 5×3 at 320 px and chunks are 7 latent frames.
- The checkpoint weights are F32.

**Manager forecast** (prospective, for the review; not the decision): C_meas(m4) ≈ 4–7%, i.e. above the bar.
- Rows per pass ≈ 2.8k, so the FP32 math is ≈ 1.4 PFLOP at m4, running at an average ≈ 27 TF/s over G.
- BF16 MPSGraph GEMM was measured at ≈ 81 TF/s at M = 4358 (G1 oracle census, out-proj + QKV spans).
- The owner expected a negative or marginal ceiling, from stage 1's 896×512 split (loop 4.379 of 7.756 s). At the
  production shapes the decoder is 91% (m4) and 98% (p362) GPU wait, so that split does not transfer. The
  measurement decides.

## Measurement (task `vae-decode-ceiling-a`)

**Op probe.**
- Under the shared Metal lock, build **the incumbent graphs exactly**:
  - FP32 `h3_gpu_linear_mps` (matmul + bias) at each of the 5 linear shapes, at the **exact per-pass rows**;
  - FP32 `h3_gpu_sdpa` at the exact (rows, 32, 64) shape and layout.
- Then build the **same graphs in BF16** (MPSDataTypeBFloat16 tensors and weights).
- Each point: 2 warm-ups, then median of ≥ 5 per-call device times.
- **FP32 reference peak:** an FP32 MPSGraph matmul at 8192³.
- Rows per pass: read the code and plan, and report every distinct rows value and its pass count at m4 and p362.

## The rule

**Per-op FP32 time** t32_op and **BF16 time** t16_op, at the exact shapes. n_op(shape) is the call count per shape
and rows value: from the profile line, split by the code's per-layer order and pass count.

**Validity V (closure).** Ĝ_m4 = Σ_op n_op(m4) · t32_op + 2.303 s must lie within **±10% of G_m4 = 53.240 s**.
- If V fails, the rule is **void**. The task reports why, at most one re-measurement follows, and no go/no-go is
  applied on a void rule.

**Savings and ceilings, per shape:**
- S_meas = Σ_op n_op · max(0, t32_op − t16_op): the BF16 MPSGraph route at measured rates.
- S_peak = Σ_op n_op · max(0, t32_op − FLOP_op / 125 TF): the BF16 hardware peak, an upper bound.
- **C_meas = S_meas / W** and **C_peak = S_peak / W**, for m4 and p362.

Casts, weight conversion and the glue are not credited, so C_meas is an optimistic bound for an MPSGraph BF16 route.

**Go/no-go** (owner's bar), on **C_meas(m4)**:
- **C_meas(m4) < 2.0% → close.** `small-levers-bundle` → tested_stop (CEILING_BELOW_BAR), then `stop-early` with
  `CLOSURE-REPORT.md` as drafted plus the stage-1 VAE evidence.
- **C_meas(m4) ≥ 2.0% → report to the owner and discuss the gate.** Report C_meas and C_peak at m4 and p362, the host
  share, and FP32 achieved vs peak. Nothing is dispatched until the owner rules.

**Reported alongside, not in the rule:**
- **Host share** H/W at m4 (4.968 s = 0.90%) and p362 (4.103 s = 0.087%). Host work cannot be accelerated by a BF16
  route.
- **Trigger 2**, explicitly: the per-896×512-cell host share is 3.98 s locally against 1.29 s on the judge host, and
  the trigger is "above 2.5 s per 896×512 cell" on the judge host.
- Achieved FP32 TF/s per op against the FP32 reference peak.
- The BF16 MPSGraph op-level error against FP32 at each shape. This is a diagnostic for a later gate, not a gate.
