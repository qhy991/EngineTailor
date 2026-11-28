# Review: oracle-gate-calibration-a (G2a), fresh opus review, 2026-11-28

Independent, read-only review. **Sources:**
- this evidence directory: `worker-RESULT.md`, `results/*`, `patches/g2a-instrument.patch`, `scripts/*`;
- the TASK, OBJECTIVE §G and PLAN;
- the G1, substrate, census and stage-1 Layer T RESULTs;
- the vendored `h3_dit.c` and `h3_gpu.m`.

I recomputed every M2 and M4 number below from `results/m2.json`, `results/m2-rows.json` and
`results/m4-harness.json`, using scratch scripts outside the repo that are not committed. I did not read the worktree
root `RESULT.md` under `~/Research`; it is outside this review's bounds. Statements marked *inference* are my reasoning,
not a measurement. Statements marked *unverified* could not be checked from these files.

## Verdict

**What holds.** The instrument is sound where I could check it, and every per-control number in the worker's tables
reproduces from the raw JSON. The framing does not hold.

**M4.** The "521×" counts the candidate's own kernel K2 as the "best negative". On the registered controls (K1 against
N1/N2), M4 separates by ≥ 1000×. Every M4 bar that keeps a 3× margin from N1 rejects K2 at all 9 points. M4 detects
precision class: it can admit only BF16-class attention, and no BF16-class kernel faster than K0 exists.

**M2.** M2 fails on the registered set (0.02–0.80×). On the int8/bit-width set {n1, n2, n3}, the 4-step-max excess
separates on **audio** on both references (7.55× R_attn, 10.19× R_gemm) and fails on video (2.56× and 2.76×). Every
"worst positive" is GEMM-side. No non-exact attention-side positive was measured at M2.

**The candidate.** Wherever M2 separates, the candidate probe q1 falls on the negative side on audio (2.4–3.9× above a
geometric-mean bar) and on the positive side on video. q1 uses pessimistic power-of-two scales, and the real K2 numerics
were never measured at M2.

**Recommendation: (iii).** The early-close trigger as written ("no metric separates") is not met. G2b
(≈ 8–10 GPU h for the M2 route, my estimate) would calibrate a gate that admits no existing lever.
1. The owner rules on the gain controls.
2. One bounded m4 task (≈ 1–1.5 GPU h) measures the registered attention-side positive (p6) and the real K2 numerics,
   under a rule fixed in advance.
3. G2b runs only if both pass. Otherwise G STOPs, recorded as a measured falsification of int8-QK attention on audio.

If the owner keeps the gain controls as negatives, the answer is (i), now.

---

## The owner's question

> *If the int8/bit-width negatives alone are a defensible controlled set, state whether the 3x bar is met on them, on
> which reference and modality, and what that does to the phase-G decision.*

### 1. Are n1/n2/n3 a defensible controlled set?

**Yes, as negatives, with one caveat on n1.** As a positive→negative calibration, the set is incomplete on the positive
side.

**For the set** (all verified in `m2.json` and `m4-harness.json`):
- **Graded and monotone in bit-width.** n1 < n2 < n3 on excess max, raw d(c, stock) and every single step, on both
  references and both modalities.
- **Same order at op level, on the real kernels.** N1 m4 7.6e-3–1.7e-2 < N2-6 2.0e-2–3.8e-2 < N2-4 9.8e-2–1.8e-1.
- **Same site and class as the candidate:** QK quantization at the DiT SDPA call.
- **The emulation is exact by construction.** I read the patch: the integers, and the m·2^e values, are exact in BF16.
- **Registered by the OBJECTIVE.**
- **Unlike the gain controls,** the response follows the dose.

**The caveat.** n1's *harm* is asserted by the OBJECTIVE but never measured: there is no M1 run and no D6 frames for
n1. The TASK itself calls its class "under test". n2 and n3 are unambiguous: N2-4 has min-cos −0.09 and N2-6 has
min-cos 0.87 at s0-b2.

**Two smaller gaps:**
- *unverified:* no identity control exists for the QDQ route, which is a host round trip into a row-major SDPA.
- *not measured:* emulation-vs-kernel agreement at M4.

### 2. Is 3× met on them, and where?

Registered positives p1–p5 and z0, from `m2.json`:

| reference | modality | statistic | worst positive | n1 | ratio | 3×? |
|---|---|---|---|---|---|---|
| R_attn | **audio** | excess, max over 4 steps | p4 1.771e-2 | 1.337e-1 | **7.55×** | **yes** |
| R_gemm | **audio** | excess, max over 4 steps | p2 1.259e-2 | 1.283e-1 | **10.19×** | **yes** |
| R_attn | video | excess, max over 4 steps | p1 3.154e-2 | 8.088e-2 | 2.56× | no |
| R_gemm | video | excess, max over 4 steps | p2 2.392e-2 | 6.609e-2 | 2.76× | no |
| R_attn | video | excess, median (true) | p4 6.576e-3 | 4.098e-2 | 6.23× | yes (aggregate only) |
| R_attn | audio | excess, median (true) | p2 7.678e-3 | 5.985e-2 | 7.80× | yes |
| stock | v / a | raw d(c, stock), max | p1 6.742e-2 / p4 6.166e-2 | 1.277e-1 / 1.654e-1 | 1.89× / 2.68× | no |

On {n2, n3} alone, the 4-step-max excess separates on both modalities:

| reference | video | audio |
|---|---|---|
| R_attn | 4.25× | 30.8× |
| R_gemm | 6.00× | 42.9× |

### 3. What this does to phase G

**(a) The literal pass condition is met on m4, so the STOP trigger as written is not.** On this set, "at least one
metric separates ≥ 3×" holds for M2-audio on both references. Using it requires the owner to withdraw n4, n5, n7 and n8
from the negatives; reclassification is an owner action. Independently of any reclassification, M4 also meets the
condition on registered controls (§c). Applying early close now would be an owner judgment on expected value, not the
rule firing.

**(b) The separating metric rejects the candidate's numerics.**

| bar | q1 | q2 |
|---|---|---|
| R_attn, audio, max4: geometric mean 4.87e-2 | 1.163e-1 (**2.39× over**; 0.85 of the way from worst positive to n1) | 1.234e-1 (over) |
| R_gemm, audio, max4: bar 4.02e-2 | 1.117e-1 (2.78× over) | over |
| R_attn, audio, median | 3.45× over | over |
| n2-anchored audio bar, 9.83e-2 (if the owner rules n1 unproven) | 1.183× over | 1.255× over |

On video, q1 passes every bar. So a G2b calibrated on this set should be expected to ratify a gate that rejects int8
attention as emulated here.

**(c) The positive side is the weak link.** All the worst positives are GEMM-side precision *upgrades*. The OBJECTIVE's
registered attention-side positive ("a BF16 flash attention", p6) was never measured at M2.

The only same-precision non-exact perturbations that were measured are the gain controls. They reach an audio excess of
7.54e-2 (n7, k = 0), which is 0.56× n1. If a faithful attention kernel behaves like them (§b argues it plausibly does),
the 4-step-max audio separation falls to about 1.8× on R_attn.

**(d) Net.** The int8/bit-width set is defensible enough to *use*, and on it 3× is met on audio. That does not yet
license G2b, because:
- q1 is on the wrong side on audio, and the real K2 numerics are unmeasured;
- the registered attention-side positive is unmeasured.

Both gaps are cheap to close on m4, which leads to recommendation (iii) in §f.

---

## a. M2 re-derived from the raw JSON

**The numbers reproduce.** Every per-control value in the RESULT's §6 table matches `m2.json` to the printed digits. The
route identities also hold: p4 ≡ R_gemm, and p5 ≡ n0 ≡ z0 at all four steps.

One labelling issue: the "Vmed" column is the **upper median**, the 3rd of 4 sorted steps. The true medians differ, for
example R_gemm 6.576e-3 against the printed 9.932e-3, and n1 4.098e-2 against 5.406e-2. The table below reports both.

### Control classes

| id | change | side | registered class |
|---|---|---|---|
| R_attn | FP32 SDPA at the DiT call | attention | reference |
| n1 / n2 / n3 | QK QDQ: per-tensor int8 / per-block 6-bit / per-block 4-bit | attention | negative |
| q1 / q2 | QK QDQ: per-(head, 64) int8, power-of-two scale, with / without K smoothing | attention | probe |
| p6 | K1 BF16 flash | attention | positive, **not measured** |
| p1 / p2 / p3 | BF16 QKV / attention-output / MLP GEMM | GEMM | positive |
| p4 (≡ R_gemm) | `H3_NAX=0`, identical to oracle set O | GEMM | positive, identical to the R_gemm reference |
| p5 | unfused QKV+RoPE | GEMM / pointwise | positive, byte-identical |
| n4, n5, n7, n8 (+ n7x, n7y) | ×g on the int8 o-proj's f32 `out_scales` (patch, `perturb_attention_output`) | GEMM (o-proj), weight-side | negative |
| n9 | `--layers 46` | structural | negative |

### Separation ratios

Ratio = best negative / worst positive. Positives are {z0, p1–p5}. Sets: "reg" = n1–n5, n7–n9; "red" = n1, n2, n3,
n9; "int8" = n1, n2, n3.

| ref | mod | statistic | reg | red | int8 |
|---|---|---|---|---|---|
| R_attn | v | excess max4 | 0.02× (p1 3.154e-2 / n8 4.91e-4) | 2.56× | 2.56× |
| R_attn | a | excess max4 | 0.69× (p4 1.771e-2 / n5 1.227e-2) | 7.55× | 7.55× |
| R_gemm | v | excess max4 | 0.22× (p2 2.392e-2 / n5 5.15e-3) | 2.76× | 2.76× |
| R_gemm | a | excess max4 | 0.80× (p2 1.259e-2 / n5 1.003e-2) | 10.19× | 10.19× |
| R_attn | v | excess, true median / upper median | < 0 / < 0 | 5.53× / 5.12× | 6.23× / 5.44× |
| R_attn | a | excess, true median / upper median | 0.08× / 0.16× | 7.80× / 8.01× | 7.80× / 8.01× |
| R_gemm | v | excess, true median | degenerate¹ | degenerate | degenerate |
| R_gemm | v | excess, upper median | 0.74× | 264× | 269× (worst positive p2 = 1.9e-4) |
| R_gemm | a | excess, either median | fail (negatives < 0) | degenerate¹ | degenerate |
| — | v / a | raw d(c, stock), max4 (reference-independent) | 0.48× / 0.67× | 1.89× / 2.68× | 1.89× / 2.68× |
| R_attn | v / a | raw d(c, R), max4 | 0.60× / 0.84× | 1.62× / 2.06× | same |
| R_gemm | v / a | raw d(c, R), max4 | 0.74× / 0.97× | 1.50× / 2.24× | same |
| — | v / a | chunk-worst² vs stock | 0.59× / 0.46× | 1.80× / 1.46× | same |
| R_attn | v / a | chunk-worst² vs R | 0.54× / 0.70× | 1.45× / 1.22× | same |

¹ The worst positive is ≤ 0, because GEMM-side positives move toward R_gemm. A 3× ratio against 0 is undefined. It is
not a usable separation: on R_gemm video true median the registered set "separates" with a margin of 9.2e-5 (n4).

² The worker's "per-row" chunks are 96-element chunks of the *unpatchified* video latent. `VIDEO_CHANNELS = 24` in
`h3_dit.c`, and the dump holds 3,046,416 floats, which is not a multiple of 96. So these are not token rows. This changes
nothing, because every chunk-worst ratio fails.

**Post-hoc observation.** This is not a gate proposal. At k ∈ {13, 19} the int8 set separates by 16.8× (video) and 19.3×
(audio) on R_attn, because every positive and every gain control falls to an excess ≤ 3.4e-3. The registered set still
fails there: the gain controls' late-step excess is ≈ 0 or negative, for example n7 −8.6e-5.

**Is the "worst positive" against R_attn GEMM-side? Yes.** It is p1 (BF16 QKV) for video and p4 (all GEMMs BF16) for
audio. The registered set's best negatives on R_attn (n8, n5) are GEMM-side as well.

The TASK table permits R_attn as a *secondary* reference for p1–p3. As the calibration of an **attention-side** gate,
the pairing is not valid, for three reasons:
1. TASK §1 defines R_attn as "the reference for attention-side controls". A GEMM-side control differs from R_attn in
   two places, so its excess is not an attention-precision quantity.
2. Precision upgrades get a suppressed excess. The PLAN's own premise is that a faithful precision change moves toward a
   higher-precision reference. A same-precision attention kernel such as K1 (the O2 lever, and the registered
   positive) has no such component.
3. The measured same-precision perturbations (the gain controls) do reach far above p1–p4 on audio: 7.54e-2 against
   1.77e-2.

**Was a non-exact attention-side positive measured at M2? No.**
- p6 was not built: the `k1` mode is unimplemented, and neither was the TASK §2.2 MPSGraph fallback.
- p5 is exact and is not attention-side.
- R_attn is the reference, and it is a precision *upgrade*. Its excess against R_gemm is +9.2e-3 video and +1.8e-3
  audio.
- The PLAN's design sketch also listed `H3_DISABLE_HEAD_MAJOR_SDPA` (it exists at `h3_gpu.m:3900`) as a cheap faithful
  attention-route positive. It was not in the TASK table and was not run.

So on the correctly paired set (attention-side positives against R_attn), the M2 calibration is **unmeasured**, not
failed.

## b. Excluding the single-block gain controls: mechanism or post-hoc selection?

**Verdict: mechanism-supported, but post-hoc with respect to the registered list, and therefore an owner decision.**

### Evidence for a mechanism

**n0 identity is byte-identical to stock.** This rules out the instrument as the source. It does not separate "harm"
from "floor".

**The response is non-monotone, and sits on a gain-independent floor.** At k = 0:

| gain | 1.00 | 1.01 | 1.02 | 1.05 | 1.10 | 1.20 |
|---|---|---|---|---|---|---|
| video d(·, stock) | 0 | 4.32e-2 | 4.10e-2 | 3.21e-2 | 4.44e-2 | 6.51e-2 |
| audio d(·, stock) | 0 | 1.211e-1 | 2.79e-2 | 4.42e-2 | 4.73e-2 | 4.00e-2 |

The same band is hit by:
- FP32 SDPA (R_attn), whose op-level change is ≈ 1.7e-3 per call: 4.76e-2 video at k = 0;
- the BF16 GEMM positives: 5.8–6.7e-2 video at k = 0.

A control whose response does not follow its dose is not a controlled harm. That property fails here, and it
replicates. Stage 1 measured 6.25e-2 / 7.43e-2 / 1.43e-1 at 2% / 10% / 100% on s2.

**The int8 re-quantization hypothesis is plausible but unconfirmed.** In the stock path the attention output and the
MLP input are re-quantized per row with runtime scales (`h3_dit.c` around line 2109;
`h3_quantize_bf16_int8_head_major_to_rows_cached`, `h3_gate_adaln_quantize_int8`). That fits a floor which any non-exact
change triggers. However, the M1 runs do not "corroborate" it specifically: any chaotic amplification would look the
same. The cheap discriminating probe (`25:1.0001`) was not run.

**M1.** The 1% gain gives 23.7 dB; the 5% gain gives 30.8 dB; the faithful oracle gives 28.4 dB (G1, all 107 frames).
- **Correction.** The "0.295" that the RESULT, and the brief, pair with 28.4 dB is G1's audio **velocity** median
  rel-L2. It is not a PCM distance, and G1 reports no PCM distance between stock and the oracle.
- *Inference.* From n7's PCM distances to stock (1.14) and to the oracle (0.49), the triangle inequality gives
  d_PCM(stock, oracle) ≳ 0.65, assuming comparable norms. The claimed gap to "0.295" is therefore overstated.

### Against a clean exclusion

- **Stage 1 documented the saturation before stage 2 was opened.** Stage 1's RESULT §6 shows the saturation, and its
  reopen clause (c) explicitly offered the owner "a 2%-gain change is not a harm". The OBJECTIVE then registered 1/2/5%
  gains as negatives anyway.
- **The PLAN predicted these controls would work under excess.** It forecast an excess of ≈ +0.02 for a 2% gain. The
  measured n5 excess is 4.3e-3 (R_attn) and 5.1e-3 (R_gemm) on video.

Dropping the gain controls after seeing them fail is therefore selection after the fact, even though it is well
motivated. It goes to the owner as a reclassification proposal, with this evidence.

### What M1 implies about per-sample distances

**No free-running per-sample frame or PCM distance can serve as a harm metric for a DiT-side change on this model.** A
metric that ranks "5% gain (30.8 dB) < faithful precision upgrade (28.4 dB) < 1% gain (23.7 dB)" measures how far one
realization drifted, not harm. PCM rel-L2 values of 0.5–1.1 mean decorrelated waveforms. Stage 1's Layer N reached the
same conclusion at 22 frames.

The exception is a **post-DiT** change on identical latents, such as the VAE-decode BF16 route. There is no feedback
loop there, so per-sample distance is meaningful. G2a did not calibrate that lever at all.

### What the anomaly implies about M2's sensitivity

At k = 0, M2 has a perturbation floor. Inside it, excess against a reference is a draw, not a dose:
- the registered gain controls' audio excess at k = 0 spans −3.1e-3 to 7.54e-2;
- n1's own k = 0 audio excess is only 2.87e-2.

So M2's 4-step max, which k = 0 dominates on video, cannot resolve perturbations below roughly a 10–20% single-block
gain. At k = 13 and k = 19 the floor collapses: positives and gain controls sit at ≤ 3.4e-3, while n1 sits at 2.4e-2 to
1.34e-1.

### Would a faithful attention kernel land on the same floor?

**On raw d(c, stock) at k = 0: almost certainly.** R_attn already does, with an op-level change at least the size of
K1's. *Inference:* K0 and K1 both sit 1.68e-3 from FP32; their mutual difference was not measured.

**On excess:** I expect K1 to behave like a gain control, not like p1–p4. Its m4 is ≈ −5e-6, so its displacement has no
component toward R_attn. That predicts:
- on the 4-step max: up to ~2.6e-2 on video and up to ~7.5e-2 on audio, which is ≈ 1.8× below n1 on audio;
- at late steps: ≈ 0.

*Inference.* p6 is the measurement that decides M2, and it is cheap.

## c. M4 (op level)

All values from `m4-harness.json`, 9 points, N = 34900. m4 = kernel error − K0 error, both against FP32.

| kernel | registered role | m4 range | speed vs K0 |
|---|---|---|---|
| K0 (MPSGraph BF16) | baseline | 0 (own error 1.675e-3 – 1.687e-3) | 1 |
| K1 (BF16 flash) | positive (p6) | −7.15e-6 … −2.07e-6 | 0.298–0.299× |
| **K2 (int8 QK, per-block, K-smoothed)** | **probe, the candidate** | **3.73e-3 … 8.23e-3** | 0.159–0.160× |
| N1 (per-tensor int8) | negative | 7.65e-3 … 1.74e-2 | 0.184–0.185× |
| N2-6 | negative | 1.95e-2 … 3.82e-2 | 0.159–0.160× |
| N2-4 | negative | 9.83e-2 … 1.83e-1 | 0.159× |

The FP32 reference agrees with CPU double to 6.2e-6 – 1.9e-5 per row (`ref32_rel_l2_vs_cpu_rows`).

### Separation re-derived with registered controls only

- **K1 against N1:** 7.647e-3 / 7.153e-6 = **1069×** on |m4|. With signed m4 the worst positive is K0 (0), and the
  ratio is unbounded.
- **The denominator is unresolved.** |K1 m4| is below the reference's own per-row resolution, so the defensible
  statement is "≥ ~400× (N1 over reference noise); K1 indistinguishable from K0".
- **The worker's 521× is K2 / |K1|.** It is a positive-versus-candidate ratio.

### Where K2 sits

- **Against N1.** Per point, K2 is 0.44–0.57× N1 (A3 = 1.75–2.27).
- **On a log scale.** K2 sits ≈ 0.9 of the way from K1 to N1; at s19-b2 the value is 0.91.
- **Against candidate bars:**
  - the geometric-mean bar 2.34e-4: K2 is 16–35× over it at every point;
  - N1/3 = 2.55e-3: K2's minimum, 3.73e-3, is over it;
  - a bar at N1's own minimum (7.647e-3): K2 still exceeds it at s0-b47 (8.23e-3) and s19-b47 (7.67e-3);
  - only a per-point bar between K2 and N1 admits K2, with < 2.3× margin.

### Precision class or harm?

Precision class only. M4 shows that K1 is BF16-class and that every int8-QK kernel is a different class. Harm is a
downstream property, and M4 says nothing about it.

There is a further limit. The M2 failure of the int8 probes is **audio**-specific, while M4 is pooled over the whole
packed sequence: text, video and audio segments share one attention (`h3_dit.c:316-379`). So pooled M4 may hide
audio-token error. *Inference.* A per-segment M4 split is cheap in the harness.

### What an M4 threshold implies for the int8-QK candidate

Any M4 threshold placed between the positives and the negatives is a "BF16-class only" rule, and it rejects K2 by
construction. M4 cannot be the admission route for O1.

### Is there a faster kernel an M4-only gate would admit?

**None.**
- K1 runs at 0.30× K0, and its parallel-softmax variant at 0.36× (substrate §3a).
- MLX NAX flash reaches 94.1 TF/s = 0.91× K0 at N = 34900, and 0.88× at 111350.
- K0 is already at 80.8% of the 125 TF BF16 peak (census).

So even a kernel at 100% of peak is capped at ≈ 19% of attention time: ≈ 12% of an m4 run and ≈ 16% of a p362 run. That
is my arithmetic from the census shares of 61.8% and 84.3%, and no kernel near that cap exists.

### D5

K0's own error (1.68e-3) is 0.20–0.45× K2's m4: the same order of magnitude. "Comfortably below" holds for N1 and N2,
not for the candidate.

The D5 effect is visible at M2: on R_gemm, FP32 SDPA has an excess of +9.2e-3 on video at k = 0. It is small (0.38× of
the worst GEMM positive). This is the reason R_attn, not R_gemm, should be the attention reference.

## d. Where the candidate's numerics fall, per modality

q1 at M2 (power-of-two proxy) and K2 at M4. The geometric-mean bar is √(worst positive × n1).

| statistic | worst positive | n1 | ratio | bar | q1 | q2 |
|---|---|---|---|---|---|---|
| **video**, R_attn, max4 | 3.154e-2 | 8.088e-2 | 2.56× (no) | 5.05e-2 | 2.971e-2, **pass** (0.59×; inside the positive band, −0.04) | pass |
| video, R_gemm, max4 | 2.392e-2 | 6.609e-2 | 2.76× (no) | 3.98e-2 | 2.829e-2 pass | pass |
| video, R_attn, true median | 6.576e-3 | 4.098e-2 | 6.23× | 1.64e-2 | 1.218e-2 pass | pass |
| video, R_attn, late k ∈ {13, 19}* | 3.22e-3 | 5.41e-2 | 16.8× | 1.32e-2 | 8.62e-3 pass | 1.28e-2 pass (0.97×) |
| **audio**, R_attn, max4 | 1.771e-2 | 1.337e-1 | 7.55× | 4.87e-2 | 1.163e-1, **FAIL 2.39×** (0.85 of the interval) | FAIL |
| audio, R_gemm, max4 | 1.259e-2 | 1.283e-1 | 10.19× | 4.02e-2 | 1.117e-1 FAIL 2.78× | FAIL |
| audio, R_attn, true median | 7.678e-3 | 5.985e-2 | 7.80× | 2.14e-2 | 7.403e-2 FAIL 3.45× | FAIL |
| audio, R_attn, late* | 6.93e-3 | 1.337e-1 | 19.3× | 3.04e-2 | 1.163e-1 FAIL 3.82× | FAIL |
| audio, n2-anchored, R_attn, max4 | 1.771e-2 | (n2) 5.459e-1 | 30.8× | 9.83e-2 | FAIL 1.18× | FAIL 1.26× |
| **M4** (K2) | 7.2e-6 (K1) | 7.65e-3 (N1) | ≥ 1069× | 2.34e-4 | K2 3.7e-3 – 8.2e-3, **FAIL at all 9 points** | — |

\* Post-hoc statistic.

**Context for the table:**
- **q1 is raw-worse than n1 on audio.** q1's raw audio d(c, stock) is 1.677e-1, which is ≥ n1's 1.654e-1.
- **The 8-bit variants converge on audio at k = 19.** q1, q2 and n1 sit within 15% of each other (1.16e-1, 1.23e-1,
  1.34e-1), although N1 has ≈ 2× K2's op error.
- **q1's scales are pessimistic.** Its power-of-two scales average ≈ 1.44× the amax/127 step (my estimate). So q1
  overstates K2's QK error. By how much at M2 is unknown, and the convergence above suggests it may not be much.

## e. Errors in the worker's text

1. **M4 "best negative K2".** The direction_reason says "the nearest negative, K2". K2 is the candidate probe's kernel
   (TASK §3: q1 is a probe; the OBJECTIVE's negatives are per-tensor int8 and 4/6-bit QK).
   - Counting it as a negative, and calling M4 a "WIN" that is "usable", silently classifies the candidate as harmful,
     which contradicts "never reclassify".
   - The registered M4 separation is K1 against N1 (≥ 1069×).
2. **The 521× magnitude is not resolved.** Its denominator (≤ 7.2e-6) is below the FP32 reference's per-row resolution
   (≤ 1.9e-5).
3. **The headline M1 sentence puts n8 on the wrong side of the scale.** The direction_reason and summary say the gain
   controls' "frame-level effect, 23.7–30.8 dB PSNR, exceeds the whole BF16-vs-int8 GEMM swap at 28.4 dB". For n8,
   30.8 dB is *closer* to stock than the oracle is. Only n7 exceeds the swap. §5 gets this right; the headline does
   not.
4. **"0.295" is not a PCM number.** "Entire int8→BF16 GEMM swap is 28.4 dB / 0.295" pairs a frame PSNR with G1's audio
   *velocity* median. No stock-vs-oracle PCM distance exists. The PCM comparison is unsupported (see §b for a lower
   bound of ≈ 0.65).
5. **"0.02×–0.99× … every reference, modality and statistic".**
   - 0.99× and 0.98× occur only in the **superseded** qsmooth file (`separation-m2-superseded-qsmooth.txt`). The current
     file's maximum is 0.80× on excess, and my raw d(c, R) maximum is 0.97×.
   - R_gemm video true median is a degenerate "∞", not a failure.
6. **"Vmed" / "median" is the upper median.** It is the 3rd of 4 sorted steps (§a).
7. **The video per-row worst ratio is 0.59×, not 0.65×.** The worker used p2 (2.266e-1) as worst positive, skipping p4
   (2.492e-1). p4 is a registered positive, and the worker used it as worst positive for audio. The "rows" are also not
   tokens (§a, note ²).
8. **The "raw" separation rows are reference-independent.** They are listed per reference (R_gemm v raw / R_attn v raw),
   but both are d(c, stock).
9. **Under-reporting on the reduced set.** "Without the gain controls: audio 7.55×, video 2.56×" is R_attn excess max
   only. It omits R_gemm audio 10.19× and the video medians, which pass (5.4–6.2×).
10. **Missing deliverables:**
    - §4.3, proposed thresholds and the q1/q2 pass/fail: **absent** from the evidence copy;
    - §4.2, the n1-question paragraph: only fractions are given;
    - §3C, the D6 PNGs: `frames/` is empty; the frames were PPMs, deleted per `deleted-manifest.json`, and 0 PNGs were
      created.
    - `results/layout-pin-status.md` is the stale round-2 "NOT established" note and contradicts §3. It should be marked
      superseded.
11. **"QDQ emulations on real points … not feasible."** This needs only host-QDQ'd Q/K fed to K0, the same transform the
    engine patch already performs. It is not a Python attention. It is the missing bridge between q1 (M2) and K2 (M4).
12. **"Settles the surgical-harm question: no", and "corroborated at M1".** M1 shows only that drift is not dose-driven.
    It cannot settle harm: by the same logic, n8 would be "less harmful" than the faithful oracle. It also cannot single
    out the int8-flip hypothesis.
13. **D5 "comfortably below".** For K2 the ratio is 2.2–4.9×, the same order of magnitude (§c).
14. **M1 coverage.** The TASK's M1 order was fp32, n1, q1 first. Only n7 and n8 ran (the 600 s foreground cap). That is
    an implementation limit, but it means the RESULT's M1 conclusions come from the two controls that bear least on the
    n1/q1 question.

**Unverified:**
- the zero floor (z0 against the G1 store, byte for byte): no comparison file is in this evidence copy;
- the mutual gain-arm distances d(n7, n5), d(n5, n8), d(n7, n8): the dumps are deleted and the values are not in the
  JSON.

## f. Phase-G decision under the OBJECTIVE's rule

Costs use the owner's pricing (m4 ≈ 9.3 min, p362 ≈ 78.5 min, admission ≈ 3.9 h) and G2a's measured 4-step costs. Every
GPU-hour figure is **my estimate**.

| option | what it lets into O | GPU cost before the first O1 candidate |
|---|---|---|
| **(i) G STOP now** | Byte-identical candidates only: exact glue and re-routes. O1 (int8 attention), O2 (BF16 flash) and the VAE-decode BF16 route are all barred. Glue is ≈ 1% of the m4 step, so early close is likely. | 0 for G. Per exact candidate ≈ 79 min expected / 3.9 h complete. |
| (ii-a) G2b on M2-audio (excess vs R_attn, max4, {n1, n2, n3}, bar ≈ 4.9e-2 at m4) | Nothing measured so far: q1 fails audio; BF16-class attention is unmeasured at M2. Needs the owner's gain reclassification. Video has no separating worst-step bound (acceptance §4 two-bound gap). | ≈ 8–10 GPU h (≈ 2–2.5 admission trials): p362 stock dump trajectory ≈ 1.3–1.5 h; ~10 4-step p362 controls ≈ 15 min stock-like, ≈ 40–50 min for the host-side attention modes ≈ 5–6 h; Layer O A/A ≈ 1–2 h; + ≈ 1.7 h if the oracle p362 reference is also built. |
| (ii-b) G2b on M4 (K1 vs N1/N2, faithful bar) | Same-precision attention kernels only. None faster than K0 exists; K2 is rejected. No reclassification needed. | ≈ 2–3.5 GPU h (p362 QKV dump ≈ 1.3–1.5 h; harness at N = 111350 ≈ 1–2 h) + Layer O infra. |
| **(iii) owner ruling + bounded m4 task, then the rule mechanically** | Nothing by itself. It decides whether (ii-a) has a lever to admit. | **≈ 1–1.5 GPU h** (≈ 0.3–0.4 admission trial). |

### Recommendation: (iii)

**Owner actions it depends on.**
1. Rule whether n4, n5, n7 and n8 are withdrawn as harm controls. Recommendation: withdraw them as negatives, and keep
   them reported as the measured same-precision non-exact band.
2. Rule whether n1 is the harm anchor, or n2/n3 (n1's harm is unmeasured).
3. Fix one statistic per modality **before** the run. Suggestion:
   - audio: excess vs R_attn, max over k ∈ {0, 6, 13, 19}, which separates on both max and median;
   - video: max4 does not separate, so either accept an aggregate-only video bound (a deviation from acceptance §4), or
     pre-register the late-step worst-step bound, with p362 as its out-of-sample confirmation.

**The bounded m4 task** reuses G2a's instrument and the stock m4 trajectory:
- **p6.** K1 linked from the substrate's `attn_dispatch.m`, or the TASK §2.2 MPSGraph BF16 fallback. This is the
  registered attention-side positive. ≈ 6–10 min.
- **r0, a QDQ-route identity control.** The same host round trip and row-major SDPA, with no quantization. If r0 is not
  byte-exact, it is itself a same-precision attention positive. Optionally also `H3_DISABLE_HEAD_MAJOR_SDPA=1`. ≈ 2 × 3–5
  min.
- **k2f, the real K2 numerics.** Per-(head, 64) amax/127 int8 QK with K smoothing. The emulation is approximate (bf16 of
  m·s), or exact route-matched in FP32 against R_attn. ≈ 7–9 min.
- **The `25:1.0001` floor probe.** ≈ 3 min.
- **The M4 bridge.** Re-dump the 9 points (≈ 3 min), then run n1, q1 and k2f emulations through K0 in the harness, with
  M4 split by sequence segment (text, video, audio). ≈ 30 min.
- **Optional: M1 and D6 PNGs for n1 and q1** (≈ 13 + 17 min, run in the background), so the owner can judge visually
  whether n1 is a harm.

**Rule, fixed before the run.** Positive band = max over {p1–p6, r0}. **Continue to G2b on the named M2 statistic only
if both hold:**
1. the harm anchor is ≥ 3× the positive band on both modalities;
2. k2f is ≤ the geometric-mean bar on both modalities.

**Otherwise apply (i),** recorded as "int8-QK attention is numerically separable from faithful attention, and the
candidate's numerics land on the harmful side on audio". That is a measured falsification of O1 at K2 numerics, not an
uncalibrated gate.

**Why not (i) now.**
- The literal STOP trigger is not met: M4 separates on registered controls, and M2-audio separates on the int8 set.
- The two measurements that decide whether the lever is dead are cheap and were simply not made: the registered p6 and
  the real candidate numerics.

**Why not (ii) now.**
- (ii-a) spends ≈ 8–10 GPU h to ratify a bar that the only measured candidate proxy fails.
- (ii-b) admits no kernel that exists. Its m4 calibration is already enough to *screen* a future faster BF16 kernel, and
  G2b-M4 can run when one appears.

**If the owner keeps the gain controls as registered negatives:** M2 cannot pass with this control list on any
statistic, the late steps included, and M4 admits nothing faster. The answer is then **(i) now**.

---

## Numbers re-derived, and where each came from

| quantity | value | source (file → field) |
|---|---|---|
| per-step excess, raw and reference distances, every control | as tabled in §a and §d | `results/m2.json` → `controls.<id>.per_step.<k>.<v\|a>.<R_attn\|R_gemm>.{excess,d_control_ref,d_stock_ref,d_control_stock}` and `….stock.d_control_stock` |
| d(stock, R_attn) by step: video / audio | 4.775e-2, 2.341e-2, 1.224e-2, 1.566e-2 / 3.892e-2, 6.553e-2, 3.058e-2, 3.200e-2 | `m2.json` → `controls.z0.per_step.<k>.<m>.R_attn.d_control_ref` (= −`R_attn…excess`) |
| route identities: p4 ≡ R_gemm; p5 ≡ n0 ≡ z0 | identical at all 4 steps | `m2.json` → `per_step` values |
| int8-set separation, max4: R_attn v / a; R_gemm v / a | 2.56× / 7.55×; 2.76× / 10.19× | `m2.json` → `excess`, max over steps 0, 6, 13, 19 |
| registered-set separation range (current data) | 0.02× – 0.80× (excess); raw d(c, R) up to 0.97× | `m2.json` |
| 0.99× and 0.98× | superseded run only | `results/separation-m2-superseded-qsmooth.txt` |
| upper median vs true median (R_gemm, n1 on R_attn video) | 9.932e-3 vs 6.576e-3; 5.406e-2 vs 4.098e-2 | `m2.json` → `excess` sorted[2] vs mean of the middle two |
| late-step (k ∈ {13, 19}) separation, R_attn v / a | 16.8× / 19.3×; positive and gain band ≤ 3.4e-3 | `m2.json` |
| gain-response at k = 0, video / audio | as tabled in §b | `m2.json` → `n7, n5, n8, n7x, n7y … per_step.0.<m>.stock.d_control_stock`; matches `separation-m2.txt` |
| q1 vs bars (all rows of §d) | e.g. audio R_attn 1.163e-1 vs 4.87e-2 → 2.39× | `m2.json` |
| per-row (chunk) worst, video, vs stock, registered | 0.59× (p4 2.492e-1 / n7 1.482e-1) | `results/m2-rows.json` → `controls.<id>.per_step.<k>.v.stock.row_worst_control_stock` |
| chunking is not per token | 3,046,416 video floats; mod 96 = 48; `VIDEO_CHANNELS = 24` | m4 video dump = 12,185,664 B (`../oracle-gate-determinism-a/worker-RESULT.md` §3); `vendor/h3c/h3_dit.c:22` |
| layout pin | mismatch 0, rel-L2 0 at all 9 points | `results/m4-harness.json` → `points[].sdpa_vs_engine_{mismatch,rel_l2}` |
| K0 / K1 / K2 / N1 / N2 m4 and speed ranges | as tabled in §c | `m4-harness.json` → `points[].kernels[].{m4_rel_l2,rel_l2,speedup_vs_k0}`, `points[].k0_err_rel_l2` |
| FP32 reference resolution | 6.2e-6 – 1.9e-5 | `m4-harness.json` → `points[].ref32_rel_l2_vs_cpu_rows` |
| K1 vs N1 ratio; K2 vs bars | 1069×; 16–35× over 2.34e-4; K2 > N1 min at s0-b47, s19-b47 | derived from the `m4-harness.json` fields above |
| M1 n7 / n8 | 23.69 / 30.84 dB median vs stock; PCM 1.1425 / 0.7078 vs stock, 0.4871 / 0.9462 vs oracle | `results/m1-frames.txt` |
| G1 scale | 28.41 dB frames (all 107); 0.2954 = audio **velocity** median | `../oracle-gate-determinism-a/worker-RESULT.md` §0 row 5, §5 |
| D6 PNGs | 0 created; 2590 `.ppm` deleted | `results/deleted-manifest.json` → `deleted[].path`; `frames/` empty |
| QDQ emulation definitions | per-tensor amax/127 folded into scale; per-(head, 64) 2^ceil(log2(amax/maxval)); K-only per-channel smoothing | `patches/g2a-instrument.patch` (`h3_diag_quantize`, `h3_diag_attn`) |
| gain mechanism | scales the int8 o-proj `out_scales` | `patches/g2a-instrument.patch` (`perturb_attention_output`) |
| kernel speed context | K1 0.299×; MLX NAX 0.91× / 0.88×; SDPA 80.8% of peak | substrate RESULT §0, §3; census RESULT §0 |
