# Post-DiT video VAE decode gate: pre-registered rule (manager, r3 = r2 + diff-check edits E1–E6, 2026-11-29T03:45Z)

**Status.** FINAL TEXT (r3). Per E6, the C1 choice (100× in MSE) was reported to the owner on 2026-11-29T03:50Z.
- **This text freezes automatically at the owner's p362 freeze commit on main** ("minimax-h3: freeze p4-water-362
  (owner, D3)"), unless the owner objects to C1 before then.
- From that commit on, nothing below changes.
- `vae-gate-calibration-a` is dispatched only after that commit.

- r3 = r2 + the six diff-check edits E1–E6, applied verbatim (approved by the reviewer without another read).
- r2 incorporates all 14 required edits of the fresh opus review (`VAE-GATE-RULE-20261129-REVIEW-opus.md`), and
  adopts its recommended §6 item 5.
- It is frozen by commit before `vae-gate-calibration-a` is dispatched. Nothing in it changes after that.
- Owner ruling 2026-11-29: open the gate route under four constraints. The gate's validation is the go/no-go. The
  rule is pre-registered and fresh-reviewed. One candidate, one admission. The freeze goes first.

## 0. Risk posture: a deliberate change, recorded as such

- **This is the first non-byte-identical change class in this campaign.** Every change admitted so far, across
  stages 1 and 2, is bit-exact: frames and PCM are byte-identical to the frozen capture (Layer E). That property makes
  stage 1's −28.66% shippable with zero quality risk.
- **What this gate admits:** exactly one class of non-byte-identical change, numerics confined to the video VAE
  decoder (after the DiT, no feedback loop).
- **The trade.** The measured ceilings (`runs/vae-decode-ceiling-a/RESULT.md` §0):

  | shape | C_meas | C_peak |
  |---|---:|---:|
  | m4 | 6.61% | 7.89% |
  | **p362** | **2.70%** | 3.22% |

  - Both ceilings are optimistic: no casts, weight conversion or glue are credited.
  - The production episode is 5 × 362 + 1 × 243 frames at 1344×768, so the production-shape gain is at most
    ≈ 2.7%.
  - That is what is traded for giving up bit-exactness on the video frames.
- **The owner's decision.** The owner made this trade deliberately on 2026-11-29. It is a risk-posture change, not a
  measurement change. The closure report records it whichever way this ends.
- **What still stays byte-identical:** everything upstream of the decoder (the DiT latents) and the audio (PCM), by
  §2.

## 1. Why a frame bar is legitimate here and was not for the DiT

- **DiT changes** feed back through 20 Euler steps, so free-running frame distance measures one drifted
  realization, not harm. A 1% single-block gain gives 23.7 dB; the whole int8→BF16 GEMM swap gives 28.4 dB (G2a,
  review §b).
- **VAE decoder changes** act once, on a fixed latent, so the frame error *is* the candidate's error.
- **Context:** stock's int8 DiT already differs from the BF16-GEMM oracle by a median 28.4 dB in frames (G1, m4).
  The bar below comes from calibration, not from that scale.

## 2. Admission conditions (all required, on every judged run of the candidate)

- **A1, latent identity.** One line, printed by the fixed hook (§5), carries the SHA-256 and element counts of the
  final video and audio latents. They must equal the frozen reference (§4) for that cell. A missing, duplicated,
  malformed or unequal line is non-exact, and the trial is REJECTED.
- **A2, PCM** byte-identical to the frozen capture.
- **A3, frame bar.** Per cell, with e_b as defined in §3 (Statistics), against the capture-pinned reference frames:
  - e_worst ≤ B_worst and e_med ≤ B_med;
  - PSNR = 10·log10(255²/MSE) is reported alongside.
- **A6, self-determinism.** Every candidate run of a cell, the warm-up included, has the same `frames_digest`.
  Otherwise the trial is non-exact and REJECTED.
- **A4, timing.** The existing two-stage admission rule (OBJECTIVE §Acceptance), unchanged, as an increment over the
  incumbent.
  - "Every run byte-identical" is replaced, for this change class only, by A1 ∧ A2 ∧ A3 ∧ A6.
  - Layer S and the scratch, escape, footprint and swap rules stay unchanged.
- **A5, visual review (D6).** Runs after the admission trial, from that trial's retained frames.
  - **Cells:** m4, p362, and the 22-frame cell with the highest candidate e_worst.
  - **Frames:** first, middle (index ⌊n/2⌋), last, the worst-MSE frame, and a 2× crop of the worst 64×64 block.
  - **Blinding:** each (candidate, capture) pair is shown blind, in random order. n2's frames at the same indices are
    included as a detection check. A review that does not flag n2 is uninformative and goes to the owner as such.
  - **Authority:** the findings go to the owner, who alone decides the merge. If the owner withholds it, the trial
    stands as ADMITTED-unmerged and the campaign closes. There is no retry.

## 3. Calibration (the go/no-go; task `vae-gate-calibration-a`)

**Instrument.** A diagnostic patch, env-gated and off by default.
- It dumps the final video and audio latents before the decoders, at the §5 site.
- **Decode-only mode:** the dumped latents are loaded, the DiT load and denoise are skipped, and the decoders run.
  Fallback, if decode-only cannot be made exact within 45 min: full runs, with the GPU cap unchanged. In the fallback,
  every control run prints the §5 line and its fields must equal the §4 reference, else a failed V0; all controls on a
  cell use the same route.
- Every control is gated on the video decoder's own `h3_gpu`. No other module's numerics change:
  `h3_gpu_linear_f32` is shared with the DiT and the audio VAE.

**Validity. A failed V voids the rule.**
- **V0, zero floor.**
  - Each cell's latent is dumped from that cell's full run whose frames and PCM equal the capture and whose digest line
    is the §4 reference. For p362 this is the §4 p362 run; if its frames or PCM differ from the frozen p362 capture,
    that is a failed V0.
  - The incumbent decode-only on that latent reproduces the capture's frames and PCM byte for byte, on every cell
    used.
  - The §5 hook alone leaves frames and PCM byte-identical.
- **V1, completeness.** Every control the rule uses is measured on every cell where it is used:
  - m4: p1, n1–n3, k2;
  - C3 cells: n1–n3, k2.

  A missing control voids the rule (k2 excepted, see k2), and so does exceeding the task's GPU cap before completion.
- **V2, PCM.** Every control run's PCM is byte-identical to the capture.
- **V3, dose.** e_b(n2) > e_b(n1) on m4, for both bounds.
- **V4, determinism.** k2 runs twice on m4, with byte-identical frames.
- **V5, class.**
  - p1's per-op rel-L2 against the incumbent FP32 op, at one real m4 tile, is ≤ 1e-5.
  - k2's per-op rel-L2 at the same tile lies in [0.2%, 1.5%].
  - n1's and n2's per-tensor weight rel-L2 is reported.

**After a failed V,** at most one re-run follows. It may change only the dump and decode-only plumbing, never the
controls, cells, statistics, bars or budget. No go/no-go is applied on a void rule. If the re-run also fails a V,
close as stopped_incomplete (instrument not established). A k2 that is not built inside its time box is not a V
failure: it closes at once.

**A failed C closes.** The decode is deterministic, so a re-run cannot change a measured number.

**Controls.** Each is confined to the video decoder, gated on the decoder's own `h3_gpu`; no other module is touched.

| id | change | class | enters |
|---|---|---|---|
| p1 | The 145 MPSGraph-routed linears (36 × {to_qkv, to_out, ff.w1, ff.w2} + proj_out) run on `h3_linear_f32_tiled` (FP32, sequential-k FMA from the bias; bit-identical by source to `h3_linear_f32`). The 36 SDPAs run as an explicit FP32 MPSGraph matmul(Q, Kᵀ)·(1/8) → softMax(axis −1) → matmul(·, V). | positive | P |
| n1 | The same 145 weight tensors, each per-tensor symmetric int8: s = amax/127, q = clamp(rne(w/s), −127, 127), w′ = q·s in FP32. Biases, post_quant_conv and x_embedder unchanged. FP32 compute. | negative | N |
| n2 | As n1, with s = amax/7 and clamp ±7. | negative | N |
| n3 | `decoder.transformer_blocks.18` (0-based) is skipped: `run_block` is not called, and `hidden` passes through unchanged. | negative | N |
| k2 | **Candidate numerics, real**, in the production graph topology (details below). | probe | K |
| k1 | Emulated: the operands and outputs of the same 145 linears and 36 SDPAs (Q, K, V and the output) rounded RNE to BF16, with FP32 compute. | probe | reported |
| p2, p3 | `H3_VAE_TILE_PIXELS` = 288 / 256. An alternative decode (attention context, tile-normalized RoPE phase, seams), not a precision change. 288 is the default at 896×512, so p2 is a no-op on five guard cells. | context | reported |

**k2 in detail:**
- the same 145 linears via `h3_gpu_linear_mps(…, MPSDataTypeBFloat16)`, with BF16 weights and biases (RNE from F32);
- the 36 SDPAs via `h3_gpu_sdpa_bf16`;
- activations cast RNE to BF16 at each linear and SDPA input; outputs cast back to FP32;
- the residual stream, norms, QK-norm/RoPE, SwiGLU and scale-add stay in FP32;
- the tile plan, normalization, RoPE tables, stitching and temporal blend are unchanged;
- **mandatory.** The time box is 120 min wall. If k2 is not built in time, the outcome is "not established", and the
  route closes.

**Statistics.** For control c and bound b ∈ {worst, med}, on a cell:
- **MSE_f** = the mean over H×W×3 of (u8_c − u8_ref)², in float64.
  - u8_c is the engine's own PPM output.
  - u8_ref is the reference-store PPM, verified against its capture pin (as `layer_n_metrics.verified_reference`
    does).
- **e_worst** = the maximum of MSE_f over every frame f. **e_med** = the median of {MSE_f}, the mean of the two
  middle values for an even count.
- The calibration and the judge's A3 call the same pinned evaluator. Bars are stored as computed, in float64, and
  never rounded.
- **P_b** = max(e_b(p1), F), with F = 255²·10⁻⁶ = 0.065025. That is 60 dB, close to the 8-bit output's own
  quantization noise of 1/12 LSB² (58.9 dB). The unfloored e_b(p1) is reported.
- **N_b** = the minimum over {n1, n2, n3} of e_b. **K_b** = e_b(k2).

**Conditions.**
- **C1, separation, on m4, both bounds:** N_b ≥ 100·P_b.
  - 100× in MSE is 20 dB, or 10× in RMS-error amplitude.
  - Units: the OBJECTIVE §G 3× and M4's ≥ 1069× are amplitude ratios, i.e. 9× and ≈ 1.1·10⁶× (60.6 dB) in MSE. A
    ratio of M4's size cannot be reached against a 60 dB floor.
  - The manager adopts 20 dB as "the same clarity" for this gate. This is the delegated gate-design choice: stricter
    than the OBJECTIVE minimum, and reported to the owner before the freeze commit; after the freeze it does not
    change.
- **C2, on m4, both bounds:** K_b ≤ B_b = √(P_b·N_b). These are the pre-registered bars.
- **C3, transfer, with the m4 bars, on every cell A3 will judge, both bounds:** K_b ≤ B_b and N_b ≥ B_b.
  - Cells: s1-establish, s2-conflict, s3-intervene, s4-water, s5-realize, s6-night and p4-water-362.
  - p362 runs decode-only on the latent dumped by the §4 p362 run, after the owner's p362 freeze and before any
    candidate is dispatched.

**Outcome.**
- **V0–V5 ∧ C1 ∧ C2 ∧ C3:** the manager re-derives every quantity from the raw outputs, a fresh opus review checks
  the calibration result, and then §6 follows.
- **Authority.** The rule is applied to the manager's re-derived numbers. The fresh review can only find an
  instrument defect (handled as a failed V) or an arithmetic error (corrected, and the rule re-applied). It cannot
  change controls, cells, statistics, bars or conditions.
- **A failed V:** void (above).
- **Anything else:** close as stopped_incomplete.
  - The calibration result is recorded.
  - The VAE route is recorded as a continuation lever, with its measured ceiling and the failed condition.
  - No candidate is dispatched.

**Reported, not in the rule:**
- per-frame PSNR (min, first, middle, last) for every control;
- the worst 64×64-block MSE;
- the D6 PNGs for stock, n1, n2 and k2 on m4;
- k1 against k2;
- p2/p3;
- the mp4 codec's own distance (decoded mp4 against PPM), as context;
- the context scale d(stock, oracle) = 28.4 dB.

## 4. Reference digests

- **Who produces them:** only the manager, from the pinned incumbent+hook build, in **full** runs whose frames and PCM
  are byte-identical to the frozen capture in the same run. Never from decode-only runs, and never from a worker's
  report.
- **Cells:** m4-water-107, the six 22-frame cells, and p4-water-362.
- **p362:** one 78.5-min run after the owner's freeze. Its frames and PCM must equal the frozen p362 capture, and its
  dumped latent feeds C3-p362.
- **Storage:** frozen into the judge config with the bars (protected infra change, fresh review, re-pin).
- The stock binary prints no digest, so the judge compares the candidate's digest with the frozen reference, not with
  the paired stock arm.

## 5. The hook (fixed text, specified by the manager)

**Placement.** One site in h3.c, between `if (progress.cancelled) goto cleanup;` after `h3_dit_free` (h3.c:1956) and
`h3_progress_emit(&progress, "audio VAE", 0, 7);` (1957).
- The audio decoder runs before the video decoder, and `audio` is freed before the video call.
- So this is the only point where both latents exist unchanged.

**Behaviour.**
- CommonCrypto `CC_SHA256` over the raw bytes of `video[0..video_count)` and `audio[0..audio_count)`.
- Print exactly one line: `h3 latent: video=<64 hex> n=<video_count> audio=<64 hex> n=<audio_count>`.
- No other change, and no build change.

**Judge.**
- Exactly one line per candidate run matches `^h3 latent: video=[0-9a-f]{64} n=\d+ audio=[0-9a-f]{64} n=\d+$`.
- Zero lines, two or more, or any field unequal to the reference is non-exact.

**Candidate.** The judge refuses any violation of:
- h3.c equals the pinned incumbent+hook blob (sha256 in the judge config);
- the literal `h3 latent` appears nowhere else in the vendored tree;
- `h3_gpu.m`, `h3_gpu.h` and `h3_shaders.metal` hunks only insert lines, and new symbols are referenced only from
  `h3_video_vae.c`;
- every other vendored file is blob-equal to the incumbent.

**Manager diff review:** also confirms that no numerics branch on prompt, seed, frame count, chunk count or cell, and
that the tile plan is frozen.

## 6. Order after calibration

1. **Owner:** the p362 freeze lands, and OBJECTIVE §Acceptance is amended to: "every run byte-identical, or, for the
   one declared `vae_numerics` candidate and the tip it is merged into, A1–A3 and A6 of VAE-GATE-RULE-20261129".
2. **Calibration:**
   - on m4 and the six 22-frame cells;
   - then the p362 digest/dump run and C3-p362;
   - then re-derivation and a fresh review (§3, Outcome).
3. **One protected infra change** (fresh opus review, re-pin, restart), to the judge **and** `gate_judge.py`. The
   current gate requires `all_exact`, so without this change a `vae_numerics` admission could never pass. It covers:
   - the `vae_numerics` class (A1–A3, A6), with the frozen digests and bars;
   - the §5 enforcement;
   - a `vae_numerics` ADMITTED row counts as exact for `complete_admission_row`, `select_incumbent` and gate_judge,
     and the merged tip's re-scores are judged under the class;
   - the cap: at most one measured `vae_numerics` admission row. A refusal before any measured run does not count.
     An owner void for an infrastructure fault permits one re-run of the same commit.
4. **R2/R3** lane-tip re-scores (the A/A). Set noise.m4 and noise.p362 by the PLAN formula and re-pin. The candidate
   is judged only under that noise. R3 runs once and is not repeated to lower noise. If a PLAN re-plan trigger fires
   (noise.m4 > 3%, noise.p362 > 2%, or the order effect), close without dispatch.
5. **Production-gain floor.** If C_meas(p362) < 1.5 × noise.p362, close without dispatch: the single admission
   could not confirm a production gain. Step 5 uses C_meas(p362) = 2.696% (RESULT §0), not a re-measurement. It
   closes if and only if noise.p362 > 1.797%.
6. **One candidate task** (≡ k2, milestone screens only). Before the admission request, the manager:
   - confirms the candidate's latest m4 milestone frames are byte-identical to k2's decode-only m4 frames;
   - reviews the diff.

   If the frames are not byte-identical, the candidate is not submitted. If the candidate task ends without a match,
   close as stopped_incomplete; no admission is spent.
7. **One admission trial.**
   - ADMITTED → A5 → the owner's merge decision → Q (the complete re-score of the tip under the class, which is also
     the stage-end anchor).
   - Anything else → close as stopped_incomplete, with no tuning and no retry.
8. **After a `vae_numerics` merge,** no further candidate is admissible (the cap), so the Layer E capture is not
   re-frozen.
