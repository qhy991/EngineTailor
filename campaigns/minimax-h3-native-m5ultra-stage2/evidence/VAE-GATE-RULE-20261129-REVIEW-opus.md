# Review: VAE-GATE-RULE-20261129 (draft r1), fresh opus review, 2026-11-29

Independent, read-only review of `evidence/VAE-GATE-RULE-20261129.md`. I did not write it.

**Sources checked:**
- OBJECTIVE §G and §Acceptance; PLAN (noise formula, freeze status); `OWNER-FREEZE-p4-water-362.md`;
- `VAE-CEILING-RULE-20261128.md` and `runs/vae-decode-ceiling-a/RESULT.md`;
- `G-DECISION-RULE-20261128.md`, `G-DECISION-OUTCOME-20261128.md`, `oracle-gate-calibration-a/REVIEW-opus-20261128.md`;
- `oracle-gate-determinism-a/worker-RESULT.md`; `skills/enginetailor-acceptance/SKILL.md`;
- the vendored `h3_video_vae.c`, `h3.c`, `h3_gpu.m`, `h3_shaders.metal`, `h3_ffmpeg.c` and `README.md`;
- `orchestrate/minimax_h3_judge.py`; `enginetailor/models/minimax_h3/{gate,gate_judge,runner,layer_n_metrics,contracts}.py`;
- `testdata/h3-baseline-capture.json` and `h3-cases.json`.

I ran no GPU or model process. The tile plans below I recomputed on the CPU from `configured_tile_pixels`. Statements
marked *inference* are my reasoning, not a measurement.

## Verdict: APPROVE WITH CHANGES

**What holds:**
- the framing in §1, that a post-DiT change has no feedback loop, so frame error is the candidate's error;
- latent identity (A1) plus byte-identical PCM (A2) as the guard on everything upstream;
- the geometric-mean placement;
- the hard cap, and closing on any failed condition.

**What does not hold:**
- Two of the three positives measure a different thing from the candidate.
- The candidate probe that decides the go/no-go is optional, and the probe it falls back to is a proxy.
- C1's claim to honour "the same clarity as M4" rests on a unit error.
- The out-of-sample check covers two of the eight cells that A3 will judge.
- The wiring misses `gate_judge.py`, the incumbent/exactness semantics, and Q.

All of these can be fixed by editing the text. Two of the edits change the control set and the statistic, so the r2
text should get a short diff-only confirmation read before it is frozen.

### Required edits (before the freeze)

1. **Take p2 and p3 out of P.** Report them as context only.
   - p1 becomes one combined FP32 alternate-route control: the 145 MPSGraph linears on `h3_linear_f32_tiled`, plus
     the 36 SDPAs as an explicit FP32 matmul→softmax→matmul graph.
   - The control is local to the video decoder. (§a)
2. **Make k2 mandatory and set K = e(k2).** k1 is reported for attribution only.
   - If k2 cannot be built inside its time box, the outcome is "not established" and the route closes.
   - (§c)
3. **Pin the candidate's numerics to k2.** Same graphs, dtypes and conversion points; RNE; FP32 residual stream and
   glue; tile plan, normalization, RoPE and blends byte-unchanged; no branching on frame count, prompt, seed or cell.
   - Before the admission request, the candidate's m4 milestone frames must be byte-identical to k2's decode-only m4
     frames. (§c, §g)
4. **C1 margin: correct the units and choose the margin explicitly.**
   - 10× in MSE is 3.16× in amplitude, i.e. the OBJECTIVE's 3× minimum. M4's 1069× is an amplitude ratio (60.6 dB).
   - Replace with N ≥ 100·P (20 dB, 10× amplitude), or keep 10× with honest text. This is the owner's choice at the
     freeze.
   - Report the unfloored P alongside. (§b)
5. **Run C3 on every cell A3 will judge,** not only s2 and s4: all six 22-frame cells (including the warm-up cell
   s1) and p362.
   - p362 runs decode-only on the latent dumped by the §4 p362 run, before any dispatch.
   - Both directions on every cell: K ≤ B and every n ≥ B. (§d)
6. **Add validity checks and separate "void" from "close":**
   - V1, completeness: a missing negative loosens N;
   - V2, every control's PCM byte-identical: A2 has never been tested with changed frames;
   - V3, dose order n1 < n2;
   - V4, k2 determinism;
   - V5, op-level class checks on p1 and k2;
   - define what a void re-run may change. (§a, §b, §g)
7. **Add A6, self-determinism:** every candidate run of a cell, the warm-up included, has the same `frames_digest`.
   (§e, §f)
8. **Pin the statistic.**
   - MSE in float64 over H×W×3, on the engine's PPMs against the capture-pinned reference store, over all frames.
   - worst = max over frames; med = true median.
   - The floor is applied after the max, and its rationale is stated: ≈ the 8-bit quantization noise of 1/12 LSB².
   - Calibration and judge use one pinned evaluator. Bars are stored unrounded. (§b, §g)
9. **Pin control implementations:**
   - the scope of n1/n2 (all 145 weight tensors, per tensor, RNE, clamp);
   - n3 = `decoder.transformer_blocks.18`, 0-based;
   - the scope of k1;
   - every control decoder-local, because `h3_gpu_linear_f32` is shared with `h3_dit.c`, `h3_dit_schedule.c` and
     `h3_audio_vae.c`. (§a, §g)
10. **Pin the hook and the reference digests.**
    - Hook site: one place, between h3.c:1956 and 1957, before `h3_audio_vae_decode`. The audio decoder runs first,
      and `audio` is freed before the video call.
    - The line carries element counts, uses CommonCrypto, and must appear exactly once per run.
    - h3.c is a pinned blob, and the literal is refused anywhere else in the tree.
    - Reference digests come only from trusted full runs whose frames and PCM equal the capture in the same run,
      p362 included against the owner's freeze. (§e)
11. **The judge enforces the path restriction mechanically.**
    - `h3_gpu.m`, `h3_gpu.h` and `h3_shaders.metal` hunks may only insert lines.
    - New symbols may be called only from `h3_video_vae.c`.
    - Every other file is blob-equal to the incumbent. (§e)
12. **Complete the §6 wiring:**
    - the owner's OBJECTIVE §Acceptance amendment;
    - a fresh review of the calibration result before wiring;
    - `gate_judge.py` in the same infra change;
    - how a `vae_numerics` row counts as "exact" for incumbent selection and gate_judge;
    - Q re-score of the merged tip under the class;
    - noise set from R3 and re-pinned before dispatch;
    - the cap enforced by the judge, with refusal and void semantics. (§f)
13. **A5: resolve "blocks the merge" against "advisory".** The review is blinded, includes n2 as a detection check,
    and covers the worst-MSE frame and worst block on a mechanically chosen cell. The owner decides; an
    ADMITTED-unmerged result closes the campaign. (§g)
14. **§0: state the production-shape ceiling.** C_meas(p362) = 2.70%, beside m4's 6.61%. The owner's risk-posture
    trade is for the production episode, and "3–6% of m4" overstates it. (§f)

Replacement text for every changed clause is in the **Appendix**.

### Recommended, not blocking

- **p362 power precondition.** After R3, dispatch only if C_meas(p362) ≥ 1.5 × noise.p362. Otherwise close
  without spending the single admission (§f).
- **Reported only:**
  - the worst 64×64-block MSE;
  - per-cell SNR-normalized MSE;
  - the codec context d(PPM, decoded mp4) for stock on m4.
- **Identity control z1 for the k1 rounding path.**
- **A simpler A1 (owner's call):** put the byte-identical hook into the lane tip before R2/R3 (§e).

---

## a. Controls

### p1: faithful, with four fixes

**Verdict: defensible as a faithful positive. Fix its scope, its cost and its coverage.**

- **The class is right.** `h3_linear_f32` (`h3_shaders.metal:59-73`) is FP32 with `sum = bias; sum = fma(x[k], w[k],
  sum)` in sequential k order. MPSGraph's FP32 matmul reduces in its own order. Same precision, different association:
  this is exactly the "faithful" class (skill §0).
- **Scope.** `h3_gpu_linear_f32` (`h3_gpu.m:1102-1160`) is also called by `h3_dit.c` (4 sites), `h3_dit_schedule.c`
  (2) and `h3_audio_vae.c` (6). Routing it globally would change the audio decoder, and therefore the PCM even in
  decode-only mode. That contradicts "all of them change only the video VAE decoder". The control must be gated on
  the decoder's own `h3_gpu` instance, or inside `h3_video_vae.c`.
- **Cost** (*inference*). The scalar kernel does one thread per output, with uncoalesced weight reads, over about
  1.2 PFLOP at m4. That is minutes to tens of minutes of GPU, and seconds-long tile command buffers.
  - `h3_linear_f32_tiled` (`h3_shaders.metal:75-104`) is general (bounds-checked) and performs the same FMA sequence:
    bias first, then k = 0 … K−1, with zero padding only for k ≥ K.
  - Every VAE K is a multiple of 16, so by source it is bit-identical to the scalar kernel, and faster. Pin the tiled
    kernel.
- **Coverage.** p1 perturbs the linears only, but k2 also changes the 36 SDPAs. Add an SDPA-side FP32 alternate
  inside the same control: an explicit MPSGraph FP32 matmul(Q, Kᵀ)·scale → softMax(axis −1) → matmul(·, V).
  - That is 1 GB of scores per call at rows = 2805, which fits.
  - One combined control is the closest faithful analogue of a route that changes both op classes.

### p2 and p3: different, not faithful

**Verdict: they measure an alternative decode, not a faithful one. Remove them from P and report them as context.**

What tile size changes in the code:
- **Each tile is an independent transformer pass.**
  - `decoder_decode_chunk` (`h3_video_vae.c:831-889`) crops the latent per tile (`extract_latent_tile`) and runs all
    36 blocks on it (`run_resident_tile`, 533-576).
  - The pass has rows = 7·(t/16)² + 5 tokens, with unmasked SDPA over the whole tile.
  - So a different tile size gives **every pixel a different attention context.**
- **RoPE coordinates are normalized to the tile.** They are `2·((h + 0.5)/latent_h) − 1` (`prepare_rope`, 360-366).
  The latent step is 0.100 at 320 px, 0.111 at 288 and 0.125 at 256, so the same latent location gets a different
  positional phase.
- **The seams move and the blend weights change.** `tile_axis_build` (692-735) spreads the extra overlap, and
  `stitch_tiles` (761-829) ramps linearly over it (`alpha = y / overlap_y`, lines 801 and 811).
- **The plans differ by canvas** (recomputed from `configured_tile_pixels`, 666-690):

  | canvas | default | 288 | 256 |
  |---|---|---|---|
  | 1344×768 (m4, s4, p362) | 320: 5×3 = 15 tiles, rows 2805 | 6×4 = 24 tiles, rows 2273 | 7×4 = 28 tiles, rows 1797 |
  | 896×512 (s1, s2, s3, s5, s6) | **288**: 4×2 = 8 tiles | **the default: p2 is a no-op** | 5×3 = 15 tiles |

- **Upstream itself frames this as a speed tradeoff.** README:530 says "`H3_VAE_TILE_PIXELS=256` restores the
  original conservative tile plan for close-reference diagnosis". So stock's 320-px plan is already a speed-motivated
  departure from the original plan.

So p2 and p3 change the decode *function*: which approximation of the untiled decode is computed. They do not change
how accurately it is computed. That is "legitimately different", not "faithful". By the rule's own §1 logic they are
context.
- §1 treats the 28.4 dB stock-vs-oracle distance (an upstream-accepted approximation) as "reported for context; the
  bar is set by calibration, not by that scale". The tile-plan distance is the same kind of quantity.
- The G2a review made the same point about class-matched positives: a GEMM-side worst positive paired against an
  attention gate "is not an attention-precision quantity" (REVIEW §a).

### Do p2/p3 inflate the band?

**Verdict: yes, in either direction (*inference*; their magnitude is unmeasured).**

A context-and-phase change on every token is orders of magnitude larger than FP32 reassociation, and its error is
structured (coherent image, moved content) rather than noise. MSE cannot tell the two apart.

**Failure mode 1: the bar opens up.** If the negatives are far away, the bar moves toward harm. Example:
- With P = 10 (38 dB, a plausible tile distance) and N = 205 (25 dB), B = √(10·205) = 45 → **31.6 dB worst frame.**
- With P floored at 60 dB instead, B = 3.65 → 42.5 dB.
- So p2/p3 can loosen the bar by about 11 dB, and admit unstructured grain in flat water or sky that no tile change
  produces.

**Failure mode 2: C1 fails for the wrong reason.** If n1 is within 10× of the tile distance, C1 fails. The route then
dies for a reason unrelated to BF16. That is the G2a pattern, where a non-class-matched band set the outcome.

**A loophole.** With p2/p3 inside P, a candidate that edits the tile plan (`h3_video_vae.c` is an allowed path) gets
that edit "inside the faithful band" by construction. Edit 3 closes this by freezing the tile plan.

Removing them leaves P floor-bound, most likely: p1 should sit far below 60 dB. That is honest: the faithful band of a
precision change *is* the output format's resolution. See §b for what this does to C1.

### n1–n3: defensible negatives, harm asserted

**Verdict: defensible as negatives. Their harm is asserted, not shown. No mechanism makes them fall below p1.**

- **No chaotic floor.** The DiT gain controls fell below the positives because of the 20-step chaotic floor, plus the
  int8 re-quantization (G2a REVIEW §b). The decode is feed-forward on a fixed latent, so neither mechanism exists here,
  and n1 < n2 should follow the dose. **V3** makes that measured, not assumed.
- **Against p1: no negative will fall below it.** p1 sits at the FP32 rounding level.
- **Against p2/p3: n1, and possibly n3, could fall below them** (*inference*). That is a further reason to remove p2/p3.
- **n1's harm is not established.** n1 is weight-only per-tensor int8 with FP32 activations. That is the mildest
  common weight quantization, and it may be visually benign at frame level. The prior review raised the same caveat
  for the DiT's n1.
  - If n1 is benign, the bar is stricter than needed, which is the safe direction for admission but can reject a
    good route.
  - The D6 PNGs let the owner see this. Add k2 and n3 to the PNG list.
- **n3 is structural** (layer drop; LayerScale `scale1`/`scale2` make its size unpredictable).
  - It can only lower N, which makes the bar stricter.
  - Index 18 is arbitrary but fixed before any data, so it is not post-hoc. Pin it 0-based.
  - Keeping it in N guarantees the bar convicts a structural harm on m4. C3 extends that to every cell.

### Add / remove

| change | why |
|---|---|
| **Remove p2, p3 from P** (report only) | above |
| **Extend p1 to SDPA** (one combined control) | class coverage |
| **V5 class checks** | p1's per-op rel-L2 against the incumbent FP32 op on one real tile must be ≤ 1e-5 (FP32 class); otherwise a buggy positive inflates P and loosens the bar. k2's per-op rel-L2 must fall in the probe's BF16 band (≈ 0.45–0.6%, RESULT §3), mirroring G-OUTCOME's "op-level BF16-class check of that exact compiled kernel". |
| *recommended:* z1 | k1's rounding path in identity mode is byte-identical to stock: the plumbing identity control G2a lacked (REVIEW §1, "no identity control exists for the QDQ route") |

## b. Statistics and floor

### The 60 dB floor

**Verdict: sensible. State its rationale. It is not gameable after the fact, but it is the constant that sets the bar.**

- **Rationale.** 60 dB means MSE = 0.065 LSB². The 8-bit output's own quantization noise is 1/12 LSB² = 0.083
  (58.9 dB). So the floor reads as "at or below the output format's resolution". That rationale belongs in the text.
- **If p1 is byte-identical**, P = F exactly and B = √(F·N): the bar sits at the dB midpoint between 60 dB and the
  mildest negative. **Every 2 dB of floor moves B by 1 dB.**
- **Gameability.** Fixed before the data, so not post hoc. Two side channels need pins:
  - a positive that is accidentally harsh raises P above F and loosens the bar (V5 closes it);
  - rounding the stored bar upward (edit 8: store bars unrounded).

### "N ≥ 10·P" as "the same clarity M4 reached"

**Verdict: no. The rule's "stricter than the 3× minimum" is a unit error.**

- OBJECTIVE §G's 3× and M4's ≥ 1069× are ratios of rel-L2, i.e. **amplitudes**.
  - In MSE (power) they are 9× and ≈ 1.1·10⁶× (60.6 dB).
  - 10× in MSE is 3.16× in amplitude, so the drafted C1 *equals* the OBJECTIVE minimum. It is not stricter.
- **M4-sized clarity cannot be reached against a 60 dB floor.** It would need a negative at about 0 dB PSNR.
  - M4 itself was floor-limited: the prior review rated it "≥ ~400× over reference noise".
  - So "the same clarity" has to be translated, and the translation is the owner's.
- **With P floored, drafted C1 is nearly vacuous.** It reduces to N ≤ 50 dB, so it measures harm against a constant,
  not against measured faithful controls. The text must say so.
- **Recommendation: 100× in MSE** (20 dB, 10× amplitude), with the conversion written into the rule.
  - The binding bound is likely the median, because median-frame error is lower than worst-frame error.
  - So 20 dB raises the risk that the route closes on C1 if n1 is mild. That is the owner's constraint 1 working as
    stated: no clear separation, no route.
  - If the owner keeps 10×, the text must say "equal to the OBJECTIVE minimum in amplitude, not more".

### The geometric-mean bar

**Verdict: correct placement.**
- It is the dB midpoint, symmetric, and the same as the DiT rule.
- A larger N/P gap does not make admission stricter; it lets K sit further from P. C1's job is only to ensure the
  midpoint lies in a real gap.
- With edit 3 (candidate ≡ k2), C2/C3 predict A3 exactly. So no extra admission margin is needed.

### Worst frame and median frame

**Verdict: the right two bounds** (skill §4: worst single step plus aggregate). Three caveats:
1. **Spatial dilution.** Per-frame MSE dilutes a localized artifact, such as one bad tile of 15 (*inference*: about
   12 dB of dilution). BF16 has FP32's exponent range, so a localized blow-up is unlikely. Still, report the worst
   64×64-block MSE, and point A5 at its location.
2. **Frame count.** max over frames grows with the number of frames: 362 against 107. That is why C3 must include p362.
3. **The median definition must be pinned:** the true median, i.e. the mean of the two middle values for an even
   count. The G2a "Vmed" was an upper median (REVIEW §a).

## c. The candidate probe

### Does k1 predict k2?

**Verdict: not reliably enough for a one-shot admission.**

Where the real route can be worse than k1:
- **Double rounding in the linear graph.** The real MPSGraph BF16 linear graph (`h3_gpu.m:2422-2452`) runs the matmul
  in `dataType` (BF16 output), *then* adds the bias in BF16, then casts. That is double rounding: k1 has FP32 compute
  with the bias inside, and one output rounding.
- **Accumulation precision inside the BF16 matmul is unknown.** The probe's identical 0.572% rel-L2 at K = 2048 and
  K = 8192 (RESULT §3) suggests FP32 accumulation (*inference*), but it was measured on LCG data.
- **SDPA internals at rows = 2805 are unknown.** These are score and probability precision, and possibly a non-fused
  lowering with BF16 scores.
  - K0's 1.68e-3 at N = 34900 (REVIEW §c) is near the BF16 output-rounding floor, which suggests FP32 softmax
    (*inference*), but at a different shape.
  - Random inputs give nearly uniform attention, so the probe's 0.451% does not exercise peaked softmax.
- **F32→BF16 conversion mode.** Truncation instead of RNE is a *biased* error that compounds through 72 residual adds.
  MPSGraph's cast semantics are unverified here.
- **Candidate design choices k1 does not model:** BF16 storage of glue outputs, or of the residual stream `hidden`.

**Direct precedent.** In G2c the proxy (q1) mis-stated the real numerics (k2f) by 3.3× (G-OUTCOME, "Reported" §3).
That is why the G rule pinned K to the *real* k2f. Making k2 optional here regresses on that lesson. The "if
implementable within 60 min" clause is also a post-hoc freedom: build k2 or not after seeing k1.

### k2 is cheap

`h3_gpu_linear_bf16` routes the VAE shapes to `h3_gpu_linear_mps(…, MPSDataTypeBFloat16)`: the NAX path needs
dims 7168/5376/21504, so it does not take them. `h3_gpu_sdpa_bf16` also exists. So k2 needs:
- BF16 weight and bias copies;
- cast kernels around the FP32 glue.

### Required pins

- **K_b = e_b(k2).** k1 is reported, as an attribution of operand and output rounding against MPSGraph internals.
- **k2 is mandatory.** If it is not built within a time box (I suggest 120 min wall, GPU use is small), the outcome is
  "not established", and the route closes.
- **The candidate ≡ k2, checked by byte-identity of m4 frames before the admission request** (edit 3). The k2 diag must
  be written in the production graph topology, so that the candidate inherits it.
  - This removes the probe-to-candidate gap.
  - It also stops the worker tuning numerics against the m4 bar during milestone screens, for example by moving the
    residual stream to BF16 for speed.

## d. Transfer (C3)

**Verdict: unsound as drafted (two of eight judged cells). Sound once C3 covers every cell A3 judges.**

**Resolution is not the main issue.** MSE is a per-pixel mean. But the tile geometry changes with resolution (8
tiles at 288 against 15 at 320), and with it the overlap fraction, where blending averages two independent decodes.

**Content is the main issue** (*inference*):
- BF16 error scales with activation magnitude, and clamping to [0, 1] hides error in saturated regions.
- A dark scene (`s6-night`) or a flat one gives a lower MSE for the same relative error.
- So an m4-calibrated bar can be generous there, and a harm on such a cell could fall under B. The N ≥ B direction
  matters as much as K ≤ B.
- `s4-water` shares m4's prompt and first frame, so it is a weak out-of-sample check on content.

**A3 already judges more cells than C3 covers.** A3 applies to every candidate run:
- the three m4 pairs;
- the warm-up on `s1-establish` (`WARM_CELL`; the judge counts `candidate-warm` in `all_exact`, judge.py:407);
- 12 guard runs over six cells;
- the p362 run.

A cell where C3 was never checked can therefore burn the single admission.

**Better transferable statistic.** Per-cell bars would remove the transfer assumption, but they calibrate on 22-frame
cells, against the spirit of OBJECTIVE §G. SNR-normalized MSE (MSE / per-frame variance) normalizes contrast, not
clamping. The simplest sound fix keeps one m4 bar pair and turns transfer into a measurement on exactly the cells the
judge uses.
- Run C3 on s1–s6 and p362, both directions.
- On p362, run it decode-only on the latent dumped by the §4 run, before dispatch.
- Report NMSE as context.

**Cost** (*estimate*). k2, n1, n2 and n3 decode-only on four more 22-frame cells is about 8 min. On p362 it is about
4 × 3.5–4 min. The p362 run itself is already required for the digest.

**Production coverage holds.** At 1344×768, the 107-, 243- and 362-frame decodes share a single per-pass shape
(rows 2805; only the chunk count differs: RESULT §2). So the judged cells cover the production VAE shapes exactly,
*provided* the candidate does not branch on frame count (edit 3).

## e. Latent identity and hook (A1, §4, §5)

### Against frozen digests, not the paired stock arm

**Verdict: sound.**
- Stock is deterministic, and the incumbent is byte-identical to it (Layer E). Stage 1 and G1 established
  byte-determinism.
- A spurious A1 failure on a candidate run while the paired baseline is exact counts as a candidate fault. That is
  consistent with the judge: a failed candidate run is non-exact, and a non-exact baseline is an environment fault.

**Pin the source of the reference digests.**
- They come only from full runs (DiT executed) of a pinned incumbent+hook build, whose frames and PCM equal the
  capture **in the same run**.
- Never from decode-only runs: those hash the loaded dump, which is tautological.
- Never from a worker's report: §4 says both "run by the manager" and "in the calibration task".
- The p362 digest run must also reproduce the owner's frozen p362 capture. That is not yet in
  `h3-baseline-capture.json`, which has 7 cells and no `p4-water-362`.

### The hook lives inside the candidate's source

**Verdict: acceptable with pins. As drafted it has an ambiguous placement and a forgery gap.**

**Placement.** "Immediately before the video decoder call and before the audio decoder call" names two sites for one
line.
- In `h3.c` the **audio** decoder runs first (1958). `audio` is freed (1964) before the video call (1981).
- So the one site where both latents exist unchanged is between line 1956 (`if (progress.cancelled) goto cleanup;`
  after `h3_dit_free`) and 1957 (`h3_progress_emit(…, "audio VAE", 0, 7)`).

**Forgery.** The judge config is in the repo the worker can read, so a candidate could print the reference digest from
elsewhere. The fixes:
- exactly one matching line per run;
- h3.c equal to a pinned blob (incumbent + hook);
- the literal `h3 latent` refused anywhere else in the vendored tree;
- element counts in the line, so a truncated or empty buffer cannot match;
- CommonCrypto `CC_SHA256`, which is in libSystem, so no Makefile change is needed.

Hex output cannot trip Layer S's `_FAILURE` regex (`runner.py:31`).

### The source-path restriction

**Verdict: unenforceable as written ("manager reviews the diff"). Mechanize it.**
- `h3_gpu.m`, `h3_gpu.h` and `h3_shaders.metal` hunks may only insert lines.
- New symbols may be referenced only from `h3_video_vae.c`.
- Every other vendored file is blob-equal to the incumbent.

This is feasible: the BF16 MPSGraph linear and SDPA entry points already exist, so the candidate adds only casts and
conversions. The manager's diff review adds one check: no numerics branch on prompt, seed, frame count or cell.

### Can a candidate pass A1 while changing DiT numerics?

**Verdict: not at a judged cell.** SHA-256 covers the full latent. A DiT change that does not reach the latent bits is
not a numerics change at that cell.

The residual risk is a change visible only at unjudged DiT shapes: for example, a shape-conditioned edit to a shared
function, such as `h3_gpu_sdpa`, which the DiT's K0 uses. The 243-frame production segment's DiT token count is not
judged. The insert-only rule closes this.

A1 still matters after the source check: `h3_shaders.metal` is compiled at run time from source, so its effect on the
DiT is measured, not argued.

### The extra 78.5-min p362 run

**Verdict: acceptable; it is needed for the C3-p362 dump anyway.**

**Simpler sound alternative (owner's call: it changes the seed tree).** Merge the hook, which is byte-identical, into
the lane tip before R2/R3. Then:
- R2 and R3 print digests at all 8 cells in judged runs, frames verified, twice;
- there is no separate digest run and no diag build for digests;
- the candidate's h3.c diff is empty, so h3.c leaves the allowed paths;
- the calibration's dumped latents can be checked against R2's digests.

A source-only alternative with no hook is *not* sound enough. It argues rather than measures, because the GPU and
shader files are shared with the DiT.

## f. Interaction with the admission machinery

### Conflicts and gaps that block wiring or Q

1. **OBJECTIVE §Acceptance.** ADMITTED requires "every run byte-identical (from G on: or passing Layer O)". G stopped,
   and Layer O does not exist. The OBJECTIVE STOP rule then reads "byte-identical candidates only, and an early close".
   The owner's 2026-11-29 ruling must be recorded as an amendment to §Acceptance; §0 recording it in the rule is not
   enough.
2. **`gate_judge.py` is missing from §6.** The campaign gate requires `all_exact is True` (`gate_judge.py:133`), and
   "every candidate run … byte-identical" (297).
   - A `vae_numerics` ADMITTED row can never print GATE PASS, so the change can never be merged or qualified.
   - It must be changed in the same protected infra change as the judge.
3. **Incumbent and Q.**
   - `complete_admission_row` and `select_incumbent` (judge.py:321-347) require `all_exact`.
   - After a merge, the Q re-score of the tip is non-exact under the current Layer E, so it would be REJECTED. With no
     eligible incumbent it would be measured against stock.
   - The class must be bound to the admitted tree and carried by the merged tip. A `vae_numerics` ADMITTED row then
     counts as exact for incumbent selection and gate_judge.
   - Since the cap closes the campaign after Q, the capture need not be re-frozen. Say so explicitly: any later exact
     candidate would be compared against a capture the tip no longer reproduces.
4. **Noise order.** gate_judge rejects rows "judged under noise … not the current config's" (around line 299).
   - §6 must place "set noise.m4/noise.p362 from R3 (PLAN formula) and re-pin" between R2/R3 and the candidate's
     dispatch.
   - Otherwise the manager could choose when to set noise relative to the candidate's numbers.
5. **Cap enforcement and its edge cases.**
   - Make the cap mechanical: at most one *measured* `vae_numerics` admission row in the ledger.
   - A refusal before any measured run does not count.
   - An owner void for an infrastructure fault (`voided_trials`) allows exactly one re-run of the same commit.
   - Nothing else re-opens it.
6. **Calibration review.** OBJECTIVE §G requires that "the calibration report needs a fresh opus review" before
   wiring. §3's outcome goes straight to "wire the gate". Add a manager re-derivation from the raw outputs (as
   G-OUTCOME did) plus a fresh review.
7. **Existing layers.** Layer S (exit code, frame count, dimensions, suspicious stderr, footprint), the MPSGraph
   scratch check, escapes and swap stay in force. The ADMITTED reason string must stop saying "every run
   byte-identical".

### Things that would force a second admission

- A3 failing on a cell C3 never checked: edit 5.
- A2 failing because PCM drifts when frames change. No measurement exists, because every stage-1 run had identical
  video. The AAC encode runs in the same ffmpeg process as libx264 (`h3_ffmpeg.c:667-677`). V2 measures it at zero
  extra cost.
- Candidate nondeterminism. A6 / V4 catch it before the admission.
- **Power at p362, and a forecast.**
  - C_meas(p362) = 2.70% is optimistic: no casts or conversion are credited.
  - The PLAN allows noise.p362 up to 2% before a re-plan.
  - At noise.p362 ≈ 2%, a realistic ~2.1–2.4% gain (*inference*) is a coin flip for "p362 < −noise.p362". A
    NOT_SIGNIFICANT result closes the campaign while saying nothing about the numerics.
  - Hence the recommended precondition: after R3, dispatch only if C_meas(p362) ≥ 1.5 × noise.p362, i.e. noise.p362 ≤
    1.80%.
- **Guard fixed cost** (a candidate-design note, not a rule edit). F32→BF16 conversion of about 9 GiB of weights per
  run on the CPU would cost seconds on the 896×512 cells, where the decoder saving is about 2 s. Convert on the GPU, or
  through the judge's deterministic `prepare` artifacts.

### Fine as drafted

- Increments over the incumbent.
- The two-stage early stop: a non-exact run stops at once.
- No optional stopping, and the one-admission cap.

## g. Post-hoc freedoms

Every freedom must be pinned before calibration. The decode is deterministic, so a re-run cannot re-roll a number:
the only freedoms are choices.

| freedom | risk | pin |
|---|---|---|
| k2 optional | build k2 or not after seeing k1 | mandatory; K = k2 (edit 2) |
| decode-only → full-run fallback | small (changes cost, not numbers) | keep the 45-min box. All controls on one route per cell. Every fallback run passes A1 against the reference digest. Exceeding the task's GPU cap before every control is measured → void. |
| worst frame over sampled or all frames | sampling hides the worst | all frames, every cell, one pinned evaluator (edit 8) |
| n3 layer index | arbitrary, but it only lowers N | `decoder.transformer_blocks.18`, 0-based, skipped (edit 9) |
| missing control | dropping n1 *raises* N, which loosens B | V1: a missing control voids (edit 6) |
| a buggy or harsh positive | raises P, which loosens B | V5 FP32-class check on p1 (edit 6) |
| void re-run scope | change controls or statistics on the re-run | only dump/decode-only plumbing may change (edit 6) |
| candidate numerics drifting during milestone screens | tuning against the m4 bar | candidate ≡ k2, byte-identical m4 frames (edit 3) |
| tile plan edited by the candidate | free decode-function change | frozen (edit 3) |
| noise-setting time | chosen after the candidate is seen | R3 → set → re-pin → dispatch (edit 12) |
| A5 cell, "middle" frame, verdict authority | cherry-picking, subjectivity | mechanical cell, ⌊n/2⌋, blinded, owner decides (edit 13) |
| bar rounding | rounding up loosens | stored as computed, float64 (edit 8) |
| the calibration latent | which run's dump | the m4 full run whose frames equal the capture and whose digest equals the reference (edit 10) |
| reference digests | worker-produced | trusted full runs only (edit 10) |

## h. Verdict

**APPROVE WITH CHANGES.** Edits 1–14 are required before the freeze. Because edits 1, 2, 4 and 5 change the control
set, the probe and the conditions, the r2 text gets a diff-only confirmation read (not a full re-review) before it is
frozen. The recommendations are not blocking.

*Forecast (inference, for the record, not the decision).* With p2/p3 out, P is floor-bound. B is then the dB midpoint
between 60 dB and the mildest negative, most likely n1. The go/no-go turns on whether k2 sits at least half the
floor-to-n1 gap below n1. I cannot place either from the evidence on disk: no frame-level BF16 or int8-weight VAE number
exists.

---

## Appendix: replacement text

### §0, third bullet (the trade)

> - **The trade.** The measured ceilings (`runs/vae-decode-ceiling-a/RESULT.md` §0) are C_meas = 6.61% of m4 (C_peak
>   7.89%) and **2.70% of p362** (C_peak 3.22%). Both are optimistic: no casts, weight conversion or glue are
>   credited. The production episode is 5 × 362 + 1 × 243 frames at 1344×768, so the production-shape gain is at most
>   ≈ 2.7%. That is what is traded for giving up bit-exactness on the video frames.

### §2, A3 (statistic) and new A6

> - **A3, frame bar.** Per cell, with e_b as defined in §3 (Statistics), against the capture-pinned reference frames:
>   e_worst ≤ B_worst and e_med ≤ B_med. PSNR = 10·log10(255²/MSE) is reported alongside.
> - **A6, self-determinism.** Every candidate run of a cell, the warm-up included, has the same `frames_digest`.
>   Otherwise the trial is non-exact and REJECTED.
>
> In A4, replace "A1 ∧ A2 ∧ A3" with "A1 ∧ A2 ∧ A3 ∧ A6, with Layer S, the scratch, escape, footprint and swap rules
> unchanged".

### §2, A5

> - **A5, visual review (D6).** Runs after the admission trial, from that trial's retained frames.
>   - **Cells:** m4, p362, and the 22-frame cell with the highest candidate e_worst.
>   - **Frames:** first, middle (index ⌊n/2⌋), last, the worst-MSE frame, and a 2× crop of the worst 64×64 block.
>   - **Blinding:** each (candidate, capture) pair is shown blind, in random order. n2's frames at the same indices
>     are included as a detection check: a review that does not flag n2 is uninformative and goes to the owner as
>     such.
>   - **Authority:** the findings go to the owner, who alone decides the merge. If the owner withholds it, the trial
>     stands as ADMITTED-unmerged and the campaign closes. There is no retry.

### §3, validity (replaces "Zero floor (validity V0)")

> - **V0, zero floor:** as drafted. The latent is dumped from the m4 full run whose frames and PCM equal the capture
>   and whose digest equals the §4 reference.
> - **V1, completeness:** every control the rule uses is measured on every cell where it is used (m4: p1, n1–n3, k2;
>   C3 cells: n1–n3, k2). A missing control voids the rule. Exceeding the task's GPU cap before completion voids it.
> - **V2, PCM:** every control run's PCM is byte-identical to the capture.
> - **V3, dose:** e_b(n2) > e_b(n1) on m4, both bounds.
> - **V4, determinism:** k2 runs twice on m4, with byte-identical frames.
> - **V5, class:**
>   - p1's per-op rel-L2 against the incumbent FP32 op, at one real m4 tile, is ≤ 1e-5;
>   - k2's per-op rel-L2 at the same tile lies in [0.2%, 1.5%];
>   - n1's and n2's per-tensor weight rel-L2 is reported.
> - **A failed V voids the rule.** At most one re-run follows. It may change only the dump and decode-only plumbing,
>   never controls, cells, statistics, bars or budget. No go/no-go is applied on a void rule.
> - **A failed C closes.** The decode is deterministic, so a re-run cannot change a measured number.

### §3, controls table

> | id | change (video decoder only; gated on the decoder's own `h3_gpu`, no other module touched) | class | enters |
> |---|---|---|---|
> | p1 | The 145 MPSGraph-routed linears (36 × {to_qkv, to_out, ff.w1, ff.w2} + proj_out) on `h3_linear_f32_tiled` (FP32, sequential-k FMA from the bias; bit-identical by source to `h3_linear_f32`). The 36 SDPAs as an explicit FP32 MPSGraph matmul(Q, Kᵀ)·(1/8) → softMax(axis −1) → matmul(·, V). | positive | P |
> | n1 | The same 145 weight tensors, each per-tensor symmetric int8: s = amax/127, q = clamp(rne(w/s), −127, 127), w′ = q·s in FP32. Biases, post_quant_conv and x_embedder unchanged. FP32 compute. | negative | N |
> | n2 | As n1 with s = amax/7 and clamp ±7. | negative | N |
> | n3 | `decoder.transformer_blocks.18` (0-based) skipped: `run_block` not called, `hidden` passes unchanged. | negative | N |
> | k2 | **Candidate numerics, real**, written in the production graph topology:<br>– the same 145 linears via `h3_gpu_linear_mps(…, MPSDataTypeBFloat16)`, with BF16 weights and biases (RNE from F32);<br>– the 36 SDPAs via `h3_gpu_sdpa_bf16`;<br>– activations cast RNE to BF16 at each linear and SDPA input, outputs cast back to FP32;<br>– residual stream, norms, QK-norm/RoPE, SwiGLU and scale-add in FP32;<br>– tile plan, normalization, RoPE tables, stitching and temporal blend unchanged.<br>Mandatory. Time box 120 min wall. If not built, the outcome is "not established" and the route closes. | probe | K |
> | k1 | Emulated: the operands and outputs of the same 145 linears and 36 SDPAs (Q, K, V and the output) rounded RNE to BF16, FP32 compute. | probe | reported |
> | p2, p3 | `H3_VAE_TILE_PIXELS` = 288 / 256: an alternative decode (attention context, tile-normalized RoPE phase, seams). 288 is the default at 896×512, so p2 is a no-op on five guard cells. | context | reported |

### §3, statistics

> For control c and bound b ∈ {worst, med}, on a cell:
> - **MSE_f** = mean over H×W×3 of (u8_c − u8_ref)², in float64. u8_c is the engine's own PPM output. u8_ref is the
>   reference-store PPM, verified against its capture pin (as `layer_n_metrics.verified_reference` does).
> - **e_worst** = max over every frame f of MSE_f. **e_med** = the median of {MSE_f}, the mean of the two middle
>   values for an even count.
> - The calibration and the judge's A3 call the same pinned evaluator. Bars are stored as computed, in float64, and
>   never rounded.
> - **P_b** = max(e_b(p1), F), with F = 255²·10⁻⁶ = 0.065025 (60 dB, ≈ the 8-bit output's own quantization noise of
>   1/12 LSB² = 58.9 dB). The unfloored e_b(p1) is reported.
> - **N_b** = min over {n1, n2, n3} of e_b. **K_b** = e_b(k2).

### §3, conditions

> - **C1, separation, on m4, both bounds:** N_b ≥ 100·P_b.
>   - 100× in MSE is 20 dB, or 10× in RMS-error amplitude.
>   - Units: the OBJECTIVE §G 3× and M4's ≥ 1069× are amplitude ratios, i.e. 9× and ≈ 1.1·10⁶× (60.6 dB) in MSE.
>   - A ratio of M4's size cannot be reached against a 60 dB floor.
>   - The owner adopts 20 dB as "the same clarity" for this gate.
>   - [If the owner keeps 10×: "10× in MSE is 3.16× in amplitude, equal to the OBJECTIVE minimum".]
> - **C2, on m4, both bounds:** K_b ≤ B_b = √(P_b·N_b). These are the pre-registered bars.
> - **C3, transfer with the m4 bars, on every cell A3 will judge, both bounds:** K_b ≤ B_b and N_b ≥ B_b.
>   - Cells: s1-establish, s2-conflict, s3-intervene, s4-water, s5-realize, s6-night and p4-water-362.
>   - p362 runs decode-only on the latent dumped by the §4 p362 run, after the owner's p362 freeze and before any
>     candidate is dispatched.
> - **Outcome:**
>   - V0–V5 ∧ C1 ∧ C2 ∧ C3 → the manager re-derives every quantity from the raw outputs; then a fresh opus review of
>     the calibration result; then §6.
>   - A failed V → void (above).
>   - Anything else → close as stopped_incomplete, as drafted.

### §4

> Reference digests are produced only by the manager, from the pinned incumbent+hook build, in **full** runs whose
> frames and PCM are byte-identical to the frozen capture in the same run. Never from decode-only runs, and never from
> a worker's report.
> - **Cells:** m4-water-107, the six 22-frame cells, and p4-water-362.
> - **p362:** one 78.5-min run after the owner's freeze. Its frames and PCM must equal the frozen p362 capture, and
>   its dumped latent feeds C3-p362.
> - **Storage:** frozen into the judge config with the bars, as drafted.

### §5

> - **Placement:** one site in h3.c, between `if (progress.cancelled) goto cleanup;` after `h3_dit_free`
>   (h3.c:1956) and `h3_progress_emit(&progress, "audio VAE", 0, 7);` (1957). The audio decoder runs before the video
>   decoder, and `audio` is freed before the video call. This is the only point where both latents exist unchanged.
> - **Behaviour:** CommonCrypto `CC_SHA256` over the raw bytes of `video[0..video_count)` and
>   `audio[0..audio_count)`. Print exactly one line: `h3 latent: video=<64 hex> n=<video_count> audio=<64 hex>
>   n=<audio_count>`. No other change, and no build change.
> - **Judge:**
>   - exactly one line per candidate run matching `^h3 latent: video=[0-9a-f]{64} n=\d+ audio=[0-9a-f]{64} n=\d+$`;
>   - zero lines, two or more, or any field unequal to the reference → non-exact.
> - **Candidate:**
>   - h3.c equals the pinned incumbent+hook blob (sha256 in the judge config);
>   - the literal `h3 latent` appears nowhere else in the vendored tree;
>   - `h3_gpu.m`, `h3_gpu.h` and `h3_shaders.metal` hunks only insert lines, and new symbols are referenced only from
>     `h3_video_vae.c`;
>   - every other vendored file is blob-equal to the incumbent.
>   - The judge refuses any violation.
> - **Manager diff review:** also confirms no numerics branch on prompt, seed, frame count, chunk count or cell.

### §6

> 1. **Owner:** the p362 freeze lands. OBJECTIVE §Acceptance is amended: "every run byte-identical, or, for the one
>    declared `vae_numerics` candidate and the tip it is merged into, A1–A3 and A6 of VAE-GATE-RULE-20261129".
> 2. **Calibration:** on m4 and the six 22-frame cells; then the p362 digest/dump run and C3-p362; then
>    re-derivation and a fresh review (§3, Outcome).
> 3. **One protected infra change** (fresh opus review, re-pin, restart), to the judge **and** `gate_judge.py`:
>    - the `vae_numerics` class (A1–A3, A6), with the frozen digests and bars;
>    - the §5 enforcement;
>    - a `vae_numerics` ADMITTED row counts as exact for `complete_admission_row`, `select_incumbent` and gate_judge,
>      and the merged tip's re-scores are judged under the class;
>    - the cap: at most one measured `vae_numerics` admission row. A refusal before any measured run does not count.
>      An owner void for an infrastructure fault permits one re-run of the same commit.
> 4. **R2/R3** lane-tip re-scores (the A/A). Set noise.m4 and noise.p362 by the PLAN formula and re-pin. The candidate
>    is judged only under that noise.
> 5. *(recommended)* If C_meas(p362) < 1.5 × noise.p362, close without dispatch.
> 6. **One candidate task** (≡ k2, milestone screens only). Before the admission request: the manager confirms its
>    latest m4 milestone frames are byte-identical to k2's decode-only m4 frames, and reviews the diff.
> 7. **One admission trial.** ADMITTED → A5 → the owner's merge decision → Q (the complete re-score of the tip under the
>    class, which is also the stage-end anchor). Anything else → close as stopped_incomplete, with no tuning and no
>    retry.
> 8. After a `vae_numerics` merge no further candidate is admissible (the cap), so the Layer E capture is not
>    re-frozen.

---

## r2 diff check (2026-11-29, diff-only, against this review)

**Result: six text edits remain (E1–E6). Once they are applied verbatim, r2 is approved without another read.**

**What r2 gets right:**
- Required edits 1–14 are all present, and the wording is correct. Most of it is the Appendix text verbatim, and the
  split of the controls table loses no content.
- The four manager choices are sound:
  - C1 = 100×, with the units stated;
  - §6.5 adopted as a rule step;
  - the frozen-digest A1 kept, which is sound as drafted; the lane-hook alternative was optional;
  - the table split.

**The remaining edits** close two outcome gaps and three post-hoc freedoms.

- **E1. A void has no terminal state, and k2 is in two branches at once.** V1 voids on a missing control, but the k2
  bullet says that if k2 is not built the route closes. There is also no outcome for a re-run that fails again. Edit
  as follows:
  - In V1, change "A missing control voids the rule" to "A missing control voids the rule (k2 excepted, see k2)".
  - At the end of the "After a failed V" paragraph, add: "If the re-run also fails a V, close as stopped_incomplete
    (instrument not established). A k2 that is not built inside its time box is not a V failure: it closes at once."
- **E2. V0 pins latent provenance for m4 only, and the fallback has no A1 check.**
  - Replace V0's first bullet with: "Each cell's latent is dumped from that cell's full run whose frames and PCM equal
    the capture and whose digest line is the §4 reference. For p362 this is the §4 p362 run; if its frames or PCM
    differ from the frozen p362 capture, that is a failed V0."
  - Add to the fallback sentence: "In the fallback, every control run prints the §5 line and its fields must equal the
    §4 reference, else a failed V0; all controls on a cell use the same route."
- **E3. The re-derivation and the fresh review have no stated authority**, so either could act as a veto after the
  data are seen. Add to Outcome: "The rule is applied to the manager's re-derived numbers. The fresh review can only
  find an instrument defect (handled as a failed V) or an arithmetic error (corrected, and the rule re-applied). It
  cannot change controls, cells, statistics, bars or conditions."
- **E4. §6.6 states no consequence when the frames differ.** Add: "If the frames are not byte-identical, the candidate
  is not submitted. If the candidate task ends without a match, close as stopped_incomplete; no admission is spent."
- **E5. §6.4 inherits the PLAN's open-ended "re-plan" triggers.** That would allow repeating the A/A until the noise
  comes out lower, and step 5's input is not pinned. Add to §6.4–6.5:
  - "R3 runs once and is not repeated to lower noise. If a PLAN re-plan trigger fires (noise.m4 > 3%, noise.p362 > 2%,
    or the order effect), close without dispatch."
  - "Step 5 uses C_meas(p362) = 2.696% (RESULT §0), not a re-measurement. It closes if and only if noise.p362 >
    1.797%."
- **E6. C1 says "reported to the owner" without saying when.** Replace it with "reported to the owner before the
  freeze commit; after the freeze it does not change."
