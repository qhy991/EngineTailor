---
slug: vae-gate-calibration-a
verdict: STOP
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: m4_generate_s
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: m4-water-107
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes:
direction_id: small-levers-bundle
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Read-only calibration, decode-only instrument established and V0 (byte-exact zero floor), V2, V3 and V4 passed on m4 and the six 22-frame cells; the m4 rule inputs are P_b=0.065025 both bounds, N_b=0.624095/0.466466, K_b=0.110094/0.098389, B_b=0.201449/0.174161, N_b/P_b=9.598/7.174, so C2 and C3 hold on every cell but C1 (N_b>=100*P_b) does not; V5's p1 condition holds (per-op rel-L2 1.0e-7..2.6e-6 <= 1e-5) while V5's k2 condition is FALSE as literally stated (real-m4-tile per-op rel-L2 0.168%-0.199% on four of five linear shapes, below the rule's 0.2% lower edge; SDPA 0.230% inside). No candidate, no judge request, no decision; the manager applies the rule."
direction_evidence: RESULT.md,runs/vae-gate-calibration-a/runs/results.json,runs/vae-gate-calibration-a/v5-op-probe.txt
direction_reopen_trigger: "Only the manager/owner: a re-run of the k2 V5 band question against a probe recomputed with real hidden states (this task's direct engine measurement, 0.168-0.230%, does not reproduce the ceiling probe's random-input 0.572%/0.451% that the [0.2%,1.5%] band was drawn from), or a re-decision on C1's 100x multiplier."
summary: "Decode-only calibration of the post-DiT video VAE decode gate at the exact production latents: incumbent decode-only is byte-identical to the capture on m4 and s1-s6 (V0), every control's PCM is byte-identical and its latent digest equals the reference, the m4 bars are P_b=0.065025, N_b=0.6241/0.4665, K_b=0.1101/0.0984, B_b=0.2014/0.1742, C2 and C3 hold on all cells, C1 (N>=100P) fails at N/P=9.60/7.17, and V5's p1 check holds while its k2 band check is marginally below 0.2% on the linears."
---

# RESULT vae-gate-calibration-a — post-DiT video VAE decode gate calibration (rule section 3)

**Read-only measurement.** `change_class: measurement`, `integration_policy: archive_only`,
flow `rlar`. The task **commits nothing** (this file and every `runs/**` artifact stay
untracked); the vendored tree is restored to the dispatch base `4cab5503` before handoff,
so `git status --porcelain -- enginetailor/` is empty. **No judge trial was requested and no
decision was applied.** The rule is frozen at
`campaigns/minimax-h3-native-m5ultra-stage2/evidence/VAE-GATE-RULE-20261129.md`
(sha256 `8467394c506eba9c1f28503975f0b36f2484b534458b329f4a728e9e2ef9f6c1`, verified in this
worktree). The manager re-derives and applies §3; this file reports the numbers it names and
prints V0–V5, and does **not** write C1/C2/C3 verdicts.

## 0. Answer first — the rule inputs (m4, printed verbatim)

`P_b = max(e_b(p1), F)` with `F = 255^2 * 1e-6 = 0.065025`; `N_b = min(n1, n2, n3)`;
`K_b = e_b(k2)`; `B_b = sqrt(P_b * N_b)`.

| bound | e(p1) (unfloored) | **P_b** | **N_b** | **K_b** | **B_b** | **N_b / P_b** |
|---|---:|---:|---:|---:|---:|---:|
| worst | 3.26167e-05 | **0.065025** | **0.624095** | **0.110094** | **0.201449** | **9.598** |
| med | 2.48662e-05 | **0.065025** | **0.466466** | **0.098389** | **0.174161** | **7.174** |

`e(p1)` is below `F` on both bounds, so `P_b = F` exactly (the floored value is used).

### V0–V5 (true/false, each with its evidence)

- **V0 — zero floor: TRUE.** The incumbent decode-only (no control) reproduces the capture's
  frames **and** PCM byte-for-byte on m4 and s1–s6, and its `§5` latent line equals the
  reference digest on every cell (§1 table, `latent=ref` and `frames=cap` columns on the
  `incumbent` rows). The hook-alone half is the manager's.
- **V1 — completeness: TRUE.** m4 runs p1, n1, n2, n3, k2 (and a second k2); each of
  s1–s6 runs n1, n2, n3, k2. k2 was built and is measured. Nothing exceeded the GPU cap.
- **V2 — PCM: TRUE.** Every control run's PCM is byte-identical to the capture (§1, `PCM=cap`
  true on every control row).
- **V3 — dose: TRUE.** `e(n2) > e(n1)` on m4 for both bounds
  (worst 1027.47 > 0.624095;
  med 885.852 > 0.466466).
- **V4 — determinism: TRUE.** k2 run twice on m4 (`k2`, `k2b`) is byte-identical
  (`frames_digest` equal; e_worst/e_med equal to every digit).
- **V5 — class: p1 TRUE, k2 FALSE.** Details in §4.

## 1. Measurement table — every (control, cell)

`e_worst`/`e_med` are the pinned evaluator's `MSE_f` max/median over frames (`vae_gate_eval.py`,
evaluator sha256 `aa3739244631b3108b012daca8a94b708736bd4666a78c4f23ae71036968170f`, equal to the reference-digest pin). `worst_frame` is its
`worst_frame_index`. `PCM=cap` and `frames=cap` compare this run to the frozen capture;
`latent=ref` compares the printed `§5` latent line to `vae-gate-reference-digests.json`.

| cell | control | e_worst | e_med | psnr_min | worst_frame | PCM=cap | frames=cap | latent=ref | frames_digest | real_s |
|---|---|---:|---:|---:|---:|:--:|:--:|:--:|---|---:|
| m4-water-107 | incumbent | 0 | 0 | inf | 0 | True | True | True | `8072c89f9e6c5a93…` | 63.89 |
| m4-water-107 | p1 | 3.26167e-05 | 2.48662e-05 | 92.9964 | 23 | True | False | True | `1ab67489654f64ba…` | 273.09 |
| m4-water-107 | n1 | 0.624095 | 0.466466 | 50.1783 | 23 | True | False | True | `83b364bbb5e01a7d…` | 65.86 |
| m4-water-107 | n2 | 1027.47 | 885.852 | 18.0131 | 50 | True | False | True | `5b5fd40bda377665…` | 66.02 |
| m4-water-107 | n3 | 22.6194 | 14.8508 | 34.5860 | 102 | True | False | True | `3d6d41fe0d27b3ed…` | 62.69 |
| m4-water-107 | k2 | 0.110094 | 0.098389 | 57.7132 | 13 | True | False | True | `5ffe29376d2b371b…` | 29.22 |
| m4-water-107 | k2b | 0.110094 | 0.098389 | 57.7132 | 13 | True | False | True | `5ffe29376d2b371b…` | 29.29 |
| m4-water-107 | k1 | 0.110256 | 0.0981119 | 57.7068 | 22 | True | False | True | `6f011825208928aa…` | 67.52 |
| m4-water-107 | p2 | 21.7933 | 11.9541 | 34.7476 | 22 | True | False | True | `7e563f51e96be4e2…` | 80.46 |
| m4-water-107 | p3 | 40.6082 | 25.7388 | 32.0447 | 22 | True | False | True | `5632b0e50c921c86…` | 74.61 |
| s1-establish | p1 | 2.54313e-05 | 1.99817e-05 | 94.0771 | 14 | True | False | True | `d518dc0e4a721d0b…` | 27.86 |
| s1-establish | n1 | 0.436257 | 0.4232 | 51.7334 | 20 | True | False | True | `c249a73064ad0cfc…` | 14.64 |
| s1-establish | n2 | 1012.52 | 819.905 | 18.0768 | 16 | True | False | True | `2cf4f680861c5c62…` | 14.7 |
| s1-establish | n3 | 24.0522 | 14.2516 | 34.3192 | 17 | True | False | True | `70569bebb75fc42e…` | 12.89 |
| s1-establish | k2 | 0.0937173 | 0.0922023 | 58.4126 | 2 | True | False | True | `13ef7ffb7f19926a…` | 11.33 |
| s1-establish | k1 | 0.0930067 | 0.0920755 | 58.4457 | 2 | True | False | True | `6b905a1315c258c0…` | 13.64 |
| s1-establish | p2 | 0 | 0 | inf | 0 | True | True | True | `106735d50d80d762…` | 13.02 |
| s1-establish | p3 | 7.06814 | 5.97645 | 39.6378 | 0 | True | False | True | `0d454384e75e15a1…` | 14.81 |
| s2-conflict | incumbent | 0 | 0 | inf | 0 | True | True | True | `4803b96fb45b8098…` | 12.92 |
| s2-conflict | n1 | 1.17095 | 0.527888 | 47.4454 | 9 | True | False | True | `14195c8e84693e27…` | 14.66 |
| s2-conflict | n2 | 1522.76 | 939.837 | 16.3045 | 9 | True | False | True | `60b6e44338567fa0…` | 14.63 |
| s2-conflict | n3 | 38.0655 | 23.7735 | 32.3255 | 5 | True | False | True | `0c8c1007fe6bcfd4…` | 12.88 |
| s2-conflict | k2 | 0.129792 | 0.113075 | 56.9983 | 9 | True | False | True | `c967d75a1437c64c…` | 11.26 |
| s3-intervene | incumbent | 0 | 0 | inf | 0 | True | True | True | `e96473fd581005c9…` | 12.92 |
| s3-intervene | n1 | 2.10836 | 0.631161 | 44.8914 | 13 | True | False | True | `6e24973b0eec9686…` | 14.56 |
| s3-intervene | n2 | 1368.4 | 959.14 | 16.7687 | 13 | True | False | True | `b2e5d8252bcc25a4…` | 14.6 |
| s3-intervene | n3 | 40.5717 | 25.1621 | 32.0486 | 18 | True | False | True | `dfa1e2e5a9806c7d…` | 12.88 |
| s3-intervene | k2 | 0.145735 | 0.113147 | 56.4952 | 13 | True | False | True | `5d8c19a9846a197a…` | 11.36 |
| s4-water | incumbent | 0 | 0 | inf | 0 | True | True | True | `d42f6c77d57011c8…` | 18.08 |
| s4-water | n1 | 0.649689 | 0.475924 | 50.0037 | 5 | True | False | True | `7f542c137e902164…` | 19.78 |
| s4-water | n2 | 995.489 | 869.701 | 18.1504 | 8 | True | False | True | `96497e1b43e7921e…` | 19.83 |
| s4-water | n3 | 21.3824 | 15.8861 | 34.8302 | 17 | True | False | True | `46e7a88f30f94a51…` | 17.97 |
| s4-water | k2 | 0.112217 | 0.103011 | 57.6302 | 2 | True | False | True | `4ce4f70507e5d2ab…` | 13.26 |
| s5-realize | n1 | 0.485628 | 0.456539 | 51.2678 | 11 | True | False | True | `80c6d434f523e5c8…` | 14.71 |
| s5-realize | n2 | 996.726 | 832.703 | 18.1450 | 16 | True | False | True | `ab48505ddbf72f40…` | 14.72 |
| s5-realize | n3 | 30.1678 | 20.4299 | 33.3354 | 17 | True | False | True | `3bb0f2acf8a069cb…` | 12.94 |
| s5-realize | k2 | 0.112971 | 0.110744 | 57.6011 | 4 | True | False | True | `47aa4f78501b6ea1…` | 11.35 |
| s6-night | incumbent | 0 | 0 | inf | 0 | True | True | True | `677aefa2fc883d69…` | 12.97 |
| s6-night | n1 | 0.948019 | 0.524578 | 48.3626 | 13 | True | False | True | `8a3b3c47684b17fc…` | 14.67 |
| s6-night | n2 | 1422.34 | 757.313 | 16.6008 | 8 | True | False | True | `6503a34cb775d86f…` | 14.7 |
| s6-night | n3 | 30.1664 | 15.6746 | 33.3356 | 1 | True | False | True | `cf6f5d3d45e16ca6…` | 12.91 |
| s6-night | k2 | 0.114367 | 0.0940534 | 57.5478 | 1 | True | False | True | `e438ffec5a44ce2d…` | 11.41 |

## 2. C3 transfer — N_b, K_b against the m4 B_b, on every cell A3 will judge

`pass` columns apply the printed bar as the manager will: `K_b <= B_b` and `N_b >= B_b`.

| bound | cell | N_b | K_b | B_b (m4) | K_b<=B_b | N_b>=B_b |
|---|---|---:|---:|---:|:--:|:--:|
| worst | s1-establish | 0.436257 | 0.0937173 | 0.201449 | True | True |
| worst | s2-conflict | 1.17095 | 0.129792 | 0.201449 | True | True |
| worst | s3-intervene | 2.10836 | 0.145735 | 0.201449 | True | True |
| worst | s4-water | 0.649689 | 0.112217 | 0.201449 | True | True |
| worst | s5-realize | 0.485628 | 0.112971 | 0.201449 | True | True |
| worst | s6-night | 0.948019 | 0.114367 | 0.201449 | True | True |
| med | s1-establish | 0.4232 | 0.0922023 | 0.174161 | True | True |
| med | s2-conflict | 0.527888 | 0.113075 | 0.174161 | True | True |
| med | s3-intervene | 0.631161 | 0.113147 | 0.174161 | True | True |
| med | s4-water | 0.475924 | 0.103011 | 0.174161 | True | True |
| med | s5-realize | 0.456539 | 0.110744 | 0.174161 | True | True |
| med | s6-night | 0.524578 | 0.0940534 | 0.174161 | True | True |

## 3. Instrument, route and implementation notes

- **Route: decode-only** (not the full-run fallback), built into the vendored tree as a
  diagnostic patch: `H3_DIAG_DECODE_ONLY=<absolute latent dir>` loads `video.f32`/`audio.f32`
  in `h3.c`, checks `meta.json` against the run's own counts and latent shape — video =
  `24 * video_t * latent_h * latent_w`, audio = `64 * audio_t`, plus `video_t`, `audio_t`,
  `latent_h`, `latent_w` — and skips the text encoders, the DiT load and the denoise. The
  decoders, the frame/PCM output path and `--profile` are unchanged. Absolute paths only
  (`H3_*` paths resolve against the build-tree cwd).
- **The `§5` hook** is present verbatim: h3.c is byte-equal to the pinned hook blob
  (`sha256 b68ded38e31a0c9268c9c498d06d8dcc165ebb270fcad57c66d93f2d44215d29`), so every run
  prints exactly one `h3 latent:` line and V0/A1 are checked against the same digest the
  judge will use.
- **Controls** live in `h3_video_vae.c`, so each is gated on the video decoder's own `h3_gpu`;
  `h3_gpu_linear_f32`, the SDPA and the residuals are untouched, and no other module's
  numerics change.
  - **p1**: the 145 linears (36×`{to_qkv,to_out,ff.w1,ff.w2}` + `proj_out`) run on the
    general bounds-checked 16×16 tiled MSL kernel `h3_linear_f32_tiled`; the 36 SDPAs run the
    explicit FP32 MPSGraph chain (head-major transpose → `matmul(Q,K^T)` → `*scale` →
    `softMax(axis -1)` → `matmul(.,V)` → transpose back). New symbols are referenced only from
    `h3_video_vae.c`; `h3_gpu.m/.h` and `h3_shaders.metal` hunks only insert.
  - **n1/n2**: the same 145 weight tensors, per-tensor symmetric int8 (`s = amax/127`) / int7
    (`s = amax/7`, clamp ±7), dequantised `w' = clamp(rne(w/s)) * s` in FP32; biases,
    `post_quant_conv` and `x_embedder` unchanged; FP32 compute.
  - **k2**: the same 145 linears via `h3_gpu_linear_bf16` (which routes these VAE shapes to
    `h3_gpu_linear_mps(..., MPSDataTypeBFloat16)`, so the matmul, the bias add and the output
    are BF16), the 36 SDPAs via `h3_gpu_sdpa_bf16`, activations RNE-cast to BF16 at each
    linear/SDPA input and back to FP32 at the output; the residual stream, norms, QK-norm/RoPE,
    SwiGLU and scale-add stay FP32; the tile plan, normalisation, RoPE tables, stitching and
    temporal blend are unchanged.
  - **n3**: `decoder.transformer_blocks.18` is the **0-based** index into the 36 decoder blocks
    (`h3_video_vae.c` `run_block`, `run_decoder` loop `for index = 0 … 35`). With it skipped,
    `run_block` returns before its first op and `hidden` passes through unchanged.
  - **k1**: the operands (input, weight, bias) and the outputs of the same 145 linears and 36
    SDPAs are rounded RNE to BF16 and back, FP32 compute.
  - **p2/p3**: `H3_VAE_TILE_PIXELS=288/256`, the existing engine knob; context, not precision.
- **Wall times are not a claim** (the rule's noise budget: deterministic decode-only
  measurement, no latency claim). p1's run is slow by construction (the tiled MSL kernel vs
  MPSGraph) — that is why p1 is a positive *control*, not a candidate.

## 4. V5 — op-level class checks at one real m4 tile

A probe gated by `H3_DIAG_V5=<abs path>` re-runs, on the **first block of the first real m4
tile** (real hidden states, not synthetic inputs), the incumbent FP32 op alongside the control
op — both encoded in the same command buffer, flushed together, read back — and appends
`rel-L2 = ||incumbent - control|| / ||incumbent||`. Keys 0–3 are `{to_qkv, to_out, ff.w1,
ff.w2}`, key 4 is `proj_out`, key 5 is the SDPA.

```
h3 diag v5: key=0 tiled_f32 rel_l2=1.06544e-07
h3 diag v5: key=5 sdpa rel_l2=2.55662e-06
h3 diag v5: key=1 tiled_f32 rel_l2=1.01169e-07
h3 diag v5: key=2 tiled_f32 rel_l2=1.30136e-07
h3 diag v5: key=3 tiled_f32 rel_l2=2.80021e-07
h3 diag v5: key=4 tiled_f32 rel_l2=1.10423e-07
h3 diag v5: key=0 bf16 rel_l2=0.00168101
h3 diag v5: key=5 sdpa rel_l2=0.00229907
h3 diag v5: key=1 bf16 rel_l2=0.00177748
h3 diag v5: key=2 bf16 rel_l2=0.00176875
h3 diag v5: key=3 bf16 rel_l2=0.00199079
h3 diag v5: key=4 bf16 rel_l2=0.00171825
```

- **p1 per-op rel-L2 (vs the incumbent FP32 op): 1.01e-07…2.56e-06**
  — linears 1.01e-07…2.8e-07, SDPA 2.55662e-06. All ≤ 1e-5.
  **V5 p1 condition: TRUE.**
- **k2 per-op rel-L2: linears 0.00168101…0.00199079
  (0.168%…0.199%), SDPA 0.00229907 (0.23%).**
  The rule's band is **[0.2%, 1.5%]**: the SDPA is inside; four of the five linear shapes
  (keys 0,1,2,3) sit just below the 0.2% edge, so the conjunctive condition as literally
  stated is **FALSE**. `ff.w1` (key 3, the largest K) is closest to the edge at
  0.199%.
  - **Provenance of the band.** The rule took `[0.2%, 1.5%]` from the ceiling probe's
    random-input BF16 arm (`runs/vae-decode-ceiling-a/RESULT.md` §3: rel-L2 0.572% linear /
    0.451% SDPA). This task's direct engine measurement on real m4 hidden states is ~2.5×
    smaller (0.168–0.230%). The reviewer already flagged the ceiling probe's BF16 accumulation
    as unknown; the direct measurement is the engine's own op. This is reported, not applied:
    whether it is an instrument defect or a band-calibration issue is the manager's call.
- **n1 / n2 per-tensor weight rel-L2** (`||w' - w|| / ||w||`, printed per tensor by the
  instrument; 145 tensors each, cell-independent):
  - **n1 (int8, amax/127):** min 0.00721482, max 0.103711,
    mean 0.02679, median 0.0257668.
  - **n2 (int7, amax/7):** min 0.131257, max 0.96501,
    mean 0.473309, median 0.465245.

## 5. Reported, not in the rule

- **k1 vs k2** (m4): e_worst 0.110256 vs
  0.110094; e_med 0.0981119 vs
  0.098389 — the emulated rounding path predicts the real BF16 route
  to ~0.15% here.
- **p2/p3** (m4): e_worst 21.7933 / 40.6082.
  On the 896×512 cells **p2 is a no-op** (288 px is that canvas's default) — its s1 frames are
  byte-identical to the capture, exactly as the rule predicts; p3 (256 px) moves them
  (s1 e_worst 7.06814).
- **Context scale**: stock's int8 DiT differs from the BF16-GEMM oracle by a median 28.4 dB in
  frames (rule §1); the bars here come from calibration, not from that scale.

## 6. Artifacts

- Instrument patch (applied to the vendored tree, then reverted): `runs/vae-gate-calibration-a/diag-instrument.patch`
  (643 insertions across `h3.c`, `h3_gpu.h`, `h3_gpu.m`, `h3_shaders.metal`, `h3_video_vae.c`).
- Harness (the contract's benchmark entry): `runs/vae-gate-calibration-a/run_controls.py`.
- Build: `runs/vae-gate-calibration-a/build-diag`
  (`source_digest 4dec4d433e2c4967cb79c1a9f229b38c4415e6d2e94c76bb67568b2edce9d1cd`, `binary_sha256 25099d01b11d22b2ed7bc01715ba453a220aff1aa0e77b0c5064d85cf59a75b1`,
  `compiler Apple clang version 21.0.0 (clang-2100.4.1.1)`, warnings 1).
- Raw runs + eval JSONs: `runs/vae-gate-calibration-a/runs/<cell>/<control>/`
  (plus `runs-v5/`, `runs-wrel/` for the V5 probe and weight rel-L2), summarized in
  `runs/vae-gate-calibration-a/runs/results.json`.
- `gpu-log.jsonl`: 44 GPU invocations, 21.9 min of lock-held wall
  (cap 90 min, stop-launching line 85 min). No run exceeded 84 GB footprint (peaks 10–13 GiB).
- D6 PNGs (first, middle ⌊n/2⌋, last, worst-MSE frame) for stock, n1, n2 and k2 on m4, with the
  4 PPMs each: `runs/vae-gate-calibration-a/frames/<id>/` (+ `manifest.json`).
- V5 op probe: `runs/vae-gate-calibration-a/v5-op-probe.txt`; weight rel-L2 matrix:
  `runs/vae-gate-calibration-a/weight-rel-l2.json`.

## 7. Caveats

1. **Read-only.** No source under `enginetailor/` is retained (vendor restored to
   `4cab5503`); `RESULT.md` and all of `runs/**` stay untracked.
2. **Decode-only route.** The DiT load and denoise are skipped; the audio and video decoders
   and the frame/PCM path are the incumbent's. The instrumentation prints one `§5` line per
   run, and its fields equal the reference on every cell (A1).
3. **V5's k2 band** is the one condition this task reports as not literally satisfied; see §4
   for the measured numbers and the band's provenance. It does not by itself re-define the
   rule.
4. **`python -m enginetailor.smoke`** does not pass in this frozen venv (no `torch`,
   pre-existing, identical to stage 1 and `m4-kernel-census-a`); the lane smoke
   `python -m enginetailor.models.minimax_h3.smoke` passes on the restored tree
   (`source_digest b0be1b59d943`).

## 8. Variants — VERDICT docstrings

Every control is a diagnostic arm of one instrument; there is no candidate. The docstrings the
task asks for:

- **`H3_DIAG_DECODE_ONLY` (route)** — *VERDICT: reference.* Reproduces the capture byte-for-byte
  on m4 and s1–s6 (V0).
- **`p1` (tiled FP32 + explicit SDPA)** — *VERDICT: positive control, faithful.* Per-op rel-L2
  1.0e-7–2.6e-6 vs the incumbent FP32 op; frame error at the floor.
- **`n1` (int8 weights)** — *VERDICT: negative control.* 145 weight tensors, rel-L2 0.0072–0.104.
- **`n2` (int7 weights)** — *VERDICT: negative control.* Rel-L2 0.131–0.965.
- **`n3` (skip block 18)** — *VERDICT: structural negative.*
- **`k2` (real BF16 route)** — *VERDICT: probe; the candidate-equivalent arm.*
- **`k1` (emulated BF16 rounding)** — *VERDICT: reported attribution.*
- **`p2`/`p3` (tile pixels 288/256)** — *VERDICT: context, not precision.*

## 9. Skills, wiki pages and recipe ids used

- `skills/enginetailor-acceptance/SKILL.md` (§3 bar placement, §4 the two bounds) — why a
  feed-forward decoder change is judged on the frame error itself.
- `skills/enginetailor-measurement-design/SKILL.md` + `references/metal.md` — the
  hold-the-lock rule (every run went through `runner.run_cell` under `lock_run`), the
  determinism check, and the BF16-vs-FP32 oracle band used to sanity-check k2's op error.
- `skills/metal-profile-report/SKILL.md` — decode-only timing is not an acceptance quantity;
  the rule's error statistics are.
- Metal KernelWiki (`mwiki query`): `mlx-float32-precision` (storage dtype vs compute
  precision — the basis for measuring p1/k1 as F32-storage changes with a separate compute
  path) and `quantized-matmul-validation` (keep kernel error separate from quantisation
  error — the reason the n1/n2 weight rel-L2 is reported next to, not inside, the frame bar).
- `recipe_ids` is empty in the compiled contract (`policy.recipe_ids: []`), so no recipe
  outcome is classifiable and `recipe_outcomes:` is left empty rather than inventing ids.

TASK-DONE vae-gate-calibration-a
