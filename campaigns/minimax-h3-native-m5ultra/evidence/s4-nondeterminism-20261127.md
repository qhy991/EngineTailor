# s4-water nondeterminism since the fl2va VAE-encode overlap (manager, 2026-11-27T21:00Z)

Data: judge receipts and run records, `~/Research/minimax-h3-judge/trials/*/runs/s4-water/*`.

| trial | candidate | extra concurrency beyond the tip | s4 candidate runs exact | non-exact outputs (frames / PCM) |
|---|---|---|---:|---|
| 4, 6–12 (8 trials) | pre-overlap tips | various, none during denoise | 16/16 | — |
| 13 (fast) | `05349f46` (overlap) | — | 2/2 | — |
| 14 (full) | `05349f46` (overlap) | — | 2/2 | — |
| 15 (fast) | `78c045ce` | VAE decoder built on GPU **during denoise** | **1/2** | `4e0765de…` / `f8f78073…` (candidate1) |
| 16 (fast) | `78c045ce` | same | 2/2 | — |
| 17 (fast) | `0577e21c` | none on GPU (CPU `pread` into Metal buffers) | 2/2 | — |
| 18 (full) | `0577e21c` | none on GPU | **1/2** | `e8ab195c…` / `17374857…` (candidate1) |

All baseline-arm runs are exact in every trial.

**Facts.**
- The two non-exact outputs differ from each other and from the capture. So the divergence is nondeterministic, not a
  different deterministic code path.
- Both non-exact runs:
  - are `s4-water`, `candidate1`: the pair-1 candidate run, which follows a baseline run;
  - have `--profile` lines and diagnostic lines (`adaln tables prepared`, `int8 weights prepared`, residency walk)
    equal to their exact sibling runs.
- s4 is the only 1344×768 cell. Its fl2va VAE condition encode is the largest: 504 submissions, about 3.5 s of GPU.
  Since `05349f46` that encode runs concurrently with the Qwen vision and text encoders.
- Since the overlap: 2 of 12 s4 candidate runs are non-exact. Before it: 0 of 16. Fisher exact p ≈ 0.17, which is
  suggestive, not significant.

**Hypotheses, ordered.**
- **H1.** A latent race in a kernel that runs during the now-concurrent encoder phase (VAE encoder, vision or text),
  exposed by cross-queue contention. It is the same class as D1, the missing threadgroup barrier fixed in the
  bring-up. Predicts: the condition rows or the text embedding hash differ in bad runs, and serializing the VAE
  encode removes the failures.
- **H2.** A latent race in denoise or later, exposed by memory or page-cache state after a baseline run. Predicts:
  encoder-stage hashes equal and later hashes differ; serializing does not help.
- **H3.** Something specific to each candidate. Unlikely, since two different candidates show it, one of them with no
  added GPU work.

**Consequences now.**
- Do not trust any exactness claim on s4 for the tip until this is resolved. The final qualification's full trial has
  2 s4 candidate runs; at about 1 in 6 per run, that is P(REJECTED) ≈ 30%.
- Diagnostic task `determinism-s4-a` localizes the diverging stage, and A/Bs the overlap with a serialization knob in
  one binary.
