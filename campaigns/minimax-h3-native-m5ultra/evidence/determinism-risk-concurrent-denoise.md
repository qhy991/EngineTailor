# Determinism risk: GPU work concurrent with denoise (manager, 2026-11-27)

**Observation.** In judge ledger trial 15 (`video-vae-decode-a-fast-1`, candidate `78c045ce`), the candidate built the
video VAE decoder (its own `h3_gpu`, a 9 GiB allocation, weight upload) on a background thread **during denoise**.
One of its 7 candidate runs, `s4-water/candidate1`, differed from the frozen capture in all 22 frames and the PCM
(mean |Δ| 2.70/255). Its profile was identical to the exact sibling run.

The same commit was exact in 7/7 runs of trial 16, and 8/8 locally.

**Every trial on tip-derived code without GPU work concurrent with denoise was exact:**

| trials | runs |
|---|---|
| 4, 7, 9, 12, 14 | all candidate runs |
| 3, 5 | A/A |

**Inference (unproven).** A denoise kernel may contain an ordering race like D1 (the missing threadgroup barrier that
made upstream nondeterministic on this host). Contention from a second Metal context would expose it rarely.

**Rule for this campaign.**
- Run no GPU work concurrently with denoise unless a full trial shows every run exact **and** a repeat is exact.
- The integrated tip runs nothing concurrently with denoise:
  - the DiT core thread, the residency `pread` walk and the fl2va VAE-encode thread are all joined before the DiT is
    first used;
  - audio and video VAE decode run after denoise.
- The final qualification (full + milestone on the exact tip) re-checks exactness.

**Reopen and investigation trigger.** Any non-exact run on a candidate that adds no concurrency during denoise.
That would point at a latent race in the lane itself, which is an owner-level issue (D1-class deviation).
