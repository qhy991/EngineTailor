# The page-cache order effect in ledger trial 4 (manager, 2026-11-27; data from the trial's own run records)

Trial 4 is `dit-load-prep-c-full-1`, candidate `75ca31cf`, ADMITTED, suite −7.63%. In every cell the judge order is:
- pair 0: candidate, then baseline;
- pair 1: baseline, then candidate.

So the pair-0 candidate run always follows a candidate run (the previous cell's pair-1 run, or the warm-up), and the
pair-1 candidate run always follows a baseline run.

| cell | cand after cand (pair 0) | cand after base (pair 1) | baseline (both) | DiT-load window, pair 0 / 1 | page faults, pair 0 / 1 |
|---|---:|---:|---:|---:|---:|
| s1-establish | 42.70 | 41.65 | 42.79 / 42.97 | 20.41 / 19.33 | 3.90 M / 3.18 M |
| s2-conflict | 46.95 | 44.32 | 51.36 / 51.07 | 19.02 / 16.35 | 3.08 M / 1.83 M |
| s3-intervene | 48.49 | 44.03 | 51.01 / 50.71 | | |
| s4-water | 91.21 | 86.12 | 94.94 / 95.02 | 21.31 / 16.22 | 4.05 M / 1.24 M |
| s5-realize | 48.09 | 43.70 | 50.13 / 50.35 | | |
| s6-night | 48.37 | 43.51 | 50.30 / 50.44 | 20.80 / 15.95 | 4.05 M / 1.64 M |

**Measured facts.**
- A candidate run that follows a candidate run faults almost every DiT page: 4.04 M = 61.7 GiB / 16 KiB. Its overlap
  window is 19–21 s.
- A candidate run that follows a baseline run faults 1.2–1.8 M and its window is 16 s.
- The baseline arm is insensitive to its predecessor: 3.3–3.6 M faults and a 15 s load in both pairs.
- Suite from pair-0 candidates only: 325.81 s, −4.3% against the baseline medians. From pair-1 only: 303.33 s, −10.9%.
  The judge's medians average the two: −7.63%.

**Inference (not yet tested).**
- One process reads about 119 GiB of weights: text encoder about 47, DiT 62, VAE 10. That exceeds the page cache on
  this 96 GB host, so each process re-reads part of its weights from SSD.
- Which pages survive depends on the previous process's read order. The baseline reads text, then DiT, then VAE,
  serially. The candidate reads text and DiT concurrently.
- Production, where one binary generates video after video, matches the "after candidate" condition. So the
  production-relevant gain of `75ca31cf` on this suite is nearer −4.3% than −7.6%.
- The admitted judge number is unaffected: the protocol is fixed and paired.

**Consequences for the plan.**
1. The fixed cost is bound by page cache and SSD, not by GPU. Each GiB a process no longer reads is worth more than
   its share of compute.
   - `dit-adaln-schedule-offline` removes 24.2 GiB per process.
   - `dit-int8-offline-prep` replaces 35.9 GiB of BF16 with about 18 GiB of int8.
   - Together they cut the per-process read set from about 119 to about 76 GiB, which may fit in the page cache.
     This is an untested hypothesis.
2. Report pair-0 and pair-1 separately for every candidate from now on. The `milestone` tier (warm-up candidate, then
   candidate, then baseline) measures the "after candidate" condition. The final qualification must report it.
3. No judge change. The AB/BA protocol is the owner's, and changing it now would break comparability with R trials.
   The owner is told in the next report.
