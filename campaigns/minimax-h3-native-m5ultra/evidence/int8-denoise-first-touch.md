# The int8 mapped weights moved a first-touch cost into denoise (manager, 2026-11-27, from the run records of judge trials 7 and 9)

**Measured.**
- In trial 9 (tip `460790e2`, candidate `f0f30048`), candidate denoise is slower than the same trial's baseline
  denoise:

  | cell | candidate denoise s | baseline denoise s |
  |---|---:|---:|
  | s1 | 18.77–19.27 | 15.96 |
  | 896×512 fl2va | 23.85–24.27 | 21.1–21.5 |
  | s4 | 58.23–59.35 | 58.24–58.42 |

- In trial 7 (the previous tip, in-process quantization) candidate and baseline denoise were equal.
- For s1 the profiler's root GPU time rises by the same amount, 15.90 → 18.72–19.21 s. So the GPU itself runs longer.
- Each candidate process shows about 1.27 M major page faults. At 16 KiB per page that is 19.4 GiB, the size of the
  prepared int8 plus AdaLN set (20.8 GB).
- The one candidate run with almost no major faults (s4 candidate0, 945) shows no denoise penalty (58.23 s).

**Inference.**
- The prepared int8 files are mapped (`mmap MAP_PRIVATE` plus `newBufferWithBytesNoCopy`) but are not resident when
  denoise starts.
- Between processes the page cache evicts them: each process reads about 47 GiB of text-encoder weights, and the
  baseline arm reads 62 GiB of BF16.
- So step 1 of denoise pulls 19 GiB from SSD through GPU page faults. That costs about 2.3–3.3 s per 896×512 cell and
  about 13 s over the suite (≈ 5% of the 264.9 s tip suite).
- The DiT core now finishes inside the encoder window. In s1 the load window is 3.5–6.0 s against a 3.4–5.6 s text
  encoder. So a prefetch that runs in the background, concurrently with the encoders, can be hidden.

## Data

| trial | cell | run | denoise wall s | major faults (`time -l` "page faults") | process real s |
|---|---|---|---:|---:|---:|
| dit-adaln-offline-a | s1-establish | candidate0 | 16.04 | 1,954,505 | 34.83 |
| dit-adaln-offline-a | s1-establish | candidate1 | 16.00 | 1,824,166 | 34.55 |
| dit-adaln-offline-a | s1-establish | baseline0 | 15.96 | 3,934,412 | 42.74 |
| dit-adaln-offline-a | s1-establish | baseline1 | 15.96 | 3,841,332 | 42.92 |
| dit-adaln-offline-a | s2-conflict | candidate0 | 21.51 | 1,884,470 | 41.22 |
| dit-adaln-offline-a | s2-conflict | candidate1 | 21.51 | 1,588,676 | 41.81 |
| dit-adaln-offline-a | s2-conflict | baseline0 | 21.51 | 3,140,282 | 51.26 |
| dit-adaln-offline-a | s2-conflict | baseline1 | 21.52 | 3,362,261 | 51.40 |
| dit-adaln-offline-a | s4-water | candidate0 | 58.24 | 2,450,258 | 85.10 |
| dit-adaln-offline-a | s4-water | candidate1 | 58.25 | 1,594,703 | 84.30 |
| dit-adaln-offline-a | s4-water | baseline0 | 58.58 | 3,341,442 | 94.85 |
| dit-adaln-offline-a | s4-water | baseline1 | 58.28 | 3,274,207 | 95.05 |
| dit-adaln-offline-a | s6-night | candidate0 | 21.12 | 2,450,273 | 42.12 |
| dit-adaln-offline-a | s6-night | candidate1 | 21.11 | 1,327,912 | 40.69 |
| dit-adaln-offline-a | s6-night | baseline0 | 21.11 | 3,440,513 | 50.54 |
| dit-adaln-offline-a | s6-night | baseline1 | 21.12 | 3,324,013 | 50.48 |
| dit-int8-offline-a | s1-establish | candidate0 | 18.77 | 1,176,835 | 28.30 |
| dit-int8-offline-a | s1-establish | candidate1 | 19.27 | 1,275,099 | 31.31 |
| dit-int8-offline-a | s1-establish | baseline0 | 15.96 | 4,040,224 | 40.68 |
| dit-int8-offline-a | s1-establish | baseline1 | 15.96 | 4,040,202 | 42.81 |
| dit-int8-offline-a | s2-conflict | candidate0 | 23.85 | 1,049,143 | 38.57 |
| dit-int8-offline-a | s2-conflict | candidate1 | 24.27 | 1,275,394 | 38.92 |
| dit-int8-offline-a | s2-conflict | baseline0 | 21.51 | 3,942,881 | 50.18 |
| dit-int8-offline-a | s2-conflict | baseline1 | 21.52 | 3,523,837 | 50.94 |
| dit-int8-offline-a | s4-water | candidate0 | 58.23 | 945 | 80.01 |
| dit-int8-offline-a | s4-water | candidate1 | 59.35 | 1,275,352 | 81.49 |
| dit-int8-offline-a | s4-water | baseline0 | 58.42 | 4,045,796 | 93.65 |
| dit-int8-offline-a | s4-water | baseline1 | 58.24 | 3,452,071 | 94.94 |
| dit-int8-offline-a | s6-night | candidate0 | 23.85 | 1,275,571 | 38.53 |
| dit-int8-offline-a | s6-night | candidate1 | 23.92 | 1,275,402 | 38.61 |
| dit-int8-offline-a | s6-night | baseline0 | 21.12 | 3,948,362 | 50.37 |
| dit-int8-offline-a | s6-night | baseline1 | 21.12 | 3,546,030 | 50.59 |
