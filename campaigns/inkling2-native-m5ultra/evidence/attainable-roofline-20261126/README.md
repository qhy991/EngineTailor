# Attainable roofline of tip dd4cfdf3 (2026-11-26) — owner-requested calibration

Produced by task `native-s4-attainable-roofline-a` (worker agy / `magpie/gemini-2/gemini-4-neon` / high; read-only;
judge trial 70 ADMITTED 304.05 s on `dd4cfdf3`), owner direction `../../OWNER-NOTE-20261126T1350-attainable-roofline.md`.
Start with `attainable.md` (zh, conclusions first). Files are copies of the run archive `runs/native-s4-attainable-roofline-a/`.

| | measured | attainable | distance |
|---|---:|---:|---|
| e1k verify cycle (untraced) | 15.779 ms | 13.817 ms | **1.142× (87.6%)** |
| e1k verify cycle (GPU busy) | 14.800 ms | 13.817 ms | 1.071× (93.4%) |
| e100k verify cycle (untraced) | 20.075 ms | 16.846 ms | 1.192× (83.9%) |
| suite, variant (i) decode attainable + measured TTFT | 304.05 s | 268.74 s | **1.131× (88.4%)** |
| suite, variant (ii) + coarse FLOP/byte prefill | 304.05 s | 254.19 s | 1.196× (83.6%) |

Byte floor by anchor (e1k, 7.924 GB per cycle): 7.14–7.67 ms (sum max … copy median). Routed experts sit at 0.97–1.00×
of their parallelism-limited bound; the lm_head screen at 0.97×. Largest remaining gaps: between-command-buffer idle /
host (+0.98 ms per e1k cycle, 118 CB gaps), long-context verify attention (+0.84 ms per e100k cycle), wide in_proj
(+0.13 ms).

`headroom-e1k.html`, `headroom-e100k.html`, `headroom-e1k-1-cb-only.html`: native headroom reports (zh). `attainable.json`:
anchors, floor_by_anchor, fit, classes, cycle, suite, distance (each value with its source).
