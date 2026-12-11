---
id: prompt-lookup-speculation-acceptance-floor
op: e2e.pipeline
technique: speculative-decoding
bottleneck: acceptance-rate
hardware: applegpu_g13s (Apple M1 Pro); M4 prior reproduced
regime: Qwen3-0.6B B1 greedy document continuation at 1K/4K/16K, weight-only int8 lane scoped to tokens_per_forward <= 1
verdict: ANTI
effect: exact prompt-lookup / n-gram draft acceptance 1.085 / 1.103 / 1.280 effective tokens per forward at 1K / 4K / 16K (best grid n in {2,3}, k in {2,3,4}); strongest out-of-grid drafter 1.320 at 16K only; any batched verify reads BF16 weights at 1.15-1.44x the decode-step bytes
evidence: runs/m1pro-exact-speculation/RESULT.md (S1 acceptance table on the dispatch base, no source change, no registered bench)
source: task m1pro-exact-speculation on base 10b7856f (campaign qwen3-m1pro-decode-bw-20261027-glmh)
date: 2026-10-27
model-scope: small dense decoders on document or retrieval continuation without a trained draft model
preconditions: measure draft acceptance on the frozen workload before writing any speculative source; check that the verify forward keeps the incumbent's weight precision
failure-modes: implementing speculation before pricing acceptance; ignoring that an M-scoped quantized lane falls back to BF16 for M > 1 verify rows, so verify costs more bytes than one decode step
transfer: contrast DLite / DSpark trained drafters (Qwen3.5-4B-DLite, MiniCPM DSpark) where acceptance is a property of the draft model; mx.quantized_matmul at M=8 is bit-identical to M=1 per row for the Qwen3 MLP projections and the tied gather, and the lm_head differs by 1 BF16 ulp (probe_int8_m.json), which is the reopen path
code: enginetailor/models/minicpm/dspark.py:DSparkEngine,DSparkEngine.generate,DSparkEngine.close
---

# Price draft acceptance before writing exact speculation

Exact prompt-lookup or n-gram speculation needs a high enough acceptance rate to
pay for a wider verify forward. On the frozen document-continuation suite it does
not:

| tier | effective tokens per forward |
|---|---:|
| 1K | 1.085 |
| 4K | 1.103 |
| 16K | 1.280 |

The registered S1 bar was 1.3 on every tier. The best out-of-grid drafter
(n-gram backoff 4 to 2 plus majority continuation, k=4) reached 1.320, and only
at 16K.

**The composition makes it worse.** The merged int8 weight lane is scoped to
`tokens_per_forward <= 1`. A batched verify forward has M > 1, so it reads BF16
weights. That makes one verify cost 1.15-1.44x the bytes of a decode step, which
raises the acceptance needed to break even.

**How to apply.**

1. Measure acceptance on the real frozen workload, on the dispatch base, before
   any implementation. The table is the deliverable when it falsifies the lever.
2. Check what precision and kernel the verify forward will use. A quantized lane
   scoped by M can silently fall back.
3. Reopen with a verify design that keeps the int8 weight read at M > 1.
   `mx.quantized_matmul` at M=8 is bit-identical per row to M=1 for the MLP and
   tied gather here, and the lm_head differs by one BF16 ulp.

**catalog: minicpm-official-dspark-accept-verify-schedule.** Official DSpark is a schedulable speculative lane, not a speedup: seven genuine proposal slots feed a causal target block, then contiguous acceptance, replacement/bonus and bounded emission with exact consumed-prefix rollback, plus five separate draft caches and the target's pending taps. Keep OFF/ON manual and source-bound, and require acceptance and cycle counts, output lengths and complete latency guards on any new workload; algorithm presence alone is not a performance result. On MiniCPM the default-OFF support cost normal requests 1593.0->3604.0 ms and fixed requests 3976.5->13084.1 ms, with no gain.
