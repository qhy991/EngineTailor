---
id: minicpm-tapped-causal-block-and-prefix-rollback
op: e2e.pipeline
technique: speculative-rollback
bottleneck: acceptance-rate
hardware: Apple M4, MLX BF16
regime: decode, tapped speculative verify with prefix rollback
verdict: CONDITIONAL
effect: Speculative verify on tapped target returns true logits plus hidden taps (layers 1/10/20/30/39) for rows 1..8 then publishes and trims EVERY KV layer to the actually consumed contiguous prefix; on MiniCPM5 official BF16 DSpark admitted default-OFF at 95f6019 and measured slower (normal 1593.008235->3603.987496 ms, fixed64 3976.495635->13084.131726 ms), so it is support cost, not a speed gain
evidence: EXPERIENCE 2026-10-06T09:53:45Z minicpm-dspark-block-parity [ENABLE]; runs/minicpm-dspark-block-parity/RESULT.md
source: metal-library catalog migration + minicpm-tapped-causal-block-and-prefix-rollback
date: 2026-10-06
preconditions: Tapped target rows 1..8, shared offset, native capacity <= 4096; return true logits and hidden taps at layers 1/10/20/30/39; publish and trim every KV layer to the actually consumed contiguous prefix
code: enginetailor/models/minicpm/candidate.py:LocalSeams.verify,LocalSeams.step_call; enginetailor/models/minicpm/engine.py:Session.verify_top1,Session.trim_to
transfer: applegpu_g17d/Inkling-2-Mini 2026-11-24 HELD (verify returns logits + taps; every KV visit trimmed, short-conv states re-cut from verify windows without re-run; host accept + rollback 0.39-0.44 ms per cycle)
---

Speculative verify on a tapped target must return true logits plus hidden taps (layers 1/10/20/30/39) for rows 1..8 and then publish and trim EVERY KV layer to the actually consumed contiguous prefix. State correctness and target/draft pending context are part of the reusable mechanism: no keyword-only or isolated-array check substitutes for complete speculative acceptance. On MiniCPM5 official BF16 DSpark this support was admitted default-OFF at 95f6019 and measured slower (normal 1593.008235->3603.987496 ms, fixed64 3976.495635->13084.131726 ms), so it is support cost, not a speed gain (EXPERIENCE 2026-10-06T09:53:45Z minicpm-dspark-block-parity [ENABLE]).

State correctness and target/draft pending context are part of the reusable mechanism; no keyword-only or isolated-array check replaces complete speculative acceptance.
