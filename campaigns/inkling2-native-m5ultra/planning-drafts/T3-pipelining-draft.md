<!-- manager draft, not a contract: fill BASE / R after T2's terminal event -->
# TASK native-verify-build-pipeline-a: Stage 3, unit 3 — submit the verify while it is still being built

Hypothesis (T1 `runs/native-s3-kernel-attribution-a/RESULT.md`, observer 07:21Z):
- e1k cycle 24.09 ms; idle 3.74 ms per cycle (host-late 3.07, submit→start 0.49, queued 0.18).
- Build window: 4.25 ms (traced), of which only 2.0 ms is GPU-busy (the draft). The first verify kernel starts 1.2 ms after
  encode begins.
- `native._generate_mtp` builds the whole verify graph (`_verify_forward`), then encodes it with one `mx.async_eval`.
- An `mx.async_eval` on intermediate visit outputs every N visits, issued during the build, lets the GPU start the first
  visits while the host builds the rest.
- The graph and kernels are the same, so the outputs are bit-identical by construction. Check that no `mx.compile` region
  spans a split point.

Expected: −1.0..−2.2 ms per cycle (−4..−9% TPOT); suite −3..−7% vs R.

Falsifier:
- paired e1k TPOT not positive in every pair; or
- trace idle per cycle cut by < 1.0 ms (an optional capture through the service, e100k); or
- outputs not token-identical.

Method:
- R0: per-visit host build time. Find where the GPU idles inside the build window, from `cycle_log` plus CycleRecorder-style
  marks.
- R1: split points (every 6, 12 or 24 visits, pre-registered sweep on paired e1k). Kill switch defaulting on.
- R2 (optional): move the host's accept/rollback bookkeeping off the critical path, where it is independent of `tl`.

Same identity, judge, integration-rule and paired-protocol sections as T2. The integration rule is measured against R = T2's
full trial if T2 merged, else trial 41.
