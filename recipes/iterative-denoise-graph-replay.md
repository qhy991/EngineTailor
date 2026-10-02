---
id: iterative-denoise-graph-replay
op: e2e.pipeline
technique: graph-capture
bottleneck: launch-bound
hardware: sm_87 (Jetson Orin)
regime: flow-matching / diffusion decode, batch=1, fixed suffix shape, N repeated steps
verdict: WIN
effect: Pi05 A-stage (10-step denoise) isolated 726 -> 145 ms (5.02x); full e2e 884.4 -> 484.6 ms (1.83x, -45.2%)
evidence: gate_pi05 stage-2 candidate-vs-oracle relerr 0.000e+00 PASS, kill-switch PASS, negative-control CONVICTS; RESULT.md
source: task/pi05-enginetailor-orin-compile-graph
date: 2026-07-23
model-scope: VLA flow-matching action expert / any iterative-denoise head
preconditions: the loop re-runs the SAME fixed-shape step function N times; per-step inputs are device tensors (no host-sync in the loop); constants (KV, masks, positions, RoPE) are reusable across steps; capture warmup excluded from timing
failure-modes: capturing >1 graph in one process can alias pinned buffers (capture ONE, reuse); persistent read-buffers (shared KV) must keep fixed ADDRESSES while content is refilled in place; a step with a genuine per-step host-sync (.item()/.cpu()) is not replayable until the sync is removed; variable per-step shapes need bucketing
transfer: qwen3-4b/b200/serve-two-graph-r2 (2026-07-28) HELD — the fixed-address replay mechanism transferred from a 10-step denoise suffix to singleton LLM admission: one B=1/T=64 graph cut pool-weighted admit wall 37.555 -> 3.430 ms and exact-c16 throughput 3078.559 -> 4654.812 tok/s (+51.20%), with GATE PASS 126/128 and eager fallback on contract misses
---

When an iterative head re-runs one fixed-shape step function N times in a Python
loop (flow-matching / diffusion denoise, or any autoregressive-like repeat), the
per-step kernel launch + host-idle gap is paid N times. Capture the step ONCE as
a CUDA graph and replay it for every iteration. Because replay re-issues the
**same kernels in the same order**, the result is **bit-identical** to eager
(the acceptance gate's rel-err is exactly 0 — there is no faithful-fusion drift
to defend), so the only question is whether the loop was launch-bound.

**The direct discriminator when a kernel profiler is unavailable.** On boxes
where kineto/CUPTI is blocked (e.g. Jetson Orin: `CUPTI_ERROR_INSUFFICIENT_
PRIVILEGES`) you cannot read GPU-busy vs wall. Don't guess — *capture the step
and A/B the replay against the eager loop*. A large speedup from replaying
identical kernels IS the proof the loop was launch/host-idle-bound (a
compute/GEMM-bound loop replays at ~1x). Here the isolated denoise stage went
726 -> 145 ms (5.02x), which settled the launch-bound-vs-compute-bound fork that
the sm_87 STOP rule hinges on.

**Reuse, not rewrite.** Capture the *frozen* step function verbatim; the graph is
a scheduler, not a new kernel — so the oracle stays untouched and the guard stays
clean. Keep the shared read-buffers (KV cache, mask/position/RoPE caches)
**persistent** (fixed addresses) and refill their *content* in place each call
(eager prefix write, in-place `copy_` of the caches); the captured graph then
reads fresh values at stable addresses. Capture exactly one graph and reuse it —
multiple graphs in one process can alias each other's pinned buffers.

Ship it default-ON behind an env kill switch, and route negative-control / CPU
paths through the eager reference loop so the gate still convicts a broken
candidate through the same body.
