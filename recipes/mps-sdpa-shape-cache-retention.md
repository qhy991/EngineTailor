---
id: mps-sdpa-shape-cache-retention
op: attention.prefill
technique: allocator-cache-release
bottleneck: reference-memory-capacity
hardware: Apple M4 16GiB, macOS27.0.1, PyTorch2.12.1
regime: prefill, B1 H16 Q512 D128 BF16, changing KV512-7168
verdict: ANTI
effect: after tensor deletion and allocator cleanup, varied KV shapes retained 50,872,320 -> 2,366,423,040 driver bytes; seven repeated KV7168 calls stayed at 705,183,744 bytes
evidence: no gate PASS or speedup; campaigns/qwen3-m4-text-agent-12h-20261010-s03/preparation/MPS-SDPA-RETENTION-REVIEW.json and MPS-CACHE-DIAGNOSTIC-REVIEW.json
source: 735460e232cb2248c7fa6ad59d28a1735c58329e
date: 2026-10-10
preconditions: pinned PyTorch7269437d655783a26cba32aa88195b741ff496aa, general MPSGraph SDPA selected by additive BF16 mask, growing KV shapes, process-wide graph cache without inspected eviction API
model-scope: dense-transformer
transfer: AppleM4/Qwen3-0.6B-BF16-text-agent 2026-10-10 HELD for allocation diagnosis only, full32K numerical qualification remains blocked
failure-modes: empty_cache and lower allocator watermarks do not evict retained SDPA graphs; driver memory is not tensor-only memory
---

The failed mechanism is treating allocator cache release as a remedy for retained
per-shape MPS attention graphs. Pinned source selects a general MPSGraph SDPA path
for the additive BF16 mask and includes tensor shapes in its cache key. Different
KV lengths accumulate retained driver allocations even after all live tensors
are deleted. Repeating one shape did not accumulate them in the bounded contrast.
This observation does not attribute every byte of the full model's memory.

In the real 8K reference request, fifteen explicit cache releases each reclaimed
only 8MiB while post-release driver allocation grew from 3,758,931,968 to
8,066,301,952 bytes. Both default and separately tested lower-watermark policies
had already failed the 30,720-token numerical-reference probe. Do not repeat these
conditions or lift memory limits on the assumption that cleanup will fix them.

Diagnose this with bounded fresh-process varying-shape versus repeated-shape
arms, measuring active and driver bytes after synchronization, tensor deletion,
garbage collection and allocator cleanup. Preserve exceptions and account for
the shared device lock. Synthetic allocation probes are not numerical acceptance.

Reopen after a supported eviction mechanism or a separately reviewed process
lifetime adapter is demonstrated. Short/8K state-handoff diagnostics can test
unchanged BF16 KV and output preservation; they do not establish long-input
capacity. Bound the number of graph shapes per process and include CPU copies,
state-transfer I/O and peak memory in the next design. A different PyTorch pin,
mask route or attention kernel needs new evidence rather than inheriting this
diagnosis or a proposed repair.
