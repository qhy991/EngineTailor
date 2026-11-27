---
id:          decode-retirement-overlap-device-feedback
op:          e2e.pipeline
technique:   host-sync-elimination
bottleneck:  host-sync
hardware:    sm_100 (B200)
regime:      decode, continuous-batch B=16 serving (VibeSys c16), short context
verdict:     WIN
effect:      c16 aggregate tok/s +42.8% pooled (1578.3 -> 2253.6); steady full-B16 inter-graph GPU-idle gap 3.726 -> 0.306 ms/step, cadence 9.139 -> 5.721 ms/step
evidence:    GATE PASS 127/128 (candidate-ON, model unchanged); OFF-vs-ON service-semantic parity 32/32 byte-identical; runs/llama31-b200-serve-cbatch-retire-overlap/RESULT.md
source:      runs/llama31-b200-serve-cbatch-retire-overlap
date:        2026-07-24
model-scope: dense-transformer, gqa
preconditions: CUDA-graph decode already produces next-token argmax ON DEVICE (in-graph); a live nsys trace shows a >=1 ms/step host-serialized inter-graph GPU-idle gap (GPU idle between graph replays, negligible memcpy in the gap); the decode loop shares a process/GIL with the request I/O threads (SSE/detok) so the per-step host work is stretched by contention
transfer: MiniCPM5-2B / Apple M4 / MLX0.31.2 / six-cell longctx B1 O128 (2026-10-28), worker5bc57e7a and integrationc354c14a: registered10block TPOT medians sum335.306812->315.693703ms (-5.849302%), HL6.135023% p0.0009765625, TTFT guard;768parent tokens exact, six long meanings and16agent receipt PASS; independent supervisor green, archived and integrated. No separate independent performance draw or measured GPU-idle/GIL share. | MiniCPM5/M4/MLX0.31.2 unchanged705aa 2026-10-29 diagnostic retained-oldKV ABBA: +0.995386ms near1K/+7.678709ms near8K, one extra liveKV allocation, all16tokens/visit exact; supports observer lifetime cost only, no source gain/physical traffic or retrospective fork attribution.; applegpu_g17d/Inkling-2-Mini MLX 0.32.4 B1 greedy MTP-off 2026-11-24 HELD (step t+1 built from the lazy device argmax and async_eval'd before .item(); wait 1.72 -> 0.003 ms, TPOT -5.4..-7.0% in all six cells, judge trial 15 ADMITTED 673.93 -> 636.95 s, tokens identical; host-encode-bound step, so only the GPU tail hides; runs/native-decode-true-lookahead-a, integrated ba43d049)
---

# Overlap the continuous-batch decode host work with the next graph via on-device token feedback

## Mechanism

A CUDA-graph continuous-batch decode loop that, per step, (a) marshals the next
input tokens from a host list and uploads them (H2D), (b) `graph.replay()`, and
(c) `next_ids.tolist()` (D2H) before the host detokenizes / streams / retires,
serializes the **next** replay behind the host's observation of **this** step:
token N+1's input is token N's argmax, so the host must read the result before it
can launch N+1. Under a graph-replay decode this makes the GPU sit **idle**
between graphs for the whole host turn.

The fix is the SGLang overlap-scheduler idea specialized to this engine: the
decode graph already writes `next_ids = argmax(logits)` **on device**, so feed it
straight back — `input_ids.copy_(next_ids)` on the stream (no host roundtrip),
positions tracked host-side (they are just +1, no dependency on the graph
output) — and launch the next replay immediately, then detok/stream/**retire the
PREVIOUS step** while this graph runs. An async pinned D2H of `next_ids` lets the
host observe tokens concurrently. Retirement/admission run **one step behind**:
exactly one speculative token per retiring row is computed and **discarded** by a
slot-identity guard (a retired+readmitted slot holds a new slot object), so
emitted tokens / finish reasons stay byte-identical to the synchronous loop.

## Why it wins here (and where it won't)

The measured inter-graph gap was **3.726 ms/step** GPU-idle (p50, 128 steady
full-B16 steps), yet a clean single-threaded probe put the *intrinsic* host cost
(torch.tensor marshal 0.046 ms, tolist 0.017 ms) at ~0.1 ms — the gap is
**GIL/thread contention** between the decode thread and the 16 concurrent SSE
consumers, not raw marshalling. Because the graph runs on the GPU without the
GIL, moving the contended host turn *off the critical path* (overlap) collapses
the gap to 0.306 ms/step, so cadence -> graph duration (5.4 ms) and throughput
rises ~1.4-1.6x. It transfers to any host-bound graph-replay decode loop whose
step is gated by host observation of the argmax.

It will NOT help when the decode step is already GPU-bound (wall ~= graph busy,
no idle gap) — then there is nothing to overlap (contrast the sibling
`llama31-b200-serve-b16-rope-fuse` STOP: a real 0.55 ms/step GPU saving moved
c16 only +0.8% because the step was host-bound; this recipe removes the *host*
bound instead of the *device* one). Complements the B=1 in-graph-argmax
host-sync lesson (EXPERIENCE 2026-07-16, qwen3.5-2b) — same "feed argmax back on
device" mechanism, extended to continuous-batch retirement/admission.

## Gotchas

- The speculative step must be discarded by **slot identity**, not job identity
  or index — comparing the wrong object type silently discards *every* token, so
  nothing ever retires and positions grow until an index-out-of-bounds crash.
- Two pinned host buffers (double-buffered by step parity) — one buffer aliases
  step N's async D2H over step N-1's unread tokens.
- Admission prefill still host-syncs (argmax->int) and drains the pipeline; it is
  rare (~1 per 14 steps) so the steady overlap dominates, but it caps the gain.
- Keep the synchronous loop as an env-gated rollback; OFF must be byte-identical.

## MLX logical KV retirement with one physical cache

The M4 transfer above reuses device feedback on the actual Session path. Fresh
prefill remains synchronous; the first decode primes one pending device token,
and each later decode submits the next argmax before retiring the current scalar.
There is one unused final step, drained according to the unchanged benchmark
contract. Public/tapped paths remain synchronous and `ENGINETAILOR_MINICPM_PIPELINE=0` is the candidate rollback.

Preserve logical consumption separately from queued work. The selected design
keeps one request-owned physical KV cache, restores every public offset before
return, promotes the pending row only when caller feedback matches its input,
and discards it for another continuation or trim. Restore speculative allocation
capacity too: in this engine capacity changes the compiled/eager numerical
selection around 4096. Tests exercise growth, changed input, trim/resume, boundary
selection and abandonment; full real outputs and the target gate still govern.

An initial cache-fork design retained old array handles and was token-exact but
locally slower on both 8K cells. Those rejected bytes stay in the archive. That
old handles prevented MLX donation is a source-informed hypothesis, not measured
physical traffic or an isolated causal attribution. Do not generalize that
cache copying always loses, or transfer the B200 GIL explanation to this
standalone M4 loop. Re-establish actual state ownership and complete-consumer
benefit for another engine.

Evidence: runs/minicpm-decode-pipelined-session/RESULT.md and its bound raw
bench, final source, state tests and full answer pairs. Supervisor verification
is green on its registered quality scope; timing figures above are the worker's
complete paired draw, not a second independent measurement session.

## Retained KV can create the context cost an observer reports

On unchanged MiniCPM705aa, one-eval complete-forward ABBA controls hold old
full-capacity K/V handles across eval in one arm. All four16-token streams at
each offset match. Median visit times grow45.761750->46.757136ms near1K and
52.573031->60.251740ms near8K. Extra active bytes55,117,588/363,025,408 nearly
match one logical fullKV allocation55,050,240/363,331,584. Host resource snapshots
show no new swap-outs or thermal contamination for this corrected control.

This intervention supports an ownership-induced timing/residency cost for the
observer, with donation interference as the explanation; internal decisions and
physical traffic were not traced. It does not prove the old cache-fork cause or
that every barrier artifact has this cause. The normal production Session does
not retain those old handles. The larger8K observer penalty therefore cannot be
advertised as removable normal-workload headroom.

The same task's per-role barriers inflate complete steps2.3–2.9x and retain state
handles. A GQA query-row geometry is locally unpromising and changes8/24 sampled
8K tokens; it is rejected before source nomination. Destructive first1024-key
attention timing is inadmissible. The registered benchmark is unrun; no speedup
or hardware ceiling is claimed. Failed dual-residency diagnostic preparations
are kept invalid, while corrected candidate/stock runs use separate processes.

Transfer the diagnostic design: preserve state ownership as well as operation
order, use a complete-consumer control and observed active bytes, and distinguish
observer effects from the selected pipeline. Evidence and full preserved failures:
`runs/minicpm-decode-longoffset-attribution/RESULT.md`, its `evidence/kv-observer-control.json`
and corrected v3 records. Broader donation-safe production attribution remains
parked pending new evidence; no rejected runtime variant is retained.
