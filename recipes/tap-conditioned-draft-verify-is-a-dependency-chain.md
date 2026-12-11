---
id:          tap-conditioned-draft-verify-is-a-dependency-chain
op:          decode.speculative-schedule
technique:   speculative-decoding / accelerator-offload
bottleneck:  dependency-chain
hardware:    applegpu_g16p (Apple M4, 16 GiB unified, MLX 0.32.3, coremltools 9.0)
regime:      decode, B=1, greedy, DSpark-style drafter conditioned on target hidden taps, 16-case agent suite
verdict:     ANTI
effect:      "draft and verify of a tap-conditioned drafter are alternating phases of one dependency chain, not pipeline stages: draft(r+1) consumes verify(r)'s correction token and hidden taps, so the in-request overlap window for hiding the draft on a second engine is exactly 0; the only cross-engine play is a serial swap of a streaming-bound phase (1,516.6 MB/round) onto the same unified DRAM, bounded at +4.4 optimistic / +1.8 neutral / <=0 pessimistic request points — below the 5% implementation bar"
evidence:    runs/minicpm5-251-ane-drafter-20261109/RESULT.md (dependency reading of dspark.py:254,273-285 and engine.py:140-163; per-case draft/verify splits from the registered round-26 paired artifacts; ANE rate extrapolation from runs/qwen-image21-round25-ane-attn-20261109 §6a)
source:      issue #251 round 28, 2026-11-09, estimate-only round (no new device runs)
date:        2026-11-09
transfer: applegpu_g17d/Inkling-2-Mini DSpark 2026-11-24 HELD (draft r+1 consumes verify r's taps and bonus token; the only overlap used: draft submitted before the verify build, later split verify submission, trial 50)
model-scope: speculative-decoding compositions whose proposer needs target-side state (hidden taps, logits, KV) produced by the verification forward
preconditions: proposer inputs include any product of the verification step (taps, correction token, refreshed state); single-request latency workload (B=1); both engines share one memory system
failure-modes: reading "draft produces, verify judges" as a pipeline without checking what draft(r+1) consumes; pricing a serial engine swap as if the second engine brought its own bandwidth (unified DRAM is shared); assuming acceptance is precision-invariant when moving the proposer to FP16 (acceptance is the win's own currency — verifier protects correctness, not speed); speculating on speculation (pre-drafting acceptance outcomes) when the pre-draft's inputs do not exist yet
code: enginetailor/models/minicpm/dspark.py:DSparkEngine.generate,Drafter.propose; enginetailor/models/minicpm/engine.py:Session.verify_top1
---

## The rule

Before pricing "engine B works while engine A verifies", write down the
proposer's next-round inputs. If any of them is produced by the verification
step — hidden taps, the correction token, refreshed KV/state — draft and verify
are one dependency chain, and the overlap window is **zero by construction**,
not merely small. Pipeline speedups need a proposer whose next-round inputs
are its own outputs (tap-free lookup/n-gram, or a self-conditioned head).

Three cheap falsifiers, all found in one reading of the generate loop:

1. **Late taps.** The proposer needs hidden states from layers near the *end*
   of the verification forward (taps 1/10/20/30/39 of 40 → ~97.5% through),
   and the publish decision needs the final logits. Early-start slack is a
   tail sliver, not a window.
2. **Speculation on speculation.** Pre-drafting for likely acceptance outcomes
   fails twice: the pre-draft's tap inputs do not exist before the verify
   forward runs, and P(all k proposals accepted) ≈ per-proposal-rate^k
   (≈ 2×10⁻⁴ at 0.295, k=7).
3. **Shared DRAM.** Even the serial swap (second engine takes the phase whole)
   cannot beat the streaming floor both engines share; a phase that is
   streaming-bound (here 1,516.6 MB/round at 94.2 GB/s → 16.1 ms floor)
   moves nowhere.

## Why the rate comparison is already lost before the window argument

A second independent estimate of the same round (#256, run
`minicpm5-251-ane-drafter-estimate-20261109`) closed the direction from the
roofline instead of the dependency chain and landed in the same place, so
either reading alone is enough:

- A T=7 draft round moves 1,516.6 MB for ~3.9 GMAC, an arithmetic intensity of
  **2.57 MAC/B against a GPU ridge near 18.8**. The phase is weight streaming
  with a rounding error of compute attached, so whichever engine runs it is
  decided by effective stream rate, nothing else.
- Measured effective stream rates: **GPU 94.2 GB/s, ANE 30–48 GB/s and falling
  with program volume** (35/82/151 MB → 6.13/5.36/3.85 TMAC/s). The drafter
  program is 3.4–7× the largest measured point, so the ANE is being priced in
  the region where its own curve is collapsing.
- The adjacent lever fails on its own terms too: the draft already runs at
  **~62% of the streaming peak**, within 3–4 ms/round of its byte floor, so
  "make the draft faster" is worth about +1–2 request points and does not clear
  a 5% bar by itself. Spend the effort on levers that change bytes per emitted
  token (acceptance, verification width) instead.

## What remains true in the proposer's favour

Proposals are *verified*, so a lower-precision proposer (FP16 ANE program)
taxes **acceptance, not correctness** — a genuinely different failure shape
from free-running ANE semantics failures. But acceptance is the win's own
currency: −10% acceptance here cost +4.3% decode, the whole optimistic margin.
Price proposer offloads in acceptance points first, engine milliseconds second.

## Related

- `speculative-acceptance-beats-the-bandwidth-wall` (why speculation is the
  lever at the roofline; the byte model this estimate reuses)
- `ane-offload-marginal-trade-and-engine-contention` (price the marginal
  trade after contention; host-serial gates)
- apple-ane lessons L14 (residency), L45 (GPU traffic slows ANE),
  L49/L50 (overlap needs `mx.async_eval`; resident-program footprint)
- The roofline half of this recipe was reached independently in #256 and
  merged here; that PR is closed in favour of this one.
