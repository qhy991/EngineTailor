# Persistent kernels for Qwen-Image, Clef and Qwen3-TTS — potential, and a TTS megakernel task design

Status: design only (2026-10-16). Nothing here has been measured on a persistent kernel. Every
number below is either read from an existing receipt or profile (cited), or an estimate computed
from model sizes and a measured bandwidth (marked *estimate*).

## 1. What a persistent kernel can remove

A persistent kernel (megakernel) keeps one dispatch resident and runs many operators inside it.
It removes three costs: GPU idle time between kernels and command buffers, host round trips, and
small operators that are bandwidth- or launch-bound. It does not make a bandwidth-bound GEMV or a
compute-bound GEMM faster, and weights still stream from DRAM. M4 on-chip memory is far smaller
than one predictor layer. So its ceiling is the time the GPU is not streaming or computing at the
rate the big kernels already reach.

Metal constraints: no grid-wide barrier and no forward-progress guarantee for threadgroups beyond
the resident set. A persistent kernel must therefore launch at most the resident threadgroup count
and synchronize layers with device atomics plus spin-waits. MLX `mx.fast.metal_kernel` exposes one
kernel per call with atomic outputs, which is enough for a prototype. Deadlock and memory-ordering
bugs are the main risk.

## 2. Measured GPU idle structure (existing Metal System Traces)

`tmp/gpu_idle.py` merges depth-0 Compute intervals from each profile's
`metal-gpu-intervals.target.json`:

| profile (probe process, not production) | busy share | median busy span | median gap | p90 gap | command buffers / busy spans |
|---|---:|---:|---:|---:|---:|
| TTS predictor MLP v2, record 033 (M4) | **75.0%** | 799 µs | 180 µs | 398 µs | 6494 / 6002 |
| Qwen-Image block, GEMM-campaign launch profile 005 (M4) | 94.8% | 938 µs | 69 µs | 82 µs | 296 / 1132 |
| Qwen-Image block, v7 profile 010 (M4) | 93.9% | 939 µs | 69 µs | 83 µs | 384 / 1067 |

These probes evaluate one call at a time with harness work between calls, so the idle shares are
upper bounds for production, which evaluates larger graphs. In the TTS probe, each forward is
almost exactly one command buffer, and about a fifth of each forward's wall time is idle.

## 3. Potential per model

**Qwen-Image 2.1 (M4), low.** The block probe is 94-95% busy, and the regular 69 µs gaps recur
about once per millisecond. Production compiles all 32 blocks of a step into one graph with one
eval, so its idle share is probably smaller. *Estimate:* at most about 5% of transformer time,
realistically 1-3%. The block is seven large GEMMs, already at or above the best dense BF16 GEMM
rate measured on this M4, plus about 3% elementwise work that v8 targets with ordinary fusion. A
persistent kernel would have to schedule seven GEMMs and SDPA under atomic barriers. That is high
effort for a small, uncertain gain. Cheaper first steps: v8's fusions, and an MLX command-buffer
sizing check (`MLX_MAX_OPS_PER_BUFFER`) on the end-to-end trial.

**Clef Flash9B (M1 Pro), low (not profiled).** Prefill with T = 370-1016 has the same structure:
large GEMMs near the device ceiling, a GDN recurrence kernel that already walks T inside one
dispatch, and about 3.5% of a request in norms, residuals, head and host
(`reference/breakdown-request.json`). Expect about the same ceiling as Qwen-Image. Profile one
complete request before any work.

**Qwen3-TTS 1.7B (M4), the only promising target.** Generation is autoregressive decode (M = 1):
one Talker step and 15 sequential code-predictor forwards per 12 Hz codec frame. The predictor is
5 layers (hidden 1024, 16 heads, 8 KV heads, head dim 128, MLP 3072); the Talker is 28 layers
(hidden 2048, MLP 6144) (`snapshot/config.json`).
- Measured: the end-to-end trial's `en_tone` case ran 77 frames in 6.34 s, about 82 ms per frame
  including the waveform decoder (`qwen-tts-e2e-m4-evidence-20261014/reboot-mRKJrfnl/aa`).
- *Estimate*, weights streamed per frame:
  - Talker: about 1.41 B parameters, 2.8 GB BF16.
  - Predictor: 79 M parameters, 157 MB BF16 per forward, about 2.4 GB for 15 forwards (the 15
    codebook heads add about 63 MB).
  - Total: about 5.2 GB.
  - At the MLP probe's effective about 117 GB/s (94 MB of MLP weights in a 0.80 ms busy span),
    that is about 45 ms. At the 93 GB/s stream-copy microbenchmark it is about 56 ms.
- So *roughly 26-37 ms of the 82 ms frame (30-45%) is not explained by weight streaming*. That
  remainder is dispatch gaps, small operators (norms, RoPE, attention over ≤ 16 keys in the
  predictor, sampling), the decoder and host work. It is the pool a megakernel can address. The
  split between them is unknown until Phase 0 measures it.

## 4. Task design: Qwen3-TTS code-predictor megakernel (M4)

### Phase 0 — owner diagnostic (about 1 h, no agents)
Metal System Trace of one complete generation of the eight-utterance suite with the shipped MLX
path. Report per frame: Talker GPU busy, predictor GPU busy, waveform decoder, GPU idle, host time,
kernels and command buffers per frame, and the predictor's idle share in production. Gate: open
Phase 1 only if the predictor's idle time plus its small-operator time is at least 15% of the
frame. If the Talker holds most of the idle time, retarget the same design to the Talker step.

### Phase 1 — owner judge (operator scope, like TTS v2)
- Unit: one codec frame of the code predictor. Inputs: the Talker hidden state and first code.
  Then 15 sequential steps, each: embed the previous code, run 5 layers (attention with an in-frame
  KV cache of at most 16 positions, then MLP), and apply codebook head i. Teacher forcing on codes
  captured from the real generation loop makes the unit deterministic. Weights are BF16, read-only.
- ABI: `create(predictor) -> run_frame(h, first_code, teacher_codes) -> logits [15, 2048]`. Custom
  Metal kernels, persistent kernels, fused layers and GPU-side argmax are allowed. Weights may be
  repacked in `create`. No cross-call state.
- Correctness: per-step logits against an FP64 oracle on the same BF16 weights, with budget
  1.05 × max(native error, unfused reference error) per step. Top-1 must agree with the captured
  codes wherever native agrees. Frozen real frames from the suite plus synthetic frames, and the
  usual output-lifetime, immutability, cached-output and scaled-output controls.
- Metric: frame wall time with one `mx.eval` per frame, which is production's sampling-mode
  boundary. Paired random ABBA/BAAB order, 40 valid blocks; a block with swap writes is replaced.
- Admission (protocol v2): one-sided Wilcoxon p ≤ 0.05 with positive Hodges-Lehmann gain, no cell
  significantly slower by more than 1%, memory guard, and two admitted runs of the identical
  source before a new frontier.

### Phase 2 — flame_chase (Codex gpt-6-astra + Claude Opus 5.5)
- Length: 10 h with a 2 h turn bound.
- Skills: the full set — `engine-optimization-recipes`, `metal-kernelwiki`,
  `enginetailor-profiling`, `metal-profile-report`, and measurement design, engine design,
  hillclimb, acceptance.
- Initial frontier: the shipped predictor forward with TTS v2's confirmed MLP frontier.
- Directions, in order:
  1. One compiled, shape-static frame graph (KV of 16), as the low-cost baseline that removes
     Python dispatch.
  2. Per-layer fusion: RMSNorm + RoPE + QKV GEMV, register-resident attention for ≤ 16 keys,
     residual + norm + gated MLP.
  3. One dispatch per predictor forward: all 5 layers, with atomic layer barriers.
  4. One persistent dispatch per frame: 15 steps with GPU-side argmax or teacher input.
  5. Weight prefetch of layer l+1 while layer l reduces.
- Each direction must report the measured GPU idle share it removed.

### Risks
- Deadlock or ordering bugs in atomic barriers (mitigation: a launch at most the resident
  threadgroup count, plus a timeout guard in the judge).
- The predictor may be a minority of the frame. Phase 0 decides this before any agent time.
- An operator win does not guarantee an end-to-end win. The TTS end-to-end trial has had zero valid
  blocks because of swap, so an end-to-end run must be planned on a clean host from the start.
