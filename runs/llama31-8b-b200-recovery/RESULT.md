---
slug: llama31-8b-b200-recovery
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
cell: 8
metric_level: L2
gate_stage1: 126/128
gate_module: omoe.gate_llama
precision: bf16
summary: recover the Llama oracle against HF, complete its gate, and hold unprofiled performance work
---

# RESULT — Llama-3.1-8B/B200 substrate recovery

## Verdict

**ENABLE the recovered infrastructure; keep campaign cell 8 on HOLD.** The
Llama reference is now independently bootstrapped against Hugging Face above
the repository's 98% bar, and the ordinary Llama gate covers B=1, distinct
multi-request, prefix-KV, semantic-probe, timing, and negative-control stages.
No latency win is claimed: two recovery benchmarks correctly failed the noise
contract.

## Root cause and repair

The original gate compared the candidate only with a newly written local
oracle. Independent HF SDPA teacher forcing found that oracle at 125/128
(97.7%). Two candidate shortcuts had leaked into the purported reference:

1. The generic RMSNorm multiplied the BF16 weight in FP32 and cast afterward;
   Hugging Face casts the normalized activation to BF16 before multiplying.
2. The oracle issued fused QKV and gate/up GEMMs. Although row concatenation is
   algebraically identical, the wider GEMM selected different BF16 accumulation
   on B200.

The repaired oracle uses HF RMSNorm ordering and separate projection launches
through row views of the fused storage. The fast candidate retains fused GEMMs
and FlashInfer RMSNorm.

## Correctness evidence

Environment: Python 3.12.13, torch 2.11.0+cu130, CUDA 13.0, Transformers
5.12.1, FlashInfer 0.6.12, NVIDIA B200. Full paths are in `vendor-env.md`.

- `python -m omoe.gate_llama_hf 128`: **HF BOOTSTRAP PASS**
  - recovered omoe oracle vs HF SDPA: **127/128 = 99.2%**
  - fast candidate vs HF SDPA: **127/128 = 99.2%**
- `python -m omoe.gate_llama 128`: **GATE PASS**
  - fast candidate vs recovered oracle: **126/128 = 98.4%**
  - B=4 distinct requests: **64/64 = 100%**
  - prefix reuse: full `[60704, 791]`, reused `[60704, 791]`
  - Paris probe: PASS
  - median-of-five short-context decode: 19.94 ms/tok
- `python -m omoe.gate_llama 128 --negative-control`: **CONTROL PASS**
  - shifted causal mask rejected at B=1: **114/128 = 89.1%**
  - shifted causal mask rejected at B=4: **59/64 = 92.2%**
- `python -m omoe.smoke`: PASS after every code-edit group.
- `python -m unittest tests.test_campaign_control_plane`: **16/16 PASS**.

## Performance evidence status

`omoe.bench_llama` now records deterministic input seeds, raw samples,
environment metadata, observed span, allowed span, and `noise_ok`; optional
`--require-noise` makes an invalid run fail.

Both representative PP4k/TG4k recovery attempts are retained as rejects:

- `bench-raw.json`: TG sample outlier **318.634 ms/tok**; foreign GPU processes
  were visible after the run.
- `bench-gpu1.json`: nominally idle GPU, but PP span **0.543 > 0.313 ms** and TG
  span **288.714 > 0.300 ms**, including a **305.062 ms/tok** sample;
  `--require-noise` exited nonzero.

Therefore the old board remains directional only and no replacement latency is
accepted. Cell 8 stays PROPOSED/HOLD; BACKLOG L1 is BLOCKED until an owner open
and exclusive-GPU `nsys`/wall-share artifact establish recoverable headroom.

## Safety infrastructure

- Task branches can no longer add a new judge, benchmark, oracle, or op and
  pass merely because the protected file was absent at dispatch.
- Verification resolves `gate_module` and precision from the task/result rather
  than always running the Qwen gate.
- Llama's RMSNorm/RoPE helpers, initialization, reference attention/forward,
  and reference batched fallback are frozen oracle inputs.
- Model candidate-method edits remain possible; module/class bindings and
  initialization changes require owner review.

## Durable lesson

Updated recipe `projection-weight-fusion`: algebraic row concatenation is not a
universal bit-exact guarantee because GEMM shape may change BF16 accumulation.
Keep an unfused reference and prove strict equality only on the exact target.

TASK-DONE llama31-8b-b200-recovery
