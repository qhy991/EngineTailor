# OBJECTIVE — Qwen3-4B / 1×B200 — serve-c16 mechanism continuation

Owner continuation of **cell 9** (2026-07-28). This successor replaces the
expired `qwen3-4b-b200-serve-transfer` control plane; it does not repeat its S2
measurement or S3 context-attention WIN.

| Field | Value |
|---|---|
| Model | Qwen3-4B |
| Weights | `/mnt/OS-oKqEXySb/models/Qwen3-4B` |
| Hardware | 1× NVIDIA B200 sm_100 under an exclusive campaign lease |
| Engine | `python -m omoe.serve_openai --arch qwen3 --capacity 16 --max-len 2048` |
| Workload | VibeSys OpenAI HTTP c16, duration 20, max_tokens 128, temperature 0, distinct prompts |
| Primary metric | aggregate output tok/s, higher is better |
| Anchor | same-session SGLang 0.5.15 under the identical client protocol |
| Gate | `python -m omoe.gate 128` plus negative control |
| Manager/worker | Codex `gpt-5.6-sol`, reasoning `ultra`, Fast tier |

## Goal

Consume the measured singleton-prefill/admission bottleneck, then profile the
new current tip and continue only into mechanisms with a measured recoverable
share clearing the 5% c16 bar.

## Fixed starting evidence

- S2: `runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md`
  - omoe **2882.1** vs SGLang **5579.2 tok/s**;
  - decode graph **47.5%** of wall, eager prefill **52.5%**;
  - **70.8%** of admit groups and **46.4%** of rows are G=1;
  - decode-only work has an observed ~0.19× c16 translation discount.
- S3: `runs/qwen3-4b-b200-serve-attn-context-bucket/RESULT.md`
  - independently landed **2803.6→3191.3 tok/s (+13.83%)**;
  - focused decode −0.6857 ms/step; 1920/1920 faithful.
- Llama source consumer:
  `runs/llama31-b200-serve-g1-prefill-fast/RESULT.md` — G=1 optimized prefill
  reuse delivered **+5.25% c16**.

Phases 0–3 are existing measured evidence. Backfill them, enter Phase 4, and
do not spend a task remeasuring those closed floors.

## Mandatory first direction — QS5

Backlog `QS5`, direction `qwen-g1-prefill-consumer`.

1. Confirm the exact Qwen G=1 serve call site and reuse the already accepted
   fast prefill path; do not write a custom kernel first.
2. Keep the change Qwen-scoped with a byte-identical rollback.
3. Measure the consumer in isolation, then exact opposite-order c16 A/B.
4. WIN requires ≥5% exact c16; otherwise retain the variant and explain the
   translation mechanism.
5. Require service accuracy PASS, Qwen gate/control, B=1 PP/TG guardrails, and
   independent supervisor verification.

Only one serving measurement may run at a time; host contention invalidates
c16 timing even when another worker uses a different GPU. Every generated TASK
must prefix its exact benchmark, profile, and gate commands with
`flock /tmp/ane-b200-serve-c16-host.lock` so this campaign serializes those
measurements with the Llama successor.

## After QS5

Dispatch one measurement-only post-QS5 profile before another implementation.
Use `omoe.profile` for wall/GPU balance and nsys only if the remaining question
is prefill↔decode overlap, GIL, streams, or process isolation. Route a result
into `QS6` only when it names a guard-safe ≥5% ceiling.

`QS4` fp8 decode stays PARKED: the envelope discount and the 124/128 fp8 prior
both fail its current preconditions. Reopen only after a measured regime flip.

The QS5P sequence ended infrastructure-only: the initial contract failed before
measurement and both R2/R3 stalled without run evidence. On 2026-07-28 the
owner explicitly released R3 and authorized the megakernel continuation. Do
not respawn QS5P. QS7 must absorb the missing discriminator as its first,
pre-edit phase and stop without implementation unless current-tip B200 evidence
projects at least 5% exact-c16 headroom.

## Owner-added conditional megakernel portfolio

Megakernel is a legal **scenario leaf**, not one universal Qwen backend. Keep
the mandatory order `QS5 → QS7 → QS8`:

1. `QS7` may build one fixed-contract admit/prefill Graph A only if its local
   discriminator exposes ≥5% served wall. Reuse the existing context-256 decode
   graph as Graph B; do not grow another generic graph portfolio. Because QS5P
   produced no evidence, the QS7 worker must run this local discriminator
   before its first product edit. Choose the fixed prompt envelope from the
   measured histogram; append-only padding must preserve real-last logits and
   real-token KV, and contract misses use the exact fallback. See
   `docs/WALLOSS-TO-QWEN-LLAMA-TWO-GRAPH-GAP.md`.
2. `QS8` may build or reuse a fused kernel only after the selected leaf's
   `{arch,phase,dtype,B,T_bucket,live_ctx_bucket}` profile identifies removable
   GPU self-time and exposed-wall translation projecting to ≥5% c16.
3. Batched-prefill leaves reuse the existing header-JIT
   `qknorm+RoPE+KV-store` consumer before custom code. Its prior B16×512
   **3.463→1.899 ms** prelude and **−3.16% wall** prove the dataflow mechanism
   but do not alone clear this campaign's bar.
4. Decode remains ineligible unless a new profile overturns the prior
   CUDA-graph result: **−368 launches/token** produced only
   **2.80→2.76 ms (~1%)**.

Every leaf needs an explicit predicate, generic fallback, default-OFF kill
switch, named variant, opposite-order c16 A/B, gate/control, service accuracy,
and B=1 PP/TG guardrails. Do not use launch count as headroom under CUDA Graph.
A persistent/CLC candidate additionally must prove at least ~2×SM output tiles
or an independent multi-problem queue; small-M B=16 is not enough.

## Budget and stopping

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 8 |
| max_wall_hours | 48 |
| min_e2e_gain | 0.05 |
| max_consecutive_stops | 3 |
| auto_merge | true |

Stop at same-session SGLang parity, the hard budget, or three current-tip
qualified sub-5% cycles. Never weaken the oracle/gate/client semantics, never
edit stock site-packages, and never accept an op/profile result without the
end-to-end gate and c16 headline.

## Required memory

- `CAMPAIGNS.md` cell 9
- `BACKLOG.md` QS4/QS5/QS6
- `EXPERIENCE.md`
- `recipes/INDEX.md`
- `docs/ORIN-TO-B200-MECHANISM-TRANSFER.md` — transfer mechanisms and
  preconditions only; never import Orin timings, tolerances, or `sm_87` kernel
  choices as B200 headroom
- `docs/OPTIMIZATION-FLOOR-checklist.md`
- `docs/METRIC-CONTRACT.md`
