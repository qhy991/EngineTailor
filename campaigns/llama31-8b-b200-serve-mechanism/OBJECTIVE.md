# OBJECTIVE — Llama-3.1-8B / 1×B200 — serve-c16 mechanism continuation

Owner continuation of **cell 10** (2026-07-28). This successor replaces the
expired and state-diverged `llama31-8b-b200-serve-structural` control plane.
Its first obligation is to recover the completed-but-unverified LS18 mechanism
on current main; the old branch is evidence, not an accepted WIN.

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct` |
| Hardware | 1× NVIDIA B200 sm_100 under an exclusive campaign lease |
| Engine | `python -m omoe.serve_openai --arch llama --capacity 16 --max-len 2048` |
| Workload | VibeSys OpenAI HTTP c16, duration 20, max_tokens 128, temperature 0, distinct prompts |
| Primary metric | aggregate output tok/s, higher is better |
| Anchor | same-session SGLang 0.5.15 under the identical client protocol |
| Gate | `python -m omoe.gate_llama 128` plus negative control and focused B=16 teacher forcing |
| Manager/worker | Codex `gpt-5.6-sol`, reasoning `ultra`, Fast tier |

## Goal

Freshly requalify the orphaned non-GEMM bundle, then re-profile the post-WIN
tip and continue only into a mechanism with measured ≥5% c16 headroom.

## Fixed starting evidence

- Post-FP8 board:
  `runs/llama31-b200-serve-postfp8-board/RESULT.md`
  - omoe **3103.12** vs SGLang **4156.70 tok/s (0.7465×)**;
  - the c16 step is ~99.9% GPU busy and focused GPU savings translate ~1.0×.
- FP8 widen reject:
  `runs/llama31-b200-serve-fp8-widen-o-proj/RESULT.md`
  - o_proj/+qkv widening is faithful but net-negative; do not repeat.
- Orphaned LS18 worker result:
  `runs/llama31-b200-serve-nongemm-fusion-bundle/RESULT.md`
  - combined-KV write + in-place RoPE copy removal + fused add/norm;
  - focused **4.2848→3.9123 ms/step**;
  - c16 **2921.71→3332.27 tok/s (+14.05%)**;
  - B=16 top-1 98.32/98.85%;
  - `silu_and_mul` rejected at 97.93%.

These LS18 numbers are a worker claim only. Main does not contain commit
`56fda48`, and no successor task may treat it as merged.

Phases 0–3 are existing measured evidence. Backfill them, enter Phase 4, and
do not repeat closed B=1/bring-up work.

## Mandatory first direction — LS18R

Backlog `LS18R`, direction `llama-nongemm-bundle-recovery`.

1. Create a fresh current-main strict task/worktree. Reuse the old three-file
   implementation mechanism; do not directly merge/cherry-pick the orphan.
2. Preserve only combined-KV/in-place-RoPE and fused-add-norm. Keep the failed
   SwiGLU arm as a named default-OFF reject.
3. Re-run guard, smoke, Llama gate/control, focused B=16 teacher-forced
   faithfulness, kill-switch parity, B=1 TG, and opposite-order c16 A/B.
4. WIN requires ≥5% exact c16 and ≥98% focused B=16 top-1 on current tip.
5. Only the new supervisor's independent verification may merge it.

Only one serving measurement may run at a time; host contention invalidates
c16 timing even on different GPUs. Every generated TASK must prefix its exact
benchmark, profile, and gate commands with
`flock /tmp/ane-b200-serve-c16-host.lock` so this campaign serializes those
measurements with the Qwen successor.

## Mandatory next direction — LS19

After LS18R reaches a terminal verdict, run measurement-only `LS19`:

- fresh same-session omoe/SGLang c16 board;
- wall vs GPU-busy classification with `omoe.profile`;
- role/headroom table, using nsys for stream/GIL/scheduler questions;
- re-score paged/exact-length KV attention, KV layout/write, prefill↔decode
  overlap, and process isolation only when a guard-safe ≥5% ceiling exists.

The old paged-attention c16 STOP occurred in a host-bound regime; async SSE
later flipped translation to ~1.0×. This is a legitimate precondition change,
but not permission to implement before the post-LS18 measurement.

## Owner-added conditional megakernel portfolio

Treat LS18R as the first scenario-specific B=16 decode megakernel-lite leaf:
combined-KV/in-place-RoPE plus fused-add-norm is requalified as one bounded
portfolio entry, not expanded into a whole-layer kernel.

After LS18R, `LS19` must measure decode, G=1 prefill, and G≥2 batched prefill
separately. `LS20` becomes dispatchable only if G≥2 prefill exposes a
guard-safe ≥5% served-wall share. Its first implementation candidate is the
Qwen stride/position-aware header-JIT RoPE+KV-store consumer for one exact
`{arch,phase,dtype,B,T_bucket,live_ctx_bucket}` leaf. Llama B>1 positions must
repeat per row; a flat `arange(B*T)` is semantically wrong.

Every leaf needs an explicit predicate, generic fallback, default-OFF kill
switch, named variant, opposite-order c16 pairs and pooled gain ≥5%,
gate/control, focused B=16 teacher-forced top-1 ≥98%, service accuracy, and
B=1 TG guardrails. Keep `silu_and_mul` rejected at 97.93%. A persistent/CLC
candidate additionally must prove at least ~2×SM output tiles or an independent
multi-problem queue; M=16 alone does not qualify.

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
qualified sub-5% cycles. Never weaken oracle/gate/client semantics, edit stock
site-packages, or accept the orphaned result without fresh verification.

## Required memory

- `CAMPAIGNS.md` cell 10
- `BACKLOG.md` LS18R/LS19
- `EXPERIENCE.md`
- `docs/ORIN-TO-B200-MECHANISM-TRANSFER.md` — transfer mechanisms and
  preconditions only; never import Orin timings, tolerances, or `sm_87` kernel
  choices as B200 headroom
- `recipes/kv-write-fusion-combined-buffer.md`
- `recipes/residual-add-norm-fusion.md`
- `recipes/sse-delivery-async-native-gil-decontention.md`
- `docs/OPTIMIZATION-FLOOR-checklist.md`
- `docs/METRIC-CONTRACT.md`
