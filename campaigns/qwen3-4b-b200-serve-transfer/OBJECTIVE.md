# OBJECTIVE — Qwen3-4B / 1×B200 — cross-model serving transfer

Owner reopen of **cell 9** (2026-07-26). This campaign exists because the Llama
c16 campaign produced five merged serving WINs, and a source audit found that
the largest of them live in **arch-generic** code that the Qwen cbatch path
already executes — while the Qwen board still cites a 2026-07-23 number taken
before any of them landed. The campaign's job is to convert that accounting gap
into measured fact, then port the levers that are genuinely Llama-scoped.

This is a **transfer** campaign, not a fresh optimization campaign. Every task
must name its source-target evidence and the precondition that could kill the
transfer.

| Field | Value |
|---|---|
| Model | Qwen3-4B (`ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`) |
| Hardware | 1× NVIDIA B200 sm_100 under an exclusive campaign GPU lease |
| Engine | omoe `serve_openai --arch qwen3 --capacity 16` |
| Environment | `conda activate sglang` |
| Anchors | SGLang 0.5.15 (**must be added — cell 9 has none**) and VibeSys, exact c16 protocol, same session |
| Primary metric | `vibesys_c16_aggregate_output_tokens_per_second` (higher is better) |
| Secondary | TPOT p50, TTFT p50, focused B=16 decode ms/step |
| Guardrails | VibeSys accuracy PASS; `python -m omoe.gate 128` ≥98% + negative control convicts; B=1 TG/PP within tip ×1.01 |
| Cell | 9 (**OPEN**, owner 2026-07-26) |
| Floor | `docs/OPTIMIZATION-FLOOR-checklist.md`, start at Phase 4 `batched` |

## Goal (one sentence)

Establish the true current-tip Qwen c16 board against both VibeSys and SGLang,
then land the transferable Llama serving levers until parity with same-session
SGLang, the task budget, or three consecutive current-tip-qualified STOPs.

## Why the prior closure does not bind

Cell 9 was CLOSED-PARITY on 2026-07-23 with "residual exhausted". That argument
rested on beating VibeSys with S1b pad-bucket admit. It predates:

| lever | commit | Llama measured c16 | Qwen state |
|---|---|---|---|
| device-feedback retirement overlap | `a9fc1d1` (07-24) | 1558.2 → 2357.6 (**+51.30%**) | arch-generic, default **ON** — inherited, unmeasured |
| async-native SSE delivery | `c87e09e` (07-26) | 2487.94 → 2787.36 (**+12.03%**) | arch-generic, default **ON** — inherited, unmeasured |
| context-scaled decode attention | `aad933b`/`f7ec6e3` (07-24) | pooled **+9.17%** | generic code, default **Llama-only** — portable |
| fp8 decode gate/up+down GEMM | `a12e259` (07-26) | 2846.16 → 3052.24 (**+7.24%**) | Llama-scoped — portable, razor-gated |
| batched q+k RoPE fusion | `66ff039` (07-24) | pooled **+12.11%** | already inherited by construction — **spent** |

The closure is therefore stale rather than wrong. The sub-bar residuals it cites
(S1c KV scatter +0.5%, S1d capacity buckets) remain falsified.

## Mandatory first task

**S2 — measurement only, zero optimization candidates.** No implementation task
may be dispatched against an undated baseline. S2 must deliver:

1. Same-session exact VibeSys c16 board on current tip.
2. An OFF↔ON attribution of `ANE_SERVE_DECODE_RETIRE_OVERLAP` and
   `ANE_SERVE_SSE_ASYNC_DELIVERY` on the **Qwen** path, so the inherited share
   is measured rather than assumed by analogy to Llama.
3. A pinned **SGLang 0.5.15 c16 arm** — the parity denominator this cell has
   never had.
4. `/health` attestation widened to the Qwen path, so later A/Bs can prove which
   decode path each arm baked in.

S2 may run in parallel with S3, which does not depend on its numbers for
correctness — only for claim framing.

## Ranked levers after S2

1. **S3 — decode-attention context scaling.** Implementation already merged and
   arch-generic; only a scoped default blocks Qwen. Cheapest real lever in the
   campaign. Requires a bucket-transition faithfulness proof (Llama's was
   1920/1920, including the 256→512 crossing) because Qwen may hold a
   FlashInfer session keyed on `max_len`.
2. **S4 — fp8 decode GEMM on gate/up + down.** Scoped **ENABLE-or-STOP**. The
   Qwen fp8 stage-1 razor (124/128 = 96.9%, ~3 tokens of margin) is the blocker
   and must be tested on the *batched* decode path before any speed claim;
   `omoe.gate` does not exercise `forward_static_batched`. Dispatch after S2,
   because the same lever realized only +1.55% on Llama while the loop was
   GIL-bound.
3. **S5 — G=1 admission fast path.** BLOCKED until S2 reports the residual G=1
   admit share; S1b pad-bucket may already have collapsed that population.

## Do not dispatch (unchanged STOPs on this target)

| Lever | Evidence |
|---|---|
| Weight-only W4/W8/NVFP4 decode at M=1 (B30) | `runs/qwen3-4b-b200-tg-weight-only-probe/RESULT.md` — W4 gates 121/128; W8 dequant GEMV 2.2–3.6 TB/s vs cuBLAS bf16 5–6 TB/s |
| B=1 fp8 prefill qknorm⊕RoPE⊕KV-store fuse | `runs/qwen3-4b-b200-b1-qknorm-rope-kvstore-fuse/RESULT.md` — fp8 stage-1 124/128 |
| Native AOT torch-free prefill fuse | `runs/qwen3-b200-native-prefill-qknorm-rope-fuse/RESULT.md` — +8.16% vs tuned SGL JIT twin |
| Indexed KV scatter for serve admit (S1c) | `runs/qwen3-4b-b200-serve-kv-scatter-pad/RESULT.md` — +0.5% |
| `gate_up` as second B=1 DeepGEMM role (B29) | `docs/OPTIMIZATION-LEDGER-qwen3-4b-b200.md` — paired gain ≈ 0 ms |
| Serve capacity buckets (S1d) | 98.8% of decode steps already at B=16 |
| Orin kernel-count-floor SwiGLU fusion | `runs/llama31-b200-serve-decode-swiglu-fuse-20260726/RESULT.md` — +0.47% on B200, inside noise; mechanism is sm_87-specific |

## Transfer discipline (this campaign's specific risk)

The Llama campaign measured a **~0.19× translation ratio** from focused decode
savings to c16 before its GIL fix: LS12 turned +10.56% focused decode into
+2.02% c16 (`runs/llama31-b200-serve-paged-attn-c16-remeasure/RESULT.md`).
Assume the same discount for any Qwen focused-decode ceiling **unless S2
measures the Qwen serve envelope to be GPU-bound rather than host-bound**. A
focused-decode number is never acceptance evidence on its own.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 2 |
| max_tasks | 12 |
| max_wall_hours | 48 |
| auto_merge | true |
| per-task WIN | ≥5% exact same-session c16; or ≥0.50 ms/step focused decode saving plus ≥3% exact c16 |
| parity goal | omoe ≥0.99× fresh same-session SGLang c16 |
| stop | parity; hard budget; or 3 consecutive current-tip-qualified STOPs |

Every candidate reports opposite-order same-session A/B, all raw samples,
accuracy, gate + negative control, kill-switch behaviour, and a B=1 TG/PP
current-tip control. Auto-merge only after independent verify is green.

## Explicitly out of scope

- Re-dispatching anything in the do-not-dispatch table above
- Editing oracle / gate / negative control / harness / VibeSys benchmark semantics
- Claiming a WIN from a focused-decode or microbench number without exact c16
- Flipping an fp8 default on a speed result without the batched faithfulness proof
- Identical-prompt fast paths
- Touching the parallel `qwen3-4b-b200-native-fuse` campaign's scope
  (`native/`, decode ms/tok metric) — that campaign owns cell 11

## Attachments

- Transfer dossier (read first): `docs/MANAGER-BRIEF-qwen3-serve-transfer.md`
- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Qwen board: `docs/TIP-SCOREBOARD-qwen3-4b-b200.md`, `docs/OPTIMIZATION-LEDGER-qwen3-4b-b200.md`
- Llama source campaign: `campaigns/llama31-8b-b200-serve-structural/PLAN.md`
- Recipes: `recipes/INDEX.md`
- Experience: `EXPERIENCE.md`
- Cells / backlog: `CAMPAIGNS.md`, `BACKLOG.md` (S2, S3, S4 ELIGIBLE; S5 BLOCKED)
