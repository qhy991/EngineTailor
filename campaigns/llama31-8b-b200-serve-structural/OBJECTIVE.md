# OBJECTIVE — Llama-3.1-8B-Instruct / 1×B200 — structural serving gap

The previous `llama31-8b-b200-serve-cbatch` campaign enabled true continuous
batching and merged the G=1 optimized-prefill consumer. Its final exact
same-GPU board is **omoe 1526.586 tok/s vs SGLang 4196.609 tok/s**. This
campaign is an explicit owner-authorized reopen of the remaining structural
decode gap; it must not repeat the completed admission work.

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct` |
| Hardware | 1× NVIDIA B200 |
| Engine | omoe `serve_openai --arch llama --capacity 16` |
| Environment | `conda activate sglang` |
| Anchor | SGLang 0.5.15, exact VibeSys c16, sequential same-GPU A/B |
| Primary metric | VibeSys c16 aggregate output tok/s (higher is better) |
| Secondary | TPOT p50, decode replay ms/step, TTFT p50 |
| Guardrails | VibeSys accuracy PASS; `omoe.gate_llama` ≥98%; negative control convicts; B=1 TG no regression against fresh current-tip control |

## Goal

Close the Llama c16 structural decode gap toward same-box SGLang by consuming
measured B=16 decode roles, continuing across eligible levers until parity,
the task budget, or three independently measured post-WIN STOPs.

## Starting evidence

- Final board:
  `runs/llama31-b200-serve-final-scoreboard/RESULT.md`
  - omoe **1526.586 tok/s**, TPOT p50 **9.503 ms**
  - SGLang **4196.609 tok/s**, TPOT p50 **3.480 ms**
  - both accuracy arms and Llama gate/control PASS
- Decode attribution:
  `runs/llama31-b200-serve-cbatch-attribution/RESULT.md`
  - capacity saturated: **98.881%** of decode steps at B=16
  - graph GPU union **5.401 ms/step**; live replay p50 **9.025 ms**
  - roles: gate/up 1.247 ms, attention 0.836 ms, down 0.744 ms,
    **RoPE 0.743 ms / 326 nodes**, KV write 0.362 ms
- G=1 admission was already consumed and merged:
  `runs/llama31-b200-serve-g1-prefill-fast/RESULT.md`.
  Do not reopen admission/pad/KV-mirror work without new evidence.

The old role trace predates the G=1 admission-only change. It is a strong
hypothesis source, not acceptance evidence. Every consumer must first
reconfirm its role on current tip with the smallest focused measurement.

## Mandatory first consumer

Start directly in floor Phase 4 (Phases 0–3 are measured SKIPs from the prior
campaign). The first task is a bounded **post-LS1 B=16 RoPE consumer**, not a
measurement-only task:

1. Reconfirm current-tip B=16 `forward_static_batched` RoPE wall/GPU role.
2. Implement one Llama-only batched q+k RoPE fusion/reuse candidate. Prefer an
   existing FlashInfer/sgl-kernel API or a source-visible backend already in
   tree; preserve Llama-3 scaling and per-row positions. Do not add q/k norm.
3. Keep an explicit kill switch and preserve B=1 and oracle paths.
4. Judge with a focused B=16 distinct-row decode A/B and the exact VibeSys c16
   headline. A WIN requires ≥5% c16 throughput or ≥0.50 ms/step decode saving
   that also moves c16 by ≥3%.

If RoPE misses, retain its measured verdict and proceed to the next
current-tip-qualified role rather than ending the campaign immediately.

## Ranked subsequent levers

The Manager may dispatch only one at a time, and each needs fresh current-tip
headroom:

1. **gate/up + down GEMM composition/epilogue/layout** — historical combined
   share 37.34% GPU busy; compare actual SGLang kernel/layout choices before
   writing custom kernels.
2. **attention + mask** — historical 15.68%; compare fixed B=16 context
   distributions and SGLang paged/FlashInfer path; swap only with an
   end-to-end-qualified API.
3. **KV write** — historical PyTorch `index_put` 0.362 ms/step; eligible only
   if a focused current-tip probe shows ≥0.45 ms/step or a fused consumer.
4. **host/graph synchronization** — the 3.624 ms envelope is not automatically
   removable. It becomes eligible only with a causal experiment that removes
   a synchronization point while preserving per-token retirement semantics.

Quantization is not a shortcut: it requires a Llama-specific B=16 gate and a
measured GEMM role large enough to clear the headline bar.

## Acceptance and stop rules

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 20 |
| max_wall_hours | 48 |
| auto_merge | true |
| per-task WIN | ≥5% exact c16 throughput; or stated submetric bar plus ≥3% exact c16 |
| parity | omoe ≥0.99× fresh same-session SGLang |
| stop | parity; hard budget; or 3 consecutive post-WIN current-tip-qualified STOPs |

Every candidate must report opposite-order same-session A/B, raw samples,
accuracy, gate/control, kill-switch behavior, and B=1 TG current-tip control.
Auto-merge only when independent verify is green.

## Explicitly out of scope

- Repeating G=1 admission, padding, or KV-mirror optimization
- Identical-prompt fast paths
- Editing VibeSys benchmark semantics
- Weakening oracle/gate/negative control
- Treating the D2H wait duration as removable memcpy overhead
- Declaring saturation from a scoreboard-only task

## Attachments

- `docs/OPTIMIZATION-FLOOR-checklist.md`
- `docs/TIP-SCOREBOARD-llama31-8b-b200.md`
- `runs/llama31-b200-serve-final-scoreboard/RESULT.md`
- `runs/llama31-b200-serve-cbatch-attribution/RESULT.md`
- `runs/llama31-b200-serve-g1-prefill-fast/RESULT.md`
- `recipes/INDEX.md`
- `EXPERIENCE.md`
