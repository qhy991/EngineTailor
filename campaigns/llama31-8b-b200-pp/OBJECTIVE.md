# OBJECTIVE — Llama-3.1-8B-Instruct / 1×B200 — Prefill (PP) campaign

Prior campaign `llama31-8b-b200` closed **CLOSED-PARITY** on B=1 TG@4k/8k
(default-ON CUDA-graph decode). This campaign attacks the deferred **PP ~1.35×**
gap vs same-box SGLang.

| Field | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Weights | `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct` |
| Hardware | 1× NVIDIA B200 |
| Engine | omoe (Agents-Native-Engine) |
| Env | `conda activate sglang` |
| Anchor | SGLang same-day (same GPU lease sequential A/B) |
| Primary metric | B=1 BF16 **PP@4k / PP@8k** (ms, lower better) |
| Guardrails | TG@4k/8k graph tip not worse than tip −1%; `omoe.gate_llama` ≥98% |

## Goal (one sentence)

Close toward same-box SGLang parity on B=1 BF16 PP@4k/8k without regressing the
accepted TG graph tip or weakening the teacher-forced gate.

## Prior evidence (do not re-litigate TG)

- Tip board: `docs/TIP-SCOREBOARD-llama31-8b-b200.md`
- Fresh TG parity: omoe 4.402 / 4.506 vs SGL 4.385 / 4.490 ms/tok (+0.016 ms)
- Phase-0 provisional PP (eager tip path): ~63.3 / 132.5 ms vs SGL ~46.7 / 99.3 ms (~0.74–0.75× throughput)
- Deferred levers named on the board: fused RoPE/KV-store, FlashInfer prefill attn, selective fp8 — all outside the TG campaign stop rule

## Floor starting phase

Read `docs/OPTIMIZATION-FLOOR-checklist.md`.

- **SKIP (measured)** Phase 0–2 for this model: gate green, graph decode default-ON, TG CLOSED-PARITY — cite tip board + `runs/llama31-b200-postgraph-profile/`.
- **Start at Phase 3 — TTFT / B=1 prefill.** First TASK must obtain exclusive-GPU nsys/wall attribution of current tip PP@4k/8k (fresh numbers, not Phase-0 provisional) before shipping kernels.
- Do not jump to Phase 4 batched until Phase 3 exits or records a measured absolute ceiling.

## Success metrics

1. Primary: PP@4k and/or PP@8k clear WIN bar (≥5% e2e or ≥1 ms absolute) toward SGLang; SLA = omoe ≤ SGLang × 1.01 same-session when claiming parity.
2. Guardrails: TG@4k/8k not worse than tip −1%; gate 126/128 class PASS; negative controls convict.
3. No identical-prompt batched decode claims.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 20 |
| max_wall_hours | 48 |
| auto_merge | true |
| WIN bar | 5% e2e **or** ≥1 ms absolute on primary PP metric |
| ENABLE | allowed (gate-safe, no tip regression, durable next step) |
| stop | 3 consecutive sub-WIN cycles, or SLA + no ≥1 ms lever |

## Merge & surface

- Auto-merge after supervisor verify; human not in merge path.
- Vendor deepen under `vendor/` allowed (FlashInfer / DeepGEMM / sgl-kernel / Triton); no in-worker pip of tip packages.
- Never edit oracle / `gate_llama` judges / harness acceptance semantics.
- Do not reopen CLOSED TG levers unless a measured ≥1 ms TG regression appears.

## Explicit out of scope

- Re-running the TG graph bring-up as primary work
- Weakening the 98% teacher-forced bar
- Serving / continuous-batching OpenAI surface (separate track; tip B=1 HTTP already exists)

## Attachments

- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Tip: `docs/TIP-SCOREBOARD-llama31-8b-b200.md`
- Vendor: `docs/library-source-fusion.md`
- Probe: `python scripts/probe_vendor_env.py --require --out runs/llama31-8b-b200-pp/vendor-env.md`
- Recipes / EXPERIENCE / CAMPAIGNS / BACKLOG as usual
