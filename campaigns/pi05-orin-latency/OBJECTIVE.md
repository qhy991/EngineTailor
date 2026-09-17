# OBJECTIVE — π₀.₅ (Pi05) / Jetson Orin (mizar-robo engine)

Copy-ready objective for `orchestrate.campaign.cli init`. This campaign uses
**omoe's campaign methodology** (floor + WIN bar + gate + backlog) while the
runtime substrate for Phase 0–1 is **mizar-robo** (VLA), not the LLM `omoe`
decoder tip. Treat mizar-robo's eager/reference path as the oracle; do not
weaken quality bars for latency.

---

## Target

| Field | Value |
|---|---|
| Model | π₀.₅ / Pi05 (`type: pi05`, PaliGemma 2B + Gemma 300M action expert) |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Hardware | 1× NVIDIA Jetson Orin (sm_87, unified memory) |
| Engine | mizar-robo (`Projects/users/caozhisen/mizar-robo`) |
| Env | `.venv-gr00t` + SigLIP transformers patch; `use_mizar_kernel` optional |
| External anchor | published Orin Config E **432.13 ms**; theoretical Orin AGX limit **~78 ms** |

## Goal (one sentence)

Establish a reproducible **B=1 e2e action-chunk latency** baseline on this Orin,
then close toward the documented Orin optimized band (~432 ms) and attack the
measured memory-bound gap (INT8/compile/prefix-cache) without degrading LIBERO
success-rate guardrails.

## Success metrics (must be measurable)

1. **Primary:** B=1 e2e `inference_time_ms` (median of ≥5 timed iters after ≥2 warmup),
   3-camera obs, `num_flow_steps=10`, bf16 — headline number for every WIN/STOP.
2. **Stage attribution (L2):** V / L / A stage ms share (embed_prefix, prefix_forward,
   denoise_loop) via mizar timing or CUDA events — required before kernel tasks.
3. **Quality guardrail:** action-chunk shape `(horizon, action_dim)` stable; when
   LIBERO is available, suite success-rate drop ≤1.0 pp vs documented tip
   (spatial 97.6% / object 99.0% / goal 95.6% / libero_10 92.2% on L20 tip —
   Orin re-measure is Phase-1+).
4. **Anchor:** vs same-box published Orin Config E 432.13 ms, and vs theoretical
   ~78 ms (efficiency %). Do not claim parity with L20 93.4 ms on this box.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 (single Orin GPU) |
| max_tasks | 12 |
| max_wall_hours | 24 |
| min_e2e_gain for **WIN** | ≥5% e2e **or** ≥20 ms absolute on primary |
| ENABLE merges | gate-safe scaffolding (compile flags, kernel hooks) OK with kill-switch |
| max_consecutive STOP | 3 → campaign saturation |

## Floor starting phase

**Phase 0 bring-up** (this OBJECTIVE): smoke load + timed baseline + env probe.
Then Phase 1: config ladder (compile / prefix cache / attn) vs Orin docs.
Then Phase 2+: INT8 W8A8 (sm_87-friendly) and stage fusion only after headroom
citation from profile.

## Explicit out of scope

- Porting Pi05 into the LLM `omoe` Qwen/Llama decoder tip (separate substrate)
- Training / fine-tuning / changing flow-matching math
- Claiming L20 or FP8-Ada numbers as Orin results (FP8 needs sm≥89)
- Editing mizar reference oracle semantics to chase latency

## Human escalate when

- Weights / tokenizer / SigLIP patch / CUDA sm87 wheel blockers
- CUPTI privilege blocks profiling (use wall/CUDA-event timing instead)
- LIBERO eval env missing when a quality claim is required

## Attachments

- mizar Orin bench: `mizar-robo2/docs/benchmarks/orin.md`
- mizar opts: `mizar-robo2/docs/guides/performance/optimizations.md`
- Local phyai Orin smoke (prior): ~299 ms raw engine path (different harness)
- Weights: `/home/wwxq/Projects/models/pi05_libero_base`
