# OBJECTIVE — π₀.₅ (Pi05) **inside omoe** / Jetson Orin

**Correction (2026-07-23):** Earlier `pi05-orin-latency` campaign wrongly optimized
**mizar-robo**. That is **out of scope**. mizar-robo is an **external latency /
quality anchor only**. The engine under construction is **omoe**.

---

## Target

| Field | Value |
|---|---|
| Model | π₀.₅ / Pi05 (PaliGemma 2B + Gemma 300M action expert, flow matching) |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Hardware | 1× NVIDIA Jetson Orin (sm_87) |
| **Engine** | **omoe** (new family port — like Llama `model_llama` / `gate_llama`) |
| External anchor | **mizar-robo** same-box e2e ms (eager tip recorded **810.2 ms**; compile tip TBD) |
| Env | Orin: use mizar `.venv-gr00t` python if needed for torch; **no conda on this box** |

## Goal (one sentence)

Port Pi05 into the omoe substrate (eager oracle + family gate + B=1 e2e bench),
then optimize **omoe's** Pi05 path toward mizar-robo same-box parity — without
editing mizar as the optimization surface.

## Success metrics

1. **Phase-0 ENABLE:** `omoe/model_pi05.py` (+ loader/gate/bench) loads weights,
   eager forward produces action chunk `(horizon, action_dim)`, family gate PASS
   (oracle agreement contract in TASK), median e2e ms recorded.
2. **Primary (post-bring-up):** B=1 e2e action-chunk latency (median of 5).
3. **Anchor:** same-day mizar-robo number on this box (document config). Do not
   claim wins by changing mizar.
4. **Guardrails:** never edit Qwen/Llama oracle/`omoe.gate` semantics; freeze new
   Pi05 oracle in `orchestrate/guard.py` once landed.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | 1 |
| max_tasks | 12 |
| max_wall_hours | 48 |
| min_e2e_gain for WIN (post Phase-0) | ≥5% e2e vs omoe tip **or** ≥20 ms |
| auto_merge | false until Pi05 gate exists and owner re-enables |
| Phase-0 WIN bar | ENABLE vertical slice (port + gate + bench); stretch = within 2× of mizar eager 810 ms |

## Floor starting phase

**Phase 0 / correctness_baseline** — new model family bring-up (mirror Llama).
Do **not** start kernel/INT8 campaigns until gate PASS.

## Explicit out of scope

- Optimizing or patching **mizar-robo** as the tip (anchor measurement only)
- Changing Qwen3 / Llama oracle or `omoe.gate` acceptance semantics
- Training / fine-tuning Pi05
- Claiming L20 or FP8 numbers as Orin results

## Attachments

- Template: `tasks/llama31-8b-b200-bringup.md`, `omoe/model_llama.py`, `omoe/gate_llama.py`
- Weights: `/home/wwxq/Projects/models/pi05_libero_base`
- mizar anchor (read-only): `/home/wwxq/Projects/users/caozhisen/mizar-robo`
- Prior misdirected RESULT (context only): `runs/pi05-orin-bringup/RESULT.md`
