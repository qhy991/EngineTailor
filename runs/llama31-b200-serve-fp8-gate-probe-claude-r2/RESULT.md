---
slug: llama31-b200-serve-fp8-gate-probe-claude-r2
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: focused_b16_decode_gpu_ms_per_step
metric_before: 4.8892
metric_after: 4.7907
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: fp8 gate/up+down B=16 decode-GEMM path wired env-gated default-OFF is FAITHFUL-AT-98% (99.102%, +28-token margin) and guard-clean with the bf16 tip unchanged; realized decode-shape saving is small (0.0985 ms/step whole-step under graph, +1.55% projected c16).
---

# RESULT — Qualify a Llama B=16 fp8 gate/up+down decode-GEMM path (faithful-at-98% probe)

Campaign `llama31-8b-b200-serve-structural`, backlog **LS11**, cell 10, Phase-5
quant. **ENABLE-or-STOP probe** (not WIN): wire the fp8 gate/up+down decode path
env-gated default-OFF and qualify its faithfulness on the batched decode path. Do
NOT flip default-ON and do NOT run the c16 WIN A/B (that is the follow-on consumer).

**VERDICT: ENABLE** — the fp8 path is wired env-gated default-OFF, guard-clean,
leaves the default bf16 tip unchanged (gate PASS + negative control convicts), and
is **FAITHFUL-AT-98%** on the batched decode path (focused B=16 fp8-vs-bf16
teacher-forced top-1 = **99.102%**, **+28-token margin** above the floor). Durable
fp8 substrate qualified for the follow-on c16 consumer. Honest sizing caveat below:
the *realized* B=16 decode-shape saving is small (the fp8 GEMM payoff scales with M).

## 0. Contract / environment / cost

- Target: `meta-llama/Llama-3.1-8B-Instruct`, 1× NVIDIA B200 sm_100, leased
  `CUDA_VISIBLE_DEVICES=1` (UUID `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`,
  exclusive: 0 other compute apps, 0 MiB used at idle throughout).
- Env: conda `sglang`, Python 3.12.13, torch 2.11.0+cu130, cuda 13.0.
- Base (dispatch `.task-base`): `e0be9360`. Worker HEAD: `6816496`.
- Acceptance authority: `python -m omoe.gate_llama 128` (contract gate_module).
- Cost: one worker session, well under the 4h budget; exactly **1 fp8 candidate**
  (rowwise `_scaled_mm` on gate/up + down); no attention/RoPE/KV/admission/paged-KV/
  oracle/gate/harness pivot. One c16 baseline arm; TG retried once (budget honored).

## 1. Memory + evidence (decision protocol steps 1–2)

**MEMORY (recipes / EXPERIENCE).**
- `fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI): the 98%-floor razor is a
  **B=1 single-prefill-KV amplifier** (one perturbed prefill K feeds ALL
  teacher-forced steps). The recipe's own "batched" note: the amplifier is
  **absent** on batched paths (each row's KV feeds only its own short decode). My
  change is **MLP-only** (does not touch q/k rotation or the KV write) and
  **batched decode** — so the razor precondition does **not** hold. HELD as
  predicted: measured 99.1% (not the ~96.9% B=1 razor edge).
- `blockscaled-fp8-scope-by-M` (CONDITIONAL): UE8M0 block-scaled fp8 flips short/
  small-M stage-1 to 96.9%, but **rowwise fp32-scale** kept 99.2% at small M. I
  therefore **reuse the accepted rowwise path** (`quantize_weight`/`quantize_act`/
  `mm_prequant`, `torch._scaled_mm`), NOT DeepGEMM/UE8M0. HELD: rowwise stayed
  faithful at the M=16 decode shape.
- EXPERIENCE priors: qwen3-4b **batched-prefill fp8 projection weight-quant PASSED
  98.4%** (2026-07-17) — batched fp8 weight-quant is a faithful class; the fp8 SGL
  q/k port STOPPED at 98.0% because it perturbed q/k/KV (2026-07-19) — my MLP-only
  change avoids that surface. Dual-gate `--fp8-baseline-attr` (2026-07-19) is
  wired into `omoe.gate` (qwen3, `ANE_PREFILL_GEMM=fp8`), **not** `gate_llama`;
  contract `fp8_baseline_attr` is empty ⇒ **dual-gate N/A** for this probe (it
  keeps fp8 default-OFF; the follow-on default-ON consumer is `precision=fp8`).

**EVIDENCE (headroom, `runs/…/serve-postattn-scoreboard` + `…/serve-struct-gap-probe`).**
Board omoe **2798** / SGLang **4131 = 0.677** parity. Post-attention B=16 step is
**GEMM-dominated (67%)**; **gate_up 1.334 + down 0.776 = ~2.11 ms/step (49.5%)**,
identical cuBLAS `nvjet` on both engines (GEMM δ≈0), memory-bound. SGLang is fully
bf16 ⇒ ~100% of the gap is **structural**, ~0% precision. fp8 weight-quant on
gate/up+down is the only remaining headline lever (roofline projected ~+30% c16 →
~0.88 parity, flagged *necessary-not-sufficient* and razor-risk). c16 conversion
(struct-gap-probe): `Δc16% ≈ 0.781 · Δms / TPOT(4.977)` ⇒ 5% c16 ≈ 0.319 ms/step.

## 2. Guard-safe implementation (decision protocol step 3–4)

Kill switch **`ANE_LLAMA_DECODE_GEMM_FP8`** (default OFF ⇒ byte-identical bf16
`linear`). Edits (committed `6816496`):
- `omoe/model_llama.py` — **body-only** edit to `Llama.forward_static_batched`:
  a **function-local import** of the backend + kill-switch read once (baked into
  the captured decode graph), and a branch in the post-attention MLP block. No
  module-level import/binding, no `__init__` edit, no other method touched.
- `omoe/backends/fp8_gemm.py` (editable backend) — `llama_decode_gemm_fp8_enabled()`,
  `llama_decode_mlp_fp8()` (rowwise-fp8 gate/up + down; **bf16 SwiGLU** matches the
  reference so OFF-vs-ON differ only by the two GEMMs' bitwidth), and an **id-keyed
  lazy weight cache** (`quantize_weight` on first eager-warmup use ⇒ no alloc under
  graph capture). Scope: **gate/up + down only**; qkv/o_proj/lm_head and k/v stay bf16.

Guard self-check (`orchestrate/guard.py … --worktree`): **`guard: PASS — judges and
oracle untouched`** (no WARN, no VIOLATION on `omoe/model_llama.py`; frozen
`linear`/`_llama_rmsnorm`/`_llama3_inv_freq`/`Llama.__init__`/`_cos_sin`/`_attn`/
`forward`/`forward_batched` AST-identical; ambient module/class bindings unchanged).
`python -m omoe.smoke` **PASS** before and after every edit.

## 3. Faithfulness qualification — THE DECISION (RAZOR)

`gate_llama` drives `forward_fast`, **not** `forward_static_batched`, so it is not
the batched-fp8 authority. Authority = a focused **B=16 fp8-vs-bf16 teacher-forced
top-1** over the served distinct-row decode (harness
`runs/…/focused_fp8_ab.py`; mirrors `gate_llama.batched_candidate_teacher_forced`
and 808a6c0's paged-vs-dense focused check). Both paths start from the **same bf16
prefill KV** (fp8 is decode-MLP-only; served prefill stays bf16); reference = fp8-OFF
`forward_static_batched` free-running to define the trajectory; candidate = fp8-ON
fed the **same reference token each step** (teacher-forced, own KV, so a flip is one
isolated step not a cascade). B=16, prompt L=64, **160 decode steps × 16 rows = 2560
comparisons**.

| check | result |
|---|---|
| bf16 self-check (fp8-OFF vs reference) | **2560/2560 = 100.000%** (validates the harness) |
| **fp8 vs bf16 teacher-forced top-1** | **2537/2560 = 99.102%** |
| floor 98% | allow 51 miss · **actual 23 miss** · **margin +28 tokens** |
| **FAITHFUL-AT-98%** | **True** (first fp8 mismatch step 0, row 10) |

**99.102%, +28-token margin** — comfortably above the razor-edge fp8 priors
(qwen3 96.9% / 98.0%) and above the 98.4% batched-prefill PASS prior. As the razor
recipe predicts, the B=1 single-KV amplifier is absent on this MLP-only batched
decode path. **fp8 gate/up+down is faithful-at-98% on the batched decode path.**

fp8-ON `gate_llama 128`: **GATE PASS 99.2%** (127/128), B=4 100%, prefix, Paris —
**identical to OFF**, confirming the kill switch cannot leak into `forward_fast`
(the acceptance path). Dual `--fp8-baseline-attr` gate: **N/A** (see §1).

## 4. Projected saving (sizing only — not the acceptance metric)

Focused B=16 decode A/B, CUDA-event GPU time **under graph**, round-blocked (12
rounds × 50); two `BatchedGraphDecoder`s (fp8-ON weights quantized during eager
warmup before capture); only the two MLP GEMMs differ ⇒ whole-step delta = realized
gate/up+down fp8 saving.

| measurement | OFF (bf16) | ON (fp8) | saving |
|---|---|---|---|
| whole decode step (graph, ms/step) | **4.8892** | **4.7907** | **0.0985 (2.01%)** |
| isolated 2-GEMM/layer @M=16 (graph, µs) | 68.40 | 63.24 | 5.16/layer → **0.165 ms/step** |
| isolated 2-GEMM/layer @M=512 (graph, µs) | 160.94 | 128.13 | 32.81/layer → **1.05 ms/step** |

**Projected c16 ceiling: +1.55%** (`0.781 · 0.0985 / 4.977`).

**Mechanism / honest caveat.** At the B=16 decode shape (**M=16**) the projection
GEMMs are latency/occupancy-bound, not fully HBM-bound, so halving the weight bytes
reclaims only ~2–7% — far below the idealized "halve traffic → ~+30% c16" roofline
projection (which assumed a bandwidth-bound GEMM). The fp8 payoff **scales with M**
(M=512 → ~20%, 1.05 ms/step). The eager 2-GEMM microbench showed fp8 *slower*
(88 vs 63 µs) — a launch-bound artifact (per the profiling skill; the graph number
is authoritative). **Consequence for the follow-on consumer:** at this decode shape
the rowwise `_scaled_mm` fp8 path projects **+1.55% c16, below the consumer's ≥5%
bar** — the consumer would need a larger-M regime or a better small-M fp8 GEMM to
realize the roofline projection. This probe's job (qualify faithfulness) succeeded;
the sizing says the fp8 thread is numerically viable but *not* a headline B=16
decode win as implemented.

## 5. Baselines + final guardrails (tip unchanged)

Reference bf16 **c16 baseline arm** (server `omoe.serve_openai --arch llama … --port
18133 --capacity 16 --max-len 2048`, VibeSys c16 benchmark, warmup discarded, median
of the stable runs): **2644.62 tok/s** (runs 4× 2504.98 / 2672.72 / 2616.52 /
2813.07; warmup 1500.63 discarded; **0 failed**). Reference only.

| guardrail | baseline (tip) | final (fp8 wired, default OFF) |
|---|---|---|
| `gate_llama 128` (default path) | PASS 127/128 = 99.2%, 4.63 ms/tok | **PASS 127/128 = 99.2%, 4.81 ms/tok** |
| negative control | convicts (89.1% / 92.2%) | **convicts (89.1% / 92.2%)** |
| guard self-check | — | **PASS** (no WARN/VIOLATION) |
| smoke | PASS | **PASS** |
| B=1 TG@4096 / @8192 (`--path fast`) | 4.881 / 5.037 (noise-valid) | median 4.876 / 5.076 (see note) |

**B=1 TG note.** The B=1 TG path is `forward_fast`, which this change does **not**
touch (fp8 is `forward_static_batched`-only, default OFF) ⇒ byte-identical to tip.
Both the final capture and its one retry were flagged **noise-invalid** by a single
transient max spike (span 0.44 / 0.52 ms > 0.30 ms budget) while the **medians stay
on-tip** (TG@4096 4.876/4.881 vs 4.881 baseline). GPU verified exclusive (0 other
processes) — intrinsic box jitter, **not a regression**. Per the budget ("one
invalid capture retried once then STOP"), the retry is exhausted; no tip code path
changed, so this is a measurement artifact, not a guardrail failure of the change.

## 6. Judgement (decision protocol step 5)

**ENABLE.** fp8 gate/up+down decode-GEMM path wired env-gated **default-OFF**,
guard-clean, default bf16 tip unchanged (gate PASS + control convicts), and
**faithful-at-98%** on the batched decode path (99.102%, +28-token margin) with a
measured saving (0.0985 ms/step, +1.55% projected c16). This is durable fp8
substrate qualified for the follow-on c16 consumer. No default-ON flip, no c16 WIN
A/B (that is the separate `precision=fp8` consumer, which needs ≥5% exact c16 and
— per §4 — a larger-M regime or a better small-M fp8 GEMM to get there).

- Variants kept with VERDICT docstrings: `llama_decode_mlp_fp8` (ENABLE, env-gated
  OFF) in `omoe/backends/fp8_gemm.py`.
- What would reopen a STOP (n/a here — it ENABLED): a razor failure (<98%) would
  keep the path OFF with a STOP docstring; the recorded margin (+28) is the reopen
  evidence for the consumer.
- Recipe verdicts consulted: `fp8-b1-stage1-razor…` (ANTI — precondition B=1-single-KV
  did NOT hold on this batched MLP-only path; HELD as predicted), `blockscaled-fp8-scope-by-M`
  (CONDITIONAL — used rowwise not UE8M0; HELD). No new recipe drafted: the outcome
  (batched-decode MLP fp8 is faithful; small-M realizes little) is an instance of the
  two existing recipes' predictions, not a new mechanism.

Files (committed, worker-owned): `omoe/model_llama.py`, `omoe/backends/fp8_gemm.py`.
Measurement artifacts (uncommitted, `runs/llama31-b200-serve-fp8-gate-probe-claude-r2/`):
`focused_fp8_ab.py`+`.json`, `graph_gemm_ab.py`+`_m16/_m512.json`, `tg-*.json`,
`c16-bf16-baseline-*.json`, `serve-bf16-baseline.log`.

TASK-DONE llama31-b200-serve-fp8-gate-probe-claude-r2
