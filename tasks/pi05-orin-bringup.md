---
slug: pi05-orin-bringup
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: P0
backlog_status: ELIGIBLE
win_bar: ENABLE = green load + median e2e ms recorded; WIN stretch = within 10% of Orin Config E 432ms with compile path
headroom_citation: mizar-robo2/docs/guides/performance/optimizations.md Orin AGX table — tip ~416–432 ms vs theoretical ~78 ms (~19% efficiency)
budget_limit: 4h wall / one Orin GPU / ≤3 candidates
gate_module: mizar_robo.scripts.example + shape/timing smoke (no omoe.gate — VLA substrate)
precision: bf16
---

# TASK: Bring up Pi05 on Jetson Orin (Phase-0 baseline)

**Slug:** `pi05-orin-bringup`
**Role:** new-target bring-up (VLA), not a Qwen tip kernel win
**Hardware:** 1× NVIDIA Jetson Orin (sm_87)
**Model:** `/home/wwxq/Projects/models/pi05_libero_base`
**Engine:** `/home/wwxq/Projects/users/caozhisen/mizar-robo`
**Env:** `.venv-gr00t` + SigLIP patch under site-packages transformers

---

## 0. Why

- Local weights exist; prior phyai Orin smoke ~299 ms (raw engine) is a different
  harness. Need a **mizar-robo** B=1 e2e number on this box to open the campaign.
- Orin docs: Config E **432.13 ms**, theoretical **~78 ms** → large recoverable
  share, but Phase-0 only records baseline + env blockers.

## 1. Success criteria

| Verdict | Criteria |
|---|---|
| **ENABLE** (minimum) | (1) Load `pi05_libero_base` on Orin. (2) `vla.infer` returns actions with shape `(horizon, dim)` (expected ~50×32). (3) Median of 5 timed iters after ≥2 warmup written to RESULT. (4) Env notes: torch CC warning, attn backend, `use_mizar_kernel` on/off. |
| **WIN** (stretch) | Also run compile-on Config-E-like path and land within **10%** of 432.13 ms, or beat prior phyai ~299 ms on a documented apples-to-apples config. |
| **STOP** | Blocker after documenting exact error + unblock steps (patch, tokenizer, mizar_kernel wheel, OOM). Still write RESULT. |

Budget: ≤4h wall, 1 GPU. Prefer ENABLE over compile hunt.

## 1b. Metric block

```yaml
cell: 10                       # pi05 / Orin / B=1 e2e latency (proposed)
primary_metric: e2e_infer_ms   # median of 5 after warmup
l1_command: |
  # from mizar-robo root, .venv-gr00t python
  python - <<'PY'
  # VLA(..., model_kwargs={use_compile:False, use_mizar_kernel:False, attn_impl:'sdpa'})
  # 2 warmup + 5 timed; print median inference_time_ms
  PY
l2_guardrails: |
  actions.shape == (50, 32) or documented horizon/dim
  no NaN/Inf in actions
repeats: 5
noise_budget: 2% or 5 ms
```

## 2. Non-negotiables

- Do **not** edit mizar reference/oracle semantics to chase speed.
- Do **not** claim L20 / FP8 numbers as Orin results.
- Record rejects (e.g. missing `mizar_kernel`) with numbers or exact errors.
- Tokenizer: model ships `paligemma_tokenizer.model` — symlink/copy to
  `tokenizer.model` if `_find_tokenizer` fails.

## 3. Option space (reuse-first, cheapest → harder)

1. Eager: `use_compile=False` **and** `compile_v_stage=compile_l_stage=compile_a_stage=False`
   (master switch alone leaves per-stage True), `use_mizar_kernel=False`, `attn_impl=sdpa`.
2. Enable `use_compile=True` (Config D/E style) — stretch WIN; watch Engine thread vs CUDA Graph TLS.
3. If `mizar_kernel` importable: turn on kernels + optional INT8 later (not required Phase-0).

## 4. Report → `RESULT.md`

- Primary median ms + per-iter list
- Load time, peak mem if available
- Env manifest: python / torch / cuda / GPU name / transformers patch applied?
- Blockers + next backlog proposals (P1 compile ladder, P2 INT8)

## 5. Finish

1. Write `RESULT.md` under `runs/pi05-orin-bringup/` (or task worktree).
2. Print: `TASK-DONE pi05-orin-bringup`
