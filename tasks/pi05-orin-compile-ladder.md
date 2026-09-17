---
campaign_phase: path_bringup
campaign_cell_status: OPEN
backlog_id: P1
backlog_status: ELIGIBLE
win_bar: ">=5% e2e or >=20 ms absolute vs Phase-0 tip 810.2 ms (eager); stretch within 10% of Orin Config E 432.13 ms"
headroom_citation: "Phase-0 tip 810.2 ms vs Orin Config E 432.13 ms (~1.88x) and theoretical ~78 ms; mizar-robo2/docs/benchmarks/orin.md + docs/guides/performance/optimizations.md"
budget_limit: "one worker session, <=6h wall, <=4 candidates; bar missed -> STOP in RESULT, no self-extend"
gate_module: "mizar_robo timed e2e (median of 5) + actions.shape/(finite) smoke; NOT python -m omoe.gate"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Pi05 Orin path bring-up — compile / Config-E ladder (P1)

**Slug:** `pi05-orin-compile-ladder`
**Role:** tip-path infrastructure for optimization (compile + reproducible bench), then first measured wins
**Hardware:** 1× NVIDIA Jetson Orin (sm_87, this box)
**Model weights:** `/home/wwxq/Projects/models/pi05_libero_base`
**Engine (substrate):** `/home/wwxq/Projects/users/caozhisen/mizar-robo`
**Python:** `/home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/python`
**Prior RESULT:** `runs/pi05-orin-bringup/RESULT.md` (ENABLE, median **810.2 ms** eager)

> This campaign uses **omoe orchestration** but the runtime is **mizar-robo** (VLA).
> Do **not** run `python -m omoe.smoke` / `omoe.gate` as accept authority — they are LLM gates.
> Do **not** edit omoe Qwen/Llama oracle code. Optimize / configure mizar-robo tip path.

---

## 1. Target (fixed)

- **Workload:** B=1, 3 cameras 224², state dim 32, prompt `"pick up the object"`, `num_flow_steps=10`
- **Primary metric:** `inference_time_ms` median of 5 timed iters after ≥2 warmup
- **Phase-0 tip (must beat for WIN):** **810.2 ms** eager (`compile_*=False`, `use_mizar_kernel=False`, `attn_impl=sdpa`, no prefix cache)
- **Goal:** Land a **reproducible compile-on tip path** that clears WIN bar vs 810.2 ms, or STOP with evidence. Stretch: within 10% of Config E **432.13 ms**.
- **Out of scope:** FP8 (needs sm≥89), training, porting Pi05 into omoe LLM tip, LIBERO full suite (optional smoke only if env present)

## 1b. Metric block

```yaml
cell: 10
primary_metric: e2e_infer_ms
l1_command: |
  # Use the harness script you land under mizar-robo or runs/<slug>/bench_pi05_orin.py
  # Must print median_ms=... and actions.shape
l2_guardrails: |
  actions.shape == (50, 32)
  no NaN/Inf
  load succeeds with documented model_kwargs
repeats: 5
noise_budget: 2% or 5 ms
```

## 2. Environment (this box — non-negotiable)

```bash
export MIZAR_ROOT=/home/wwxq/Projects/users/caozhisen/mizar-robo
export PI05_CKPT=/home/wwxq/Projects/models/pi05_libero_base
export PY=$MIZAR_ROOT/.venv-gr00t/bin/python
# SigLIP patch must be present (already applied once); if check fails:
#   cp -r $MIZAR_ROOT/patches/transformers/* \
#     $($PY -c 'import transformers,os;print(os.path.dirname(transformers.__file__))')/
# Tokenizer name:
#   ln -sfn $PI05_CKPT/paligemma_tokenizer.model $PI05_CKPT/tokenizer.model
```

**Critical config lesson from Phase-0:**
- `use_compile=False` alone is **NOT** eager — per-stage `compile_v/l/a_stage` default True.
- For eager: set all of `use_compile=False` and `compile_v_stage=compile_l_stage=compile_a_stage=False`.
- Engine runs infer on a **worker thread**; `torch.compile` + CUDA Graph (`reduce-overhead`) hit `AssertionError` in cudagraph TLS. Prefer: (a) compile modes that avoid cudagraph trees, (b) main-thread infer bypassing Engine thread, or (c) document STOP if unblocked only with code change — keep change surgical.

`mizar_kernel` is **not installed** here. Keep `use_mizar_kernel=False` unless you successfully install/import it in ≤1 attempt; else SKIP and note in RESULT.

There is **no conda** on this box. Ignore any spawn hint about `conda activate sglang`. Use `$PY` above.

## 3. Success criteria

| Verdict | Criteria |
|---|---|
| **ENABLE** | Reproducible bench script + compile-on (or documented alternate tip) path runs end-to-end; median recorded; vs 810.2 written; CUDA-graph/thread issue resolved or clearly blocked with unblock steps |
| **WIN** | ENABLE + median ≤ 810.2 × 0.95 **or** ≤ 810.2 − 20 ms (same-session A/B preferred) |
| **STOP** | Budget exhausted or hard blocker (sm87 wheel / cudagraph TLS) after documenting evidence — no pivot to INT8 (that is P2) |

## 4. Option space (reuse-first)

1. Re-measure Phase-0 eager tip (confirm ~810 ms) — baseline.
2. Compile-on Config D/E style with `attn_impl=sdpa`, `use_mizar_kernel=False`; fix thread/cudagraph issue.
3. Prefix cache ON vs OFF (same compile tip) — only if compile path green.
4. Do **not** start INT8 in this task (P2).

## 5. Report → RESULT.md in worktree root

- Before/after median ms + iter list
- Exact `model_kwargs`
- How CUDA-graph/thread issue was handled
- Env: python/torch/GPU warning about CC 8.7
- Cost: wall clock, candidates tried
- Print: `TASK-DONE pi05-orin-compile-ladder`

## 6. Finish

1. Commit on `task/pi05-orin-compile-ladder` (mizar changes: prefer documenting patches / scripts in this worktree `runs/` or a branch note — if you must edit mizar-robo, keep diffs minimal and cite paths in RESULT).
2. Write RESULT.md
3. Print `TASK-DONE pi05-orin-compile-ladder`
