---
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: P0-OMOE
backlog_status: ELIGIBLE
win_bar: "ENABLE = omoe Pi05 load+eager forward+family gate PASS+e2e median; stretch WIN = omoe e2e within 2x of mizar eager anchor 810.2 ms"
headroom_citation: "new family bring-up — no tip yet; mizar same-box eager 810.2 ms is EXTERNAL anchor only (runs/pi05-orin-bringup/RESULT.md)"
budget_limit: "one worker, <=8h wall; prefer ENABLE vertical slice over feature parity"
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring up π₀.₅ (Pi05) **inside omoe** on Jetson Orin (Phase-0)

**Slug:** `pi05-omoe-orin-bringup`
**Role:** new-model-family substrate port (like Llama), **NOT** a mizar-robo optimize task
**Hardware:** 1× NVIDIA Jetson Orin (sm_87)
**Weights:** `/home/wwxq/Projects/models/pi05_libero_base`
**Engine:** **omoe** under `/home/wwxq/anonymous/omoe` (worktree)
**External anchor (read-only):** mizar-robo — do **not** edit it to chase latency

> Owner correction: previous campaign wrongly treated mizar as the tip. Abort that
> mindset. You are adding Pi05 support **to omoe**, the way `model_llama.py` /
> `gate_llama.py` added Llama. mizar numbers are comparison only.

---

## 0. Why

- omoe today is LLM decoder–shaped (Qwen3 / Qwen3.5 / Llama). Pi05 is a VLA
  (SigLIP + Gemma L + flow-matching A). It needs a real port.
- Same-box mizar already runs Pi05 (~810 ms eager) — use as **anchor**, not code
  to optimize.
- After ENABLE, later tasks optimize **omoe's** Pi05 path toward mizar parity.

## 1. Success criteria

| Verdict | Criteria |
|---|---|
| **ENABLE** | (1) `omoe/loader_pi05.py` (or equivalent) loads `pi05_libero_base`. (2) `omoe/model_pi05.py` eager **oracle** `forward` runs and returns actions shaped like `(B, H, D)` or `(H, D)` with H≈50, D≈32. (3) `python -m omoe.gate_pi05` PASS under the contract below + a negative control that fails. (4) `python -m omoe.bench_pi05` (or equivalent) records median-of-5 e2e ms. (5) RESULT.md cites same-box **mizar** median if measurable without editing mizar; else cite `runs/pi05-orin-bringup/RESULT.md` 810.2 ms as frozen prior. (6) Register oracle symbols in `orchestrate/guard.py` `MODEL_SPECS`. |
| **WIN** (stretch) | ENABLE + omoe median ≤ 2× mizar eager anchor (≤1620 ms) on documented apples-to-apples obs, **or** clear roofline note why not. |
| **STOP** | Hard blocker (weights/tokenizer/vision deps) after documenting unblock steps — still write RESULT. |

## 1b. Gate contract (VLA — not LLM top-1)

Teacher-forced token top-1 does **not** apply. Define and implement in `gate_pi05`:

1. **Oracle self-consistency:** two eager oracle runs with identical seeded inputs → actions agree within atol/rtol you document (or exact if deterministic).
2. **Candidate vs oracle:** if `forward_fast` exists, agreement ≥ documented bar (e.g. max abs err / max\|y\| ≤ threshold, or cosine ≥ bar). Phase-0 may ship oracle-only with candidate=`forward`.
3. **Negative control:** deliberately break a weight or skip a stage → gate must FAIL.
4. **Shape / finite:** actions finite; shape matches config.

Print a single clear `GATE PASS` / `GATE FAIL` line.

## 1c. Metric block

```yaml
cell: 10
primary_metric: e2e_infer_ms
l1_command: |
  python -m omoe.bench_pi05   # or the module you land; median of 5 after warmup
l2_guardrails: |
  python -m omoe.gate_pi05
  python -m omoe.smoke        # must still PASS for repo floor (extend smoke if needed)
repeats: 5
noise_budget: 2% or 5 ms
```

## 2. Non-negotiables

- **Do not** edit Qwen3 / Llama oracle `forward` or `omoe.gate` / `gate_llama` semantics.
- **Do not** optimize by patching mizar-robo. Reading mizar for architecture reference is OK.
- New Pi05 oracle is sacred once gate-green — guard must freeze it.
- Reuse omoe `ops/` (rmsnorm/rope/…) where the Gemma subgraph matches; SigLIP + flow
  matching need new code paths.
- Prefer legible vertical slice over full mizar feature parity (no CUDA graph required
  in Phase-0).
- This box has **no conda**. Use:
  ```bash
  export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
  export TMPDIR=/home/wwxq/anonymous/ane-data/tmp
  source /home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/activate
  # work from the omoe worktree root; package name is omoe
  ```
- Tokenizer file may be named `paligemma_tokenizer.model` — handle in loader.
- Ignore spawn boilerplate that says “accept only omoe.gate” for Qwen — **your**
  accept authority is `omoe.gate_pi05` as declared above.

## 3. Minimal file list (mirror Llama)

```
omoe/model_pi05.py       # oracle forward (+ optional forward_fast)
omoe/loader_pi05.py      # HF/LeRobot pi05 weights + vision/lang/expert
omoe/gate_pi05.py        # GATE PASS contract above
omoe/bench_pi05.py       # B=1 e2e median-of-5
orchestrate/guard.py     # MODEL_SPECS entry for model_pi05 oracle
```

Optional: extend `omoe/smoke.py` imports so smoke stays green.

## 4. Work plan (order flexible; do not skip MEMORY→EVIDENCE)

1. MEMORY — read `PHILOSOPHY.md`, `omoe/model_llama.py`, `omoe/gate_llama.py`,
   mizar `models/pi05/` **as reference only**.
2. EVIDENCE — confirm weights path; skim config (`type: pi05`, variants).
3. Port loader + eager oracle (V→L→A or equivalent clear stages).
4. Gate + neg-control.
5. Bench median e2e; record mizar anchor comparison.
6. RESULT.md + commit + `TASK-DONE pi05-omoe-orin-bringup`

## 5. Report

- Modules landed + how to run gate/bench
- Gate contract numbers
- omoe median ms (+ mizar anchor)
- Env manifest (torch/cuda/GPU CC warning)
- What was reused from `ops/` vs invented
- Explicit statement: mizar was not modified

## 6. Finish

1. Commit on `task/pi05-omoe-orin-bringup`
2. Write `RESULT.md`
3. Print `TASK-DONE pi05-omoe-orin-bringup`
