---
slug: llama31-8b-b200-bringup
campaign_phase: correctness_baseline
campaign_cell_status: PROPOSED
backlog_id: L1
backlog_status: BLOCKED
gate_module: omoe.gate_llama
precision: bf16
budget_limit: 8h / one GPU
headroom_citation: pending exclusive-GPU nsys attribution
---

# TASK: Bring up Llama-3.1-8B-Instruct on 1×B200 (omoe Phase-0)

**Slug:** `llama31-8b-b200-bringup`  
**Role:** new-target substrate (model port + baseline), NOT a Qwen tip kernel win  
**Hardware:** 1× NVIDIA B200 (paper used H100; this box has B200 — report as B200)  
**Model:** `meta-llama/Llama-3.1-8B-Instruct` (GQA 32/8, no QK-norm, llama3 RoPE scaling)

VibeServe paper (arXiv 2605.06068) Scenario A is Llama-3.1-8B-Instruct @ H100 vs
vLLM/SGLang. This task starts the **ANE counterpart**: get an eager oracle +
gate + first PP/TG board on **this** box so a later campaign can chase parity.

---

## 0. Why

- Qwen3-4B / B200 tip is saturated on several cells; next verification of the
  auto-optimization loop needs a **second model family**.
- Paper-comparable family is Llama-3.1-8B-Instruct. Weights are **not** on
  `/mnt/OS-oKqEXySb/models/` today (only `Qwen3-4B`, `GLM-5.2-NVFP4`).
- omoe today is Qwen3(+Qwen3.5) shaped — Llama needs a real port (loader +
  `forward` without q/k norm; rope scaling).

---

## 1. Success criteria (ENABLE / WIN)

| Verdict | Criteria |
|---|---|
| **ENABLE** (minimum ship) | (1) Weights on disk under `/mnt/OS-oKqEXySb/models/Llama-3.1-8B-Instruct` (or documented path). (2) `load` + eager `forward` runs. (3) A Llama-specific gate (new module or flag) PASS with teacher-forced top-1 ≥98% vs that eager oracle + neg-control convicts. (4) Same-session **B=1** PP@4k + TG@4k (bf16) numbers for omoe + SGLang (or clear SGLang blocker). RESULT.md + EXPERIENCE one-liner. |
| **WIN** (stretch) | Also PP@8k + TG@8k; omoe graph decode path exists; tip scoreboard file `docs/TIP-SCOREBOARD-llama31-8b-b200.md` started. |
| **STOP** | HF download blocked (no license/token) **after** documenting the exact error and the command to retry once `HF_TOKEN` is set — still write RESULT with STOP + unblock steps. Do not invent fake metrics. |

Budget: ≤8h wall, 1 GPU. Prefer ENABLE vertical slice over full Qwen feature parity.

---

## 2. Metric block (`docs/METRIC-CONTRACT.md`)

```yaml
cell: 1                          # Phase-0 decode/prefill baseline for a NEW model
primary_metric: tg4k_bf16_ms_tok # and record pp4k_bf16_ms
l1_command: |
  # After bring-up: measure with whatever bench entry you land
  # (extend tip_board / bench_pp_tg --arch llama if needed)
l2_guardrails: |
  python -m omoe.gate   # or the new llama gate module — must PASS
repeats: 5
noise_budget: 0.5% or 0.3 ms
```

Until `tip_board` knows Llama, a hand-rolled median-of-5 bench is OK if
commands are pasted in RESULT.

---

## 3. Non-negotiables

- **Do not** touch Qwen3 oracle `forward` / existing gate semantics for Qwen.
- New Llama oracle is its own eager path; guard must protect it once landed.
- Follow floor Phase 0: vendor probe → smoke → gate → anchors before claiming speed.
  Run `python scripts/probe_vendor_env.py --require --out runs/llama31-8b-b200/vendor-env.md`.
- `docs/METRIC-CONTRACT.md` accuracy: keep ≥98% teacher-forced; no bar drop.
- Do **not** `pip install` tip packages in-session; deepen under `vendor/` only.
- Vendor deepen (FlashInfer etc.) OK **after** oracle+gate green.
- Env: `conda activate sglang`. **Override** model dir — spawn defaults to Qwen:

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Llama-3.1-8B-Instruct
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
```

---

## 4. Work plan (you choose order; do not skip MEMORY→EVIDENCE)

1. **MEMORY** — skim `PHILOSOPHY.md`, `docs/METRIC-CONTRACT.md`,
   `docs/OPTIMIZATION-FLOOR-checklist.md` Phase 0, vibesys
   `examples/model-serving/Llama-3-8B/OBJECTIVE.md` (serving metric is
   concurrency-16 tok/s — **not** required this task; ANE uses PP/TG first).
2. **Download** — `hf download meta-llama/Llama-3.1-8B-Instruct --local-dir ...`
   If gated: stop with clear unblock (`huggingface-cli login` / accept license).
3. **Port** — config+safetensors loader; eager decoder (RMSNorm, RoPE w/
   llama3 scaling, GQA, SwiGLU, tied/untied lm_head as config says). **No
   QK-norm** (unlike Qwen3).
4. **Gate** — teacher-forced top-1 vs eager; Paris-style probe if applicable;
   neg-control.
5. **Baseline** — bf16 B=1 PP@4k + TG@4k vs SGLang same box when possible.
6. **Record** — CAMPAIGNS proposal line for a new cell (owner flips); BACKLOG
   empty or with first ELIGIBLE lever only if measured headroom exists.

---

## 5. Out of scope (this TASK)

- Full OpenAI HTTP server / VibeServe concurrency-16 protocol (later campaign).
- FP8 / DeepGEMM (Phase 5 later).
- Matching paper’s H100 absolute numbers (different GPU).
- Editing Qwen tip path for “shared” wins.

---

## 6. Finish

Commit on `task/llama31-8b-b200-bringup`, write `RESULT.md` (front-matter with
verdict), print `TASK-DONE llama31-8b-b200-bringup`.
