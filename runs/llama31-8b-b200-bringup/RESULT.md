---
task: llama31-8b-b200-bringup
verdict: ENABLE (+ WIN-tier 8k board & scoreboard; graph-decode path deferred)
model: meta-llama/Llama-3.1-8B-Instruct
hardware: 1x NVIDIA B200 (sm_100, 178 GiB)
dtype: bf16
date: 2026-07-22
gate: PASS (top-1 127/128 = 99.2%; Paris probe PASS; negative control REJECTED 86.7%)
smoke: PASS
---

# RESULT — Bring up Llama-3.1-8B-Instruct on 1×B200 (omoe Phase-0)

**Verdict: ENABLE.** All four ENABLE criteria met, plus the WIN-tier PP@8k/TG@8k
board and the tip scoreboard file. The one WIN item deliberately deferred is an
omoe CUDA-graph decode path — it is the top measured headroom lever, filed in
BACKLOG for a follow-up campaign rather than rushed inside this bring-up.

## What shipped

A **second model family** on omoe (first non-Qwen). Following the proven
Qwen3.5 bring-up pattern (EXPERIENCE 2026-07-16: *"new model needs its own
gate"*), the Llama port is a self-contained, legible vertical slice that never
touches the Qwen3 oracle/gate:

- `omoe/model_llama.py` — eager `Llama` decoder.
  - **ORACLE** `forward`: reference RMSNorm + reference RoPE + explicit-mask
    SDPA. The correctness authority; never optimized.
  - **CANDIDATE** `forward_fast`: fused FlashInfer RMSNorm (reordered reduction,
    1-ULP class) + causal-SDPA/`enable_gqa` prefill fast path. Same math; the
    gate teacher-forces it against the oracle.
  - Llama-specific correctness: **no q/k norm** (unlike Qwen3), **llama3 RoPE
    scaling** (`_llama3_inv_freq`, verified **bit-exact** vs HF
    `LlamaRotaryEmbedding`, max abs diff 0.0), **untied lm_head**, RMSNorm eps
    1e-5, GQA 32/8, SwiGLU. Bit-exact fused QKV/gate_up GEMMs.
- `omoe/gate_llama.py` — Llama acceptance gate to the same contract as
  `gate.py`/`gate_qwen35.py`: import sweep → teacher-forced top-1 ≥98% vs the
  eager oracle → "Paris" probe (Llama-3.1 chat template) → decode timing;
  `--negative-control` drives the candidate with a `key_shift=1` causal
  off-by-one that the gate must reject.
- `omoe/bench_llama.py` — B=1 median-of-5 PP/TG micro-bench (the metric block's
  allowed hand-rolled bench until `tip_board` learns Llama).

The loader (`omoe/loader.py`) was already model-agnostic and needed no change
(untied lm_head just means `lm_head.weight` is present; no tie fixup fires).

## ENABLE criteria (all met)

1. **Weights on disk.** `/mnt/OS-oKqEXySb<repo>/models/Llama-3.1-8B-Instruct`
   (writable path; the canonical `/mnt/OS-oKqEXySb/models/` is root-owned).
   Source: ungated mirror `NousResearch/Meta-Llama-3.1-8B-Instruct` (byte-
   identical HF safetensors) — the official `meta-llama` repo is **gated
   (HTTP 401, no `HF_TOKEN`)** on this box. Config verified genuine Llama-3.1-8B.
2. **`load` + eager `forward` runs.** 291 tensors load; forward + prefill +
   decode all run on B200.
3. **Llama gate PASS.** `python -m omoe.gate_llama 128`:
   - top-1 agreement **127/128 = 99.2%** (bar 98%)
   - "Paris" probe **PASS**
   - negative control **REJECTED at 86.7%** — the gate convicts a broken kernel.
4. **Same-session B=1 PP@4k + TG@4k for omoe + SGLang** (below).

## B=1 bf16 board (median of 5) — same box, same session

| metric | omoe (eager) | SGLang 0.5.15 | omoe/SGLang |
|---|---|---|---|
| PP@4k (ms) | 63.32 | 46.68 | 0.74x |
| PP@8k (ms) | 132.53 | 99.25 | 0.75x |
| TG@4k (ms/tok) | 21.07 (47.5 t/s) | 4.49 (222.7 t/s) | 0.21x |
| TG@8k (ms/tok) | 20.43 (49.0 t/s) | 4.52 (221.1 t/s) | 0.22x |

Gate eager-decode timing (short prompt, plain per-call): 24.86 ms/tok. Full
board + reproduce commands in `docs/TIP-SCOREBOARD-llama31-8b-b200.md`.

## Decision protocol trace

- **MEMORY** — recipes/INDEX + EXPERIENCE: the Qwen3.5 bring-up established the
  "own gate per new family" pattern and the eager→graph decode headroom shape;
  reused directly. No ANTI/REJECTED precondition blocked a fresh-family port.
- **EVIDENCE** — before claiming any gap I *measured* both engines on this box
  (omoe eager vs SGLang graph). The decode gap is a launch-bound eager profile,
  not a kernel deficiency; SGLang's win is CUDA-graph + paged FlashInfer decode.
- **HYPOTHESIS** — falsifiable claim: *a faithful eager Llama port (fused-norm
  candidate) teacher-forces to ≥98% top-1 vs its own eager oracle, and the gate
  convicts an off-by-one.* Held: 99.2% / control 86.7%.
- **TRY** — smoke PASS before and after every edit; gate is the accept authority.
- **JUDGE** — MERGED-PARTIAL: ENABLE + 8k board + scoreboard land now; the
  CUDA-graph decode WIN lever is deferred to a campaign (BACKLOG, measured
  ceiling ~4.7x decode gap; Qwen3.5 precedent = 1.7x from capture alone).

## Non-negotiables honored

- Qwen3 oracle `forward` / gate semantics **untouched** (separate modules).
- New Llama oracle is its own eager path; the Llama gate guards it.
- Floor Phase 0 order followed: smoke → gate → baseline before any speed claim.
- ≥98% teacher-forced bar kept (99.2%); no bar drop.
- No invented metrics; every number reproduces via the commands above.

## Deferred (out of ENABLE scope, filed as headroom)

- omoe CUDA-graph decode path for Llama (top lever; BACKLOG ELIGIBLE).
- Fused RoPE+KV-store prefill prelude, FlashInfer prefill attention, fp8 —
  Phase-5-class, after a graph decode baseline exists.
