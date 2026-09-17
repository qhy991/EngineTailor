# TASK: Close PP@4k/8k vs SGLang (llama-bench PP/TG methodology) — Qwen3-4B / B200

> **Not a toy cell.** Prior paper-close and short-prompt gates (64–256) are
> insufficient for the claim surface. This task uses the same **4k / 8k depth
> methodology** as the Qwen3.5 RTX5070 campaign and `omoe.bench_pp_tg`:
> measure **PP** (prefill wall) and **TG@depth** (decode after warm KV), then
> optimize the **losing PP cells** without regressing TG or the short-ctx gate.
>
> Amendment to saturation stop: user explicitly re-opened optimize work on the
> **PP@4k/8k** cell (2026-07-17). Do not reopen unrelated decode-GEMM cycles.

## 1. Target (fixed — do not change)
- Model:     Qwen/Qwen3-4B (bf16), `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware:  **1x NVIDIA B200, exclusive GPU** (no concurrent benches)
- Workload methodology (mandatory harness):

  ```bash
  # Primary scoreboard — 4k and 8k (like RTX5070 gen@4k/@8k reporting)
  python -m omoe.bench_pp_tg --engine both --depths 4096,8192 --n-gen 128 \
    --repeats 5 --warmup 2 --json

  # Optional corroboration (≤8k ladder already used in paper-close)
  python -m omoe.bench_pp_tg --engine both --depths 3000,5000,8000 --n-gen 128 \
    --repeats 3 --warmup 2 --json
  ```

  Definitions:
  - **PP** = prefill-only wall at `depth` (ms and tok/s)
  - **TG@depth** = prefill `depth` (unscored) then generate 128 tokens; report
    decode ms/step and tok/s over decode steps only

- Known standing (2026-07-16 B200, depths 3k/5k/8k — order of magnitude):
  - PP: **SGLang ahead** (e.g. ~22.6/36.9/63.5 ms vs omoe ~27.4/48.8/82.3)
  - TG: **omoe ahead** (~2.8–3.0 vs ~3.5–3.8 ms/step)
  - Short prefill (≤256) and B=1 decode gate already strong — **not the goal**

- Success metric (WIN requires all):
  1. **PP@4096 and PP@8192**: omoe ≤ SGLang on the same machine, same day
     (`bench_pp_tg --engine both`), median-of-5, exclusive GPU; **OR**
     closed time-accounting proving residual PP gap is out of scope with a
     written roofline (not hand-waving).
  2. **TG@4096 and TG@8192**: no regression vs pre-change omoe baseline
     (≤ +2% ms/step).
  3. Short-ctx acceptance still green: `python -m omoe.gate 128` → GATE PASS
     (top-1 ≥98%), oracle untouched (`orchestrate/guard.py` clean).

- Goal headline: ship ≥1 PP win at **both** 4k and 8k vs SGLang, keep TG lead.
- Out of scope: batched B≥16 prefill rewrite (separate task); weight quant;
  multi-GPU; reopening short-ctx-only micro-opts that do not show up on PP@4k/8k.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never edit the reference oracle (`forward` /
  frozen judges). Prefer `forward_prefill` / graph prefill path edits.
- REUSE BEFORE YOU BUILD (FlashInfer, sgl-kernel, SDPA backends, existing
  bucketed graph prefill). Custom kernels need a measured PP@4k/8k gap.
- Every candidate: smoke → `gate 128` → **then** `bench_pp_tg` at 4096,8192.
  A short-ctx gate win without PP@4k/8k numbers is **not** a WIN.
- Exclusive GPU; median-of-5 on the scoreboard; paste environment manifests.
- Keep rejects with VERDICT docstrings.

## 3. Judges / harness
- `python -m omoe.smoke`
- `python -m omoe.gate 128` (and 256 before finish)
- `python -m omoe.gate --negative-control`
- Scoreboard: `python -m omoe.bench_pp_tg --engine both --depths 4096,8192 ...`
- Profile PP bottleneck: `python -m omoe.profile` / prefill path Kineto as needed
- FIRST: record **main** baseline PP/TG@4k/8k + SGLang same-day anchors in
  RESULT.md **before** any code change.

## 4. Loop
1. Baseline both engines at 4096 & 8192 (table in RESULT.md).
2. Profile omoe PP@8192 — where is wall (attn / GEMM / launch / host)?
3. One candidate at a time → gate → PP/TG scoreboard → keep or discard.
4. Stop on WIN (§1) or closed roofline on PP residual.

## 5. Option space (ordered hints — measure, don't cargo-cult)
0. Confirm bucketed graph-prefill covers 4096/8192 buckets; extend buckets if
   capture misses and falls back to eager.
1. Prefill attention path at L==T (causal SDPA / FlashInfer prefill / fusion) —
   long-prefill task already cut 2k/4k once; extend to 8k.
2. Reduce prefill launch count (fused norm/rope already on path — check 8k
   profile for remaining tiny kernels).
3. Avoid host sync / unnecessary KV mirrors in `GraphDecoder.prefill`.
4. Do **not** trade away TG for PP; if a change hurts TG@8k >2%, reject.

## 6. Report (RESULT.md)
- Baseline + final PP/TG tables for 4096 & 8192 (omoe + SGLang).
- Each candidate: gate %, PP deltas, TG deltas, verdict.
- Winner files + final numbers; or roofline stop argument.
- Cost: wall-clock, candidates, gate runs; print `TASK-DONE qwen3-4b-b200-pp-tg-4k8k`

## 7. Environment
```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
export CUDA_VISIBLE_DEVICES=<idle GPU>
source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate sglang
```
