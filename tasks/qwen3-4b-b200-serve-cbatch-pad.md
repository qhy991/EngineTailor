---
campaign_phase: serving-c16-bringup
campaign_cell_status: OPEN
backlog_id: S1b
backlog_status: ELIGIBLE
win_bar: ">=5% VibeSys-protocol aggregate_throughput vs tip serve_openai (S1 ENABLE tip: FIFO same-length prefill_slots default-ON); same-session A/B; stretch = within 5% of same-day VibeSys anchor"
headroom_citation: "S1 RESULT 2026-07-23: FIFO uniform-length admit ENABLE but e2e ~parity (diverse prompts → G≥2 rare). Microbench 7–18× when G≥2 fires. Remaining gap to VibeSys ~1592 vs tip ~1061–1378 (noise large). Attack = pad-to-bucket / masked batched admit so G rises under VibeSys rate=1 mixed lengths. ANTI from S1: length-reorder queue; per-admit multi-GB KV alloc. CAMPAIGNS cell 9 OPEN."
budget_limit: "1 worker session, <=6h wall, <=5 candidates; bar missed → STOP (no auto-respawn)"
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Qwen3-4B / B200 — S1b pad-to-bucket admit for VibeSys c16

## 0. Why this task exists

S1 landed **ENABLE** (not WIN): `BatchedGraphDecoder.prefill_slots` + FIFO
same-length prefix admit is default-ON and microbench-correct (7–18×), but
under the VibeSys HTTP protocol (Poisson `rate=1`, diverse prompt lengths)
same-length `G≥2` almost never appears, so e2e `aggregate_throughput` stayed
within noise of tip.

This task attacks that **arrival-shape** failure: raise effective batched
admit hit-rate via **pad-to-bucket** (or equivalent masked/padded batched
prefill) without the S1 ANTIs.

Read first: `runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md`.

## 1. Target (fixed; do not change)

- Model: `Qwen/Qwen3-4B`, **bf16** (do **not** enable `ANE_PREFILL_GEMM=fp8`
  for the primary claim)
  - `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
- Hardware: 1× NVIDIA B200 (`sm_100`), exclusive GPU under flock
- Environment: conda `sglang`, torch `2.11.0+cu130`
- Workload: OpenAI HTTP continuous-batch serve, VibeSys protocol exactly
- Out of scope: FP8 tip scoreboard, B=1 TG tip fight, Llama serve path,
  identical-row decode fastpath as a “win”, editing gate/oracle/harness

## 1b. Metric block (REQUIRED)

```yaml
cell: 9
primary_metric: vibesys_c16_aggregate_throughput_tok_s
l1_command: |
  python -m omoe.serve_openai --arch qwen3 --host 127.0.0.1 --port 18134 \
      --capacity 16 --max-len 2048
  # VibeSys workspace (read-only drive):
  # $HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace
  uv run python accuracy_checker/checker.py --url http://127.0.0.1:18134
  uv run python benchmark/benchmark.py --url http://127.0.0.1:18134 \
      --concurrency 16 --duration 20 --max-tokens 128 --temperature 0 \
      --output-json /tmp/omoe_c16_pad.json
l2_guardrails: |
  python -m omoe.smoke
  python -m omoe.gate 128
  python -m omoe.gate --negative-control
  python -m omoe.bench_pp_tg --arch qwen3 --depths 64,4096 --n-gen 128 \
      --repeats 5 --warmup 2 --engine omoe --no-record
repeats: 3
noise_budget: "S1 saw ~±15% on aggregate; use median of 3 duration=20 runs; claim WIN only if cand median ≥ 1.05× tip median in the SAME session"
```

**Headline WIN bar (L1):** cand median `aggregate_throughput` ≥ **1.05 ×**
same-session tip median (tip = current default-ON S1 path, kill-switch off).

**Accuracy bar:** VibeSys `accuracy_checker` PASS (thinking disabled).

## 2. Measured gap and bottleneck evidence (do not invent)

From S1 RESULT (cite, do not re-litigate):

| fact | number / lesson |
|---|---|
| Microbench G=8,T=64 batched vs serial | **18.4×** |
| E2e tip vs FIFO cand (paired) | **~parity** (noise dominates) |
| Why | diverse lengths → FIFO same-length prefix almost always G=1 |
| ANTI | length-priority reorder; per-admit staging KV alloc |
| INVALID this session | `ANE_SERVE_ADMIT_GATHER_MS` (wrong cwd) — optional S1c fallback only if pad fails early |

Decode TPOT already ≈ VibeSys (~9 ms). Primary remaining lever for this cell
is **admit / TTFT under mixed lengths**.

## 3. Success criteria

Accept **WIN** only if all are true:

1. L1 ≥5% vs same-session tip median (3× duration=20).
2. Accuracy checker PASS; 0 transport errors.
3. `smoke` PASS; `gate 128` → **GATE PASS**; negative control convicts.
4. B=1 TG@64 and TG@4096 regress ≤3% vs tip (or ≤0.1 ms if looser).
5. `ANE_IDENTICAL_BATCH_FASTPATH=0` under c16.
6. Padded path must be **correct**: first-token / KV for each real length must
   match serial `prefill_slot` (bit-exact or gate-faithful); pad tokens must
   not leak into real positions’ attention or into copied KV beyond `T_i`.

If (1) unreachable in budget: **STOP** / PARTIAL. Microbench-alone ≠ WIN.

## 4. Ground rules

- Work only in this task worktree. Never edit the reference oracle,
  `harness.py`, gate semantics, or bench measurement definitions.
- REUSE FIRST: extend `prefill_slots` / `forward_prefill_batched` (or a thin
  sibling) for **padded uniform T_bucket** with per-row true lengths; prefer
  flashinfer ragged/varlen attn if already wired; else explicit pad + mask.
- Staging KV: **grow-once / reuse** (S1 ANTI).
- FIFO wait-order among admitted jobs (do **not** length-reorder the queue).
- Kill-switches: keep `ANE_SERVE_BATCHED_PREFILL`; add e.g.
  `ANE_SERVE_PAD_BUCKET=0` or bucket list env for the new path.
- Idle GPU only; flock; same-session A/B.
- No in-worker `pip install` of tip packages.

## 5. Required first measurements (before any edit)

```bash
export ANE_MODEL_DIR=$DATA/models/Qwen3-4B
export CUDA_VISIBLE_DEVICES=<idle B200>
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sglang
cd <worktree-root>

python -m omoe.smoke
python -m omoe.gate 128
python -m omoe.gate --negative-control

# Tip baseline = S1 default-ON path (ANE_SERVE_BATCHED_PREFILL=1, pad OFF)
python -m omoe.serve_openai --arch qwen3 --host 127.0.0.1 --port 18134 \
    --capacity 16 --max-len 2048
# accuracy + 3× benchmark → tip median
```

In RESULT draft before coding:
- Count / estimate how often waiting jobs share a length bucket under the
  protocol (log admit G and lengths for one duration=20 run).
- Confirm health `mode=cbatch`.

## 6. Option space (reuse-first — cheapest → harder)

Try in order; stop at first WIN.

1. **PRIMARY — Pad-to-bucket admit (FIFO).** When ≥2 waiting jobs fall in the
   same length bucket (e.g. ceil to 16/32/64/128), pad to `T_bucket`, run one
   batched prefill, copy only `[:T_i]` KV per slot, sample first token at each
   row’s **real** last position. Default buckets via env; document choice.
2. **S1c fallback — gather window re-score** (`ANE_SERVE_ADMIT_GATHER_MS>0`)
   with correct cwd / flock, only if (1) is blocked by missing mask support and
   you need a cheap coalesce probe. Not the preferred WIN story.
3. **S1d — capacity-bucket decode graphs** only if nsys shows partial-fill
   replay waste still ≥5% after admit is fixed.
4. **ANTI / skip:** length-reorder queue; per-admit multi-GB alloc; identical-
   prompt fastpath; FP8 decode; rewriting B=1 fuse stack.

Consult `recipes/INDEX.md` + S1 RESULT ANTI ids.

## 7. Report (write to RESULT.md)

- Tip vs cand medians for aggregate / TTFT / TPOT / p99 e2e.
- Accuracy rates; gate; negative control; B=1 TG guardrail.
- Each candidate VERDICT + e2e Δ (include rejects).
- Admit hit-rate: fraction of admits with G≥2 before/after.
- Winner files + kill-switch; default-ON justification.
- Cost: wall-clock, candidates, gate runs.
- Measured numbers only.

## 8. Finish

1. Commit on the task branch.
2. Write `runs/qwen3-4b-b200-serve-cbatch-pad/RESULT.md`.
3. Print on its own line: `TASK-DONE qwen3-4b-b200-serve-cbatch-pad`

## 9. Environment

- B200, CUDA on, weights at `ANE_MODEL_DIR`.
- VibeSys checker/benchmark:
  `$HOME/vibesys/exp_env/20260722-053323-748116-5ba06b5f-qwen3-4b-fp8-b200/workspace`
  `{accuracy_checker,benchmark}` — read-only; do not modify that experiment’s
  optimized `main.py`.
- Module root: this worktree; package `omoe`.
