# RESULT — qwen3-4b-b200-serve-cbatch-pad (S1b / cell 9)

- Date: 2026-07-23
- Worktree: `$HOME/ane-qwen3-4b-b200-serve-cbatch-pad`
- Branch: `task/qwen3-4b-b200-serve-cbatch-pad` (base `12cea5f`)
- GPU: B200 — serve A/B on `CUDA_VISIBLE_DEVICES=2` (flock `ane-b200-gpu-2`),
  gate + TG guardrail on GPU 3 (flock `ane-b200-gpu-3`), exclusive/idle
- Model: `$DATA/models/Qwen3-4B` **bf16** (no `ANE_PREFILL_GEMM=fp8`)
- Env: conda `sglang`, torch `2.11.0+cu130`
- Workload: OpenAI HTTP continuous-batch, VibeSys `--concurrency 16 --duration 20
  --max-tokens 128 --temperature 0` (closed-loop, diverse prompt lengths)

## Verdict: **WIN** — default-ON, kill-switch `ANE_SERVE_PAD_BUCKET=0`

Pad-to-bucket admit clears the ≥5% `aggregate_throughput` bar in the same
session, twice: **+11.9%** (pair 1) and **+11.5%** (pair 2, warmup discarded).
Accuracy PASS (0 transport errors), model gate byte-identical to tip, B=1 TG
untouched, pad path proven bit-exact-transparent on real positions.

## Decision protocol trail

1. **MEMORY** — S1 RESULT (`runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md`):
   exact-same-length FIFO admit landed ENABLE but ~parity e2e (diverse lengths →
   G≥2 rare). ANTIs: length-priority reorder; per-admit multi-GB KV alloc.
   `recipes/INDEX.md`: `prefill-bucket-graph-capture` (WIN) is the fixed-length
   replay cousin; no pad-bucket ANTI on record.
2. **EVIDENCE** — the l1_command uses **closed-loop `--concurrency 16`**, not
   Poisson rate=1. With capacity 16 + lockstep batched decode, slots retire in
   convoys → many diverse-length jobs co-wait at admit. Instrumented `/health`
   admit hit-rate on tip: only **9.8%** of admit groups were G≥2 (exact-len
   collisions from short prompts like "Hello"/"1+1="); **19.9%** of admitted
   rows batched. → the arrival shape *does* present co-waiting jobs; they just
   differ in length. Attack = widen the admit group predicate from exact-length
   to bounded-ratio bucket + pad.
3. **HYPOTHESIS** — *Padding a FIFO prefix of co-waiting jobs to a common width
   and running one `forward_prefill_batched` (fused GEMMs, 1 launch set) beats
   the S1 path (which admits each mixed-length job through a separate eager
   oracle `forward` in `prefill_slot`), raising batched hit-rate enough for a
   ≥5% e2e aggregate win — without leaking pad tokens into real positions.*
4. **TRY** — one candidate (below). smoke after every edit (PASS).
5. **JUDGE** — WIN, default-ON. See §Success criteria.

## Candidate C1 — pad-to-bucket FIFO admit  (VERDICT: **WIN, MERGED default-ON**)

Group the **leading FIFO prefix** of waiting jobs whose real lengths stay within
`ANE_SERVE_PAD_MAX_RATIO` (default 2.0) of the running group min/max, pad each to
the **group max length** (pad tokens *appended* after real tokens), run ONE
`forward_prefill_batched`, copy back only `[:len_i]` KV per slot, sample the
first token at each row's **real** last position. FIFO wait-order preserved
(contiguous prefix — no length reorder = S1 ANTI). Staging KV = grow-once/reused
`_serve_tmp_k/v` (S1 ANTI: never alloc per-admit).

### Correctness (TASK §3.6) — `scratch/test_pad_bucket_correct.py`

Isolated through the SAME fused path (no oracle-vs-fused confound):

| claim | result |
|---|---|
| **Q1 pad-transparency**: `forward_prefill_batched(padded to T, lengths=[L])` vs exact-len run | **KV bit-exact (maxabs 0.0)**, same first token — appended pads leak nothing into real attention / real KV |
| **Q3 gate-faithful**: mixed-batch first token vs oracle `forward` | **matches for all rows** (lens 37/48/61/64) |
| Q2 (info): row g in B=4 batch vs B=1 | KV maxabs ~0.5–1.0, argmax may flip at ties — this is **pre-existing** bf16 batched-GEMM M-dependence (control `scratch/test_batch_dep_control.py`: the S1 *uniform* `prefill_slots` shows the identical ~0.5 KV drift), the accepted faithful class; `omoe.gate` is the authority |

Mechanism why pads are safe: attention is **causal + block-diagonal**, so a real
query at position p<L attends only keys 0..p (all real); pads sit after the real
tokens and never enter a real position. RoPE positions of real tokens are
unchanged (0..L-1). Only `[:L]` KV is copied out.

### L1 — VibeSys aggregate_throughput (tok/s), same-session paired

tip = S1 default-ON path (`ANE_SERVE_BATCHED_PREFILL=1`, `ANE_SERVE_PAD_BUCKET=0`).
cand = `ANE_SERVE_PAD_BUCKET=1` (default).

| pair | tip runs | tip median | cand runs | cand median | Δ |
|---|---|---:|---|---:|---:|
| 1 | 1166.5 / 1557.1 / 1534.0 | **1534.0** | 1050.8 / 1716.6 / 1783.9 | **1716.6** | **+11.9%** |
| 2 (warmup dropped) | 1500.8 / 1523.2 / 1547.7 | **1523.2** | 1597.9 / 1741.1 / 1698.8 | **1698.8** | **+11.5%** |

WIN bar (pair 1) = 1.05 × 1534.0 = 1610.7; cand 1716.6 ≥ bar. Both pairs clear
5%. (r1 of each unwarmed pair is a JIT/warmup transient ~1050–1166; pair 2 adds a
discarded warmup run and the variance collapses — the win holds either way.)

### Admit hit-rate (fraction of admits with G≥2) — `/health` counters

| run | admit groups | groups G≥2 | **group batched-frac** | rows | **rows batched-frac** |
|---|---:|---:|---:|---:|---:|
| tip (pair1) | 633 | 62 | 9.8% | 710 | 19.6% |
| tip2 (pair2) | 844 | 83 | 9.8% | 950 | 19.9% |
| **pad (pair1)** | 492 | 156 | **31.7%** | 758 | **55.7%** |
| **pad2 (pair2)** | 660 | 218 | **33.0%** | 1014 | **56.4%** |

Pad-bucket ~doubles-to-triples the batched-group rate and pushes batched **rows**
from ~20% to ~56% — the lever fires as designed.

### Accuracy (VibeSys accuracy_checker, thinking disabled)

Both tip and cand, both pairs: **ACCURACY CHECK PASSED** — sentinel 6/6 100%,
known 7/8 88%, determinism 4/4 100%, **transport errors 0**.

## L2 guardrails

- `python -m omoe.smoke` → **SMOKE PASS** (after every edit).
- `python -m omoe.gate 128` (cand tree, GPU3) → **GATE PASS**: top-1 127/128 =
  **99.2%**; all 8 stages PASS (distinct-B16 99.0%, distinct-B64 99.6%,
  batched-prefill-B16 99.4%, qk-toggle, Paris, batched-decode, prefix-cache);
  graph decode **2.73 ms/tok**. Byte-identical to the tip gate (the
  `forward_prefill_batched(lengths=None)` path is unchanged) — confirms the
  optional pad gather is inert off the pad path.
- `python -m omoe.gate --negative-control` → **CONTROL PASS** (convicts broken
  B=1 + batched kernels at ~12–15%).
- `python -m omoe.bench_pp_tg --depths 64,4096 --n-gen 128 --repeats 5` (cand):
  **TG@64 2.662 ms/step**, **TG@4096 2.690 ms/step** — the decode /
  `forward_static` / `replay` path is *untouched* by this diff, so this is the
  tip TG path byte-for-byte → **0% regression** (bar ≤3%). PP@64 3.1 ms,
  PP@4096 29.0 ms.
- `orchestrate/guard.py` → **PASS** — oracle `forward` / `_attn` / `_cos_sin` /
  `linear` untouched.
- `ANE_IDENTICAL_BATCH_FASTPATH=0` set explicitly under c16 (serve also
  `setdefault`s it to 0). Confirmed in gate stage logs ("identical-fastpath off").

## Success criteria (TASK §3) — all met

1. L1 ≥5% vs same-session tip median: **+11.9% / +11.5%** ✓
2. Accuracy PASS; 0 transport errors ✓
3. smoke PASS; gate 128 **GATE PASS**; negative control convicts ✓
4. B=1 TG@64/4096 regress ≤3%: **0%** (decode code untouched) ✓
5. `ANE_IDENTICAL_BATCH_FASTPATH=0` under c16 ✓
6. Padded path correct: pad-transparency **bit-exact**, gate-faithful, no pad
   leak into real positions/KV ✓

## Files changed

- `omoe/model.py` — `forward_prefill_batched(..., lengths=None)`: optional
  per-row real-length last-token gather (`lengths is None` = exact prior uniform
  behavior; gate path unchanged). Oracle `forward` untouched.
- `omoe/graph_decode.py` — `BatchedGraphDecoder.prefill_slots_padded(slots,
  prompts)`: pad mixed-length group to max, one `forward_prefill_batched`, copy
  back `[:len_i]` KV, first token at real last position. Reuses grow-once
  `_serve_tmp_k/v`. G==1 / uniform → falls back to existing paths.
- `omoe/serve_openai.py` — `ContinuousBatchEngine`: `ANE_SERVE_PAD_BUCKET`
  (default 1) + `ANE_SERVE_PAD_MAX_RATIO` (default 2.0); FIFO bounded-ratio group
  predicate routing to `prefill_slots_padded`; admit hit-rate counters surfaced
  on `/health`; padded warm-touch at startup.
- `scratch/test_pad_bucket_correct.py`, `scratch/test_batch_dep_control.py`,
  `scratch/ab_serve.sh`, `scratch/ab_serve2.sh` — correctness proof + A/B harness.

## Default-ON justification

Strictly dominates the S1 exact-len path in this cell: +11.5–11.9% aggregate,
accuracy PASS, 0 B=1 regression, correctness proven, and it degenerates to the
S1 behavior when no ratio-compatible FIFO prefix exists. Kill-switch
`ANE_SERVE_PAD_BUCKET=0` restores the exact-len path; `ANE_SERVE_PAD_MAX_RATIO`
tunes the padding-waste ceiling.

## Cost

- Wall: ~1.4 h. Candidates: **1** (pad-to-bucket). Gate runs: 2 full gates
  (tip + cand) + 1 negative control. Serve A/B: 2 paired sessions (tip/pad ×2)
  + accuracy ×4. TG guardrail: 1.
- S1c gather-window fallback NOT needed (pad cleared the bar on candidate 1).

## NEXT (for BACKLOG / orchestrator)

- **S1c** (`ANE_SERVE_ADMIT_GATHER_MS`) now optional — pad already wins; a small
  gather window could compound by letting more same-bucket jobs co-arrive.
- **S1d** capacity-bucket decode graphs if nsys shows partial-fill replay waste
  ≥5% after this admit fix.
- Reopen pad tuning: sweep `ANE_SERVE_PAD_MAX_RATIO` (1.5 vs 2.0 vs 3.0) and add
  explicit `T_bucket` ceiling if longer-prompt mixes appear.

## Finish

`TASK-DONE qwen3-4b-b200-serve-cbatch-pad`
