---
slug: llama31-b200-serve-postoverlap-rope-reland-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before: 2255.9
metric_after: 2529.2
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
summary: batched q+k RoPE fusion re-land — exact opposite-order c16 A/B pooled +12.11% (both pairs +10.66%/+13.60%), focused decode saving 0.5662 ms/step, all guardrails green; default flips ON.
---

# RESULT — LS7 RECOVERY: finish the c16 A/B for the already-implemented RoPE fusion

**Task** `llama31-b200-serve-postoverlap-rope-reland-r2` (campaign
`llama31-8b-b200-serve-structural`, cell 10, backlog **LS7**, Phase-4,
`campaign_phase: batched`). This is the **recovery** of
`llama31-b200-serve-postoverlap-rope-reland`, which implemented the guard-safe
batched q+k RoPE fusion and passed independent verify GREEN, but archived
`UNKNOWN` because it wrote `TASK-DONE` while `RESULT.md` still held
`verdict: PENDING_C16` — it never recorded the exact VibeSys c16 A/B.

Worker `claude-opus-4-8[1m]`, 2026-07-24, one exclusively leased B200 (sm_100,
`CUDA_VISIBLE_DEVICES=0`, UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`).
Decision protocol (memory → evidence → hypothesis → try → judge) followed. Per
the budget (`ZERO re-scope, ZERO re-design`), the lever was **reused verbatim**:
recover the implemented fusion onto tip, run the missing c16 A/B (+ focused B=16
decode A/B), fill this front-matter, adjudicate.

## 0. Contract authority + resolved ambiguity

`.task-contract.json` (mode v1, no warnings) is the dispatch-time authority: gate
`python -m omoe.gate_llama 128`, primary metric
`vibesys_c16_aggregate_output_tokens_per_second` (higher), 5 repeats, guardrail
`omoe.bench_llama --pp= --tg 4096,8192 …`, precision bf16, cell 10, backlog LS7,
`metric_level L2`. Win bar: **≥5% c16** (both opposite-order pairs + pooled), or
the alternate **≥0.50 ms/step focused decode saving AND ≥3% c16** (both pairs +
pooled).

**Ambiguity recorded (as directed).** TASK.md §"What already exists" and the
`headroom_citation` assert the fusion "chang[es] only the editable
`omoe/backends/rope.py` plus scratch … **NO `omoe/model_llama.py` edit**." The
**actual archived implementation** (commit `dc4427286…` and its parent
`0573bcb…`, and `runs/llama31-b200-serve-postoverlap-rope-reland/diff.patch`)
edits **three** source files: `omoe/backends/rope.py` (+106), a **body-only**
edit of `Llama.forward_static_batched` in `omoe/model_llama.py` (+18,
function-local import + gated rope call), and `omoe/serve_openai.py` (+9,
`/health` `batch_rope_fused`). The `model_llama.py` edit is **required** — it is
the only route by which the served batched decode path calls the fused kernel.
It is **guard-clean** because `Llama.forward_static_batched` is not a frozen root
nor reachable from one and the diff adds no module-level import/binding (confirmed
below). I therefore treated the "rope.py-only / no model_llama.py edit" phrasing
as a paraphrase error in the recovery prose and recovered the implementation
**verbatim** (both commits), which the oracle guard passes.

## 1. Recovery onto tip (§1)

- Cherry-picked `0573bcb` (guard-safe re-land, default-OFF) then `dc44272` (flip
  default ON after the prior c16 win) onto task-base `4d0bce7`. Both applied
  cleanly (tip had advanced only by unrelated qwen archive commits). HEAD
  `d7fb5e2`.
- Files changed vs task-base (matches the archived diffstat byte-for-byte —
  475 insertions, 2 deletions): `omoe/backends/rope.py`, `omoe/model_llama.py`,
  `omoe/serve_openai.py`, `scratch/rope_b16_focused_ab.py`, `scratch/c16_arm.sh`,
  `scratch/c16_ab_run.sh`.
- Kill switch **`ANE_LLAMA_BATCH_ROPE_FUSED`** present: default (no env) = **ON**
  (post-win), `=0`/`off`/`false`/`no` = **byte-identical reference RoPE** (two
  `_rope_reference` calls). Verified: `enabled()` default=True, env=0→False,
  env=1→True, `available()`=True.
- The committed `scratch/` harness is byte-identical to the archive. Its
  `c16_arm.sh`/`c16_ab_run.sh` hard-code the *prior* worktree as `ROOT`, so I ran
  worktree-adapted copies (identical procedure, correct `ROOT`/`OUT`) placed
  under the untracked `runs/**/evidence/`; the tracked scratch stays verbatim.

## 2. Guard-safety + faithfulness (§2) — all GREEN

| check | result |
|---|---|
| `python -m omoe.smoke` (clean tip, after recovery, final) | **PASS** ×3 |
| oracle guard `orchestrate/guard.py … --warnings-as-errors` (exact `verify.sh` 1/3) | **guard: PASS — judges and oracle untouched.** No WARN / no VIOLATION on `omoe/model_llama.py` |
| candidate-ON gate `ANE_LLAMA_BATCH_ROPE_FUSED=1 python -m omoe.gate_llama 128` | **GATE PASS** — top-1 **127/128 = 99.2%** (bar 98%); B=4 distinct **64/64 = 100%**; prefix KV reuse OK; "Paris" probe OK; eager decode 4.89 ms/tok |
| rollback-path gate `ANE_LLAMA_BATCH_ROPE_FUSED=0 … gate_llama 128` | **GATE PASS** — 127/128 = 99.2% (identical; rollback faithful) |
| negative control `gate_llama 128 --negative-control` | **CONTROL PASS** — convicts B=1 89.1% / B=4 92.2% |
| B=1 TG guardrail (declared) OFF arm | **noise-valid**: TG@4096 **4.918 ms/tok** (min 4.882/max 4.971, span 0.089<0.30), TG@8192 **5.089 ms/tok** (span 0.127<0.30) |
| B=1 TG guardrail (declared) ON arm | **noise-valid**: TG@4096 **4.845 ms/tok** (span 0.100<0.30), TG@8192 **5.007 ms/tok** (span 0.051<0.30) |
| B=1 TG candidate/default ratio (both depths ≤1.01) | @4096 **0.985**, @8192 **0.984** — both ≤1.01 (B=1 TG does not route `forward_static_batched`, so ≈parity; no regression) |

Gate B=1/B=4 paths do not drive `forward_static_batched`, so the served
decode fusion's e2e correctness authority is the per-arm VibeSys accuracy checker
in §4 (PASSED, 0 transport errors, all four arms). Artifacts:
`runs/**/evidence/tg-off.json`, `tg-on.json`, `env-manifest.txt`.

## 3. Focused B=16 DISTINCT-ROW decode A/B (§3) — `evidence/focused_ab.json`

One resident Llama; two warm `BatchedGraphDecoder` decode graphs at the served
shape (B=16, max_len=2048, 16 distinct prompt lengths 48..318 → nonuniform per-row
`idx`; `uniform_index_decode=False`, `identical_batch=False`, `bucket_graphs=0`,
`idx_distinct=16`). Round-blocked OFF/ON replay both orders, 12 rounds × 50
replays, every sample retained.

| measure | value |
|---|---|
| op faithfulness (fused vs `reference_qk`, real B=16 GQA distinct pos) | q max\|Δ\| **1.562e-2**, k max\|Δ\| **1.562e-2** (≤1 bf16 ULP — faithful-fusion class) |
| decode-path top-1 agreement OFF vs ON (32 steps × 16 rows) | **506/512 = 98.83%** (6 greedy-tie ULP flips under random-token forcing; gate + VibeSys are the authorities) |
| OFF decode GPU (CUDA-event) | **5.4421 ms/step** |
| ON decode GPU (CUDA-event) | **4.8759 ms/step** |
| **device saving** | **0.5662 ms/step (10.40%)** |
| OFF / ON live-replay wall | 5.4444 / 4.8782 → **0.5661 ms/step** (wall≈GPU: warm graph GPU-bound) |

**The saving reproduces (0.5662 ms/step) and CLEARS the ≥0.50 ms/step focused
bar.** OFF GPU 5.442 ms/step matches the LS6 attribution union (5.460 ms/step);
the saving is **10.4% of the decode GPU union**. Because the post-overlap step is
GPU-bound, the device saving translates to the wall step.

## 4. Exact opposite-order VibeSys c16 A/B (§4) — `c16_ab/`

Two complete pairs, **pair1 OFF→ON** then **pair2 ON→OFF**, same leased GPU,
never concurrent. Each arm: booted `omoe.serve_openai --arch llama … --capacity 16
--max-len 2048`, asserted `/health` (`mode:cbatch`, capacity 16, `retire_overlap:
true`, `batch_rope_fused` matching the arm toggle), ran the VibeSys accuracy
checker (**exit 0 required — PASSED, 0 transport errors, all arms**), discarded r0
warmup, retained the **median of 5** literal client runs, clean shutdown, **GPU
idle 0 MiB proven** between every arm. Every sample preserved under
`c16_ab/<arm>/`.

| arm | agg tok/s (med5) | req thr | completed | failed | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | e2e p99 (s) |
|---|---|---|---|---|---|---|---|
| pair1_off (FUSED=0) | **2275.9** | 17.78 | 368 | **0** | 92832 / 539826 | 5.996 / 9.442 | 1268.0 |
| pair1_on  (FUSED=1) | **2518.5** | 19.68 | 400 | **0** | 87226 / 438691 | 5.390 / 8.165 | 1103.2 |
| pair2_on  (FUSED=1) | **2540.0** | 19.84 | 400 | **0** | 82598 / 428378 | 5.409 / 8.167 | 1095.7 |
| pair2_off (FUSED=0) | **2236.0** | 17.47 | 353 | **0** | 91990 / 522530 | 5.956 / 9.364 | 1253.6 |

Per-arm r1–5 (r0 warmup discarded), 0 failed every run:
- pair1_off = [2101.8, 2140.0, 2275.9, 2324.6, 2376.9] → median 2275.9
- pair1_on  = [2422.6, 2432.7, 2595.9, 2518.5, 2614.5] → median 2518.5
- pair2_on  = [2334.3, 2497.4, 2636.0, 2594.0, 2540.0] → median 2540.0
- pair2_off = [2100.0, 2181.2, 2349.2, 2322.4, 2236.0] → median 2236.0

| delta | value | bar |
|---|---|---|
| **pair1 OFF→ON** | **+10.66%** | ≥5% ✓ |
| **pair2 OFF→ON** | **+13.60%** | ≥5% ✓ |
| **pooled OFF→ON** | **2255.9 → 2529.2 = +12.11%** | ≥5% ✓ |
| OFF reproduce (pair1 vs pair2 OFF) | **1.75%** | ≤5% ✓ |
| ON reproduce (pair1 vs pair2 ON) | **0.85%** | ≤5% ✓ |

**Both opposite-order pairs and the pooled median clear the primary ≥5% c16 bar**
(the alternate bar is also met: focused 0.5662 ms/step ≥0.50 AND c16 ≥3% both
pairs). Baselines reproduce within 5%. No invalid pair; no retry needed.

## 5. Final guardrails (§5) — all GREEN

Final `omoe.smoke` **PASS**; candidate-ON + rollback-OFF `gate_llama 128` **GATE
PASS 99.2%**; `--negative-control` **CONTROL PASS**; oracle-guard self-check
**PASS** (repeat, clean); B=1 TG both depths noise-valid, candidate/default ≤1.01
(§2 table). GPU **0 MiB / 0%** before and after all runs — exclusivity clean, never
inspected or selected another GPU.

## 6. Verdict — WIN

A bar clears with margin (**pooled +12.11%**, both pairs +10.66% / +13.60%, well
past ≥5%), both opposite-order pairs agree, reproducibility ≤5%, focused decode
saving 0.5662 ms/step, guard self-check clean, and every guardrail (smoke, gate,
negative control, accuracy, B=1 TG, exclusivity) is green. → **`verdict: WIN`,
`default_on: true`, `win_bar_met: true`**. Default is **ON** with a working `=0`
rollback (rollback gate PASS, byte-identical reference RoPE). `metric_before`
(pooled OFF) **2255.9** → `metric_after` (pooled ON) **2529.2** tok/s.

## 7. Files, packages, cost, recipes

- **Source (committed, worker-owned):** `omoe/backends/rope.py`
  (`llama_apply_rope_fused_batched` + `ANE_LLAMA_BATCH_ROPE_FUSED` switch,
  default-ON + `=0` rollback, `VERDICT` docstring), `omoe/model_llama.py`
  (body-only edit of `Llama.forward_static_batched`: function-local import + gated
  rope call), `omoe/serve_openai.py` (`/health` `batch_rope_fused`).
- **Harness (scratch, committed, byte-identical to archive):**
  `scratch/rope_b16_focused_ab.py`, `scratch/c16_arm.sh`, `scratch/c16_ab_run.sh`.
- **Package/API:** flashinfer 0.6.12 `apply_rope_with_cos_sin_cache` — no vendored
  header, no `site-packages` mutation, nothing installed/upgraded (probe:
  flashinfer 0.6.12, sglang 0.5.15, sgl_kernel 0.4.4, triton 3.6.0, deep_gemm
  0.1.4; torch 2.11.0+cu130; py 3.12.13; B200 sm_100).
- **Cost:** one worker session; 0 candidate re-design (verbatim reuse); 0 TG-noise
  retries; 0 invalid c16 pairs.
- **Recipes consulted:** `qk-norm-rope-fusion-under-graph` (CONDITIONAL; its "batch
  flips the verdict" transfer — precondition "RoPE regains a large GPU-busy share"
  HELD at 10.4%, "decode wall ≈ GPU-busy" HOLDS post-overlap → c16 win confirmed).
  `fp8-b1-stage1-razor-rejects-faithful-fusion` (ANTI but fp8-specific; explicitly
  PASSES bf16 — not applicable). `header-jit-source-fusion` (not needed — the reuse
  API expressed the exact strides/positions).

TASK-DONE llama31-b200-serve-postoverlap-rope-reland-r2
