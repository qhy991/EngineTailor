---
slug: native-verify-attention-exact-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: "vs trial 34 (the TASK's own reference): TTFT e100k/o1024 +2.27% and e100k/o8192 +2.24% (over +2%; every other cell +1.27..+1.67%); TPOT e1k/o1024 +1.37%, e1k/o8192 +1.08% and e10k/o1024 +0.52% slower. The prefill source is unchanged, and same-session pairs measured no slowdown from this change: e100k TTFT per arm 24.93 vs 24.93 s, e1k TTFT +0.04% faster, TPOT faster on e1k/o1024 +0.19% (4/5 pairs), e10k/o1024 +1.20% (5/5) and e1k/256 +0.21% (5/5). The judge's own oMLX-baseline TTFT rule passed."
metric_name: suite_request_latency_s
metric_before: 453.10
metric_after: 431.88
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: decode-attention-at-floor-plus-math=HELD;attention-effective-tflops-prices-the-kernel-route=NOT_APPLICABLE
direction_id: native-verify-attention-exact
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: "On Inkling-2-Mini's exact MTP verify (M5 Ultra, MLX 0.32.4, depth 2, L = 3 rows), the multi-row copy of MLX's 2-pass decode SDPA had one threadgroup per (KV head, row, block). Each row re-streamed the full-attention K/V, so 8 chained e100k visits took 10.35 ms against a 3.47 ms read floor (2.99x). Putting the L rows of a block into one threadgroup changes only the row and head index lines and stays array_equal: 5.31 ms. e100k TPOT 17.44 -> 14.89 ms (paired, 5/5). Full judge trial 36 ADMITTED 431.88 s (-4.68% vs trial 34), 1.43 s short of the task's 5% WIN bar."
direction_evidence: RESULT.md,runs/native-verify-attention-exact-a/judge/receipt-full-1.json,runs/native-verify-attention-exact-a/judge/full-1-vs-trial34.json,runs/native-verify-attention-exact-a/judge/t36-vs-t34-text-identity.json,runs/native-verify-attention-exact-a/gate/gate-native-judge.txt,runs/native-verify-attention-exact-a/r0/price-attn.json,runs/native-verify-attention-exact-a/r1/exactness-rows.json,runs/native-verify-attention-exact-a/r1/paired-ab.json,runs/native-verify-attention-exact-a/identity/identity-all.json,runs/native-verify-attention-exact-a/diag/paired-ab.json
direction_reopen_trigger:
summary: "Exact verify attention, pass 1 with the L verify rows of a (KV head, block) in one threadgroup (RUNTIME_V_XATTN_ROWS, default on) at 9207350d. Bit-exact: 48/48 visits, logits and state vs sequential decode, 9/9 identity cells. e100k paired TPOT +14.6%. Full judge trial 36 ADMITTED 431.88 s (-4.68% vs trial 34 453.10 s, -38.63% vs oMLX MTP-off), semantic PASS, 0 garbled, texts 18/18 equal to trial 34, GATE PASS + CONTROL PASS. WIN bar 430.45 s missed by 1.43 s."
---

# native-verify-attention-exact-a — ENABLE

**Final commit.** `9207350d74f9137e953ec6af167d450171de0728` is one commit on base `af5b9d2a`. It changes
`vendor/kernels.py` and `vendor/model_impl.py` (+39 / −9). Nothing was merged or installed, and nothing was committed after
the full trial.

## Headline

| | trial 34 (base `af5b9d2a` tree) | **trial 36 (`9207350d`)** |
|---|---|---|
| verdict | ADMITTED | **ADMITTED** |
| suite_request_latency_s | 453.10 | **431.88 (−4.68%)** |
| vs oMLX MTP-off (703.78 s) | −35.62% | −38.63% |
| semantic / garbled | PASS / 0 | PASS / 0 |

- The WIN bar is ≤ 430.45 s; trial 36 missed it by 1.43 s (0.33%). That makes the verdict **ENABLE** per TASK section 4:
  `default_on: true`, `strategic_merge: true`.
- **Gate.** `python -m enginetailor.models.inkling2.gate_native_judge` printed `GATE PASS: native judge trial 36 ADMITTED
  9207350d… at full tier: suite 431.88 s (-38.63% vs oMLX MTP-off), semantic PASS, 0 garbled`. `--negative-control`
  printed `CONTROL PASS` with 5/5 cases convicted (`runs/…/gate/`).
- **Fast screen.** Trial 35 was SCREENED: 72.84 s vs trial 33's 74.87 s, e100k/o1024 TPOT 19.25 → 16.58 ms.

### Per cell, trial 36 vs trial 34 (`runs/…/judge/full-1-vs-trial34.json`)

| cell | TTFT s | TPOT ms | request latency s |
|---|---|---|---|
| e1k/o1024 | 0.258 → 0.262 (+1.32%) | 13.417 → 13.601 (+1.37%) | 13.99 → 14.16 |
| e10k/o1024 | 1.962 → 1.995 (+1.67%) | 14.118 → 14.191 (+0.52%) | 16.40 → 16.51 |
| e100k/o1024 | 24.615 → 25.173 (**+2.27%**) | 19.214 → **16.530 (−13.97%)** | 44.27 → 42.08 |
| e1k/o8192 | 0.275 → 0.279 (+1.27%) | 13.041 → 13.181 (+1.08%) | 107.09 → 108.25 |
| e10k/o8192 | 1.984 → 2.016 (+1.61%) | 11.994 → 11.994 (0.00%) | 100.22 → 100.26 |
| e100k/o8192 | 24.636 → 25.186 (**+2.24%**) | 17.884 → **15.317 (−14.35%)** | 171.12 → 150.62 |

### Regressions (TASK section 4 rule: listed, not `none`)

Against trial 34, two thresholds were crossed:
- every cell's TTFT moved +1.3..+2.3%, and the two e100k cells are over +2%;
- three TPOTs are 0.5..1.4% slower.

The evidence says this is drift between judge sessions, not this change:
- **Prefill code is unchanged.** The diff touches only `verify_attention_exact` and its single call in
  `Inkling2Layer._verify_step`, which only the MTP verify reaches. TTFT is prefill plus the first token, with no verify in it.
  The TTFT shift has the same sign and size on cells whose prefill shares no attention shape: 1k, 10k and 100k.
- **Same-session pairs show no TTFT cost.**
  - Pre-registered R1, e1k TTFT: B is 0.04% faster at the median.
  - e100k TTFT per arm, within the pre-registered e100k pairs: A 24.929 / 24.930 / 24.938 / 24.932 s (excluding the cold
    first request, 26.949 s) vs B 24.940 / 24.922 / 24.930 / 24.946 / 24.922 s.
  - Identity runs, base tree vs head tree: e100k/o1024 24.925 vs 24.927 s, e100k/o8192 27.324 vs 27.288 s.
- **Same-session pairs show no TPOT cost on the listed cells.**
  - Post-hoc diagnostic, not pre-registered (`runs/…/diag/paired-ab.json`), AB BA AB BA AB at full o1024 length:
    e1k/o1024 B +0.19% faster (4/5 pairs); e10k/o1024 B +1.20% faster (5/5).
  - The pre-registered e1k/256 guard: B +0.21% faster (5/5).
  - e1k/o8192 was not paired directly. Its keys run 1k → 9k, which is covered by the two cells above.
- **The judge passed its own admission TTFT rule** (within 2% of the oMLX MTP-off baseline).

## R0 — price (`runs/…/r0/price-attn.json`, `price_attn.py`)

**Method.** One process under the lock, model and draft loaded once.
- **Record.** The real arguments of all 48 `verify_attention_exact` calls in one mid-request depth-2 verify cycle were
  captured: q, K/V views of the request buffer, rel, sinks, base.
- **Replay.** Each visit class was replayed 3 warm + 20 timed:
  - "chained": each visit's q depends on the previous visit's output, so visits run back to back as in a verify;
  - "concurrent": independent graph nodes;
  - "read floor": a trivial kernel reading every K/V byte of the same views and key ranges exactly once.
- **Production A/B.** In the untouched production loop the switch was flipped on alternate verify cycles.

**Deviation.** The TASK's one-command-buffer method sets `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` to huge values.
In v1 of the script that crashed the e100k chunked prefill with a Metal out-of-memory error (`r0/price-attn-v1.log`).
- v2 keeps production buffer settings.
- A replay graph is only 16 launches, so its eval wall is GPU time plus microseconds of encode.
- The production per-cycle A/B measures the real verify directly.

**Shapes at e100k, depth 2 (L = 3).**
- 8 full-attention visits:
  - 102 419 keys;
  - 419.5 MB of K+V per visit, 3.36 GB per verify;
  - pass-1 partials 2.36 MB per visit.
- 40 sliding visits: 1026-key union, 4.2 MB per visit.

| e100k (8 full visits) | chained ms | GB/s on union bytes | × read floor |
|---|---|---|---|
| base pass 1 + 2 | 10.345 | 324 | **2.99** |
| R1 rows-in-threadgroup | 5.308 | 632 | 1.53 |
| K/V read floor | 3.466 | 968 | 1.00 |

| other classes | base | R1 |
|---|---|---|
| e100k 40 sliding visits, chained | 1.257 ms | 1.214 ms (−3.4%) |
| e10k 8 full visits, chained | 0.945 ms | 0.771 ms (−18.4%) |
| e10k 40 sliding visits, chained | 1.282 ms | 1.232 ms (−3.9%) |

**Where the time went.**
- Base's union-byte rate × L (324 × 3 = 973 GB/s) is the read floor. Each row's threadgroups re-streamed that block's K/V
  from DRAM.
- Pass 2 and the `contiguous` copies are noise next to that: base pass 1 alone was 9.93 ms vs 9.90 ms for pass 1 + 2.
  No glue kernels around the SDPA were worth removing.

**Launches per full-attention verify visit,** from the code and the shapes, not from a profiler census:
- `contiguous(q)`: 18 KB.
- `contiguous(rel)`: 147 KB.
- `contiguous(sink)`: 144 B.
- Two scalar uploads (scale, base).
- Pass 1: reads K/V, 419.5 MB once in aggregate but ≈ 3× that in DRAM traffic on the base grid; writes 2.36 MB of partials
  and 74 KB of sums/maxs.
- Pass 2: reads 2.43 MB, writes 18 KB.

**Production verify cycle at e100k** (73 cycles, alternating; `prod_ab_per_cycle`):
- A 34.41 ms → B 29.22 ms (−5.18 ms);
- e10k: 24.48 → 24.31 ms.
- Full-attention verify attention was 10.35 / 34.41 = **30% of the e100k cycle**.

**Falsifier check.** None fired:
- base was 2.99× its K/V floor (not ≤ 1.5×);
- full attention was 30% of the cycle (not < 20%);
- a faster variant is `array_equal` (below).

## Hypothesis and lever

**Claim (falsifiable).** Let one threadgroup hold the L rows of a (KV head, block): GQA × L = 9 simdgroups instead of L
threadgroups of 3. Every simdgroup keeps the same code, the same keys in the same order, and the same block mapping and
pass 2. Then a full layer's K/V block is read from DRAM about once instead of L times, the output stays bit-identical, and
e100k verify attention drops by about 2×.

**Lever.** Layout and grid, with the arithmetic unchanged ("how many threadgroups read K/V concurrently", which TASK
section 1 lists as free).

**Change.**
- `_XATTN_PASS1_ROWS` is `_XATTN_PASS1` with two lines replaced:
  - `r = tid.y / GQA`;
  - `g = tid.y % GQA`.
- Grid unchanged; threadgroup `(32, GQA·L, 1)`.
- Kill switch `model_impl.RUNTIME_V_XATTN_ROWS`, default on. It is read eagerly at the call, outside the compiled
  closures. Off restores the base grid byte for byte: same kernel name, source, grid and threadgroup.

## Rungs and VERDICTs

| Rung | What | Exactness | Speed | VERDICT |
|---|---|---|---|---|
| R1 (`9207350d`, `RUNTIME_V_XATTN_ROWS`) | rows of a (KV head, block) in one threadgroup | 48/48 visits `array_equal` to the base grid at e10k and at e100k; 16/16 checked visits per prompt equal to the 1-row decode SDPA per row; model-level below | chained e100k full 10.35 → 5.31 ms; paired e100k TPOT +14.6% (5/5) | **candidate, default ON** (docstring in `verify_attention_exact` and the `model_impl` comment) |
| R2 multi-row simdgroup (`runs/…/r2/v2-multirow.diff`) | one simdgroup runs all L rows of a full layer, loading K/V once into registers | synthetic `array_equal` at S = 102 403 (L 2/3/4), 10 243 and 1 500 | 8 chained full visits: 7.36 ms vs R1 5.37 ms (+37%) | **REJECTED**, reverted before any commit (`r2/VERDICT-v2-multirow.md`) |
| R2b TK probe | the R1 kernel with TK 2 / 4 / 8 | synthetic `array_equal` | 5.13 / 5.35 / 5.15 ms (one run, ≤ 4%) | measured lead, not shipped |

R2's failure locates the residual 1.5× over the read floor:
- Removing the duplicated loads entirely made the kernel slower, because each row's online-softmax chain is serial per key.
  Three times fewer simdgroups lose the latency hiding.
- So the residual is arithmetic and latency, not bytes.

## Exactness (self-check 1)

- **Per visit** (`r0/price-attn.json` → `exact`, real tensors):
  - R1 vs the base grid: 48/48 `array_equal` at e10k and 48/48 at e100k (all 8 full visits and 40 sliding visits each).
  - R1 and base vs the per-row 1-row decode SDPA (`_decode_attention`): 16/16 at each prompt (8 full + 8 sliding).
  - Synthetic (`r0/synth_check.py`): 5/5 shapes (L 2/3/4, full and sliding).
- **Model level** (`r1/exactness-rows.json`, the unit-4 `exact_check.py` with R1 asserted on):
  - setup: e1k, e10k and e100k; L = 2/3/4; 2 cycles each, 18 cycles in total;
  - full-vocab logits, every visit's input row, every visit's KV rows and every conv-state row are all `array_equal` to L
    sequential decode steps;
  - the rollback (accept L−2) is exact;
  - `ALL EXACT True rollback True`;
  - control: unit 2's non-exact envelope still differs (max |Δlogit| 0.42–3.84), so the check has power.

## Identity (self-check 2, `runs/…/identity/identity-all.json`)

**Base vs head.** Base `af5b9d2a` (temporary detached worktree, since removed) and head `9207350d` ran
`identity/identity.py` in separate processes, with the runs split to stay under the 10-minute tool cap.
- All six judge cells at full length are identical: e1k / e10k / e100k × o1024 / o8192.
- The three gate prompts × 128 are identical.
- **9/9 cases identical** (`first_diff` None for every case).

**MTP on vs MTP off.** On head, MTP-on equals MTP-off on e1k/o1024, e100k/o1024 and the three gate prompts × 128: 5/5
identical.
- The o8192 cells were not rerun MTP-off on head.
- They are token-identical to the base on MTP-on.

**Judge side** (`runs/…/judge/t36-vs-t34-text-identity.json`). Trial 36's 18 output texts (6 cells × 3 repeats) equal
trial 34's: **18/18**.

## Paired protocol (TASK section 6, pre-registered in `r1/PREREGISTRATION.md` before any sample; `r1/paired-ab.json`)

**Setup.**
- One process under the lock, MTP depth 2, exact verify, A = switch off, B = on.
- Order AB BA AB BA AB.
- No dropped pairs, no re-runs.
- Tokens were identical in every run of every experiment.
- Thermal pressure level was 0; swapouts were flat (11 966 485 → 11 966 485 pages).

| experiment | A (5 pairs) | B (5 pairs) | median gain | rule |
|---|---|---|---|---|
| **e100k TPOT/128** (primary) | 17.359 17.403 17.443 17.483 17.475 ms | 14.890 14.922 14.894 14.893 14.908 ms | **+14.61%**, 5/5 positive | PASS |
| e1k TPOT/256 (guard ≤ 1% worse) | 13.080 13.080 13.081 13.127 13.099 | 13.063 13.036 13.054 13.107 13.067 | +0.21% (B faster), 5/5 | PASS |
| e1k TTFT/64 (guard within 2%) | 0.2569 0.2480 0.2463 0.2467 0.2464 s | 0.2472 0.2464 0.2463 0.2492 0.2479 s | +0.04% (B faster) | PASS |

**Forecast vs observed.**

| quantity | TASK forecast | observed |
|---|---|---|
| verify attention at e100k | −30..−50% | −49% (chained full visits) |
| e100k TPOT | −8..−15% | −14.6% paired; −14.0% / −14.4% judge |
| suite vs trial 34 | −3..−6% | −4.68% |

## Self-check (TASK section 5)

| item | status |
|---|---|
| 0. Done criterion | Holds: full trial 36 returned, RESULT.md with front matter, final TASK-DONE line, handoff run below |
| 1. `array_equal` per visit and for logits/state | Holds (above) |
| 2. Token identity and MTP on == off | 9/9 cells and gate; 18/18 judge texts; MTP on == off 5/5 |
| 3. Prefill unchanged | Holds: diff is verify-only; paired TTFT neutral |
| 4. Every TTFT within +2% and no TPOT worse vs trial 34 | **Does not hold literally**; listed under Regressions with same-session evidence that it is drift |
| 5. Protected files, exact HEAD, nothing after the trial | No protected file touched. Trial 36 measured `9207350d` = HEAD. No commit after 03:28Z |
| 6. Front matter parses; `regressions` lists cells | Yes |

**Smoke.**
- `python -m enginetailor.models.inkling2.smoke` (oMLX CPython 3.11 + MLX 0.32.4, `runs/…/run.sh`) printed
  `SMOKE PASS: inkling2 lane arms=3 prompts=3 … apps=48` (`smoke/lane-smoke-r1.txt`).
- The repo-wide `python -m enginetailor.smoke` in the shared venv (Python 3.9: no mlx, torch or tomllib) exits rc=1.
  - Its FAIL set is identical on base `af5b9d2a` and on the candidate (`smoke/smoke-base.txt` vs `smoke/smoke-r1.txt`, 108
    FAIL lines each, empty diff).
  - That failure comes from the environment, not this change. Nothing was installed.

**Memory.**
- Peak 38.8 GB in the paired e100k runs; judge max RSS 42.58 GB (ceiling 84 GB).
- Free memory before each judge request: fast 82.1 GB, full 61.5 GB (floor 60 GB).
- No judge request was wrapped in `lock_run`.
- The R0 v1 Metal out-of-memory error was in-process, under the lock, in a diagnostic script. Swap stayed flat.

## Why ENABLE (integration value)

This is a default-ON, exact, token-identical decode/verify speedup:
- admitted on its own full trial;
- e100k TPOT −14% in the judge;
- a two-line grid change to an existing exact kernel, with a kill switch.

## Knowledge sources used

**Skills.**
- `skills/enginetailor-profiling` (altitude ladder: wall → op-role replay before kernel work).
- `skills/metal-profile-report` (in-process decomposition: production mode as the denominator, replay of real inputs,
  overlap kept separate).
- `skills/enginetailor-measurement-design` + `references/metal.md` (timed unit = production unit; real inputs captured at the
  call site; warm every signature; the paired arms differ only in the lever).
- `skills/enginetailor-acceptance` (algebraically-identical class → bit-exact `array_equal` evidence).

**Recipes.**
- **`decode-attention-at-floor-plus-math` = HELD.** Its method of running the same-layout read floor first decided the
  task.
  - Its "incumbent near the floor" precondition was false here (2.99×), so a kernel change had headroom.
  - After R1 the residual 1.53× behaves as "floor + math": R2 removed the extra loads and was slower.
- **`attention-effective-tflops-prices-the-kernel-route` = NOT_APPLICABLE.** That recipe covers compute-bound long-sequence
  prefill. The verify is Tq = 3, K/V-byte bound.
- **Unit-3 recipe draft** `exact-speculative-verify-by-per-row-kernel-identity`. Its claim "each copy streams … the KV once
  for all rows" was not true for attention before this change. The new recipe draft corrects it:
  `runs/native-verify-attention-exact-a/r1/recipes/exact-multirow-decode-attention-rows-share-one-threadgroup.md`.

**KernelWiki.** Queries: `'sdpa vector 2pass decode bandwidth'` and `'threadgroup shared cache GQA multiple query rows reuse
K/V loads'`.
- `attention`: decode should compare KV blocking against parallel reduction and count the combine pass; GQA should reuse a
  group's K/V. It is the GQA-reuse idea applied across verify rows.
- `measurement`.
- `mlx-regression-probes`: multi-row variants can fail exactness, hence `array_equal` everywhere.

These pages are hypotheses only; acceptance is trial 36.

**MLX source copied.** No new copy. R1 reuses the unit-3 copy of `sdpa_vector_2pass_1/2` (MLX 0.32.4,
`backend/metal/kernels/sdpa_vector.h`) with two index lines changed. No vendor package was modified.

## Evidence index (all untracked, `runs/native-verify-attention-exact-a/`, 0.9 MB)

- `r0/price_attn.py`, `price-attn.json`, `price-attn.log`, `price-attn-v1.log`, `synth_check.py`
- `r1/exact_check.py`, `exactness-rows.json`, `exactness-rows.log`, `paired.py`, `PREREGISTRATION.md`, `paired-ab.json`,
  `paired.log`, `recipes/…`
- `r2/synth_bench.py`, `synth-bench.json`, `tk_probe.py`, `tk-probe.json`, `v2-multirow.diff`, `VERDICT-v2-multirow.md`
- `identity/identity.py`, `run-arm.sh`, `compare.py`, `{base,head}-{short,long1,long2}.json`, `identity-all.json`
- `diag/paired_diag.py`, `paired-ab.json`, `paired.log` (post-hoc)
- `judge/receipt-fast-1.json` (trial 35), `receipt-full-1.json` (trial 36), `full-1-vs-trial34.json`,
  `t36-vs-t34-text-identity.json`
- `gate/gate-native-judge.txt`, `gate-native-judge-negative-control.txt`
- `smoke/lane-smoke-r1.txt`, `smoke-r1.txt`, `smoke-base.txt`
- `run.sh`, `py.sh`

TASK-DONE native-verify-attention-exact-a
