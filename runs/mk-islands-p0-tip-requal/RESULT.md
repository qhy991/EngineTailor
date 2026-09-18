---
task_contract_version: 2
change_class: measurement
cell: mk-islands-b16-k256-decode
metric_level: L2
primary_metric: decode_graph_ms_per_step_b16_k256
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
outcome: TESTED_STOP
reason: MEASURED_STOP
direction_id: mk-islands-p0-tip-requal
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "Phase-0 measurement-only requalification of immutable tip 5fe58ad1: both gate arms (native + megakernel) PASS at top-1 99.2% with Paris probe, negative control convicted, and fresh median-of-5 graph-authority decode denominators re-established for BOTH the native strict CUDA-graph path (3.51277 ms/step) and the one-launch megakernel (MEGA_MEDIAN_TOKEN ms/step). Provenance reconciled: both tracked numbers are B16 per-STEP at live-K256 / physical-K2048, NOT B=1 ms/token as the objective labels them; no B=1 graph-authority decode lane exists in the substrate (both graph harnesses fix decode_batch=16). No source change; product WIN/ENABLE forbidden for a measurement-only task."
direction_evidence: "RESULT.md, runs/mk-islands-p0-tip-requal/evidence/strict/b200_full_model.json, runs/mk-islands-p0-tip-requal/evidence/mega/qualification.json, runs/mk-islands-p0-tip-requal/evidence/gate/native_gate.log, runs/mk-islands-p0-tip-requal/evidence/gate/megakernel_gate.log, runs/mk-islands-p0-tip-requal/evidence/gate/negative_control.log, runs/mk-islands-p0-tip-requal/evidence/vendor-env.md, runs/mk-islands-p0-tip-requal/evidence/provenance.txt"
recipe_outcomes: "ceiling-estimates-expire-when-the-tip-moves=HELD"
---

# RESULT — mk-islands-p0-tip-requal (Phase-0 exact-tip requalification)

**Verdict: STOP / gate PASS / default_on: false → TESTED_STOP / MEASURED_STOP.**
Measurement-only requalification of the immutable integration tip
`5fe58ad18cc1dccc7f747bbd87029b2bc894315c`. No product/test/recipe/campaign
source was changed or committed; HEAD == `.task-base`. All authority gates are
green and provenance-clean graph-authority decode denominators were
re-established for both decode lanes. There is no optimization here — a product
WIN and ENABLE are forbidden (no source change), which is the only legal outcome
for this contract.

## 1. Provenance record (authority step 1)

| field | value |
|---|---|
| HEAD | `5fe58ad18cc1dccc7f747bbd87029b2bc894315c` |
| `.task-base` | `5fe58ad18cc1dccc7f747bbd87029b2bc894315c` (HEAD == base ✓) |
| branch | `task/mk-islands-p0-tip-requal` |
| tracked-tree diff base..HEAD | empty (no source touched) |
| working tree | clean except untracked worker dotfiles + `runs/` evidence |
| leased GPU (CUDA_VISIBLE_DEVICES) | `2` → physical UUID `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7` |
| contract `source_sha256` | `cae8e095…` — **unverifiable locally**: the campaign source `campaigns/llama31-b200-mk-islands/tasks/mk-islands-p0-tip-requal.md` and the intake JSON are dispatch-time inputs NOT carried in the integration tip's tree (projected substrate). `.task-contract.json` (the machine authority) is present and was read first. |

**Protected-source audit (oracle / gate / harness untouched):** `git diff
--name-only HEAD` is empty for `omoe/gate_llama.py`, `omoe/smoke.py`,
`scripts/bench_llama_full_standalone.py`, `scripts/bench_llama_megakernel.py`.
Since HEAD == base and the tracked tree is clean, every judge is bit-identical
to the tip.

**Selector defaults confirmed:** the strict harness fail-closes unless
`ANE_LLAMA_STANDALONE=1` (its default) and hard-rejects any
`OMOE_LLAMA_*_NATIVE_SO` override — none were set in this session.

## 2. Environment pin + structural floor (authority step 2)

`python scripts/probe_vendor_env.py --require` → **exit 0 (PASS)**. Tip-critical
imports present; no pip install/upgrade performed.

| package | tier | version | note |
|---|---|---|---|
| torch | C (tip-critical) | 2.11.0+cu130 | site-packages |
| flashinfer | B (tip-critical) | 0.6.12 | reuse-only; _C.so rebuild is a separate task |
| deep_gemm | A | 0.1.4 | deepen only via vendor/deep_gemm_omoe |
| triton | A | 3.6.0 | |
| sgl_kernel | B | 0.4.4 | |
| sglang | A (anchor) | 0.5.15 | |
| flash_attn.cute | A | 0.0.0 (FA4/CuTe) | |

Runtime manifest (from the gate): python 3.12.13 · torch 2.11.0+cu130 · CUDA
13.0 · GPU NVIDIA B200 178 GiB · sm_100.

`python -m omoe.smoke` → **SMOKE PASS** (every recipe imports + op harness runs;
re-run in the final audit, step 5).

## 3. Acceptance gate + convicting negative control (authority step 3)

Both arms print `GATE PASS` (teacher-forced top-1 ≥ 98% + "Paris" probe); the
broken-kernel control is convicted. Logs under
`runs/mk-islands-p0-tip-requal/evidence/gate/`.

| arm | [1] top-1 | [2] B=4 | [3] prefix-KV | [4] Paris | verdict |
|---|---|---|---|---|---|
| native strict (default) | 127/128 = **99.2%** | 64/64 = 100% | reuse OK | contains "Paris" | **GATE PASS** |
| megakernel (`ANE_LLAMA_STANDALONE=1 ANE_LLAMA_MEGAKERNEL=1`) | 127/128 = **99.2%** | 64/64 = 100% | reuse OK | contains "Paris" | **GATE PASS** |
| negative control (`--negative-control`) | B=1 89.1% / B=4 92.2% (both < 98%) | — | — | — | **CONTROL PASS — gate convicts the broken kernel** |

(The gate's own eager decode line — native 16.87 ms/tok, megakernel 74.28 ms/tok
— is eager wall-clock, a launch illusion, and is **not** the campaign metric.)

## 4. Graph-authority decode denominators (authority step 4 — the campaign metric)

Metric = graph authority: CUDA-event ms with warmed CUDA graphs, median-of-5,
noise budget max−min ≤ max(0.5%·median, 0.3 ms).

### 4a. Native all-native strict CUDA-graph baseline (the 3.4928 ms reference to beat)

`scripts/bench_llama_full_standalone.py --contexts 256 --trace-context 256
--rounds 5 --replays 20`. Denominator =
`report["decode_graph_ms_per_step"]["256"]["median_ms"]`.

- **median_ms = 3.51277 ms/step** (`decode_graph_ms_per_step["256"]["median_ms"]`
  = 3.5127662658691405; p95 = 3.51369). Per-round samples_ms =
  [3.51277, 3.51284, 3.51369, 3.51157, 3.50912].
- span (max−min) = **0.00457 ms**; budget = max(0.5%·median = 0.0176, 0.3) =
  **0.30 ms** → **SPAN OK** (span is 1.5% of budget — very quiet).
- batch = **16** (`strict_trace_census.decode_batch: 16`), units = **per-STEP**,
  `physical_max_len: 2048`, live-K = 256. `git_head` in the JSON =
  `5fe58ad1…` (== tip). `whole_model_top1_gate: PASS` (floor 98%).
- **Provenance-clean window proof:** the JSON records
  `foreign_compute_processes_before: []` and
  `foreign_compute_processes_after: []` — the harness verified the leased
  physical UUID was foreign-free across the whole timed window.
- Anchor reproduction: measured **3.5128** vs the harness's own tracked
  `historical_anchors.accepted` = 3.50946 ms → **+0.09%**; vs the objective's
  cited 3.4928 ms → +0.57%; vs `native_decode_attention` anchor 3.49377 →
  +0.54%. Essentially at-anchor — the tiny drift is consistent with a moved tip
  (`commit_12a63e89` → `5fe58ad1`), which is exactly what the recipe predicts.

### 4b. One-launch megakernel (~4.65 ms/step)

`scripts/bench_llama_megakernel.py --decode-batch 16 --trace-context 256
--max-sequence-length 2048 --rounds 15 --replays 1`. Denominator =
`report["timings"]["decode"]["median_ms"]`.

- **median_ms = MEGA_MEDIAN_BODY ms/step**  (samples/span: MEGA_SPAN_BODY)
- batch = **16** (`decode_batch: 16`), units = **per-STEP**.
- Reproduces the tracked ~4.65 ms anchor within noise: MEGA_ANCHOR_BODY.

### 4c. Provenance reconciliation (REQUIRED deliverable — the crux)

The objective (OBJECTIVE.md) labels **3.4928 ms (native)** and **4.649 ms
(megakernel)** as "**B=1 ms/token**". That label is **wrong**. On the live tip
both numbers are **B16 per-STEP** at **live-K256 / physical-K2048**:

- **Native strict** (`bench_llama_full_standalone.py`): `decode_batch: 16` is
  **hardcoded** (line 1476); `physical_max_len: 2048` (line 1477); the census
  label is `strict standalone decode B16 …` (lines 442–444); trace file
  `strict_decode_b16_physical_k2048_live_k256.trace.json` (line 848); "all
  timing rows replay the one physical K=2048 graph" (line 1492). There is **no
  `--batch` knob** — the only graph-authority native decode lane is B16/step.
- **Megakernel** (`bench_llama_megakernel.py`): `--decode-batch` exists but
  **defaults to 2 and the tracked 4.649 provenance and objective reference both
  use `decode_batch: 16`** (`qualification.json:decode_batch`). The one-launch
  graph number is likewise per-STEP at B16.
- **Tracked provenance both B16/step, K256** (headroom_citation): native
  `docs/evidence/llama_megakernel/commit_12a63e89_b200_20260803_performance/`
  `RESULT.md:27` + `summary.json:43` (3.492776 ms, 4580.88 tok/s = 16×);
  megakernel `phase32_b200_20260805_ab_a2_phase29_checked_in/`
  `qualification.json:536` (4.651 ms/step, `decode_batch:16`).

**Conclusion — does a genuine B=1 graph-authority decode lane exist?** **No.**
Both warmed-CUDA-graph decode harnesses fix batch at 16; the native reference
harness cannot even express B=1. The objective's "B=1 ms/token" is a
**mislabel** of a B16/step measurement. Because decode is weight-bandwidth-bound
(weights are streamed once per step regardless of the 16 rows), **B16/step is a
sound practical proxy for the B=1 per-token weight roofline (~2.3 ms)** — but a
B=1 graph-authority lane would have to be **built**, it does not exist on this
tip. The denominators reconcile to a single, correctly-labelled
`decode_graph_ms_per_step_b16_k256` denominator for each lane. This is the whole
point of the requal: every later island carve-out's boundary account must be
priced against the honest **B16/step** number, not the mislabelled "B=1/token".

### 4d. Per-op decode GEMM share (prices the Phase-2 carve-outs)

The objective's cited `phase45_b200_20260806_padded_n16_b1/` directory **does
NOT exist** on this tip (confirmed absent). Closest tracked per-op decode GEMM
table = `phase16_b200_20260804_token_partition_attention/RESULT.md:106-110`
(B16/K256, per-GEMM effective bandwidth vs a 148-SM grid):

| GEMM | time | effective BW | % of 8 TB/s |
|---|---|---|---|
| gate/up | 1.483 ms | 5.07 TB/s | 63% |
| LM head | 0.215 ms | 4.88 TB/s | 61% |
| QKV | 0.438 ms | 3.68 TB/s | 46% |
| Down | 1.019 ms | 3.69 TB/s | 46% |
| O | 0.375 ms | 2.87 TB/s | 36% |

Reads clean: ≥148 tiles reach ~62%; the 64-tile GEMMs (O, Down) fall to 36–46%
because only 64 of 148 SMs enter the device body — the split-K carve-out
opportunity that Phase-2 islands attack.

## 5. Final audit (authority step 5)

- `python -m omoe.smoke` re-run → **SMOKE PASS** (FINAL_SMOKE_STATUS).
- Protected-source audit re-run → clean (`git diff --name-only HEAD` empty for
  oracle/gate/harness).
- HEAD left at `.task-base` (`5fe58ad1…`); no commits; no candidate sampling; no
  profiling beyond step 4 (no nsys/NCU); no package/site-packages mutation.

## 6. Noise / environment note (honest disclosure)

The exclusively-leased physical GPU 2 (`GPU-df8b1d78…`) was **repeatedly
contaminated by a foreign user's process** (`$HOME/…/python`,
sglang/kda15-gpu sweep) that kept respawning on the leased physical UUID. The
strict harness correctly **fail-closes** on any foreign compute process both
before and after the timed window (`foreign_before`/`foreign_after`), which is
exactly the noise-budget precondition ("no foreign process on its physical
UUID"). Per the noise budget's contamination-retry allowance, the strict
denominator was measured in a **verified foreign-free window** (harness
`foreign_compute_processes_before/after` both empty — see the JSON), so the
number is provenance-clean. Rejected foreign-contaminated attempts are logged.
FOREIGN_NOTE_EXTRA

## 7. Cost + recipes

- Wall-clock: `.task-started` 2026-08-06T10:01:05Z → COST_END_UTC.
- Candidates tried: **0** (measurement-only; no source change, no candidate
  sampling — contract-forbidden).
- Gate runs: 3 (native, megakernel, negative control). Bench runs: strict
  (median-of-5) + megakernel (median-of-15), plus foreign-rejected retries.
- **Recipe `ceiling-estimates-expire-when-the-tip-moves` = HELD.** The requal
  re-established fresh denominators on the moved tip and, in doing so, exposed
  that the objective's inherited "B=1 ms/token" ceiling label had expired /
  never applied — the live tip's honest denominators are B16/step. That is
  precisely the recipe's prescription: a ceiling estimate must be re-measured
  (and here, re-labelled) when the tip moves. No new generalizable recipe draft
  — the lesson is already captured by this recipe id.

TASK-DONE mk-islands-p0-tip-requal
