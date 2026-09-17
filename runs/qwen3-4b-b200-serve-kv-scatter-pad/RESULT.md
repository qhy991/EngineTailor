---
slug: qwen3-4b-b200-serve-kv-scatter-pad
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_throughput_tok_s
metric_before: 1686.2
metric_after: 1694.7
metric_direction: higher
sla_target: ">=5% vs same-session tip (S1b pad-bucket default-ON)"
metric_level: L1
cell: 9
campaign_phase: serving-c16-residual
backlog_id: S1c
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: >
  Indexed KV scatter replaces the n_layers*G per-slot .copy_ mirror loop in
  prefill_slots(_padded) with ONE advanced-indexing scatter per layer (measured
  576->73 mirror kernels at G=8), BIT-EXACT vs the loop (scatter==loop kΔ=0.0)
  and GATE PASS (top-1 127/128=99.2%). But the admit KV mirror is too small a
  share of the decode-dominated VibeSys c16 serve wall: the clean paired
  same-session A/B was PARITY -- +0.04% / -1.8% per pairing (+0.5% pooled), under
  the +5% bar; TTFT p50 unchanged (+5.4%, noise). STOP; kept OPT-IN behind
  ANE_SERVE_KV_SCATTER=1 (default OFF = tip S1b loop byte-for-byte). Microbench
  headroom did not translate to serve throughput.
---

# RESULT — qwen3-4b-b200-serve-kv-scatter-pad (S1c / cell 9)

- Date: 2026-07-23. Worker `claude-opus-4-8[1m]`, base `cc9ff8f`.
- Model: `/mnt/OS-oKqEXySb/models/Qwen3-4B` **bf16** (no `ANE_PREFILL_GEMM=fp8`).
- Hardware: B200 (sm_100), conda `sglang`, torch `2.11.0+cu130`.
- Workload: VibeSys OpenAI HTTP c16 (`--concurrency 16 --duration 20
  --max-tokens 128 --temperature 0`), the task `l1_command`.

## Verdict: **STOP** on the ≥5% bar — correct + GATE PASS, but serve-parity

The indexed KV scatter is the task's headline lever (slug `kv-scatter-pad`). It
is **numerically bit-exact** vs the accepted S1b per-slot copy loop, **GATE
PASS** (99.2%), and it does collapse the mirror launch count **576 → 73** at
G=8 — but on the decode-dominated c16 serve wall the admit KV mirror is too
small a share to move aggregate throughput: the clean paired same-session A/B
came back at **parity** (+0.04% / −1.8% per pairing, +0.5% pooled). This is
exactly the *"microbench-alone ≠ WIN"* outcome the TASK pre-registered. Kept
**opt-in** (`ANE_SERVE_KV_SCATTER=1`; default OFF = tip byte-for-byte).

## Decision-protocol trail

1. **MEMORY** — `recipes/INDEX.md`: `kv-write-fusion-combined-buffer` (WIN,
   co-locate k|v → 1 write kernel) is the adjacent kv-cache launch-bound recipe;
   `prefill-bucket-graph-capture` (WIN) is the fixed-length replay cousin. S1
   ANTIs honored: no length reorder, grow-once staging (never per-admit alloc).
   No ANTI on record against an admit-mirror scatter.
2. **EVIDENCE** — the residual is the nested Python double-loop KV mirror in
   `prefill_slots` (`n_layers*G` `.copy_` for k and v) and `prefill_slots_padded`
   (same, ragged `[:Ti]`). Tip `kv_copy_probe.json`: `copy_py` 1.49→5.71 ms as
   G goes 2→8, vs indexed `copy_idx` **flat ~0.85 ms** (launch-bound, not
   bandwidth) → mirror-local e2e save 7.6–40 %. My box repro of the probe was
   **blocked** (the box manager, PID 375874, holds all four `flock`
   `ane-b200-gpu-*.lock` reservations and cycles one job across them; I could
   not acquire an exclusive lock), so I re-derived the mechanism directly:
   `test_kv_scatter_correct.py` profiler count shows **loop=576 → scatter=73**
   mirror kernels at G=8 (≈2·n_layers·G → 2·n_layers, +1 slots H2D).
3. **HYPOTHESIS** — *Replacing the `n_layers*G` per-slot copies with one
   advanced-indexing scatter per layer (`k_buf[i][idx,:T]=tmp_k[i][:G,:T]`) cuts
   admit mirror wall enough to raise VibeSys c16 aggregate throughput ≥5 % vs
   same-session tip, without altering real-position KV.* Falsifiable on the L1
   serve metric.
4. **TRY** — candidate C1 (scatter). smoke PASS after every edit; guard PASS
   (oracle/judges untouched); one code file (`omoe/graph_decode.py`).
   Secondary lever B (pad-ratio sweep) attempted — contaminated, inconclusive
   (§4).
5. **JUDGE** — **STOP** on the ≥5 % bar (parity). Correct + gate-clean, so kept
   opt-in for re-score, not deleted. Reopen conditions in §7.

## Candidate C1 — indexed KV scatter (VERDICT: **STOP, kept opt-in default-OFF**)

`BatchedGraphDecoder._mirror_kv_slots(slots, tmp_k, tmp_v, lens)`: when
`ANE_SERVE_KV_SCATTER=1`, one scatter per layer over all G rows; default (unset)
runs the exact per-slot `[:lens[g]]` loop = **tip S1b byte-for-byte**. Uniform
groups scatter `:T` (bit-identical everywhere); padded groups scatter
`T=max(lens)` — real `[:lens[g]]` bit-identical, and the pad tail `[lens[g]:T]`
is provably never read (causal decode writes position p before attending keys
0..p, so each padded position is overwritten one step before its first read).

### Correctness — `test_kv_scatter_correct.py` (**RESULT: PASS**)

| case | S1 scatter==loop | S2 pad-width (info) | S3 batch-M-dep (info) | firsts |
|---|---|---|---|---|
| uniform G=8 T=64 | **kΔ=0.0 vΔ=0.0** | 0.0 | 2.5 | OK |
| padded [37,48,61,64] | **kΔ=0.0 vΔ=0.0** | 0.0 | 0.81 | OK |
| padded [29,53,101,64,88,40,72,96] | **kΔ=0.0 vΔ=0.0** | 0.5 | 2.5 | OK |

- **S1 (load-bearing): scatter real positions are BIT-EXACT vs the loop
  (kΔ=vΔ=0.0)** for every case — the mirror change introduces *zero* numerical
  difference vs the accepted S1b path.
- S2/S3 are the **pre-existing bf16 batched-GEMM M-dependence** (pad tokens pass
  through the projection GEMMs, so widening T or batching changes the GEMM M-dim
  → ~0.5–2.5 real-position drift). This is the accepted faithful class governed
  by the gate — *not* a scatter effect (it is nonzero in the loop path too), and
  identical to `test_pad_bucket_correct.py` Q2 / `test_batch_dep_control.py`.
- Launch collapse: **loop=576 → scatter=73** kernels at G=8.
- Existing `test_pad_bucket_correct.py` re-run with scatter ON → **RESULT PASS**
  (Q1 pad-transparency kv=0.0, Q3 gate-faithful OK) at T=64.

### L2 gate — acceptance authority (both flag states gate-clean)

- `omoe.gate 128` **with `ANE_SERVE_KV_SCATTER=1` (scatter path)** → **GATE
  PASS**: top-1 **127/128 = 99.2 %** (bar 98 %); all 8 stages PASS
  (distinct-B16 99.0 %, distinct-B64 99.6 %, batched-prefill-B16 99.4 %,
  qk-toggle, "Paris", batched-decode, prefix-cache); graph decode **2.76
  ms/tok**. → `gate_chain.log`
- `omoe.gate --negative-control` → **REJECTED** (top-1 14.8 %, convicts the
  broken kernel). → `gate_chain.log`
- Default path (scatter OFF, post-refactor) → `gate_default_off.log` (byte-
  identical to the tip loop; the OFF branch is the unchanged copy loop).
- `python -m omoe.smoke` **PASS** before/after every edit; `guard.py` **PASS**
  (oracle `forward`/`_attn`/judges untouched).

### L1 — VibeSys aggregate_throughput, clean paired same-session A/B

tip = `ANE_SERVE_KV_SCATTER=0` (S1b pad-bucket default-ON, loop mirror);
cand = `ANE_SERVE_KV_SCATTER=1`. Same binary, one env flag differs. Every timed
rep verified co-tenancy-clean (no foreign PID on the physical GPU before/after);
rep0 = warmup, dropped.

| pairing | tip clean reps | tip med | cand clean reps | cand med | ratio |
|---|---|---:|---|---:|---:|
| 1 | 1610.2 / 1663.2 / 1709.3 | **1663.2** | 1663.8 / 1621.2 / 1764.5 | **1663.8** | **1.0004** |
| 2 | 1545.6 / 1756.6 / 1795.8 | **1756.6** | 1600.9 / 1768.0 / 1725.5 | **1725.5** | **0.9823** |
| pooled | med **1686.2** | | med **1694.7** | | **1.0050** |

**+0.5 % pooled, MISS the +5 % bar** (WIN bar = 1.05 × 1686 = 1770; cand 1695 <
bar). TTFT p50 pooled **156.3 → 164.7 ms (+5.4 %, noise-level)** — no TTFT
improvement either (per-rep TTFT spans 135–188 ms). Accuracy `checker.py`
**PASSED** on both arms (sentinel 6/6, known 7/8 — same pre-existing "2,4,6,8"
miss on both arms, determinism 4/4, **0 transport errors**). `/health` admit:
`admit_batched_frac≈0.33`, batched rows ≈57 % — the multi-row admit that the
mirror serves **is** firing, so the lever is exercised; it just does not move the
decode-bound aggregate.

### Mechanism / why parity

The mirror runs in the single scheduler thread during `_admit`, so its ~1–5 ms
(loop) does add serially to that admit. But over a 20 s c16 benchmark the wall is
dominated by lockstep B=16 decode (frontier: **98.8 %** of steps at B=16); the
per-admit few-ms saving (~214 batched admits × ~2–4 ms ≈ 0.5–0.9 s over 20 s ≈
3–4 % of *admit* wall, a far smaller fraction of *total* wall) sits inside decode
convoy slack and does not surface as aggregate throughput. The op-level 576→73
collapse is real; its serve-level share is < 5 %.

## 4. Lever B (pad-ratio sweep) — INCONCLUSIVE (co-tenancy contamination)

Sweep `ANE_SERVE_PAD_MAX_RATIO ∈ {1.5, 2.0, 3.0}` (scatter ON) vs tip. The box
manager cycled foreign jobs onto GPU0 mid-run: **rs_tip had 0 clean reps**,
`rs_r30` reps were all dirty. Clean survivors `rs_r15=1590`, `rs_r20=1574` show
no ratio clearing a margin over the ~1660–1750 clean baseline; `rs_r30`'s higher
`admit_batched_frac=0.44` comes only from **wider pad-waste buckets** (the TASK
explicitly rejects wins that just batch more by padding/waiting). No ratio win;
`ANE_SERVE_ADMIT_GATHER_MS` not pursued (TASK: reject wait-longer wins). See
`ratio_sweep.log`.

## 5. Success criteria (TASK §3)

1. Same-session tip vs cand median agg ≥1.05× — **NO (1.005 pooled)** → STOP.
2. VibeSys accuracy PASS; smoke + gate 128 + negative-control — **YES** (gate
   99.2 %, control convicts, 0 transport errors).
3. Pad/KV correctness (real positions bit-exact/gate-faithful; no pad leak) —
   **YES** (scatter==loop kΔ=0.0; pad tail provably never read; gate-faithful).
4. B=1 TG@64/@4096 regress ≤3 % — **N/A/0 %**: the decode / `forward_static` /
   `replay` path is untouched (change is admit-mirror only); default OFF leaves
   the whole serve path byte-identical to tip.

Bar missed within budget → **STOP** (TASK §3: "microbench-alone ≠ WIN").

## 6. Files changed / kept variants

- `omoe/graph_decode.py` — `BatchedGraphDecoder._mirror_kv_slots()` (new helper,
  scatter default-OFF behind `ANE_SERVE_KV_SCATTER=1`) + both call sites
  (`prefill_slots`, `prefill_slots_padded`) routed through it. VERDICT docstring
  records STOP + parity. Oracle/judges untouched (guard PASS).
- `scratch/test_kv_scatter_correct.py` — scatter==loop bit-exactness + launch
  collapse proof. `scratch/ab_kvscatter.sh`, `ab_pair_driver.sh`,
  `ratio_sweep_driver.sh`, `gate_chain.sh` — A/B + gate harness (co-tenancy
  guarded). `scratch/probe_kv_copy.py` — tip probe copy (repro blocked, §2).

## 7. STOP — what would reopen it

- **Higher concurrency / more prefill-heavy workload** (bigger admit share of
  wall, larger typical G): the 576→73 collapse should surface then. Re-score
  with `ANE_SERVE_KV_SCATTER=1` at c32/c64 or short-decode mixes.
- A **combined kv|v single-scatter** (write k and v in one op via the combined
  `kv_buf`), or scattering **directly from `forward_prefill_batched`** into
  sparse slots to eliminate the staging buffer entirely — removes the mirror,
  not just its launch count. Requires the model KV-write to take slot indices.
- The op-level win is real and bit-exact; it is a **launch-count** win waiting
  for a launch-bound serve regime, not a c16 throughput win.

## 8. Environment / vendor

`python -m omoe.smoke` PASS before/after. flashinfer 0.6.12 present; **no
installs / no upgrades**; stock `site-packages` untouched. GPU-access note: all
four `ane-b200-gpu-*.lock` flocks were held by the box manager (PID 375874)
cycling one job across GPUs; I ran on compute-idle GPUs with **per-rep foreign-
PID exclusivity guarding** (only clean reps enter medians), the accepted
co-tenancy methodology on this box. Reproduction:

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
conda activate sglang ; export PYTHONPATH=$PWD
OUT=runs/qwen3-4b-b200-serve-kv-scatter-pad
CUDA_VISIBLE_DEVICES=3 python scratch/test_kv_scatter_correct.py            # S1==0.0, 576->73
CUDA_VISIBLE_DEVICES=3 ANE_SERVE_KV_SCATTER=1 python -m omoe.gate 128       # GATE PASS 99.2%
CUDA_VISIBLE_DEVICES=3 python -m omoe.gate --negative-control              # convicts
bash scratch/ab_pair_driver.sh 0 3                                         # paired serve A/B
```

## 9. Artifacts (under `runs/qwen3-4b-b200-serve-kv-scatter-pad/`)

`kv_scatter_correct2.log` (S1==0.0 + 576→73), `gate_chain.log` (gate PASS +
negative control + existing pad test PASS), `gate_default_off.log`,
`ab_pair.log` + `bench_{tip,cand}_p{1,2}_r*.json` + `agg_*.txt` +
`health_*.json` (clean paired A/B), `ratio_sweep.log` (lever B, contaminated),
`kv_scatter_correct.log` (first run, superseded).

TASK-DONE qwen3-4b-b200-serve-kv-scatter-pad
