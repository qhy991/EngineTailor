---
slug: mlx-direct-gemv-remeasure
verdict: STOP
stop_reason: PRODUCT_GPU_WORK_SUBBAR
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.000000
metric_after: 0.955886
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: Authoritative DIRECT (no-sidecar) product A/B of the bit-exact gemv-projection candidate is MEASURED and stable (five blocks all negative, CV 0.53%) at median B/A 0.9560 / +4.41% — under the strict 5% bar, so PRODUCT_GPU_WORK_SUBBAR; gate PASS, control convicted, candidate kept default-OFF.
---

# Direct locked product-A/B of the staged `gemv-projection` candidate

**Verdict: STOP — `PRODUCT_GPU_WORK_SUBBAR`.** The one authoritative **direct**
(no-sidecar) `MEASURED` product A/B of the bit-identical `gemv-projection`
candidate is **stable** (five recomputed B/A post-first ratios all negative, CV
0.53%) but its **median block ratio is 0.9560 (+4.41%)** — inside the
`0.950 < B/A < 1.0` sub-5% band, not the `≤ 0.950` win band. This is a *measured
sub-bar* outcome, not a falsification of the lever and not an unstable-surface
finding. The candidate stays **default-OFF** (external variant); gate PASSes and
the negative control is convicted.

This re-run did exactly what the campaign asked: it removed the quiescence
sidecar (which admitted 0/30 windows on this active workstation and so never
produced an authoritative number) and measured the paired B/A **directly** under
`flock`. The paired ratio proved **contention-robust** — host load fell from
23.0 → 5.4 across the run yet block CV was 0.53%. The number it produced,
however, is **+4.41%**, materially smaller than the exploratory **−15.4%** the v2
dry-run reported on the *synchronized* runner. See "Why the product number is
4.4% not 15%" below — this is the substantive result of the re-measure.

## Decision protocol trace

**(1) MEMORY.** `recipes/INDEX.md` → the governing recipe is
`parity-seam-table-memoization` (WIN, −6.3% MLX decode by memoizing position-only
cos/sin bit-exactly) — the `cached-norm-rope` host-dispatch lever this candidate
rides; plus `projection-weight-fusion` (CONDITIONAL, 1.28x at decode-M) and
`gemm-swiglu-epilogue-fusion` for the gate/up fusion. `EXPERIENCE.md` records the
sibling `mlx-v2-fusion-host-dispatch` as STOP (gate=PASS, fusion sub-bar at B=1).
No ANTI/REJECTED blocks the direct-measure premise. The candidate was already
built and gate-passing; this task is a measurement re-run, not a new mechanism.

**(2) EVIDENCE.** The evidence *is* the direct product A/B (per the contract this
is a measure-only re-run; "do not design a new mechanism"). Per the headroom
citation the win is carried by host-dispatch memoization (`cached-norm-rope`),
not the gate/up GPU-work (~1.8% at B=1, bandwidth-bound). GPU-work at B=1 is thin
and was not chased.

**(3) HYPOTHESIS (falsifiable).** *"The bit-exact gemv-projection candidate,
measured on the authoritative DIRECT (no-sidecar) `omoe.bench_mlx_product_ab`
path, will reproduce a stable ≥5% paired speedup (median B/A ≤ 0.950)."*
→ **Falsified on the ≥5% clause** (median B/A 0.9560, +4.41%); **confirmed on the
stability clause** (all five blocks negative, CV 0.53%).

**(4) TRY.** Restored the bit-identical candidate from
`task/mlx-v2-gemv-projection-gpu-work`; smoke PASS; 6/6 candidate tests PASS
(incl. the MLX-guarded bit-exactness of the memoized seams across the RoPE table
boundary and the fused gate/up vs two-GEMV MLP at L=1/4/512). One direct product
A/B, one positive gate, one negative control. No sidecar, no admission wait, no
host monitor, no auto-retry, no output overwrite.

**(5) JUDGE.** MEASURED + stable + sub-5% ⇒ `PRODUCT_GPU_WORK_SUBBAR` STOP (the
win_bar's explicit sub-band verdict). Not `UNSTABLE_PRODUCT_AB` (no sign-flip,
CV ≪ 5%). Kept default-OFF. Reopening evidence stated at the end.

## Authoritative DIRECT product A/B (acceptance metric)

`flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx_product_ab
--candidate-variant gemv-projection --model Qwen/Qwen3-0.6B --revision
c1899de2… --prompt-tokens 512 --steps 128 --max-context 2048 --output
evidence/product-ab.json` — run **once**, `status = MEASURED_PRODUCT_AB_EXACT`,
schema `omoe.mlx_lm_product_ab_benchmark.v1`. Two warmups/arm (ABBA) then five
ABBA/BAAB blocks, 10 samples/arm, in one process on the exact public
`mlx_lm.generate.generate_step` stream (no harness barrier in the token loop).

Primary metric `product_ab_candidate_over_accepted_post_first_ms_per_token_ratio`
(direction: lower):

| arm | post-first ms/token | TTFT ms (median) | e2e ms (median) | tok/s (post-first) |
|---|---|---|---|---|
| A = accepted (`public`) | **12.7773** | 245.886 | 1868.248 | 78.264 |
| B = candidate (`gemv-projection`) | **12.2137** | 238.345 | 1789.059 | 81.875 |

- **Overall median B/A = 0.955886** → **candidate_speedup_percent = +4.411%**,
  B−A = **−0.5637 ms/token**.

### Five recomputed per-block B/A post-first ratios (the stability judgement)

| block | order | B/A ratio | B−A ms/token |
|---|---|---|---|
| 0 | ABBA | 0.957957 | −0.5357 |
| 1 | BAAB | 0.949837 | −0.6444 |
| 2 | ABBA | 0.955992 | −0.5619 |
| 3 | BAAB | 0.961845 | −0.4870 |
| 4 | ABBA | 0.948442 | −0.6638 |

- **All five negative** (candidate faster in every block) — same-sign ✔
- **Median block ratio = 0.955992** (min 0.948442, max 0.961845)
- **Block CV = 0.53%** (population) / 0.59% (sample) — ≪ ~5% ✔ → **STABLE surface**
- Median block ratio **0.9560 > 0.950** ⇒ sub-5% ⇒ `PRODUCT_GPU_WORK_SUBBAR`.

Peak MLX memory: the `bench_mlx_product_ab.v1` schema does not record peak memory
(both A and B MLX runners coexist in one process — a stated protocol limitation).
The gate run (single candidate MLX runner + PyTorch/MPS reference) recorded
`peak_memory_bytes = 2,305,331,268` (~2.15 GB) during timed decode and candidate
`memory_after_load.peak_bytes = 1,192,099,848` (~1.11 GB).

## Correctness — gate PASS + negative control convicted (raw Metal lock)

`omoe.gate_mlx` (candidate `gemv-projection`, prompt=512, steps=128,
max-context=2048, revision `c1899de2…`):

| gate run | teacher-forced | batch B4 | split-prefill | Paris | verdict |
|---|---|---|---|---|---|
| **candidate** `gemv-projection` | 126/128 = 98.438% | 63/64 = 98.438% | 2/2 | PASS | **GATE PASS** |
| candidate `--negative-control` | 0/128 | 0/64 | — | — | **CONTROL PASS (convicted)** |

Candidate counts are **identical to accepted-public** → bit-safe end-to-end. The
negative control (logits rolled by one) was convicted by both teacher-forced
stages, proving the gate discriminates. Gate synchronized timing median
**18.978 ms/token** (see below).

## Why the product number is 4.4% not 15% (the substantive finding)

The v2 exploratory **−15.4%** (B/A 0.846) was measured on the **synchronized**
runner (`omoe.bench_mlx`), which drains the Metal stream every step so **host
dispatch sits on the critical path** — exactly where the `cached-norm-rope`
memoization (skipping per-call cos/sin re-derivation and norm-weight upcasts)
pays off. This gate reproduces that surface: gate timing median **18.978
ms/token**, matching v2's 18.965 (< 20.08 public).

The **acceptance** path is different by design: `bench_mlx_product_ab` runs the
**exact public `generate_step` stream with asynchronous lookahead and no
per-token barrier** — the path users actually run. There, both arms decode at
~12.2–12.8 ms/token (far faster than the 18–22 ms/token synchronized surface)
because the async lookahead **already overlaps host dispatch with GPU work**. The
memoization lever therefore has much less exposed host-dispatch to remove, so its
payoff compresses from ~15% (synchronized) to **+4.4%** (product/async). GPU-work
at B=1 is bandwidth-bound and thin (~1.8%), consistent with the residual. The
paired ratio is real and stable — it just clears only 4.4% of the async
critical path, under the strict 5% product bar.

## Environment resolution (recorded ambiguity)

The dispatch goal string carried a **templated env for a different box/target**:
`conda activate sglang` and `ANE_MODEL_DIR=$DATA/models/Qwen3-4B`
(the B200 Qwen3-4B tasks). On this M1 Pro MLX box:

- **No conda** is installed (`$HOME/miniconda3/etc/profile.d/conda.sh` absent).
  The MLX stack lives in the box `ANE_VENV`
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv` (python 3.11.2,
  mlx 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.12.1) — an **exact
  match** to the predecessor's recorded provenance. All runs used it.
- `ANE_MODEL_DIR=…/Qwen3-4B` is **incompatible** with this task's
  `--model Qwen/Qwen3-0.6B`: `omoe.mlx_runner.resolve_snapshot` cross-checks and
  raises `ValueError: ANE_MODEL_DIR names a different repository than --model`.
  The first launch aborted on this **before any model load or measurement**
  (`evidence/product-ab.config-error-prerun.log`); it produced **no A/B numbers**
  and so did not consume the one-invocation budget (that budget guards against
  measurement fishing — nothing was measured). Resolved per the contract by
  taking the model from `.task-contract.json` / TASK.md (`Qwen/Qwen3-0.6B`) and
  **unsetting `ANE_MODEL_DIR`**, so the harness resolves the exact cached
  snapshot `c1899de2…` (`HF_HUB_OFFLINE=1`). `PYTHONPATH=$PWD` was set because the
  box's `rtk` pytest/console wrapper does not put the worktree root on `sys.path`.

## Provenance (for the supervisor)

- **Host-load snapshot (provenance only, NEVER gated):** pre-run load avg
  **23.01** (ToDesk 80% CPU — the "owner's active workstation" that starved the
  v2 sidecar 0/30); post-run load avg **5.37**. Full snapshots in
  `evidence/host-load-pre.txt` / `evidence/host-load-post.txt`. Block CV 0.53%
  across this load swing confirms the paired ratio is contention-robust — the
  campaign's core premise.
- **Model:** `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`,
  manifest sha256 `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`,
  BF16 (311 tensors). Matches the predecessor.
- **Candidate module** `omoe/mlx_candidate_gemv_projection.py` sha256
  `fefa87255ead4efc8b2c4bf548c0e32315a869ec75b135ca22e40acc4b0ece05` — **bit-identical**
  to the predecessor's recorded candidate (git blob restored from
  `task/mlx-v2-gemv-projection-gpu-work`, hash `64182dcd…`).
- **Benchmark** `omoe/bench_mlx_product_ab.py` sha256
  `0c268a589cac6120c8af9f6172a4ad8d9c91cfde80ac858e94a70eb24734c1b9`.
- Packages: mlx 0.31.2, mlx-lm 0.31.3, huggingface-hub 1.20.1, safetensors 0.8.0,
  tokenizers 0.22.2, torch 2.12.1, transformers 5.12.1; python 3.11.2;
  macOS-26.0-arm64; Apple M1 Pro (applegpu_g13s, 14-core GPU, 16 GiB unified).
- Oracle / gate / harness / `MLX_VARIANTS` registry: **untouched**. No
  `pip install`/upgrade. `git status`: only the two allowed candidate paths added
  (plus `evidence/` + `RESULT.md`). smoke PASS before and after.

## Budget & invocations

- Wall ≪ 2h (A/B 14:13:52→14:14:42, gate+control 14:16:29→14:17:25 UTC).
- **1** authoritative direct product A/B (the config-error abort measured nothing
  and is not counted). **0** optional confirmations (no sign-flip, CV ≪ 5% — the
  contract permits one only if a block sign-flips or CV is high). **1** positive
  gate + **1** negative control. **No** sidecar / admission wait / host monitor /
  `quiescent_metal_measure.py`. All evidence under the worktree `evidence/` only.

## What would reopen this (STOP, not a dead end)

- A **batched** (B≥4) or **longer-context** product A/B where GPU-work share and
  exposed host-dispatch both grow — the memoization + gate/up fusion could clear
  5% once the async lookahead can no longer fully hide dispatch.
- A product-path change that **re-exposes host dispatch** (e.g. a barrier the real
  serving loop imposes) — then the synchronized-surface 15% becomes the operative
  number.
- These are cell/backlog scope changes (M3G is a B=1 tpot cell), i.e. an owner
  decision, not a re-run of this exact target.

## Variants kept (VERDICT docstrings)

- `omoe/mlx_candidate_gemv_projection.py` — the bit-exact `gemv-projection` lane
  (memoized `cached-norm-rope` seams + fused gate/up projection on the
  accepted-public oracle base). Module docstring carries the hypothesis + VERDICT.
  **Default-OFF** external variant; unchanged this task (restored bit-identical).

## Evidence artifacts (under `evidence/`)

- `product-ab.json` — the authoritative direct A/B (full raw sequence + blocks).
- `product-ab.stdout.log` — printed `BENCHMARK_JSON` + human summary.
- `gate-positive.log` — GATE PASS (126/128, 63/64, 2/2, Paris).
- `gate-negative-control.log` — CONTROL PASS (convicted 0/128, 0/64).
- `host-load-pre.txt` / `host-load-post.txt` — provenance host snapshots.
- `product-ab.config-error-prerun.log` — the ANE_MODEL_DIR mismatch abort (no measurement).

TASK-DONE mlx-direct-gemv-remeasure
