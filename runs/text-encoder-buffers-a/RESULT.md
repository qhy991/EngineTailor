---
slug: text-encoder-buffers-a
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_generate_s
metric_before: 247.855
metric_after: 242.15
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: text-encoder-layer-prefetch-overlap=DID_NOT_HOLD;growing-window-ramp-cost-is-first-touch=HELD
direction_id: text-encoder-path
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Reusing one Qwen text-encoder weight-buffer set per prefetch slot (allocated once, recycled by swap) removes the per-layer first-touch of ~47 GiB of fresh Metal pages and cuts the text-encoder stage wall by 20% on s2-conflict; the whole pre-denoise window shrinks because the freed SSD/CPU bandwidth also speeds the DiT residency walk.
direction_evidence: RESULT.md,runs/text-encoder-buffers-a/ab/paired-ab.json,runs/text-encoder-buffers-a/RESULT.md
direction_reopen_trigger:
summary: Byte-identical Qwen text-encoder buffer reuse (one set per prefetch slot, recycled) removed 47 GiB of fresh-page first-touch per process; cell medians s1 -1.4%, s2 -2.2% locally, judge fast trial 19 SCREENED (s1 -4.96%, s3 -3.27%, s4 -1.85% vs reference R).
---

# text-encoder-buffers-a — reuse the Qwen text-encoder weight buffers

Candidate commit: `a5a3bf4ece2aaef5c36359eaf686c9514e8f591c`
(base `31091cb98df0bf25910ee0aee7d3104469f8ebf0`; one file changed:
`enginetailor/models/minimax_h3/vendor/h3c/h3_text_encoder.c`, +70/-67)

## 0. Smoke

- `python -m enginetailor.models.minimax_h3.smoke` → **SMOKE PASS**
  (cells, vendored=67, deviations=1, capture=frozen,
  `source_digest=b0be1b59d943`).
- `python -m enginetailor.smoke` (repository-wide CPU gate) → exit 2, with 31
  imports failing `ModuleNotFoundError: No module named 'torch'` in this box's
  venv. Pre-existing environment gap, not this change: the failing imports are
  torch-backed backends that have nothing to do with this lane, and my diff is
  one vendored `.c` file that no Python path imports. Recorded so the supervisor
  reads it as the environment's state, not a regression.

## 1. Evidence before any change (step-1 attribution)

Profiling ladder: `skills/enginetailor-profiling/SKILL.md` §1 sent me to the
wall-vs-GPU question first ("Is wall >> GPU-busy?"), and
`skills/metal-profile-report/SKILL.md` to the stage timeline.
`skills/enginetailor-measurement-design/SKILL.md` +
`references/metal.md` gave the unit rule (one cell per measurement, never
per-op) and the pairing rule (interleave arms tightly, ABBA; pipeline creation
belongs to warm-up). KernelWiki: `mwiki query` returned
`metal-memory-threadgroups` ("统一内存仍然有访问时序": reuse a buffer and keep GPU
intermediates instead of re-reading/re-converting — the candidate recipe I took),
`metal-profiling` ("trace the request critical path before the hotspot") and
`fusion`. No wiki page covers `newBufferWithLength` / anonymous-buffer
first-touch cost — that is a gap I had to measure by hand.

Engine profile already shows the shape (`--profile`, stderr):

| cell (base build) | text encoder wall | encode | GPU wait | root-gpu | peak | **alloc bytes** |
|---|---:|---:|---:|---:|---:|---:|
| s1-establish | 8.154 s | 0.539 s | 2.454 s | 0.273 s | 3.662 GiB | **46.889 GiB** |
| s2-conflict | 7.112 s | 0.545 s | 2.503 s | 0.274 s | 3.662 GiB | **46.889 GiB** |

`alloc` is 46.9 GiB cumulative against a 3.66 GiB peak: the text encoder does
allocate ~47 GiB of fresh Metal buffers per process. What that *costs* is not
visible in the aggregate stat, so I built a throw-away instrumented copy of the
same tree (`runs/text-encoder-buffers-a/build-diag`, built with `--vendor
/tmp/qwen-diag-src`; **never submitted**, reverted immediately) that times the
three hosts of cost inside `h3_text_encoder.c` and prints one `h3 diag: qwen`
line:

| cell | wall | `newBufferWithLength` (alloc) | `pread` CPU summed over the 8 lanes | main-thread join (slot wait) | GPU wait | root-gpu |
|---|---:|---:|---:|---:|---:|---:|
| s1-establish | 5.615 s | **0.020 s** | 52.571 s | 1.239 s | 2.760 s | 0.744 s |
| s2-conflict | 7.112 s | **0.008 s** | 34.087 s | 0.428 s | 2.503 s | 0.274 s |

**The allocation call is 0.02 s, not seconds.** The TASK's `< 1 s` falsifier for
"allocation plus zero-fill" therefore fires *only if* the fresh-page cost is
inside `newBufferWithLength`; it is not — the pages are faulted on first write,
which happens inside the `pread`. So the mechanism had to be split by a second
measurement (below), not assumed.

CPU/disk-only floor, no GPU (`/tmp/iotest/faultcost.c`, 262 MB `pread` chunks
from `FL2VA/text_encoder/*.safetensors`, page-cache-warm):

| pattern | throughput |
|---|---:|
| a fresh `mmap` per chunk (today's code, one fresh buffer per layer) | 12.2 – 12.7 GB/s |
| one buffer reused for every chunk | 19.6 – 22.8 GB/s |

→ first-touch of fresh anonymous pages costs ~1.8× on warm data; over 47 GiB
that is ~1.6–1.8 s of pure fault overhead per process, on top of the bytes.

**Stage `h3_gpu_create` (TASK §5):** not measured. I priced the direction
`process-startup-compile` only as the residual `real_s − Σ(stages)`, which these
runs cannot separate because the encoders, the DiT residency walk and the video
VAE encoder overlap. Recorded as a gap, not a result.

## 2. Screen (step 2)

- **(a) persistent slot buffers — implemented, measured, HELD.** See §3–§4.
- **(b) zero-copy mapping** (`H3_ZERO_COPY_WEIGHTS=1`, env-only on the base
  build, `runner.run_cell` with the override). **Aborted as a loser:** on
  `s1-establish` and `s2-conflict` the arms did not finish within 400 s against
  base walls of 38.7 s / 46.7 s, so the mapped path reads the 47 GiB at
  fault granularity instead of in ~262 MB `pread`s. Consistent with the
  measured rate in `h3.c`'s residency note (`touch` walk 1.66 GB/s vs `pread`
  13.3 GB/s) and with `evidence/prepared-weight-denoise-excess.md`. Bounded
  rejection, not a paired number: I killed the runs rather than spend the
  budget.
- **(c) more prefetch lanes / depth** — does not move the wall. `s1-establish`,
  base build, ABBA:
  - depth 3 → depth 6: text 7.476 s vs 6.977 / 7.321 s (means 7.48 vs 7.15,
    inside the ±0.4 s run-to-run spread); `real_s` 38.63/38.61 vs 38.44/38.61.
  - lanes 8 → lanes 4: text 7.805/6.955 vs 7.193/7.518 (means 7.38 vs 7.36);
    `real_s` 39.20/38.83 vs 39.01/39.06.
  → the loop is bytes-bound, not concurrency-bound. Lever (c) is falsified.

## 3. The change

`h3_text_encoder.c`. Every Qwen layer has the same shapes, so a slot never
needs a new buffer set. Each prefetch slot now owns one `text_layer_weights` set
for the whole encode (`slot->allocated`), and the layer being computed owns one
more:

- `layer_weights_allocate_owned` / `layer_weights_release` allocate into and
  free an owned set; the set is **not** registered in `load.deferred`, so
  `retire_deferred` no longer frees it after every layer.
- `prefetch_slot_start` preserves `weights`/`allocated` across its reset and
  allocates only on a slot's first use.
- `prefetch_slot_take` **swaps**: the caller's set (the layer that used it was
  submitted and `h3_gpu_submit` waited for completion) becomes the slot's spare,
  and the lanes' freshly-filled set becomes the caller's compute buffer. The
  restarted slot refills the same pages.
- Layer 0 and the `H3_QWEN_PREFETCH=0` fallback read into that same owned set
  (`layer_weights_read_lane`), so no path allocates per layer.
- `finished:` releases the compute set and the slots' sets.

Total live sets = `depth + 1` (4 on M5): **peak footprint is unchanged**
(10.21 → 10.22 GiB, ceiling 84 GB). The embedding lookup keeps the deferred
path. The dead deferred per-layer loader was deleted (0 warnings).

Same bytes reach the same kernels; byte-identity is verified, not assumed.

## 4. Per-stage A/B (step 4), base vs candidate

Two builds: base `8906ad5827e2ef296c8e50af7d1a56f696e62ba0e16e6cb7997f443cde13f7c8`
(built in a pristine detached worktree at the base commit) and candidate
`c198358b4e003bc9978e71e6d37c8106d10f9a1cf0e8ef6a814ed2891950778b`. Fresh
process per run, one `s1-establish` prewarm first (recipe
`growing-window-ramp-cost-is-first-touch`), order A B B A.

| run | s1 wall | s1 text | s2 wall | s2 text | s2 DiT load |
|---|---:|---:|---:|---:|---:|
| base-0 | 38.69 | 7.014 | 46.66 | 5.759 | 10.442 |
| cand-0 | 38.74 | 6.991 | 45.74 | 4.564 | 9.303 |
| cand-1 | 38.71 | 6.927 | 45.80 | 4.620 | 9.342 |
| base-1 | 39.87 | 8.280 | 46.90 | 5.880 | 10.605 |
| **median base** | **39.28** | 7.65 | **46.78** | 5.82 | 10.52 |
| **median cand** | **38.73** | 6.96 | **45.77** | 4.59 | 9.32 |
| ratio | 0.986 (−1.41%) | | 0.978 (−2.16%) | −20.5% | −11.4% |

Every run is byte-identical to the frozen capture and to each other
(frames `106735d50d80…` s1 / `4803b96fb45b…` s2 and PCM `9f6258e01360…` /
`41b7c198d2b5…`), peak footprint unchanged in both arms.

Where the gain comes from, same runs: the text encoder's **GPU command wait**
drops 2.34/2.27/2.88/3.22 s → 0.36/0.35/0.80/0.86 s, and the **DiT load window**
drops 10.44/10.61 s → 9.30/9.34 s on s2. The text stage itself loses 1.2 s
(−20%) on s2 and ~0 on s1 (s1's base-1 was an 8.28 s outlier); `denoise` moves
+0.3% within the run-to-run bump, i.e. inside `noise.cell`. So the mechanism is
two-sided: the text encoder stops paying per-layer first-touch, and the DiT
residency walk stops competing with that fault churn for the SSD and the CPU.

## 5. Ledger trials

- **Trial 19, `text-encoder-buffers-a-fast-1`, fast, `a5a3bf4e`: SCREENED,
  `all_exact: true`.** Cells vs the pinned baseline build:
  s1 41.435 → 27.50 (−33.63%), s3 49.825 → 34.05 (−31.66%),
  s4 94.285 → 76.245 (−19.13%); every candidate run exact.
  Against reference R = trial 14 (`fl2va-encoder-overlap-a-full-1`, cells
  s1 28.935, s3 35.200, s4 77.680) the increment is
  s1 −4.96%, s3 −3.27%, s4 −1.85% — all ≥ 0.5% better than R, which is the
  TASK §0 precondition for requesting `full`.
- **Trial 20, `text-encoder-buffers-a-full-1`, full, `a5a3bf4e`: ADMITTED,
  `all_exact: true`, `suite_change = -28.14%`** ("suite -28.14%, every run
  byte-identical"), candidate suite 242.15 s vs paired baseline 336.99 s.
  Per cell (baseline → candidate): s1 41.480 → 27.705 (−33.21%),
  s2 50.700 → 34.605 (−31.75%), s3 50.115 → 34.540 (−31.08%),
  s4 94.495 → 76.530 (−19.01%), s5 50.130 → 34.680 (−30.82%),
  s6 50.070 → 34.090 (−31.92%); 2 of 2 runs exact in every cell.
  **Increment vs reference R = trial 14** (cells s1 28.935, s2 35.515,
  s3 35.200, s4 77.680, s5 35.310, s6 35.200, suite 247.855):
  **inc = 242.15/247.855 − 1 = −2.30%**, and every per-cell ratio vs R is
  s1 −4.25%, s2 −2.56%, s3 −1.88%, s4 −1.48%, s5 −1.78%, s6 −3.15% —
  all ≤ +1.5%, so the PLAN.md integration rule (inc ≤ −0.5%, every cell
  ratio ≤ +1.5%, own full trial ADMITTED) is met.

Gate line (controller's copy, `TEMPLATE-native.md` §4b — the in-worktree
`python -m enginetailor.models.minimax_h3.gate_judge` pins a superseded
judge-config hash and fails closed for every commit):

```
$ /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python \
    /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/minimax_h3/gate_judge.py \
    --runtime-worktree /Users/infini-studio/Research/enginetailor-text-encoder-buffers-a
GATE PASS: judge trial 20 ADMITTED a5a3bf4ece2aaef5c36359eaf686c9514e8f591c at full tier:
suite 242.15 s vs paired baseline 336.99 s (-28.14%), every run byte-identical
(1 admitted, none contrary)
```

## 6. Verdict

**ENABLE.** The candidate is an ADMITTED full-tier judge trial (20) on the
exact commit, byte-identical in every run, with no cell slower than its paired
baseline, `GATE PASS`, lane smoke PASS, no oracle edits, no footprint growth
(10.22 GiB vs a 84 GB ceiling), and `inc = −2.30%` against reference R — a
stable paired e2e gain that misses the optional ≥ 5% WIN bar. It is
`default_on` because the change is the tip path itself; the rollback is
`git revert a5a3bf4e` (one file, no data or format change, no new env knob).
Integration value in one sentence: it is the first win on the pre-denoise
encoder path, and it does it by removing a mechanism (47 GiB of fresh-page
first-touch per process) that also taxes the DiT residency walk — the DiT load
window fell 10.5 → 9.3 s on s2 for free.

**What would reopen a STOP:** nothing to reopen — this is not a STOP. The
falsified directions are (b) zero-copy mapping (fault-granularity reads; §2) and
(c) more lanes/depth (bytes-bound; §2). A future reopen for this direction would
be a change to the *bytes*: a prepared text-encoder weight format that is read
once per boot (cross-process residency), or admitting a non-exact text-encoder
precision under Layer N. Neither is in this task's `source_change_paths`.

## 7. Reproduce

```bash
export ENGINETAILOR_MODEL_DIR=/Users/infini-studio/ApxInf-Model
python -m enginetailor.models.minimax_h3.build --out runs/text-encoder-buffers-a/build-cand
cd runs/text-encoder-buffers-a/build-cand/src && ./h3 --enginetailor-prepare -d "$ENGINETAILOR_MODEL_DIR/MiniMax-H3"
python -m enginetailor.models.minimax_h3.runner --build runs/text-encoder-buffers-a/build-cand \
  --cell s2-conflict --out runs/text-encoder-buffers-a/ab/s2-conflict-cand1
```

Evidence: `runs/text-encoder-buffers-a/ab/` (8 paired runs), `runs/text-encoder-buffers-a/runs/`
(diag, screen, baseline), `runs/text-encoder-buffers-a/recipes/qwen-text-encoder-buffer-reuse.md`
(transferable mechanism).

TASK-DONE text-encoder-buffers-a
