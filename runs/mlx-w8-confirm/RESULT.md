---
slug: mlx-w8-confirm
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions:
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 1.0
metric_after: 0.795917
metric_direction: lower
sla_target:
metric_level: L2
cell: 11
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
summary: the re-measurement is clean — median block B/A 0.795917 (-20.41%) with all five blocks negative and block CV 0.2815% against a 3.0% bar (prior contended run 6.7403%), gate reproduced at 127/128 = 99.219% above the 126/128 anchor with the control convicted 0/128+0/64, and the W8 prefill cost is TTFT +70.440 ms (+30.51%) which the -274.082 ms decode phase still overturns for a net -12.98% request e2e.
---

# W8 transformer projections: the contended block was the host, not the lever

**One-line verdict.** Re-measuring the already-built candidate on a quiet-enough
host reproduces the effect and **clears the stability bar by 10.7×**: median
block B/A **0.795917** (−20.41%), all five blocks negative inside a
0.792012–0.797018 band, **block CV 0.2815%** against the ≤ 3.0% bar. The gate
reproduces bit-for-bit at **127/128 = 99.219%**, above the 126/128 BF16 anchor.
This lands the candidate on `main` as a staged, gate-passing, **default-OFF**
external variant. It is deliberately **not** a WIN claim — see §5.

| win-bar condition | bar | measured | |
|---|---|---|---|
| gate main top-1 | ≥ 126/128 (98.4375%) | **127/128 = 99.219%** | ✅ |
| gate sequential B4 | ≥ 63/64 | **63/64 = 98.438%** | ✅ |
| gate split-prefill | 2/2 | **2/2** (oracle_matches 2) | ✅ |
| gate Paris probe | present | `"The capital of France is **Paris**."` | ✅ |
| negative control | convicted | **0/128 and 0/64** | ✅ |
| decode gain | ≥ 5% | **20.41%** | ✅ |
| median block B/A | ≤ 0.950 | **0.795917** | ✅ |
| all five blocks same-sign negative | yes | **yes** (worst −20.30%) | ✅ |
| **block CV** | **≤ 3.0%** | **0.2815%** | ✅ |
| prefill/TTFT cost measured | reported | **+70.440 ms (+30.51%)** — §5 | ✅ |

---

## 1. Restore (step 1) — bit-identical, verified three ways

```bash
git checkout task/mlx-w8-transformer-decode -- \
  omoe/mlx_candidate_w8_transformer.py omoe/mlx_runner.py
```

Nothing was redesigned, re-tuned or re-scoped. Verification:

1. **SHA-256 identity vs the branch** — both files match exactly:
   `omoe/mlx_candidate_w8_transformer.py` =
   `22e9f7d163ea94324b55039fccf57665bbba4ac16d73f083f084288667d876f2`
   (the gate's own `external_candidate.source_sha256` prints the same value),
   `omoe/mlx_runner.py` =
   `fd54d49189eebeca4dd787b9537bf2852021d6839fc7427f0cb482880bceebb3`.
2. **`git diff HEAD --stat` touches exactly the two authorized paths**
   (+376 new candidate file, +1 line in the runner). The runner hunk is purely
   additive — one registry entry
   `"w8-transformer": "omoe.mlx_candidate_w8_transformer",` inside
   `EXTERNAL_MLX_CANDIDATE_MODULES`.
3. **`DEFAULT_MLX_VARIANT` unchanged** — still
   `"cached-norm-rope-gate-up-compiled"` at `omoe/mlx_runner.py:49`.

Configuration is exactly as archived: `QUANT_BITS = 8`,
`DEFAULT_QUANT_GROUP_SIZE = 64`, MLX default **affine** mode, over the seven
per-layer projection roles (q/k/v/o_proj, the fused `concat(gate, up)`,
down_proj). `lm_head` / `embed_tokens` (tied) and every norm stay BF16.
`OMOE_W8_GROUP_SIZE` was **not** set in the environment, so the default 64 is
what ran. Independent corroboration that the restore is bit-identical: this
session's gate reports `peak_memory_bytes=1577725788` = **1577.73 MB**, the same
peak to the byte as the archived run.

`python -m omoe.smoke` → **PASS** before and after.

---

## 2. Step 1 MEMORY — what the archive said about this op-class

- `recipes/INDEX.md` has no W8-weight-only MLX recipe; the closest is
  [`blockscaled-fp8-scope-by-M`](recipes/blockscaled-fp8-scope-by-M.md)
  (CONDITIONAL), whose mechanism is exactly the shape law this candidate obeys:
  weight-only/low-precision GEMM wins where the projection is bandwidth-bound
  and loses as M grows. It predicted the prefill regression in §5 before it was
  measured.
- `EXPERIENCE.md:196` — `qwen3-4b/b200/tg-weight-only-probe`, **REJECTED-STOP**:
  "W8 PASS but ~+0.016 ms (lm_head only)". Treated as **not applicable**, not as
  an ANTI to skip: different model, different hardware (B200/CUDA vs
  M1 Pro/Metal), and — decisively — a different **role scope** (lm_head only vs
  the seven transformer projections here). The precondition that flipped is the
  one `runs/mlx-decode-roofline-attribution/` measured: on this box the BF16
  bytes floor is 6.619 ms/token = 50.3% of the 13.148 ms step, and the
  transformer roles are 880.9 MB of the 1265.5 MB/token — i.e. the bytes are in
  the roles this candidate quantizes, which is precisely what was *not* true of
  the lm_head-only B200 probe.
- `EXPERIENCE.md:256` — this candidate's own prior run, STOP/UNSTABLE_PRODUCT_AB
  with gate=PASS. That is the thing being re-measured.

## 3. Step 2 EVIDENCE — where the wall share is

No new profiling was run and none was needed: the headroom for this task is
already **MEASURED** and the contract names it. The attribution that sizes this
lever is `runs/mlx-decode-roofline-attribution/` — decode at B=1 is
**bandwidth-bound**, the BF16 bytes floor is **50.3%** of the step, and W8
realises 85–103% of its 1.882× byte reduction on decode-shape GEMVs. The
archived byte ledger for this candidate: 1265.50 → 852.62 MB/token (−32.63%),
transformer roles 880.80 → 467.93 MB at 1.8824×, **predicted Δ = 2.1594
ms/token**. Non-view decode primitives 1071 → 1071 — quantizing the fused
`concat(gate, up)` is bit-identical to quantizing the halves separately, so the
accepted fusion survives at **zero dispatch cost**. The missing element was a
clean *stability* read, which is what this task supplies.

## 4. Step 3 HYPOTHESIS — the falsifiable claim

> The prior run's block CV 6.7403% was **host contention, not the lever**. On a
> quieter host the same bits will reproduce a median block B/A ≤ 0.950 with all
> five blocks negative and **CV ≤ 3.0%**, and the realised fraction will fall
> back *inside* the roofline's predicted 85–103% band (the contended run's
> 109.8% was above it — an inflated arm-A reading, not extra speed).

**Both halves confirmed.** CV 0.2815%; realised fraction 2.158128 / 2.1594 =
**99.94%**, inside the band. The contended run was reading high, exactly as the
hypothesis predicted.

---

## 5. The paired A/B (step 4) — one primary run, no confirmation needed

`flock /tmp/ane-m1pro-metal.lock python -m omoe.bench_mlx_product_ab
--candidate-variant w8-transformer --model Qwen/Qwen3-0.6B --revision
c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128
--max-context 2048 --output evidence/product-ab-confirm.json`

Two warmups/arm then five ABBA/BAAB blocks, 10 exact samples/arm, same process,
serial, measured DIRECTLY under `flock`. No sidecar, no admission wait, no host
monitor. **CV passed on the primary run, so the one permitted confirmation run
was not spent.**

### All five block ratios

| block | order | A ms/tok | B ms/tok | Δ ms/tok | **B/A** |
|---|---|---|---|---|---|
| 0 | ABBA | 10.513302 | 8.373379 | −2.139923 | **0.796456** |
| 1 | BAAB | 10.557681 | 8.361809 | −2.195872 | **0.792012** |
| 2 | ABBA | 10.561351 | 8.374774 | −2.186577 | **0.792964** |
| 3 | BAAB | 10.546558 | 8.405797 | −2.140761 | **0.797018** |
| 4 | ABBA | 10.529724 | 8.380791 | −2.148933 | **0.795917** |

- **median block B/A = 0.795917 → −20.41%** (bar ≤ 0.950) ✅
- all five **same-sign negative**; worst block −20.30% ✅
- mean 0.794873, sd 0.002238 → **block CV = 0.2815%** (bar ≤ 3.0%) ✅
- per-arm raw post-first CV: **A 0.2669%, B 0.1955%** (n=10 each) — both at or
  below the 0.3976% instrument solo floor the prior run established.

### Per-arm medians (all 10 samples/arm)

| | arm A (accepted tip, BF16) | arm B (w8-transformer) | Δ |
|---|---|---|---|
| post-first ms/token | 10.536522 | **8.378394** | **−2.158128 (−20.48%)** |
| post-first tok/s | 94.908 | **119.354** | +25.8% |
| TTFT ms | 230.857 | 301.296 | **+70.440 (+30.51%)** |
| e2e ms | 1569.628 | **1365.959** | **−203.670 (−12.98%)** |
| e2e tok/s | 81.548 | **93.707** | +14.9% |

**Peak memory.** This session's gate measures the candidate at **1577.73 MB**,
identical to the archived figure. The accepted arm's peak was **not**
re-measured here (the budget authorizes exactly one positive gate, and the
paired A/B co-loads both models so its peak is shared, not per-arm). Carried
from the archived run for context only: 2432.96 MB → 1577.73 MB =
**−855.23 MB (−35.2%)**.

### The prefill cost — stated plainly, not buried

**W8 loses at prefill and this is a real, documented property of the
candidate.** At M=512 the projection is not bandwidth-bound, so the dequant work
is not paid for by the bytes it saves:

- **TTFT: 230.857 → 301.296 ms = +70.440 ms, +30.51%** — reproducing the
  archived +30.6% almost exactly, and exactly what
  `recipes/blockscaled-fp8-scope-by-M` predicts as M grows.
- **Decode phase (127 post-first tokens): 1338.138 → 1064.056 ms = −274.082 ms.**
- **Net request e2e: 1569.628 → 1365.959 ms = −203.670 ms, −12.98%.**

So at this objective's workload **the full request is net faster** — the
−274.082 ms decode phase overturns the +70.440 ms prefill with 203.670 ms to
spare. The crossover is a length question, not a correctness question: the
advantage shrinks as the prompt grows relative to the output, and this workload
(512 prompt / 128 decode) sits comfortably on the winning side.

**Where this belongs.** `regressions:` is **empty and correct**. The candidate is
**default-OFF**; `DEFAULT_MLX_VARIANT` is untouched, so the tip cannot and did
not regress. The prefill cost is a property of an opt-in variant, and it is the
specific thing that **blocks a default-ON flip until it is scoped by M**.

### Host provenance (recorded as provenance ONLY)

| | pre | post |
|---|---|---|
| load avg | 4.00 / 5.38 / 5.40 | 4.22 / 5.23 / 5.34 |
| top CPU | Mail.app 77.1%, claude 43.4% | Mail.app 85.6% |

Full snapshots incl. `vm_stat` in `evidence/provenance-{pre,post}-ab.txt`.

**A measurement-surface observation worth recording.** This run stayed clean
(CV 0.2815%) *despite* Mail.app burning 77–86% CPU throughout. Sustained
CPU-only load therefore does **not** appear to be what destabilized the prior
run. The prior run's contender set included **Codex at 63%** — a GPU-touching
workload. The distinction that matters for this bar looks to be *GPU/unified-
memory* contention rather than CPU load. Offered as a hypothesis consistent with
two observations, not as a proven claim; it would be worth one null-run check
before anyone relies on it to schedule future measurements.

---

## 6. Step 5 JUDGE — ENABLE, default-OFF

Every ENABLE condition in the contract's `win_bar` is met: the restored
candidate gates **above** the anchor with the control convicted, the paired
product A/B reproduces a decode gain of 20.41% with median block B/A 0.795917,
five same-sign negative blocks and CV 0.2815%, and the prefill/TTFT cost is
measured and reported.

**Why this is ENABLE and not WIN.** Two reasons, both pre-committed by the TASK
and both still true after the measurement:

1. This is a **non-bit-exact** path. Flipping the shipping default to it is an
   owner decision that needs a quality story broader than one gate — 127/128 is
   above the anchor, but it is one workload's teacher-forced agreement, not a
   quality campaign.
2. The **M=512 prefill regression must be scoped by M first**. The net request
   is faster here, but a variant that pays +30.5% TTFT should not become the
   default before someone measures where the crossover actually sits.

So the merge lands durable substrate — a gate-passing W8 variant, registered,
opt-in, with the tip default untouched — and leaves the flip as a separate,
better-evidenced decision.

**What would reopen the default-ON question:** a prompt-length sweep locating the
TTFT/decode crossover (the `scope-by-M` shape law says an M-scoped hybrid — W8 on
decode-shape GEMVs, BF16 on prefill-shape — should recover the prefill loss while
keeping the decode win), plus a quality read broader than the single gate.

**Budget honored.** Exactly one primary A/B (0 confirmations — CV passed), one
positive gate, one negative control, and the prefill/TTFT measurement taken from
that same authorized A/B run rather than an extra GPU run. Wall ≈ 5 minutes of
GPU time. No sidecar, no `pip install`, no oracle/gate/harness/fixture edits, and
every GPU command wrapped in `flock /tmp/ane-m1pro-metal.lock`.

## 7. Variant VERDICT docstring

`omoe/mlx_candidate_w8_transformer.py` is restored bit-identically and carries
its original module docstring describing the design and role scope. Its standing
verdict after this task:

> **VERDICT (mlx-w8-confirm, 2026-07-25): ENABLE, default-OFF.** Weight-only
> affine W8 (bits=8, group_size=64) over the seven per-layer projection roles.
> Gate PASS 127/128 = 99.219% (anchor 126/128), B4 63/64, split-prefill 2/2,
> Paris, control convicted 0/128 + 0/64. Paired product A/B median block B/A
> 0.795917 (−20.41%), five negative blocks, CV 0.2815%, realised 99.94% of the
> 2.1594 ms/token roofline byte prediction, zero dispatch cost. Costs TTFT
> +30.51% at M=512; net request e2e still −12.98% at 512/128. Registered as an
> opt-in external variant; `DEFAULT_MLX_VARIANT` untouched.

## 8. Ambiguities recorded

1. **`ANE_MODEL_DIR`.** The dispatch prompt exports
   `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`. That path **does not exist
   on this box** (`/mnt` is absent on macOS) and this TASK targets
   `Qwen/Qwen3-0.6B`. Per the portable-venv policy ("honor TASK.md as the
   environment source of truth") and the contract's own note that the supervisor
   now runs with `HF_HUB_OFFLINE=1` and `ANE_MODEL_DIR` unset, every command here
   ran with **`ANE_MODEL_DIR` unset and `HF_HUB_OFFLINE=1`**. The gate resolved
   the correct snapshot from the HF cache and printed
   `revision=c1899de289a04d12100db370d81485cdf75e47ca`, matching the contract.
2. **Where `RESULT.md` goes.** TASK.md §6 prose says "Commit the two source
   paths, `RESULT.md`, and the raw evidence JSON(s)", but the machine contract's
   `budget_limit` says "leave RESULT.md at the worktree root **UNTRACKED**
   (`/RESULT.md` is gitignored by design) and never force-add it". `.gitignore:9`
   confirms `/RESULT.md`. The hard "never force-add" rule wins: this file is left
   untracked at the worktree root for the supervisor to collect, and the commit
   carries the two source paths plus the raw evidence.

## 9. Evidence

| file | what |
|---|---|
| `evidence/gate-w8-confirm.log` | positive gate — GATE PASS top1=127/128 |
| `evidence/gate-w8-confirm-negative-control.log` | control convicted 0/128 + 0/64 |
| `evidence/product-ab-confirm.json` | raw primary paired A/B (20 formal samples) |
| `evidence/product-ab-confirm.log` | A/B console output + environment manifest |
| `evidence/product-ab-confirm-blocks.txt` | derived block ratios, CV, TTFT/e2e deltas |
| `evidence/provenance-pre-ab.txt` / `-post-ab.txt` | uptime / top CPU / vm_stat |

TASK-DONE mlx-w8-confirm
