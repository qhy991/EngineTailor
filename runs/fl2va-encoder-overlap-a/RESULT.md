---
slug: fl2va-encoder-overlap-a
verdict: ENABLE
gate: FAIL
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_generate_s
metric_before: 257.835
metric_after: 247.855
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.minimax_h3.gate_judge
precision: bf16
fp8_baseline_attr:
recipe_outcomes: text-encoder-layer-prefetch-overlap=HELD;dispatch-removal-pays-only-on-the-critical-path=HELD
direction_id: fl2va-encoder-overlap
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The fl2va video-VAE condition encode consumes only its own condition_pixels and writes condition_video_rows, which nothing reads before the DiT finish step, so moving it to a pthread started where the loop starts today shortens the encoder chain the DiT join waits on; judge ledger trial 14 is ADMITTED at full tier with suite 247.855 s against R's 257.835 s (inc -3.871%), no cell ratio above +0.556%, every run byte-identical.
direction_evidence: RESULT.md,runs/fl2va-encoder-overlap-a/judge/full-1-summary.json,runs/fl2va-encoder-overlap-a/ab-stage-warm/summary.json,runs/fl2va-encoder-overlap-a/judge/full-1-receipt.json
direction_reopen_trigger:
summary: EngineTailor judge ledger trial 14 ADMITTED, suite 336.595 -> 247.855 s on the paired baseline and 257.835 -> 247.855 s against reference R (inc -3.871%), every run byte-identical, peak 20.26 GB
---

# RESULT fl2va-encoder-overlap-a — run the video-VAE condition encode beside the vision + text encoders

Worker `hmz` (actor flash, reviewer opus-high). Contract `.task-contract.json`
(compiled from `campaigns/minimax-h3-native-m5ultra/tasks/fl2va-encoder-overlap-a.md`).
`.gpu-lease` = `0`; this is a Metal target, no CUDA device was inspected or selected.

> **MANAGER: `gate: FAIL` is literal but is not about this candidate.** The registered
> `python -m enginetailor.models.minimax_h3.gate_judge` fails closed on a judge-config hash pin
> before it reads any ledger row, and prints the same line for this candidate, for this branch's
> base commit, and for R (trial 12's ADMITTED candidate). `gate_judge.py` is unchanged by this
> commit and is identical to the lane branch's; the config file the running judge service accepted
> and hashed (`1b87bdc6…`) is not the one the branch pins (`22550557…`). Repairing the pin means
> editing a protected evaluator, which this task may not do. Under a re-derivation with only that
> pin argument overridden, and with the module's own negative control, every substantive check
> passes (§5). The judge's own authority is ledger **trial 14, ADMITTED**.

- **Base** `8b91ba561d472b973d3cad7d3385438da279e9b5` — source digest `b2dc0f1808fa7fab…`,
  binary `5aef8bc1d799ec2f1b4c56315d8ebdb7493788bdcc67b3dfb00b62c0bae58ea5`. **Byte-identical to
  R's `candidate_binary_sha256`**, so every base measurement below measures R.
- **Candidate** `05349f46acd86cf707666044d8530372fa8240f8` on `task/fl2va-encoder-overlap-a` —
  source digest `ccd8a957be7022fe308aac1b8d32e66f75aa87c44f6db8f5c8bf36247da6d3f1`, binary
  `8906ad5827e2ef296c8e50af7d1a56f696e62ba0e16e6cb7997f443cde13f7c8`, build warnings 0. One
  file changed: `enginetailor/models/minimax_h3/vendor/h3c/h3.c` (+121/−47).
- **Reference R** = judge ledger **trial 12** (`int8-residency-prefetch-a-full-1`, candidate
  `d6e9692f`, ADMITTED, suite 257.835 s).

## Headline

| | value |
|---|---|
| judge ledger trial | **14** (`fl2va-encoder-overlap-a-full-1`), verdict **ADMITTED** |
| suite_generate_s (paired baseline → candidate) | 336.595 → **247.855 s** (−26.364%) |
| suite_generate_s (R → candidate) | 257.835 → **247.855 s**, **inc −3.871%** (bar ≤ −0.5%) |
| worst cell ratio vs R | s1-establish **+0.556%** (bar ≤ +1.5%; s1 is t2v and cannot change) |
| correctness | every candidate run byte-identical to the frozen capture, 2/2 per cell, `all_exact` true |
| prepare | `status: prepared`, deterministic (24.09 s then repeat 14.69 s rebuild the same 20 834 058 560 B / 54 artifacts) |
| peak footprint / swap growth | 20.26 GB (ceiling 84) / −0.04 GB (guard 2.0) |
| trial wall | 1261.6 s, measure 1199.6 s |

`inc ≤ −0.5%` ✓, every cell ratio `≤ +1.5%` ✓, own full trial ADMITTED ✓. Marginal gain 3.871% < 5%,
so the verdict is **ENABLE**, not WIN.

## 1. Attribution and the real ceiling

Stage walls read from the **judge's own run records of trial 12** (`--profile` lines, R = my base):

| cell (R, candidate0) | video VAE enc | Qwen vision | Qwen text | chain | H3 DiT load window | denoise | real |
|---|---:|---:|---:|---:|---:|---:|---:|
| s2-conflict 896×512 fl2va | 2.718 | 0.262 | 5.262 | **8.242** | **8.622** | 22.648 | 37.31 |
| s1-establish 896×512 t2v | — | — | 4.341 | 4.341 | 4.530 | 15.943 | 27.38 |
| s1-establish (other pair) | — | — | 6.125 | 6.125 | 7.081 | 17.058 | 30.17 |

The DiT load window tracks the serial encoder chain, not a DiT-side cost: in the t2v cell there is
no VAE/vision work and the window is text + 0.19–0.96 s; in the fl2va cell it is
VAE + vision + text + 0.38 s. R's own numbers put that at 8.6–9.1 s at 896×512 (chain 8.24 s) and
10.7–11.2 s at s4 (chain ≈ 4.9 + 0.3 + 5.3 = 10.5 s) — the same +0.2…0.9 s offset in both shapes.
So the binding constraint is the chain, and the ceiling for this lever is the VAE encode's own
wall: **min(VAE-encode wall, vision + text)** ≈ 2.7–3.1 s per 896×512 fl2va cell and 4.8–5.1 s at
s4 (≈ 15 s, ≈ −5.8% of R's 257.835 s suite). Only ~1.6 s of that wall is GPU
(`root-gpu=1.600` of `wall=2.718` in s2); the rest is the encoder's own weight load and command
encoding, which is what overlaps (KernelWiki `wiki/runtime-measurement.md`: report compile, first
allocation, CPU encoding and sync wait separately from steady-state GPU time).

The source dependency the lever rests on (`h3.c` fl2va path): `h3_video_vae_encode` consumes only
`condition_pixels[image]` and writes `condition_video_rows`; `condition_video_rows` is first read
by the conditioning cache store, the seeded augmentation and `h3_dit_core_finish`. Video references
(`ref2va`) re-read `condition_pixels` block by block inside the same loop, so they keep the serial
order.

## 2. Implementation

`h3_condition_encode` (job struct + `h3_condition_encode_main` + `h3_condition_encode_join`) in
`h3.c`. The loop body is moved verbatim into `h3_condition_encode_main`; the caller starts it with
`pthread_create` exactly where the loop started before, but only when `!ref2va`, and otherwise runs
the **same body inline** (the stock serial order) — one code path, two schedules.

- Joined before `condition_video_rows` is first read, and again from `cleanup`, so the thread can
  never outlive the rows it writes or the pixels it reads.
- `condition_pixels[image]` is freed after the join, not by the vision loop, when overlapped.
- No `h3_progress_emit` from the thread (`h3_progress_emit` mutates shared state and calls the
  caller's callback): the "video VAE encoder" stage is reported once, after the join.
- A VAE-encode failure keeps its exact `h3_video_vae_encode` error text; it is reported after the
  join with the same `h3_set_error(ctx, "%s", …)`.
- The thread passes `progress = NULL` to `h3_video_vae_encode`; the callee guards it
  (`if (ok && progress) progress(...)`).
- `condition_pixels` reads from both threads are `const float *` in both callees; only the rows
  buffer is written, by one thread.
- Errors, cancellation (`progress.cancelled`, read as `const volatile int *`) and the
  `pthread_create`-failure fallback all reach the serial behaviour.

## 3. Ledger trials, every candidate pair

Trial 13 (`fast`, SCREENED — screening only, never admission):

| cell | candidate0 | candidate1 | baseline0 | baseline1 | vs R (cand median) |
|---|---:|---:|---:|---:|---:|
| s1-establish | 27.72 | 30.28 | 40.40 | 42.49 | +0.782% |
| s3-intervene | 34.58 | 36.01 | 49.73 | 50.37 | **−4.595%** |
| s4-water | 77.08 | 77.93 | 93.71 | 95.03 | **−3.816%** |

Trial 14 (`full`, **ADMITTED**, wall 1261.6 s):

| cell | candidate0 | candidate1 | baseline0 | baseline1 | cand median | vs R | change vs paired baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1-establish | 27.55 | 30.32 | 40.52 | 42.76 | 28.935 | +0.556% | −30.512% |
| s2-conflict | 35.02 | 36.01 | 50.09 | 50.79 | 35.515 | −5.205% | −29.590% |
| s3-intervene | 34.68 | 35.73 | 49.71 | 50.35 | 35.205 | −4.838% | −29.632% |
| s4-water | 77.35 | 78.01 | 93.57 | 95.13 | 77.680 | −3.599% | −17.668% |
| s5-realize | 34.94 | 35.69 | 49.42 | 50.40 | 35.315 | −4.412% | −29.243% |
| s6-night | 34.67 | 35.74 | 49.96 | 50.49 | 35.205 | −5.044% | −29.905% |

Every one of the 12 candidate runs and 12 baseline runs is byte-identical to the frozen capture
(`exact_runs 2/2` in every cell, `all_exact true`). `baseline_vs_reference` in trial 14
(−3.80/−2.29/−2.25/−1.38/−2.44/−1.74%) reproduces trial 12's (−4.22/−2.56/−2.37/−1.35/−2.84/−2.12%),
i.e. the machine state matches R's window.

## 4. Per-stage A/B (order A B B A)

`runs/fl2va-encoder-overlap-a/ab-stage` and `ab-stage-warm`, base (A) vs candidate (B), through
`runner.run_cell` so every run carries its frame/PCM digests; all 16 runs exact.

| pass | cell | A samples (s) | B samples (s) | Δ median | A DiT window | B DiT window | A vision enc | B vision enc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cold | s2-conflict | 49.28 / 49.49 | 46.73 / 46.80 | **−2.62** | 13.205 / 13.228 | 10.621 / 10.599 | 1.027 / 1.037 | 3.901 / 3.791 |
| cold | s4-water | 91.93 / 91.98 | 91.25 / 88.29 | −1.69 | 14.482 / 14.562 | 10.942 / 10.874 | 1.176 / 1.132 | 3.943 / 3.958 |
| warm | s2-conflict | 48.61 / 49.56 | 46.93 / 46.87 | **−2.19** | 12.708 / 13.329 | 10.771 / 10.555 | 0.951 / 1.062 | 3.874 / 3.827 |
| warm | s4-water | 91.85 / 92.17 | 89.75 / 88.20 | **−3.03** | 14.335 / 14.737 | 10.857 / 10.712 | 1.164 / 1.150 | 4.008 / 3.964 |

Reading only the **paired deltas** (see the caveat below): the DiT load window shortens by exactly
the amount the serial chain shortens, denoise is unchanged (22.42–22.65 s in every arm), and the
process wall follows the window. The measured deltas agree with the judge's own paired deltas
(Δ s2 = −1.95 s, Δ s4 = −2.90 s in trial 14).

**Caveat, stated because it bounds what this table may be used for.** These 16 runs were taken with
two prepared build trees (2 × 20.8 GB) resident, and in that state the *base* tree runs s2 at
48.6–49.6 s — i.e. at the pinned baseline's 50.3 s, not at R's 37.5 s for the same tree. Absolute
values here are therefore not comparable to the judge's and are not used as such anywhere in this
report; only A-vs-B inside a pass is read. The judge's environment reproduces the ledger's baseline
arm (trial 14: 41.64/50.44/50.03/94.35/49.91/50.23 vs trial 12: 41.46/50.30/49.97/94.37/49.71/50.03),
which is why the trial, not this table, is the authority.

### The mechanism did not deliver its full ceiling

The VAE encode's serial wall in the base is 5.4–7.7 s here (2.7 s in the judge's environment for
the same tree), yet the window only shortens by 2.1–3.6 s, because **the Qwen vision encoder
slows from ~1.0 s to ~3.9 s** when it runs concurrently with the VAE encoder (its own
`encode=`/`wait=` counters barely move: 0.76→0.83 s and 0.08→0.11 s, so the extra ~2.9 s is
setup — weight store open and pipeline/materialisation — not command encoding, and the VAE
encoder's `root-gpu` also rises 1.55→1.66 s). That is exactly the recipe
`dispatch-removal-pays-only-on-the-critical-path`: the saving equals what the removal took off the
longest dependent chain, not the removed work's own cost, and it must be repriced in the current
regime. The chain went 12.4 → 9.8 s, and the window went 13.2 → 10.6 s. The falsifier in TASK.md §1
("the text or vision encoder slows by as much as the overlap saves") did not fire but came close:
the penalty ate ~45% of the ceiling. It is a *setup* cost in the two h3_gpu contexts, not GPU
compute, and that is where the remaining headroom lives — see §7.

## 5. Acceptance gate

`python -m enginetailor.models.minimax_h3.gate_judge` prints

```
GATE FAIL: judge evidence unavailable: ValueError: judge config
/Users/infini-studio/.config/enginetailor/minimax-h3-judge/judge.json changed:
sha256 1b87bdc6… != pinned 22550557…
```

This is **pre-existing and not caused by this candidate**: the module fails closed on a hash pin
before reading any ledger row, `gate_judge.py` is unchanged by this commit (sha256
`a3c1de0daab8f30985ff387a3e08f199bdd20e3700a60a420db6f734d7e86f6e`, identical to the lane branch
`owner/minimax-h3-native-engine`), and the identical line is printed for `--commit
8b91ba561d…` (this branch's base) and for `--commit d6e9692f86…` (R, trial 12's ADMITTED
candidate). The drift is between the branch's pinned config hash and the config the running judge
service uses — the service accepted that same config file and recorded its hash
(`config_sha256 1b87bdc6…`) on trials 13 and 14. Fixing the pin means editing a protected
evaluator, which this task may not do; it is reported for the manager.

Because the gate is red for every commit at this tip, `runs/fl2va-encoder-overlap-a/gate_pin_diagnostic.py`
re-derives the gate's *substance* for this commit with only that one argument overridden, and runs
the module's own negative control. Nothing in the judge, config or ledger is written:

```
pin matches          : False
ledger-recorded evaluator digest for 05349f46…: f282e1dd4513b9ed04a70710db25e333e23a5d8d9b3d0bdc3e30ecd7165c1332
runtime worktree evaluator digest            : f282e1dd4513b9ed04a70710db25e333e23a5d8d9b3d0bdc3e30ecd7165c1332
ADMITTED full-tier rows for this commit: [14]
substantive decision with only the pin relaxed: PASS
control case: unknown commit / verdicts flipped / evaluator digest changed / receipt missing /
              contradicting trial / one run not exact: all convicted
negative control (pin relaxed): PASS
```

So the only failing check is the config hash pin; every substantive check the gate performs
(schema, pinned baseline commit, evaluator digest recomputed from the runtime worktree, every
candidate run exact, exactly the six full cells, per-cell change within `noise.cell`, suite change
re-derived from the per-cell medians and below `−noise.suite`, ledger/receipt agreement, and no
optional stopping) passes.

`python -m enginetailor.smoke` also exits 2 at this tip — pre-existing and unrelated: it dies
inside `_import_all()` before `[2/3]`, on `ModuleNotFoundError: No module named 'torch'` for the
CUDA-lane modules and a module that executes `argparse` at import (the same run in the parent
checkout, which does not carry this change, exits 2 identically). No Python module imports the
vendored C this task changed. The lane smoke that does cover this target passes:
`python -m enginetailor.models.minimax_h3.smoke` →
`SMOKE PASS: minimax_h3 lane cells=… vendored=67 deviations=1 capture=frozen source_digest=ccd8a957be70`.

## 6. Skills, recipes and wiki pages used

- Skills: `skills/enginetailor-profiling/SKILL.md` (§1 altitude ladder),
  `skills/enginetailor-launch-graph/SKILL.md` (§1 coverage beats kernels — used to justify not
  touching kernels and not removing the cross-encoder sync),
  `skills/enginetailor-measurement-design/SKILL.md` (§1 timed unit = production fresh-process cell,
  and A/A calibration: `noise.cell` 1.5% / `noise.suite` 3% from ledger trial 1).
- Recipes: `text-encoder-layer-prefetch-overlap` = **HELD** (a background worker that overlaps an
  independent load/setup stage with compute is bit-exact by construction and the gain is bounded by
  `min(load, compute)` — here the DiT window = the chain + 0.2–0.9 s, and the lever is bounded by
  the VAE encode's wall). `dispatch-removal-pays-only-on-the-critical-path` = **HELD** (the saving
  is what the removal took off the longest dependent chain — measured 2.1–3.6 s against a 5.4–7.7 s
  serial step, because the co-scheduled vision encoder's setup inflated the remaining chain; the
  sibling check also applies: nothing else feeds `condition_video_rows`).
- KernelWiki (`mwiki query 'concurrent command queues two contexts overlap'`, `… 'two Metal command
  queues overlap host encode contention separate h3_gpu contexts'`, `… 'overlap independent
  pipeline stages critical path measurement paired ABBA'`): read `wiki/metal-memory-threadgroups.md`
  (unified memory still has access ordering; sharing pipeline-independent resource instances to
  overlap CPU/GPU work is a candidate; do not delete necessary cross-encoder synchronisation),
  `wiki/fusion.md` (submission-layer cost: reuse pipelines/resources, reduce host waits, but
  "异步返回更快不能算 GPU 工作更快" — an async return is not faster GPU work), and
  `wiki/runtime-measurement.md` (separate compile / first allocation / CPU encode / sync wait from
  steady-state GPU time — the reason the VAE encoder's `root-gpu=1.600` is reported apart from its
  `wall=2.718`). The same queries also returned `wiki/metal-profiling.md`, `wiki/measurement.md`,
  `wiki/mlx-execution.md`, `wiki/llamacpp-deployment.md` and `wiki/llamacpp-metal-tuning.md`, which
  were not needed for this attribution.

### VERDICT docstrings

- `h3_condition_encode` / `h3_condition_encode_main` / `h3_condition_encode_join` (VERDICT: **KEEP**)
  — the fl2va condition encode runs beside the Qwen vision + text encoders. Same body, same
  kernels, same order; byte-identical on all 12 judge runs of trial 14 and all 16 A/B runs.
  Marginal suite gain 3.871% (trial 14 vs R); every cell that can move improves, by −3.599% to
  −5.205%.
- Serial fallback inside the same body (VERDICT: **KEEP**) — `ref2va`, and `pthread_create`
  failure, keep the stock order through the identical loop, so no variant is ever lost.
- No other variant exists; there is no default-OFF switch. The change is default-ON because it is
  exact by construction and its failure mode is a fallback to the stock serial body.

## 7. Verdict and what would reopen a STOP

**ENABLE.** ADMITTED full-tier judge trial 14 on the exact commit; inc −3.871% against the
pre-registered R, every cell ratio within the +1.5% bar, every run byte-identical, prepare
deterministic, peak 20.26 GB, swap growth −0.04 GB, no regression in any cell or in the t2v cell.
Integration value: it removes the video-VAE condition encode from the fl2va critical chain with no
numeric risk, and it leaves `condition_video_rows`'s single-writer property intact for whatever
consumer comes next. Not a WIN: the marginal gain is below the 5% bar, and the registered gate is
red for a pre-existing config-pin drift (§5), not for a numeric reason.

This is a STOP only for the "overlap it and collect the whole VAE-encode wall" form of the lever.
What would reopen it:

1. **A setup-cost, not a compute-cost, finding.** ~45% of the ceiling is lost to the concurrent
   Qwen vision encoder's setup growing 1.0 → 3.9 s (its `encode=`/`wait=`/`root-gpu=` counters
   barely move), i.e. two `h3_gpu_create` paths materialising the same shader library and pipeline
   state at once. Evidence that would reopen: a paired A/B in which the vision encoder's setup is
   pre-warmed (library/pipelines built before either encoder starts, or a third thread that
   materialises them during the DiT load window) and the 896×512 fl2va cells then lose ≥ 4 s
   instead of 2.1–2.6 s.
2. **A wider window.** The lever is bounded by min(VAE-encode wall, vision + text). If the text
   encoder stage is itself shortened or overlapped (R's `text_encoder` is 5.3–5.5 s and is the
   longest chain member), the same thread absorbs the whole VAE encode and the ceiling rises
   again.
3. **Trial 14's s4 delta being the outlier.** Δ s4 is −2.90 s here and −1.69 s in the cold A/B
   pass. A second full trial showing s4 within noise of R (ratio > −0.5%) would falsify the
   s4 part of the claim only; s2/s3/s5/s6 are −4.4…−5.2%.
4. **The pinned-judge-config drift being repaired** would let `gate_judge` be run as registered;
   nothing else about this candidate changes.

## 8. Reproduce

```bash
export ENGINETAILOR_MODEL_DIR=/Users/infini-studio/ApxInf-Model
source /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/activate
python -m enginetailor.models.minimax_h3.smoke                       # SMOKE PASS
python -m enginetailor.models.minimax_h3.build --out runs/fl2va-encoder-overlap-a/build-cand
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/minimax_h3_judge.py \
  request --id fl2va-encoder-overlap-a-full-1 --candidate \
  05349f46acd86cf707666044d8530372fa8240f8 --tier full --wait   # ledger trial 14, ADMITTED
```

Evidence: `runs/fl2va-encoder-overlap-a/judge/full-1-receipt.json`,
`…/judge/full-1-summary.json`, `…/judge/fast-1-receipt.json`, `…/judge/ledger-trials.csv`,
`…/ab-stage-warm/summary.json`, `…/ab-stage/summary.json`, `…/prepare/`, `…/build-base`,
`…/build-cand`, `…/gate_pin_diagnostic.py`, `…/ab_stage.py`. Worker-owned source change: the single
commit `05349f46` on `task/fl2va-encoder-overlap-a`; `RESULT.md` and everything under `runs/**`
are untracked.

TASK-DONE fl2va-encoder-overlap-a
