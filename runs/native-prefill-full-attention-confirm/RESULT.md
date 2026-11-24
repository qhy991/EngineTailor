---
slug: native-prefill-full-attention-confirm
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: suite_request_latency_s
metric_before: 703.78
metric_after: 673.93
metric_direction: lower
sla_target:
metric_level: L2
cell:
gate_module: enginetailor.models.inkling2.gate_native_judge
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr:
recipe_outcomes: resolve-the-call-site-before-the-kernel-whitelist=HELD;chunked-prefill-bf16-tiling-breaks-bit-exactness=HELD;minicpm-prefill-last-position-head=NOT_APPLICABLE;attention-effective-tflops-prices-the-kernel-route=HELD;sdpa-layout-dispatch=DID_NOT_HOLD;prefill-bucket-graph-capture=NOT_APPLICABLE;shape-scoped-fast-path-ships-stock-fallback=HELD;qmm-bm64-doubles-weight-tile-reuse=NOT_APPLICABLE
direction_id: native-prefill-full-attention
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: exact fused NAX full-attention prefill (814984e6) ADMITTED at full tier, judge trial 13: suite 673.93 s vs oMLX MTP-off 703.78 s (+4.24% gain), semantic PASS, 0 garbled
direction_evidence: RESULT.md,runs/native-prefill-full-attention-confirm/judge-row.json
direction_reopen_trigger: 
judge_trial: 13
candidate_commit: 814984e66c9b3895c7a5169f33284e6705141340
summary: one full native judge trial on 814984e6: ledger trial 13 status=measured verdict=ADMITTED, suite 673.93 s (+4.24% vs oMLX MTP-off 703.78 s), garbled=0, semantic=PASS
---

# RESULT native-prefill-full-attention-confirm — ENABLE

Confirmation task: no source written, no model loaded by the worker, nothing committed. HEAD = candidate = `814984e66c9b3895c7a5169f33284e6705141340` (ff-merge of `task/native-prefill-full-attention-b`, dispatch base `e9f833ec`). Exactly one judge request was made: `native-prefill-full-attention-confirm-1`, full tier.

## Verdict (mechanical, TASK §2)

- Judge ledger trial **13** (`native-prefill-full-attention-confirm-1`): status **measured**, verdict **ADMITTED** — suite -4.24%; semantic PASS (gate=ABORTED control=ABORTED, recorded).
- Suite request latency **673.93 s** vs oMLX MTP-off baseline **703.78 s** → **+4.24%** gain (WIN needs ≤ 668.59 s, ENABLE ≤ 682.67 s). Judge suite_change field: -0.04241048753445875.
- Registered gate (`gate_native_judge`) on HEAD: **GATE PASS** (output below).
- → **ENABLE** (default_on=true, win_bar_met=false, strategic_merge=true).
- Integration value: an exact, judge-admitted e100k prefill speedup that every later decode candidate composes on.

## Per cell (judge medians of 3; change vs oMLX MTP-off baseline)

| cell | TTFT s | ΔTTFT | TPOT ms | ΔTPOT | request latency s | Δlatency | prefill tok/s | garbled |
|---|---|---|---|---|---|---|---|---|
| e100k/o1024 | 31.52 | -34.0% | 24.55 | -3.2% | 56.64 | -23.2% | 3249 | 0 |
| e100k/o8192 | 31.50 | -34.1% | 24.74 | -2.9% | 234.43 | -8.6% | 3251 | 0 |
| e10k/o1024 | 2.68 | -14.3% | 20.59 | +2.7% | 23.75 | +0.4% | 3817 | 0 |
| e10k/o8192 | 2.70 | -14.0% | 20.58 | +2.3% | 171.30 | +2.0% | 3792 | 0 |
| e1k/o1024 | 0.33 | -12.3% | 20.15 | +3.0% | 20.91 | +2.5% | 3073 | 0 |
| e1k/o8192 | 0.36 | -5.7% | 20.33 | +3.3% | 166.91 | +3.3% | 2857 | 0 |

## Per arm (judge row)

| field | value |
|---|---|
| `arm` | native |
| `baseline_sha256` | 582ee9964213f46b856b3d709daeee23904bd21eea9cab85863d762afa7785a0 |
| `baseline_suite_s` | 703.78 |
| `candidate_commit` | 814984e66c9b3895c7a5169f33284e6705141340 |
| `control` | ABORTED |
| `control_line` | MemoryError: machine swap grew 5.31 GB during the trial |
| `control_max_footprint_gb` | 0.08 |
| `control_max_swap_growth_gb` | 5.31 |
| `control_min_free_gb` | 0.1 |
| `e2e_max_footprint_gb` | 45.78 |
| `e2e_max_swap_growth_gb` | 0.0 |
| `e2e_min_free_gb` | 0.59 |
| `engine` | enginetailor-native |
| `evaluators_sha256` | 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673 |
| `evidence` | /Users/infini-studio/Research/inkling2-native-judge-evidence/trials/native-prefill-full-attention-confirm-1 |
| `free_gb_before` | 48.44 |
| `garbled` | 0 |
| `gate` | ABORTED |
| `gate_generate_max_footprint_gb` | 32.75 |
| `gate_generate_max_swap_growth_gb` | 0.0 |
| `gate_generate_min_free_gb` | 16.14 |
| `gate_line` | MemoryError: machine swap grew 3.08 GB during the trial |
| `gate_max_footprint_gb` | 0.08 |
| `gate_max_swap_growth_gb` | 3.08 |
| `gate_min_free_gb` | 0.08 |
| `max_rss_gb` | 45.78 |
| `omlx_servers_before` | 0 |
| `overlay_sha256` | f7dc32ebe1c22471175ca3da47444d2d225b4b1d43245b0a5d6c424fa54c0a1b |
| `reason` | suite -4.24%; semantic PASS (gate=ABORTED control=ABORTED, recorded) |
| `round` | native-prefill-full-attention-confirm-1 |
| `schema` | enginetailor.inkling2-native-trial.v1 |
| `semantic` | PASS |
| `semantic_line` | SEMANTIC PASS: faithful 7/7, no-needle leaks 0, local-only hits on deep probes 0/6 |
| `semantic_max_footprint_gb` | 75.03 |
| `semantic_max_swap_growth_gb` | 0.0 |
| `semantic_min_free_gb` | 1.78 |
| `status` | measured |
| `suite_change` | -0.04241048753445875 |
| `suite_request_latency_s` | 673.9323470829986 |
| `tier` | full |
| `trial` | 13 |
| `utc` | 2026-11-24T03:47:36Z |
| `verdict` | ADMITTED |
| `wall_s` | 2364.9 |

Full row: `runs/native-prefill-full-attention-confirm/judge-row.json`.

## Host check (pre / post)

```
=== PRE-CHECK 2026-11-24T03:47:18.670340Z ===
$ vm_stat
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   103679.
Pages active:                                 661718.
Pages inactive:                              4670481.
Pages speculative:                               676.
Pages throttled:                                   0.
Pages wired down:                             784125.
Pages purgeable:                               17189.
"Translation faults":                      302880765.
Pages copy-on-write:                        38917273.
Pages zero filled:                        2119475276.
Pages reactivated:                           1816240.
Pages purged:                                3885099.
File-backed pages:                           4764077.
Anonymous pages:                              568798.
Pages stored in compressor:                    35241.
Pages occupied by compressor:                  12964.
Decompressions:                              8405461.
Compressions:                               34344621.
Pageins:                                    88081727.
Pageouts:                                       2042.
Swapins:                                      675380.
Swapouts:                                    3081960.
Pages tagged:                                 133828.
Pages tagged resident:                         77786.
Pages tagged compressed:                       56042.
Pages tag-storage:                            196608.
Pages tag-storage holding tags:                 5609.
Pages tag-storage free:                        94602.
Pages tag-storage non-tag pageable:            95924.
Pages tag-storage non-tag wired:                 141.
Bytes of compressed tags:                    8251968.
Tagged compressions:                          147881.
Tagged decompressions:                         69531.

$ sysctl vm.swapusage
vm.swapusage: total = 5120.00M  used = 3594.31M  free = 1525.69M  (encrypted)

$ memory_pressure | tail -1
System-wide memory free percentage: 85%

$ ps -axo pid,rss,command | sort -k2 -nr | head -11
/bin/sh: /bin/ps: Operation not permitted

$ model processes (omlx-server / native_e2e / mlx_lm / inkling2):
/bin/sh: /bin/ps: Operation not permitted

free+inactive+speculative = 78.23 GB (16 KiB pages); need >= 60 GB -> OK
$ top -l 1 -o mem -n 10 -stats pid,mem,command (ps is not permitted in this worker sandbox)
(eval):1: operation not permitted: top
process listing: ps/top return 'Operation not permitted' inside this worker sandbox; the judge itself records omlx_servers_before and free_gb_before in its ledger row

=== POST-CHECK 2026-11-24T04:27:18.633848Z (after judge receipt done 2026-11-24T04:27:01Z) ===
Pages free/inactive/speculative: 117826 / 2850494 / 116
$ sysctl vm.swapusage
vm.swapusage: total = 4096.00M  used = 3330.94M  free = 765.06M  (encrypted)

$ memory_pressure | tail -1
System-wide memory free percentage: 53%

free+inactive+speculative = 48.63 GB (16 KiB pages)
```

## Gate and negative control (registered gate, run by the worker on HEAD)

```
$ PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .   (under lock_run --lock /tmp/enginetailor-metal.lock)
native judge gate: commit 814984e66c9b3895c7a5169f33284e6705141340; ledger rows 13; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
GATE PASS: native judge trial 13 ADMITTED 814984e66c9b3895c7a5169f33284e6705141340 at full tier: suite 673.93 s (-4.24% vs oMLX MTP-off), semantic PASS, 0 garbled (1 admitted full trial(s), none contrary)
exit=0

$ PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree . --negative-control   (under lock_run)
native judge gate: commit 814984e66c9b3895c7a5169f33284e6705141340; ledger rows 13; evaluators 3af20d8740306b8467a03e4eccaf2cb7b30f2d5afd5a7ce5e189583a5ffd5673
control case: unknown commit: convicted
control case: verdicts flipped: convicted
control case: evaluator digest changed: convicted
control case: contradicting trial: convicted
control case: receipt missing: convicted
CONTROL PASS: every perturbed copy of the judge evidence was convicted
exit=0
```

## Retained evidence from the prior task (paired raw samples + exactness receipt)

- `runs/native-prefill-full-attention-confirm/rung1-paired-ab.json` (Rung 1 paired A/B, e100k TTFT +5.95%)
- `runs/native-prefill-full-attention-confirm/rung2-paired-ab.json` (Rung 2 paired A/B, e100k TTFT 44.70 → 31.36 s, +29.81%)
- `runs/native-prefill-full-attention-confirm/exact_check.json` (exactness harness pass at every shape; windowed control fails)
- Source: `campaigns/inkling2-native-m5ultra/evidence/t7-salvage/` (manager reading T7-OUTCOME.md)

## Method notes and deviations

- The judge request was submitted once, in the foreground, **without** `lock_run`: the native judge service takes `/tmp/enginetailor-metal.lock` itself (orchestrate/inkling2_native_judge.py:138), so wrapping the client would deadlock. The worker shell tool caps a call at 600 s, so the client ran with `--wait --timeout 560` and the same receipt file was then polled in the foreground until `done` (no second request; resubmission is a no-op by design).
- `ps`/`top` are blocked (`Operation not permitted`) inside this worker sandbox, so the top-10 RSS list could not be recorded; the free-memory bar used vm_stat (free+inactive+speculative × 16 KiB) and the judge's own `free_gb_before` and `omlx_servers_before` fields. No process was killed.
- The gate reads only the judge ledger (no model load, no accelerator use); it was run under `lock_run --lock /tmp/enginetailor-metal.lock` with a bounded deadline.
- `python -m enginetailor.smoke` (shared venv `/Users/infini-studio/Research/EngineTailor-internal/.venv`, which is **Python 3.9.6 without torch or mlx**) exits 1 at step 2: its import failures are environmental and outside the candidate diff (`No module named 'torch'` in runtime/sequence/serve_openai/substrate/tools.*, `itertools.pairwise` in plugin_sdk, `tomllib` in tools.closure_inventory). Every `enginetailor.models.inkling2*` module imports OK and the five changed inkling2 files SKIP only because mlx is absent from this venv. The candidate diff (e9f833ec..814984e6) touches only enginetailor/models/inkling2/{native.py, vendor/model_impl.py, vendor/kernels.py, vendor/fused_glue.py, vendor/prefill_attention.py}. The judge executed the candidate in its own MLX runtime. This is a venv capability gap for the manager to note, not a candidate regression. Log: `runs/native-prefill-full-attention-confirm/smoke.txt`.
- The judge's own `free_gb_before` was 48.44 GB, a stricter count than the TASK's vm_stat free+inactive+speculative (78.23 GB at 03:47Z). The trial finished `measured` and swap stayed around 3.3 GB (the 4 GiB swap file is about 80% used).
- No profiling, KernelWiki query or new lever: the TASK pre-registers a measurement-only confirmation of an existing commit.

## Skills / recipes used

- `skills/enginetailor-acceptance/SKILL.md` (gate is the sole authority; reading a FAIL vs a miscalibrated bar).
- recipe_outcomes copied verbatim from the prior task `native-prefill-full-attention-b` as TASK §2 requires.

## VERDICT docstrings

- `814984e6` fused NAX full-attention prefill — VERDICT: ENABLE per judge trial 13 (measured/ADMITTED).

TASK-DONE native-prefill-full-attention-confirm
