---
slug: multi-sa-leg1-baseline
title: Multi-SA leg 1 — qwen35-dlite 当前 baseline + timeline 归因（未完成）
verdict: DROPPED
summary: baseline/bench/gate/timeline 只跑到一半就因两次 SILENT 观察者 kill 停摆；2 个未合并 commit（w4g32 draft body + resource guard 文档）随归档保留。
date: 2026-11-17
issue: 463
originating_issue: 209
base: 3e5bf676
archive_only: true
---

# Multi-SA leg 1 — qwen35-dlite current baseline + timeline attribution (issue #209)

Ticket branch `agent/qwen-dlite-baseline-c7bd1c5fd2cf` at the current tip
`0d18928` (main + promoted dlite campaign tip). All model processes under both
Metal locks (`/tmp/enginetailor-metal.lock`,
`~/.cache/enginetailor/metal-measure.lock`), one at a time, serial with the
qwen-image line. Weights: pinned local snapshots (small-file identity verified
against `contract.py`; full-hash verification is part of `gate_final`).

## 1. Current baseline (registered bench, trace-off)

candidate = `0d18928` vs baseline = `a00935b` (the pre-optimization original
engine; the package did not exist before this commit, so it is the earliest
legal baseline arm).

- bench report: `bench/bench.json`, per-visit logs in `bench/visits/`
- TBD

## 2. Registered gate (26 cases)

- log: `gate/gate_run1.log`
- TBD

## 3. Timeline-method phase attribution (software axis, structure only)

env-gated sync-bounded spans in `timeline/timeline_profile.py`; traced outputs
required token-identical to untraced production on every case (asserted).
Cells: `code-en-test` (short), `qwen35_4b-documents-2048`,
`qwen35_4b-agent-8192` (long).

- per-case summaries + traces: `timeline/timeline_summary.json`, `timeline/trace-*.json`
- TBD

## 4. Direction choice + A/B

TBD

## 5. Lock-hold incident record (2026-11-07, lead kill)

- 12:02:42–12:23:47 CST: the A/B bench (`agent/qwen-dlite-baseline-c7bd1c5fd2cf`,
  candidate `e72e0b7` vs baseline `0d18928`) held both Metal locks across 2.75
  blocks (block 3, 4th visit `003-03-baseline`). The bench driver sits at ~0% CPU
  by design while a child visit runs (subprocess wait). A monitor read the
  driver's 0% CPU as a hang and SIGTERM'd pid 62606 (+ lock_run 62604) at
  12:23:47 — the visit had started at 12:22, ~1.7 min into a ~2 min visit; every
  earlier visit in the run completed on schedule (003-00 at 12:18, 003-01 at
  12:20, 003-02 at 12:22). The run was healthy; the kill voided the measurement
  window after 2/6 blocks.
- The underlying observability gap is real: the bench emits nothing between
  visit boundaries, so an external watcher cannot distinguish a healthy idle
  driver from a stuck one, and a genuinely stuck visit could hold the locks for
  up to the 3600 s visit timeout. Fix (this ticket): `bench_watch.py` wrapper —
  heartbeat every 60 s (elapsed, block count, current visit, evidence-file age)
  and stall kill at 480 s of un-advancing evidence (healthy visits finish in
  ~3.5 min including load; evidence included). The registered `bench.py` itself
  is untouched (Protected). All re-runs use the wrapper.
- **Second kill, same root cause** (13:23:29 CST): the wrapped rerun
  (`bench_watch.py` pid 69756 + lock_run 66631) was SIGTERM'd mid block 5
  (visit `005-02-baseline`, ~1.5 min in) as "0.0% CPU for 32 min" — again the
  *supervisor* pids' CPU, while the run had completed 4 blocks with
  block-cycling heartbeats. Lead instruction (2026-11-07): pause DLite bench
  reruns until fixed; per-visit hard timeout; 30 s heartbeat with visit
  id/pid/phase; per-visit or whole-bench-with-visit-timeout lock granularity;
  one-visit canary before resuming. Implemented in `bench_watch.py` v2
  (480 s hard visit wall timeout + kill, 30 s heartbeat with the visit child's
  pid/%CPU/RSS and CPU-time delta, `--wall-limit` for the canary) and
  `stage7_canary.sh`. Full baseline rerun resumes only after the canary passes
  and always behind the Qwen-Image line on the locks.

## Environment record

- host: Mac mini Apple M4 16 GB, macOS, MLX 0.32.3 / mlx-lm 0.32.0 (clef-m4-env)
- venv: `/Users/haiyan-mini/Agent4Kernel/clef-m4-env`
- disk at start: 45 GB free (>15 GB floor); swap 2.9 GB used of 4 GB at start
- both locks confirmed free before stage 1; thermal level 0

## Archive note (2026-11-17, #463)

This worktree was archived and removed in the round-97 cleanup. The experiment
never reached a result: the registered bench/gate/timeline sections above are
still `TBD`, and §5 records the two supervisor kills that stopped the runs.

### The two unmerged commits (preserved as patches)

| commit | content | in main? |
|---|---|---|
| `e72e0b7f` | `dlite-draft-body-quant`: weight-only 4-bit group-32 quantized matmuls for the 5-layer draft block (39 lines in `enginetailor/models/qwen35_dlite/engine.py`), env `ENGINETAILOR_DLITE_DRAFT_BODY_QUANT`, default `w4g32` | **no** |
| `0facd2ad` | 15-line "Resource guard (owner rule 2026-11-07, issue #209)" section in `targets/qwen35-4b-dlite-m4-bf16-v1/README.md` | **no** |

Neither commit has a PR or a verification record. The engine change is a
candidate only (draft-only quantization; the target verifies every token, so
the numeric gate is untouched), but without the registered bench/gate numbers
it must not be adopted. A later adoption needs its own task, verification and
semantic gate.

### What was archived

- `runs/multi-sa-leg1-baseline/evidence/baseline/` — bench, gate, probes,
  timeline receipts and scripts (420 KiB).
- `evidence/ab/` — the ignored `runs/multi-sa-leg1-ab/` evidence tree (1.7 MiB,
  307 files total including the baseline).
- `evidence/patches/` — the two `git format-patch` files and a
  merge-base-bounded `branch-from-merge-base.diff`.
- `SHA256SUMS` for all evidence files.

The worktree branch `agent/qwen-dlite-baseline-c7bd1c5fd2cf` is kept; deleting
the worktree does not delete refs.
