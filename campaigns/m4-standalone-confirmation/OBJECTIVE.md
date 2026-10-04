# Standalone M4 sustained-performance confirmation

This is a new prospective confirmation study. The prior packaging experiment
remains STOP and cannot be promoted: one independent pair exceeded its fixed
3% individual-ratio limit. All old draws, failed receipts and archives remain
immutable. No result from the previous experiment counts as a fresh sample.

## Evidence and question

Read campaigns/m4-standalone-delivery/REPLAN.md. The old numerical gate was
220/222, all16 complete outputs matched, and source closure was28 files with
a175011-byte conservative bound. Old worker/independent ratio medians were
0.9847196238/0.9985728344; the independent maximum was1.0367108581. A separate
preregistered same-engine A/A study passed (median0.9963812949,max1.0052855568).
It did not reproduce the spike; it does NOT establish that the old failure was
noise. Sustained performance regression remains an open question.

The user's deployment goal uses synchronized median decode performance. This
study estimates sustained paired performance with larger fixed sample sets.
Its aggregate confidence requirement is different from the old per-pair maximum
requirement. It makes no maximum-pair or tail-latency guarantee and cannot
retroactively change the old verdict. Raw individual ratios remain mandatory.

## Fixed scope

Target:qwen3-06b-m4-bf16-p512-o128. Qwen/Qwen3-0.6B at
c1899de289a04d12100db370d81485cdf75e47ca, Apple M4 GPU16GiB macOS arm64,
BF16 B1/P512/O128/ctx2048 non-thinking greedy;127 synchronized timed decode
calls, two warmups and five repeated samples per benchmark arm. No download,
dependency change, kernel search, new precision or workload is authorized.

Seed is13bb09c4d175954c275c0a768844453d2fc9f11c. Immutable A worktree is
/Users/haiyan-mini/.codex/worktrees/m4-noise-calibration/EngineTailor
at that exact seed. It must remain clean and fixed. Candidate applies only
the exact archived candidate.patch (hash in original-binding.json), touching
engine.py,kernels.py and tests/test_m4_engine.py. Trusted reference, support,
gates, benchmark, collector, measurement helpers and task criteria cannot change.

## Prospective acceptance

- Deployment closure<=32 files and<=300000 total Git blob bytes, including
  generated files. Audit with scripts.audit_m4_closure; final publication must
  recount actual bytes. No historical registry/CUDA/rejected runtime imports.
- Gate and corrupt control PASS; every complete answer/token/stop must equal
  the frozen public original. Original model factual errors are not new engine
  regressions. Read all pairs and record agent review.
- TWO independent fresh sets, EACH exactly20 paired blocks in alternatingAB/BA
  order. Each arm uses the unchanged protected bench_m4 protocol. In EACH set,
  median(B/A)<=1.01 AND the one-sided95% Student-t upper confidence bound for
  mean log(B/A), exponentiated, is<=1.02 (df19). Report geometric mean,
  interval, median, every individual ratio and every raw timing sample.
  The interval assumes independent approximately normal block log-ratios;
  report that assumption, and do not claim a worst-case latency bound.
- No redraw, optional stopping, outlier deletion, pooled reinterpretation,
  extra candidate or within-study threshold change. Both sets must pass.
  The larger sample and interval address uncertainty; they do not predeclare
  the rejected source correct or guarantee it will be admitted.

Only then label packaging ENABLE with strategic_merge=true. No inference
speedup WIN is claimed. Any failed required criterion is STOP with all evidence.

## Two tasks and ownership

Maximum2 tasks,1 worker,4 hours campaign,90 minutes per worker. The persistent
manager is sole dispatcher. First task is the fixed source extraction, second
is read-only exact-tip qualification after verified acceptance. Final task
re-runs gate/control/complete semantic evidence and one fixed benchmark. It
must prove all selected runtime and protected measurement blobs identical to
the accepted candidate; only then may it reuse the two archived paired sets.
It does not repeat the statistical experiment or claim a fresh speedup. If any
selected blob differs, STOP; no implicit evidence transfer is permitted.

Worker must complete gate, control and semantic collection serially under the
declared Metal lock BEFORE starting its paired set. Semantic evidence MUST be
at runs/<slug>/semantic with a completed receipt; if a pre-execution lock check
fails, preserve that failed directory under a distinct name and use a fresh
canonical semantic directory. Do not leave the verifier pointing at a failed
receipt. All reference hashes and review bindings remain immutable.

Use python -m scripts.audit_m4_closure (not direct file invocation). Run
scripts/check_m4_packaging_confidence.py directly: it owns the device lock.
Worker owns one20-pair set. Parent chat owns the SINGLE independent20-pair set
at campaigns/m4-standalone-confirmation/independent-pairs/report.json. Manager
must not duplicate it. Parent starts after worker quality/semantic checks
finish. Worker waits for the independent report before final verdict/TASK-DONE.

Freeze source before any candidate measurement; no tracked changes after.
Use Codex gpt-6.1-sol xhigh with observable Goal state. On rejected first task,
archive STOP and close this bounded scope; do not consume the final task on a
different implementation. No third task. Parent owns final promote/publish/
qualify/push and cleanup after independent evidence review.
