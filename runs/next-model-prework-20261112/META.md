# run: next-model-prework-20261112

- branch:      agent/next-model-prework-576e2070e991
- base:        378da272 (origin/main, 2026-11-12 20:04 +0800)
- archived-at: 2026-11-12T12:20:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/next-model-prework-576e2070e991
- host:        Apple M4 (10 cores), 16 GiB unified memory, macOS 27.0.1
- issue:       qhy991/EngineTailor#324 (round 47)
- device:      NONE. No model load, no Metal lock, no benchmark, no runtime diff.

## What this run contains

- `RESULT.md` — the round-47 next-model prework: candidate scan, Qwen3.5-4B +
  DLite profile, ceiling audit, reusable qwen-image/Clef mechanisms, and the
  `dlite-prefill-ane` campaign plan.
The CPU cost-model artifacts live in `experiments/next-model-prework-20261112/`:
`cost_model.py` (stdlib only, no model/device; `python3 cost_model.py --json
cost_model.json`) and `cost_model.json` (generated, same numbers as the report).

## What was read (read-only, no device)

Target packages: `targets/qwen35-4b-dlite-m4-bf16-v1/{README.md,CALIBRATION.md,
workload.json,reference/originals.json,reference/oracle.json}`, the pinned
`config.json` for Qwen3.5-4B and the DLite draft, and
`targets/qwen38-27b-m4-16gb-local-bf16-256k/{PREPARATION,OWNER-ESCALATION}.md`.

Archived receipts: `runs/dlite-{profile,verify-split,batch-verify,rollback-apply,
head-quant,compose}`, `runs/clef-{short-context-breakdown,attention-direction,
gdn-inspection,tkeyed-dispatch}-20261112`, `runs/minicpm5-{251-ane-drafter,
275-ane-drafter-probes,wf-probe-7,wf-aney-kbudget}`, `runs/jev-{ane-wavefront,
int8-integration,m4-lane-probe}`, and the qwen-image round-23/25/30 entries in
`EXPERIENCE.md`.

## Checks

```
python3 -m py_compile experiments/next-model-prework-20261112/cost_model.py  # OK
python3 experiments/next-model-prework-20261112/cost_model.py --json ...   # OK
```

No lock was queued or held; no cache was deleted; no sibling lane was touched.
Only `runs/next-model-prework-20261112/{RESULT,META}.md` and
`experiments/next-model-prework-20261112/{cost_model.py,cost_model.json}` are added.

## CI

PR #325's `issue-contract` and `smoke` jobs did not start: GitHub reported the
account payment / spending limit blocked the runners. That red is infrastructure,
not this change; the local checks above pass and the diff is docs + CPU
arithmetic only.
