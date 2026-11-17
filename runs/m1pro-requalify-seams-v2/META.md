---
slug: m1pro-requalify-seams-v2
campaign: qwen3-m1pro-ctx-20261025
kind: reconstructed-archive
reconstructed: true
reconstructed_at: 2026-11-17
reconstructed_by: Open-Cake
primary_evidence: unavailable (M1 Pro host-local receipts were never copied into this repository)
device_runs_this_record: 0
verdict: WIN
gate: PASS
gate_score: 218/218
metric_name: suite_tpot_ms
metric_before: 64.2358
metric_after: 59.5992
metric_direction: lower
ttft: "+2.9 % (v2 bench, 1K/4K/16K, untimed warm-up visit)"
default_on: true
integrated_commit: 37dfe776e011861246ae51110567c07cb9765d10
integrated_at: 2026-10-26T07:25:19+08:00
cherry_pick_origin: 83275551fed188aec7def9fd7d8b0e5944cd796d (absent from this clone)
same_source_archive: runs/m1pro-seams-blocksoff
cell: qwen3-m1pro-ctx
direction_id: m1pro-parity-seams-fastpath
direction_outcome: ADMITTED
---

# META — m1pro-requalify-seams-v2 (reconstructed record)

`m1pro-requalify-seams-v2` is the M1 Pro `mx.fast` seam fast path re-qualified
under the owner's 2026-10-25 v2 bench protocol (one untimed warm-up visit per
timed visit). It was integrated on `main` as `37dfe776`, but the run itself was
never archived here: the audit `runs/round106c-m1pro-stop-audit-20261117`
(§4.4.1 item 2, §5.2) found the WIN only in the integration commit, with no
`RESULT.md` and no `EXPERIENCE.md` row.

This record repairs that gap. **No primary receipts exist in this repository**:
the bench log, gate output, semantic review and the A/A twin receipt stayed on
the M1 Pro host. Every number below is therefore a *recorded outcome* copied
from an in-repo durable source, not a re-measurement, and this file must not be
cited as primary admission evidence.

## Provenance (all in-repo)

| Fact | Source |
|---|---|
| Integration commit, date, cherry-pick origin, diffstat | `git show --stat 37dfe776` (on `main`) |
| Suite TPOT 64.2358 → 59.5992 ms, +7.8 %, gate 218/218, same source | `runs/m1pro-seams-blocksoff/RESULT.md` front matter (archived v1 draw of the same source) |
| v2 bench re-qualification, TPOT +7.8 %, TTFT +2.9 %, gate 218/218 | `tasks/qwen3-m4-ctx.md:18`; `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md` owner amendment 2026-10-25 |
| "seams v2 merged as `37dfe776` with +7.8 % TPOT and a 218/218 gate" | `runs/round106c-m1pro-stop-audit-20261117/RESULT.md` §4.4.1 |
| v2 bench protocol (untimed warm-up visit, schema v2) | `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md` amendment 2026-10-25 13:40 CST |

## What this record does not establish

- It is not a new admission: the owner's v2 bench already admitted it, and the
  integration commit carries that decision.
- It does not restore the per-tier table, the A/A twin receipt or the semantic
  review; those are named in `runs/m1pro-seams-blocksoff/RESULT.md` and
  `runs/m1pro-requalify-seams/RESULT.md` for their own draws only.
- The metric pair above is the `suite_tpot_ms` sum for the same source commit
  under the v1 draw; the v2 bench reports the same +7.8 % and adds TTFT +2.9 %,
  but its absolute pair is not in this repository. `EXPERIENCE.md` is annotated
  accordingly rather than given a fabricated historical `campaign-merge` row.
