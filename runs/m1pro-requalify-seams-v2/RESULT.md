---
slug: m1pro-requalify-seams-v2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: suite_tpot_ms
metric_before: 64.2358
metric_after: 59.5992
metric_direction: lower
metric_level: L2
cell: qwen3-m1pro-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
direction_id: m1pro-parity-seams-fastpath
direction_outcome: ADMITTED
reconstructed: true
primary_evidence: unavailable (M1 Pro host-local receipts were never copied into this repository)
summary: Reconstructed archive of the M1 Pro seams v2 WIN integrated at 37dfe776 — suite TPOT 64.2358 -> 59.5992 ms (+7.8 %), TTFT +2.9 %, gate 218/218 under the 2026-10-25 untimed-warm-up bench; no primary receipts in this repository.
---

# RESULT — m1pro-requalify-seams-v2 (reconstructed archive, no new measurement)

- kind: **record repair / archive_only** (`device_runs_this_record: 0`)
- Repairs `runs/round106c-m1pro-stop-audit-20261117` §4.4.1 item 2 / §5.2.
- **This is not a new result and not primary evidence.** The original draw ran on
  the M1 Pro host on 2026-10-25; its bench log, gate output, semantic review and
  A/A twin receipt were never copied into this repository.

## 0. What was admitted (recorded outcome)

The M1 Pro `mx.fast` seam fast path — `mx.fast.rms_norm` / `mx.fast.rope` seams
with the compiled explicit-state decoder-block install off (`ENGINETAILOR_FUSION_BLOCKS=0`)
— was re-qualified under the owner's 2026-10-25 13:40 CST amendment, which adds
one untimed warm-up visit at the smallest tier to every timed visit
(`enginetailor.mlx_bench_context.v2`; v1 and v2 numbers are not pooled).

| Item | Recorded value | In-repo source |
|---|---|---|
| suite TPOT | 64.2358 → 59.5992 ms, **+7.8 %** | `runs/m1pro-seams-blocksoff/RESULT.md` front matter (same source, v1 draw) |
| TTFT | **+2.9 %** across 1K/4K/16K | `tasks/qwen3-m4-ctx.md:18`; `targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md` |
| Numerical gate | **218/218** | `runs/m1pro-seams-blocksoff/RESULT.md`; `targets/.../OBJECTIVE.md` |
| Integration | `37dfe776` on `main`, 2026-10-26T07:25:19+08:00 | `git show -s 37dfe776` |
| Cherry-pick origin | `83275551` (absent from this clone) | `git show -s --format=%B 37dfe776` |

The owner amendment that produced the re-qualification exists because the v1
draw of the same source was rejected on a *stochastic* 1K TTFT slow mode
(+10.1 % median, `p_slower=0.0098`, 11/20 candidate visits at 664–676 ms under
the three-tier schedule), which `runs/m1pro-seams-blocksoff/RESULT.md` and
`runs/m1pro-ttft-slowmode/RESULT.md` attribute to host/schedule state, not to
the candidate. The v2 protocol makes the first visit untimed so that state is
not charged to the arm.

## 1. What this repair does and does not change

**Does:** it gives the slug an archived `RESULT.md`/`META.md`, so a later audit
does not have to chase a bare integration commit and cannot mistake the WIN for
a missing result.

**Does not:** it does not re-run anything, does not restore the per-tier table or
the A/A twin receipt, and does not add an `EXPERIENCE.md` `campaign-merge` row.
Fabricating that row would rewrite a 2026-10-25 supervisor event with a
2026-11-17 timestamp; the annotation in `EXPERIENCE.md` and this record carry the
reconstruction instead.

## 2. Reproduction and provenance

```
git -C . show -s --format='%H %ci %s' 37dfe776
git -C . show --stat 37dfe776
sed -n '1,30p' runs/m1pro-seams-blocksoff/RESULT.md
grep -n 'v2 bench' tasks/qwen3-m4-ctx.md targets/qwen3-06b-m1pro-bf16-ctx/OBJECTIVE.md
```

The reconstruction is mechanical: every number above is quoted from the cited
tracked file. There is no measurement, no Metal lock and no model load in this
record.
