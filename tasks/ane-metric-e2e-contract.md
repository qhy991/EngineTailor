# TASK: Land e2e metric ladder (L0–L3) + accuracy policy (no bar drop)

**Slug:** `ane-metric-e2e-contract`  
**Cell:** infrastructure (all Qwen3-4B/B200 cells consume this)  
**Base:** `main` (after orchestrator ENABLE is on the tree — if
`orchestrate/campaign/` is missing on HEAD, cherry-pick / rebase onto
`task/ane-campaign-orchestrator` first, or merge that branch before coding).

---

## Goal

Make “how we evaluate performance and accuracy” **executable**, not tribal:

1. Implement `scripts/tip_board.sh` (or `python -m omoe.tip_board`) that runs
   **L1 / L2 / L3** per `docs/METRIC-CONTRACT.md`.
2. Wire TASK/RESULT expectations so workers must record primary + guardrails.
3. **Accuracy:** document and optionally code a **tip-relative fp8 check**;
   **do NOT** lower `AGREE_THRESHOLD` below 98%.

Read first: `docs/METRIC-CONTRACT.md`, `docs/TIP-SCOREBOARD-qwen3-4b-b200.md`,
`docs/OPTIMIZATION-FLOOR-checklist.md`, `skills/omoe-profiling/SKILL.md`.

---

## Non-negotiables

- Never edit oracle `forward` / gate judges’ **acceptance semantics** to make
  failing fusions pass (no secret 95% bar).
- Reuse `omoe.bench_pp_tg`, `scratch/bench_batched_prefill.py`,
  `measure_sglang.py` — wrap, don’t fork competing benches.
- `python -m omoe.smoke` PASS after edits; if you touch gate **helpers only**,
  full `python -m omoe.gate` must still PASS on tip defaults.
- Keep variants / flags with VERDICT docstrings.

---

## Deliverables

### A. Runner

```bash
scripts/tip_board.sh --level L1 --cell 2 --dtype fp8
scripts/tip_board.sh --level L2 --cell 2 --dtype fp8   # primary + guardrails
scripts/tip_board.sh --level L3                        # full tip matrix
```

- Writes JSON (+ short markdown table) under `runs/tip-board/<ts>/`.
- L1 cell map from METRIC-CONTRACT §2.
- Optional `--vs-sglang` for L3 / SLA claims (same-day).
- Document exact commands in `scripts/tip_board.md` or README section.

### B. Templates

- Update `tasks/TEMPLATE.md` (or add snippet) with required METRIC block:
  cell, L1 command, L2 guardrails, repeats.
- Ensure `orchestrate/campaign/templates/RESULT.schema.md` (if present) lists
  `metric_level`, `cell`, `gate_stage1`.

### C. Accuracy policy (code optional, docs mandatory)

In `docs/METRIC-CONTRACT.md` (already drafted — refine if needed) + EXPERIENCE
one-liner:

- Keep global top-1 ≥98%.
- For fp8 default-ON candidates: recommend tip-relative agreement
  (same prompts, candidate stage-1 count ≥ tip’s) **in addition to** ≥98%.
- If implementing: a **diagnostic** script or gate flag that prints tip vs
  candidate stage-1 side-by-side — must not silently replace the 98% authority
  with a looser bar.
- Record why B32/B34-class fusions stay ENABLE/OFF under razor (cite recipe).

### D. Skill touch

- Add 10 lines to `skills/omoe-profiling/SKILL.md` pointing at
  `scripts/tip_board.sh` + METRIC-CONTRACT.
- `scripts/sync-skills.sh` after edit.

---

## WIN / STOP

| Verdict | Criteria |
|---|---|
| **ENABLE** (expected) | Runner works for L1 cell2 + L1 cell3 on this box; docs consistent; gate still 98%; no tip default numeric change required |
| **WIN** | Only if you also clear a measured tip-board refresh that updates TIP-SCOREBOARD with same-session numbers |
| **STOP** | If L3 cannot fit budget — ship L1+L2 + stub L3 with clear TODO, still ENABLE |

Budget: ≤4h wall, 1 GPU. Prefer ENABLE vertical slice over perfect L3.

---

## Finish

Commit on `task/ane-metric-e2e-contract`, `RESULT.md` with front-matter,
`TASK-DONE ane-metric-e2e-contract`.
