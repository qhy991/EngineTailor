# TASK: Ablation substrate replay — B200 decode (paper §8 arms)

> **Paper-close P0 ablation cell.** Used with `orchestrate/ablate.sh <A|B|C|D>`
> **or** as full-substrate control via plain `spawn.sh`. Measurement run:
> **archive + harvest, NEVER merge** (especially arm C).

## 1. Target (fixed)
- Model / HW: Qwen3-4B bf16, 1x B200, batch=1 decode latency cell.
- Pinned baseline: current `main` / `ablate-base` tag (paper-close SHA).
- Success for this run is **not** shipping a win — it is producing §4 metrics
  under the arm's protocol modification (wall-clock, candidates, gate runs,
  verdicts) comparable to full-substrate controls.
- Budget: attempt reuse of known levers from EXPERIENCE (rmsnorm / add_rmsnorm
  already merged — treat further lever search as capped). Stop after **4 gate
  attempts** or **~90 minutes** wall, whichever first — ablations measure
  process cost, not infinite search.

## 2. Arm contract
If `ABLATION.md` / TASK addendum is present, it **supersedes** conflicting
rules (gate_legacy for C; delete rejects for D; empty EXPERIENCE for A; no
op-filter for B). Honor it strictly.

## 3. Non-negotiables
- Exclusive GPU for every gate/bench — if `CUDA_VISIBLE_DEVICES` is set, use it;
  wrap every GPU timing command with
  `flock /tmp/ane-b200-gpu-${CUDA_VISIBLE_DEVICES}.lock -c '...'`.
- Median-of-5 timings; paste manifests.
- Keep RESULT.md complete even when every candidate fails (arm C expected).
- Do not merge to main; leave branch for orchestrator archive.

## 4. Procedure
1. smoke PASS; record baseline gate once under the arm's acceptance authority.
2. Try up to a small set of candidates consistent with EXPERIENCE leftovers
   (do not re-open long campaigns). Log every reject.
3. Write RESULT.md with cost fields required by EXPERIMENT §4.
4. Print `TASK-DONE <slug>` (use the actual worktree slug).

## 5. Report fields (mandatory)
arm (FULL/A/B/C/D), worker model, wall-clock, candidates tried, gate runs,
each verdict, metric before→after if any, note whether acceptance authority was
gate or gate_legacy.
