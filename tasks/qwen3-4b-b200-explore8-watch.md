# TASK: Watch explore-8 and prepare Claude `/goal` optimization dispatch

You are a **watcher / synthesizer**, not an optimizer that edits kernels.
Work ONLY in this worktree. Do not edit `omoe/` engine code, oracle, or judges.

## 1. Target
- Repo tip on spawn: current `main`.
- Evidence root: `runs/explore-8/` (may be synced from main; also check
  `$HOME/Agents-Native-Engine/runs/explore-8/` if needed for live
  artifacts — prefer copying finished REPORT.md into this worktree's
  `runs/explore-8/`).
- Eight directions:
  1. `nsys-fp8-prefill`
  2. `nsys-decode`
  3. `pdl-gdc`
  4. `cuda-graph-topology`
  5. `multistream-overlap`
  6. `fusion-memory-traffic`
  7. `sm100-gemm-frontier`
  8. `long-context-attention`

## 2. Loop behavior (you own the watch)
1. Poll every ~2–3 minutes until ≥6/8 `REPORT.md` exist **or** wall >90 min.
2. For each ready report, extract: measured bottleneck, Top candidates,
   estimated e2e ceiling (ms), risk, STOP overlap with BACKLOG/EXPERIENCE.
3. When enough evidence exists (≥6 reports, or ≥4 with clear ≥1 ms levers),
   write a synthesis:
   - `runs/explore-8/SYNTHESIS.md` — ranked Top ≤4 dispatchable levers
   - Up to **4** concrete `tasks/qwen3-4b-b200-*.md` specs (A4: WIN bar,
     budget, headroom citation from the reports)
   - Append matching **ELIGIBLE** items to `BACKLOG.md` (B29+)
4. Commit the synthesis + tasks + backlog on this branch.
5. Print exactly:
   `READY-FOR-SPAWN`
   then list the task file paths one per line.
   Then print `TASK-DONE qwen3-4b-b200-explore8-watch`.

## 3. Selection rules (do not invent)
- Prefer levers with measured ceiling ≥0.8 ms on PP@4k/8k or decode ms/step,
  or an explicit SGLang anchor SLA.
- Skip anything already STOP'd with unchanged preconditions.
- Prefer reuse-first (vendor/source fusion, env defaults, graph topology)
  over greenfield megakernels.
- PDL is eligible only if explore-8/pdl-gdc shows a concrete kernel boundary
  and ceiling; do not ship a vague "enable PDL" task.
- Max 4 spawn-ready tasks. Park the rest in SYNTHESIS.md.

## 4. Out of scope
- Do NOT run `orchestrate/spawn.sh` yourself (orchestrator does that).
- Do NOT merge to main.
- Do NOT edit reference oracle / gate / harness semantics.
- Smoke is enough structural check if you only touch docs/tasks/BACKLOG.

## 5. Environment
```bash
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate sglang
export ANE_MODEL_DIR=$DATA/models/Qwen3-4B
export TMPDIR=$HOME/ane-data/tmp
```
GPU optional for this watch task; prefer reading reports over new profiles.
If you must re-check a number, use an idle GPU + flock.

## 6. Finish
Commit, write `RESULT.md` summarizing report readiness and the Top dispatch
list, print `READY-FOR-SPAWN`, then `TASK-DONE qwen3-4b-b200-explore8-watch`.
