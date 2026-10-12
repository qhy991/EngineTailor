# EngineTailor Agent Skills

Project skill library for **Claude Code** and **Codex** workers optimizing enginetailor.

## Layout

```text
skills/<name>/SKILL.md     # source of truth (this tree)
.claude/skills/<name>/     # Claude Code discovery (synced)
.agents/skills/<name>/     # Codex / Agents SDK discovery (synced)
```

**Recipes** (`recipes/`) = what worked / failed (judgment memory).  
**Skills** = how to run tools and which altitude of evidence to gather.

## Sync

```bash
scripts/sync-skills.sh           # write the projections
scripts/sync-skills.sh --check   # report drift, write nothing, exit 1 if any
```

Two sources, because the two kinds of skill arrive differently:

| kind | source of truth | projected to |
|---|---|---|
| **authored** (`enginetailor-*`, `nsys-enginetailor`) | `skills/<name>/` | `.claude/skills/` and `.agents/skills/` |
| **vendored** (`cuda-ptx-sass-optimization`, `h800-cuda-operator-optimization`, `ncu-report-skill`) | `.agents/skills/<name>/` | `.claude/skills/` |

Both discovery trees stay committed: a worker worktree is a `git worktree add`
of a commit, not an rsync, so a tree that is not committed is a tree the worker
never sees — Claude Code reads `.claude/skills`, Codex reads `.agents/skills`.
The duplication is therefore structural. What it must not become is *sourceless*:
the vendored three were once hand-copied into both trees with no canonical side,
so an edit could land in one and silently not the other. `--check` now fails on
that, and on a skill that exists only under `.claude/skills`.

Edit the source, then run the sync — never edit a projection directly.

## Index

| Skill | Use when |
|---|---|
| [`enginetailor-engine-design`](enginetailor-engine-design/SKILL.md) | Designing a target's execution path, ownership and fusion boundaries before a bounded experiment |
| [`enginetailor-hillclimb`](enginetailor-hillclimb/SKILL.md) | Choosing the next experiment, comparing forecasts with evidence, and reserving confirmation time |
| [`enginetailor-profiling`](enginetailor-profiling/SKILL.md) | Choosing profile → profile_ops → nsys → ncu for an enginetailor tip path |
| [`nsys-enginetailor`](nsys-enginetailor/SKILL.md) | Capturing / reading Nsight Systems on B=1 or batched enginetailor |
| [`enginetailor-acceptance`](enginetailor-acceptance/SKILL.md) | Reading the gate: margin before building, change class, and whether a FAIL means a broken candidate or a miscalibrated bar |
| [`enginetailor-launch-graph`](enginetailor-launch-graph/SKILL.md) | Launch-bound / host-sync / CUDA-graph capture: coverage over kernels, legal capture, the gap between replays, reachability before fusing |
| `ncu-report-skill` *(vendored)* | Nsight Compute on B200 / sm_100: collection, metric names, diagnosis playbook |
| `cuda-ptx-sass-optimization` *(vendored)* | PTX/SASS audit, register pressure, instruction mix, variant portfolios |
| `h800-cuda-operator-optimization` *(vendored)* | sm_90 Hopper: WGMMA/TMA, compute-bound playbook, operator recipes |

Add new skills under `skills/`, run sync, keep SKILL.md frontmatter `name` + `description`.
