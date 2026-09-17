# ANE Agent Skills

Project skill library for **Claude Code** and **Codex** workers optimizing omoe.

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
| **authored** (`omoe-*`, `nsys-omoe`) | `skills/<name>/` | `.claude/skills/` and `.agents/skills/` |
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
| [`omoe-profiling`](omoe-profiling/SKILL.md) | Choosing profile → profile_ops → nsys → ncu for an omoe tip path |
| [`nsys-omoe`](nsys-omoe/SKILL.md) | Capturing / reading Nsight Systems on B=1 or batched omoe |
| [`omoe-acceptance`](omoe-acceptance/SKILL.md) | Reading the gate: margin before building, change class, and whether a FAIL means a broken candidate or a miscalibrated bar |
| [`omoe-launch-graph`](omoe-launch-graph/SKILL.md) | Launch-bound / host-sync / CUDA-graph capture: coverage over kernels, legal capture, the gap between replays, reachability before fusing |
| `ncu-report-skill` *(vendored)* | Nsight Compute on B200 / sm_100: collection, metric names, diagnosis playbook |
| `cuda-ptx-sass-optimization` *(vendored)* | PTX/SASS audit, register pressure, instruction mix, variant portfolios |
| `h800-cuda-operator-optimization` *(vendored)* | sm_90 Hopper: WGMMA/TMA, compute-bound playbook, operator recipes |

Add new skills under `skills/`, run sync, keep SKILL.md frontmatter `name` + `description`.
