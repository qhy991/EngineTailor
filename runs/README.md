# Run archive and knowledge promotion

`runs/` is the durable experiment archive. It preserves enough context to audit
an accepted or rejected attempt, but it is not the primary place to discover
general engineering knowledge. Start with [INDEX.md](INDEX.md), then follow the
links to an individual run.

The policy below is forward-looking. Existing archives are historical evidence:
do not move, rename, compact, or delete them merely to make old runs conform.

## Three evidence layers

| Layer | Lives in Git | Purpose |
|---|---|---|
| Durable run summary | `TASK.md`, `.task-contract.json`, `RESULT.md`, `META.md`, commits and compact diffs | Reconstruct the question, target, decision, correctness result, and before/after metric. |
| Supporting raw evidence | A run's `evidence/` directory and small logs/tables needed to audit the result | Explain how the summary was obtained. It is supporting material, not the discovery interface. |
| Large external objects | Profiler databases, traces, core dumps, model weights, compiled build trees, and repeated binary exports | Keep outside normal Git history. Record a manifest in the run with the object URI or content-addressed key, SHA-256, byte size, producer/tool version, and the command that created it. |

A run remains useful even when its large object is unavailable: `RESULT.md`
must contain the decision and the decisive measurements, rather than pointing
at a trace as the only explanation.

## Promotion rules

Use one durable home for each kind of knowledge:

1. Keep the exact experiment and its provenance in `runs/<slug>/`.
2. Promote a mechanism that predicts when a result repeats to `recipes/`.
   Revalidation on another target extends the existing recipe's `transfer:`
   field instead of creating a duplicate recipe.
3. Record the project timeline and concise win/loss outcome in
   `EXPERIENCE.md`.
4. Put an actionable, measured remaining gap in `BACKLOG.md`; campaign state
   belongs in `CAMPAIGNS.md`.
5. Leave incidental exploration in `scratch/`. If it becomes reusable, move
   the implementation to the appropriate maintained package or `scripts/`.

Raw evidence is not promoted merely because it is large, and an outcome is not
a recipe unless it carries a transferable mechanism.

## Rules for new runs

- Use exactly one directory per run slug; do not add loose result files at the
  top of `runs/`.
- Write a compact `RESULT.md` for wins and rejects alike. Prefer front matter
  with `slug`, `verdict`, and `summary` so the archive remains searchable.
- Keep the smallest evidence slice that supports the conclusion. Do not copy
  the same trace, wheel, source checkout, or model artifact into several runs.
- Evidence has one retention classification, enforced by
  `orchestrate/archive_intake.py`: compact reports are durable; process ids and
  bytecode are discarded; compiler caches, binary products, tensors/weights,
  and raw profiler databases are external-only. External-only objects require
  the manifest below and never enter a new Git archive.
- Put large evidence outside normal Git history and retain a small manifest as
  described above. Never replace decisive numbers in `RESULT.md` with only an
  external link.
- `orchestrate/archive.sh` fails closed before copying when evidence exceeds
  128 MiB in aggregate or one file exceeds 50 MiB. Put that object in external
  content-addressed storage and keep its URI, SHA-256, byte size, producer/tool
  version, and reproduction command in the run. The limits can be lowered for
  a campaign; raising them requires an explicit repository-owner storage review.
- Do not edit an old result to reflect a newer interpretation. Create a new run
  and connect the two through a recipe, `EXPERIENCE.md`, or the new result.

## Index

[INDEX.md](INDEX.md) is generated from tracked
`runs/*/{RESULT.md,META.md}` files. It is a navigation aid, not an acceptance
ledger and not a substitute for the source reports.

Regenerate it after adding or updating an archived run:

```bash
python scripts/build_run_index.py
```

A campaign archive commit does this for you: the supervisor's provenance
commit carries the regenerated index alongside `runs/<slug>` and
`EXPERIENCE.md`. The command above is for a run you archive by hand.

Check that the committed index is current without rewriting it:

```bash
python scripts/build_run_index.py --check
```
