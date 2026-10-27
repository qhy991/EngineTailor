# Qwen-TTS Predictor MLP: M4 experiment snapshot

Final evidence is now archived in [`final/worker/OWNER-CLOSURE.md`](final/worker/OWNER-CLOSURE.md)
and [`final/worker/RESULT.md`](final/worker/RESULT.md). The owner stopped the
repeating Ralph host after confirming the identical-source operator gain twice.
The original launch snapshot below is preserved unchanged; final receipts and
source hashes are appended under `final/`. This is not whole-model qualification.

This branch archives the independent operator experiment requested on 2026-10-14.
It is a snapshot of an active run, **not a completed optimization or qualified
Qwen-TTS engine**. See `SNAPSHOT.json` for capture times, source commits, copied
file hashes and export adjustments. Original running directories were not edited.

## Contents

| Directory | Contents |
| --- | --- |
| `worker/` | TASK/AGENTS, ABI and budget contract, candidate, client, tests and evidence |
| `judge/` | Original owner-held evaluator/service, controls, weight provenance, clock, ledger and submission snapshots |
| `worker/.agents/skills/` | Seven materialized skills, including vendored Metal/engine knowledge repositories |
| `dependencies/` | Exact checkpoint/upstream manifests, Python requirements and environment |
| `launcher-source/` | Exact hmz adapter source used to start the experiment |
| `launch-evidence/` | Native Ralph preparation/launch/status receipts at capture time |

Design reference: [KDA task design guide at the fixed commit](https://github.com/qhy991/KDA-Internal/blob/e99a6ce1f0ea69101bb03904b00d39ade988e708/docs/kda-task-design-guide.md).
Scope: real Predictor layer-0 weights, BF16, M=1/2, synthetic dynamic activations.
The owner baseline passed 12 cases; cached-output negative control failed as
intended. A/A measurements are not speedup evidence. Read later submission
receipts individually; queued or running records are not successful results.

## Skills and CPU checks

The seven skill directories are actual files, not links to the owner's home.
The two knowledge skills include their tracked source snapshots and local query
launchers. Remaining discovery links are relative and resolve inside this package.
Original SKILL.md hashes remain unchanged. Supporting launchers were adapted only
in this publication copy; the live experiment and trusted evaluator are unchanged.

```sh
python3 worker/tests/preflight.py
(cd judge && python3 -m unittest -v test_service.py)
python3 worker/.agents/skills/metal-kernelwiki/scripts/wiki.py query 'MLX compile' --limit 3
python3 worker/.agents/skills/engine-optimization-recipes/scripts/wiki.py query 'projection weight fusion' --limit 3
```

## Reproduction boundaries

Model weights, virtual environments, credentials, CLI conversations, caches and
live process/mailbox files are excluded. The model revision and original 3.8 GB
checkpoint SHA are pinned in `dependencies/checkpoint-manifest.json`.
`reconstruct_weights.py CHECKPOINT OUTPUT` recreates the judge's 18 MiB selected
weight file on CPU and verifies its exact historical digest; it downloads nothing.

Owner launch paths, clocks and process IDs in historical files deliberately retain
their original values as evidence. **Do not run the archived start scripts to
restart the old campaign.** A new run needs a new workspace, owner service paths,
environment preparation, controls and a newly authorized budget. The historical
clock/manifest must never be reset or relabeled. `launcher-source/` records the
adapter implementation; it is not a separately installed hmz environment.

No end-to-end speech/audio correctness, full-model speedup, source integration or
hardware-qualified target delivery is claimed by this archival branch.
