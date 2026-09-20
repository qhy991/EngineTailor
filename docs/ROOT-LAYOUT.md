# Repository root layout

The root retains project entrypoints (`README.md`, `AGENTS.md`, `CLAUDE.md`),
license/citation files, common dependency/test configuration, the two base
projection manifests and the three active campaign ledgers. Model code remains
under `omoe/`; experiment machinery stays under `orchestrate/`.

| Previous root path | Current location |
|---|---|
| `PHILOSOPHY.md` | [docs/PHILOSOPHY.md](PHILOSOPHY.md) |
| `ARCHITECTURE.md` | [docs/ARCHITECTURE.md](ARCHITECTURE.md) |
| `EXPERIMENT.md` | [docs/EXPERIMENT.md](EXPERIMENT.md) |
| `environment-*.yml` | `environments/environment-*.yml` |
| `requirements-anchors.txt`, `requirements-lock.txt`, `requirements-sota.txt` | `environments/` (same filenames) |
| `measure_sglang.py`, `measure_vllm.py` | `scripts/` (same filenames) |
| `scratch_mini_sweep.py` | `scratch/scratch_mini_sweep.py` |

Run documented commands from the repository root. Conda's nested pip requirements
are relative to the environment YAML directory; shell installation commands use
repository-relative paths. `requirements.txt` remains the common entrypoint.

`BACKLOG.md`, `CAMPAIGNS.md` and `EXPERIENCE.md` remain in the root because
campaign retrieval, merge and archive code treat them as active shared records.
The base manifests remain next to the repository they describe.

Executed task/campaign contracts, run archives and dated ledgers retain their
historical paths. Use the table above to locate a moved file when reading those
records. Historical source references are not rewritten to imply a different
experiment environment. Live instructions and executable callers use the new
locations. Old root scripts are not retained as duplicate wrappers.
