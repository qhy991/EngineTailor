# Repository layout

| Path | Responsibility |
|---|---|
| `enginetailor/` | Python package, CLI, runtime, models and trusted checks |
| `orchestrate/` | Task contracts and the governed campaign lifecycle |
| `docs/` | Current architecture, contracts and startup instructions |
| `environments/` | Pinned and platform-specific dependency inputs |
| `scripts/` | Installation, measurements and base projection |
| `targets/` | Target configuration, quantization examples and provider source |
| `campaigns/`, `tasks/` | Campaign objectives and bounded task contracts |
| `runs/`, `recipes/` | New evidence and reusable mechanisms |
| `tests/` | CPU contracts and optional target checks |

The root contains project entrypoints, license/citation files, common dependency
configuration, the reviewed base inventories and the campaign ledgers.
Run documented commands from the repository root. See [naming](NAMING.md),
[the architecture](ARCHITECTURE.md) and [the archive policy](ARCHIVE.md).
