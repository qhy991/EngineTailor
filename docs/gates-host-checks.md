# Gates that need a host

Round 100 (#475) converted the three census-unrunnable gates so a clean
checkout and CI can run them. The repository-content parts now run everywhere;
the parts that reassess locally archived evidence run only on a host that has
the evidence, and only when an operator points a variable at it. A skip is
always a named, documented skip, never a silent one, and a present root must
hold the exact frozen evidence or the suite fails.

| Gate | Runs everywhere | Host part and its opt-in variable |
|---|---|---|
| `tests/test_minicpm_wavefront.py` | All 17 tests | Optional re-check against the raw archived bytes: set `ENGINETAILOR_MINICPM_K32_RECEIPT_DIR` to a directory containing `acceptance-run2.json` (the round-35 M4 acceptance record) |
| `tests/test_clef_reassessment_runtime.py` | 8 fixture tests | 2 real-evidence suites: set `ENGINETAILOR_CLEF_REASSESSMENT_ROOT` to a data root holding the `clef-flash9b-m4-ane-20261018` campaign archive (the suites also set `ENGINETAILOR_CLEF_DATA_ROOT` to the same root) |
| `tests/test_target_clef.py` | All 21 tests | The bundle fixture is generated synthetically by `tests/fixtures/clef.py` (542 cases, 2386 questions, 8 timing cases) instead of reading `DATA_ROOT`; no host variable is needed |

## Producing hosts

- The M4 campaign archive (`clef-flash9b-m4-ane-20261018`, including
  `reassessment-v3/build_manifest.py`, `request-budgets/old-round.jsonl` and
  the `original/` closure) was produced on the owner's M4 host. It is a
  campaign record and stays there under `docs/ARCHIVE.md`; it has never been
  part of a public checkout.
- The round-35 MiniCPM acceptance record
  (`runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json`) was produced
  on the same M4 host and stays there as run evidence. The gate reads the
  frozen census from the tracked fixture
  `targets/minicpm5-2b-m4-bf16-agent-v1/reference/ane-k32-activation-census.json`.
- The public target tests in `tests/test_target_clef.py` no longer depend on
  the m1pro campaign data root. They generate a deterministic synthetic
  validation pack with `tests/fixtures/clef.py` (542 cases, 2386 questions,
  8 timing cases) that satisfies the adapter's inventory contract.

## `protocol_contract.py` data roots

`enginetailor/models/clef_flash/protocol_contract.py` carries per-chip
`DATA_ROOT` defaults that are absolute paths of the owner's machines (for
example `/Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/data`). Those
defaults were left unchanged in round 100: they select the frozen campaign
evidence at real gate runtime, `ENGINETAILOR_CLEF_DATA_ROOT` overrides them,
and the repository gates above no longer read them. The live-gate census in
`experiments/clef-gate-census-20261115/gate_census.py` reports the gates as
blocked when the root is absent instead of trusting a remembered state.

The campaign deadline is per protocol (`PROTOCOLS[key]["DEADLINE"]`): the M1
Pro keeps its historical timestamp and the M4 carries the owner-set
`2026-12-21T00:00:00+00:00` 30-day deadline. A protocol with `None` reports the
missing decision instead of counting down an unrelated protocol's date. The HMZ
adapter still overrides it from its trusted configuration. If the deadline
expires with the gate still red, the correct result is an overdue blocked
report with every remaining item listed, not a silent renewal.

## Operator checks

`python scripts/stage_clef_data_root.py --root <root> [--archive <old-checkout>]
[--apply]` copies only bytes whose SHA-256 equals the selected protocol's
pinned value: the repository's 16 target files, the m1pro `tokenization.json`,
and the timing/performance-amendment copies the gate reads from the campaign
directory. It never overwrites a different file and prints the ten M4 bindings
that still require the device freeze or an owner-reviewed re-bind. The tool is
zero-device and does not import MLX.

`python scripts/check_reassessment_evidence.py [root]` verifies that a
candidate root holds the m4 campaign evidence under the pinned
`BINDINGS` hashes and the reassessment builder, and prints what is missing.
The same root satisfies the `ENGINETAILOR_CLEF_REASSESSMENT_ROOT` suites.
