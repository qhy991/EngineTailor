# Publication verification

Verified on 2026-10-14 before branch publication:

- Worker preflight: PASS; all seven SKILL.md entry hashes match the original manifest.
- Judge protocol unit tests: 6/6 PASS.
- Both vendored knowledge query launchers return the expected matching records.
- All 489 copied source/evidence files match their SHA-256 entries in SNAPSHOT.json.
- Remaining symlinks resolve within the published experiment directory.
- All captured JSON/JSONL parses successfully.
- Common GitHub/OpenAI token and private-key pattern scan: no matches.
- CPU weight reconstruction from the pinned original checkpoint reproduces the
  exact historical selected-weight SHA-256. The reconstructed binary is not staged.

No additional GPU run was launched for publication. Numerical evidence remains
the original M4 receipts. This snapshot is not a final campaign result.
