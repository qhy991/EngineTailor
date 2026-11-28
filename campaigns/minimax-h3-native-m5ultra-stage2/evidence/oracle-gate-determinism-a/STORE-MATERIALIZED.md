# Oracle reference store v1: materialized by the manager (2026-11-28T08:15Z)

- Source: the worker's staged copy at `/Users/infini-studio/Research/enginetailor-oracle-gate-determinism-a/runs/oracle-gate-determinism-a/oracle-store/v1/`.
  The worker confinement denies writes outside the worktree (worker RESULT §8.1).
- Destination: `~/Research/minimax-h3-oracle/v1/`, made read-only with `chmod -R a-w`.
- Verified file by file against `oracle-manifest.json` (sha256 `b75b27d16c398b0fb1e3fbcc3ac4b7966ca3169d1c304eca3f3130bce88d6db9`,
  copy in this directory). The check covered all 461 files, 1,457,442,317 bytes, with 0 size or sha256 mismatches and
  no extra files.
- Contents:
  - `s2-conflict/` and `m4-water-107/`: oracle run 1 (frames, MP4, PCM, 80 per-step dumps);
  - `stock/<cell>/`: stock dumps. The stock runs reproduce the frozen capture byte for byte.
- The p362 entry is pending the owner freeze.
