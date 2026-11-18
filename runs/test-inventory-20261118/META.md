# META — test-inventory-20261118

- Issue: #526
- PR: #530 https://github.com/qhy991/EngineTailor-internal/pull/530
- Ticket: 353be736e904e5685ab78f22301a64a7
- Branch: agent/ci-collection-fix-353be736e904
- Base: 1caa4680 (`origin/main`, 2026-11-18); rebased onto 9faf2f1d
  (`main` after #527, which added `tests/test_dlite_lookup_estimate.py`: 4 TestCase methods)
- Start: 2026-11-18T08:24+08:00
- End: 2026-11-18T09:05+08:00
- Device runs: 0 (no model load, no Metal/CUDA lock; CPU-only)
- Repo changes:
  - `scripts/run-tests.sh` (new)
  - `scripts/test_inventory.py` (new)
  - `runs/test-inventory-20261118/RESULT.md`, `META.md` (new)
  - `runs/INDEX.md` (regenerated)
  - `.github/workflows/smoke.yml` unchanged — decision and staged plan in RESULT §6
- Primary baseline environment (matches the issue's "无 torch/mlx"):
  - macOS 27.0.1 arm64; Python 3.9.6; pytest 8.4.2; pytest-subtests 0.15.0
  - numpy 2.0.2, cryptography 50.0.2, packaging 26.3, safetensors 0.7.0,
    tokenizers 0.22.2, fastapi 0.128.8, uvicorn 0.39.0
  - deliberately absent: torch, mlx
- CI-like environment: Python 3.12.10 + pytest 9.2.0 + torch 2.15.0 + the
  workflow's non-torch pip list (no mlx, no Pillow); used for `--collect-only`
  and the 29-file targeted rerun, not for a full-suite headline.
- Evidence (local, gitignored in this directory):
  - `census.json`, `census.txt`
  - `pytest-nodep39-3.9-interrupted.xml`, `.log` (primary; 95% then external
    Metal lock blocked `orchestrate/lock_run.py:128`; JUnit written on SIGINT)
  - `failures-nodep39.json`
  - `ci-collect.txt` (3760 collected, 2 Pillow errors)
  - `ci-rerun.xml`, `ci-rerun.log` (29 failing files, 14 failed / 575 passed)
  - `pytest-bare-3.9.xml`, `.log` (only pytest; concurrent-run caveat)
- Verification commands and their results: RESULT §5 and §8.
