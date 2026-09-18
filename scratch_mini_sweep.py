"""Compatibility wrapper for the old scratch sweep entrypoint.

Use `python -m omoe.models.qwen3.bench_matrix` for new work. This file remains so older
notes that mention `scratch_mini_sweep.py` land on the omoe-native harness
instead of the retired mini_engine imports.
"""

from __future__ import annotations

from omoe.models.qwen3.bench_matrix import main


if __name__ == "__main__":
    raise SystemExit(main())
