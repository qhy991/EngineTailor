"""Compatibility wrapper for the old scratch sweep entrypoint.

Use `python -m omoe.models.qwen3.bench_matrix` for new work. This file remains so older
notes that mention `scratch/scratch_mini_sweep.py` land on the omoe-native harness
instead of the retired mini_engine imports.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Preserve direct script execution after moving out of the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omoe.models.qwen3.bench_matrix import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
