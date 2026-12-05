# SPDX-License-Identifier: Apache-2.0
"""Contract-compliant gate module alias for ``enginetailor.models.qwen4.native_gate``.

``orchestrate.task_contract`` requires gate modules to match ``gate(?:_[A-Za-z0-9_]+)?``.
This module delegates directly to ``native_gate.main`` with zero behavior change.
"""

from __future__ import annotations

from enginetailor.models.qwen4.native_gate import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
