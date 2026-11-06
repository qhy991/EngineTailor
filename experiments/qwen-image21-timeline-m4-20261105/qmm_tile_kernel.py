"""Compatibility shim for the promoted MLX affine-qmm runtime backend.

Round 6 kept the BM64 retile next to the recorder as an archive-only harness
candidate.  Round 7 moved the implementation to
``enginetailor.backends.mlx_affine_qmm`` so the same code is the maintained
runtime path used by ``measure.py`` (default-on, ``QWENIMG_QMM_BM64=0``
rollback).  This module remains importable so the round-6 reproduction
commands and older receipts keep resolving, but it no longer owns a separate
kernel implementation.
"""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from enginetailor.backends.mlx_affine_qmm import (  # noqa: E402,F401
    DEFAULT_TILES,
    ENV_VAR,
    ROOT_HEADERS,
    SOURCE,
    STOCK_TILES,
    enabled_from_env,
    install,
    install_from_env,
    mode_for_tiles,
    parse_mode,
    retiled_matmul,
    stats,
    uninstall,
)

__all__ = [
    "DEFAULT_TILES",
    "ENV_VAR",
    "ROOT_HEADERS",
    "SOURCE",
    "STOCK_TILES",
    "enabled_from_env",
    "install",
    "install_from_env",
    "mode_for_tiles",
    "parse_mode",
    "retiled_matmul",
    "stats",
    "uninstall",
]
