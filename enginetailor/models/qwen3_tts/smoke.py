"""CPU-only import/protocol rehearsal; never certifies TTS or Metal quality."""
from __future__ import annotations

import importlib
import sys


def main():
    before = set(sys.modules)
    for name in ("loader", "reference", "candidate", "contract", "collect", "gate", "bench", "profile", "run"):
        importlib.import_module(f"enginetailor.models.qwen3_tts.{name}")
    heavy = {"torch", "qwen_tts", "transformers", "numpy"} & (set(sys.modules) - before)
    if heavy:
        raise RuntimeError(f"heavy imports are not lazy: {sorted(heavy)}")
    from .contract import geomean, read_suite
    suite = read_suite()
    if len(suite["cases"]) != 8 or abs(geomean([1, 4]) - 2) > 1e-12:
        raise RuntimeError("protocol rehearsal failed")
    print("SMOKE PASS: CPU-only lazy imports and pinned fixture; no Metal/quality qualification")


if __name__ == "__main__":
    main()
