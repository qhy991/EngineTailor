"""Shared receipt and host-page helpers for the Clef 68.5% A/B driver.

This module is stdlib-only so the driver can run a dry-run from any Python;
the arm child imports it from the measured checkout only after the checkout
is on ``sys.path``.

The two guards are deliberately separate, as in the lane's earlier driver:

  timing guard   host swapouts flat across the measured request windows;
                 a run that moves was measuring the compressor, not the arm.
  whole-run      load and first-touch growth, reported but not used to void
                 an arm: on a 16 GiB host every fresh process necessarily
                 swaps in its ~7 GiB working set once.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

PS = 16384


def pages():
    """Current host page counters, or raise when ``vm_stat`` is unreadable."""
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True,
                          check=True).stdout

    def num(field):
        match = re.search(rf"{field}:\s+([\d,]+)", text)
        if not match:
            raise RuntimeError(f"vm_stat has no {field!r}")
        return int(match.group(1).replace(",", ""))

    gib = lambda key: round(num(key) * PS / 2 ** 30, 3)
    return {"free_gib": gib("Pages free"),
            "speculative_gib": gib("Pages speculative"),
            "stored_compressed_gib": gib("Pages stored in compressor"),
            "wired_gib": gib("Pages wired down"),
            "swapouts": num("Swapouts"),
            "reclaimable_gib": round(gib("Pages free") + gib("Pages speculative"), 3)}


def write_json(path, value):
    """Write one receipt, refusing to overwrite evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {path}")
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
