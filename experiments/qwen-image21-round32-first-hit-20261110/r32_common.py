#!/usr/bin/env python3
"""Shared receipt helpers for round-32 analysis/timeline.

The engine's ane_block counters are process-global aggregates. In the
resident form one process serves the whole 4-request sequence, so request
N's logged counters are the sum of requests 1..N. Per-request values are
differences along the receipt's request_order. (Round 30 ran one request
per process, where the aggregate equaled the request's value.)
"""
import json
from pathlib import Path

ANE_KEYS = ("wait", "convert", "predict", "calls", "copies")


def load_receipt(root, arm):
    return json.loads((Path(root) / arm / "receipt.json").read_text())


def ane_per_request(receipt):
    """Map request name -> per-request ane_block delta dict (floats)."""
    out = {}
    prev = {k: 0.0 for k in ANE_KEYS}
    for name in receipt["request_order"]:
        cur = receipt["requests"][name].get("ane_block")
        if cur is None:
            continue
        out[name] = {k: cur[k] - prev[k] for k in ANE_KEYS}
        prev = {k: cur[k] for k in ANE_KEYS}
    return out
