"""Rescore the jev-ane-wavefront bench blocks under main's owner-amended contamination rule (#136).

Evidence only: the campaign judge (strict rule from f87fc87) stays authoritative until the owner decides.
Usage: python3 rescore.py BLOCKS_JSONL > rescore.json
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("rs", HERE / "rs_amended.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def pair(block, a, b):
    seq = [(arm, calls) for arm, calls in zip(block["order"], block["calls"]) if arm in (a, b)]
    return {"order": "".join("A" if arm == a else "B" for arm, _ in seq), "calls": [c for _, c in seq]}


blocks = [json.loads(line) for line in open(sys.argv[1])]
per_block = []
for b in blocks:
    before, after = b["host_before"], b["host_after"]
    per_block.append({"swapout_mb": round((after["swapouts"] - before["swapouts"]) * rs.SWAP_PAGE_BYTES / (1 << 20)),
                      "swap_growth_mb": round(after["swap_used"] - before["swap_used"], 1),
                      "strict_void": b["contaminated"], "amended_void": rs.contaminated(before, after),
                      "stable": b["stable"]})
valid = [b for b, p in zip(blocks, per_block) if not p["amended_void"]]
weights = {cid: 1 for cid in blocks[0]["calls"][0]}
verdicts = {name: rs.timing_verdict([pair(b, "baseline", name) for b in valid], weights, calibration=name == "twin")
            for name in ("candidate", "twin")} if len(valid) >= 2 else {}
print(json.dumps({"rule": "rank_stats a2bd8d50 (owner amendment 2026-10-30, PR #136)",
                  "blocks_total": len(blocks), "valid_amended": len(valid), "required": 12,
                  "all_stable": all(p["stable"] for p in per_block), "per_block": per_block,
                  "verdicts": verdicts}, indent=1))
