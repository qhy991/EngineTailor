#!/usr/bin/env python3
"""Offline prompt-lookup drafting estimate for the Qwen3.5-4B+DLite suite (issue #523).

Replays every frozen greedy answer in `reference/originals.json` against its prompt in
`workload.json`. Each round proposes the K tokens that followed the most recent earlier
occurrence of the context's last n tokens (n from NMAX down to NMIN), accepts the longest
prefix equal to the frozen answer, then adds the target's own next token. No model, no
device. The verify cost model is the measured line from
`runs/dlite-decode-tree-pricing-20261113` (verify(rows) = B0 + M * rows, rows 4..8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "targets/qwen35-4b-dlite-m4-bf16-v1"
M_MS_PER_ROW = 1.6391
VERIFY8_MS = 103.294
B0_MS = VERIFY8_MS - 8 * M_MS_PER_ROW
DLITE_ROUND_MS = 120.124
DLITE_TOKENS_PER_ROUND = 3.4638


def propose(ctx: list[int], k: int, nmin: int, nmax: int) -> list[int]:
    for n in range(min(nmax, len(ctx) - 1), nmin - 1, -1):
        key = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):
            if ctx[i:i + n] == key:
                return ctx[i + n:i + n + k]
    return []


def replay(prompt: list[int], answer: list[int], k: int, nmin: int, nmax: int) -> dict:
    ctx, pos, rounds, rows, emitted = list(prompt), 0, 0, 0, 0
    while pos < len(answer):
        prop = propose(ctx, k, nmin, nmax)
        acc = 0
        while acc < len(prop) and pos + acc < len(answer) and prop[acc] == answer[pos + acc]:
            acc += 1
        step = min(acc + 1, len(answer) - pos)
        ctx += answer[pos:pos + step]
        pos += step
        emitted += step
        rounds += 1
        rows += 1 + len(prop)
    return {"tokens": emitted, "rounds": rounds, "rows": rows}


def verify_ms(rounds: int, rows: int) -> float:
    return B0_MS * rounds + M_MS_PER_ROW * rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", type=Path, default=TARGET)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--nmin", type=int, default=1)
    ap.add_argument("--nmax", type=int, default=4)
    args = ap.parse_args()

    wl_path, or_path = args.target / "workload.json", args.target / "reference/originals.json"
    cases = {c["id"]: c for c in json.loads(wl_path.read_text())["cases"]}
    answers = {c["id"]: c["token_ids"] for c in json.loads(or_path.read_text())["cases"]}

    rows = []
    for cid, case in cases.items():
        r = replay(case["prompt_token_ids"], answers[cid], args.k, args.nmin, args.nmax)
        rows.append({
            "id": cid, "weight": case["weight"], "category": case["category"], **r,
            "tokens_per_round": r["tokens"] / r["rounds"],
            "ms_per_token": verify_ms(r["rounds"], r["rows"]) / r["tokens"],
        })
    tw = sum(r["weight"] for r in rows)
    print(json.dumps({
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wl_path, or_path)},
        "params": {"k": args.k, "nmin": args.nmin, "nmax": args.nmax,
                   "b0_ms": B0_MS, "m_ms_per_row": M_MS_PER_ROW},
        "weighted_tokens_per_round": sum(r["weight"] * r["tokens_per_round"] for r in rows) / tw,
        "weighted_ms_per_token": sum(r["weight"] * r["ms_per_token"] for r in rows) / tw,
        "mean_tokens_per_round_all26": sum(r["tokens_per_round"] for r in rows) / len(rows),
        "dlite_measured": {"tokens_per_round": DLITE_TOKENS_PER_ROUND,
                           "ms_per_token": DLITE_ROUND_MS / DLITE_TOKENS_PER_ROUND},
        "cases": sorted(rows, key=lambda r: -r["tokens_per_round"]),
    }, indent=1))


if __name__ == "__main__":
    main()
