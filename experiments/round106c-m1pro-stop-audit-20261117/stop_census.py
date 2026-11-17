#!/usr/bin/env python3
"""Census the M1 Pro STOP ledger for issue #499 (round 106-C), zero device.

Read-only and stdlib only. It does three things:

1. Counts the campaign-merge verdict rows in EXPERIENCE.md whose text names an
   M1 Pro lane (`m1pro` / `m1p-`), and dedupes them by task slug.
2. Prints the front matter of each unique STOP run archive, with the raw
   before -> after metric and a sign-only direction. The report owns the
   judgement (candidate vs read-only, why it stopped); this script only keeps
   the numbers reproducible.
3. Flags archive mismatches: a ledger row whose metric disagrees with the
   archived RESULT, or a STOP run whose RESULT says something other than STOP.

Usage: python3 experiments/round106c-m1pro-stop-audit-20261117/stop_census.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCE = ROOT / "EXPERIENCE.md"
RUNS = ROOT / "runs"

# The 21 unique STOP task records in the M1 Pro ledger (2 duplicate kv rows
# collapse into one). Lane names follow the campaign merge lines.
STOPS = [
    ("qwen3-m1pro-ctx", "qwen3-0.6b"),
    ("m1pro-residual-gap-16k", "qwen3-0.6b"),
    ("m1pro-requalify-seams", "qwen3-0.6b"),
    ("m1pro-seams-only", "qwen3-0.6b"),
    ("m1pro-seams-blocksoff", "qwen3-0.6b"),
    ("m1pro-ttft-slowmode", "qwen3-0.6b"),
    ("m1pro-starting-source-measure", "qwen3-0.6b"),
    ("m1pro-hostsync-cleanup", "qwen3-0.6b"),
    ("m1pro-decode-bw-profile", "qwen3-0.6b"),
    ("m1pro-decode-bw-profile-r2", "qwen3-0.6b"),
    ("m1pro-decode-bw-capture", "qwen3-0.6b"),
    ("m1pro-custom-metal-gemv", "qwen3-0.6b"),
    ("m1pro-decode-sdpa-16k", "qwen3-0.6b"),
    ("m1pro-hostsync-carry", "qwen3-0.6b"),
    ("m1pro-kv-fp8-or-int8", "qwen3-0.6b"),
    ("m1pro-exact-speculation", "qwen3-0.6b"),
    ("m1pro-decode-dispatch-count", "qwen3-0.6b"),
    ("m1pro-prefill-cpu-gpu-split", "qwen3-0.6b"),
    ("m1p-minicpm-calibration", "minicpm5-2b"),
    ("m1p-minicpm-ane-prefill", "minicpm5-2b"),
    ("m1p-minicpm-compose", "minicpm5-2b"),
]

# before -> after rows that are not a candidate-vs-base comparison. The
# report explains each one; this map keeps the script from implying otherwise.
SEMANTICS = {
    "m1pro-residual-gap-16k": "stock MLX -> fusion (read-only attribution)",
    "m1pro-ttft-slowmode": "1K-only median -> scheduled slow visit (read-only)",
    "m1pro-starting-source-measure": "A/A visit pair of the unchanged source",
    "m1pro-decode-bw-profile-r2": "prior measurement -> A/A baseline (same source)",
    "m1pro-decode-bw-capture": "same source, capture attempt",
    "m1pro-custom-metal-gemv": "same source, microbench only",
    "m1p-minicpm-calibration": "A/A pair of the unchanged source",
    "m1p-minicpm-compose": "descriptive blocks only (0 valid admission blocks)",
    "m1pro-kv-fp8-or-int8": "ledger row not backed by the archived RESULT",
}

LEDGER = re.compile(
    r"^\s*-\s+\S+\s+campaign-merge\s+\*\*(?P<slug>[^*]+)\*\*\s+\[(?P<verdict>[A-Z]+)\]"
    r"(?:\s+gate=\S+)?(?:\s+(?P<metric>[a-z_]+)\s+(?P<before>[0-9.]+)->(?P<after>[0-9.]+))?"
)
M1 = re.compile(r"m1pro|m1p-", re.IGNORECASE)


def front_matter(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---", text, re.S)
    if not match:
        return {}
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if line[:1].isspace() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[key.strip()] = value
    return fields


def ledger_rows() -> list[dict[str, str]]:
    rows = []
    for number, line in enumerate(EXPERIENCE.read_text(encoding="utf-8").splitlines(), 1):
        if "campaign-merge" not in line or not M1.search(line):
            continue
        match = LEDGER.match(line)
        if match:
            row = match.groupdict()
            row["line"] = str(number)
            rows.append(row)
    return rows


def number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def direction(before: str, after: str, noise: float = 0.3) -> str:
    a, b = number(before), number(after)
    if a is None or b is None or a == 0:
        return "-"
    delta = 100.0 * (b - a) / a
    if abs(delta) < noise:
        return f"same ({delta:+.2f}%)"
    return f"faster ({delta:+.2f}%)" if delta < 0 else f"slower ({delta:+.2f}%)"


def main() -> int:
    rows = ledger_rows()
    verdicts: dict[str, int] = {}
    unique: dict[str, str] = {}
    duplicates: list[str] = []
    ledger_metric: dict[str, tuple[str, str, str, str]] = {}
    for row in rows:
        slug, verdict = row["slug"], row["verdict"]
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
        if slug in unique:
            duplicates.append(slug)
        unique[slug] = verdict
        if row.get("metric"):
            ledger_metric[slug] = (row["metric"], row["before"], row["after"], row["line"])

    print("## EXPERIENCE.md ledger rows (M1 Pro lanes)")
    print(f"rows={len(rows)} unique_tasks={len(unique)}")
    print("rows by verdict:", dict(sorted(verdicts.items())))
    print("unique tasks by verdict:",
          {verdict: sum(1 for value in unique.values() if value == verdict)
           for verdict in sorted(set(unique.values()))})
    print("duplicate rows:", sorted(set(duplicates)))
    print()

    print("## The 21 unique STOP records")
    for slug, lane in STOPS:
        fields = front_matter(RUNS / slug / "RESULT.md")
        metric = fields.get("metric_name", "-")
        before = fields.get("metric_before", "")
        after = fields.get("metric_after", "")
        archived = fields.get("verdict", "MISSING")
        note = SEMANTICS.get(slug, "candidate vs dispatch base")
        print(f"{slug}\t{lane}\tarchived={archived}\t{metric} {before}->{after}"
              f"\t{direction(before, after)}\t{note}")
    print()

    print("## Archive / ledger reconciliation")
    mismatch = False
    for slug, _ in STOPS:
        fields = front_matter(RUNS / slug / "RESULT.md")
        archived = fields.get("verdict", "MISSING")
        if archived != "STOP":
            mismatch = True
            print(f"MISMATCH {slug}: ledger STOP but archive verdict={archived}")
        ledger = ledger_metric.get(slug)
        archive_metric = (fields.get("metric_name"), fields.get("metric_before"), fields.get("metric_after"))
        if ledger and ledger[:3] != archive_metric:
            mismatch = True
            print(f"MISMATCH {slug}: ledger {ledger[0]} {ledger[1]}->{ledger[2]} "
                  f"(EXPERIENCE.md:{ledger[3]}) != archive {archive_metric}")
    ledger_stops = {slug for slug, verdict in unique.items() if verdict == "STOP"}
    listed_stops = {slug for slug, _ in STOPS}
    if ledger_stops != listed_stops:
        mismatch = True
        print("MISMATCH: ledger/script STOP sets differ")
        print("  ledger only:", sorted(ledger_stops - listed_stops))
        print("  script only:", sorted(listed_stops - ledger_stops))
    if not mismatch:
        print("OK: every listed STOP has an archived RESULT with verdict STOP")
    print()
    print("Non-STOP rows present but outside the 21:",
          sorted(slug for slug, verdict in unique.items() if verdict != "STOP"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
