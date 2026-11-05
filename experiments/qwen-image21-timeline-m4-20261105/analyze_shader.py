#!/usr/bin/env python3
"""Rank Shader Timeline kernels from an exported ``metal-shader-profiler-intervals`` table.

Shader Timeline only reports samples captured in the bound recording window, so
results are labeled as a *sample-window share*, never a whole-image share. The
percent columns are ``% GPU Work`` per sample; the share recomputed here is
``sum(sample duration) / sum(all sample durations)`` over the exported rows.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

INSTANCE_SUFFIX = re.compile(r"^(.*) \(\d+\)$")


def base_name(name: str) -> str:
    match = INSTANCE_SUFFIX.match(name)
    return match.group(1) if match else name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tree = ET.parse(args.xml)
    root = tree.getroot()
    idmap: dict[str, str] = {}
    rows = 0
    malformed = 0
    samples: list[dict] = []

    def value(elem: ET.Element) -> str:
        ref = elem.get("ref")
        if ref is not None:
            return idmap.get(ref, "")
        pid_elem = elem.find("pid")
        text = ((pid_elem.text or "").strip() if pid_elem is not None
                else (elem.text or "").strip())
        cell_id = elem.get("id")
        if cell_id is not None:
            idmap[cell_id] = text
        return text

    for _, elem in ET.iterparse(args.xml, events=("end",)):
        if elem.tag != "row":
            continue
        rows += 1
        cells = list(elem)
        if len(cells) < 9:
            malformed += 1
            elem.clear()
            continue
        values = [value(cell) for cell in cells]
        try:
            start = int(values[0])
            duration = int(values[1])
        except ValueError:
            malformed += 1
            elem.clear()
            continue
        if duration <= 0:
            malformed += 1
            elem.clear()
            continue
        samples.append({
            "start": start,
            "duration": duration,
            "shader": values[2],
            "label": values[3],
            "pipeline": values[4],
            "shader_type": values[6],
            "percent_of_kick": values[7],
            "total_kick_percent": values[8],
            "depth": values[14] if len(values) > 14 else "",
        })
        elem.clear()

    if not samples:
        raise SystemExit("no shader samples parsed")

    total_ns = sum(row["duration"] for row in samples)
    by_full: dict[str, dict] = {}
    by_base: dict[str, dict] = defaultdict(lambda: {"duration_ns": 0, "samples": 0})
    type_totals: Counter[str] = Counter()
    for row in samples:
        full = row["shader"] or "(unnamed)"
        entry = by_full.setdefault(full, {"duration_ns": 0, "samples": 0,
                                           "shader_type": row["shader_type"]})
        entry["duration_ns"] += row["duration"]
        entry["samples"] += 1
        base = base_name(full)
        by_base[base]["duration_ns"] += row["duration"]
        by_base[base]["samples"] += 1
        type_totals[row["shader_type"] or "(unknown)"] += row["duration"]

    def ranked(table: dict[str, dict]) -> list[dict]:
        rows_out = []
        for name, entry in sorted(table.items(), key=lambda kv: -kv[1]["duration_ns"]):
            rows_out.append({
                "name": name,
                "duration_ms": round(entry["duration_ns"] / 1e6, 4),
                "share": round(entry["duration_ns"] / total_ns, 6),
                "samples": entry["samples"],
                "shader_type": entry.get("shader_type", ""),
            })
        return rows_out

    # Coarse families used in the attribution narrative.
    families: Counter[str] = Counter()
    for row in samples:
        name = base_name(row["shader"] or "")
        if name.startswith("affine_qmm"):
            family = "affine_qmm (quantized matmul)"
        elif name.startswith("steel_attention"):
            family = "steel_attention (flash attention)"
        elif "layer_norm" in name or "rms" in name.lower():
            family = "layer_norm / rms_norm"
        elif name.startswith("custom_kernel_fused_qk_norm_rope"):
            family = "fused qk-norm + rope"
        elif name.startswith("vvn_") or "Multiply" in name or "Add" in name or "Sigmoid" in name:
            family = "elementwise / activation"
        elif name.startswith(("gg3_", "gg2_", "copy")):
            family = "copy / transpose"
        else:
            family = "other"
        families[family] += row["duration"]

    result = {
        "source": str(args.xml),
        "rows": rows,
        "malformed": malformed,
        "sample_count": len(samples),
        "sample_window_seconds": round(total_ns / 1e9, 6),
        "window_start": min(r["start"] for r in samples),
        "window_end": max(r["start"] + r["duration"] for r in samples),
        "total_sample_ns": total_ns,
        "by_shader": ranked(by_full),
        "by_base_name": ranked(by_base),
        "by_shader_type": [
            {"shader_type": key, "duration_ms": round(ns / 1e6, 4),
             "share": round(ns / total_ns, 6)}
            for key, ns in sorted(type_totals.items(), key=lambda kv: -kv[1])
        ],
        "families": [
            {"family": key, "duration_ms": round(ns / 1e6, 4),
             "share": round(ns / total_ns, 6)}
            for key, ns in sorted(families.items(), key=lambda kv: -kv[1])
        ],
        "caveat": "Sample-window share only: Shader Timeline covers the bound "
                  "recording window, not the whole 40-step request.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("rows", "sample_count",
                                              "sample_window_seconds",
                                              "families", "caveat")}, indent=2))
    print("top 6 by base name:")
    for row in result["by_base_name"][:6]:
        print(f'  {row["share"]*100:5.2f}%  {row["duration_ms"]:8.3f} ms  '
              f'x{row["samples"]:4d}  {row["name"][:70]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
