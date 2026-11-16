#!/usr/bin/env python3
"""Assess peak-memory and swap impact against the target resource guards.

CPU-only.  Reads the four-case tolerance summary, the PR #165 warm/stock
receipts and the target protocol, then writes ``RESOURCE_ASSESSMENT.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve().parent
FC25_REL = Path("targets/qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1/fc25")


def repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / FC25_REL / "protocol.json").is_file():
            return candidate
    raise SystemExit("cannot locate repository root with the fc25 protocol")


def load_tolerance(root: Path):
    sys.path.insert(0, str(root / FC25_REL))
    import tolerance
    return tolerance


def pct_growth(before: int | None, after: int | None) -> float | None:
    if before in (None, 0) or after is None:
        return None
    return 100.0 * (after - before) / before


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path,
                        default=HERE / "evidence/tolerance/SUMMARY.json")
    parser.add_argument("--host-check", type=Path,
                        default=HERE / "evidence/HOST_CHECK.json")
    parser.add_argument("--pr165-stock", type=Path,
                        default=HERE / "evidence/pr165/stock-512-receipt.json")
    parser.add_argument("--pr165-ane", type=Path,
                        default=HERE / "evidence/pr165/ane-512-warm-receipt.json")
    parser.add_argument("--output", type=Path,
                        default=HERE / "evidence/RESOURCE_ASSESSMENT.json")
    args = parser.parse_args(argv)

    root = repo_root(HERE)
    tolerance = load_tolerance(root)
    protocol = tolerance.load_protocol(root / FC25_REL / "protocol.json")
    summary = json.loads(args.summary.read_text())
    host = json.loads(args.host_check.read_text()) if args.host_check.is_file() else None
    pr165_stock = json.loads(args.pr165_stock.read_text())
    pr165_ane = json.loads(args.pr165_ane.read_text())

    resources = protocol["resources"]
    rss_limit = resources["rss_limit_bytes"]
    swap_limit = resources["swap_growth_limit_bytes"]
    free_disk = shutil.disk_usage(root).free

    case_rows = {}
    max_mlx_growth = None
    max_positive_swap_delta = 0.0
    max_rss = 0
    for case_id, row in summary["resource_rows"].items():
        stock, ane = row["stock"], row["ane"]
        growth = pct_growth(stock["mlx_peak_bytes"], ane["mlx_peak_bytes"])
        if growth is not None:
            max_mlx_growth = growth if max_mlx_growth is None else max(max_mlx_growth, growth)
        swap_delta = ane["swap_delta_mb"]
        if swap_delta is not None:
            max_positive_swap_delta = max(max_positive_swap_delta, max(0.0, swap_delta))
        max_rss = max(max_rss, stock["max_rss_bytes"] or 0, ane["max_rss_bytes"] or 0)
        case_rows[case_id] = {
            "stock_mlx_peak_bytes": stock["mlx_peak_bytes"],
            "ane_mlx_peak_bytes": ane["mlx_peak_bytes"],
            "mlx_peak_growth_percent": growth,
            "stock_max_rss_bytes": stock["max_rss_bytes"],
            "ane_max_rss_bytes": ane["max_rss_bytes"],
            "stock_swap_delta_mb": stock["swap_delta_mb"],
            "ane_swap_delta_mb": ane["swap_delta_mb"],
        }

    pr165_growth = pct_growth(pr165_stock["mlx_peak_bytes"], pr165_ane["mlx_peak_bytes"])
    pr165_swap_delta = pr165_ane["swap_mb_after"] - pr165_ane["swap_mb_before"]
    pr165_max_rss = max(pr165_stock["max_rss_bytes"], pr165_ane["max_rss_bytes"])

    within_rss = max_rss < rss_limit and pr165_max_rss < rss_limit
    within_swap = (
        max_positive_swap_delta * 1024 * 1024 <= swap_limit
        and pr165_swap_delta * 1024 * 1024 <= swap_limit
    )

    result = {
        "schema_version": 1,
        "kind": "qwen-image21.image-tolerance-resource-assessment",
        "policy": tolerance.TOLERANCE_POLICY,
        "guards": {
            "rss_limit_bytes": rss_limit,
            "swap_growth_limit_bytes": swap_limit,
            "minimum_free_disk_bytes": resources["minimum_free_disk_bytes"],
        },
        "pr165_original": {
            "stock_mlx_peak_bytes": pr165_stock["mlx_peak_bytes"],
            "ane_mlx_peak_bytes": pr165_ane["mlx_peak_bytes"],
            "mlx_peak_growth_percent": pr165_growth,
            "stock_max_rss_bytes": pr165_stock["max_rss_bytes"],
            "ane_max_rss_bytes": pr165_ane["max_rss_bytes"],
            "swap_delta_mb": pr165_swap_delta,
            "install_seconds": pr165_ane["install_seconds"],
            "generate_seconds": pr165_ane["generate_seconds"],
        },
        "four_case_runs": case_rows,
        "maxima": {
            "mlx_peak_growth_percent": max_mlx_growth,
            "max_positive_swap_delta_mb": max_positive_swap_delta,
            "max_rss_bytes": max_rss,
        },
        "host_context": {
            "hostname": host.get("hostname") if host else None,
            "chip": host.get("chip") if host else None,
            "macos": host.get("macos") if host else None,
            "physical_bytes": host.get("memory", {}).get("physical_bytes") if host else None,
            "swap_used_mib": host.get("memory", {}).get("swap_used_mib") if host else None,
            "load_average": host.get("load_average") if host else None,
            "thermal_pressure_level": host.get("thermal", {}).get("thermal_pressure_level") if host else None,
            "free_disk_bytes_at_audit": free_disk,
        },
        "checks": {
            "quality_all_passed": bool(summary["all_passed"]),
            "rss_within_target_guard": within_rss,
            "swap_within_target_guard": within_swap,
            "disk_free_above_target_floor_at_audit": free_disk >= resources["minimum_free_disk_bytes"],
            "per_run_disk_samples_available": False,
        },
        "verdict": {
            "acceptable_for_research_admission": bool(
                summary["all_passed"] and within_rss and within_swap
            ),
            "acceptable_for_default_runtime": False,
            "oom_risk_on_16gb": "moderate: peaks fit, but the host is shared and cold ANE installation adds transient memory",
            "blocking_reason_for_default_runtime": (
                "swap attribution and empty-host AB/BA are not closed; the exact gate and separate runtime qualification still apply"
            ),
        },
        "recommendations": [
            "Keep the 2 GiB swap-growth guard and the 13 GiB RSS guard active for every fresh process.",
            "Repeat stock/ANE AB/BA on an otherwise idle M4 and attribute swap before any default-runtime promotion.",
            "Treat the +4.06% to +5.2% MLX peak growth as a measured cost, not a free speedup.",
        ],
    }
    tolerance.write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["checks"]["rss_within_target_guard"] and result["checks"]["swap_within_target_guard"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
