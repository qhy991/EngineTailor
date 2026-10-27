"""Summarize clean paired blocks without admitting contaminated measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".agents/skills/enginetailor-measurement-design/scripts"))
import rank_stats


def read(path: Path) -> tuple[list[dict], dict]:
    record = json.loads(path.read_text())
    clean = [block for block in record["blocks"] if not block["contaminated"]]
    return clean, record["weights"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aa", type=Path, required=True)
    parser.add_argument("--ab", type=Path)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aa, weights = read(args.aa)
    report = {"aa_total_blocks": len(json.loads(args.aa.read_text())["blocks"]),
              "aa_clean_blocks": len(aa), "required_clean_blocks": 5}
    if len(aa) < 5:
        report["status"] = "A/A invalid: insufficient clean blocks"
    else:
        report["aa_calibration"] = rank_stats.timing_verdict(aa, weights, calibration=True)
        if not report["aa_calibration"]["usable"]:
            report["status"] = "A/A invalid: directional drift detected"
        else:
            report["status"] = "A/A usable"
    if args.power and args.power.exists():
        report["admission_power"] = json.loads(args.power.read_text())
    if args.ab:
        ab, ab_weights = read(args.ab)
        if ab_weights != weights:
            raise ValueError("A/A and A/B workload weights differ")
        report["ab_total_blocks"] = len(json.loads(args.ab.read_text())["blocks"])
        report["ab_clean_blocks"] = len(ab)
        if report["status"] == "A/A usable" and len(ab) >= 5:
            report["ab_timing"] = rank_stats.timing_verdict(ab, weights)
            report["status"] = "first paired gain" if report["ab_timing"]["admitted"] else "no supported gain"
        else:
            report["status"] = "A/B inconclusive: calibration or clean blocks missing"
    if args.confirm:
        confirm, confirm_weights = read(args.confirm)
        if confirm_weights != weights:
            raise ValueError("Confirmation workload weights differ")
        report["confirm_total_blocks"] = len(json.loads(args.confirm.read_text())["blocks"])
        report["confirm_clean_blocks"] = len(confirm)
        if report["status"] == "first paired gain" and len(confirm) >= 5:
            report["confirm_timing"] = rank_stats.timing_verdict(confirm, weights)
            report["status"] = ("research gain independently confirmed" if
                                report["confirm_timing"]["admitted"] else "gain not confirmed")
        else:
            report["status"] = "confirmation inconclusive"
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    details = report.get("confirm_timing") or report.get("ab_timing") or {}
    print(f"{report['status']}; clean A/A={len(aa)}/5", end="")
    if args.ab:
        print(f"; clean A/B={report['ab_clean_blocks']}/5", end="")
    if details:
        print(f"; paired gain={100 * details['workload_gain']:.3f}%"
              f"; one-sided p={details['p_faster']:.5f}", end="")
    print(f"; details={args.output}")
    return 0 if report["status"] not in {"A/A invalid: insufficient clean blocks",
                                          "A/A invalid: directional drift detected"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
