"""Name the ANE cache's groups by reading the packages, not by counting them.

The cache is content-addressed, so the share (5632 / 7168 / 8352) is not in the
filename.  The driver answers "is the cache ready" with
``packages == 32 and mean_mib < 104`` -- a count-and-mean proxy.  That proxy
cannot answer which groups are present: 64 packages of 5632 + 8352, with no
7168 at all, also reads as "prepared".

So read each package's ``weight.bin``.  The share sets how many MLP columns go
to the Neural Engine, so the weight blob size is a direct function of it, and
the lane has recorded all three sizes (``runs/clef-tkeyed-dispatch-20261112``
section 3: 99.9 / 118.8 / 133.4 MB decimal = 95.3 / 113.3 / 127.2 MiB).

Read-only: no model load, no Metal lock, no coremltools.  ``load_spec`` would
update each ``.mlpackage`` directory's mtime, which is how a census can invent
its own finding; the true build time lives on the inner ``model.mlmodel``.
"""
import argparse
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_CACHE = Path.home() / ".cache/enginetailor/clef-ane"

# share -> mean weight.bin MiB, from the lane's own receipts.  The relation is
# linear with an offset (MiB ~= 29.26 + 0.011725 * share), so a size that is not
# listed here is reported as unknown rather than guessed into the nearest group.
GROUPS = {5632: 95.3, 7168: 113.3, 8352: 127.2}
LAYERS = 32           # one ANE program per decoder layer
FP16_TIER = 1248      # FP16 neurons that ride along with every int8 share
TOTAL_NEURONS = 12288  # intermediate neurons per MLP; the named share is (int8 + FP16) / this
TOLERANCE_MIB = 1.5   # packages inside one group are byte-identical in size


def classify(weight_mib):
    for share, expected in GROUPS.items():
        if abs(weight_mib - expected) <= TOLERANCE_MIB:
            return share
    return None


def census(cache: Path):
    if not cache.is_dir():
        return {"exists": False, "path": str(cache), "groups": {}, "unknown": []}
    found = defaultdict(list)
    unknown = []
    for pkg in sorted(cache.iterdir()):
        if not pkg.name.endswith(".mlpackage"):
            continue
        weights = pkg / "Data/com.apple.CoreML/weights/weight.bin"
        model = pkg / "Data/com.apple.CoreML/model.mlmodel"
        manifest = pkg / "Manifest.json"
        complete = (weights.is_file() and model.is_file() and manifest.is_file()
                    and weights.stat().st_size > 0)
        if not complete:
            unknown.append({"name": pkg.name, "why": "incomplete package"})
            continue
        weight_mib = weights.stat().st_size / 2 ** 20
        share = classify(weight_mib)
        row = {
            "name": pkg.name,
            "weight_mib": round(weight_mib, 2),
            # the inner file, not the .mlpackage directory: reading a package
            # with coremltools updates the directory's mtime and would make
            # every group look freshly built.
            "built": model.stat().st_mtime,
        }
        if share is None:
            unknown.append({**row, "why": "weight size matches no known share"})
        else:
            found[share].append(row)

    groups = {}
    for share, expected in GROUPS.items():
        rows = found.get(share, [])
        times = sorted(r["built"] for r in rows)
        groups[share] = {
            "packages": len(rows),
            "complete": len(rows) == LAYERS,
            "total_gib": round(sum(r["weight_mib"] for r in rows) / 1024, 2),
            "expected_mib": expected,
            "built_first": datetime.datetime.fromtimestamp(times[0]).isoformat(" ", "seconds")
            if times else None,
            "built_last": datetime.datetime.fromtimestamp(times[-1]).isoformat(" ", "seconds")
            if times else None,
        }
    return {"exists": True, "path": str(cache), "groups": groups, "unknown": unknown}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="the CLEF ANE package cache to census (read-only)")
    parser.add_argument("--require", type=int, action="append", default=None,
                        metavar="SHARE",
                        help="exit 3 unless this share's 32 packages are all present; "
                             "repeatable (e.g. --require 7168 --require 8352)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    state = census(args.cache)
    if args.json:
        print(json.dumps(state, indent=1))
    else:
        print(f"cache: {state['path']}")
        if not state["exists"]:
            print("  does not exist")
        for share, g in sorted(state["groups"].items()):
            mark = "在" if g["complete"] else ("缺" if g["packages"] == 0 else "不全")
            print(f"  {share:>5} ({(share + FP16_TIER) / TOTAL_NEURONS * 100:4.1f}%)  "
                  f"{g['packages']:>2}/{LAYERS} 层  {g['total_gib']:>4} GiB  "
                  f"{mark}" + (f"   建于 {g['built_first']} .. {g['built_last'][11:]}"
                               if g["built_first"] else ""))
        for row in state["unknown"]:
            print(f"  ? {row.get('name')}: {row['why']}")

    if args.require:
        missing = [s for s in args.require
                   if not state["groups"].get(s, {}).get("complete")]
        if missing:
            print(f"缺少完整的组: {missing}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
