"""Final GPU verification of the deployed profile: stock s1 x2 sandboxed (final profile, mach allow-list), x1 plain."""
import hashlib, json, os, sys
from pathlib import Path
REPO = Path("/Users/infini-studio/Research/EngineTailor-internal"); sys.path.insert(0, str(REPO))
from enginetailor.models.minimax_h3 import build as build_mod, contracts, gate, runner
from orchestrate import minimax_h3_judge as judge
record = json.loads((Path.home() / "Research/minimax-h3-judge/baseline/build/build.json").read_text())
vendor = Path.home() / "Research/minimax-h3-judge/baseline/9fd52a1e45fd" / judge.VENDOR_REL
capture = gate.load_capture()
tools = {n: {"path": os.path.realpath(f"/opt/homebrew/bin/{n}")} for n in ("ffmpeg", "ffprobe")}
for t in tools.values(): t["sha256"] = hashlib.sha256(Path(t["path"]).read_bytes()).hexdigest()
pass  # MACH_ALLOW is the pinned constant in runner.py
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); res = {}
with judge.arm_vendor_verification(build_mod, {record["binary"]: vendor}):
    for label, sb in (("final-1", True), ("plain", False), ("final-2", True)):
        rec = runner.run_cell(record, "s1-establish", out / label, lock=True, sandbox=sb, tools=tools if sb else None)
        v = gate.judge_cell(rec, capture["cells"]["s1-establish"])
        res[label] = {"real_s": rec["real_s"], "exact": v["exact"], "problems": v["problems"][:2], "escaped": rec["escaped"],
                      "scratch_odd": rec.get("scratch_odd"), "stages": {s["label"] + "/" + s["phase"]: s["wall_s"] for s in rec["profile"]}}
        print(label, json.dumps({k: res[label][k] for k in ("real_s", "exact", "problems", "escaped", "scratch_odd")}), flush=True)
(out / "final-check.json").write_text(json.dumps(res, indent=1))
