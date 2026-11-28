"""Pricing run (owner-authorized 2026-11-28): one stock-baseline fresh-process run of p4-water-362 =
s4-water at 1344x768x362 fl2va, first frame anchor-s3-last.png. The cell is defined in memory only;
testdata is not touched. Uses the judge's pinned stock baseline build and the GPU lock."""
import copy, json, sys
from pathlib import Path
REPO = Path("/Users/infini-studio/Research/EngineTailor-internal")
sys.path.insert(0, str(REPO))
from enginetailor.models.minimax_h3 import build as build_mod, contracts, runner
from orchestrate import minimax_h3_judge as judge

_orig = contracts.load_cases
def load_cases():
    cases = copy.deepcopy(_orig())
    m4 = next(c for c in cases["milestone_cells"] if c["id"] == "m4-water-107")
    cases["milestone_cells"].append(dict(m4, id="p4-water-362", frames=362))
    return cases
contracts.load_cases = load_cases
record = json.loads((Path.home() / "Research/minimax-h3-judge/baseline/build/build.json").read_text())
assert record["binary_sha256"].startswith("8040a0c6"), record["binary_sha256"]
out = Path(sys.argv[1])
base_vendor = Path.home() / "Research/minimax-h3-judge/baseline/9fd52a1e45fd" / judge.VENDOR_REL
pinned = json.loads((Path.home() / ".config/enginetailor/minimax-h3-judge/judge.json").read_text())["baseline_source_digest"]
assert build_mod.source_digest(base_vendor) == pinned, "stock vendor tree differs from the pinned baseline digest"
with judge.arm_vendor_verification(build_mod, {record["binary"]: base_vendor}):
    rec = runner.run_cell(record, "p4-water-362", out, lock=True)
keep = {k: rec[k] for k in ("cell", "exit_code", "real_s", "peak_footprint_bytes", "max_rss_bytes", "frame_count",
                            "frame_dims", "frames_digest", "audio_pcm_f32le_sha256", "suspicious_stderr", "profile", "h3_argv")}
print(json.dumps(keep, indent=1, default=str))
