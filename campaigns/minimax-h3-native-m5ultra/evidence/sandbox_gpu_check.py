"""GPU check before deployment (review r4-r6): (1) traced sandboxed stock s1 -> mach-lookup allow-list; (2) two runs
under the FINAL profile (network denied, file confinement, mach allow-list) must be byte-identical to the capture;
(3) one plain run for timing. Usage: check.py <out-dir>"""
import hashlib, json, os, re, signal, subprocess, sys, time
from pathlib import Path
REPO = Path("/Users/infini-studio/Research/EngineTailor-internal"); sys.path.insert(0, str(REPO))
from enginetailor.models.minimax_h3 import build as build_mod, contracts, gate, runner
from orchestrate import minimax_h3_judge as judge
record = json.loads((Path.home() / "Research/minimax-h3-judge/baseline/build/build.json").read_text())
vendor = Path.home() / "Research/minimax-h3-judge/baseline/9fd52a1e45fd" / judge.VENDOR_REL
capture = gate.load_capture()
tools = {n: {"path": os.path.realpath(f"/opt/homebrew/bin/{n}")} for n in ("ffmpeg", "ffprobe")}
for t in tools.values():
    t["sha256"] = hashlib.sha256(Path(t["path"]).read_bytes()).hexdigest()
out_root = Path(sys.argv[1]); out_root.mkdir(parents=True, exist_ok=True); results = {}

def run(label, sandbox):
    rec = runner.run_cell(record, "s1-establish", out_root / label, lock=True, sandbox=sandbox, tools=tools if sandbox else None)
    v = gate.judge_cell(rec, capture["cells"]["s1-establish"])
    results[label] = {"exit": rec["exit_code"], "real_s": rec["real_s"], "time_real_s": rec["time_real_s"], "exact": v["exact"],
                      "frames_equal": v["frames_equal"], "frames_total": v["frames_total"], "audio_equal": v["audio_equal"],
                      "problems": v["problems"], "escaped": rec["escaped"], "sandboxed": rec["sandboxed"],
                      "suspicious": rec["suspicious_stderr"][:3], "mach_allow": runner.MACH_ALLOW}
    print(label, json.dumps(results[label]), flush=True)
    return rec

with judge.arm_vendor_verification(build_mod, {record["binary"]: vendor}):
    # (1) trace: the final profile but every mach lookup allowed and reported
    log = open(out_root / "mach-trace.log", "w")
    stream = subprocess.Popen(["/usr/bin/log", "stream", "--style", "compact", "--level", "debug", "--predicate",
                               'eventMessage CONTAINS "mach-lookup"'], stdout=log, stderr=subprocess.STDOUT)
    time.sleep(2)
    original = runner.sandbox_profile
    runner.sandbox_profile = lambda *a, **k: original(*a, **dict(k, mach_allow=None)).replace(
        '(deny mach-lookup (global-name-regex', '(allow mach-lookup (with report))(deny mach-lookup (global-name-regex')
    run("traced", True)
    run("traced-2", True)      # log stream can drop messages: the allow-list is the union of two traces (r7)
    runner.sandbox_profile = original
    time.sleep(3); stream.send_signal(signal.SIGINT); stream.wait(); log.close()
    trace = (out_root / "mach-trace.log").read_text()
    names = sorted(set(re.findall(r"\b(?:h3|ffmpeg|ffprobe|time)\(\d+\) allow mach-lookup (\S+)", trace)))
    blocked = sorted(set(re.findall(r"\b(?:h3|ffmpeg|ffprobe|time)\(\d+\) deny\(\d+\) mach-lookup (\S+)", trace)))
    (out_root / "mach-denied-by-regex.json").write_text(json.dumps(blocked, indent=1))
    print("DENIED BY REGEX DURING TRACE", blocked, flush=True)
    (out_root / "mach-allow.json").write_text(json.dumps(names, indent=1))
    print("MACH ALLOW", len(names), names, flush=True)
    # (2) final profile with the traced allow-list, twice
    runner.MACH_ALLOW = tuple(names)
    run("final-1", True)
    run("final-2", True)
    runner.MACH_ALLOW = None
    # (3) plain, for timing
    run("plain", False)
(out_root / "sandbox-check.json").write_text(json.dumps(results, indent=1))
print("DONE", all(results[k]["exact"] and not results[k]["escaped"] for k in ("traced", "traced-2", "final-1", "final-2", "plain")))
