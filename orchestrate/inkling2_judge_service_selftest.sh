#!/bin/bash
# Self-test for orchestrate/inkling2_judge_service.py.
#
# Everything here is synthetic: a synthesized judge config, synthetic campaigns, and a fresh
# temp queue per case. It reads no owner config and must never write a live queue or the
# ledger -- isolate() asserts that before any call. Runs on the system python3; no pytest.
#
#   bash orchestrate/inkling2_judge_service_selftest.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SVC=$HERE/inkling2_judge_service.py
PY=${PYTHON:-/usr/bin/python3}
fail=0
say() { printf '%-6s %s\n' "$1" "$2"; }

echo "== 1. syntax and CLI wiring =="
$PY -c "import ast,pathlib,sys;ast.parse(pathlib.Path(sys.argv[1]).read_text());print('parse ok')" "$SVC" || fail=1
$PY "$SVC" serve --help 2>&1 | grep -q -- '--campaign' && say PASS "serve exposes --campaign" || { say FAIL "--campaign missing"; fail=1; }
$PY "$SVC" --engine native serve >/dev/null 2>&1
[ $? -eq 2 ] && say PASS "serve with neither --until nor --campaign -> exit 2" || { say FAIL "expected exit 2"; fail=1; }

echo "== 2. deadline resolution, stale-reservation sweep, and the serve window =="
$PY - "$SVC" <<'PY' || fail=1
import importlib.util, json, subprocess, sys, tempfile, time
from pathlib import Path

spec = importlib.util.spec_from_file_location("svc_under_test", sys.argv[1])
svc = importlib.util.module_from_spec(spec)      # a real module: its __dict__ IS __globals__
sys.modules["svc_under_test"] = svc
spec.loader.exec_module(svc)

ok = True
def chk(label, got, want):
    global ok
    if got == want:
        print("PASS   %s" % label)
    else:
        print("FAIL   %s: got %r want %r" % (label, got, want)); ok = False

def isolate():
    """A fresh temp queue, asserted to be one: never a live enginetailor queue."""
    q = Path(tempfile.mkdtemp())
    assert q.parent == Path(tempfile.gettempdir()) and "enginetailor" not in str(q), q
    svc.QUEUE = q
    assert svc.inbox() == q / "requests" and svc.receipts() == q / "receipts", "rebind did not take"
    return q

def fake_campaign(deadline, with_budget=True):
    root = Path(tempfile.mkdtemp())
    if with_budget:
        (root / "continuation").mkdir(parents=True)
        (root / "continuation" / "budget.json").write_text(json.dumps({"deadline_utc": deadline}))
    else:
        (root / "campaign_state.json").write_text(json.dumps({"continuations": [{"deadline_utc": deadline}]}))
    return root

def synth_config():
    """Minimal config load_config accepts; empty pins means nothing to verify."""
    root = Path(tempfile.mkdtemp())
    (root / "judge.json").write_text(json.dumps({
        "schema": "enginetailor.inkling2-judge-config.v1", "repository": str(root),
        "lane_branch": "main", "evidence_root": str(root / "evidence"), "overlay_path": "x",
        "quick_baseline": str(root / "q.json"), "full_baseline": str(root / "f.json"),
        "pins": {}, "lane_python": sys.executable, "key_env_file": str(root / "k.env"),
        "memory_ceiling_gb": 1, "evaluator_paths": []}))
    return root / "judge.json"

cfg = synth_config()

# --- the campaign's own window is what we follow
chk("continuation/budget.json wins over campaign_state.json",
    svc.campaign_deadline(fake_campaign("2026-11-25T09:34:14Z")).isoformat(), "2026-11-25T09:34:14+00:00")
chk("unknown campaign dir -> None", svc.campaign_deadline(Path("/tmp/does-not-exist")), None)
chk("falls back to campaign_state.json continuations[-1]",
    svc.campaign_deadline(fake_campaign("2027-01-02T03:04:05Z", with_budget=False)).isoformat(),
    "2027-01-02T03:04:05+00:00")

# --- a reservation stranded by a dead service is retired, and only that one
q = isolate()
(q / "receipts").mkdir(); (q / "requests").mkdir()
(q / "receipts" / "stale-1.json").write_text(json.dumps(
    {"status": "reserved", "reserved_utc": "2026-11-24T10:00:00Z", "reserved_pid": 999999}))
(q / "receipts" / "done-1.json").write_text(json.dumps({"status": "done", "trial": 7}))
(q / "receipts" / "rejected-1.json").write_text(json.dumps({"status": "rejected"}))
chk("sweep retires exactly the stale reservation", svc.sweep_stale_reservations(), ["stale-1"])
body = json.loads((q / "receipts" / "stale-1.json").read_text())
chk("stale receipt becomes abandoned", body["status"], "abandoned")
chk("abandonment keeps the dead pid for forensics", body["reserved_pid"], 999999)
chk("a finished receipt is untouched", json.loads((q / "receipts" / "done-1.json").read_text())["status"], "done")
chk("abandoned is terminal for --wait", "abandoned" in svc.TERMINAL, True)

# --- the window ends at the campaign's end, which outranks a stale --until
past = svc._utc("2020-01-01T00:00:00Z")
q2 = isolate()
svc.serve(cfg, past, 0.01, "native", fake_campaign("2020-06-01T00:00:00Z"))
status = json.loads((q2 / "status.json").read_text())
chk("serve ended at the campaign window", status["status"], "stopped")
chk("the campaign outranked the stale --until", status["until_source"].startswith("campaign:"), True)
chk("reported until is the campaign's", status["until"], "2020-06-01T00:00:00+00:00")

# --- and it retires a stale reservation on the way up
q2b = isolate()
(q2b / "receipts").mkdir(); (q2b / "requests").mkdir()
(q2b / "receipts" / "stale-9.json").write_text(json.dumps(
    {"status": "reserved", "reserved_utc": "2026-11-24T10:00:00Z", "reserved_pid": 4242}))
svc.serve(cfg, past, 0.01, "native", fake_campaign("2020-06-01T00:00:00Z"))
chk("startup swept the stale reservation",
    json.loads((q2b / "status.json").read_text())["abandoned_on_start"], ["stale-9"])

# --- with no campaign to follow, --until still ends it (old behaviour kept)
q3 = isolate()
svc.serve(cfg, past, 0.01, "native", None)
status = json.loads((q3 / "status.json").read_text())
chk("--until alone still ends the window", (status["status"], status["until_source"]), ("stopped", "until"))

# --- the client refuses to submit while no service is running
q4 = isolate()
(q4 / "requests").mkdir(); (q4 / "receipts").mkdir()
chk("request with no status.json -> no_service",
    svc.request("x-1", "0" * 40, "fast", None, False, 1), 2)

# --- and a known id is a duplicate rather than a second trial
(q4 / "status.json").write_text(json.dumps({"status": "running"}))
(q4 / "requests" / "x-1.json").write_text(json.dumps({"id": "x-1", "candidate": "0" * 40, "tier": "fast"}))
chk("resubmitting a known id -> duplicate_id",
    svc.request("x-1", "0" * 40, "fast", None, False, 1), 3)

# --- a campaign deadline in the future keeps it serving past the stale --until.
# This is the fix: the old code exited at --until.
q5 = Path(tempfile.mkdtemp())
far = fake_campaign("2030-01-01T00:00:00Z")
prog = ("import importlib.util,pathlib,sys\n"
        "spec=importlib.util.spec_from_file_location('svc',%r)\n"
        "m=importlib.util.module_from_spec(spec); sys.modules['svc']=m; spec.loader.exec_module(m)\n"
        "m.QUEUE=pathlib.Path(%r)\n"
        "assert str(m.inbox()).startswith(%r)\n"
        "m.serve(pathlib.Path(%r), m._utc('2020-01-01T00:00:00Z'), 0.05, 'native', pathlib.Path(%r))\n"
        % (sys.argv[1], str(q5), str(q5), str(cfg), str(far)))
child = subprocess.Popen([sys.executable, "-c", prog], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
try:
    time.sleep(4)
    if child.poll() is None:
        chk("a future campaign deadline keeps the judge serving", True, True)
        body = json.loads((q5 / "status.json").read_text())
        chk("it serves on the campaign window",
            (body["status"], body["until"], body["until_source"].startswith("campaign:")),
            ("running", "2030-01-01T00:00:00+00:00", True))
    else:
        chk("subprocess stayed up", "exited: %s" % child.stderr.read().decode()[:300], "still running")
finally:
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
sys.exit(0 if ok else 1)
PY

echo
[ "$fail" = "0" ] && echo "ALL PASS" || echo "FAILURES PRESENT"
exit $fail
