"""Release one transfer direction only after the foreign owner is quiescent.

This watcher uses only files, process metadata and lock probes. It never loads
a model, stops a process or writes the foreign campaign. Root starts it after
initializing this campaign with its transfer direction blocked.
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

NAME = "minicpm5-wavefront-transfer-m4-20261102"
DIRECTION = "minicpm5-wf-prefill-transfer"
ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ROOT = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/EngineTailor")
PACKAGE = ROOT / "campaigns" / NAME
FOREIGN_ROOT = Path("/Users/haiyan-mini/Agent4Kernel/et-transfer-minicpm-verify-20261101")
FOREIGN_STATE = FOREIGN_ROOT / "campaigns/minicpm5-m4-semantic-verification-20261102/campaign_state.json"
RECEIPT = PACKAGE / "host-release.json"
STATUS = PACKAGE / "host-wait-status.json"
LOCKS = (Path("/tmp/enginetailor-metal.lock"), Path.home() / ".cache/enginetailor/metal-measure.lock")
INTERVAL_SECONDS = 30
MAX_WAIT_SECONDS = 24 * 60 * 60
# Campaign values match canonical loop.sh; task values match state.TERMINAL_STATES.
CAMPAIGN_TERMINAL = {"complete", "complete_with_skips", "stopped_incomplete", "escalated", "done"}
TASK_TERMINAL = {"done", "failed", "stopped", "archived", "verified"}
DEVICE_WORDS = re.compile(r"bench|gate|profil|collect|infer|predict|--model|--snapshot", re.I)


def utcnow():
    return datetime.now(timezone.utc)


def stamp():
    return utcnow().isoformat().replace("+00:00", "Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def source_binding(state):
    commit = state.get("substrate_commit")
    ref = state.get("substrate_ref")
    if (state.get("substrate_kind") != "existing_target"
            or not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None
            or not isinstance(ref, str) or not ref):
        raise ValueError("canonical existing-target source binding missing")
    return {"substrate_kind": state["substrate_kind"], "substrate_commit": commit,
            "substrate_ref": ref}


def own_deadline(expected_binding=None):
    state, state_hash = read_json(PACKAGE / "campaign_state.json")
    if state.get("name") != NAME:
        raise ValueError("new campaign identity differs")
    binding = source_binding(state)
    if expected_binding is not None and binding != expected_binding:
        raise ValueError("new campaign source binding changed after watcher startup")
    if state.get("status") in CAMPAIGN_TERMINAL:
        raise ValueError("new campaign is already terminal")
    if state.get("status") not in {"running", "replan_required"}:
        raise ValueError("new campaign active status is unknown")
    if state.get("original_window"):
        text = state["original_window"]["deadline_utc"]
        deadline = datetime.fromisoformat(text.replace("Z", "+00:00"))
    else:
        start = datetime.fromisoformat(state["created_utc"].replace("Z", "+00:00"))
        hours = float(state["budget"]["max_wall_hours"])
        if not 0 < hours <= 24:
            raise ValueError("new campaign wall budget must be at most24hours")
        deadline = start + timedelta(hours=hours)
    if deadline.tzinfo is None:
        raise ValueError("new campaign deadline lacks timezone")
    return state, state_hash, deadline


def foreign_snapshot():
    state, state_hash = read_json(FOREIGN_STATE)
    if state.get("name") != "minicpm5-m4-semantic-verification-20261102":
        raise ValueError("foreign campaign identity differs")
    if not isinstance(state.get("tasks"), dict):
        raise ValueError("foreign task map missing")
    tasks = {}
    paths = {str(FOREIGN_ROOT)}
    for slug, task in state["tasks"].items():
        if not isinstance(task, dict) or not isinstance(task.get("status"), str):
            raise ValueError("foreign task status missing: " + str(slug))
        tasks[slug] = task["status"]
        worktree = task.get("worktree")
        if worktree:
            if not isinstance(worktree, str) or not worktree.startswith("/Users/haiyan-mini/Agent4Kernel/"):
                raise ValueError("unknown foreign worktree boundary")
            paths.add(worktree.rstrip("/"))
    observation = {"path": str(FOREIGN_STATE), "sha256": state_hash,
                   "campaign_status": state.get("status"), "task_statuses": tasks}
    ready = (state.get("status") in CAMPAIGN_TERMINAL
             and all(status in TASK_TERMINAL for status in tasks.values()))
    return observation, paths, ready


def process_scan(paths):
    result = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,command="],
                            capture_output=True, text=True, timeout=10, check=True)
    busy, other_owners, unknown = [], [], []
    examined = 0
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, parent = int(parts[0]), int(parts[1])
        command = parts[2]
        if pid == os.getpid():
            continue
        executable = command.split(None, 1)[0]
        python_process = Path(executable).name.lower().startswith("python")
        device_process = bool(re.search(r"metal|shader|xctrace", Path(executable).name, re.I))
        if not python_process and not device_process:
            continue
        examined += 1
        explicit_device = device_process or bool(DEVICE_WORDS.search(command))
        tied = any(path in command for path in paths)
        cwd = None
        probe = subprocess.run(["/usr/sbin/lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                               capture_output=True, text=True, timeout=5)
        names = [row[1:] for row in probe.stdout.splitlines() if row.startswith("n")]
        if probe.returncode == 0 and names:
            cwd = names[0]
            tied = tied or any(cwd == path or cwd.startswith(path + "/") for path in paths)
        else:
            # Opaque Python workers are inspected even without model-related
            # names. A process exit between ps and lsof resolves next scan.
            unknown.append({"pid": pid, "reason": "Python/device candidate cwd unavailable"})
        provenance = {"pid": pid, "ppid": parent, "executable": Path(executable).name,
                      "command_sha256": digest(command.encode()), "cwd": cwd}
        if tied:
            busy.append(provenance)
        elif explicit_device:
            other_owners.append(provenance)
    return {"observed_utc": stamp(), "examined_python_device_candidates": examined,
            "foreign_device_processes": busy, "other_device_owners": other_owners,
            "unknown_processes": unknown}


def scan_is_clear(scan):
    return not (scan["foreign_device_processes"] or scan["other_device_owners"]
                or scan["unknown_processes"])


def canonical(arguments):
    command = [sys.executable, "-m", "enginetailor", "campaign", *arguments]
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return {"argv": command, "returncode": 124, "stdout": "", "stderr": "canonical CLI timed out"}
    return {"argv": command, "returncode": result.returncode,
            "stdout": result.stdout[-12000:], "stderr": result.stderr[-4000:]}


def release(foreign, expected_binding):
    with ExitStack() as stack:
        observations = []
        for path in LOCKS:
            handle = stack.enter_context(path.open("r+"))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            observations.append({"path": str(path), "exclusive_nonblocking_acquired": True})
        latest, paths, ready = foreign_snapshot()
        if not ready or latest["sha256"] != foreign["sha256"]:
            return None
        latest_scan = process_scan(paths)
        if not scan_is_clear(latest_scan):
            return None
        own, own_hash, deadline = own_deadline(expected_binding)
        if utcnow() >= deadline:
            raise ValueError("new campaign deadline reached before release")
        if own["directions"].get(DIRECTION, {}).get("status") != "blocked":
            raise ValueError("only the pre-registered blocked transfer direction may be released")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        binding = source_binding(own)
        objective = (PACKAGE / "OBJECTIVE.md").read_bytes()
        if binding["substrate_commit"].encode() not in objective:
            raise ValueError("objective does not retain the canonical source expectation")
        receipt = {"schema_version": 1, "status": "released", "released_utc": stamp(),
                   "campaign": NAME, "direction": DIRECTION,
                   "seed_commit": binding["substrate_commit"], "substrate_binding": binding,
                   "controller_commit": head, "new_campaign_state_sha256": own_hash,
                   "objective_sha256": digest(objective),
                   "watcher_sha256": digest(Path(__file__).read_bytes()),
                   "foreign": latest, "process_scan": latest_scan, "locks": observations,
                   "lock_order": [str(path) for path in LOCKS],
                   "authority": "Issue148 owner request; existing foreign campaign observed only",
                   "device_dispatch_still_requires_both_locks": True}
        with RECEIPT.open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        evidence = str(RECEIPT.relative_to(ROOT))
        transition = canonical(["set-direction", "--name", NAME, "--id", DIRECTION,
                                "--status", "eligible", "--reason",
                                "Foreign campaign is terminal and quiescent; watcher receipt " + evidence,
                                "--reopen-trigger", "Source-bound watcher release receipt observed",
                                "--evidence-path", evidence])
        if transition["returncode"] != 0:
            return {"status": "release_recorded_transition_failed", "transition": transition}
        notify = canonical(["notify", "--name", NAME, "--message",
                            "Host released. Read " + evidence + "; transfer direction is eligible. "
                            "Prepare/validate the bounded archive-only task and acquire BOTH Metal locks. "
                            "Do not treat release as numerical or performance acceptance."])
        return {"status": "released", "transition": transition, "notify": notify}


def main():
    if ROOT != EXPECTED_ROOT:
        raise SystemExit("watcher must run in the prepared remote transfer controller")
    os.environ["PATH"] = str(Path(sys.executable).parent) + ":/opt/homebrew/bin:" + os.environ.get("PATH", "")
    initial, _ = read_json(PACKAGE / "campaign_state.json")
    expected_binding = source_binding(initial)
    started = time.monotonic()
    with (PACKAGE / ".host-release-watcher.lock").open("a+") as single:
        try:
            fcntl.flock(single.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another host-release watcher owns this lane", flush=True)
            return 0
        if RECEIPT.exists():
            receipt, _ = read_json(RECEIPT)
            if (receipt.get("status"), receipt.get("campaign"), receipt.get("direction"),
                    receipt.get("substrate_binding")) != ("released", NAME, DIRECTION, expected_binding):
                raise SystemExit("existing release receipt is unknown; root review required")
            own, _, _ = own_deadline(expected_binding)
            direction = own.get("directions", {}).get(DIRECTION, {}).get("status")
            if direction == "blocked":
                raise SystemExit("release receipt exists but direction remains blocked; root must review the failed transition")
            print("release receipt already exists; no direction or foreign-state change", flush=True)
            return 0
        while time.monotonic() - started < MAX_WAIT_SECONDS:
            status = {"schema_version": 1, "status": "waiting", "observed_utc": stamp(),
                      "campaign": NAME, "direction": DIRECTION, "watcher_pid": os.getpid()}
            try:
                own, _, deadline = own_deadline(expected_binding)
                status["deadline_utc"] = deadline.isoformat()
                if utcnow() >= deadline:
                    status.update(status="expired_unreleased", reason="campaign deadline reached")
                    atomic_json(STATUS, status)
                    return 2
                if own.get("directions", {}).get(DIRECTION, {}).get("status") != "blocked":
                    raise ValueError("transfer direction is not pre-registered blocked")
                foreign, paths, ready = foreign_snapshot()
                scan = process_scan(paths)
                status.update(foreign=foreign, process_scan=scan)
                if ready and scan_is_clear(scan):
                    try:
                        result = release(foreign, expected_binding)
                    except BlockingIOError:
                        result = None
                        status["reason"] = "at least one Metal lock is occupied"
                    if result is not None:
                        status.update(result)
                        atomic_json(STATUS, status)
                        print(json.dumps({"status": status["status"], "receipt": str(RECEIPT)}), flush=True)
                        return 0 if status["status"] == "released" else 1
                else:
                    status["reason"] = "foreign campaign/tasks/processes are not fully quiescent"
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                status.update(status="waiting_unknown", reason=str(exc))
                if str(exc) == "new campaign is already terminal":
                    status.update(status="expired_unreleased")
                    atomic_json(STATUS, status)
                    return 2
            atomic_json(STATUS, status)
            print(json.dumps({"status": status["status"], "reason": status.get("reason", "waiting")}), flush=True)
            time.sleep(INTERVAL_SECONDS)
        atomic_json(STATUS, {"schema_version": 1, "status": "expired_unreleased",
                             "observed_utc": stamp(), "reason": "watcher24hour limit reached"})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
