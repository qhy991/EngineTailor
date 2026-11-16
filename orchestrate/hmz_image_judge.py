"""Trusted native Ralph adapter for Qwen Image dual-v1; never integrates source.

Screening is an exploratory observation. Only this service's separate full
collection, independent image review, registered gate and negative control can
make a submission eligible. Ralph completion itself has no acceptance meaning.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT), *(entry for entry in sys.path if entry != str(ROOT))]
from orchestrate.lock_run import inherited_lock_fds
from enginetailor.models.qwen_image21 import gate as g, gate_semantic as semantic

CAMPAIGN = "campaigns/qwen-image21-m4-12h-20261011-s01"
CLOCK = {"start_utc": "2026-10-11T00:43:14Z", "source_search_cutoff_utc": "2026-10-11T09:13:14Z",
         "hard_end_utc": "2026-10-11T12:43:14Z", "budget_hours": 12}
REQUIRED_SOURCES = {"orchestrate/hmz_image_judge.py", "orchestrate/hmz_image_review.py",
    "enginetailor/models/qwen_image21/collector.py", "enginetailor/models/qwen_image21/gate.py",
    "enginetailor/models/qwen_image21/gate_semantic.py"}
ROUND = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
SCOPED_POLICY = "affected-cases-v1"
SCREEN_CASES = {f"{scene}-{size}": size for scene in ("composition-en", "poster-zh")
                for size in ("512x512", "1024x576")}
FLAME_KIND = "hmz.qwen-image21.flame-v1"
LAUNCH_FIELDS = ("campaign", "repository", "seed_commit", "mutable_paths", "evidence_root",
                "clock", "protocol", "runtime_inventory", "measurement_policy", "max_attempts",
                "reserved_final_attempts", "task_branch", "ready_path", "completion_marker")


def flame(config):
    return config.get("schema_version") == 2 and config.get("kind") == FLAME_KIND


def campaign_path(value, campaign):
    """Require a canonical, nonsymlink control path beneath its campaign."""
    if not isinstance(value, str):
        raise ValueError("campaign path must be a string")
    path = Path(value)
    if (path.is_absolute() or ".." in path.parts or str(path) != value
            or not path.is_relative_to(campaign) or path == Path(campaign)
            or (ROOT / path).resolve() != ROOT / path):
        raise ValueError("control path escaped the approved campaign")
    return path


def validate_launch_approval(config):
    campaign = config.get("campaign", "")
    if (not isinstance(campaign, str) or not re.fullmatch(r"campaigns/[a-zA-Z0-9][a-zA-Z0-9._-]*", campaign)
            or campaign == CAMPAIGN):
        raise ValueError("flame launch requires a distinct campaign")
    if (config.get("measurement_policy") != SCOPED_POLICY or type(config.get("max_attempts")) is not int
            or config["max_attempts"] != 64 or config.get("reserved_final_attempts") != 1
            or type(config.get("reserved_final_attempts")) is not int
            or config.get("budget_amendment") is not None or config.get("continuation_amendment") is not None
            or not re.fullmatch(r"task/[a-zA-Z0-9][a-zA-Z0-9_-]*", config.get("task_branch", ""))):
        raise ValueError("flame launch requires its scoped 64-attempt budget and isolated task branch")
    approval_pin = config.get("launch_approval", {})
    approval_path = campaign_path(approval_pin.get("path"), campaign)
    marker = campaign_path(config.get("completion_marker"), campaign)
    if approval_path.parent != Path(campaign) / "hmz" or marker.parent != Path(campaign) / "hmz":
        raise ValueError("launch approval and completion marker must belong to campaign/hmz")
    review = g.read_pin(ROOT, approval_pin)
    if (review.get("schema_version") != 1 or review.get("kind") != "qwen-image21.flame-launch-approval"
            or review.get("status") != "approved"
            or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
            or not isinstance(review.get("user_instruction"), str) or not review["user_instruction"].strip()
            or any(key not in config or review.get(key) != config[key] for key in LAUNCH_FIELDS)):
        raise ValueError("launch approval does not bind the exact campaign, clock, scope and budget")


def campaign_clock(config=None):
    return g.read_pin(ROOT, config["clock"]) if config and flame(config) else CLOCK


def stop_requested(config):
    return flame(config) and (Path(config["_path"]).parent / "STOP.json").exists()


def scoped(config):
    return config.get("measurement_policy") == SCOPED_POLICY


def selected_cases(config, action, cases=None, rationale=None):
    """Prospective scope: one existing reference image per affected resolution."""
    if not scoped(config):
        if cases is not None or rationale is not None:
            raise ValueError("case selection requires an owner-amended measurement policy")
        return list(g.TIMING_CASES)
    if action not in {"screen", "final"}:
        raise ValueError("affected-cases policy permits only screen/final observations, not submit")
    if (not isinstance(cases, list) or not 1 <= len(cases) <= 2
            or any(not isinstance(case, str) or case not in SCREEN_CASES for case in cases)
            or len({SCREEN_CASES[case] for case in cases}) != len(cases)):
        raise ValueError("select one or two frozen cases, at most one image per resolution")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 2000:
        raise ValueError("record the affected path and case-selection rationale before measurement")
    return cases


def clean_environment():
    return {name: value for name, value in os.environ.items()
            if name not in {"PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"} and not name.startswith("GIT_")}


def git(repository, *args):
    return subprocess.check_output(["git", "-C", str(repository), *args],
                                   env=clean_environment(), text=True).strip()


def epoch(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("clock must include its timezone")
    return parsed.timestamp()


def load_config(path: Path, expected: str):
    path = Path(path)
    relative = str(path.absolute().relative_to(ROOT))
    config = json.loads(g.checked_file(ROOT, relative, expected).read_text())
    is_flame = flame(config)
    campaign = config.get("campaign") if is_flame else CAMPAIGN
    if is_flame:
        validate_launch_approval(config)
        if campaign_path(relative, campaign).parent != Path(campaign) / "hmz":
            raise ValueError("flame configuration must belong to campaign/hmz")
    elif not relative.startswith(CAMPAIGN + "/"):
        raise ValueError("configuration must belong to the fixed trusted campaign")
    if ((not is_flame and (config.get("schema_version") != 1 or config.get("kind") != "hmz.qwen-image21.dual-v1"))
            or config.get("mutable_paths") != [g.ENTRY]
            or config.get("reserved_final_attempts") != 1 or not COMMIT.fullmatch(config.get("seed_commit", ""))):
        raise ValueError("configuration differs from the fixed image scope or attempt budget")
    if config.get("measurement_policy") not in (None, SCOPED_POLICY):
        raise ValueError("unknown measurement policy")
    sources = config.get("trusted_sources", {})
    required = REQUIRED_SOURCES | ({"orchestrate/hmz_image_service.py"} if is_flame else set())
    if not required <= sources.keys():
        raise ValueError("configuration lacks required trusted source pins")
    for source, digest in sources.items():
        g.checked_file(ROOT, source, digest)
    repository = Path(config["repository"])
    if not repository.is_absolute() or repository != repository.resolve() or not repository.is_dir():
        raise ValueError("candidate repository must have a canonical absolute path")
    evidence = ROOT / campaign / "hmz-evaluations"
    if config["evidence_root"] != str(evidence) or evidence.resolve() != evidence:
        raise ValueError("all requests must use the shared campaign evidence ledger")
    if config["clock"]["path"] != campaign + "/CLOCK.json":
        raise ValueError("clock cannot be replaced by an optimization package clock")
    clock = g.read_pin(ROOT, config["clock"])
    if is_flame:
        if (clock.get("budget_hours") != 12
                or epoch(clock["hard_end_utc"]) - epoch(clock["start_utc"]) != 12 * 3600
                or epoch(clock["source_search_cutoff_utc"]) - epoch(clock["start_utc"]) != 11.5 * 3600):
            raise ValueError("flame clock requires twelve hours with thirty minutes reserved for final")
    elif any(clock.get(field) != value for field, value in CLOCK.items()):
        raise ValueError("original twelve-hour clock changed")
    g.validate_protocol(g.read_pin(ROOT, config["protocol"]))
    inventory = g.read_pin(ROOT, config["runtime_inventory"])
    interpreter = Path(inventory["python"])
    if not interpreter.is_absolute() or interpreter.parent.name != "bin":
        raise ValueError("fixed image environment interpreter is required")
    ready = Path(config["ready_path"])
    if ready.is_absolute() or ".." in ready.parts or not str(ready).startswith(campaign + "/"):
        raise ValueError("READY must be a fixed control-campaign path")
    if is_flame:
        campaign_path(config["ready_path"], campaign)
        marker = config["completion_marker"]
        protected = {relative, config["ready_path"], config["launch_approval"]["path"], campaign + "/hmz/STOP.json"}
        protected.update(config[name]["path"] for name in ("clock", "protocol", "runtime_inventory"))
        if marker in protected or (ROOT / marker).is_dir():
            raise ValueError("completion marker overlaps a protected control path")
    command = config.get("review_command")
    if (not isinstance(command, list) or not command or any(not isinstance(item, str) for item in command)
            or not Path(command[0]).is_absolute()
            or not all(any(token in item for item in command) for token in ("{evidence}", "{worktree}", "{deadline}"))
            or str(ROOT / "orchestrate/hmz_image_review.py") not in command):
        raise ValueError("fixed independent image review command is required")
    if not is_flame:
        validate_budget_amendment(config)
        validate_continuation(config)
    return {**config, "_path": str(path.absolute()), "_sha256": expected, "_python": str(interpreter)}


def validate_budget_amendment(config):
    """A pinned owner amendment can raise the cap without erasing prior requests."""
    limit = config.get("max_attempts")
    amendment = config.get("budget_amendment")
    if amendment is None:
        if type(limit) is not int or limit != 6:
            raise ValueError("attempt budget increase requires a pinned owner amendment")
        return set()
    review = g.read_pin(ROOT, amendment)
    if (not scoped(config) or review.get("kind") != "qwen-image21.attempt-budget-amendment"
            or review.get("status") != "approved" or not review.get("user_instruction")
            or not review.get("reviewer") or type(limit) is not int or not 6 < limit <= 64
            or review.get("max_attempts") != limit or review.get("reserved_final_attempts") != 1):
        raise ValueError("invalid owner attempt budget amendment")
    previous = g.read_pin(ROOT, review["previous_config"])
    preserved = ("repository", "seed_commit", "mutable_paths", "evidence_root", "clock",
                 "protocol", "runtime_inventory", "measurement_policy", "reserved_final_attempts")
    if (any(previous.get(key) != config.get(key) for key in preserved)
            or previous.get("max_attempts") != review.get("previous_max_attempts")
            or not previous["max_attempts"] < limit):
        raise ValueError("budget amendment changed fixed campaign scope or reset the budget")
    snapshot_pin = review["ledger_snapshot"]
    snapshot = g.checked_file(ROOT, snapshot_pin["path"], snapshot_pin["sha256"]).read_bytes()
    live = Path(config["evidence_root"]) / "requests.jsonl"
    if not live.read_bytes().startswith(snapshot):
        raise ValueError("request history differs from the amended ledger prefix")
    events = [json.loads(line) for line in snapshot.splitlines()]
    starts = [row for row in events if row["event"] == "reserved"]
    terminal = {row["request_id"] for row in events if row["event"] == "terminal"}
    finals = {row["request_id"] for row in starts if row["action"] == "final"}
    if (len(starts) != review.get("attempts_used") or len(starts) > previous["max_attempts"]
            or any(row["request_id"] not in terminal for row in starts)
            or finals != set(review.get("reopened_final_request_ids", []))):
        raise ValueError("budget amendment requires completed, fully retained request history")
    return finals


def validate_continuation(config):
    """Honor an explicit continuation without rewriting the original clock/history."""
    pin = config.get("continuation_amendment")
    if pin is None:
        return None
    review = g.read_pin(ROOT, pin)
    previous = g.read_pin(ROOT, review["previous_config"])
    preserved = ("repository", "seed_commit", "mutable_paths", "evidence_root", "clock",
                 "protocol", "runtime_inventory", "measurement_policy", "reserved_final_attempts",
                 "max_attempts", "budget_amendment", "review_command")
    if (review.get("kind") != "qwen-image21.owner-continuation"
            or review.get("status") != "approved" or not review.get("user_instruction")
            or not review.get("reviewer") or not scoped(config)
            or any(previous.get(key) != config.get(key) for key in preserved)
            or review.get("start_utc") != CLOCK["start_utc"]
            or review.get("hard_end_utc") != CLOCK["hard_end_utc"]):
        raise ValueError("continuation changed fixed scope or original budget")
    cutoff = epoch(review["source_search_cutoff_utc"])
    if not epoch(CLOCK["source_search_cutoff_utc"]) <= cutoff <= epoch(CLOCK["hard_end_utc"]) - 1800:
        raise ValueError("continuation must retain thirty minutes before original hard end")
    snapshot_pin = review["ledger_snapshot"]
    snapshot = g.checked_file(ROOT, snapshot_pin["path"], snapshot_pin["sha256"]).read_bytes()
    if not (Path(config["evidence_root"]) / "requests.jsonl").read_bytes().startswith(snapshot):
        raise ValueError("continuation ledger prefix changed")
    events = [json.loads(line) for line in snapshot.splitlines()]
    starts = [row for row in events if row["event"] == "reserved"]
    terminals = {row["request_id"] for row in events if row["event"] == "terminal"}
    finals = {row["request_id"] for row in starts if row["action"] == "final"}
    if (len(starts) != review.get("attempts_used") or len(starts) >= config["max_attempts"]
            or any(row["request_id"] not in terminals for row in starts)
            or finals != set(review.get("reopened_final_request_ids", []))):
        raise ValueError("continuation requires retained terminal history and unused budget")
    return review


def budget_state(config, events):
    reopened = set() if flame(config) else validate_budget_amendment(config)
    continuation = None if flame(config) else validate_continuation(config)
    if continuation:
        reopened |= set(continuation["reopened_final_request_ids"])
    starts = [event for event in events if event["event"] == "reserved"]
    if flame(config) and any(event.get("config_sha256") != config["_sha256"] for event in starts):
        raise ValueError("flame ledger contains requests from another configuration")
    final_started = any(event["action"] == "final" and event["request_id"] not in reopened
                        for event in starts)
    return len(starts), config["max_attempts"], final_started


def deadline(action, config=None):
    continuation = validate_continuation(config) if config and not flame(config) else None
    if continuation and action != "final":
        return epoch(continuation["source_search_cutoff_utc"])
    return epoch(campaign_clock(config)["hard_end_utc" if action == "final" else "source_search_cutoff_utc"])


def check_time(action, now=None, *, config=None):
    now = time.time() if now is None else now
    if config and stop_requested(config):
        raise InterruptedError("campaign STOP requested")
    if config and flame(config) and action == "final" and now < deadline("screen", config):
        raise TimeoutError("final is reserved for the last thirty minutes of the approved campaign")
    if now < epoch(campaign_clock(config)["start_utc"]) or now >= deadline(action, config):
        raise TimeoutError("fixed campaign window does not permit this action")


def compile_ready(config, action):
    path = ROOT / config["ready_path"]
    if not path.exists() and not path.is_symlink():
        return None
    raw = g.checked_file(ROOT, config["ready_path"]).read_text()
    ready = json.loads(raw)
    if (ready.get("kind") != "qwen-image21.hmz-ready" or ready.get("status") != "approved"
            or not str(ready.get("reviewer", "")).strip() or ready.get("config_sha256") != config["_sha256"]):
        raise ValueError("READY has not been independently approved for this configuration")
    if flame(config):
        campaign_path(ready["binding"]["path"], config["campaign"])
    original = g.read_pin(ROOT, ready["binding"])
    for name in ("protocol", "runtime_inventory"):
        if original[name] != config[name]:
            raise ValueError("READY changed a prospectively pinned workload input")
    fields = {}
    for name in g.PIN_NAMES:
        pin = original.get(name)
        if pin is not None:
            fields[f"qwen_image21_{name}_path"] = pin["path"]
            fields[f"qwen_image21_{name}_sha256"] = pin["sha256"]
    binding = g.compile_binding(fields, repo_root=ROOT,
        change_class="measurement" if action == "final" else "candidate",
        integration_policy="archive_only", source_change_paths=[] if action == "final" else [g.ENTRY],
        mode="qualify" if action == "final" else "gain",
        task_intent="exploration" if action == "screen" or scoped(config) else "evaluation")
    return {"binding": binding, "ready": ready, "ready_raw": raw,
            "ready_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "binding_pin": ready["binding"]}


@contextmanager
def ledger_lock(config):
    root = Path(config["evidence_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "ledger.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield root / "requests.jsonl"


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append_event(path, event):
    with path.open("a") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **event}, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def reserve(config, action, candidate, round_id):
    request_id = uuid.uuid4().hex
    with ledger_lock(config) as ledger:
        events = read_events(ledger)
        used, limit, final_started = budget_state(config, events)
        if (used >= limit or final_started or action != "final" and used >= limit - config["reserved_final_attempts"]):
            append_event(ledger, {"event": "refused", "action": action, "candidate": candidate,
                                 "round": round_id, "reason": "attempt budget/final reservation", "counted": False})
            raise ValueError("attempt budget exhausted or final reservation reached")
        append_event(ledger, {"event": "reserved", "request_id": request_id, "action": action,
            "candidate": candidate, "round": round_id, "config_sha256": config["_sha256"], "controller_pid": os.getpid()})
    return request_id


def validate_candidate(config, candidate):
    if not COMMIT.fullmatch(candidate) or git(config["repository"], "rev-parse", candidate + "^{commit}") != candidate:
        raise ValueError("candidate must resolve to the exact full commit")
    changed = git(config["repository"], "diff", "--no-renames", "--name-only", config["seed_commit"], candidate).splitlines()
    if set(changed) - {g.ENTRY}:
        raise ValueError("candidate changed protected source outside engine.py")
    tree = git(config["repository"], "ls-tree", candidate, "--", g.ENTRY).split()
    if len(tree) != 4 or tree[0:2] != ["100644", "blob"] or tree[3] != g.ENTRY:
        raise ValueError("candidate must contain an ordinary, committed engine.py")
    return g.canonical_hash({"seed_commit": config["seed_commit"], "engine_blob": tree[2]})


def claim_source(config, request_id, action, identity, readiness, candidate, cases=None):
    authority = {name: readiness["binding"].get(name) for name in g.PIN_NAMES if name != "calibration"}
    calibration = readiness["binding"].get("calibration")
    with ledger_lock(config) as ledger:
        events = read_events(ledger)
        claims = [event for event in events if event["event"] == "source_claimed"]
        def case_scope(items):
            return {SCREEN_CASES[item] for item in items} if flame(config) else set(items)
        if any(event["action"] == action and event["source_identity"] == identity
               and (not scoped(config) or case_scope(event.get("cases") or SCREEN_CASES) & case_scope(cases or []))
               for event in claims):
            raise ValueError("same source cannot be blindly retried under another round")
        if any(event["authority"] != authority for event in claims):
            raise ValueError("frozen original/oracle/runtime authority changed between requests")
        if any(event.get("calibration") is not None and event["calibration"] != calibration for event in claims):
            raise ValueError("approved calibration cannot be replaced or removed")
        final_status = "archive_only" if scoped(config) else "eligible"
        if action == "final" and not any(event.get("status") == final_status and event.get("candidate") == candidate
                                         for event in events if event["event"] == "terminal"):
            raise ValueError("final requires this exact independently eligible or scoped-screened commit")
        if flame(config) and action == "final":
            screened = {case for event in events if event["event"] == "terminal"
                        and event.get("action") == "screen" and event.get("status") == "archive_only"
                        and event.get("candidate") == candidate for case in event.get("cases", [])}
            if not cases or not set(cases) <= screened:
                raise ValueError("final requires successful screens of the same exact candidate and cases")
        append_event(ledger, {"event": "source_claimed", "request_id": request_id, "action": action,
            "source_identity": identity, "authority": authority, "calibration": calibration,
            "ready_sha256": readiness["ready_sha256"], "cases": cases})


def freeze(config, candidate, directory, binding, round_id):
    checkout = directory / "checkout"
    subprocess.run(["git", "-C", config["repository"], "worktree", "add", "--detach", str(checkout), candidate],
                   env=clean_environment(), check=True, capture_output=True)
    contract = {"task_contract_version": 2, "source": f"tasks/{round_id}.md",
                "acceptance": {"qwen_image21": binding}, "candidate_commit": candidate,
                "native_adapter": config["kind"], "integration_policy": "archive_only"}
    g.write_json(checkout / ".task-contract.json", contract)
    (checkout / ".task-base").write_text(config["seed_commit"] + "\n")
    return checkout


def check_frozen(config, request):
    checkout = Path(request["checkout"])
    if (git(checkout, "rev-parse", "HEAD") != request["candidate"]
            or git(checkout, "status", "--porcelain", "--untracked-files=no")
            or g.file_hash(checkout / ".task-contract.json") != request["contract_sha256"]
            or (checkout / ".task-base").read_text().strip() != config["seed_commit"]):
        raise ValueError("frozen candidate or compiled authority changed")
    validate_candidate(config, request["candidate"])


def command(config, argv, log, *, lock_fd=None):
    with log.open("x") as stream:
        result = subprocess.run(argv, cwd=ROOT, env=clean_environment(), stdout=stream, stderr=subprocess.STDOUT,
                                pass_fds=() if lock_fd is None else (lock_fd,))
    if result.returncode:
        raise RuntimeError(f"trusted command failed ({result.returncode}): {log.name}")


def execute(config, request, directory):
    action, checkout, binding = request["action"], Path(request["checkout"]), request["binding"]
    check_time(action, config=config)
    check_frozen(config, request)
    cases = selected_cases(config, action, request.get("cases"), request.get("rationale"))
    exploration = action == "screen" or scoped(config)
    documents = g.validate_binding(binding, root=ROOT, require_calibration=not exploration)
    python = config["_python"]
    if (Path(sys.prefix).resolve() != Path(python).parent.parent.resolve()
            or Path(sys.executable).resolve() != Path(python).resolve()):
        raise ValueError("image adapter execution requires the bound image venv")
    if exploration:
        source, rows = g.candidate_source(checkout), []
        references = g.corpus_cases(ROOT, binding["reference"])
        with g.metal_lease() as fd:
            g.verify_runtime(documents)
            for case_id in cases:
                check_time(action, config=config)
                output = directory / "screen" / case_id
                observed = g.run_image(binding, documents, root=ROOT, output=output,
                    case_id=case_id, source=source, mode="timing", lock_fd=fd)
                g.validate_timed_image(references[case_id], output)
                rows.append({"case_id": case_id, "wall_seconds": observed["wall_seconds"], "exact_rgb": True})
            g.verify_runtime(documents)
        result = {"status": "archive_only", "screen": rows, "completed_model_images": len(rows),
                  "stable_speedup": "unknown", "full_numerical_qualification": "unknown",
                  "interpretation": "single observations; no gain, semantic or qualification claim"}
    else:
        module = ROOT / "enginetailor/models/qwen_image21"
        with g.metal_lease() as fd:
            command(config, [python, "-I", str(module / "gate_semantic.py"), "--collect",
                            "--candidate-worktree", str(checkout)], directory / "collect.log", lock_fd=fd)
        check_time(action, config=config)
        evidence = semantic.review_directory(checkout)
        substitutions = {"{evidence}": str(evidence), "{worktree}": str(checkout), "{deadline}": str(deadline(action, config))}
        reviewer = list(config["review_command"])
        for token, value in substitutions.items():
            reviewer = [item.replace(token, value) for item in reviewer]
        command(config, reviewer, directory / "independent-review.log")
        check_frozen(config, request)
        semantic.check_review(checkout, root=ROOT)
        receipts = []
        for negative_control in (False, True):
            check_time(action, config=config)
            output = checkout / "runs/qwen-image21-gate"
            before = set(output.glob("*/gate-result.json"))
            argv = [python, "-I", str(module / "gate.py"), "--runtime-worktree", str(checkout), "--mode", binding["gate_mode"]]
            if negative_control:
                argv.append("--negative-control")
            log = directory / ("control.log" if negative_control else "gate.log")
            with g.metal_lease() as fd:
                command(config, argv, log, lock_fd=fd)
            marker = "CONTROL PASS" if negative_control else "GATE PASS"
            new = set(output.glob("*/gate-result.json")) - before
            if marker not in log.read_text().splitlines() or len(new) != 1:
                raise ValueError("registered gate did not produce its unique PASS receipt")
            receipt_path = new.pop()
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get("status") != "pass" or receipt.get("binding") != binding
                    or receipt.get("source") != g.candidate_source(checkout)
                    or receipt.get("negative_control") is not negative_control):
                raise ValueError("gate PASS is not bound to the measured source and authority")
            receipts.append(g.pin_file(directory, receipt_path))
            if not negative_control:
                draw = json.loads((receipt_path.parent / "timing/receipt.json").read_text())
                if draw["summary"] != g.performance_summary(draw["rows"]):
                    raise ValueError("timing summary differs from paired observations")
                performance = draw["summary"]
        result = {"status": "qualified_evidence" if action == "final" else "eligible",
                  "gate_receipts": receipts, "performance": performance, "completed_model_images": 25,
                  "review_sha256": g.file_hash(evidence / "review.json"),
                  "interpretation": "independent service measurements; worker claims are not acceptance evidence"}
    check_time(action, config=config)
    check_frozen(config, request)
    load_config(Path(config["_path"]), config["_sha256"])
    return {**result, "deployment_qualified": False, "source_integrated": False, "remote_published": False}


def execute_request(path, digest):
    request = json.loads(Path(path).read_text())
    if g.file_hash(Path(path)) != digest or request["controller_pid"] != os.getppid():
        raise ValueError("execution requires its live requesting controller and exact request")
    config = load_config(Path(request["config_path"]), request["config_sha256"])
    directory = Path(config["evidence_root"]) / request["round"]
    if Path(path) != directory / "request.json":
        raise ValueError("request escaped its frozen evidence directory")
    with ledger_lock(config) as ledger:
        prepared = any(row.get("request_id") == request["request_id"] and row.get("request_sha256") == digest
                       for row in read_events(ledger) if row["event"] == "prepared")
    if not prepared:
        raise ValueError("request lacks its durable budget reservation")
    result = execute(config, request, directory)
    g.write_json(directory / "execution-result.json", result)


def supervise(config, request, directory):
    path = directory / "request.json"
    with (directory / "execution.log").open("x") as log:
        process = subprocess.Popen([config["_python"], "-I", str(Path(__file__).resolve()),
            "--execute-request", str(path), "--request-sha256", g.file_hash(path)], cwd=ROOT,
            env=clean_environment(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=inherited_lock_fds())
        g.write_json(directory / "process.json", {"pid": process.pid, "deadline_epoch": deadline(request["action"], config)})
        try:
            code = process.wait(timeout=max(0.01, deadline(request["action"], config) - time.time()))
            if code:
                raise RuntimeError(f"independent execution exited {code}; see execution.log")
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # The direct child can exit before its descendants. Never leave a
            # collector or reviewer running after this request has terminated.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
    return json.loads((directory / "execution-result.json").read_text())


def report(directory, result):
    lines = [f"Status: {result['status']}", f"Action: {result['action']}",
             f"Candidate: {result['candidate']}", f"Configuration SHA256: {result['config_sha256']}",
             "Worker performance claims: unknown; not used for acceptance.",
             f"Completed image processes: {result.get('completed_model_images', 'unknown')}",
             "No source integration, deployment qualification, or remote publication was performed."]
    if result.get("error"):
        lines.append("Failure: " + result["error"])
    for row in result.get("screen", []):
        lines.append(f"{row['case_id']}: {row['wall_seconds']:.6f} seconds; single screen only.")
    if result.get("performance"):
        lines.append("Independent paired performance: " + json.dumps(result["performance"], sort_keys=True))
    (directory / "RESULT.md").write_text("\n\n".join(lines) + "\n")


def request_action(config, action, candidate, round_id, *, cases=None, rationale=None):
    check_time(action, config=config)
    selected_cases(config, action, cases, rationale)
    ready_path = ROOT / config["ready_path"]
    if not ready_path.exists() and not ready_path.is_symlink():
        return {"status": "pending", "reason": "trusted READY has not been published", "model_requests": 0}
    request_id = reserve(config, action, candidate, round_id)
    directory = None
    result = {"status": "failed", "action": action, "candidate": candidate, "round": round_id,
              "request_id": request_id, "config_sha256": config["_sha256"], "completed_model_images": "unknown",
              "source_integrated": False, "deployment_qualified": False, "remote_published": False}
    if scoped(config):
        result.update(cases=cases, rationale=rationale, measurement_policy=SCOPED_POLICY)
    try:
        readiness = compile_ready(config, action)
        if readiness is None:
            raise ValueError("READY disappeared after the request was admitted")
        if not ROUND.fullmatch(round_id):
            raise ValueError("round identifier is not a safe path component")
        destination = Path(config["evidence_root"]) / round_id
        destination.mkdir(exist_ok=False)
        directory = destination
        identity = validate_candidate(config, candidate)
        claim_source(config, request_id, action, identity, readiness, candidate, cases)
        checkout = freeze(config, candidate, directory, readiness["binding"], round_id)
        request = {**result, "source_identity": identity, "binding": readiness["binding"],
                   "ready_sha256": readiness["ready_sha256"], "ready_binding_pin": readiness["binding_pin"],
                   "config_path": config["_path"], "controller_pid": os.getpid(), "checkout": str(checkout),
                   "contract_sha256": g.file_hash(checkout / ".task-contract.json")}
        (directory / "READY.snapshot.json").write_text(readiness["ready_raw"])
        g.write_json(directory / "request.json", request)
        with ledger_lock(config) as ledger:
            append_event(ledger, {"event": "prepared", "request_id": request_id,
                "request_sha256": g.file_hash(directory / "request.json"), "directory": str(directory)})
        result.update(supervise(config, request, directory))
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if directory is not None:
            g.write_json(directory / "receipt.json", result)
            report(directory, result)
        with ledger_lock(config) as ledger:
            append_event(ledger, {"event": "terminal", **result})
        if flame(config) and action == "final":
            g.write_json(ROOT / config["completion_marker"], {
                "kind": "qwen-image21.flame-completion", "campaign": config["campaign"],
                "config_sha256": config["_sha256"], "request_id": request_id,
                "status": result["status"], "candidate": candidate, "finished_utc": result["finished_utc"]})
    return result


def preflight(config):
    now = time.time()
    if stop_requested(config):
        return {"status": "closed", "reason": "campaign STOP requested", "model_requests": 0}
    if now >= deadline("final", config):
        return {"status": "closed", "reason": "original hard deadline reached", "model_requests": 0}
    with ledger_lock(config) as ledger:
        events = read_events(ledger)
    starts = [row for row in events if row["event"] == "reserved"]
    terminal = {row["request_id"] for row in events if row["event"] == "terminal"}
    used, limit, final_started = budget_state(config, events)
    state = "closed" if final_started or used >= limit else ("final_only" if now >= deadline("screen", config) or used >= limit - config["reserved_final_attempts"] else "ready")
    if flame(config) and state == "closed":
        return {"status": "closed", "reason": "attempt ledger closed", "model_requests": 0,
                "attempts_used": used, "attempts_limit": limit}
    readiness = compile_ready(config, "screen")
    return {"status": state if readiness else "pending", "model_requests": 0,
            "reason": "READY approved for bounded screening" if readiness else "trusted originals/oracle READY missing",
            "attempts_used": used, "attempts_limit": limit, "final_reserved": config["reserved_final_attempts"],
            "outstanding_requests": [row["request_id"] for row in starts if row["request_id"] not in terminal],
            "source_search_cutoff_utc": datetime.fromtimestamp(deadline("screen", config), timezone.utc).isoformat(), "hard_end_utc": campaign_clock(config)["hard_end_utc"]}


def main(argv=None):
    def interrupted(signum, frame):
        raise InterruptedError(f"request interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--config-sha256")
    parser.add_argument("action", choices=("preflight", "status", "screen", "submit", "final"), nargs="?")
    parser.add_argument("--candidate")
    parser.add_argument("--round")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--rationale")
    parser.add_argument("--execute-request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--request-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute_request:
        execute_request(args.execute_request, args.request_sha256)
        return 0
    if not args.config or not args.config_sha256 or not args.action:
        parser.error("config, config-sha256 and action are required")
    config = load_config(args.config, args.config_sha256)
    if args.action in {"preflight", "status"}:
        result = preflight(config)
    else:
        if not args.candidate or not args.round:
            parser.error("candidate and round are required for a counted request")
        result = request_action(config, args.action, args.candidate, args.round,
                                cases=args.cases, rationale=args.rationale)
    print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
