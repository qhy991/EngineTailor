"""Execute the published target interface and register exact-commit qualification."""
from __future__ import annotations

import hashlib
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import threading

from . import state
from .target_publish import PublishError, _git, _read_json_blob, _canonical_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_receipt(path, receipt):
    """Replace the complete receipt atomically and persist its directory entry."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_canonical_json(receipt))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def _cancellation_signals():
    """Unwind termination so children exit before checkout cleanup."""
    previous = {}
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)
        try:
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[signum] = signal.signal(signum, interrupted)
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    else:
        yield


def _stop_group(process):
    # Never signal an already-reaped PID. During abnormal cancellation, send
    # both signals before wait reaps the child, so its identity remains held.
    if process.returncode is not None:
        return
    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                previous[signum] = signal.signal(signum, signal.SIG_IGN)
        for signum in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signum)
        process.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _observe_command(argv, *, checkout, log_path, timeout, receipt, action, receipt_path):
    observation = {"argv": argv, "started_at": state.utcnow(), "status": "starting"}
    receipt["commands"][action] = observation
    receipt.setdefault("command_attempts", []).append({"action": action, "observation": observation})
    _save_receipt(receipt_path, receipt)
    process = None
    try:
        with Path(log_path).open("w") as log, _cancellation_signals():
            process = subprocess.Popen(argv, cwd=checkout, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            observation.update(pid=process.pid, status="running")
            _save_receipt(receipt_path, receipt)
            code = process.wait(timeout=timeout)
            observation.update(status="completed", returncode=code)
            return code
    except BaseException as exc:
        observation.update(status="interrupted" if isinstance(exc, (SystemExit, KeyboardInterrupt)) else "failed", error_type=type(exc).__name__)
        if process is not None:
            _stop_group(process)
            observation["returncode"] = process.returncode
        raise
    finally:
        observation["finished_at"] = state.utcnow()
        _save_receipt(receipt_path, receipt)


def semantic_review(reference, candidate, review=None):
    """Identical records are automatic; changed meaning requires a bound review."""
    original = json.loads((reference / "original.json").read_text())
    request = json.loads((reference / "request.json").read_text())
    if candidate["snapshot_sha256"] != original["snapshot_sha256"] or candidate["generation"] != request["generation"]:
        raise PublishError("inference checkpoint/generation differs from frozen original")
    before, after = original["answers"], candidate["answers"]
    if not before or [a["id"] for a in before] != [a["id"] for a in after]:
        raise PublishError("inference question coverage differs from original")
    keys = ("prompt_token_ids", "token_ids", "text", "raw_text", "finish_reason")
    pairs = []
    for a, b in zip(before, after):
        if a["prompt_token_ids"] != b["prompt_token_ids"]:
            raise PublishError("inference chat template changed from frozen inputs")
        pairs.append({"id": a["id"], "identical": all(a[k] == b[k] for k in keys),
                      "original": {k: a[k] for k in keys}, "candidate": {k: b[k] for k in keys}})
    binding = hashlib.sha256(_canonical_json(pairs)).hexdigest()
    changed = [p for p in pairs if not p["identical"]]
    if changed:
        if not review or review.get("pairs_sha256") != binding or not review.get("reviewer"):
            return {"status": "review_required", "pairs_sha256": binding, "pairs": pairs}
        decisions = review.get("cases", [])
        if [d.get("id") for d in decisions] != [p["id"] for p in pairs]:
            raise PublishError("semantic review must cover every case in order")
        if any(d.get("verdict") not in {"equivalent", "unchanged"} or not d.get("reason", "").strip() for d in decisions):
            raise PublishError("semantic regression, uncertainty or incomplete review blocks qualification")
    return {"status": "PASS", "pairs_sha256": binding, "pairs": pairs, "review": review}


def qualify(name, *, repo, snapshot, timeout=1800, review_path=None):
    if timeout < 1:
        raise PublishError("qualification timeout must be positive")
    with state.campaign_lock(name):
        campaign = state.load(name)
        promotion = campaign.promotion
        commit = promotion.get("target_commit", "")
        current = _git(repo, "rev-parse", campaign.target_branch).stdout.strip()
        if promotion.get("status") != "promoted" or not commit or current != commit:
            raise PublishError("qualification requires the exact current published target")
        spec = _read_json_blob(repo, commit, "target-spec.json")
        if spec.get("schema_version") != 3:
            raise PublishError("republish with the delivery contract before qualifying")
        delivery = spec["delivery"]
        reference = (repo / delivery["semantic_reference"]).resolve()
        if not reference.is_relative_to(repo.resolve()):
            raise PublishError("reference must remain inside the trusted repository")
        receipt_path = reference / "receipt.json"
        if digest(receipt_path) != delivery["semantic_receipt_sha256"]:
            raise PublishError("frozen original receipt changed")
        frozen = json.loads(receipt_path.read_text())
        if frozen.get("status") != "completed" or frozen.get("kind") != "reference":
            raise PublishError("original-output reference is incomplete")
        for path, expected in frozen["artifacts"].items():
            item = (reference / path).resolve()
            if not item.is_relative_to(reference) or digest(item) != expected:
                raise PublishError("frozen original artifact changed")
        output = state.campaign_dir(name) / "delivery-qualification" / f"{commit[:12]}-{time.time_ns()}"
        output.mkdir(parents=True)
        receipt = {"schema": "enginetailor.target_delivery_qualification.v1", "status": "failed",
                   "target_commit": commit, "target_branch": campaign.target_branch,
                   "source_commit": spec["source_commit"], "delivery_source_commit": spec["delivery_source_commit"],
                   "reference_receipt_sha256": digest(receipt_path), "created_at": state.utcnow(),
                   "commands": {}, "artifacts": {}}
        output_receipt = output / "receipt.json"
        _save_receipt(output_receipt, receipt)
        try:
            with tempfile.TemporaryDirectory(prefix="enginetailor-delivery-check-") as tmp:
                checkout = Path(tmp) / "target"
                if _git(repo, "worktree", "add", "--detach", str(checkout), commit).returncode:
                    raise PublishError("cannot create exact target qualification checkout")
                try:
                    def run(action, extra=()):
                        argv = [sys.executable, "run.py", action, "--snapshot", str(snapshot), *map(str, extra)]
                        code = _observe_command(argv, checkout=checkout, log_path=output / f"{action}.log",
                                                timeout=timeout, receipt=receipt, action=action, receipt_path=output_receipt)
                        text = (output / f"{action}.log").read_text()
                        if code:
                            raise PublishError(f"target {action} failed; see {output / (action + '.log')}")
                        if action in delivery["validators"] and not any(line.startswith(delivery["validators"][action]) for line in text.splitlines()):
                            raise PublishError(f"target {action} lacks the required success record")
                        return text
                    for action in ("verify-source", "check", "gate", "control", "bench"):
                        print(f"qualifying {commit[:12]}: {action}", flush=True)
                        if action == "check" and "prepare" in delivery["commands"]:
                            print(f"qualifying {commit[:12]}: CPU native preparation", flush=True)
                            run("prepare")
                        run(action)
                    print(f"qualifying {commit[:12]}: real-question inference", flush=True)
                    run("infer", ("--questions", reference / "suite.json", "--output", output / "answers.json"))
                    review = json.loads(Path(review_path).read_text()) if review_path else None
                    semantic = semantic_review(reference, json.loads((output / "answers.json").read_text()), review)
                    (output / "semantic-review.json").write_bytes(_canonical_json(semantic))
                    if semantic["status"] != "PASS":
                        raise PublishError(f"changed answers need agent review bound to pairs_sha256; evidence: {output}")
                    if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                        raise PublishError("target source changed during qualification")
                    run("verify-source")
                finally:
                    _git(repo, "worktree", "remove", "--force", str(checkout))
            if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                raise PublishError("target branch moved during qualification")
            receipt["status"] = "PASS"
        except BaseException as exc:
            receipt["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            receipt["finished_at"] = state.utcnow()
            receipt["artifacts"] = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p != output_receipt and not p.name.startswith(".receipt-")}
            _save_receipt(output_receipt, receipt)
        relative = (output / "receipt.json").resolve().relative_to(repo.resolve()).as_posix()
        note = {"status": "hardware_qualified", "target_commit": commit,
                "receipt": relative, "receipt_sha256": digest(output / "receipt.json"),
                "source_commit": spec["source_commit"], "qualified_at": state.utcnow(),
                "scope": spec.get("scope", {}), "selected_variant": spec["selected_variant"]}
        noted = _git(repo, "notes", "--ref=enginetailor-target-qualification", "add", "-f", "-F", "-", commit,
                     input_data=json.dumps(note, sort_keys=True))
        if noted.returncode:
            raise PublishError("tests passed but qualification note could not be registered")
        promotion.update(publication_status="hardware_qualified", hardware_qualification=note)
        state.save(campaign)
        print(json.dumps(note, indent=2))
        return note
