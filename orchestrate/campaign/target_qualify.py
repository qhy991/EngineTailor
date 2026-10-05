"""Execute the published target interface and register exact-commit qualification."""
from __future__ import annotations

import hashlib
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from . import state
from .target_publish import PublishError, _git, _read_json_blob, _canonical_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def qualify(name, *, repo, snapshot, timeout=1800, review_path=None, deadline=None):
    if timeout < 1:
        raise PublishError("qualification timeout must be positive")
    end = None
    if deadline is not None:
        try:
            end = dt.datetime.fromisoformat(str(deadline).replace("Z", "+00:00"))
        except ValueError as exc:
            raise PublishError("qualification deadline must be an absolute timestamp") from exc
        if end.tzinfo is None:
            raise PublishError("qualification deadline must include a timezone")

    def remaining():
        return (end - dt.datetime.now(dt.timezone.utc)).total_seconds() if end else float("inf")

    if remaining() <= 15:
        raise PublishError("qualification deadline lacks command and cleanup time")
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
        if end:
            receipt["deadline_utc"] = end.astimezone(dt.timezone.utc).isoformat()
        try:
            with tempfile.TemporaryDirectory(prefix="enginetailor-delivery-check-") as tmp:
                checkout = Path(tmp) / "target"
                if _git(repo, "worktree", "add", "--detach", str(checkout), commit).returncode:
                    raise PublishError("cannot create exact target qualification checkout")
                try:
                    def run(action, extra=()):
                        # Leave the existing termination grace inside the absolute
                        # deadline. No new command starts in that cleanup reserve.
                        command_timeout = min(timeout, remaining() - 15)
                        if command_timeout <= 0:
                            raise PublishError("qualification deadline lacks command and cleanup time")
                        argv = [sys.executable, "run.py", action, "--snapshot", str(snapshot), *map(str, extra)]
                        with (output / f"{action}.log").open("w") as log:
                            process = subprocess.Popen(argv, cwd=checkout, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            receipt["commands"][action] = {"argv": argv, "pid":process.pid,
                                "started_at":state.utcnow(), "effective_timeout_seconds":command_timeout,
                                "returncode":None}
                            try:
                                code = process.wait(timeout=command_timeout)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGTERM)
                                try:
                                    process.wait(timeout=min(15,max(0,remaining())))
                                except subprocess.TimeoutExpired:
                                    os.killpg(process.pid, signal.SIGKILL)
                                    process.wait()
                                receipt["commands"][action].update(returncode=process.returncode,
                                    timed_out=True, finished_at=state.utcnow())
                                raise
                        text = (output / f"{action}.log").read_text()
                        receipt["commands"][action].update(returncode=code,finished_at=state.utcnow())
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
            if remaining() <= 0:
                raise PublishError("qualification deadline expired before completion")
            receipt["status"] = "PASS"
        finally:
            receipt["finished_at"] = state.utcnow()
            receipt["artifacts"] = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
            (output / "receipt.json").write_bytes(_canonical_json(receipt))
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
