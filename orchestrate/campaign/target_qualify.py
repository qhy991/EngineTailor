"""Execute the published target interface and register exact-commit qualification."""
from __future__ import annotations

import hashlib
import datetime as dt
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time

from . import state
from .target_publish import PublishError, _git, _read_json_blob, _canonical_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_review(reference, candidate, review=None, *, require_recorded_review=False,
                    target_commit=None, mode=None, answers_sha256=None):
    """Keep v1 behavior; v2 requires recorded review of every complete answer."""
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
    metadata = {}
    if require_recorded_review:
        if not target_commit or not mode or not answers_sha256:
            raise PublishError("version2 semantic review requires exact target/mode/output binding")
        metadata = {"target_commit": target_commit, "mode": mode, "answers_sha256": answers_sha256,
                    "reference_receipt_sha256": digest(reference / "receipt.json")}
        if review and any(review.get(key) != value for key, value in metadata.items()):
            raise PublishError("semantic review metadata differs from exact target commit, mode or output")
    changed = [p for p in pairs if not p["identical"]]
    if changed or require_recorded_review:
        if not review or review.get("pairs_sha256") != binding or not review.get("reviewer"):
            return {"status": "review_required", "pairs_sha256": binding, "pairs": pairs, "binding": metadata}
        decisions = review.get("cases", [])
        if [d.get("id") for d in decisions] != [p["id"] for p in pairs]:
            raise PublishError("semantic review must cover every case in order")
        if any(d.get("verdict") not in {"equivalent", "unchanged"} or not d.get("reason", "").strip() for d in decisions):
            raise PublishError("semantic regression, uncertainty or incomplete review blocks qualification")
        if require_recorded_review:
            if not isinstance(review["reviewer"], str) or not review["reviewer"].strip():
                raise PublishError("recorded semantic review requires reviewer identity")
            for pair, decision in zip(pairs, decisions):
                if pair["identical"]:
                    continue
                for field, side in (("original_excerpt", "original"), ("candidate_excerpt", "candidate")):
                    excerpt = decision.get(field)
                    if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in pair[side]["raw_text"]:
                        raise PublishError("changed answers require source-bound original/candidate excerpts")
    return {"status": "PASS", "pairs_sha256": binding, "pairs": pairs, "review": review, "binding": metadata}


def _bound_artifact(folder, descriptor):
    raw = descriptor.get("path")
    if not isinstance(raw, str):
        raise PublishError("benchmark review artifact requires a relative path")
    unresolved = folder / raw
    path = unresolved.resolve()
    if Path(raw).is_absolute() or not path.is_relative_to(folder.resolve()) or unresolved.is_symlink() or not path.is_file():
        raise PublishError("benchmark review artifact escaped qualification evidence")
    if digest(path) != descriptor.get("sha256"):
        raise PublishError("benchmark review artifact hash changed")
    return path


def benchmark_review(reference, folder, proof, *, target_commit, modes, review=None):
    """Review every full warmup/measured answer; no keyword or summary shortcut."""
    path = _bound_artifact(folder, proof.get("review_artifact", {}))
    payload = json.loads(path.read_text())
    if payload.get("target_commit") != target_commit or payload.get("modes") != modes:
        raise PublishError("benchmark records differ from exact target commit or modes")
    for descriptor in payload.get("source_artifacts", []):
        _bound_artifact(folder, descriptor)
    originals = {row["id"]: row for row in json.loads((reference / "original.json").read_text())["answers"]}
    pairs = []
    for row in payload.get("records", []):
        if (row.get("case_id") not in originals or row.get("mode") not in modes
                or row.get("protocol") not in {"normal-eos", "fixed64"}
                or type(row.get("warmup")) is not bool or not row.get("record_id")
                or not isinstance(row.get("raw_text"), str) or not isinstance(row.get("token_ids"), list)):
            raise PublishError("benchmark full answer record is incomplete")
        original = originals[row["case_id"]]
        identical = all(row.get(key) == original[key] for key in ("token_ids", "raw_text", "finish_reason"))
        pairs.append({"id": row["record_id"], "identical": identical, "original": original, "candidate": row})
    if not pairs or len({p["id"] for p in pairs}) != len(pairs):
        raise PublishError("benchmark review needs unique full output records")
    binding = {"target_commit": target_commit, "modes": modes, "records_sha256": digest(path),
               "reference_receipt_sha256": digest(reference / "receipt.json")}
    pair_hash = hashlib.sha256(_canonical_json(pairs)).hexdigest()
    result = {"status": "review_required", "binding": binding, "pairs_sha256": pair_hash, "pairs": pairs}
    if review is None:
        return result
    if any(review.get(key) != value for key, value in binding.items()) or review.get("pairs_sha256") != pair_hash:
        raise PublishError("benchmark review differs from exact commit, modes or full output hashes")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise PublishError("benchmark review requires named reviewer")
    decisions = review.get("cases", [])
    if [d.get("id") for d in decisions] != [p["id"] for p in pairs]:
        raise PublishError("benchmark review must cover every warmup/measured output in order")
    for pair, decision in zip(pairs, decisions):
        allowed = {"unchanged", "equivalent"}
        if pair["candidate"]["protocol"] == "fixed64":
            allowed.add("diagnostic")
        if decision.get("verdict") not in allowed or not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
            raise PublishError("unreviewed, uncertain or regressed benchmark output blocks qualification")
        if not pair["identical"]:
            for field, side in (("original_excerpt", "original"), ("candidate_excerpt", "candidate")):
                excerpt = decision.get(field)
                if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in pair[side]["raw_text"]:
                    raise PublishError("changed benchmark outputs require bound full-answer excerpts")
    return {**result, "status": "PASS", "review": review}


def _register_receipt(campaign, repo, spec, commit, receipt_path, receipt):
    relative = receipt_path.resolve().relative_to(repo.resolve()).as_posix()
    note = {"status": "hardware_qualified", "target_commit": commit,
            "receipt": relative, "receipt_sha256": digest(receipt_path),
            "source_commit": spec["source_commit"], "qualified_at": state.utcnow(),
            "scope": spec.get("scope", {}), "selected_variant": spec["selected_variant"]}
    if "modes" in receipt:
        note["modes"] = receipt["modes"]
    noted = _git(repo, "notes", "--ref=enginetailor-target-qualification", "add", "-f", "-F", "-", commit,
                 input_data=json.dumps(note, sort_keys=True))
    if noted.returncode:
        raise PublishError("tests passed but qualification note could not be registered")
    campaign.promotion.update(publication_status="hardware_qualified", hardware_qualification=note)
    campaign.promotion.pop("pending_hardware_review", None)
    state.save(campaign)
    print(json.dumps(note, indent=2))
    return note


def _staged_receipt(campaign, *, repo, spec, commit, reference, receipt_path):
    folder = state.campaign_dir(campaign.name) / "delivery-qualification"
    path = Path(receipt_path).resolve()
    if path.is_symlink() or not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise PublishError("staged receipt must belong to this campaign's qualification evidence")
    receipt = json.loads(path.read_text())
    pending = campaign.promotion.get("pending_hardware_review", {})
    if pending != {"receipt": path.relative_to(repo.resolve()).as_posix(), "receipt_sha256": digest(path), "target_commit": commit}:
        raise PublishError("staged receipt is not the supervisor-owned pending hardware review")
    if (receipt.get("status") != "review_required" or receipt.get("target_commit") != commit
            or receipt.get("source_commit") != spec["source_commit"]
            or receipt.get("delivery_source_commit") != spec["delivery_source_commit"]
            or receipt.get("qualifier_sha256") != digest(Path(__file__))
            or receipt.get("reference_receipt_sha256") != digest(reference / "receipt.json")):
        raise PublishError("staged receipt is stale or differs from exact target authority")
    if receipt.get("deadline_utc") and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(receipt["deadline_utc"]):
        raise PublishError("staged qualification deadline expired")
    for relative, expected in receipt["artifacts"].items():
        _bound_artifact(path.parent, {"path": relative, "sha256": expected})
    if any(row.get("returncode") != 0 or row.get("timed_out") for row in receipt["commands"].values()):
        raise PublishError("staged receipt contains failed public commands")
    return path, receipt


def _resume_benchmark_review(campaign, *, repo, spec, commit, reference, receipt_path, review_path, deadline=None):
    path, receipt = _staged_receipt(campaign, repo=repo, spec=spec, commit=commit, reference=reference, receipt_path=receipt_path)
    modes = spec["delivery"]["modes"]["supported"]
    if (receipt.get("awaiting") != "benchmark" or receipt.get("modes", {}).get("completed") != modes
            or "joint_benchmark" not in receipt.get("modes", {})):
        raise PublishError("staged receipt lacks complete exact-target hardware checks")
    required = {f"{mode}/{action}" for mode in modes for action in ("infer", "check", "gate", "control")}
    required |= {"verify-source-before", "verify-source-after", f"{spec['delivery']['modes']['default']}/bench"}
    if (not required.issubset(receipt["commands"]) or any(
            row.get("returncode") != 0 or row.get("timed_out") for row in receipt["commands"].values())):
        raise PublishError("staged receipt contains incomplete or failed public commands")
    if not review_path:
        raise PublishError("staged qualification requires full benchmark-review file")
    review = json.loads(Path(review_path).read_text())
    proof = receipt["modes"]["joint_benchmark"]
    evidence = path.parent / spec["delivery"]["modes"]["default"] / "benchmark"
    verdict = benchmark_review(reference, evidence, proof, target_commit=commit, modes=modes, review=review)
    review_record = path.parent / f"reviewed-benchmark-{time.time_ns()}.json"
    review_record.write_bytes(_canonical_json(verdict))
    resumed = {**receipt, "status": "PASS", "finished_at": state.utcnow(),
               "resumed_from_receipt": {"path": path.relative_to(repo.resolve()).as_posix(), "sha256": digest(path)},
               "benchmark_review": {"path": review_record.name, "sha256": digest(review_record)}}
    if deadline:
        resumed["deadline_utc"] = deadline.astimezone(dt.timezone.utc).isoformat()
    resumed["artifacts"] = {p.relative_to(path.parent).as_posix(): digest(p)
                            for p in sorted(path.parent.rglob("*")) if p.is_file()}
    destination = path.parent / f"reviewed-receipt-{time.time_ns()}.json"
    destination.write_bytes(_canonical_json(resumed))
    if deadline and dt.datetime.now(dt.timezone.utc) >= deadline:
        raise PublishError("qualification deadline expired before staged review registration")
    if receipt.get("deadline_utc") and dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(receipt["deadline_utc"]):
        raise PublishError("staged qualification deadline expired before review registration")
    return _register_receipt(campaign, repo, spec, commit, destination, resumed)


def qualify(name, *, repo, snapshot, timeout=1800, review_path=None, deadline=None,
            auxiliary_snapshot=None, benchmark_review_path=None, resume_receipt=None):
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
        modes = delivery["modes"]["supported"] if delivery["schema_version"] == 2 else [None]
        if delivery["schema_version"] == 2 and auxiliary_snapshot is None:
            raise PublishError("qualification of every public mode requires the pinned auxiliary snapshot")
        if delivery["schema_version"] == 1 and auxiliary_snapshot is not None:
            raise PublishError("this delivery has no auxiliary checkpoint")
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
        semantic_reuse = None
        if resume_receipt is not None:
            if delivery["schema_version"] != 2 or delivery["modes"]["benchmark_scope"] != "joint":
                raise PublishError("staged benchmark review requires a joint version2 delivery")
            path, previous = _staged_receipt(campaign, repo=repo, spec=spec, commit=commit, reference=reference, receipt_path=resume_receipt)
            if previous.get("deadline_utc"):
                original_deadline = dt.datetime.fromisoformat(previous["deadline_utc"])
                end = min(end, original_deadline) if end else original_deadline
                if remaining() <= 15:
                    raise PublishError("staged qualification deadline lacks cleanup reserve")
            if previous.get("awaiting") == "benchmark":
                return _resume_benchmark_review(campaign, repo=repo, spec=spec, commit=commit, reference=reference,
                    receipt_path=resume_receipt, review_path=benchmark_review_path, deadline=end)
            required = {"verify-source-before", "verify-source-after-collection"} | {f"{mode}/infer" for mode in modes}
            if previous.get("awaiting") != "semantic" or not required.issubset(previous["commands"]):
                raise PublishError("staged semantic collection lacks before/after source verification")
            if not review_path:
                raise PublishError("staged semantic collection requires full mode review file")
            semantic_reuse = (path, previous)
        output = state.campaign_dir(name) / "delivery-qualification" / f"{commit[:12]}-{time.time_ns()}"
        output.mkdir(parents=True)
        receipt = {"schema": "enginetailor.target_delivery_qualification.v1", "status": "failed",
                   "target_commit": commit, "target_branch": campaign.target_branch,
                   "source_commit": spec["source_commit"], "delivery_source_commit": spec["delivery_source_commit"],
                   "reference_receipt_sha256": digest(receipt_path), "created_at": state.utcnow(),
                   "commands": {}, "artifacts": {}}
        receipt["qualifier_sha256"] = digest(Path(__file__))
        if semantic_reuse:
            receipt["reused_semantic_collection"] = {"receipt": semantic_reuse[0].relative_to(repo.resolve()).as_posix(),
                                                     "receipt_sha256": digest(semantic_reuse[0])}
        if modes != [None]:
            receipt["modes"] = {"default": delivery["modes"]["default"], "required": modes,
                                "benchmark_scope": delivery["modes"]["benchmark_scope"], "completed": []}
        if end:
            receipt["deadline_utc"] = end.astimezone(dt.timezone.utc).isoformat()
        try:
            with tempfile.TemporaryDirectory(prefix="enginetailor-delivery-check-") as tmp:
                checkout = Path(tmp) / "target"
                if _git(repo, "worktree", "add", "--detach", str(checkout), commit).returncode:
                    raise PublishError("cannot create exact target qualification checkout")
                try:
                    def run(action, extra=(), mode=None, label=None):
                        # Leave the existing termination grace inside the absolute
                        # deadline. No new command starts in that cleanup reserve.
                        command_timeout = min(timeout, remaining() - 15)
                        if command_timeout <= 0:
                            raise PublishError("qualification deadline lacks command and cleanup time")
                        argv = [sys.executable, "run.py", action, "--snapshot", str(snapshot), *map(str, extra)]
                        key = label or (f"{mode}/{action}" if mode is not None else action)
                        folder = output / mode if mode is not None else output
                        folder.mkdir(exist_ok=True)
                        if mode is not None:
                            argv += ["--mode", mode, "--auxiliary-snapshot", str(auxiliary_snapshot)]
                        env = dict(os.environ)
                        env["ENGINETAILOR_TARGET_EVIDENCE_DIR"] = str(folder / "benchmark")
                        log_path = folder / f"{label or action}.log"
                        with log_path.open("w") as log:
                            process = subprocess.Popen(argv, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            receipt["commands"][key] = {"argv": argv, "pid":process.pid,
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
                                receipt["commands"][key].update(returncode=process.returncode,
                                    timed_out=True, finished_at=state.utcnow())
                                raise
                        text = log_path.read_text()
                        receipt["commands"][key].update(returncode=code,finished_at=state.utcnow())
                        if code:
                            raise PublishError(f"target {key} failed; see {folder / (action + '.log')}")
                        if action in delivery["validators"] and not any(line.startswith(delivery["validators"][action]) for line in text.splitlines()):
                            raise PublishError(f"target {action} lacks the required success record")
                        return text
                    run("verify-source", label="verify-source-before" if modes != [None] else None)
                    if "prepare" in delivery["commands"]:
                        print(f"qualifying {commit[:12]}: CPU native preparation", flush=True)
                        run("prepare")
                    review = json.loads(Path(review_path).read_text()) if review_path else None
                    def collect_answers(mode):
                        folder = output / mode if mode is not None else output
                        folder.mkdir(exist_ok=True)
                        print(f"qualifying {commit[:12]}: {mode or 'default'} real-question inference", flush=True)
                        if semantic_reuse:
                            old_folder = semantic_reuse[0].parent / mode
                            for filename in ("answers.json", "infer.log"):
                                shutil.copyfile(old_folder / filename, folder / filename)
                            receipt["commands"][f"{mode}/infer"] = semantic_reuse[1]["commands"][f"{mode}/infer"]
                        else:
                            run("infer", ("--questions", reference / "suite.json", "--output", folder / "answers.json"), mode=mode)
                        candidate = json.loads((folder / "answers.json").read_text())
                        if mode is not None and candidate.get("mode") != mode:
                            raise PublishError("public inference did not bind the requested mode")
                        mode_review = review.get("modes", {}).get(mode) if mode is not None and review else review
                        semantic = semantic_review(reference, candidate, mode_review,
                            require_recorded_review=mode is not None, target_commit=commit, mode=mode,
                            answers_sha256=digest(folder / "answers.json"))
                        (folder / "semantic-review.json").write_bytes(_canonical_json(semantic))
                        return semantic["status"]

                    if modes != [None]:
                        pending = [mode for mode in modes if collect_answers(mode) != "PASS"]
                        if pending:
                            if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                                raise PublishError("target source changed during semantic collection")
                            if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                                raise PublishError("target branch moved during semantic collection")
                            run("verify-source", label="verify-source-after-collection")
                            receipt.update(status="review_required", awaiting="semantic")
                            raise PublishError(f"every public mode needs recorded full-answer agent review bound to pairs_sha256; resume staged receipt: {output / 'receipt.json'}; pending: {pending}")
                    for mode in modes:
                        actions = ("check", "gate", "control", "bench")
                        if mode is not None and delivery["modes"]["benchmark_scope"] == "joint":
                            actions = ("check", "gate", "control")
                        for action in actions:
                            print(f"qualifying {commit[:12]}: {mode or 'default'} {action}", flush=True)
                            run(action, mode=mode)
                        if mode is None:
                            if collect_answers(mode) != "PASS":
                                raise PublishError(f"changed answers need agent review bound to pairs_sha256; evidence: {output}")
                        else:
                            receipt["modes"]["completed"].append(mode)
                    if modes != [None] and delivery["modes"]["benchmark_scope"] == "joint":
                        text = run("bench", mode=delivery["modes"]["default"])
                        records = [json.loads(line[len("MODE_BENCHMARK_JSON "):]) for line in text.splitlines()
                                   if line.startswith("MODE_BENCHMARK_JSON ")]
                        if len(records) != 1 or records[0].get("status") != "PASS" or records[0].get("modes") != modes:
                            raise PublishError("joint benchmark must explicitly bind every advertised mode")
                        receipt["modes"]["joint_benchmark"] = records[0]
                        if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                            raise PublishError("target source changed during joint benchmark")
                        if _git(repo, "rev-parse", campaign.target_branch).stdout.strip() != commit:
                            raise PublishError("target branch moved during joint benchmark")
                        run("verify-source", label="verify-source-after")
                        benchmark = benchmark_review(reference, output / delivery["modes"]["default"] / "benchmark",
                            records[0], target_commit=commit, modes=modes,
                            review=json.loads(Path(benchmark_review_path).read_text()) if benchmark_review_path else None)
                        (output / "benchmark-review.json").write_bytes(_canonical_json(benchmark))
                        if benchmark["status"] != "PASS":
                            receipt.update(status="review_required", awaiting="benchmark")
                            raise PublishError(f"all benchmark outputs require full recorded review; resume this staged receipt after review: {output / 'receipt.json'}")
                        receipt["benchmark_review"] = {"path": "benchmark-review.json", "sha256": digest(output / "benchmark-review.json")}
                    if _git(checkout, "diff", "--exit-code", "HEAD", "--", ".").returncode:
                        raise PublishError("target source changed during qualification")
                    if modes == [None]:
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
            receipt["artifacts"] = {p.relative_to(output).as_posix(): digest(p)
                                    for p in sorted(output.rglob("*")) if p.is_file()}
            (output / "receipt.json").write_bytes(_canonical_json(receipt))
            if receipt["status"] == "review_required" and remaining() > 0:
                campaign.promotion["pending_hardware_review"] = {
                    "receipt": (output / "receipt.json").resolve().relative_to(repo.resolve()).as_posix(),
                    "receipt_sha256": digest(output / "receipt.json"), "target_commit": commit}
                state.save(campaign)
        return _register_receipt(campaign, repo, spec, commit, output / "receipt.json", receipt)
