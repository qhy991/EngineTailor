"""End an authorized continuation's source budget while preserving delivery time.

Only the committed source cutoff is authority. A fresh exact-tip read-only
qualification must already be independently green and archived. This records
stopped_incomplete, never scientific closure or hardware-qualified delivery.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from . import collect, continuation, coverage, events, lifecycle, merge, promotion, state


class SearchFinalizeError(ValueError):
    pass


def validate(st, qualification_slug, evidence_paths, *, repo, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if not ((st.substrate_kind == "qualified_continuation" and st.continuations)
            or (st.substrate_kind == "existing_target" and st.original_window)):
        raise SearchFinalizeError("source reserve requires a committed owner-authorized window")
    lifecycle.validate_state(st, repo=repo)
    epoch = st.continuations[-1] if st.continuations else st.original_window
    cutoff = continuation._parse(epoch["source_search_cutoff_utc"])
    start, end = st.wall_window()
    if not start < cutoff < end or (end - cutoff).total_seconds() < 90 * 60:
        raise SearchFinalizeError("committed source cutoff lacks the required final reserve")
    if not cutoff <= now < end:
        raise SearchFinalizeError("source cutoff has not arrived or the hard deadline expired")
    if st.status not in {"running", "replan_required"} or st.running_tasks():
        raise SearchFinalizeError("source finalization requires a live quiescent campaign")
    if any(not task.get("merge", {}).get("archived") for task in st.tasks.values()):
        raise SearchFinalizeError("every task must be durably archived before source finalization")
    head = promotion._integration_head(st, repo)
    task = promotion._qualification_task(st, qualification_slug, head)
    archive = continuation._path(f"runs/{qualification_slug}")
    archived_result = continuation._committed(repo, "main", archive + "/RESULT.md")
    report_path = repo / archive / "RESULT.md"
    if report_path.is_symlink() or report_path.read_bytes() != archived_result:
        raise SearchFinalizeError("qualification report must be committed unchanged on main")
    # supervisor persists a compact result, not collect's front_matter object.
    # The immutable main archive owns the explicit qualification marker; bind
    # its parsed result back to all compact result fields and verified exact tip.
    report = collect.collect(report_path)
    front_matter = report["front_matter"]
    if collect._to_bool(front_matter.get("successful_source_qualification", "")) is not True:
        raise SearchFinalizeError("task must explicitly record successful final source qualification")
    compact = task["result"]
    if (front_matter.get("slug") != qualification_slug
            or front_matter.get("candidate_commit") != head
            or compact.get("candidate_commit") != head
            or report["gate"] != compact.get("gate") or report["gate"] != "PASS"
            or report["verdict"] != compact.get("verdict") or report["verdict"] != "STOP"
            or report["default_on"] is not False
            or report["task_done_slug"] != qualification_slug):
        raise SearchFinalizeError("committed qualification report does not bind compact result, final marker and exact tip")
    meta = continuation._committed(repo, "main", archive + "/META.md")
    if f"- base:        {head}" not in meta.decode() or f"- head:        {head}" not in meta.decode():
        raise SearchFinalizeError("committed qualification archive does not bind exact source")
    if continuation._committed(repo, "main", archive + "/diff.patch").strip():
        raise SearchFinalizeError("read-only qualification archive has a source delta")
    if not evidence_paths:
        raise SearchFinalizeError("committed manager closeout evidence is required")
    evidence = {}
    for raw in evidence_paths:
        path = (repo / raw).resolve()
        if not path.is_relative_to(repo.resolve()) or not path.is_file() or path.is_symlink():
            raise SearchFinalizeError("closeout evidence must be a repository file")
        relative = path.relative_to(repo.resolve()).as_posix()
        if continuation._committed(repo, "main", relative) != path.read_bytes():
            raise SearchFinalizeError("closeout evidence must be committed unchanged on main")
        evidence[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    for relative in ("orchestrate/campaign/search_finalize.py", "orchestrate/campaign/cli.py"):
        if continuation._committed(repo, "main", relative) != (repo / relative).read_bytes():
            raise SearchFinalizeError("finalization tooling must be committed unchanged on main")
    summary = coverage.summarize(st)
    return {"schema_version": 1, "campaign": st.name, "stage": epoch["stage"],
        "source_search_cutoff_utc": epoch["source_search_cutoff_utc"],
        "hard_deadline_utc": epoch["deadline_utc"],
        "finalized_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior_status": st.status, "status": "stopped_incomplete",
        "integration_commit": head, "qualification_task": qualification_slug,
        "qualification_report_sha256": hashlib.sha256(archived_result).hexdigest(),
        "qualification_archive_meta_sha256": hashlib.sha256(meta).hexdigest(),
        "counters": dict(st.counters), "manager_evidence_sha256": evidence,
        "directions_unresolved": summary["directions_unresolved"],
        "memory_unresolved": summary["memory_unresolved"],
        "scientific_completion": False, "public_delivery_qualified": False,
        "clock_source_defaults_and_search_dispositions_changed": False}


def finalize(name, qualification_slug, evidence_paths, *, repo, dry_run=False, now=None):
    with state.campaign_lock(name), merge._merge_lock():
        st = state.load(name)
        plan = validate(st, qualification_slug, evidence_paths, repo=repo, now=now)
        if dry_run:
            return {**plan, "dry_run": True}
        folder = state.campaign_dir(name) / "source-search-closeout"
        folder.mkdir(exist_ok=True)
        output = folder / (plan["stage"] + "-" + plan["integration_commit"][:12] + ".json")
        with output.open("x") as stream:
            json.dump(plan, stream, sort_keys=True, indent=2)
            stream.write("\n")
        st.status = "stopped_incomplete"
        state.save(st)
        relative = output.relative_to(repo.resolve()).as_posix()
        events.append(name, events.make_event(type="stopped", slug="-", verdict="UNKNOWN",
            summary="Committed source-search cutoff reached; fresh exact-tip qualification green and all tasks archived. Search stopped_incomplete; original clock, counters and unresolved coverage preserved. Public delivery remains required within the hard deadline.",
            artifacts=[relative, *plan["manager_evidence_sha256"]]))
        return {**plan, "receipt": relative, "receipt_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
