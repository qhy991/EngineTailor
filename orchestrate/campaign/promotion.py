"""Promote one fully-qualified target campaign tip to ``main``.

Experiment WINs accumulate on the campaign integration branch. Promotion is a
separate authority boundary: it requires a read-only final qualification task
whose independently verified base is exactly the current integration tip.
Only the delta after the pinned substrate or existing target is applied to
``main``; the projection deletions that make ``base`` small can therefore never
replay onto the canonical integration branch.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from . import lifecycle
from . import merge as _merge
from . import state as _state


class PromotionError(RuntimeError):
    """A target promotion invariant failed."""


_PROMOTABLE_CAMPAIGN_STATES = {"complete", "complete_with_skips", "stopped_incomplete"}


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
    input_data: bytes | str | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_data,
        capture_output=True,
        text=text,
        check=False,
    )


def _integration_head(state: Any, repo: Path) -> str:
    lifecycle.validate_state(state, repo=repo)
    return lifecycle.resolve_commit(repo, f"refs/heads/{state.integration_branch}")


def _qualification_task(state: Any, slug: str, integration_head: str) -> dict:
    task = state.tasks.get(slug)
    if not isinstance(task, dict):
        raise PromotionError(f"unknown qualification task {slug!r}")
    if task.get("change_class") != "measurement":
        raise PromotionError("final qualification must be a read-only measurement task")
    if task.get("integration_policy") != "archive_only":
        raise PromotionError("final qualification must use integration_policy=archive_only")
    if task.get("base_commit") != integration_head:
        raise PromotionError(
            "qualification task did not start from the current integration tip: "
            f"{str(task.get('base_commit', ''))[:12]} != {integration_head[:12]}"
        )
    verification = task.get("verify")
    if not isinstance(verification, dict) or verification.get("green") is not True:
        raise PromotionError("qualification task lacks independent green verification")
    candidate = task.get("candidate_commit")
    if candidate != integration_head:
        raise PromotionError(
            "final qualification candidate is not the exact integration tip"
        )
    if verification.get("candidate_commit") != candidate:
        raise PromotionError("qualification verification does not bind its candidate")
    result = task.get("result")
    if not isinstance(result, dict) or str(result.get("gate", "")).upper() != "PASS":
        raise PromotionError("qualification task did not record gate PASS")
    merge_record = task.get("merge")
    if (
        not isinstance(merge_record, dict)
        or merge_record.get("archived") is not True
        or merge_record.get("action") != "archive"
    ):
        raise PromotionError("qualification task has no durable archive")
    return task


def validate(state: Any, qualification_slug: str, *, repo: Path) -> dict[str, Any]:
    """Return the immutable promotion plan after checking every authority edge."""

    if state.lifecycle_policy_version < 1:
        raise PromotionError("legacy main-based campaigns cannot use target promotion")
    if state.status not in _PROMOTABLE_CAMPAIGN_STATES:
        raise PromotionError(
            "campaign must be terminal before promotion "
            f"(got {state.status!r})"
        )
    if state.running_tasks():
        raise PromotionError("campaign still has active tasks")
    target = state.target_identity
    missing = [key for key in ("id", "model", "hardware", "workload") if not target.get(key)]
    if missing:
        raise PromotionError("campaign target identity is incomplete: " + ", ".join(missing))
    head = _integration_head(state, repo)
    _qualification_task(state, qualification_slug, head)
    ancestry = _git(
        repo,
        "merge-base",
        "--is-ancestor",
        state.substrate_commit,
        head,
    )
    if ancestry.returncode != 0:
        raise PromotionError("integration tip no longer descends from pinned substrate")
    changed = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        f"{state.substrate_commit}..{head}",
        "--",
    )
    if changed.returncode != 0:
        raise PromotionError("cannot enumerate target source delta")
    paths = [line for line in changed.stdout.splitlines() if line]
    blocked = [
        path
        for path in paths
        if path == "runs"
        or path.startswith("runs/")
        or path == "campaigns"
        or path.startswith("campaigns/")
        or path in {"RESULT.md", "EXPERIENCE.md"}
        or path.startswith("evidence/")
    ]
    if blocked:
        raise PromotionError(
            "integration lane contains control/evidence paths: " + ", ".join(blocked[:8])
        )
    if str(getattr(state, "substrate_kind", "projection")) in {"existing_target", "qualified_continuation"}:
        # _integration_head validated this exact seed's reachability from main.
        # Existing targets already contain main source, not projection deletions.
        origin = state.substrate_commit
    else:
        receipt = lifecycle.verify_substrate(repo, state.substrate_commit)
        origin = str(receipt["source_commit"])
    main_changes = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        f"{origin}..main",
        "--",
    )
    if main_changes.returncode != 0:
        raise PromotionError("cannot inspect committed main drift since substrate build")
    drifted = [line for line in main_changes.stdout.splitlines() if line]
    overlaps = sorted(
        path
        for path in drifted
        if any(_merge._paths_overlap(path, target_path) for target_path in paths)
    )
    if overlaps:
        raise PromotionError(
            "main changed qualified target paths after substrate creation; "
            "rebase and requalify: "
            + ", ".join(overlaps[:8])
        )
    return {
        "search_outcome": state.status,
        "target_id": target["id"],
        "substrate_commit": state.substrate_commit,
        "substrate_source_commit": origin,
        "integration_branch": state.integration_branch,
        "integration_commit": head,
        "target_branch": state.target_branch,
        "qualification_task": qualification_slug,
        "changed_paths": paths,
    }


def _apply_delta(repo: Path, plan: dict[str, Any], campaign: str) -> str:
    changed_paths = list(plan["changed_paths"])
    if not changed_paths:
        raise PromotionError("qualified campaign has no target source delta to promote")
    ready, reason = _merge._main_ready(
        campaign,
        touched_paths=tuple(changed_paths),
    )
    if not ready:
        raise PromotionError(reason)
    staged = _git(repo, "diff", "--cached", "--quiet")
    if staged.returncode not in {0, 1}:
        raise PromotionError("cannot inspect the main index")
    if staged.returncode == 1:
        raise PromotionError("main has staged owner changes; promotion requires a clean index")

    patch = _git(
        repo,
        "--literal-pathspecs",
        "diff",
        "--binary",
        "--full-index",
        plan["substrate_source_commit"],
        plan["integration_commit"],
        "--",
        *changed_paths,
        text=False,
    )
    if patch.returncode != 0:
        raise PromotionError("cannot materialize target source delta")
    applied = _git(
        repo,
        "apply",
        "--index",
        "--3way",
        "-",
        text=False,
        input_data=patch.stdout,
    )
    if applied.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        detail = (applied.stderr or applied.stdout).decode(errors="replace")[:300]
        raise PromotionError(f"target delta conflicts with main: {detail}")
    actual = _git(repo, "diff", "--cached", "--name-only", "--no-renames")
    actual_paths = {line for line in actual.stdout.splitlines() if line}
    unexpected = actual_paths - set(changed_paths)
    if actual.returncode != 0 or unexpected:
        _git(repo, "reset", "--merge", "HEAD")
        raise PromotionError(
            "promotion staged paths outside the qualified delta: "
            + ", ".join(sorted(unexpected)[:8])
        )
    exact = _git(
        repo,
        "--literal-pathspecs",
        "diff",
        "--cached",
        "--quiet",
        plan["integration_commit"],
        "--",
        *changed_paths,
    )
    if exact.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        if exact.returncode == 1:
            raise PromotionError(
                "promotion index does not exactly match the qualified integration tip"
            )
        raise PromotionError("cannot verify the staged qualified target delta")
    committed = _git(
        repo,
        "commit",
        "-m",
        f"target({plan['target_id']}): promote campaign {campaign}",
    )
    if committed.returncode != 0:
        _git(repo, "reset", "--merge", "HEAD")
        detail = (committed.stderr or committed.stdout).strip()[:300]
        raise PromotionError(f"cannot commit target promotion: {detail}")
    return lifecycle.resolve_commit(repo, "HEAD")


def _refresh_base(repo: Path) -> str:
    script = repo / "scripts" / "make_base.sh"
    result = subprocess.run(
        ["bash", str(script)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-500:]
        raise PromotionError(f"main promotion succeeded but base refresh failed: {detail}")
    return lifecycle.resolve_commit(repo, "refs/heads/base")


def promote(
    name: str,
    qualification_slug: str,
    *,
    repo: Path,
    dry_run: bool = False,
    refresh_base: bool = True,
) -> dict[str, Any]:
    """Promote a qualified integration tip and refresh the minimal substrate."""

    with _state.campaign_lock(name):
        state = _state.load(name)
        plan = validate(state, qualification_slug, repo=repo)
        if dry_run:
            return {**plan, "dry_run": True}
        with _merge._merge_lock():
            # Re-load under the global source lock so neither campaign state nor
            # destination refs can move between validation and application.
            state = _state.load(name)
            plan = validate(state, qualification_slug, repo=repo)
            main_commit = _apply_delta(repo, plan, name)
            smoke = subprocess.run(
                [sys.executable, "-m", "enginetailor.smoke"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if smoke.returncode != 0:
                rollback = _merge._revert_exact_commit(repo, main_commit)
                raise PromotionError(f"post-promotion smoke failed; {rollback}")
            try:
                base_commit = _refresh_base(repo) if refresh_base else ""
            except PromotionError:
                state.promotion = {
                    "status": "promoted_base_refresh_failed",
                    "promoted_utc": _state.utcnow(),
                    "qualification_task": qualification_slug,
                    "integration_commit": plan["integration_commit"],
                    "main_commit": main_commit,
                    "base_commit": "",
                    "target_branch": state.target_branch,
                    "publication_status": "blocked",
                }
                _state.save(state)
                raise
            state.promotion = {
                "status": "promoted",
                "promoted_utc": _state.utcnow(),
                "qualification_task": qualification_slug,
                "integration_commit": plan["integration_commit"],
                "main_commit": main_commit,
                "base_commit": base_commit,
                "target_branch": state.target_branch,
                "publication_status": "pending",
                "search_outcome": state.status,
            }
            _state.save(state)
        return {
            **plan,
            "main_commit": main_commit,
            "base_commit": base_commit,
            "publication_status": "pending",
            "dry_run": False,
        }
