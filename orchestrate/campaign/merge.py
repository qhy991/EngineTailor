"""Deterministic auto-merge — the human is NOT in the merge path (TASK §3b).

``decide()`` maps a collected RESULT to one of merge / archive-only / escalate
per the §3b policy table.  ``merge()`` runs the mechanics only after
``verify.sh`` is ALL GREEN:

    snapshot archive against task base -> global flock -> artifact preflight
      -> sanitized source-only squash from task/<slug> to its campaign lane
      -> post-merge target smoke (registered smoke_module, target interpreter)
         -> on smoke fail: git revert + escalate
      -> on success: archive + main EXPERIENCE/run-index provenance commit,
         kill session

The compatibility-named flock (``/tmp/enginetailor-main-merge.lock``) serializes source
integration and provenance writes across campaigns. Conflicts and post-merge
smoke failures ESCALATE (event) — never force.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import cleanup, commit_pin, events, handoff, lifecycle
from . import state as _state

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

REPO = _state.REPO
MERGE_LOCK = "/tmp/enginetailor-main-merge.lock"
ARCHIVE = REPO / "orchestrate" / "archive.sh"
# Paths a source-integration destination must never receive; stripped from the
# source squash after merge.
ARCHIVE_ONLY_PATHS = ("RESULT.md", "evidence")
# Orchestrator-owned ledger: main tracks it, merge.py appends the canonical
# line after archive. Worker edits (or false-archive residue collisions) must
# never enter the squash — keep ours / restore HEAD, do not treat as
# "main unexpectedly tracks archive-only" (unlike ARCHIVE_ONLY_PATHS).
SQUASH_OURS_PATHS = ("EXPERIENCE.md",)
# Navigation index over the archived runs. CI enforces it with
# ``build_run_index.py --check``, so the provenance commit that adds a run must
# also carry the regenerated index — there is no second index authority.
RUN_INDEX = "runs/INDEX.md"
RUN_INDEX_GENERATOR = "scripts/build_run_index.py"


# ---------------------------------------------------------------- policy
def _measured_win(summary: dict[str, Any], min_e2e_gain: float) -> tuple[bool, str]:
    """Recompute the WIN bar from recorded measurements.

    Workers may report either a relative A/B bar or an explicit absolute SLA.
    The worker's ``win_bar_met`` boolean is never sufficient on its own.
    """
    metric = summary.get("metric_delta") or {}
    after = metric.get("after")
    direction = str(metric.get("direction") or "lower").lower()
    if direction not in ("lower", "higher"):
        return False, f"unknown metric_direction={direction!r}"
    if after is None:
        return False, "metric_after missing"

    target = summary.get("sla_target")
    if target is not None:
        met = after <= target if direction == "lower" else after >= target
        return met, (
            f"SLA {'met' if met else 'missed'}: after={after:g}, "
            f"target={target:g}, direction={direction}"
        )

    before = metric.get("before")
    if before is None or before == 0:
        return False, "metric_before missing or zero"
    gain = ((before - after) if direction == "lower" else (after - before)) / abs(before)
    return gain >= min_e2e_gain, (
        f"measured gain={gain:.3%}, required={min_e2e_gain:.3%}, "
        f"direction={direction}"
    )


def decide(
    summary: dict[str, Any],
    verify_green: bool,
    min_e2e_gain: float = 0.05,
) -> dict[str, str]:
    """Return {'action': merge|archive|escalate|reject, 'reason': ...} per §3b.

    ``summary`` is a collect.collect() dict; ``verify_green`` is the verify.sh
    outcome.  Merge is only ever proposed when verify is green.
    """
    verdict = summary.get("verdict", "UNKNOWN")
    gate = summary.get("gate", "n/a")
    has_reg = summary.get("has_regression", False)

    if not summary.get("present"):
        return {"action": "escalate", "reason": "no RESULT.md to collect"}

    if summary.get("task_done") is not True:
        return {"action": "wait", "reason": "RESULT.md exists but TASK-DONE is missing"}

    if verdict == "FAIL" or gate == "FAIL":
        return {"action": "archive", "reason": "FAIL / gate red — no merge"}

    if not verify_green:
        return {"action": "archive", "reason": "verify not green — no merge"}

    if verdict == "WIN":
        default_on = summary.get("default_on")
        win_bar = summary.get("win_bar_met")
        # A WIN must EXPLICITLY assert it flipped the tip default AND cleared
        # the win bar (§3b: "WIN claimed but missing paired A/B or win bar →
        # STOP / evidence-insufficient; no merge"). Missing (None) is not a
        # merge — the worker must state it.
        if default_on is not True:
            return {"action": "archive", "reason": "WIN without default_on=true — evidence-insufficient / really ENABLE"}
        if win_bar is not True:
            return {"action": "archive", "reason": "WIN without win_bar_met=true — evidence-insufficient (need paired A/B)"}
        if gate != "PASS":
            return {"action": "archive", "reason": "WIN needs worker-recorded gate PASS"}
        if summary.get("metric_level") not in ("L2", "L3"):
            return {"action": "archive", "reason": "default-ON WIN needs L2/L3 guardrail evidence"}
        if has_reg:
            return {"action": "escalate", "reason": "WIN but guardrail regression flagged"}
        measured, detail = _measured_win(summary, min_e2e_gain)
        if not measured:
            return {"action": "archive", "reason": f"WIN bar not independently reproduced: {detail}"}
        return {"action": "merge", "reason": f"WIN + default_on + no regression; {detail}"}

    if verdict == "ENABLE":
        # Honor an independent green verify when the worker omitted top-level
        # ``gate:`` (often writing ``gate_flag_on: PASS`` instead). Collector
        # already maps those aliases; this is the last-resort recovery so a
        # verify-green ENABLE is not archived over a front-matter near-miss.
        if gate != "PASS":
            if verify_green and gate == "n/a":
                gate = "PASS"
            else:
                return {"action": "archive", "reason": "ENABLE needs gate PASS"}
        if has_reg:
            return {"action": "archive", "reason": "ENABLE but tip regression beyond noise"}
        if summary.get("strategic_merge") is not True:
            return {"action": "archive", "reason": "ENABLE without strategic_merge=true"}
        return {"action": "merge", "reason": "ENABLE + gate PASS + no regression + strategic substrate"}

    if verdict == "STOP":
        return {"action": "archive", "reason": "STOP — tip defaults unchanged; archive only"}

    return {"action": "archive", "reason": f"verdict={verdict} — conservative archive"}


def _respect_integration_policy(decision: dict[str, str], task: dict) -> dict[str, str]:
    """Apply the task's mutation authority after the result-based decision."""

    if task.get("task_intent") == "exploration":
        return {"action": "archive", "reason": "exploration is evidence only; submit a separate evaluation task"}
    policy = str(task.get("integration_policy", ""))
    if not policy or policy == "automated" or decision.get("action") != "merge":
        return decision
    adjusted = dict(decision)
    if policy == "archive_only":
        adjusted.update(
            action="archive",
            reason="task integration_policy=archive_only; evidence only",
        )
        return adjusted
    if policy == "external_commit":
        adjusted.update(
            action="archive",
            reason="task integration_policy=external_commit; verified external target commit, evidence archived",
        )
        return adjusted
    adjusted.update(
        action="escalate",
        reason=f"task integration_policy={policy!r} forbids automated integration",
    )
    return adjusted


def decide_for_task(summary, verify_green, task, min_e2e_gain=0.05):
    """Interpret one task's gain; every registered gate uses the same policy."""
    return decide(summary, verify_green, min_e2e_gain)


# ------------------------------------------------------------- mechanics
@contextlib.contextmanager
def _merge_lock():
    if fcntl is None:
        yield
        return
    f = open(MERGE_LOCK, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _git(*args, cwd=None):
    if cwd is None:
        cwd = REPO
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True
    )


def _archive(
    slug: str,
    root: Path | None = None,
    *,
    base_commit: str | None = None,
    candidate_commit: str | None = None,
) -> tuple[bool, str]:
    if not ARCHIVE.exists():
        return False, "archive.sh missing"
    env = dict(os.environ)
    if root is not None:
        env["ENGINETAILOR_ARCHIVE_ROOT"] = str(root)
    if base_commit is not None:
        env["ENGINETAILOR_ARCHIVE_BASE_COMMIT"] = base_commit
    if candidate_commit is not None:
        env["ENGINETAILOR_ARCHIVE_CANDIDATE_COMMIT"] = candidate_commit
    r = subprocess.run(
        ["bash", str(ARCHIVE), slug], env=env, capture_output=True, text=True
    )
    ok = r.returncode == 0 or "already archived" in (r.stdout + r.stderr)
    return ok, (r.stdout + r.stderr).strip()[-400:]


def _run_index_inputs_clean(slug: str) -> tuple[bool, str]:
    """Refuse to render the run index out of ambient owner state.

    The generator reads the Git-tracked run paths and the working-tree text of
    the run documents, so an unrelated staged run, a locally edited archived
    RESULT/META, a dirty ``runs/INDEX.md``, or a locally modified generator
    would silently decide the content of this campaign's provenance commit.
    Those are genuinely overlapping inputs: fail closed instead of guessing,
    and leave the owner's work untouched. Untracked files elsewhere under
    ``runs/`` are invisible to ``git ls-files`` and stay allowed.
    """
    owned = f"runs/{slug}"
    for args in (
        ("diff", "--name-only", "--no-renames"),
        ("diff", "--cached", "--name-only", "--no-renames"),
    ):
        paths, error = _git_paths(*args, "--", "runs", RUN_INDEX_GENERATOR)
        if paths is None:
            return False, f"cannot inspect run index inputs: {error}"
        foreign = sorted(path for path in paths if not _paths_overlap(path, owned))
        if foreign:
            return False, (
                "run index inputs carry uncommitted owner changes: "
                + ", ".join(foreign[:8])
            )
    return True, "run index inputs are clean"


def _regenerate_run_index() -> tuple[bool, str]:
    """Re-render ``runs/INDEX.md`` with the repository's own generator."""
    generator = REPO / RUN_INDEX_GENERATOR
    if not generator.exists():
        return False, f"{RUN_INDEX_GENERATOR} missing"
    result = subprocess.run(
        [sys.executable, str(generator)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, (
            "run index generation failed: "
            + (result.stdout + result.stderr).strip()[-300:]
        )
    return True, result.stdout.strip()[-200:]


def _commit_provenance(slug: str) -> tuple[bool, str]:
    """Commit this run archive, EXPERIENCE and the index, never ambient edits.

    ``scripts/build_run_index.py --check`` is a CI gate, so a run archived
    without its regenerated index is an incomplete provenance record that only
    a manual follow-up could repair. The generator lists Git-tracked run paths,
    hence the archive is staged *before* rendering. A dirty input, a generator
    failure or a commit failure all report failure without leaving a partial
    provenance commit behind.
    """
    paths = [f"runs/{slug}"]
    if (REPO / "EXPERIENCE.md").exists():
        paths.append("EXPERIENCE.md")
    clean, reason = _run_index_inputs_clean(slug)
    if not clean:
        return False, reason
    add = _git("add", "--", *paths)
    if add.returncode != 0:
        return False, add.stderr.strip()[-300:]
    rendered, index_log = _regenerate_run_index()
    if not rendered:
        return False, index_log
    paths.append(RUN_INDEX)
    commit = _git(
        "commit",
        "--only",
        "-m",
        f"archive: record campaign run {slug}",
        "--",
        *paths,
    )
    return commit.returncode == 0, (
        f"{index_log}\n" + (commit.stdout + commit.stderr).strip()
    ).strip()[-300:]


def _paths_overlap(left: str, right: str) -> bool:
    """Whether two repo-relative file/directory paths can overwrite each other."""
    left = left.rstrip("/")
    right = right.rstrip("/")
    return left == right or left.startswith(right + "/") or right.startswith(left + "/")


def _git_paths(*args: str, cwd=None) -> tuple[set[str] | None, str]:
    result = _git(*args, cwd=cwd)
    if result.returncode != 0:
        return None, result.stderr.strip()[:200]
    return {line for line in result.stdout.splitlines() if line}, ""


def _preflight_worker_artifacts(
    worktree: Path,
    branch: str,
    *,
    base_commit: str,
    candidate_commit: str,
) -> tuple[bool, str]:
    """Reject orchestrator-owned artifacts before the branch mutates main."""
    base_path = worktree / ".task-base"
    try:
        worker_base = base_path.read_text().strip()
    except OSError as exc:
        return False, f"cannot read worker .task-base: {exc}"
    if not worker_base or any(char.isspace() for char in worker_base):
        return False, "worker .task-base is empty or malformed"
    if worker_base != base_commit:
        return False, (
            f"worker .task-base {worker_base[:12]} does not match trusted "
            f"base_commit {base_commit[:12]}"
        )

    exists = _git("cat-file", "-e", f"{base_commit}^{{commit}}")
    if exists.returncode != 0:
        return False, f"trusted base_commit is not a commit: {base_commit[:40]}"
    branch_head = _git("rev-parse", "--verify", f"{branch}^{{commit}}")
    if branch_head.returncode != 0:
        return False, f"cannot resolve worker branch {branch}"
    if branch_head.stdout.strip() != candidate_commit:
        return False, (
            f"{branch} moved from pinned candidate_commit "
            f"{candidate_commit[:12]} to {branch_head.stdout.strip()[:12]}"
        )
    worktree_head = _git("rev-parse", "--verify", "HEAD", cwd=worktree)
    if (
        worktree_head.returncode != 0
        or worktree_head.stdout.strip() != candidate_commit
    ):
        return False, "worker HEAD moved from pinned candidate_commit"

    ancestor = _git(
        "merge-base", "--is-ancestor", base_commit, candidate_commit
    )
    if ancestor.returncode == 1:
        return False, (
            f"trusted base_commit {base_commit[:12]} is not an ancestor of "
            "candidate_commit"
        )
    if ancestor.returncode != 0:
        return False, f"cannot validate trusted base: {ancestor.stderr.strip()[:200]}"

    # The sanitized source integration strips archive-only paths (RESULT.md,
    # evidence/) and keeps ours for orchestrator-owned EXPERIENCE.md, so
    # committed copies of those are accepted here and removed / restored at
    # integration. runs/** are orchestrator-owned runtime artifacts that are
    # never allowed into source-integration history.
    changed = _git(
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        f"{base_commit}..{candidate_commit}",
        "--",
    )
    if changed.returncode != 0:
        return False, f"cannot inspect worker branch: {changed.stderr.strip()[:200]}"
    paths = {path for path in changed.stdout.split("\0") if path}

    blocked = sorted(
        path
        for path in paths
        if path == "runs" or path.startswith("runs/")
    )
    if blocked:
        return False, (
            "worker branch changes orchestrator-owned artifacts: "
            + ", ".join(blocked[:8])
        )
    archive_only = sorted(
        path
        for path in paths
        if path == "RESULT.md"
        or path == "evidence"
        or path.startswith("evidence/")
        or path in SQUASH_OURS_PATHS
    )
    if archive_only:
        return True, (
            "worker branch contains archive-only handoff artifacts that will "
            "be stripped from source integration: "
            + ", ".join(archive_only[:8])
        )
    return True, "worker branch contains no archive-only artifacts"


def _is_squash_auto_path(path: str) -> bool:
    """Paths merge may auto-resolve / strip during sanitized squash."""
    return (
        path in ARCHIVE_ONLY_PATHS
        or path in SQUASH_OURS_PATHS
        or path.startswith("evidence/")
    )


def _rollback_squash(*, cwd=None) -> None:
    """Best-effort rollback of a failed squash while preserving ambient work."""
    _git("reset", "--merge", "HEAD", cwd=cwd)


def _candidate_ancestor_state(branch: str, path: str, *, cwd=None) -> bool:
    """True when HEAD holds ``path`` exactly as a commit on ``branch`` left it.

    A sibling squash-merged separately can put the destination on a state the
    candidate's own history already passed through; the candidate's bytes then
    are the verified result, and the textual conflict is only squash ancestry.
    """
    ours = _git("rev-parse", "--verify", "-q", f"HEAD:{path}", cwd=cwd)
    base = _git("merge-base", "HEAD", branch, cwd=cwd)
    if ours.returncode != 0 or base.returncode != 0:
        return False
    commits = _git("rev-list", f"{base.stdout.strip()}..{branch}", "--", path, cwd=cwd)
    if commits.returncode != 0:
        return False
    for commit in commits.stdout.split():
        blob = _git("rev-parse", "--verify", "-q", f"{commit}:{path}", cwd=cwd)
        if blob.returncode == 0 and blob.stdout.strip() == ours.stdout.strip():
            return True
    return False


def _resolve_squash_auto_conflicts(branch: str, *, cwd=None) -> tuple[bool, str]:
    """Keep ours / drop archive-only on squash conflicts merge.py owns.

    ``git merge --squash`` conflicts on EXPERIENCE.md whenever the source
    destination's inherited ledger advanced (or a false-archive residue
    landed) while the worker also
    touched it. Workers must not rewrite the pin to "fix" that; merge.py
    appends the canonical line after archive. A source path conflicts only
    when the destination already holds one of the candidate's own earlier
    states of it; the candidate's bytes win there.
    """
    unmerged = _git(
        "diff", "--name-only", "--diff-filter=U", "--no-renames", cwd=cwd
    )
    if unmerged.returncode != 0:
        return False, unmerged.stderr.strip()[:200]
    conflicted = {line for line in unmerged.stdout.splitlines() if line}
    if not conflicted:
        return False, "squash failed without unmerged paths"
    source = {path for path in conflicted if not _is_squash_auto_path(path)}
    diverged = sorted(
        path for path in source if not _candidate_ancestor_state(branch, path, cwd=cwd)
    )
    if diverged:
        return False, "non-auto path conflict: " + ", ".join(diverged[:8])

    for path in sorted(conflicted):
        if path in source:
            taken = _git("checkout", "--theirs", "--", path, cwd=cwd)
            if taken.returncode != 0:
                return False, f"cannot take candidate {path}: {taken.stderr.strip()[:160]}"
            staged = _git("add", "--", path, cwd=cwd)
            if staged.returncode != 0:
                return False, f"cannot stage candidate {path}: {staged.stderr.strip()[:160]}"
            continue
        if path in SQUASH_OURS_PATHS:
            kept = _git("checkout", "--ours", "--", path, cwd=cwd)
            if kept.returncode != 0:
                return False, f"cannot keep ours for {path}: {kept.stderr.strip()[:160]}"
            staged = _git("add", "--", path, cwd=cwd)
            if staged.returncode != 0:
                return False, f"cannot stage ours for {path}: {staged.stderr.strip()[:160]}"
            continue
        removed = _git(
            "rm", "-r", "-f", "--ignore-unmatch", "--", path, cwd=cwd
        )
        if removed.returncode != 0:
            return False, (
                f"cannot drop archive-only conflict {path}: "
                + removed.stderr.strip()[:160]
            )

    still = _git(
        "diff", "--name-only", "--diff-filter=U", "--no-renames", cwd=cwd
    )
    leftover = {line for line in still.stdout.splitlines() if line}
    if leftover:
        return False, "unresolved after auto-resolve: " + ", ".join(sorted(leftover)[:8])
    return True, "auto-resolved squash conflicts: " + ", ".join(sorted(conflicted)[:8])


def _squash_worker_source(
    branch: str,
    message: str,
    *,
    cwd=None,
    destination_label: str = "main",
) -> tuple[bool, str]:
    """Integrate a verified branch without importing its raw run artifacts.

    Worker source is commit-pinned while RESULT/evidence stays outside that
    commit under the handoff contract. Archive first, squash the branch, remove
    archive-only paths from the prospective tree, then make one ordinary
    source-integration commit.
    """
    for path in ARCHIVE_ONLY_PATHS:
        tracked = _git("cat-file", "-e", f"HEAD:{path}", cwd=cwd)
        if tracked.returncode == 0:
            return False, (
                f"{destination_label} unexpectedly already tracks "
                f"archive-only path: {path}"
            )

    squash = _git("merge", "--squash", branch, cwd=cwd)
    if squash.returncode != 0:
        ok, detail = _resolve_squash_auto_conflicts(branch, cwd=cwd)
        if not ok:
            _rollback_squash(cwd=cwd)
            conflict = (squash.stdout + squash.stderr).strip()[:240]
            return False, f"source squash conflict: {conflict} ({detail})"

    # Drop worker ledger edits even on a clean squash (no conflict): merge.py
    # owns the post-archive EXPERIENCE append.
    for path in SQUASH_OURS_PATHS:
        if _git("cat-file", "-e", f"HEAD:{path}", cwd=cwd).returncode != 0:
            # Main does not track it yet — drop any worker-introduced copy.
            _git("rm", "-f", "--ignore-unmatch", "--", path, cwd=cwd)
            continue
        restored = _git("checkout", "HEAD", "--", path, cwd=cwd)
        if restored.returncode != 0:
            _rollback_squash(cwd=cwd)
            return False, (
                f"cannot restore orchestrator-owned {path} from HEAD: "
                + restored.stderr.strip()[:200]
            )

    remove = _git(
        "rm",
        "-r",
        "-f",
        "--ignore-unmatch",
        "--",
        *ARCHIVE_ONLY_PATHS,
        cwd=cwd,
    )
    if remove.returncode != 0:
        _rollback_squash(cwd=cwd)
        return False, (
            "cannot strip archive-only paths from source squash: "
            + remove.stderr.strip()[:200]
        )

    staged = _git(
        "diff", "--cached", "--name-only", "--no-renames", cwd=cwd
    )
    if staged.returncode != 0:
        _rollback_squash(cwd=cwd)
        return False, f"cannot inspect sanitized source squash: {staged.stderr.strip()[:200]}"
    source_paths = [
        line
        for line in staged.stdout.splitlines()
        if line and line not in SQUASH_OURS_PATHS
    ]
    if not source_paths:
        _rollback_squash(cwd=cwd)
        return False, "verified branch has no source/provenance change after artifact stripping"

    commit = _git("commit", "-m", message, cwd=cwd)
    if commit.returncode != 0:
        _rollback_squash(cwd=cwd)
        return False, (
            "cannot commit sanitized source squash: "
            + (commit.stdout + commit.stderr).strip()[:240]
        )
    return True, "sanitized source squash committed: " + ", ".join(source_paths[:8])


def _copy_archive(source: Path, destination: Path) -> tuple[bool, str]:
    """Copy a staged archive while containing destination races/errors."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
    except OSError as exc:
        return False, f"archive copy failed: {exc}"
    return True, "archive copied"


def _main_ready(
    campaign: str,
    *,
    incoming_ref: str | None = None,
    touched_paths: tuple[str, ...] = (),
) -> tuple[bool, str]:
    """Allow ambient owner work only when the campaign cannot overwrite it.

    Git itself supports a merge through unrelated tracked/untracked files.  We
    fail closed on path overlap with the incoming branch or provenance paths,
    while preserving non-overlapping owner artifacts in place.
    """
    cur = _git("rev-parse", "--abbrev-ref", "HEAD")
    if cur.returncode != 0 or cur.stdout.strip() != "main":
        return False, f"orchestrator repo must already be on main (got {cur.stdout.strip()!r})"
    ambient: set[str] = set()
    for command in (
        ("diff", "--name-only", "--no-renames"),
        ("diff", "--cached", "--name-only", "--no-renames"),
        ("ls-files", "--others", "--exclude-standard"),
    ):
        paths, error = _git_paths(*command)
        if paths is None:
            return False, f"cannot inspect main status: {error}"
        ambient.update(path for path in paths if not path.startswith("campaigns/"))

    incoming = set(touched_paths)
    if incoming_ref is not None:
        paths, error = _git_paths(
            "diff", "--name-only", "--no-renames", f"main...{incoming_ref}"
        )
        if paths is None:
            return False, f"cannot inspect incoming branch {incoming_ref}: {error}"
        incoming.update(paths)

    conflicts = sorted(
        path
        for path in ambient
        if any(_paths_overlap(path, target) for target in incoming)
    )
    if conflicts:
        return False, "main owner changes overlap campaign writes: " + ", ".join(conflicts[:8])
    if ambient:
        return True, f"main is ready; preserving {len(ambient)} non-overlapping owner paths"
    return True, "main is ready"


def _integration_ready(
    destination: Path,
    *,
    expected_branch: str,
    task_base: str,
) -> tuple[bool, str]:
    """Require a clean, forward-only target integration lane.

    Unlike the owner-controlled main checkout, the campaign integration
    worktree has no legitimate ambient edits. A task may have started from an
    older integration commit while a sibling merged; that is safe only when
    its pinned base remains an ancestor of the current destination head.
    """

    cur = _git("symbolic-ref", "--short", "HEAD", cwd=destination)
    if cur.returncode != 0 or cur.stdout.strip() != expected_branch:
        got = cur.stdout.strip() if cur.returncode == 0 else "DETACHED/INVALID"
        return False, (
            f"integration worktree must be on {expected_branch!r} "
            f"(got {got!r})"
        )
    status = _git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        cwd=destination,
    )
    if status.returncode != 0:
        return False, "cannot inspect integration worktree status"
    if status.stdout.strip():
        preview = ", ".join(line[3:] for line in status.stdout.splitlines()[:8])
        return False, f"integration worktree is dirty: {preview}"
    head = _git("rev-parse", "--verify", "HEAD^{commit}", cwd=destination)
    if head.returncode != 0:
        return False, "cannot resolve integration worktree HEAD"
    ancestry = _git(
        "merge-base",
        "--is-ancestor",
        task_base,
        head.stdout.strip(),
        cwd=destination,
    )
    if ancestry.returncode == 1:
        return False, (
            f"task base {task_base[:12]} is not an ancestor of current "
            f"integration head {head.stdout.strip()[:12]}"
        )
    if ancestry.returncode != 0:
        return False, "cannot prove integration lane ancestry"
    return True, f"integration lane {expected_branch} is clean and forward-only"


def _kill_session(session: str) -> None:
    with contextlib.suppress(Exception):
        subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)


def _revert_exact_commit(destination: Path, expected: str) -> str:
    """Revert one just-created integration commit without guessing at HEAD."""

    current = _git("rev-parse", "--verify", "HEAD^{commit}", cwd=destination)
    if current.returncode != 0 or current.stdout.strip() != expected:
        got = current.stdout.strip()[:12] if current.returncode == 0 else "unresolved"
        return f"automatic revert refused: destination moved to {got}"
    reverted = _git("revert", "--no-edit", expected, cwd=destination)
    if reverted.returncode == 0:
        return f"reverted {expected[:8]}"
    return "automatic revert FAILED: " + (
        reverted.stdout + reverted.stderr
    ).strip()[:160]


def _resolve_gate_config(worktree: Path) -> dict[str, Any]:
    from orchestrate.verify_config import resolve

    return resolve(worktree)


def _post_merge_smoke(task_worktree: Path, destination: Path) -> subprocess.CompletedProcess:
    """Run the merged target's registered smoke on the exact destination tree.

    Uses the module and interpreter independent verification used (verify.sh):
    the generic ``enginetailor.smoke`` imports torch-backed modules, and the
    supervisor's own interpreter has no target runtime, so on a Metal host the old
    check failed on every tree and reverted every verified merge.
    """
    try:
        module = _resolve_gate_config(task_worktree).get("smoke_module", "enginetailor.smoke")
    except (OSError, ValueError) as exc:
        return subprocess.CompletedProcess([], 1, "", f"cannot resolve the task smoke: {exc}")
    return run_smoke(module, destination)


def registered_smoke(repo: Path, task: dict) -> str:
    """Smoke module registered for the gate ``task`` was dispatched under.

    Tasks dispatched before task material was snapshotted keep the generic smoke.
    """
    if not task.get("task_material"):
        return "enginetailor.smoke"
    from orchestrate.gate_registry import capability

    from .experiment_protocol import dispatched_contract

    try:
        module = dispatched_contract(repo, task)["acceptance"]["gate_module"]
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read the dispatched gate: {exc}") from exc
    return capability(module).smoke_module


def run_smoke(module: str, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    """Run a smoke module under the target interpreter, as verify.sh does."""
    return subprocess.run(
        [os.environ.get("ENGINETAILOR_PYTHON") or sys.executable, "-m", module, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def merge(name: str, slug: str, verify_green: bool, dry_run: bool = False) -> dict:
    """Apply the §3b policy for one task. Returns an outcome dict; emits events."""
    st = _state.load(name)
    task = st.tasks.get(slug)
    if not task:
        raise RuntimeError(f"unknown task '{slug}' in campaign '{name}'")

    prior = task.get("merge") or {}
    if (task.get("status") == "archived" and prior.get("archived") is True
            and prior.get("action") in {"archive", "reject"}):
        # A terminal receipt survives cleanup of its task worktree. Replaying
        # that receipt must not reread a deleted checkout or count the result twice.
        return {"slug": slug, **prior, "already_archived": True}

    from . import collect as _collect

    wt = Path(task["worktree"])
    summary = _collect.collect(wt / "RESULT.md")
    dec = _respect_integration_policy(
        decide_for_task(
            summary,
            verify_green,
            task,
            min_e2e_gain=float(st.budget.get("min_e2e_gain", 0.05)),
        ),
        task,
    )
    action = dec["action"]
    branch = f"task/{slug}"

    def _event(type_, verdict, extra_summary, **kw):
        md = summary.get("metric_delta")
        events.append(
            name,
            events.make_event(
                type=type_,
                slug=slug,
                verdict=verdict,
                default_on=summary.get("default_on"),
                gate=summary.get("gate", "n/a"),
                metric_delta=md,
                summary=extra_summary,
                artifacts=[f"enginetailor-{slug}/RESULT.md", f"runs/{slug}/"],
                **kw,
            ),
        )

    material_ok, material_error = commit_pin.validate_task_material(task)
    if not material_ok:
        reason = f"task material validation failed: {material_error}"
        if dry_run:
            return {
                "slug": slug,
                "action": "escalate",
                "reason": reason,
                "dry_run": True,
            }
        return _merge_escalate(st, name, slug, summary, reason, _event)

    candidate_commit, pin_error = commit_pin.validate_candidate(task, slug)
    if candidate_commit is None:
        reason = f"commit pin validation failed: {pin_error}"
        if dry_run:
            return {
                "slug": slug,
                "action": "escalate",
                "reason": reason,
                "dry_run": True,
            }
        return _merge_escalate(st, name, slug, summary, reason, _event)

    if verify_green:
        verification = task.get("verify")
        if not isinstance(verification, dict):
            reason = "merge refused: no independent verification record"
        elif verification.get("green") is not True:
            reason = "merge refused: independent verification is not green"
        elif verification.get("candidate_commit") != candidate_commit:
            reason = (
                "merge refused: independent verification did not cover the "
                "pinned candidate_commit"
            )
        else:
            reason = ""
            evidence = verification.get("evidence")
            if "evidence" in verification or os.environ.get("ENGINETAILOR_ARCHIVE_RETENTION_SPEC"):
                try:
                    if not isinstance(evidence, dict):
                        raise ValueError("missing independent raw-output receipt")
                    from .verification_evidence import validate_record
                    validate_record(REPO, evidence, task, candidate_commit)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    reason = f"merge refused: independent verification evidence invalid: {exc}"
        if reason:
            if dry_run:
                return {
                    "slug": slug,
                    "action": "escalate",
                    "reason": reason,
                    "dry_run": True,
                }
            return _merge_escalate(st, name, slug, summary, reason, _event)

    if dry_run:
        return {"slug": slug, "action": action, "reason": dec["reason"], "dry_run": True}

    if action == "wait":
        return {"slug": slug, "action": "wait", "reason": dec["reason"]}

    if action in ("archive", "reject"):
        with _merge_lock():
            material_ok, material_error = commit_pin.validate_task_material(task)
            if not material_ok:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"task inputs changed before archive: {material_error}",
                    _event,
                )
            current, pin_error = commit_pin.validate_candidate(task, slug)
            if current != candidate_commit:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"candidate moved before archive: {pin_error}",
                    _event,
                )
            ready, ready_reason = _main_ready(
                name, touched_paths=("EXPERIENCE.md", f"runs/{slug}", RUN_INDEX)
            )
            if not ready:
                return _merge_escalate(
                    st, name, slug, summary, ready_reason, _event
                )
            ok, log = _archive(
                slug,
                base_commit=task["base_commit"],
                candidate_commit=candidate_commit,
            )
            if ok:
                _append_experience(slug, summary)
                committed, commit_log = _commit_provenance(slug)
                ok = ok and committed
                log = f"{log}\n{commit_log}".strip()
        task["status"] = "archived" if ok else "failed"
        task["merge"] = {
            "action": action,
            "reason": dec["reason"],
            "archived": ok,
            "log": log[-400:],
        }
        _finish_worker(st.name, task)
        _count_archived_outcome(st, task, summary["verdict"], archived=ok)
        _state.save(st)
        cleanup_result = _attempt_safe_cleanup(st, slug)
        _event("archived" if ok else "escalated", summary["verdict"], f"{dec['reason']} (archived={ok})")
        return {
            "slug": slug,
            "action": action,
            "reason": dec["reason"],
            "archived": ok,
            "cleanup": cleanup_result,
        }

    if action == "escalate":
        task["status"] = "failed"
        task["merge"] = {"action": "escalate", "reason": dec["reason"]}
        _finish_worker(st.name, task)
        _state.save(st)
        _event("escalated", summary["verdict"], f"ESCALATE: {dec['reason']}")
        return {"slug": slug, "action": "escalate", "reason": dec["reason"]}

    # action == "merge". Snapshot the branch before changing its integration
    # destination so the raw task-base diff cannot collapse after the merge.
    try:
        destination = lifecycle.merge_destination(st, repo=REPO)
    except lifecycle.LifecycleError as exc:
        return _merge_escalate(
            st,
            name,
            slug,
            summary,
            f"cannot prepare merge destination: {exc}",
            _event,
        )
    destination_label = destination.branch
    integrated_head = ""
    with tempfile.TemporaryDirectory(prefix=f"enginetailor-archive-{slug}-") as td:
        stage_root = Path(td)
        ok, archive_log = _archive(
            slug,
            root=stage_root,
            base_commit=task["base_commit"],
            candidate_commit=candidate_commit,
        )
        if not ok:
            return _merge_escalate(
                st, name, slug, summary,
                f"pre-merge archive failed: {archive_log}", _event,
            )

        with _merge_lock():
            material_ok, material_error = commit_pin.validate_task_material(task)
            if not material_ok:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"task inputs changed before merge: {material_error}",
                    _event,
                )
            current, pin_error = commit_pin.validate_candidate(task, slug)
            if current != candidate_commit:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"candidate moved before merge: {pin_error}",
                    _event,
                )
            preflight_ok, preflight_reason = _preflight_worker_artifacts(
                wt,
                branch,
                base_commit=task["base_commit"],
                candidate_commit=candidate_commit,
            )
            if not preflight_ok:
                return _merge_escalate(
                    st, name, slug, summary,
                    f"pre-merge artifact check failed: {preflight_reason}", _event,
                )
            scope_ok, scope_reason = handoff.change_scope_clean(
                wt,
                task["base_commit"],
                candidate_commit,
                change_class=str(task.get("change_class", "")),
                source_change_paths=task.get("source_change_paths", []),
            )
            if not scope_ok:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"pre-merge source scope failed: {scope_reason}",
                    _event,
                )

            if st.lifecycle_policy_version >= 1:
                ready, ready_reason = _integration_ready(
                    destination.worktree,
                    expected_branch=destination.branch,
                    task_base=task["base_commit"],
                )
                if ready:
                    ready, ready_reason = _main_ready(
                        name,
                        touched_paths=(
                            "EXPERIENCE.md",
                            f"runs/{slug}",
                            RUN_INDEX,
                        ),
                    )
            else:
                ready, ready_reason = _main_ready(
                    name,
                    incoming_ref=candidate_commit,
                    touched_paths=("EXPERIENCE.md", f"runs/{slug}", RUN_INDEX),
                )
            if not ready:
                return _merge_escalate(
                    st, name, slug, summary, ready_reason, _event
                )
            dest = REPO / "runs" / slug
            if dest.exists():
                # A prior archive-only of this same green candidate (e.g. ENABLE
                # archived over a missing top-level ``gate:`` while verify was
                # green) already left ``runs/<slug>/``. Allow re-merge by
                # replacing that evidence tree with a fresh snapshot of the
                # same pinned candidate rather than escalating.
                prior = task.get("merge") if isinstance(task.get("merge"), dict) else {}
                verification = (
                    task.get("verify") if isinstance(task.get("verify"), dict) else {}
                )
                reusable = (
                    task.get("status") == "archived"
                    and prior.get("action") == "archive"
                    and verification.get("green") is True
                    and verification.get("candidate_commit") == candidate_commit
                )
                if not reusable:
                    return _merge_escalate(
                        st, name, slug, summary,
                        f"archive destination already exists before merge: {dest}", _event,
                    )
                try:
                    shutil.rmtree(dest)
                except OSError as exc:
                    return _merge_escalate(
                        st, name, slug, summary,
                        f"cannot clear prior archive for re-merge: {exc}", _event,
                    )
            identity = _git(
                "var", "GIT_COMMITTER_IDENT", cwd=destination.worktree
            )
            if identity.returncode != 0:
                return _merge_escalate(
                    st, name, slug, summary,
                    f"git commit identity unavailable: {identity.stderr.strip()[:200]}",
                    _event,
                )
            current, pin_error = commit_pin.validate_candidate(task, slug)
            if current != candidate_commit:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"candidate moved at merge boundary: {pin_error}",
                    _event,
                )
            material_ok, material_error = commit_pin.validate_task_material(task)
            if not material_ok:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    f"task inputs changed at merge boundary: {material_error}",
                    _event,
                )
            integrated, integration_log = _squash_worker_source(
                branch,
                f"campaign({name}): integrate {slug} [{summary['verdict']}]",
                cwd=destination.worktree,
                destination_label=destination_label,
            )
            if not integrated:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    integration_log,
                    _event,
                )

            integrated_head_result = _git(
                "rev-parse", "--verify", "HEAD^{commit}", cwd=destination.worktree
            )
            if integrated_head_result.returncode != 0:
                return _merge_escalate(
                    st,
                    name,
                    slug,
                    summary,
                    "cannot pin the new integration commit",
                    _event,
                )
            integrated_head = integrated_head_result.stdout.strip()

            smoke = _post_merge_smoke(wt, destination.worktree)
            if smoke.returncode != 0:
                revert_detail = _revert_exact_commit(
                    destination.worktree, integrated_head
                )
                return _merge_escalate(
                    st, name, slug, summary,
                    f"post-merge smoke FAILED — {revert_detail}", _event,
                    type_="merge_reverted",
                )

            archived, archive_copy_log = _copy_archive(stage_root / slug, dest)
            if not archived:
                rollback = _revert_exact_commit(
                    destination.worktree, integrated_head
                )
                return _merge_escalate(
                    st, name, slug, summary,
                    "archive copy failed after source integration: "
                    f"{archive_copy_log}; {rollback}",
                    _event,
                )
            _append_experience(slug, summary)
            committed, commit_log = _commit_provenance(slug)
            if not committed:
                rollback = _revert_exact_commit(
                    destination.worktree, integrated_head
                )
                return _merge_escalate(
                    st, name, slug, summary,
                    "provenance commit failed after source integration: "
                    f"{commit_log}; {rollback}",
                    _event,
                )

    _finish_worker(st.name, task)
    task["status"] = "done"
    task["merge"] = {
        "action": "merge",
        "reason": dec["reason"],
        "archived": True,
        "destination": destination_label,
        "integration_commit": integrated_head,
    }
    if st.lifecycle_policy_version >= 1:
        st.integration_head = integrated_head
    _bump_counters(
        st,
        summary["verdict"],
        verified_win=summary["verdict"] == "WIN",
        verified_enable=summary["verdict"] == "ENABLE",
    )
    _state.save(st)
    cleanup_result = _attempt_safe_cleanup(st, slug)
    _event(
        "merged",
        summary["verdict"],
        f"MERGED to {destination_label}: {dec['reason']}",
    )
    return {
        "slug": slug,
        "action": "merge",
        "reason": dec["reason"],
        "merged": True,
        "destination": destination_label,
        "integration_commit": integrated_head,
        "cleanup": cleanup_result,
    }


def _merge_escalate(st, name, slug, summary, msg, _event, type_="escalated"):
    st = _state.load(name)
    st.tasks[slug]["status"] = "failed"
    st.tasks[slug]["merge"] = {"action": "escalate", "reason": msg}
    _finish_worker(st.name, st.tasks[slug])
    _state.save(st)
    _event(type_, summary["verdict"], f"ESCALATE (human): {msg}")
    return {"slug": slug, "action": "escalate", "reason": msg}


def _finish_worker(campaign: str, task: dict) -> None:
    """Release all runtime resources on every terminal path."""
    _kill_session(task.get("session", ""))
    from . import gpu as _gpu

    _gpu.release_many(_gpu.task_gpus(task), owner=campaign)
    task["gpu"] = None
    task["gpus"] = []


def _attempt_safe_cleanup(st, slug: str) -> dict | None:
    """Apply lifecycle-v1 cleanup without weakening a terminal outcome."""

    if st.lifecycle_policy_version < 1 or st.cleanup_policy != "safe":
        return None
    result = cleanup.cleanup_task(st, slug, repo=REPO)
    result["attempted_utc"] = _state.utcnow()
    st.tasks[slug]["cleanup"] = result
    _state.save(st)
    return result


def archive_retained(name: str, slug: str, reason: str) -> dict:
    """Durably archive a retained failed task as evidence only.

    For a task the supervisor failed without a passable handoff (worker
    timeout, a refused stub, or an escalation whose source was integrated
    through a separate confirmation task). It never merges, never counts a
    terminal outcome and never changes a direction: those were decided, or
    deliberately not decided, when the task failed. The run directory is
    archived exactly like any other run, at the worker's stopped HEAD.
    """
    if not reason.strip():
        raise ValueError("archive-retained requires a reason")
    with _merge_lock():
        st = _state.load(name)
        task = st.tasks.get(slug)
        if not isinstance(task, dict):
            raise ValueError(f"unknown task {slug!r}")
        prior = task.get("merge") or {}
        if task.get("status") != "failed" or prior.get("archived") is True:
            raise ValueError("archive-retained requires a failed, unarchived task")
        if prior and prior.get("action") not in {None, "escalate"}:
            raise ValueError(f"task already has merge action {prior.get('action')!r}")
        if not task.get("worker_stopped_utc"):
            raise ValueError("archive-retained requires controller-confirmed worker shutdown")
        if slug in st.running_tasks():
            raise ValueError("archive-retained refuses an active task")
        worktree = Path(str(task.get("worktree") or ""))
        if not worktree.is_dir():
            raise ValueError(f"task worktree is missing: {worktree}")
        base = task.get("base_commit")
        if not isinstance(base, str) or not base:
            raise ValueError("task has no dispatch base_commit")
        head = _git("rev-parse", "--verify", "HEAD^{commit}", cwd=worktree)
        if head.returncode != 0:
            raise ValueError("cannot resolve the stopped worker HEAD")
        head_sha = head.stdout.strip()
        pinned = task.get("candidate_commit")
        if pinned and pinned != head_sha:
            raise ValueError("worker HEAD moved from its pinned candidate_commit")
        ready, ready_reason = _main_ready(
            name, touched_paths=("EXPERIENCE.md", f"runs/{slug}", RUN_INDEX)
        )
        if not ready:
            raise ValueError(ready_reason)
        ok, log = _archive(slug, base_commit=base, candidate_commit=head_sha)
        if ok:
            experience = REPO / "EXPERIENCE.md"
            if experience.exists():
                with experience.open("a") as stream:
                    stream.write(
                        f"\n- {_state.utcnow()} campaign-archive **{slug}** [evidence-only] "
                        f"head={head_sha[:8]} — {reason.strip()[:200]} "
                        "(outcome not counted; directions unchanged)\n"
                    )
            committed, commit_log = _commit_provenance(slug)
            ok = committed
            log = f"{log}\n{commit_log}".strip()
        task["status"] = "archived" if ok else "failed"
        task["merge"] = {
            "action": "archive",
            "reason": f"evidence-only archive of a retained failed task: {reason.strip()[:300]}",
            "archived": ok,
            "evidence_only": True,
            "archived_head": head_sha,
            "log": log[-400:],
            **({"prior": prior} if prior else {}),
        }
        _state.save(st)
    ev = events.make_event(
        type="archived" if ok else "escalated",
        slug=slug,
        verdict="UNKNOWN",
        summary=f"evidence-only archive (archived={ok}; outcome not counted; directions unchanged): {reason.strip()[:160]}",
    )
    events.append(name, ev)
    return {"slug": slug, "archived": ok, "head": head_sha, "log": log[-400:]}


def _count_archived_outcome(st, task, verdict, *, archived):
    """Only a durable archive of an optimization candidate consumes one terminal outcome.

    Read-only diagnostics (change_class=measurement or integration_policy=archive_only)
    never ship code and declare STOP by contract; counting them as consecutive_stops
    creates an asymmetry with evidence-only archives and falsely triggers replan_required.
    """
    if not archived or task.get("outcome_counted"):
        return
    if (
        str(task.get("change_class", "")) == "measurement"
        or str(task.get("integration_policy", "")) in {"archive_only", "external_commit"}
    ):
        task["outcome_counted"] = True
        return
    _bump_counters(st, verdict, verified_win=False, verified_enable=False)
    task["outcome_counted"] = True


def _bump_counters(
    st,
    verdict: str,
    *,
    verified_win: bool,
    verified_enable: bool = False,
) -> None:
    c = st.counters
    if verdict == "WIN" and verified_win:
        c["wins"] += 1
        c["consecutive_stops"] = 0
    elif verdict == "ENABLE" and verified_enable:
        c["enables"] += 1
        # ENABLE is verified forward progress: durable substrate that is
        # intentionally not yet a default-on latency WIN. Counting it as a
        # saturation failure prematurely terminates staged bring-up campaigns.
        c["consecutive_stops"] = 0
    else:
        c["stops"] += 1
        c["consecutive_stops"] += 1


def _append_experience(slug: str, summary: dict) -> None:
    """Append the compact campaign outcome to the durable ledger."""
    exp = REPO / "EXPERIENCE.md"
    if not exp.exists():
        return
    md = summary.get("metric_delta") or {}
    delta = ""
    if md.get("before") is not None and md.get("after") is not None:
        delta = f" {md.get('name')} {md['before']}->{md['after']}"
    line = (
        f"\n- {_state.utcnow()} campaign-merge **{slug}** "
        f"[{summary.get('verdict')}] gate={summary.get('gate')}{delta} — "
        f"{summary.get('summary', '')[:160]}\n"
    )
    with contextlib.suppress(OSError):
        with exp.open("a") as f:
            f.write(line)
