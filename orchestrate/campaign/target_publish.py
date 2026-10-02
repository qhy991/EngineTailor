"""Publish a strict, orphan-root target source branch from a promoted commit.

The projection is manifest-driven. It copies only the exact runtime closure and
target overlays named by ``target-spec.json``; global task history, campaign
events, and unrelated model families are unreachable from the resulting root
commit. Generated target adapters may be carried from the previous strict
projection, while README/TARGET/spec/manifest are regenerated and rebound to
the promoted source commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from . import lifecycle
from . import state as _state


class PublishError(RuntimeError):
    """A strict target projection could not be constructed or verified."""


def _git(
    repo: Path,
    *args: str,
    text: bool = True,
    input_data: bytes | str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_data,
        capture_output=True,
        text=text,
        check=False,
        env=env,
    )


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _safe_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise PublishError("target projection contains an empty path")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or ".." in parsed.parts or value != parsed.as_posix():
        raise PublishError(f"unsafe target projection path {value!r}")
    if value in {"runs", "tasks", "EXPERIENCE.md"} or value.startswith(
        ("runs/", "tasks/")
    ):
        raise PublishError(f"control/evidence path is forbidden in strict target: {value}")
    return value


def _read_json_blob(repo: Path, ref: str, path: str) -> dict[str, Any]:
    result = _git(repo, "show", f"{ref}:{path}")
    if result.returncode != 0:
        raise PublishError(f"cannot read {ref}:{path}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PublishError(f"invalid JSON at {ref}:{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PublishError(f"{ref}:{path} must contain a JSON object")
    return value


def _load_spec(
    state: Any,
    *,
    repo: Path,
    source_commit: str,
    spec_path: str | Path | None,
) -> tuple[dict[str, Any], str | None]:
    previous: str | None = None
    ref = f"refs/heads/{state.target_branch}"
    probe = _git(repo, "show-ref", "--verify", "--quiet", ref)
    if probe.returncode == 0:
        previous = lifecycle.resolve_commit(repo, ref)
    if spec_path is None:
        if previous is None:
            raise PublishError(
                "new strict targets require --spec; no previous target-spec.json exists"
            )
        spec = _read_json_blob(repo, previous, "target-spec.json")
    else:
        path = Path(spec_path)
        if not path.is_absolute():
            path = repo / path
        try:
            spec = json.loads(path.read_text(errors="strict"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise PublishError(f"cannot load target projection spec: {exc}") from exc
        if not isinstance(spec, dict):
            raise PublishError("target projection spec must be a JSON object")

    if previous is not None:
        prior_spec = _read_json_blob(repo, previous, "target-spec.json")
        target = state.target_identity
        for key in ("model", "hardware", "workload"):
            prior_value = prior_spec.get(key)
            if prior_value != target[key]:
                raise PublishError(
                    f"existing {state.target_branch} binds {key}={prior_value!r}, "
                    f"not {target[key]!r}"
                )

    if int(spec.get("schema_version", 0)) != 2:
        raise PublishError("strict target projection requires target-spec schema_version 2")
    if spec.get("branch") != state.target_branch:
        raise PublishError(
            f"target spec branch {spec.get('branch')!r} != {state.target_branch!r}"
        )
    for key in ("common_runtime_files", "overlay_files", "generated_source_overrides"):
        values = spec.get(key, [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise PublishError(f"target spec {key} must be a string list")
        spec[key] = [_safe_path(item) for item in values]
    if not spec["common_runtime_files"]:
        raise PublishError("target spec has no common runtime closure")
    target = state.target_identity
    spec.update(
        {
            "branch": state.target_branch,
            "family": spec.get("family") or target["id"],
            "model": target["model"],
            "hardware": target["hardware"],
            "workload": target["workload"],
            "history_mode": "orphan_root",
            "source_commit": source_commit,
            # Never publish a machine-local checkout path into a portable
            # target source tree. The commit id supplies exact provenance.
            "source_repository": repo.name,
            "base_commit": state.promotion.get("base_commit", ""),
            "previous_projection_commit": previous,
            "qualification": (
                "promoted_source_qualified; strict projection requires exact "
                "hardware requalification"
            ),
        }
    )
    spec.setdefault("tree_policy", {})
    spec["tree_policy"].update(
        {
            "one_model_family": True,
            "hardware_assets_scoped": True,
            "task_history_excluded": True,
            "campaign_events_excluded": True,
            "knowledge_plane_external": True,
        }
    )
    return spec, previous


def _tree_blob(repo: Path, ref: str, path: str) -> tuple[str, str]:
    result = _git(repo, "ls-tree", ref, "--", path)
    if result.returncode != 0 or not result.stdout.strip():
        raise PublishError(f"projection source lacks {ref[:12]}:{path}")
    first = result.stdout.splitlines()[0]
    try:
        metadata, listed = first.split("\t", 1)
        mode, kind, blob = metadata.split()
    except ValueError as exc:
        raise PublishError(f"malformed Git tree entry for {path}") from exc
    if listed != path or kind != "blob" or mode not in {"100644", "100755"}:
        raise PublishError(f"target projection path is not a regular source blob: {path}")
    return mode, blob


def _hash_blob(repo: Path, data: bytes) -> str:
    result = _git(repo, "hash-object", "-w", "--stdin", text=False, input_data=data)
    if result.returncode != 0:
        raise PublishError("cannot store generated target blob")
    return result.stdout.decode().strip()


def _update_index(
    repo: Path,
    index_env: dict[str, str],
    *,
    mode: str,
    blob: str,
    path: str,
) -> None:
    result = _git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        mode,
        blob,
        path,
        env=index_env,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:240]
        raise PublishError(f"cannot add {path} to target tree: {detail}")


def _generated_docs(state: Any, spec: dict[str, Any]) -> dict[str, bytes]:
    target = state.target_identity
    qualification = spec["qualification"]
    readme = f"""# {state.target_branch}

Strict target-source tree for one inference target.

- Model: {target['model']}
- Hardware: {target['hardware']}
- Workload: {target['workload']}
- Qualification: {qualification}

This orphan-root checkout contains only the manifest-bound runtime closure and
target overlays. Global task history, campaign events, and unrelated model or
hardware paths remain on main. Re-run the declared gate and workload benchmark
on the exact hardware before deployment.
"""
    target_md = f"""# Canonical strict target: {state.target_branch}

- Model: {target['model']}
- Hardware: {target['hardware']}
- Workload: {target['workload']}
- Qualification: {qualification}
- Source commit: `{spec['source_commit']}`
- Previous projection: `{spec.get('previous_projection_commit') or 'none'}`

This is an orphan-root strict target-source snapshot. Its reachable Git history
excludes the global control, evidence, and knowledge planes. Exact provenance
is bound by `target-spec.json` and `target-manifest.json`.
"""
    return {
        "README.md": readme.encode(),
        "TARGET.md": target_md.encode(),
        "target-spec.json": _canonical_json(spec),
    }


def _build_commit(
    state: Any,
    spec: dict[str, Any],
    previous: str | None,
    *,
    repo: Path,
) -> tuple[str, list[dict[str, str]]]:
    source = spec["source_commit"]
    entries: dict[str, tuple[str, str, str]] = {}
    for role, key in (
        ("shared-runtime-closure", "common_runtime_files"),
        ("target-overlay", "overlay_files"),
    ):
        for path in spec[key]:
            if path in entries:
                raise PublishError(f"duplicate target projection path {path}")
            mode, blob = _tree_blob(repo, source, path)
            entries[path] = (mode, blob, role)

    standard_generated = {"README.md", "TARGET.md", "target-spec.json", "target-manifest.json"}
    for path in spec["generated_source_overrides"]:
        if path in standard_generated:
            continue
        if path in entries:
            raise PublishError(f"generated override duplicates source path {path}")
        if previous is None:
            raise PublishError(
                f"new target cannot carry generated override {path!r} without a previous projection"
            )
        mode, blob = _tree_blob(repo, previous, path)
        entries[path] = (mode, blob, "generated-target-file")

    for path, data in _generated_docs(state, spec).items():
        entries[path] = ("100644", _hash_blob(repo, data), "generated-target-file")

    manifest_entries = [
        {"path": path, "mode": mode, "git_blob": blob, "role": role}
        for path, (mode, blob, role) in sorted(entries.items())
    ]
    manifest = {
        "schema_version": 1,
        "branch": state.target_branch,
        "source_commit": source,
        "files": manifest_entries,
        "file_count": len(manifest_entries),
        "inventory_sha256": hashlib.sha256(
            _canonical_json(manifest_entries)
        ).hexdigest(),
    }
    entries["target-manifest.json"] = (
        "100644",
        _hash_blob(repo, _canonical_json(manifest)),
        "generated-target-file",
    )

    with tempfile.TemporaryDirectory(prefix="enginetailor-target-index-") as td:
        index_env = dict(os.environ)
        index_env["GIT_INDEX_FILE"] = str(Path(td) / "index")
        empty = _git(repo, "read-tree", "--empty", env=index_env)
        if empty.returncode != 0:
            raise PublishError("cannot initialize target projection index")
        for path, (mode, blob, _role) in sorted(entries.items()):
            _update_index(repo, index_env, mode=mode, blob=blob, path=path)
        tree = _git(repo, "write-tree", env=index_env)
        if tree.returncode != 0:
            raise PublishError("cannot write strict target tree")
    message = (
        f"target({state.target_identity['id']}): strict isolated source root\n\n"
        f"Model: {state.target_identity['model']}\n"
        f"Hardware: {state.target_identity['hardware']}\n"
        f"Workload: {state.target_identity['workload']}\n"
        f"Source: {source}\n"
    )
    commit = _git(repo, "commit-tree", tree.stdout.strip(), input_data=message)
    if commit.returncode != 0:
        detail = (commit.stderr or commit.stdout).strip()[:240]
        raise PublishError(f"cannot create orphan target commit: {detail}")
    return commit.stdout.strip(), manifest_entries


def _structural_validate(repo: Path, commit: str) -> None:
    with tempfile.TemporaryDirectory(prefix="enginetailor-target-validate-") as td:
        checkout = Path(td) / "tree"
        added = _git(repo, "worktree", "add", "--detach", str(checkout), commit)
        if added.returncode != 0:
            raise PublishError("cannot materialize strict target for validation")
        try:
            compile_result = subprocess.run(
                [sys.executable, "-m", "compileall", "-q", "."],
                cwd=str(checkout),
                capture_output=True,
                text=True,
                check=False,
            )
            if compile_result.returncode != 0:
                raise PublishError(
                    "strict target compileall failed: "
                    + (compile_result.stderr or compile_result.stdout)[-400:]
                )
            if (checkout / "enginetailor" / "smoke.py").is_file():
                smoke = subprocess.run(
                    [sys.executable, "-m", "enginetailor.smoke"],
                    cwd=str(checkout),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if smoke.returncode != 0:
                    raise PublishError(
                        "strict target smoke failed: "
                        + (smoke.stderr or smoke.stdout)[-500:]
                    )
        finally:
            _git(repo, "worktree", "remove", "--force", str(checkout))


def publish(
    name: str,
    *,
    repo: Path,
    spec_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build, structurally validate, and atomically update the strict target ref."""

    with _state.campaign_lock(name):
        state = _state.load(name)
        if state.lifecycle_policy_version < 1:
            raise PublishError("legacy campaigns do not have a strict target lifecycle")
        promotion = state.promotion
        if promotion.get("status") != "promoted":
            raise PublishError("campaign source must be promoted before target publication")
        source = str(promotion.get("main_commit", ""))
        if lifecycle.resolve_commit(repo, source) != source:
            raise PublishError("promotion main commit is unavailable")
        ancestor = _git(repo, "merge-base", "--is-ancestor", source, "main")
        if ancestor.returncode != 0:
            raise PublishError("promotion source is not reachable from main")
        spec, previous = _load_spec(
            state,
            repo=repo,
            source_commit=source,
            spec_path=spec_path,
        )
        commit, manifest_entries = _build_commit(state, spec, previous, repo=repo)
        _structural_validate(repo, commit)
        if dry_run:
            return {
                "branch": state.target_branch,
                "candidate_commit": commit,
                "source_commit": source,
                "previous_commit": previous,
                "file_count": len(manifest_entries) + 1,
                "dry_run": True,
            }
        ref = f"refs/heads/{state.target_branch}"
        expected = previous or ("0" * 40)
        updated = _git(repo, "update-ref", ref, commit, expected)
        if updated.returncode != 0:
            detail = (updated.stderr or updated.stdout).strip()[:240]
            raise PublishError(f"target branch moved during publication: {detail}")
        state.promotion.update(
            {
                "publication_status": "published_pending_hardware_requalification",
                "target_commit": commit,
                "target_published_utc": _state.utcnow(),
                "target_file_count": len(manifest_entries) + 1,
            }
        )
        _state.save(state)
        return {
            "branch": state.target_branch,
            "target_commit": commit,
            "source_commit": source,
            "previous_commit": previous,
            "file_count": len(manifest_entries) + 1,
            "qualification": spec["qualification"],
            "dry_run": False,
        }
