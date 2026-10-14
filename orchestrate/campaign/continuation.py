"""Owner-authorized epoch continuation with a byte-preserving qualified seed.

This is a provenance migration, not candidate admission. It preserves the old
lane and complete state, creates a new campaign lane on reviewed main, and
copies only explicitly inventoried runtime blobs from an archived independent
qualification. New-tip qualification remains mandatory before promotion.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from typing import Any

from orchestrate.change_policy import is_whole_file_protected
from . import events, lifecycle, state


class ContinuationError(ValueError):
    pass


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def _git(repo: Path, *args: str, data: bytes | None = None, env=None) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], input=data,
                            capture_output=True, env=env, check=False)
    if result.returncode:
        raise ContinuationError(result.stderr.decode(errors="replace")[:350])
    return result.stdout


def _path(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or str(p) != value:
        raise ContinuationError(f"unsafe repository path: {value!r}")
    return value


def _committed(repo: Path, revision: str, path: str, expected: str | None = None) -> bytes:
    data = _git(repo, "show", f"{revision}:{_path(path)}")
    if expected is not None and _digest(data) != expected:
        raise ContinuationError(f"committed input hash differs: {path}")
    return data


def _parse(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


# One reviewed controller incident, not a general target-identity migration.
_WORKLOAD_CAMPAIGN = "minicpm5-m4-astra-12h-20261008"
_WORKLOAD_SLUG = "minicpm-astra-os2701-calibration"
_WORKLOAD_SEED = "df22b0b8cf10bd820643a0b5325a33b53b99b32b"
_WORKLOAD_OLD = ("agent-v1-b1-ctx4096-o256; BF16; batch=1; sixteen bilingual real requests; "
                 "four equal-weight categories; native checkpoint")
_WORKLOAD_SUFFIX = "chat template; greedy non-thinking; fresh KV per request; frozen-original teacher trajectories"
_WORKLOAD_TARGET = {"id": "minicpm5-2b-m4-bf16-agent-v1",
    "model": "openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52",
    "hardware": "Apple M4 GPU, 16 GiB unified memory, macOS arm64", "workload": _WORKLOAD_OLD}
_WORKLOAD_TASK_SHA = "10dc9ea826485aec2ef90a976279d23545ad4b6edcffb8df843c6304470e66dd"
_WORKLOAD_CONTRACT_SHA = "51aafae4700baa8ec0cb73a20e312de3afda89ffe0c3f1dac32f7f4971134c94"
_WORKLOAD_ROOT = "campaigns/" + _WORKLOAD_CAMPAIGN
_WORKLOAD_NEXT = _WORKLOAD_ROOT + "/tasks/" + _WORKLOAD_SLUG + "-v2.md"
_WORKLOAD_NEXT_SHA = "eee9c8da418506158647133494beec22121e1e9ecd2ab445f6ef924cc7d4d135"
_WORKLOAD_PROOF = {
    _WORKLOAD_ROOT + "/OBJECTIVE.md": "10b47156d6b1a0ba51b2df3699e12ca219382d7e49c3bfa81cdf3fa8457a1082",
    _WORKLOAD_ROOT + "/preparation/CONTRACT-DEFECT-OUTCOME-BLIND-DECISION.json":
        "6321ee6564731a3eeaa15ddcc09a304fba682d71b1e89ae656b2db3cab99c2e3",
    _WORKLOAD_ROOT + "/preparation/CONTRACT-DEFECT-MANAGER-ADDENDUM.json":
        "591e1b896e7279fd9d23c9f2532ed78be1ae1b47316872db8526676c7ed49aa7",
    _WORKLOAD_ROOT + "/preparation/calibration-v2-independent-review/INDEPENDENT-REVIEW.json":
        "0816dba49a09acac3de50fe60df06406ba54a0bd5ac70be7a983932ee05f9340",
    "campaigns/minicpm5-m4-performance-12h-20261007/original-output/original.json":
        "118c1d5ea8abe079d31c3704b14bae22d34a6c563b257fb0ea45a2ade4640cc3",
    "campaigns/minicpm5-m4-performance-12h-20261007/reference/oracle.json":
        "0af8bbe9316a9b72df0d69a1ddc830bc355c8dca8947b03a857efa598d29090c",
}


def recover_initial_workload(name, evidence_path, sha256, *, repo, dry_run=False, now=None):
    """Repair only the first folded-field binding; never reinterpret its result.

    The original TASK, compiled contract, snapshots, archive, clocks and source
    stay byte-for-byte intact. Ordinary bind_task_target still rejects drift.
    """
    from . import collect, existing_source
    from orchestrate.task_contract import compile_task_contract

    with state.campaign_lock(name):
        st = state.load(name)
        if (name != _WORKLOAD_CAMPAIGN or st.name != name or st.lifecycle_policy_version != 1
                or st.substrate_kind != "existing_target" or st.status != "running"
                or st.target_identity != _WORKLOAD_TARGET or st.promotion or st.continuations
                or st.current_phase() != "correctness_baseline" or st.phase_index != 0
                or st.floor_progress or set(st.tasks) != {_WORKLOAD_SLUG}
                or st.running_tasks() or st.counters.get("dispatched") != 1
                or st.counters.get("wins") != 0 or st.counters.get("enables") != 0):
            raise ContinuationError("recovery requires this incident's quiescent first binding, without admission")
        lifecycle.validate_state(st, repo=repo)
        existing_source._owner_window(repo, st, existing_source.CAMPAIGNS[name])
        current = now or dt.datetime.now(dt.timezone.utc)
        if not st.wall_window()[0] <= current < _parse(st.original_window["source_search_cutoff_utc"]):
            raise ContinuationError("workload recovery cannot extend the original source window")
        if (st.substrate_ref != _WORKLOAD_SEED or st.substrate_commit != _WORKLOAD_SEED
                or st.integration_head != _WORKLOAD_SEED
                or st.integration_branch != "campaign/" + name
                or lifecycle.resolve_commit(repo, st.integration_branch) != _WORKLOAD_SEED):
            raise ContinuationError("workload recovery requires the unchanged exact seed")
        integration = Path(st.integration_worktree)
        if (not integration.is_absolute() or integration.resolve(strict=True) != integration
                or _git(integration, "rev-parse", "HEAD").decode().strip() != _WORKLOAD_SEED
                or _git(integration, "branch", "--show-current").decode().strip() != st.integration_branch
                or _git(integration, "status", "--porcelain").strip()):
            raise ContinuationError("workload recovery requires a clean exact integration checkout")

        expected_review = {"schema_version": 1, "kind": "astra_initial_workload_recovery",
            "campaign": name, "target_identity_before": _WORKLOAD_TARGET,
            "seed_commit": _WORKLOAD_SEED, "first_task": _WORKLOAD_SLUG,
            "first_task_sha256": _WORKLOAD_TASK_SHA, "first_contract_sha256": _WORKLOAD_CONTRACT_SHA,
            "corrected_task_path": _WORKLOAD_NEXT, "corrected_task_sha256": _WORKLOAD_NEXT_SHA,
            "corrected_workload": _WORKLOAD_OLD + " " + _WORKLOAD_SUFFIX,
            "disposition": "identity_repair_only_no_retrospective_acceptance", "verdict": "PASS"}
        if (evidence_path != _WORKLOAD_ROOT + "/preparation/WORKLOAD-BINDING-RECOVERY-REVIEW.json"
                or not isinstance(sha256, str) or len(sha256) != 64):
            raise ContinuationError("require the incident's exact committed recovery review and digest")
        review_raw = existing_source.committed(repo, evidence_path, sha256)
        review = json.loads(review_raw)
        if (set(review) != set(expected_review) | {"reviewer", "reason"}
                or any(review.get(k) != v for k, v in expected_review.items())
                or any(not isinstance(review.get(k), str) or not review[k].strip() for k in ("reviewer", "reason"))):
            raise ContinuationError("recovery review does not bind the exact incident and prospective task")
        bindings = {evidence_path: sha256}
        for path, digest in _WORKLOAD_PROOF.items():
            existing_source.committed(repo, path, digest)
            bindings[path] = digest
        task = st.tasks[_WORKLOAD_SLUG]
        if (task.get("status") != "archived" or task.get("base_commit") != _WORKLOAD_SEED
                or task.get("candidate_commit") != _WORKLOAD_SEED
                or task.get("change_class") != "measurement" or task.get("integration_policy") != "archive_only"
                or task.get("source_change_paths") != [] or (task.get("merge") or {}).get("archived") is not True
                or task["merge"].get("action") != "archive"
                or (task.get("result") or {}).get("verdict") not in {"STOP", "FAIL"}):
            raise ContinuationError("first task must be terminal, archived and source-free")
        material = task.get("task_material") or {}
        archive = "runs/" + _WORKLOAD_SLUG
        snapshot = (_WORKLOAD_ROOT + "/dispatch-snapshots/" + _WORKLOAD_SLUG + "-"
                    + _WORKLOAD_TASK_SHA[:12] + "-" + _WORKLOAD_CONTRACT_SHA[:12])
        retained = {}
        for filename, key, snapshot_name, digest in (
                ("TASK.md", "task", "TASK.md", _WORKLOAD_TASK_SHA),
                (".task-contract.json", "contract", "task-contract.json", _WORKLOAD_CONTRACT_SHA)):
            path = archive + "/" + filename
            raw = existing_source.committed(repo, path, digest)
            location = repo / snapshot / snapshot_name
            if (material.get(key + "_sha256") != digest or material.get(key + "_snapshot") != str(location)
                    or location.resolve(strict=True) != location or not location.is_file()
                    or location.read_bytes() != raw):
                raise ContinuationError("immutable first dispatch snapshot differs from its committed archive")
            bindings[path] = digest
            retained[key] = raw
        front = collect.parse_front_matter(retained["task"].decode())
        contract = json.loads(retained["contract"])
        folded = "workload: " + _WORKLOAD_OLD + "\n  " + _WORKLOAD_SUFFIX + "\n"
        if (folded not in retained["task"].decode().split("---", 2)[1]
                or front.get("workload") != _WORKLOAD_OLD
                or contract.get("target") != {k: v for k, v in _WORKLOAD_TARGET.items() if k != "id"} | {"accelerator_count": 1}
                or contract.get("source_sha256") != _WORKLOAD_TASK_SHA
                or contract.get("lifecycle", {}).get("target_id") != _WORKLOAD_TARGET["id"]):
            raise ContinuationError("original folded TASK does not prove precisely this truncation")
        for filename in ("RESULT.md", "META.md", "diff.patch", "uncommitted.patch"):
            path = archive + "/" + filename
            retained[filename] = existing_source.committed(repo, path)
            bindings[path] = _digest(retained[filename])
        result = collect.parse_front_matter(retained["RESULT.md"].decode())
        meta = retained["META.md"].decode().splitlines()
        if (result.get("slug") != _WORKLOAD_SLUG or result.get("verdict") != task["result"]["verdict"]
                or result.get("win_bar_met") != "false" or result.get("default_on") != "false"
                or result.get("strategic_merge") != "false" or retained["diff.patch"] or retained["uncommitted.patch"]
                or any(f"- {key}:" not in "\n".join(meta) or
                       [line.split(":", 1)[1].strip() for line in meta if line.startswith(f"- {key}:")] != [_WORKLOAD_SEED]
                       for key in ("base", "head"))):
            raise ContinuationError("archive cannot retroactively admit source, a win or default ON")
        prospective = existing_source.committed(repo, _WORKLOAD_NEXT, _WORKLOAD_NEXT_SHA)
        bindings[_WORKLOAD_NEXT] = _WORKLOAD_NEXT_SHA
        next_front = collect.parse_front_matter(prospective.decode())
        compiled = compile_task_contract(repo / _WORKLOAD_NEXT, strict=True, repo_root=repo)
        full = expected_review["corrected_workload"]
        if (next_front.get("workload") != full or compiled["target"]["workload"] != full
                or compiled["lifecycle"]["target_id"] != _WORKLOAD_TARGET["id"]
                or any(compiled["target"].get(k) != _WORKLOAD_TARGET[k] for k in ("model", "hardware"))):
            raise ContinuationError("prospective task does not preserve the intended exact target")

        before = st.to_dict()
        after = copy.deepcopy(before)
        after["target_identity"]["workload"] = full
        root = state.campaign_dir(name) / "workload-binding-recovery"
        if root.exists() or root.is_symlink():
            raise ContinuationError("immutable workload recovery receipt already exists")
        record = {"schema_version": 1, "campaign": name, "utc": state.utcnow(),
            "reviewed_main_commit": _git(repo, "rev-parse", "main").decode().strip(),
            "evidence_bindings": bindings, "before_state_sha256": _digest(_json_bytes(before)),
            "after_state_sha256": _digest(_json_bytes(after)), "changed_field": "target_identity.workload",
            "old_workload": _WORKLOAD_OLD, "corrected_workload": full,
            "disposition": expected_review["disposition"], "dry_run": dry_run}
        event = events.make_event(type="workload_binding_recovered", slug=_WORKLOAD_SLUG,
            summary="Repaired initial folded workload identity only; archived invalid task and all clocks/source remain unchanged.",
            artifacts=[evidence_path, (root / "receipt.json").relative_to(repo).as_posix()])
        if not dry_run:
            root.mkdir()
            for filename, payload in (("before-state.json", before), ("after-state.json", after), ("receipt.json", record)):
                with (root / filename).open("xb") as handle:
                    handle.write(_json_bytes(payload))
            st.target_identity = after["target_identity"]
            state.save(st)
            events.append(name, event)
        return record


_ORIGINAL_WINDOW_FIELDS = {"schema_version", "campaign", "created_utc", "max_wall_hours",
    "authorization_path", "authorization_sha256", "start_utc", "deadline_utc", "source_search_cutoff_utc"}


def verify_original_window(st, *, repo):
    """A state record cannot replace its committed owner-clock authority."""
    record = st.original_window
    if not lifecycle._COMMIT_RE.fullmatch(str(record.get("review_commit", ""))):
        raise ContinuationError("original window requires an exact committed review")
    spec = json.loads(_committed(repo, record["review_commit"], record["spec_path"], record["spec_sha256"]))
    if (set(spec) != _ORIGINAL_WINDOW_FIELDS or spec["schema_version"] != 1 or spec["campaign"] != st.name
            or spec["created_utc"] != st.created_utc or spec["max_wall_hours"] != st.budget["max_wall_hours"]
            or spec["authorization_path"] != st.objective_path or record.get("stage") != "original"
            or any(record.get(key) != spec[key] for key in
                   ("start_utc", "deadline_utc", "source_search_cutoff_utc", "authorization_path", "authorization_sha256"))):
        raise ContinuationError("original window differs from its committed owner authority")
    _committed(repo, record["review_commit"], spec["authorization_path"], spec["authorization_sha256"])
    _git(repo, "merge-base", "--is-ancestor", record["review_commit"], "main")
    st.wall_window()


def bind_original_window(name, spec_path, *, repo, dry_run=False, now=None):
    """Shorten the original lifecycle-v1 clock; never reseed or extend it."""
    with state.campaign_lock(name):
        st = state.load(name)
        if (st.lifecycle_policy_version != 1 or st.substrate_kind not in {"projection", "existing_target"}
                or st.continuations or st.original_window or st.promotion
                or st.status not in {"running", "replan_required"}):
            raise ContinuationError("original clock binding requires an unbound live projection or existing-target campaign")
        if st.running_tasks() or any(task.get("status") not in state.TERMINAL_STATES
                                    or task.get("merge", {}).get("archived") is not True for task in st.tasks.values()):
            raise ContinuationError("original clock binding requires all tasks terminal and archived")
        lifecycle.validate_state(st, repo=repo)
        relative = _path(str(spec_path))
        review = _git(repo, "rev-parse", "main").decode().strip()
        raw = _committed(repo, review, relative)
        if (repo / relative).is_symlink() or (repo / relative).read_bytes() != raw:
            raise ContinuationError("original window spec must be committed unchanged on main")
        spec = json.loads(raw)
        if set(spec) != _ORIGINAL_WINDOW_FIELDS:
            raise ContinuationError("original window spec has undocumented fields")
        before = state.state_path(name).read_bytes()
        record = {"stage": "original", "review_commit": review, "spec_path": relative,
                  "spec_sha256": _digest(raw), "before_state_sha256": _digest(before),
                  "bound_utc": (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  **{key: spec[key] for key in ("start_utc", "deadline_utc", "source_search_cutoff_utc",
                                              "authorization_path", "authorization_sha256")}}
        st.original_window = record
        verify_original_window(st, repo=repo)
        start, end = st.wall_window()
        current = now or dt.datetime.now(dt.timezone.utc)
        if not start <= current < _parse(record["source_search_cutoff_utc"]) < end:
            raise ContinuationError("original clock binding requires remaining source and delivery time")
        for path in ("orchestrate/campaign/continuation.py", "orchestrate/campaign/state.py", "orchestrate/campaign/cli.py"):
            if _committed(repo, review, path) != (repo / path).read_bytes():
                raise ContinuationError("original-window tooling must be committed unchanged on main")
        if dry_run:
            return {**record, "dry_run": True}
        event = events.make_event(type="window_bound", slug="-", verdict="UNKNOWN",
            summary=f"Committed earlier original owner clock {record['start_utc']}..{record['deadline_utc']}; source cutoff {record['source_search_cutoff_utc']}; init time, counters, source and task history preserved.",
            artifacts=[relative, f"campaigns/{name}/original-window-binding/receipt.json"])
        folder = state.campaign_dir(name) / "original-window-binding"
        folder.mkdir(exist_ok=True)
        (folder / "before-state.json").write_bytes(before)
        (folder / "receipt.json").write_bytes(_json_bytes(record))
        state.save(st)
        events.append(name, event)
        return record


_SEMANTIC_BINDING_FIELDS = {"schema_version", "campaign", "slug", "task_sha256",
    "contract_sha256", "base_commit", "target_id", "gate_module",
    "prior_verify_env_sha256", "environment", "reason", "evidence_paths"}
_DSPARK_SELECTIONS = {"ENGINETAILOR_SEMANTIC_BASELINE_VARIANT": "candidate",
                     "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": "dspark-on"}


def resolve_task_semantic_binding(task, *, repo):
    """Resolve an additive committed correction; original dispatch pins remain evidence."""
    record = task["semantic_environment_binding"]
    if not lifecycle._COMMIT_RE.fullmatch(str(record.get("review_commit", ""))):
        raise ContinuationError("semantic environment binding requires a committed review")
    spec = json.loads(_committed(repo, record["review_commit"], record["spec_path"], record["spec_sha256"]))
    if (set(spec) != _SEMANTIC_BINDING_FIELDS or spec["schema_version"] != 1
            or spec["campaign"] != record.get("campaign") or spec["slug"] != record.get("slug")
            or spec["base_commit"] != task.get("base_commit") or spec["target_id"] != task.get("target_id")
            or spec["prior_verify_env_sha256"] != _digest(_json_bytes(task["verify_env"]))
            or any(spec[key] != task.get("task_material", {}).get(key)
                   for key in ("task_sha256", "contract_sha256"))):
        raise ContinuationError("semantic environment binding differs from immutable dispatch")
    from . import commit_pin
    ok, error = commit_pin.validate_task_material(task)
    if not ok:
        raise ContinuationError(error)
    contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
    if (spec["gate_module"] != "enginetailor.models.minicpm.gate_dspark"
            or contract["acceptance"]["gate_module"] != spec["gate_module"]
            or contract["lifecycle"]["target_id"] != spec["target_id"]):
        raise ContinuationError("semantic binding requires the unchanged registered DSpark support contract")
    environment = spec["environment"]
    if (not isinstance(environment, dict) or set(environment) != {*_DSPARK_SELECTIONS, "ENGINETAILOR_DSPARK_DRAFT_DIR"}
            or any(environment.get(key) != value for key, value in _DSPARK_SELECTIONS.items())):
        raise ContinuationError("semantic binding must require candidate baseline and DSpark ON; no other override")
    draft = environment["ENGINETAILOR_DSPARK_DRAFT_DIR"]
    if not isinstance(draft, str) or not Path(draft).is_absolute() or not Path(draft).is_dir():
        raise ContinuationError("semantic binding requires an explicit existing absolute draft directory")
    if not spec["reason"].strip() or not spec["evidence_paths"]:
        raise ContinuationError("semantic binding requires a recorded reason and committed evidence")
    for path in spec["evidence_paths"]:
        _committed(repo, record["review_commit"], path)
    from .dispatch import validate_semantic_dispatch_environment
    validate_semantic_dispatch_environment({"gate_module": spec["gate_module"]},
                                          {**task["verify_env"], **environment})
    _git(repo, "merge-base", "--is-ancestor", record["review_commit"], "main")
    return dict(environment)


def bind_task_semantic_environment(name, slug, spec_path, *, repo, dry_run=False):
    """Correct only semantic selectors/draft location without changing a running TASK or budget."""
    with state.campaign_lock(name):
        st = state.load(name)
        lifecycle.validate_state(st, repo=repo)
        task = st.tasks[slug]
        if (st.status != "running" or task.get("status") not in {"queued", "running"}
                or task.get("result") or task.get("verify") or task.get("candidate_commit")
                or task.get("semantic_environment_binding")):
            raise ContinuationError("semantic binding requires an unfinished, unbound dispatched task")
        relative = _path(str(spec_path))
        review = _git(repo, "rev-parse", "main").decode().strip()
        raw = _committed(repo, review, relative)
        if (repo / relative).is_symlink() or (repo / relative).read_bytes() != raw:
            raise ContinuationError("semantic environment spec must be committed unchanged on main")
        record = {"campaign": name, "slug": slug, "review_commit": review, "spec_path": relative,
                  "spec_sha256": _digest(raw), "bound_utc": state.utcnow()}
        before = _json_bytes(task)
        task["semantic_environment_binding"] = record
        environment = resolve_task_semantic_binding(task, repo=repo)
        for path in ("orchestrate/campaign/continuation.py", "orchestrate/campaign/supervisor.py", "orchestrate/campaign/cli.py"):
            if _committed(repo, review, path) != (repo / path).read_bytes():
                raise ContinuationError("semantic binding tooling must be committed unchanged on main")
        if dry_run:
            return {**record, "environment": environment, "dry_run": True}
        folder = state.campaign_dir(name) / "semantic-environment-bindings" / slug
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "before-task.json").write_bytes(before)
        (folder / "receipt.json").write_bytes(_json_bytes({**record, "environment": environment,
                                                          "before_task_sha256": _digest(before)}))
        state.save(st)
        events.append(name, events.make_event(type="environment_bound", slug=slug, verdict="UNKNOWN",
            summary="Committed DSpark ON semantic environment correction; original dispatch environment, TASK/contract, source, lease and budget preserved.",
            artifacts=[relative, f"campaigns/{name}/semantic-environment-bindings/{slug}/receipt.json"]))
        return {**record, "environment": environment}


def validate_plan(st, spec: dict, *, repo: Path, review_commit: str,
                  now: dt.datetime | None = None) -> dict:
    """Read-only preflight; every scope and clock comes from committed review."""
    if spec.get("schema_version") != 1 or spec.get("campaign") != st.name:
        raise ContinuationError("continuation spec schema/campaign mismatch")
    stage = state.validate_name(spec["stage"], "continuation stage")
    if any(item["stage"] == stage for item in st.continuations):
        raise ContinuationError("continuation stage already exists")
    if st.status not in {"escalated", "stopped_incomplete", "complete", "complete_with_skips"}:
        raise ContinuationError("continuation requires a terminal campaign")
    if st.running_tasks() or any(t.get("status") not in state.TERMINAL_STATES for t in st.tasks.values()):
        raise ContinuationError("continuation requires no active tasks")
    if any(t.get("merge", {}).get("archived") is not True for t in st.tasks.values()):
        raise ContinuationError("continuation requires every prior task durably archived")
    if st.promotion:
        raise ContinuationError("delivered/promoted campaigns require existing-target initialization")
    lifecycle.validate_state(st, repo=repo)
    if _digest(_json_bytes(st.to_dict())) != spec["before_state_sha256"]:
        raise ContinuationError("campaign changed after continuation review")
    _committed(repo, review_commit, spec["authorization_path"], spec["authorization_sha256"])
    budget = json.loads(_committed(repo, review_commit, spec["budget_path"], spec["budget_sha256"]))
    start, end = _parse(budget["start_utc"]), _parse(budget["deadline_utc"])
    cutoff = _parse(budget["source_search_cutoff_utc"])
    current = now or dt.datetime.now(dt.timezone.utc)
    if not start <= current < cutoff < end:
        raise ContinuationError("continuation clock is future, expired, or lacks search time")
    if (end - start).total_seconds() != float(budget["additional_wall_hours"]) * 3600:
        raise ContinuationError("continuation duration differs from authorized hours")
    if (end - cutoff).total_seconds() < 90 * 60:
        raise ContinuationError("continuation requires at least 90 minutes final reserve")
    if budget["parent_campaign"] != st.name or budget["original_stage_start_utc"] != st.created_utc:
        raise ContinuationError("continuation parent/original clock mismatch")
    original_end = _parse(st.created_utc) + dt.timedelta(hours=float(st.budget["max_wall_hours"]))
    if _parse(budget["original_stage_deadline_utc"]) != original_end:
        raise ContinuationError("original deadline differs from recorded campaign budget")
    if budget["max_parallel_metal_workers"] != 1 or st.budget["max_parallel_workers"] != 1:
        raise ContinuationError("continuation requires exactly one worker")
    if budget.get("historical_contracts_unchanged") is not True or budget.get("original_frozen_answers_preserved") is not True:
        raise ContinuationError("historical/frozen-original preservation is required")
    if st.counters["dispatched"] >= st.budget["max_tasks"]:
        raise ContinuationError("cumulative task budget already exhausted")
    if st.counters["consecutive_stops"] >= st.budget["max_consecutive_stops"]:
        raise ContinuationError("STOP streak requires a distinct replan; continuation cannot reset counters")
    source = lifecycle.resolve_commit(repo, f"refs/heads/{st.integration_branch}")
    if source != spec["qualified_source_commit"] or source != budget["qualified_starting_source"]:
        raise ContinuationError("qualified source moved or differs from owner budget")
    # Same exact authority as final promotion: read-only, current tip, gate,
    # independent green verification and durable archive. Status is not faked.
    from .promotion import _qualification_task
    task = _qualification_task(st, spec["qualification_task"], source)
    for name in ("META.md", "TASK.md", ".task-contract.json", "RESULT.md", "diff.patch"):
        _committed(repo, review_commit, f"runs/{spec['qualification_task']}/{name}")
    meta = _committed(repo, review_commit, f"runs/{spec['qualification_task']}/META.md").decode()
    if f"- base:        {source}" not in meta or f"- head:        {source}" not in meta:
        raise ContinuationError("archive does not bind exact qualified source")
    if _committed(repo, review_commit, f"runs/{spec['qualification_task']}/diff.patch").strip():
        raise ContinuationError("read-only qualification archive has a source delta")
    seed = lifecycle.resolve_commit(repo, spec["main_seed_commit"])
    _git(repo, "merge-base", "--is-ancestor", seed, "main")
    branch = lifecycle.validate_branch(repo, spec["integration_branch"], label="continuation", namespace="campaign")
    existing = subprocess.run(["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"])
    if existing.returncode == 0:
        raise ContinuationError("continuation branch already exists")
    if Path(spec["integration_worktree"]).exists():
        raise ContinuationError("continuation worktree already exists")
    runtime = spec["runtime_paths"]
    bindings = spec["source_bindings"]
    if not isinstance(runtime, list) or not runtime or len(runtime) != len(set(runtime)) or not set(runtime) <= set(bindings):
        raise ContinuationError("invalid runtime/closure inventory")
    for path in bindings:
        _path(path)
        if not path.startswith("enginetailor/models/") or not path.endswith(".py"):
            raise ContinuationError("source closure must contain target Python files")
        if _digest(_committed(repo, source, path)) != bindings[path]:
            raise ContinuationError(f"qualified closure hash mismatch: {path}")
        if path not in runtime and _committed(repo, seed, path) != _committed(repo, source, path):
            raise ContinuationError(f"trusted main closure differs from qualification: {path}")
    for path in runtime:
        if is_whole_file_protected(path):
            raise ContinuationError(f"cannot re-seed protected infrastructure: {path}")
        entry = _git(repo, "ls-tree", source, "--", path).decode().strip().split()
        if len(entry) < 4 or entry[:2] != ["100644", "blob"]:
            raise ContinuationError(f"runtime path must be a regular Git blob: {path}")
    for path, expected in spec["preserved_inputs"].items():
        _committed(repo, review_commit, path, expected)
        if _digest((repo / path).read_bytes()) != expected:
            raise ContinuationError(f"working frozen input changed: {path}")
    return {
        "stage": stage, "start_utc": budget["start_utc"],
        "deadline_utc": budget["deadline_utc"],
        "source_search_cutoff_utc": budget["source_search_cutoff_utc"],
        "review_commit": review_commit, "main_seed_commit": seed,
        "qualified_source_commit": source,
        "qualification_task": spec["qualification_task"],
        "prior_qualification_sha256": _digest(_json_bytes(task)),
        "integration_branch": branch,
        "integration_worktree": str(Path(spec["integration_worktree"]).resolve()),
        "authorization_path": spec["authorization_path"],
        "authorization_sha256": spec["authorization_sha256"],
        "budget_path": spec["budget_path"], "budget_sha256": spec["budget_sha256"],
        "runtime_paths": runtime, "source_bindings": bindings,
        "preserved_inputs": spec["preserved_inputs"],
        "before_state_sha256": spec["before_state_sha256"],
        "previous_lifecycle": {key: getattr(st, key) for key in (
            "substrate_ref", "substrate_commit", "substrate_kind", "integration_branch",
            "integration_worktree", "integration_head", "status")},
    }


def verify_seed(st, *, repo: Path) -> None:
    """Recheck immutable source/owner edges for dispatch and promotion."""
    if not st.continuations:
        raise lifecycle.LifecycleError("qualified continuation lacks an epoch receipt")
    record = st.continuations[-1]
    try:
        review = record["review_commit"]
        _git(repo, "merge-base", "--is-ancestor", review, "main")
        _git(repo, "merge-base", "--is-ancestor", st.substrate_commit, "main")
        spec = json.loads(_committed(repo, review, record["spec_path"], record["spec_sha256"]))
        for key in ("qualified_source_commit", "main_seed_commit", "qualification_task",
                    "source_bindings", "runtime_paths", "before_state_sha256",
                    "authorization_path", "authorization_sha256", "budget_path", "budget_sha256",
                    "integration_branch", "integration_worktree", "preserved_inputs"):
            if record[key] != spec[key]:
                raise ContinuationError(f"continuation receipt differs from committed spec: {key}")
        if st.substrate_commit != record["main_seed_commit"] or st.integration_branch != record["integration_branch"]:
            raise ContinuationError("continuation current seed/lane differs from receipt")
        if _digest((repo / _path(record["before_state_path"])).read_bytes()) != record["before_state_sha256"]:
            raise ContinuationError("historical before-state artifact changed")
        _committed(repo, review, record["authorization_path"], record["authorization_sha256"])
        budget = json.loads(_committed(repo, review, record["budget_path"], record["budget_sha256"]))
        for key in ("stage", "start_utc", "deadline_utc", "source_search_cutoff_utc"):
            if record[key] != (spec["stage"] if key == "stage" else budget[key]):
                raise ContinuationError("continuation clock/stage differs from committed review")
        if _digest(_json_bytes(st.tasks[record["qualification_task"]])) != record["prior_qualification_sha256"]:
            raise ContinuationError("historical qualification record changed")
        migrated = record["seed_commit"]
        _git(repo, "merge-base", "--is-ancestor", migrated, f"refs/heads/{st.integration_branch}")
        changed = set(_git(repo, "diff", "--name-only", st.substrate_commit, migrated).decode().splitlines())
        if not changed <= set(record["runtime_paths"]):
            raise ContinuationError("seed migration changed non-runtime paths")
        for path, expected in record["source_bindings"].items():
            if _digest(_committed(repo, migrated, path)) != expected or _digest(_committed(repo, record["qualified_source_commit"], path)) != expected:
                raise ContinuationError(f"seed runtime differs from qualified source: {path}")
        for path, expected in record["preserved_inputs"].items():
            _committed(repo, review, path, expected)
    except (KeyError, ValueError, RuntimeError) as exc:
        raise lifecycle.LifecycleError(f"invalid qualified continuation: {exc}") from exc


def continue_campaign(name: str, spec_path: str, *, repo: Path, dry_run=False) -> dict:
    from . import merge
    with state.campaign_lock(name), merge._merge_lock():
        st = state.load(name)
        if _git(repo, "branch", "--show-current").decode().strip() != "main":
            raise ContinuationError("continuation tooling must run on trusted main")
        _git(repo, "diff", "--quiet")
        _git(repo, "diff", "--cached", "--quiet")
        review = lifecycle.resolve_commit(repo, "main")
        spec_path = _path(spec_path)
        data = _committed(repo, review, spec_path)
        if (repo / spec_path).read_bytes() != data:
            raise ContinuationError("continuation spec must be committed unchanged")
        spec = json.loads(data)
        record = validate_plan(st, spec, repo=repo, review_commit=review)
        record.update(spec_path=spec_path, spec_sha256=_digest(data))
        if dry_run:
            return {**record, "dry_run": True}
        before = _json_bytes(st.to_dict())
        history_path = str(PurePosixPath(spec_path).parent / f"{record['stage']}-before-state.json")
        with (repo / history_path).open("xb") as stream:
            stream.write(before)
        record["before_state_path"] = history_path
        # Separate index: the main index/tree and the old campaign ref are never
        # touched. No arbitrary patch, commit ancestry, control data, or base
        # projection deletion is replayed onto the new lane.
        with tempfile.TemporaryDirectory(prefix="enginetailor-continuation-") as directory:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / "index"))
            _git(repo, "read-tree", record["main_seed_commit"], env=env)
            for path in record["runtime_paths"]:
                fields = _git(repo, "ls-tree", record["qualified_source_commit"], "--", path).decode().split()
                _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{fields[2]},{path}", env=env)
            tree = _git(repo, "write-tree", env=env).decode().strip()
            commit = _git(repo, "commit-tree", tree, "-p", record["main_seed_commit"],
                data=(f"continuation({name}): preserve qualified {record['qualified_source_commit']}\n\n"
                      f"Owner spec {spec_path} sha256={record['spec_sha256']}\n"
                      "No new optimization or hardware qualification claim.\n").encode()).decode().strip()
        record["seed_commit"] = commit
        record["recorded_utc"] = state.utcnow()
        reference = f"refs/heads/{record['integration_branch']}"
        _git(repo, "update-ref", reference, commit, "")
        migrated = copy.deepcopy(st)
        migrated.continuations.append(record)
        migrated.substrate_kind = "qualified_continuation"
        migrated.substrate_ref = record["main_seed_commit"]
        migrated.substrate_commit = record["main_seed_commit"]
        migrated.integration_branch = record["integration_branch"]
        migrated.integration_worktree = record["integration_worktree"]
        migrated.integration_head = commit
        migrated.status = "running"
        migrated.invalidate_frontier()
        try:
            lifecycle.ensure_integration_worktree(migrated, repo=repo)
            state.save(migrated)
        except Exception:
            # Preserve a created worktree for diagnosis; never force-remove it.
            # State is unchanged if worktree/validation failed before save.
            raise
        event = events.make_event(type="owner_continuation", slug="-", verdict="UNKNOWN",
            summary=(f"owner-authorized stage={record['stage']} {record['start_utc']}..{record['deadline_utc']}; "
                     f"qualified byte-preserving seed {record['qualified_source_commit'][:8]}->{commit[:8]}; "
                     "original clock, counters, task archives and originals preserved; fresh-tip qualification required"),
            artifacts=[spec_path, history_path, record["authorization_path"], record["budget_path"]])
        events.append(name, event)
        return {**record, "event_id": event.get("id"), "status": "running", "dry_run": False}
