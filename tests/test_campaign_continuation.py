"""Continuation is a new reviewed epoch, never an admission/clock bypass."""
import contextlib
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess

import pytest
from orchestrate.campaign import continuation as c, iteration, lifecycle, merge, promotion, state, supervisor
from orchestrate.campaign import search_finalize
from orchestrate.campaign import collect


@pytest.fixture
def workload_incident(tmp_path, monkeypatch):
    """Real Git/archive/window/compile boundaries; no model or production state."""
    from orchestrate.campaign import existing_source
    from orchestrate.task_contract import compile_task_contract
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "config", "user.name", "Tests")
    (repo / ".gitignore").write_text("campaign_state.json\ndirection_manifest.json\n.*lock\nevents/\nevents.jsonl\nworkload-binding-recovery/\n")
    seed = commit(repo, "unchanged runtime seed")
    monkeypatch.setattr(c, "_WORKLOAD_SEED", seed)
    name, slug = c._WORKLOAD_CAMPAIGN, c._WORKLOAD_SLUG
    root = repo / c._WORKLOAD_ROOT
    root.mkdir(parents=True)
    owner = root / "OBJECTIVE.md"
    owner.write_text("Owner fixed workload and original clock.\n")
    proofs = {owner.relative_to(repo).as_posix(): c._digest(owner.read_bytes())}
    monkeypatch.setattr(c, "_WORKLOAD_PROOF", proofs)
    st = state.CampaignState(name, created_utc="2026-10-08T00:51:09Z", status="running")
    st.lifecycle_policy_version = 1
    st.target_identity = dict(c._WORKLOAD_TARGET)
    st.substrate_kind = "existing_target"
    st.substrate_ref = st.substrate_commit = st.integration_head = seed
    st.integration_branch = "campaign/" + name
    st.integration_worktree = str(tmp_path / "integration")
    st.target_branch = "target/" + c._WORKLOAD_TARGET["id"]
    st.cleanup_policy = "safe"
    st.objective_path = owner.relative_to(repo).as_posix()
    st.budget["max_wall_hours"] = 12
    st.counters.update(dispatched=1, wins=0, enables=0, stops=1, consecutive_stops=1)
    window = {"schema_version": 1, "campaign": name, "created_utc": st.created_utc,
        "max_wall_hours": 12, "authorization_path": st.objective_path,
        "authorization_sha256": proofs[st.objective_path], "start_utc": "2026-10-08T00:51:03Z",
        "deadline_utc": "2026-10-08T12:51:03Z", "source_search_cutoff_utc": "2026-10-08T10:51:03Z"}
    window_path = root / "OWNER-WINDOW.json"
    window_path.write_bytes(c._json_bytes(window))
    policy = dict(existing_source.CAMPAIGNS[name], window_sha256=c._digest(window_path.read_bytes()))
    monkeypatch.setitem(existing_source.CAMPAIGNS, name, policy)
    window_commit = commit(repo, "reviewed owner window")
    st.original_window = {**window, "stage": "original", "review_commit": window_commit,
        "spec_path": window_path.relative_to(repo).as_posix(), "spec_sha256": policy["window_sha256"]}
    git(repo, "worktree", "add", "-qb", st.integration_branch, st.integration_worktree, seed)
    text = f"""---
task_contract_version: 2
change_class: measurement
source_change_paths: ''
integration_policy: archive_only
model: {c._WORKLOAD_TARGET['model']}
hardware: {c._WORKLOAD_TARGET['hardware']}
workload: {c._WORKLOAD_OLD}
  {c._WORKLOAD_SUFFIX}
primary_metric: latency_ms
metric_direction: lower
benchmark_command: python -m enginetailor.models.minicpm.bench_dspark
benchmark_repeats: 40
guardrail_command: python -m enginetailor.models.minicpm.gate_performance_final --negative-control
noise_budget: paired complete40
win_bar: >=5% e2e
headroom_citation: frozen profile
budget_limit: 90min
gate_module: enginetailor.models.minicpm.gate_performance_final
gate_command: python -m enginetailor.models.minicpm.gate_performance_final
precision: bf16
lifecycle_policy_version: 1
target_id: {c._WORKLOAD_TARGET['id']}
---
"""
    tasks = root / "tasks"
    tasks.mkdir()
    original = tasks / (slug + ".md")
    original.write_text(text)
    original_raw = original.read_bytes()
    contract_raw = c._json_bytes(compile_task_contract(original, strict=True, repo_root=repo))
    task_sha, contract_sha = c._digest(original_raw), c._digest(contract_raw)
    monkeypatch.setattr(c, "_WORKLOAD_TASK_SHA", task_sha)
    monkeypatch.setattr(c, "_WORKLOAD_CONTRACT_SHA", contract_sha)
    snapshot = root / "dispatch-snapshots" / f"{slug}-{task_sha[:12]}-{contract_sha[:12]}"
    snapshot.mkdir(parents=True)
    archive = repo / "runs" / slug
    archive.mkdir(parents=True)
    for parent, first, second in ((snapshot, "TASK.md", "task-contract.json"), (archive, "TASK.md", ".task-contract.json")):
        (parent / first).write_bytes(original_raw)
        (parent / second).write_bytes(contract_raw)
    (archive / "RESULT.md").write_text(f"---\nslug: {slug}\nverdict: STOP\ngate: PASS\nwin_bar_met: false\ndefault_on: false\nstrategic_merge: false\n---\nHistorical worker claim; no statistical admission.\n")
    (archive / "META.md").write_text(f"- base: {seed}\n- head: {seed}\n")
    for file in ("diff.patch", "uncommitted.patch"):
        (archive / file).write_text("")
    corrected = repo / c._WORKLOAD_NEXT
    corrected.write_text(text.replace("\n  " + c._WORKLOAD_SUFFIX, " " + c._WORKLOAD_SUFFIX))
    next_sha = c._digest(corrected.read_bytes())
    monkeypatch.setattr(c, "_WORKLOAD_NEXT_SHA", next_sha)
    st.tasks[slug] = {"status": "archived", "base_commit": seed, "candidate_commit": seed,
        "change_class": "measurement", "integration_policy": "archive_only", "source_change_paths": [],
        "result": {"verdict": "STOP", "gate": "PASS"}, "merge": {"action": "archive", "archived": True},
        "task_material": {"task_sha256": task_sha, "contract_sha256": contract_sha,
            "task_snapshot": str(snapshot / "TASK.md"), "contract_snapshot": str(snapshot / "task-contract.json")}}
    review = {"schema_version": 1, "kind": "astra_initial_workload_recovery", "campaign": name,
        "target_identity_before": dict(c._WORKLOAD_TARGET), "seed_commit": seed, "first_task": slug,
        "first_task_sha256": task_sha, "first_contract_sha256": contract_sha,
        "corrected_task_path": c._WORKLOAD_NEXT, "corrected_task_sha256": next_sha,
        "corrected_workload": c._WORKLOAD_OLD + " " + c._WORKLOAD_SUFFIX,
        "disposition": "identity_repair_only_no_retrospective_acceptance", "verdict": "PASS",
        "reviewer": "independent CPU reviewer", "reason": "Exact first-field truncation proved from retained TASK."}
    path = c._WORKLOAD_ROOT + "/preparation/WORKLOAD-BINDING-RECOVERY-REVIEW.json"
    (repo / path).parent.mkdir()
    (repo / path).write_bytes(c._json_bytes(review))
    commit(repo, "immutable incident archive and independently reviewed repair")
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    state.save(st)
    return repo, st, path, review


def recover_workload(fixture, **kwargs):
    repo, st, path, _ = fixture
    return c.recover_initial_workload(st.name, path, c._digest((repo / path).read_bytes()),
        repo=repo, now=c._parse("2026-10-08T01:40:00Z"), **kwargs)


def test_initial_workload_recovery_changes_only_identity_and_retains_receipt(workload_incident):
    repo, st, _, review = workload_incident
    before = st.to_dict()
    refs = git(repo, "show-ref")
    evidence = {p: p.read_bytes() for p in (repo / "runs").rglob("*") if p.is_file()}
    record = recover_workload(workload_incident)
    expected = copy.deepcopy(before)
    expected["target_identity"]["workload"] = review["corrected_workload"]
    assert state.load(st.name).to_dict() == expected
    assert git(repo, "show-ref") == refs
    assert all(path.read_bytes() == raw for path, raw in evidence.items())
    root = repo / c._WORKLOAD_ROOT / "workload-binding-recovery"
    assert json.loads((root / "before-state.json").read_bytes()) == before
    assert json.loads((root / "after-state.json").read_bytes()) == expected
    assert record["before_state_sha256"] == c._digest(c._json_bytes(before))
    assert record["after_state_sha256"] == c._digest(c._json_bytes(expected))
    event = json.loads(next((repo / c._WORKLOAD_ROOT / "events").glob("*.json")).read_bytes())
    assert event["type"] == "workload_binding_recovered" and event["gate"] == "n/a"
    with pytest.raises(ValueError):
        recover_workload(workload_incident)


def test_initial_workload_recovery_dry_run_and_normal_drift_rejection(workload_incident):
    repo, st, _, review = workload_incident
    before = state.state_path(st.name).read_bytes()
    incoming = {k: v for k, v in st.target_identity.items() if k != "id"}
    incoming["workload"] = review["corrected_workload"]
    with pytest.raises(lifecycle.LifecycleError, match="task target differs"):
        lifecycle.bind_task_target(st, incoming)
    record = recover_workload(workload_incident, dry_run=True)
    assert record["dry_run"] is True
    assert state.state_path(st.name).read_bytes() == before
    assert not (repo / c._WORKLOAD_ROOT / "workload-binding-recovery").exists()
    recover_workload(workload_incident)
    after = state.load(st.name)
    lifecycle.bind_task_target(after, incoming)
    incoming["workload"] += "; changed"
    with pytest.raises(lifecycle.LifecycleError, match="task target differs"):
        lifecycle.bind_task_target(after, incoming)


def test_initial_workload_recovery_allows_archived_fail_without_reinterpreting_it(workload_incident):
    repo, st, _, _ = workload_incident
    st.tasks[c._WORKLOAD_SLUG]["result"] = {"verdict": "FAIL", "gate": "FAIL"}
    result = repo / "runs" / c._WORKLOAD_SLUG / "RESULT.md"
    result.write_text(result.read_text().replace("verdict: STOP", "verdict: FAIL").replace("gate: PASS", "gate: FAIL"))
    commit(repo, "retain failed read-only task")
    state.save(st)
    recover_workload(workload_incident)
    assert state.load(st.name).tasks[c._WORKLOAD_SLUG]["result"] == {"verdict": "FAIL", "gate": "FAIL"}


@pytest.mark.parametrize("bad", ["foreign-campaign", "foreign-path", "digest", "expired"])
def test_initial_workload_recovery_rejects_other_authority(workload_incident, bad):
    repo, st, path, _ = workload_incident
    name, digest, now = st.name, c._digest((repo / path).read_bytes()), c._parse("2026-10-08T01:40:00Z")
    if bad == "foreign-campaign":
        st.name = name = "minicpm5-m4-performance-12h-20261007"
        state.save(st)
    elif bad == "foreign-path": path = path.replace("WORKLOAD-BINDING", "COPIED-WORKLOAD-BINDING")
    elif bad == "digest": digest = "0" * 64
    else: now = c._parse("2026-10-08T10:51:03Z")
    before = state.state_path(name).read_bytes()
    with pytest.raises(ValueError):
        c.recover_initial_workload(name, path, digest, repo=repo, now=now)
    assert state.state_path(name).read_bytes() == before


def test_initial_workload_recovery_cli_routes_explicit_hashed_review(monkeypatch, capsys):
    from orchestrate.campaign import cli
    seen = {}
    def recover(name, path, digest, **kwargs):
        seen.update(name=name, path=path, digest=digest, **kwargs)
        return {"dry_run": True}
    monkeypatch.setattr(c, "recover_initial_workload", recover)
    assert cli.main(["recover-initial-workload", "--name", c._WORKLOAD_CAMPAIGN,
        "--evidence-path", "review.json", "--sha256", "a" * 64, "--dry-run"]) == 0
    assert seen == {"name": c._WORKLOAD_CAMPAIGN, "path": "review.json", "digest": "a" * 64,
                    "repo": cli.REPO, "dry_run": True}
    assert json.loads(capsys.readouterr().out)["dry_run"] is True


@pytest.mark.parametrize("bad", ["active", "not-archived", "merge", "win", "source", "candidate", "second-task",
    "target", "hardware", "workload", "seed", "promotion", "floor", "phase", "clock", "cutoff", "continuation",
    "dirty-integration", "snapshot-path", "snapshot-bytes", "snapshot-symlink", "archive-bytes", "archive-win",
    "diff", "uncommitted-source", "archive-head", "review-uncommitted", "review-symlink", "review-wrong-slug",
    "review-wrong-workload", "next-task", "owner-changed", "already-receipted"])
def test_initial_workload_recovery_refuses_without_mutation(workload_incident, bad):
    repo, st, path, review = workload_incident
    task = st.tasks[c._WORKLOAD_SLUG]
    archive = repo / "runs" / c._WORKLOAD_SLUG
    if bad == "active": task["status"] = "verify"
    elif bad == "not-archived": task["merge"]["archived"] = False
    elif bad == "merge": task["merge"]["action"] = "merge"
    elif bad == "win": task["result"]["verdict"] = "WIN"
    elif bad == "source": task["source_change_paths"] = ["engine.py"]
    elif bad == "candidate": task["candidate_commit"] = git(repo, "rev-parse", "main")
    elif bad == "second-task": st.tasks["another"] = copy.deepcopy(task)
    elif bad in {"target", "hardware", "workload"}: st.target_identity[{"target": "id"}.get(bad, bad)] += " changed"
    elif bad == "seed": st.substrate_commit = git(repo, "rev-parse", "main")
    elif bad == "promotion": st.promotion = {"status": "promoted"}
    elif bad == "floor": st.floor_progress = {"correctness_baseline": {"status": "complete"}}
    elif bad == "phase": st.phase_index = 1
    elif bad == "clock": st.created_utc = "2026-10-08T00:51:10Z"
    elif bad == "cutoff": st.original_window["source_search_cutoff_utc"] = "2026-10-08T11:51:03Z"
    elif bad == "continuation": st.continuations = [{"start_utc": "2026-10-08T00:51:03Z", "deadline_utc": "2026-10-09T00:51:03Z", "additional_wall_hours": 24}]
    elif bad == "dirty-integration": (Path(st.integration_worktree) / "untracked").write_text("dirty")
    elif bad == "snapshot-path": task["task_material"]["task_snapshot"] = str(archive / "TASK.md")
    elif bad in {"snapshot-bytes", "snapshot-symlink"}:
        snapshot = Path(task["task_material"]["task_snapshot"])
        snapshot.unlink()
        if bad == "snapshot-bytes": snapshot.write_text("changed")
        else: snapshot.symlink_to(archive / "TASK.md")
    elif bad in {"archive-bytes", "archive-win", "diff", "uncommitted-source", "archive-head"}:
        if bad == "archive-bytes": (archive / "TASK.md").write_text("changed")
        elif bad == "archive-win": (archive / "RESULT.md").write_text((archive / "RESULT.md").read_text().replace("win_bar_met: false", "win_bar_met: true"))
        elif bad == "archive-head": (archive / "META.md").write_text("- base: " + c._WORKLOAD_SEED + "\n- head: " + git(repo, "rev-parse", "main") + "\n")
        else: (archive / ("diff.patch" if bad == "diff" else "uncommitted.patch")).write_text("runtime delta")
        commit(repo, "bad archive must still be rejected even when committed")
    elif bad.startswith("review-"):
        if bad == "review-symlink":
            actual = repo / (path + ".actual")
            (repo / path).rename(actual)
            (repo / path).symlink_to(actual)
        else:
            if bad == "review-wrong-slug": review["first_task"] += "-other"
            elif bad == "review-wrong-workload": review["corrected_workload"] += "; relaxed"
            else: review["reason"] += " uncommitted"
            (repo / path).write_bytes(c._json_bytes(review))
            if bad != "review-uncommitted": commit(repo, "bad review")
    elif bad == "next-task":
        (repo / c._WORKLOAD_NEXT).write_text((repo / c._WORKLOAD_NEXT).read_text().replace(c._WORKLOAD_SUFFIX, "shortened"))
        commit(repo, "changed prospective task")
    elif bad == "owner-changed":
        (repo / st.objective_path).write_text("new owner clock/workload")
        commit(repo, "changed authority")
    elif bad == "already-receipted": (repo / c._WORKLOAD_ROOT / "workload-binding-recovery").mkdir()
    state.save(st)
    before = state.state_path(st.name).read_bytes()
    refs = git(repo, "show-ref")
    with pytest.raises((ValueError, OSError, lifecycle.LifecycleError)):
        recover_workload(workload_incident)
    assert state.state_path(st.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    assert not list((repo / c._WORKLOAD_ROOT / "events").glob("*.json"))


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def commit(repo, message):
    git(repo, "add", ".")
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


def qualify(st, slug, head):
    st.tasks[slug] = {"status": "archived", "change_class": "measurement",
        "integration_policy": "archive_only", "base_commit": head, "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head}, "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"}}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "config", "user.name", "Tests")
    prefix = "enginetailor/models/minicpm/"
    (repo / prefix).mkdir(parents=True)
    (repo / prefix / "reference.py").write_text("ORACLE = 1\n")
    (repo / "frozen.json").write_text('{"original":true}\n')
    origin = commit(repo, "trusted judges")
    git(repo, "switch", "-qc", "campaign/old")
    (repo / prefix / "engine.py").write_text("ENGINE = 2\n")
    (repo / prefix / "candidate.py").write_text("CANDIDATE = 3\n")
    (repo / "campaigns/old").mkdir(parents=True)
    (repo / "campaigns/old/control.md").write_text("not runtime\n")
    source = commit(repo, "previous qualified source and historical control")
    git(repo, "switch", "-q", "main")
    archive = repo / "runs/final-check"
    archive.mkdir(parents=True)
    (archive / "META.md").write_text(f"- base:        {source}\n- head:        {source}\n")
    for name in ("TASK.md", "RESULT.md", ".task-contract.json"):
        (archive / name).write_text("archived\n")
    (archive / "diff.patch").write_text("")
    root = repo / "campaigns/old/continuation"
    root.mkdir(parents=True)
    (root / "OWNER.md").write_text("Owner authorizes a new 24h epoch and reviewed recovery.\n")
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    fmt = lambda x: x.strftime("%Y-%m-%dT%H:%M:%SZ")
    start = now - dt.timedelta(minutes=1)
    st = state.CampaignState("old", created_utc=fmt(now - dt.timedelta(days=2)), status="escalated")
    st.lifecycle_policy_version = 1
    st.target_identity = {"id": "M-H-W", "model": "M", "hardware": "H", "workload": "W"}
    st.substrate_kind = "existing_target"
    st.substrate_ref = st.substrate_commit = origin
    st.integration_branch = "campaign/old"
    st.integration_worktree = str(tmp_path / "old-integration")
    st.integration_head = source
    st.target_branch = "target/M-H-W"
    st.cleanup_policy = "safe"
    st.budget.update(max_wall_hours=18, max_parallel_workers=1)
    st.counters.update(dispatched=1, stops=1)
    qualify(st, "final-check", source)
    budget = {"parent_campaign": "old", "original_stage_start_utc": st.created_utc,
        "original_stage_deadline_utc": fmt(c._parse(st.created_utc) + dt.timedelta(hours=18)),
        "start_utc": fmt(start), "deadline_utc": fmt(start + dt.timedelta(hours=24)),
        "source_search_cutoff_utc": fmt(start + dt.timedelta(hours=22.5)),
        "additional_wall_hours": 24, "max_parallel_metal_workers": 1,
        "historical_contracts_unchanged": True, "original_frozen_answers_preserved": True,
        "qualified_starting_source": source}
    (root / "budget.json").write_bytes(c._json_bytes(budget))
    seed = commit(repo, "trusted archive and owner authorization")
    bindings = {prefix + name: c._digest(c._committed(repo, source, prefix + name))
                for name in ("engine.py", "candidate.py", "reference.py")}
    spec = {"schema_version": 1, "campaign": "old", "stage": "additional-24h",
        "before_state_sha256": c._digest(c._json_bytes(st.to_dict())),
        "authorization_path": "campaigns/old/continuation/OWNER.md",
        "authorization_sha256": c._digest((root / "OWNER.md").read_bytes()),
        "budget_path": "campaigns/old/continuation/budget.json",
        "budget_sha256": c._digest((root / "budget.json").read_bytes()),
        "qualified_source_commit": source, "qualification_task": "final-check",
        "main_seed_commit": seed, "integration_branch": "campaign/old-additional-24h",
        "integration_worktree": str(tmp_path / "new-integration"),
        "runtime_paths": [prefix + "engine.py", prefix + "candidate.py"],
        "source_bindings": bindings, "preserved_inputs": {"frozen.json": c._digest((repo / "frozen.json").read_bytes())}}
    (root / "spec.json").write_bytes(c._json_bytes(spec))
    review = commit(repo, "reviewed continuation spec")
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    monkeypatch.setattr(merge, "_merge_lock", contextlib.nullcontext)
    state.save(st)
    return repo, st, spec, review


def test_dry_run_preserves_all_refs_state_and_main_index(prepared):
    repo, st, spec, review = prepared
    before = state.state_path(st.name).read_bytes()
    refs = git(repo, "show-ref")
    result = c.continue_campaign(st.name, "campaigns/old/continuation/spec.json", repo=repo, dry_run=True)
    assert result["dry_run"] is True
    assert git(repo, "show-ref") == refs
    assert state.state_path(st.name).read_bytes() == before
    assert not list((repo / "campaigns/old/continuation").glob("*-before-state.json"))


def test_seed_is_exact_qualified_runtime_without_historical_control_and_originals(prepared):
    repo, old, spec, review = prepared
    result = c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    assert current.status == "running"
    assert current.created_utc == old.created_utc
    assert current.budget == old.budget and current.counters == old.counters and current.tasks == old.tasks
    assert git(repo, "rev-parse", "campaign/old") == spec["qualified_source_commit"]
    assert git(repo, "rev-parse", "main") == review
    assert set(git(repo, "diff", "--name-only", spec["main_seed_commit"], result["seed_commit"]).splitlines()) == set(spec["runtime_paths"])
    for path in spec["source_bindings"]:
        assert c._committed(repo, result["seed_commit"], path) == c._committed(repo, spec["qualified_source_commit"], path)
    lifecycle.validate_state(current, repo=repo)
    assert iteration.campaign_stop_condition(current) is None
    assert supervisor._campaign_deadline(current) == current.wall_window()[1].timestamp()
    at_end = current.wall_window()[1]
    assert iteration.campaign_stop_condition(current, now_utc=at_end)["kind"] == "budget"
    assert json.loads((repo / result["before_state_path"]).read_bytes()) == old.to_dict()
    current.status = "stopped_incomplete"
    with pytest.raises(promotion.PromotionError, match="current integration tip"):
        promotion.validate(current, "final-check", repo=repo)
    qualify(current, "fresh-check", result["seed_commit"])
    plan = promotion.validate(current, "fresh-check", repo=repo)
    assert set(plan["changed_paths"]) == set(spec["runtime_paths"])
    (repo / spec["runtime_paths"][0]).write_text("owner main drift\n")
    commit(repo, "concurrent main runtime edit")
    with pytest.raises(promotion.PromotionError, match="main changed"):
        promotion.validate(current, "fresh-check", repo=repo)


@pytest.mark.parametrize("mutation,match", [
    ("expired", "expired"), ("future", "future"), ("clock-reset", "original"),
    ("no-reserve", "90 minutes"), ("moved-source", "qualified source"),
    ("bad-binding", "closure hash"), ("protected", "protected infrastructure"),
    ("red-gate", "independent green"), ("active-task", "no active"),
    ("counters-reset", "campaign changed"), ("stop-streak", "STOP streak"),
])
def test_refuses_invalid_authority_without_mutation(prepared, mutation, match):
    repo, st, spec, review = prepared
    spec = copy.deepcopy(spec)
    now = dt.datetime.now(dt.timezone.utc)
    if mutation in {"expired", "future", "no-reserve", "clock-reset"}:
        budget = json.loads((repo / spec["budget_path"]).read_bytes())
        if mutation == "expired":
            now = c._parse(budget["deadline_utc"]) + dt.timedelta(seconds=1)
        elif mutation == "future":
            now = c._parse(budget["start_utc"]) - dt.timedelta(seconds=1)
        elif mutation == "no-reserve":
            budget["source_search_cutoff_utc"] = (c._parse(budget["deadline_utc"]) - dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            budget["original_stage_start_utc"] = budget["start_utc"]
        (repo / spec["budget_path"]).write_bytes(c._json_bytes(budget))
        spec["budget_sha256"] = c._digest((repo / spec["budget_path"]).read_bytes())
        review = commit(repo, "test invalid budget")
    elif mutation == "moved-source":
        spec["qualified_source_commit"] = spec["main_seed_commit"]
    elif mutation == "bad-binding":
        spec["source_bindings"][spec["runtime_paths"][0]] = "0" * 64
    elif mutation == "protected":
        spec["runtime_paths"].append("enginetailor/models/minicpm/reference.py")
    elif mutation == "red-gate":
        st.tasks["final-check"]["verify"]["green"] = False
        spec["before_state_sha256"] = c._digest(c._json_bytes(st.to_dict()))
    elif mutation == "active-task":
        st.tasks["working"] = {"status": "running"}
    elif mutation == "counters-reset":
        st.counters["dispatched"] = 0
    elif mutation == "stop-streak":
        st.counters["consecutive_stops"] = 3
        spec["before_state_sha256"] = c._digest(c._json_bytes(st.to_dict()))
    before_refs = git(repo, "show-ref")
    with pytest.raises((ValueError, RuntimeError), match=match):
        c.validate_plan(st, spec, repo=repo, review_commit=review, now=now)
    assert git(repo, "show-ref") == before_refs


def test_receipt_tampering_and_repeated_stage_are_rejected(prepared):
    repo, old, spec, review = prepared
    c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    with pytest.raises(ValueError, match="already exists"):
        c.validate_plan(current, spec, repo=repo, review_commit=review)
    current.continuations[-1]["deadline_utc"] = "2099-01-01T00:00:00Z"
    with pytest.raises(lifecycle.LifecycleError, match="clock/stage"):
        lifecycle.validate_state(current, repo=repo)


@pytest.fixture
def final_reserve(prepared):
    repo, old, spec, review = prepared
    c.continue_campaign(old.name, "campaigns/old/continuation/spec.json", repo=repo)
    current = state.load(old.name)
    qualify(current, "new-final", current.integration_head)
    archive = repo / "runs/new-final"
    archive.mkdir(parents=True)
    head = current.integration_head
    (archive / "RESULT.md").write_text(f"---\nslug: new-final\nverdict: STOP\ngate: PASS\ndefault_on: false\ncandidate_commit: {head}\nsuccessful_source_qualification: true\n---\nFresh exact-tip qualification.\nTASK-DONE new-final\n")
    (archive / "META.md").write_text(f"- base:        {head}\n- head:        {head}\n")
    (archive / "diff.patch").write_text("")
    # supervisor.tick persists only these compact fields, not collect's full
    # front_matter object (see supervisor.py's collecting transition).
    summary = collect.collect(archive / "RESULT.md")
    current.tasks["new-final"]["result"] = {
        "verdict": summary["verdict"], "gate": summary["gate"],
        "collected_utc": state.utcnow(), "candidate_commit": head,
    }
    current.directions["unresolved"] = {"status": "todo", "reason": "measurement missing"}
    evidence = repo / "campaigns/old/closeout.md"
    evidence.write_text("Exact source qualified; scientific directions remain unresolved.\n")
    source_root = Path(__file__).resolve().parents[1]
    for path in ("orchestrate/campaign/search_finalize.py", "orchestrate/campaign/cli.py"):
        dest = repo / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((source_root / path).read_bytes())
    commit(repo, "reviewed finalization tooling and closeout")
    state.save(current)
    now = c._parse(current.continuations[-1]["source_search_cutoff_utc"]) + dt.timedelta(seconds=1)
    return repo, current, now


def test_source_finalize_dry_run_then_stop_preserves_search_and_clock(final_reserve):
    repo, current, now = final_reserve
    before = state.state_path(current.name).read_bytes()
    refs = git(repo, "show-ref")
    evidence = ["campaigns/old/closeout.md"]
    dry = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now, dry_run=True)
    assert dry["status"] == "stopped_incomplete" and not dry["scientific_completion"]
    assert state.state_path(current.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    result = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    after = state.load(current.name).to_dict()
    expected = current.to_dict()
    expected["status"] = "stopped_incomplete"
    assert after == expected
    assert (repo / result["receipt"]).is_file()
    assert result["directions_unresolved"] and not result["public_delivery_qualified"]


def test_source_refinalize_preserves_committed_prior_receipt_and_state(final_reserve):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    first = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    path = repo / first["receipt"]
    raw = path.read_bytes()
    commit(repo, "retain first closeout")
    # Simulate only supported owner-reopen's status transition. All actual
    # finalizer lifecycle, task, clock and material checks still run.
    reopened = state.load(current.name)
    reopened.status = "running"
    state.save(reopened)
    before = state.state_path(current.name).read_bytes()
    later = now + dt.timedelta(seconds=1)
    dry = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=later, dry_run=True)
    assert state.state_path(current.name).read_bytes() == before
    assert dry["previous_closeout"] == {"path": first["receipt"], "sha256": hashlib.sha256(raw).hexdigest()}
    second = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=later)
    assert second["receipt"] != first["receipt"] and path.read_bytes() == raw
    expected = reopened.to_dict()
    expected["status"] = "stopped_incomplete"
    assert state.load(current.name).to_dict() == expected
    assert len(list(path.parent.glob("*.json"))) == 2


@pytest.mark.parametrize("bad", ["uncommitted", "local-tamper", "symlink", "foreign-window", "future", "missing-timestamp"])
def test_source_refinalize_rejects_unbound_prior_without_mutation(final_reserve, bad):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    first = search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    path = repo / first["receipt"]
    if bad in {"foreign-window", "future", "missing-timestamp"}:
        data = json.loads(path.read_bytes())
        if bad == "missing-timestamp":
            data.pop("finalized_utc")
        else:
            data["hard_deadline_utc" if bad == "foreign-window" else "finalized_utc"] = "2099-01-01T00:00:00Z"
        path.write_bytes(c._json_bytes(data))
    if bad != "uncommitted":
        commit(repo, "retain prior closeout")
    if bad == "local-tamper":
        path.write_text(path.read_text()+" ")
    elif bad == "symlink":
        retained = path.with_suffix(".retained")
        path.rename(retained)
        path.symlink_to(retained)
    reopened = state.load(current.name)
    reopened.status = "running"
    state.save(reopened)
    before = state.state_path(current.name).read_bytes()
    files = list(path.parent.iterdir())
    with pytest.raises((ValueError, RuntimeError)):
        search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now+dt.timedelta(seconds=1))
    assert state.state_path(current.name).read_bytes() == before
    assert list(path.parent.iterdir()) == files


def original_window_spec(repo, st, *, start, end, cutoff):
    fmt = lambda value: value.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.objective_path = "campaigns/old/OWNER-ORIGINAL.md"
    owner = repo / st.objective_path
    owner.write_text(f"Owner original window {fmt(start)}..{fmt(end)}; source cutoff {fmt(cutoff)}. Init cannot extend it.\n")
    spec = {"schema_version": 1, "campaign": st.name, "created_utc": st.created_utc,
            "max_wall_hours": st.budget["max_wall_hours"], "authorization_path": st.objective_path,
            "authorization_sha256": c._digest(owner.read_bytes()), "start_utc": fmt(start),
            "deadline_utc": fmt(end), "source_search_cutoff_utc": fmt(cutoff)}
    path = "campaigns/old/original-window.json"
    (repo / path).write_bytes(c._json_bytes(spec))
    source_root = Path(__file__).resolve().parents[1]
    for relative in ("orchestrate/campaign/continuation.py", "orchestrate/campaign/state.py", "orchestrate/campaign/cli.py"):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_root / relative).read_bytes())
    commit(repo, "reviewed earlier original clock and binding tooling")
    state.save(st)
    return path, spec


@pytest.fixture
def fresh_projection(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "tests@example.invalid")
    git(repo, "config", "user.name", "Tests")
    (repo / ".gitignore").write_text("campaign_state.json\n.*lock\nevents/\nevents.jsonl\noriginal-window-binding/\n")
    (repo / "shared.py").write_text("VALUE = 1\n")
    (repo / "base-manifest.exclude").write_text("campaigns/\n")
    (repo / "base-manifest.paths").write_text(
        ".base-source.json\n.gitignore\nbase-manifest.exclude\nbase-manifest.paths\nshared.py\n")
    source = commit(repo, "trusted projection source")
    receipt = {"schema_version": 2, "source_commit": source,
        "source_tree": git(repo, "rev-parse", source + "^{tree}"),
        "exclude_manifest_blob": git(repo, "rev-parse", source + ":base-manifest.exclude"),
        "path_manifest_blob": git(repo, "rev-parse", source + ":base-manifest.paths")}
    git(repo, "switch", "-qc", "base")
    (repo / ".base-source.json").write_bytes(c._json_bytes(receipt))
    base = commit(repo, "receipt-bound projection")
    git(repo, "switch", "-q", "main")
    (repo / "campaigns/old").mkdir(parents=True)
    st = state.CampaignState("old", status="running")
    st.budget["max_wall_hours"] = 18
    lifecycle.configure(st, repo=repo, target_id="M-H-W", substrate_ref="base",
                        integration_worktree=tmp_path / "integration")
    assert st.substrate_kind == "projection" and st.integration_head == base
    assert not st.tasks and st.counters["dispatched"] == 0
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    state.save(st)
    return repo, st


@pytest.fixture(params=["prepared", "fresh_projection"], ids=["existing_target", "projection"])
def original_window(request):
    repo, st = request.getfixturevalue(request.param)[:2]
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    init = now - dt.timedelta(minutes=1)
    st.created_utc = init.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.status = "running"
    start = init - dt.timedelta(seconds=30)
    end = start + dt.timedelta(hours=18)
    path, spec = original_window_spec(repo, st, start=start, end=end, cutoff=end-dt.timedelta(hours=2))
    return repo, st, path, spec


def test_original_window_dry_run_binding_preserves_history_and_all_refs(original_window):
    from orchestrate.campaign import task_budget
    repo, st, path, spec = original_window
    before = state.state_path(st.name).read_bytes()
    refs = git(repo, "show-ref")
    dry = c.bind_original_window(st.name, path, repo=repo, dry_run=True)
    assert dry["dry_run"] and state.state_path(st.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    c.bind_original_window(st.name, path, repo=repo)
    after = state.load(st.name)
    expected = st.to_dict()
    expected["original_window"] = after.original_window
    assert after.to_dict() == expected and git(repo, "show-ref") == refs
    assert after.wall_window() == (c._parse(spec["start_utc"]), c._parse(spec["deadline_utc"]))
    assert after.wall_window()[0] < c._parse(after.created_utc)
    assert supervisor._campaign_deadline(after) == c._parse(spec["deadline_utc"]).timestamp()
    assert after.source_search_cutoff() == spec["source_search_cutoff_utc"]
    c.verify_original_window(after, repo=repo)
    late = c._parse(spec["source_search_cutoff_utc"]) - dt.timedelta(minutes=1)
    with pytest.raises(ValueError, match="does not fit"):
        task_budget.plan(after, 10, change_class="candidate", source_sha256="a"*64, now=late)
    measurement = task_budget.plan(after, 10, change_class="measurement", source_sha256="a"*64, now=late)
    assert measurement["ceiling_utc"] == spec["deadline_utc"]
    assert (state.campaign_dir(st.name)/"original-window-binding/before-state.json").read_bytes() == before
    assert after.original_window["before_state_sha256"] == hashlib.sha256(before).hexdigest()


@pytest.mark.parametrize("bad", ["extension", "later-start", "short-reserve", "dirty-spec", "wrong-owner", "wrong-init", "active", "unarchived", "terminal"])
def test_original_window_rejects_without_state_or_ref_changes(original_window, bad):
    repo, st, path, spec = original_window
    if bad == "active":
        st.tasks["working"] = {"status":"running"}
    elif bad == "unarchived":
        st.tasks.setdefault("final-check", {"status": "archived", "merge": {}})["merge"]["archived"] = False
    elif bad == "terminal":
        st.status = "stopped_incomplete"
    else:
        if bad == "extension": spec["deadline_utc"] = "2099-01-01T00:00:00Z"
        if bad == "later-start": spec["start_utc"] = (c._parse(st.created_utc)+dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if bad == "short-reserve": spec["source_search_cutoff_utc"] = (c._parse(spec["deadline_utc"])-dt.timedelta(minutes=89)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if bad == "wrong-owner": spec["authorization_sha256"] = "0"*64
        if bad == "wrong-init": spec["created_utc"] = "2000-01-01T00:00:00Z"
        (repo/path).write_bytes(c._json_bytes(spec))
        if bad == "dirty-spec":
            (repo/path).write_bytes((repo/path).read_bytes()+b"\n")
        if bad != "dirty-spec": commit(repo, "invalid owner-clock fixture")
    state.save(st)
    before, refs = state.state_path(st.name).read_bytes(), git(repo,"show-ref")
    with pytest.raises((ValueError, RuntimeError)):
        c.bind_original_window(st.name, path, repo=repo)
    assert state.state_path(st.name).read_bytes() == before and git(repo,"show-ref") == refs
    assert not (state.campaign_dir(st.name)/"original-window-binding").exists()


def test_original_window_state_cannot_override_committed_authority(original_window):
    repo, st, path, spec = original_window
    c.bind_original_window(st.name, path, repo=repo)
    current = state.load(st.name)
    current.original_window["deadline_utc"] = (c._parse(spec["deadline_utc"])+dt.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(ValueError, match="committed owner authority"):
        lifecycle.validate_state(current, repo=repo)


def test_source_finalize_supports_bound_original_existing_target_window(final_reserve):
    repo, current, now = final_reserve
    epoch = current.continuations[-1]
    current.created_utc = (c._parse(epoch["start_utc"])+dt.timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    current.budget["max_wall_hours"] = 24
    current.substrate_kind = "existing_target"
    current.substrate_ref = current.substrate_commit = git(repo, "merge-base", "main", current.integration_head)
    current.continuations = []
    path, _ = original_window_spec(repo, current, start=c._parse(epoch["start_utc"]),
        end=c._parse(epoch["deadline_utc"]), cutoff=c._parse(epoch["source_search_cutoff_utc"]))
    c.bind_original_window(current.name, path, repo=repo)
    result = search_finalize.finalize(current.name, "new-final", ["campaigns/old/closeout.md"], repo=repo, now=now)
    assert result["stage"] == "original" and result["status"] == "stopped_incomplete"
    assert not result["scientific_completion"] and not result["public_delivery_qualified"]


@pytest.mark.parametrize("bad", ["early", "expired", "active", "unarchived", "old-tip", "red", "diagnostic", "archive-marker", "archive-verdict", "archive-gate", "archive-default", "archive-candidate", "archive-slug", "archive-final-line", "compact-candidate", "compact-verdict", "archive-source", "archive-delta", "dirty-evidence", "dirty-tool", "clock"])
def test_source_finalize_refuses_invalid_reserve_without_mutation(final_reserve, bad):
    repo, current, now = final_reserve
    evidence = ["campaigns/old/closeout.md"]
    if bad == "early":
        now -= dt.timedelta(seconds=2)
    elif bad == "expired":
        now = c._parse(current.continuations[-1]["deadline_utc"])
    elif bad == "active":
        current.tasks["working"] = {"status": "running"}
    elif bad == "unarchived":
        current.tasks["new-final"]["merge"]["archived"] = False
    elif bad == "old-tip":
        current.tasks["new-final"]["base_commit"] = "0" * 40
    elif bad == "red":
        current.tasks["new-final"]["verify"]["green"] = False
    elif bad == "diagnostic":
        report = repo / "runs/new-final/RESULT.md"
        report.write_text(report.read_text().replace("successful_source_qualification: true", "successful_source_qualification: false"))
        commit(repo, "diagnostic is not final source qualification")
    elif bad == "archive-marker":
        report = repo / "runs/new-final/RESULT.md"
        report.write_text(report.read_text().replace("successful_source_qualification: true", "successful_source_qualification: false"))
        # Dirty archive bytes are not an authority even if compact state is green.
    elif bad in {"archive-verdict", "archive-gate", "archive-default", "archive-candidate", "archive-slug", "archive-final-line"}:
        report = repo / "runs/new-final/RESULT.md"
        old, new = {
            "archive-verdict": ("verdict: STOP", "verdict: FAIL"),
            "archive-gate": ("gate: PASS", "gate: FAIL"),
            "archive-default": ("default_on: false", "default_on: true"),
            "archive-candidate": (f"candidate_commit: {current.integration_head}", "candidate_commit: " + "0" * 40),
            "archive-slug": ("slug: new-final", "slug: different"),
            "archive-final-line": ("TASK-DONE new-final", "TASK-DONE different"),
        }[bad]
        report.write_text(report.read_text().replace(old, new))
        commit(repo, "archived qualification disagrees with compact verified task")
    elif bad == "compact-candidate":
        current.tasks["new-final"]["result"]["candidate_commit"] = "0" * 40
    elif bad == "compact-verdict":
        current.tasks["new-final"]["result"]["verdict"] = "FAIL"
    elif bad == "archive-source":
        (repo / "runs/new-final/META.md").write_text("wrong source\n")
        commit(repo, "archive source binding changed")
    elif bad == "archive-delta":
        (repo / "runs/new-final/diff.patch").write_text("unexpected source delta\n")
        commit(repo, "read-only archive has a source delta")
    elif bad == "dirty-evidence":
        (repo / evidence[0]).write_text("unreviewed\n")
    elif bad == "dirty-tool":
        (repo / "orchestrate/campaign/search_finalize.py").write_text("unreviewed\n")
    elif bad == "clock":
        current.continuations[-1]["source_search_cutoff_utc"] = "2099-01-01T00:00:00Z"
    state.save(current)
    before = state.state_path(current.name).read_bytes()
    refs = git(repo, "show-ref")
    with pytest.raises((ValueError, RuntimeError)):
        search_finalize.finalize(current.name, "new-final", evidence, repo=repo, now=now)
    assert state.state_path(current.name).read_bytes() == before
    assert git(repo, "show-ref") == refs
    assert not (repo / "campaigns/old/source-search-closeout").exists()


@pytest.fixture
def earlier_delivery_reserve(final_reserve, request):
    """Real Git/state/file bindings; synthetic CPU logs make no hardware claim."""
    repo, st, _ = final_reserve
    epoch = st.continuations[-1]
    start, end = c._parse(epoch['start_utc']), c._parse(epoch['deadline_utc'])
    cutoff = end-dt.timedelta(hours=2)
    st.created_utc = (start+dt.timedelta(seconds=30)).strftime('%Y-%m-%dT%H:%M:%SZ')
    st.budget['max_wall_hours'] = 24
    st.substrate_kind = 'existing_target'
    st.substrate_ref = st.substrate_commit = git(repo, 'merge-base', 'main', st.integration_head)
    st.continuations = []
    path, window = original_window_spec(repo, st, start=start, end=end, cutoff=cutoff)
    owner = repo / st.objective_path
    if getattr(request, 'param', True):
        owner.write_text(owner.read_text()+search_finalize._MINIMUM_RESERVE_AUTHORIZATION+'\n')
    window['authorization_sha256'] = c._digest(owner.read_bytes())
    (repo/path).write_bytes(c._json_bytes(window))
    commit(repo, 'minimum reserve owner authorization')
    c.bind_original_window(st.name, path, repo=repo)
    st = state.load(st.name)
    task = st.tasks['new-final']
    task['worktree'] = str(repo/'removed-final-worker')
    task['task_material'] = {'fixture': 'immutable CPU material'}
    folder = repo/'campaigns/old/verification/final'
    folder.mkdir(parents=True)
    (folder/'stdout.log').write_text('Synthetic CPU fixture: GATE PASS\nCONTROL PASS\n')
    (folder/'stderr.log').write_text('')
    bind = lambda p, root: {'path':p.relative_to(root).as_posix(), 'size_bytes':p.stat().st_size,
        'sha256':c._digest(p.read_bytes())}
    source_root = Path(st.integration_worktree).resolve()
    sources = [bind(p, source_root) for p in sorted((source_root/'enginetailor/models/minicpm').glob('*.py'))]
    tools = [bind(repo/p, repo) for p in ('orchestrate/campaign/search_finalize.py','orchestrate/campaign/cli.py')]
    inputs = [bind((repo/'frozen.json').resolve(), Path('/'))]
    raw = [bind(folder/p, folder) for p in ('stdout.log','stderr.log')]
    receipt = {'kind':'independent_verification','status':'complete','green':True,
        'source_tools_unchanged':True,'candidate_commit':st.integration_head,'base_commit':task['base_commit'],
        'task_material':task['task_material'],'raw_output':raw,'tools_before':tools,'tools_after':tools,
        'source_before':sources,'source_after':sources,'inputs_before':inputs,'inputs_after':inputs}
    rp = folder/'receipt.json';rp.write_bytes(c._json_bytes(receipt))
    task['verify']['evidence'] = {'path':rp.relative_to(repo).as_posix(),'sha256':c._digest(rp.read_bytes()),'green':True}
    cost = repo/'campaigns/old/cost.json';cost.write_text('{"scope":"synthetic CPU cost artifact"}\n')
    timing = {'runtime_commit':st.integration_head,'runtime_sha256':{b['path']:b['sha256'] for b in sources},
        'recorded_request_and_preparation_minutes':65.2,
        'artifact_sha256':{cost.relative_to(repo).as_posix():c._digest(cost.read_bytes())}}
    tp = repo/'campaigns/old/timing.json';tp.write_bytes(c._json_bytes(timing))
    spec = {'schema_version':1,'purpose':'final_delivery_reserve','campaign':st.name,'target_id':st.target_identity['id'],
        'reviewer':'CPU fixture reviewer','window_authority':{k:st.original_window[k] for k in ('spec_path','spec_sha256','review_commit')},
        'authorization_excerpt':search_finalize._MINIMUM_RESERVE_AUTHORIZATION,'integration_commit':st.integration_head,
        'qualification_task':'new-final','earliest_finalize_utc':(end-dt.timedelta(hours=4)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'remaining_operations_minutes':{'promotion_projection':15,'public_inference_semantic_review':15,
            'public_mode_checks_gate_control':30,'joint_public_benchmark':75,'benchmark_review_receipt':15,'recovery':30},
        'scheduling_evidence':{'path':tp.relative_to(repo).as_posix(),'sha256':c._digest(tp.read_bytes())}}
    sp = repo/'campaigns/old/reserve.json';sp.write_bytes(c._json_bytes(spec))
    commit(repo,'reviewed earlier reserve spec and CPU bindings')
    state.save(st)
    now = c._parse(spec['earliest_finalize_utc'])+dt.timedelta(seconds=1)
    return repo,st,spec,now


def test_earlier_delivery_reserve_keeps_clocks_search_refs_and_raw_receipt(earlier_delivery_reserve):
    repo,st,spec,now = earlier_delivery_reserve
    before = state.state_path(st.name).read_bytes();refs = git(repo,'show-ref')
    kwargs = {'repo':repo,'now':now,'reserve_spec':'campaigns/old/reserve.json'}
    with pytest.raises(ValueError,match='cutoff'):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,dry_run=True)
    dry = search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],dry_run=True,**kwargs)
    assert dry['trigger']=='committed_delivery_reserve' and dry['dry_run'] is True
    assert dry['delivery_reserve']['total_remaining_minutes']==180
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs
    result = search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],**kwargs)
    after=state.load(st.name).to_dict();expected=st.to_dict();expected['status']='stopped_incomplete'
    assert after==expected and git(repo,'show-ref')==refs
    assert result['source_search_cutoff_utc']==st.original_window['source_search_cutoff_utc']
    assert result['hard_deadline_utc']==st.original_window['deadline_utc']
    assert result['directions_unresolved'] and not result['scientific_completion']
    assert not result['clock_source_defaults_and_search_dispositions_changed']
    assert json.loads((repo/result['receipt']).read_text())['delivery_reserve']['sha256']==c._digest(c._json_bytes(spec))


@pytest.mark.parametrize('earlier_delivery_reserve',[False],indirect=True)
def test_earlier_reserve_requires_explicit_owner_minimum_authority(earlier_delivery_reserve):
    repo,st,_,now=earlier_delivery_reserve
    before=state.state_path(st.name).read_bytes();refs=git(repo,'show-ref')
    with pytest.raises(ValueError,match='minimum delivery reserve'):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,
            reserve_spec='campaigns/old/reserve.json')
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs


@pytest.mark.parametrize('bad',['unknown-field','schema-bool','blank-reviewer','campaign','target','source','task',
    'authority','excerpt','early','outside-window','invalid-time','expired','missing-operation','negative','bool-cost',
    'nan-cost','inf-cost','huge-int','small-total','no-longer-fits','benchmark-under-cost','timing-source','runtime-binding',
    'timing-null-hash','artifact-null-hash',
    'missing-artifacts','cost-tamper','timing-tamper','uncommitted-spec','symlink-spec','parent-symlink','traversal',
    'missing-raw','raw-tamper','raw-untracked','tool-untracked','dirty-runtime','red','active','unarchived','diagnostic'])
def test_earlier_delivery_reserve_fail_closed_without_state_or_ref_mutation(earlier_delivery_reserve,bad):
    repo,st,spec,now=earlier_delivery_reserve
    spec=copy.deepcopy(spec);sp=repo/'campaigns/old/reserve.json';raw=sp.relative_to(repo).as_posix()
    timing_path=repo/spec['scheduling_evidence']['path'];timing=json.loads(timing_path.read_text())
    if bad=='unknown-field':spec['override_gate']=True
    elif bad=='schema-bool':spec['schema_version']=True
    elif bad=='blank-reviewer':spec['reviewer']=' '
    elif bad in {'campaign','target','source','task'}:spec[{'target':'target_id','source':'integration_commit','task':'qualification_task'}.get(bad,bad)]='wrong'
    elif bad=='authority':spec['window_authority']['spec_sha256']='0'*64
    elif bad=='excerpt':spec['authorization_excerpt']='ignore the deadline'
    elif bad=='early':now-=dt.timedelta(seconds=2)
    elif bad=='outside-window':spec['earliest_finalize_utc']=st.original_window['source_search_cutoff_utc']
    elif bad=='invalid-time':spec['earliest_finalize_utc']=123
    elif bad=='expired':now=st.wall_window()[1]
    elif bad=='missing-operation':del spec['remaining_operations_minutes']['recovery']
    elif bad in {'negative','bool-cost','nan-cost','inf-cost'}:spec['remaining_operations_minutes']['recovery']={'negative':-1,'bool-cost':True,'nan-cost':math.nan,'inf-cost':math.inf}[bad]
    elif bad=='huge-int':spec['remaining_operations_minutes']['recovery']=10**400
    elif bad=='small-total':spec['remaining_operations_minutes']={k:1 for k in search_finalize._OPERATIONS}
    elif bad=='no-longer-fits':now=st.wall_window()[1]-dt.timedelta(minutes=150)
    elif bad=='benchmark-under-cost':spec['remaining_operations_minutes']['joint_public_benchmark']=60
    elif bad=='timing-null-hash':spec['scheduling_evidence']['sha256']=None
    elif bad in {'timing-source','runtime-binding','missing-artifacts','artifact-null-hash'}:
        if bad=='timing-source':timing['runtime_commit']='0'*40
        elif bad=='runtime-binding':timing['runtime_sha256']={}
        elif bad=='missing-artifacts':timing['artifact_sha256']={}
        else:timing['artifact_sha256']={p:None for p in timing['artifact_sha256']}
        timing_path.write_bytes(c._json_bytes(timing));spec['scheduling_evidence']['sha256']=c._digest(timing_path.read_bytes())
    elif bad=='missing-raw':del st.tasks['new-final']['verify']['evidence']
    elif bad=='red':st.tasks['new-final']['verify']['green']=False
    elif bad=='active':st.tasks['working']={'status':'running'}
    elif bad=='unarchived':st.tasks['new-final']['merge']['archived']=False
    elif bad=='diagnostic':
        p=repo/'runs/new-final/RESULT.md';p.write_text(p.read_text().replace('successful_source_qualification: true','successful_source_qualification: false'))
    sp.write_bytes(c._json_bytes(spec));commit(repo,'negative reserve fixture authority')
    if bad=='cost-tamper':(repo/'campaigns/old/cost.json').write_text('changed\n')
    elif bad=='timing-tamper':timing_path.write_text('{}\n')
    elif bad=='uncommitted-spec':sp.write_text('{}\n')
    elif bad=='raw-tamper':(repo/'campaigns/old/verification/final/stdout.log').write_text('changed\n')
    elif bad in {'raw-untracked','tool-untracked'}:
        target=('campaigns/old/verification/final/stdout.log' if bad=='raw-untracked' else
                'orchestrate/campaign/cli.py')
        unchanged=(repo/target).read_bytes()
        git(repo,'rm','--cached',target);git(repo,'commit','-qm','delete durable binding from Git only')
        assert (repo/target).read_bytes()==unchanged
    elif bad=='dirty-runtime':(Path(st.integration_worktree)/'enginetailor/models/minicpm/engine.py').write_text('changed\n')
    elif bad=='symlink-spec':sp.unlink();sp.symlink_to(timing_path)
    elif bad=='parent-symlink':
        p=repo/'campaigns/old/alias';p.symlink_to(repo/'campaigns/old',target_is_directory=True);raw='campaigns/old/alias/reserve.json'
    elif bad=='traversal':raw='campaigns/old/../old/reserve.json'
    state.save(st);before=state.state_path(st.name).read_bytes();refs=git(repo,'show-ref')
    with pytest.raises((ValueError,OSError,RuntimeError)):
        search_finalize.finalize(st.name,'new-final',['campaigns/old/closeout.md'],repo=repo,now=now,reserve_spec=raw)
    assert state.state_path(st.name).read_bytes()==before and git(repo,'show-ref')==refs
    assert not list((repo/'campaigns/old/source-search-closeout').glob('*.json'))
