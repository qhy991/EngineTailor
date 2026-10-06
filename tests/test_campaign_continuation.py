"""Continuation is a new reviewed epoch, never an admission/clock bypass."""
import contextlib
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from orchestrate.campaign import continuation as c, iteration, lifecycle, merge, promotion, state, supervisor
from orchestrate.campaign import search_finalize
from orchestrate.campaign import collect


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
def original_window(prepared):
    repo, st, _, _ = prepared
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
        st.tasks["final-check"]["merge"]["archived"] = False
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
