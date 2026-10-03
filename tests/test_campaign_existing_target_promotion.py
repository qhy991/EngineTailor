"""Promotion of an existing trusted target uses its exact main seed."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import pytest

from orchestrate.campaign import lifecycle, merge, promotion, state


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _qualify(campaign: state.CampaignState, head: str) -> None:
    campaign.integration_head = head
    campaign.tasks["final-check"] = {
        "status": "archived",
        "change_class": "measurement",
        "integration_policy": "archive_only",
        "base_commit": head,
        "candidate_commit": head,
        "verify": {"green": True, "candidate_commit": head},
        "result": {"gate": "PASS"},
        "merge": {"archived": True, "action": "archive"},
    }


@pytest.fixture
def existing_target(tmp_path: Path) -> tuple[Path, state.CampaignState, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "tests@example.invalid")
    _git(repo, "config", "user.name", "Tests")
    (repo / "engine.py").write_text("TARGET = 1\n")
    (repo / "unrelated.py").write_text("UNRELATED = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "trusted existing target")
    seed = _git(repo, "rev-parse", "HEAD")
    campaign = state.CampaignState("existing-target")
    lifecycle.configure(
        campaign,
        repo=repo,
        target_id="model-hw-load",
        substrate_ref=seed,
        substrate_kind="existing_target",
        integration_worktree=tmp_path / "integration",
    )
    _git(repo, "switch", "-q", campaign.integration_branch)
    (repo / "engine.py").write_text("TARGET = 9\n")
    (repo / "target_only.py").write_text("SELECTED = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "qualified target delta")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "main")
    campaign.target_identity.update({"model": "M", "hardware": "H", "workload": "W"})
    campaign.status = "complete"
    _qualify(campaign, head)
    return repo, campaign, head


def test_existing_target_promotion_uses_seed_without_projection_receipt(existing_target):
    repo, campaign, head = existing_target
    assert not (repo / ".base-source.json").exists()
    with mock.patch.object(
        lifecycle, "verify_substrate", wraps=lifecycle.verify_substrate
    ) as verify:
        plan = promotion.validate(campaign, "final-check", repo=repo)
    verify.assert_not_called()

    assert plan["substrate_source_commit"] == campaign.substrate_commit
    assert plan["integration_commit"] == head
    assert set(plan["changed_paths"]) == {"engine.py", "target_only.py"}


def test_budget_stopped_tip_can_be_delivered_without_claiming_search_completion(existing_target):
    repo, campaign, head = existing_target
    campaign.status = "stopped_incomplete"
    campaign.directions["unexplored"] = {"status": "active"}
    plan = promotion.validate(campaign, "final-check", repo=repo)
    assert plan["integration_commit"] == head
    assert plan["search_outcome"] == campaign.status == "stopped_incomplete"
    campaign.tasks["final-check"]["verify"]["green"] = False
    with pytest.raises(promotion.PromotionError, match="independent green"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize("status", ["running", "escalated", "replan_required"])
def test_live_or_faulted_campaign_cannot_be_promoted(existing_target, status):
    repo, campaign, _ = existing_target
    campaign.status = status
    with pytest.raises(promotion.PromotionError, match="terminal"):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_promotion_applies_only_seed_delta(existing_target):
    repo, campaign, head = existing_target
    (repo / "unrelated.py").write_text("UNRELATED = 'updated on main'\n")
    (repo / "main_only.py").write_text("MAIN = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unrelated main drift")
    main_before = _git(repo, "rev-parse", "main")

    plan = promotion.validate(campaign, "final-check", repo=repo)
    assert plan["substrate_source_commit"] == campaign.substrate_commit
    assert plan["substrate_source_commit"] != main_before
    with mock.patch.object(merge, "REPO", repo):
        promoted = promotion._apply_delta(repo, plan, campaign.name)

    assert promoted == _git(repo, "rev-parse", "main")
    assert _git(repo, "rev-parse", "main^") == main_before
    assert set(_git(repo, "diff", "--name-only", "main^", "main").splitlines()) == {
        "engine.py",
        "target_only.py",
    }
    for path in plan["changed_paths"]:
        assert _git(repo, "rev-parse", f"main:{path}") == _git(
            repo, "rev-parse", f"{head}:{path}"
        )
    assert (repo / "unrelated.py").read_text() == "UNRELATED = 'updated on main'\n"
    assert (repo / "main_only.py").read_text() == "MAIN = True\n"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("change_class", "candidate", "read-only measurement"),
        ("integration_policy", "squash_win", "archive_only"),
        ("base_commit", None, "current integration tip"),
        ("candidate_commit", None, "exact integration tip"),
        ("verify.green", False, "independent green verification"),
        ("verify.candidate_commit", None, "bind its candidate"),
        ("result.gate", "FAIL", "gate PASS"),
        ("merge.archived", False, "durable archive"),
    ],
)
def test_existing_target_still_requires_exact_archived_qualification(
    existing_target, field, value, message
):
    repo, campaign, _head = existing_target
    record = campaign.tasks["final-check"]
    parts = field.split(".")
    for key in parts[:-1]:
        record = record[key]
    record[parts[-1]] = value

    with pytest.raises(promotion.PromotionError, match=message):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_rejects_integration_tip_moved_after_qualification(existing_target):
    repo, campaign, _head = existing_target
    _git(repo, "switch", "-q", campaign.integration_branch)
    (repo / "engine.py").write_text("TARGET = 10\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unqualified follow-up")
    _git(repo, "switch", "-q", "main")

    with pytest.raises(promotion.PromotionError, match="current integration tip"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize(
    ("branch", "message"),
    [
        ("main", "no longer reachable from main"),
        ("campaign", "no longer descends from pinned substrate"),
    ],
)
def test_existing_target_rejects_untrusted_or_unrelated_ancestry(
    existing_target, branch, message
):
    repo, campaign, _head = existing_target
    unrelated_root = _git(
        repo,
        "commit-tree",
        f"{campaign.substrate_commit}^{{tree}}",
        "-m",
        "unrelated root",
    )
    ref = "main" if branch == "main" else campaign.integration_branch
    _git(repo, "update-ref", f"refs/heads/{ref}", unrelated_root)

    with pytest.raises(lifecycle.LifecycleError, match=message):
        promotion.validate(campaign, "final-check", repo=repo)


def test_existing_target_rejects_committed_main_overlap(existing_target):
    repo, campaign, _head = existing_target
    (repo / "engine.py").write_text("TARGET = 'owner change'\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main target drift")

    with pytest.raises(promotion.PromotionError, match="rebase and requalify"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize(
    "path",
    [
        "RESULT.md",
        "EXPERIENCE.md",
        "campaigns/plan.md",
        "runs/result.md",
        "evidence/gate.txt",
    ],
)
def test_existing_target_rejects_control_and_evidence_delta(existing_target, path):
    repo, campaign, _head = existing_target
    _git(repo, "switch", "-q", campaign.integration_branch)
    artifact = repo / path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("unpromotable artifact\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "control artifact in target lane")
    _qualify(campaign, _git(repo, "rev-parse", "HEAD"))
    _git(repo, "switch", "-q", "main")

    with pytest.raises(promotion.PromotionError, match="control/evidence paths"):
        promotion.validate(campaign, "final-check", repo=repo)


@pytest.mark.parametrize("owner_change", ["overlap", "staged"])
def test_existing_target_preserves_main_owner_write_guards(existing_target, owner_change):
    repo, campaign, _head = existing_target
    plan = promotion.validate(campaign, "final-check", repo=repo)
    before = _git(repo, "rev-parse", "main")
    path = "engine.py" if owner_change == "overlap" else "unrelated.py"
    content = "OWNER = True\n"
    (repo / path).write_text(content)
    if owner_change == "staged":
        _git(repo, "add", path)
    message = "owner changes overlap" if owner_change == "overlap" else "clean index"

    with mock.patch.object(merge, "REPO", repo):
        with pytest.raises(promotion.PromotionError, match=message):
            promotion._apply_delta(repo, plan, campaign.name)

    assert _git(repo, "rev-parse", "main") == before
    assert (repo / path).read_text() == content
    assert not (repo / "target_only.py").exists()
