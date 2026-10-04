"""CPU-only launch provenance tests: no weights, Metal, or live agents."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from orchestrate import reproduce_campaign as repro
from orchestrate.experiment_adapters import mlx_minicpm


@pytest.fixture
def reviewed_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setattr(repro, "REPO", tmp_path)

    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True,
                              text=True, capture_output=True).stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Launch test")
    git("config", "user.email", "launch@example.invalid")
    for name in ("objective.md", "environment.lock", "suite.json", "intake.json"):
        (tmp_path / name).write_text("{}\n")
    git("add", ".")
    git("commit", "-m", "substrate")
    base = git("rev-parse", "HEAD")
    git("switch", "-c", "campaign/minicpm-test")
    (tmp_path / "initial-runtime.py").write_text("# reviewed initial implementation\n")
    git("add", ".")
    git("commit", "-m", "initial target implementation")
    baseline = git("rev-parse", "HEAD")
    git("switch", "main")
    evidence = tmp_path / "bootstrap-evidence.md"
    evidence.write_text("Independent original-path gate and corrupt control reviewed.\n")
    receipt = tmp_path / "bootstrap.json"
    target = repro.Target(
        "minicpm-test", "minicpm-agent", tmp_path / "objective.md", tmp_path / "environment.lock",
        "openbmb/MiniCPM5-2B", "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
        "Apple M4", 17179869184,
        {"name": "agent-v1-b1-ctx4096-o256", "batch": 1, "max_new_tokens": 256,
         "max_context": 4096, "suite_cases": 16}, "metal", 0, "/tmp/test-metal.lock",
        {"max_tasks": 40, "max_wall_hours": 18, "max_parallel_workers": 1,
         "worker_timeout_hours": 1.5}, "c" * 64,
        experiment={"adapter": "mlx_minicpm", "source": {"kind": "base", "ref": "base"},
                    "resources": {"mode": "lock"}, "intake": "intake.json",
                    "semantic": {"suite": "suite.json", "baseline_variant": "public",
                                 "candidate_variant": "candidate"}},
        bootstrap_receipt=receipt)
    data = {"schema_version": 1, "status": "reviewed", "kind": "unoptimized_reference_bootstrap",
            "campaign": target.name, "target_id": target.target_id, "substrate_commit": base,
            "baseline_commit": baseline, "config_sha256": target.config_sha256,
            "reviewer": "independent-test-orchestrator",
            "evidence": [{"path": evidence.name, "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}]}
    receipt.write_text(json.dumps(data))
    git("add", ".")
    git("commit", "-m", "record reviewed bootstrap")
    state = {"name": target.name, "target_identity": {"id": target.target_id},
             "substrate_commit": base, "substrate_kind": "projection",
             "integration_branch": "campaign/" + target.name, "integration_head": baseline,
             "tasks": {}, "counters": {"dispatched": 0}, "budget": target.budget}
    return target, state, data, git


def test_bootstrap_retains_base_and_pins_initial_runtime(reviewed_bootstrap):
    target, state, data, _ = reviewed_bootstrap
    assert repro._bootstrap_source(target, state, adopting=True) == data["baseline_commit"]
    assert state["substrate_commit"] == data["substrate_commit"]
    assert state["substrate_commit"] != data["baseline_commit"]
    assert repro._bootstrap_source(replace(target, bootstrap_receipt=None), state) == state["substrate_commit"]


def test_initial_base_head_can_be_reconciled_after_review(reviewed_bootstrap):
    target, state, data, _ = reviewed_bootstrap
    state["integration_head"] = state["substrate_commit"]
    assert repro._bootstrap_source(target, state, adopting=True) == data["baseline_commit"]


def test_adoption_updates_owned_state_and_records_review_event(reviewed_bootstrap, monkeypatch):
    from orchestrate.campaign import events, state as campaign_state
    target, state, data, _ = reviewed_bootstrap
    monkeypatch.setattr(campaign_state, "REPO", repro.REPO)
    monkeypatch.setattr(campaign_state, "CAMPAIGNS_DIR", repro.REPO / "campaigns")
    state["integration_head"] = state["substrate_commit"]
    campaign_state.save(campaign_state.CampaignState.from_dict(state))
    (repro._state_path(target).parent / "OBJECTIVE.md").write_bytes(target.objective.read_bytes())
    repro._adopt_bootstrap(target)
    updated = campaign_state.load(target.name)
    assert updated.integration_head == data["baseline_commit"]
    assert updated.substrate_commit == data["substrate_commit"]
    assert json.loads(repro._receipt_path(target).read_text()) == repro._receipt(target)
    assert events.latest(target.name, 1)[0]["type"] == "bootstrap_reviewed"


@pytest.mark.parametrize("field,value", [("tasks", {"already-dispatched": {}}),
                                        ("counters", {"dispatched": 1}),
                                        ("integration_head", "a" * 40)])
def test_bootstrap_cannot_replace_post_dispatch_originals(reviewed_bootstrap, field, value):
    target, state, _, _ = reviewed_bootstrap
    state[field] = value
    with pytest.raises(repro.ReproductionError, match="before dispatch"):
        repro._bootstrap_source(target, state, adopting=True)


def test_uncommitted_review_is_not_trusted(reviewed_bootstrap):
    target, state, data, _ = reviewed_bootstrap
    data["reviewer"] = "someone else"
    target.bootstrap_receipt.write_text(json.dumps(data))
    with pytest.raises(repro.ReproductionError, match="committed main"):
        repro._bootstrap_source(target, state)


def test_modified_evidence_is_not_trusted(reviewed_bootstrap):
    target, state, _, _ = reviewed_bootstrap
    (target.bootstrap_receipt.parent / "bootstrap-evidence.md").write_text("replacement")
    with pytest.raises(repro.ReproductionError, match="committed main"):
        repro._bootstrap_source(target, state)


def test_committed_wrong_evidence_hash_fails(reviewed_bootstrap):
    target, state, data, git = reviewed_bootstrap
    data["evidence"][0]["sha256"] = "0" * 64
    target.bootstrap_receipt.write_text(json.dumps(data))
    git("add", ".")
    git("commit", "-m", "invalid hash")
    with pytest.raises(repro.ReproductionError, match="hash mismatch"):
        repro._bootstrap_source(target, state)


def test_unrelated_reviewed_commit_is_not_an_experiment_base(reviewed_bootstrap):
    target, state, data, git = reviewed_bootstrap
    data["baseline_commit"] = git("rev-parse", "main")
    target.bootstrap_receipt.write_text(json.dumps(data))
    git("add", ".")
    git("commit", "-m", "wrong branch source")
    with pytest.raises(repro.ReproductionError, match="command failed"):
        repro._bootstrap_source(target, state)


def test_receipt_is_part_of_resume_identity(reviewed_bootstrap):
    target, _, data, _ = reviewed_bootstrap
    before = repro._receipt(target)
    data["reviewer"] = "different reviewer"
    target.bootstrap_receipt.write_text(json.dumps(data))
    assert repro._receipt(target) != before


def test_fresh_repo_cannot_pretend_bootstrap_is_already_completed(reviewed_bootstrap):
    target, _, _, _ = reviewed_bootstrap
    with pytest.raises(repro.ReproductionError, match="initialized base campaign"):
        repro.run_campaign(target, offline=True, detach=True, interval=1)


def test_minicpm_adapter_rejects_changed_workload_and_selection(reviewed_bootstrap):
    target, _, _, _ = reviewed_bootstrap
    mlx_minicpm.validate(target)
    with pytest.raises(repro.ReproductionError, match="reviewed MiniCPM"):
        mlx_minicpm.validate(replace(target, workload={**target.workload, "max_context": 8192}))
    with pytest.raises(repro.ReproductionError, match="reviewed MiniCPM"):
        mlx_minicpm.validate(replace(target, repo_id="Qwen/Qwen3-0.6B"))
