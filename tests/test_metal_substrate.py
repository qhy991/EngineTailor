"""Generated profile boundaries, CPU only (metal-library specific tests removed)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from orchestrate.campaign import lifecycle, state

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.PIPE).strip()


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "fixture")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Substrate test")
    git(root, "config", "user.email", "substrate@example.invalid")
    (root / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/make_base.sh", root / "scripts/make_base.sh")
    (root / "shared.py").write_text("SHARED = True\n")
    (root / ".gitignore").write_text("__pycache__/\n")
    # The generic profile keeps the full tree; only unreviewed_anchor.py is
    # stripped. The metal profile additionally excludes enginetailor/ and
    # then re-adds enginetailor/metal_only.py from base-manifest.metal.
    # The generic profile keeps the full tree; only unreviewed_anchor.py is
    # stripped. The metal profile additionally excludes enginetailor/metal_only.py
    # and then re-adds it from base-manifest.metal.
    (root / "unreviewed_anchor.py").write_text("ANCHOR = True\n")
    (root / "base-manifest.exclude").write_text("unreviewed_anchor.py\nenginetailor/metal_only.py\n")
    (root / "base-manifest.metal").write_text("enginetailor/metal_only.py\n")
    (root / "enginetailor").mkdir()
    (root / "enginetailor" / "__init__.py").write_text("")
    (root / "enginetailor" / "metal_only.py").write_text("METAL_ONLY = True\n")
    paths = [".base-source.json", ".gitignore", "base-manifest.exclude", "base-manifest.paths",
             "base-manifest.metal", "enginetailor/__init__.py",
             "scripts/make_base.sh", "shared.py"]
    (root / "base-manifest.paths").write_text("\n".join(sorted(paths)) + "\n")
    commit(root)
    return root


def generate(repo, *args):
    return subprocess.run(["bash", "scripts/make_base.sh", *args], cwd=repo,
                          env=dict(os.environ, ENGINETAILOR_PYTHON=sys.executable),
                          text=True, capture_output=True, timeout=30)


def test_profiles_have_one_core_and_distinct_immutable_campaign_seeds(repo):
    assert generate(repo).returncode == 0
    generic = git(repo, "rev-parse", "base")
    result = generate(repo, "--profile", "metal")
    assert result.returncode == 0
    assert "--substrate-ref base-metal" in result.stdout
    metal = git(repo, "rev-parse", "base-metal")
    assert git(repo, "rev-parse", "base") == generic
    assert "unreviewed_anchor.py" not in git(repo, "ls-tree", "-r", "--name-only", "base").splitlines()
    assert git(repo, "show", "base-metal:enginetailor/__init__.py") == ""
    assert "enginetailor/" not in git(repo, "ls-tree", "-r", "--name-only", "base").splitlines()
    assert git(repo, "show", "base-metal:enginetailor/metal_only.py") == "METAL_ONLY = True"
    assert lifecycle.verify_substrate(repo, generic)["profile"] == "generic"
    assert lifecycle.verify_substrate(repo, metal)["profile"] == "metal"
    campaign = state.CampaignState("metal-fixture")
    lifecycle.configure(campaign, repo=repo, target_id="fixture-metal-b1", substrate_ref="base-metal")
    assert campaign.substrate_commit == metal
    assert git(repo, "rev-parse", campaign.integration_branch) == metal


def test_preview_does_not_publish_either_profile(repo):
    before = git(repo, "show-ref")
    for profile in ("generic", "metal"):
        result = generate(repo, "--profile", profile, "--check", "--source-ref", "HEAD")
        assert result.returncode == 0, result.stderr + result.stdout
        assert "CHECK PASS" in result.stdout
        assert git(repo, "show-ref") == before


def test_failed_new_profile_does_not_leave_an_unverified_branch(repo):
    (repo / "unclassified.py").write_text("TARGET = True\n")
    commit(repo)
    before = git(repo, "show-ref")
    result = generate(repo, "--profile", "metal")
    assert result.returncode != 0
    assert "projection inventory changed" in result.stderr
    assert git(repo, "show-ref") == before


@pytest.mark.parametrize("inventory", ["shared.py\n", "shared.py\nenginetailor/metal_only.py\n"])
def test_additions_must_be_disjoint_and_sorted(repo, inventory):
    (repo / "base-manifest.metal").write_text(inventory)
    commit(repo)
    result = generate(repo, "--profile", "metal", "--check")
    assert result.returncode != 0
    assert "duplicate path" in result.stderr or "must be bytewise sorted" in result.stderr


@pytest.mark.parametrize("forgery", ["binding", "profile", "legacy-disguise", "core-binding"])
def test_lifecycle_rejects_changed_code_inventory_or_profile(repo, forgery):
    result = generate(repo, "--profile", "metal")
    assert result.returncode == 0, result.stderr
    git(repo, "switch", "-qc", "forged", "base-metal")
    path = repo / ".base-source.json"
    receipt = json.loads(path.read_text())
    if forgery == "binding":
        receipt["metal_manifest_blob"] = "0" * 40
    elif forgery == "profile":
        receipt["profile"] = "unknown"
    elif forgery == "legacy-disguise":
        receipt.pop("profile", None)
        receipt.pop("metal_manifest_blob", None)
    else:
        (repo / "unreviewed.py").write_text("UNREVIEWED = True\n")
        inventory = repo / "base-manifest.paths"
        inventory.write_text("\n".join(sorted(inventory.read_text().splitlines() + ["unreviewed.py"])) + "\n")
        receipt["path_manifest_blob"] = git(repo, "hash-object", "base-manifest.paths")
    path.write_text(json.dumps(receipt))
    commit(repo)
    with pytest.raises(lifecycle.LifecycleError):
        lifecycle.verify_substrate(repo, "forged")


def test_legacy_generic_receipts_remain_valid(repo):
    assert generate(repo).returncode == 0
    git(repo, "switch", "-qc", "legacy", "base")
    path = repo / ".base-source.json"
    receipt = json.loads(path.read_text())
    receipt.pop("profile", None)
    path.write_text(json.dumps(receipt))
    commit(repo)
    assert "profile" not in lifecycle.verify_substrate(repo, "legacy")


def test_invalid_profile_cannot_change_refs(repo):
    before = git(repo, "show-ref")
    assert generate(repo, "--profile", "cuda").returncode == 2
    assert git(repo, "show-ref") == before


def test_metal_inventory_is_only_the_operator_closure_and_method_tools():
    additions = [line for line in (ROOT / "base-manifest.metal").read_text().splitlines()
                 if line and not line.startswith("#")]
    assert additions == sorted(set(additions))
    assert not any(path.startswith(("experiments/", "targets/", "runs/")) for path in additions)


def test_generic_feedback_checks_do_not_import_an_excluded_model():
    script = """
import importlib.abc, sys
class NoModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'enginetailor.models.mlx' or fullname.startswith('enginetailor.models.mlx.'):
            raise AssertionError('generic feedback imported the excluded MLX target')
sys.meta_path.insert(0, NoModel())
import pytest
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_campaign_experiment_feedback.py']))
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
