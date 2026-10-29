"""Generated profile boundaries and source-identical Metal library closure, CPU only."""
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
    (root / "metal_ops.py").write_text("OPERATOR = True\n")
    (root / "coupled.py").write_text("import mlx.core as mx\nQUESTIONS = ['real input']\nVALUE = 'original'\n")
    (root / "orchestrate").mkdir()
    shutil.copy2(ROOT / "orchestrate/metal_library.py", root / "orchestrate/metal_library.py")
    (root / "metal-library").mkdir()
    (root / "metal-library/catalog.json").write_text(json.dumps({
        "schema_version": 1, "groups": [{"id": "projection", "area": "operators", "title": "Projection"}],
        "entries": [{"id": "coupled", "group": "projection", "categories": ["projection"],
                     "reuse": "adapt", "sources": [{"path": "coupled.py", "symbols": ["VALUE"]}]}],
        "support_sources": [], "historical_sources": [], "excluded_sources": [],
        "source_omissions": [{"path": "coupled.py", "symbols": ["QUESTIONS"], "reason": "Experiment inputs"}]}))
    (root / "base-manifest.exclude").write_text("metal_ops.py\ncoupled.py\nmetal-library/\n")
    (root / "base-manifest.metal").write_text("metal-library/catalog.json\nmetal_ops.py\n")
    paths = [".base-source.json", ".gitignore", "base-manifest.exclude", "base-manifest.paths",
             "base-manifest.metal", "shared.py", "scripts/make_base.sh", "orchestrate/metal_library.py"]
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
    assert "metal_ops.py" not in git(repo, "ls-tree", "-r", "--name-only", "base").splitlines()
    assert git(repo, "show", "base-metal:metal_ops.py") == "OPERATOR = True"
    assert git(repo, "show", "base-metal:metal-library/sources/coupled.py.txt") == "import mlx.core as mx\nVALUE = 'original'"
    assert "coupled.py" not in git(repo, "ls-tree", "-r", "--name-only", "base-metal").splitlines()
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


@pytest.mark.parametrize("inventory", ["shared.py\n", "shared.py\nmetal_ops.py\n"])
def test_additions_must_be_disjoint_and_sorted(repo, inventory):
    (repo / "base-manifest.metal").write_text(inventory)
    commit(repo)
    result = generate(repo, "--profile", "metal", "--check")
    assert result.returncode != 0
    assert "duplicate path" in result.stderr or "must be bytewise sorted" in result.stderr


@pytest.mark.parametrize("forgery", ["source", "binding", "profile", "legacy-disguise", "core-binding", "shelf", "catalogue"])
def test_lifecycle_rejects_changed_code_inventory_or_profile(repo, forgery):
    result = generate(repo, "--profile", "metal")
    assert result.returncode == 0, result.stderr
    git(repo, "switch", "-qc", "forged", "base-metal")
    path = repo / ".base-source.json"
    receipt = json.loads(path.read_text())
    if forgery == "source":
        (repo / "metal_ops.py").write_text("OPERATOR = 'changed'\n")
    elif forgery == "binding":
        receipt["metal_manifest_blob"] = "0" * 40
    elif forgery == "profile":
        receipt["profile"] = "unknown"
    elif forgery == "legacy-disguise":
        receipt.pop("profile")
        receipt.pop("metal_manifest_blob")
        receipt.pop("metal_catalog_blob")
    elif forgery == "shelf":
        (repo / "metal-library/sources/coupled.py.txt").write_text("VALUE = 'forged'\n")
    elif forgery == "catalogue":
        catalog_path = repo / "metal-library/catalog.json"
        catalog = json.loads(catalog_path.read_text())
        catalog["source_omissions"] = []
        catalog_path.write_text(json.dumps(catalog))
        receipt["metal_catalog_blob"] = git(repo, "hash-object", "metal-library/catalog.json")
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
    receipt.pop("profile")
    path.write_text(json.dumps(receipt))
    commit(repo)
    assert "profile" not in lifecycle.verify_substrate(repo, "legacy")


def test_invalid_profile_cannot_change_refs(repo):
    before = git(repo, "show-ref")
    assert generate(repo, "--profile", "cuda").returncode == 2
    assert git(repo, "show-ref") == before


def test_metal_library_import_and_all_native_assets_need_no_mlx():
    receipt_path = ROOT / ".base-source.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("profile", "generic") == "generic":
        assert not (ROOT / "enginetailor/models/d3lite/kernels.py").exists()
        return
    script = """
import importlib.abc, sys
class NoDevice(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mlx' or fullname.startswith('mlx.'):
            raise AssertionError('CPU closure check imported MLX')
sys.meta_path.insert(0, NoDevice())
from enginetailor.models.d3lite import kernels
assert len(kernels.KERNELS) == 5
for name in kernels.KERNELS:
    assert kernels.read_source(name).strip()
assert all(callable(getattr(kernels, name)) for name in
           ('gated_delta', 'causal_conv', 'half_split_rope', 'fused_prep'))
print('METAL LIBRARY CPU CLOSURE PASS')
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                            env=dict(os.environ, PYTHONNOUSERSITE="1"), text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "METAL LIBRARY CPU CLOSURE PASS" in result.stdout


def test_metal_inventory_is_only_the_operator_closure_and_method_tools():
    additions = [line for line in (ROOT / "base-manifest.metal").read_text().splitlines()
                 if line and not line.startswith("#")]
    assert additions == sorted(set(additions))
    model_paths = {path for path in additions if path.startswith("enginetailor/models/")}
    assert model_paths == {"enginetailor/models/d3lite/__init__.py", "enginetailor/models/d3lite/kernels.py"} | {
        "enginetailor/models/d3lite/native/" + name for name in
        ("causal_depthwise_conv.metal", "gated_delta_four_values.metal", "gated_delta_eight_lanes.metal",
         "gdn_fused_prep.metal", "rope_half_split.metal")}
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
