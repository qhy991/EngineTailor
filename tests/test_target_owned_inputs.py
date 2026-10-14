"""MiniCPM and Qwen3-ASR frozen inputs live with their target, not in campaign records.

Campaign directories are local-only records (docs/ARCHIVE.md). The oracles,
semantic originals and optimization intakes that gates, launchers and target
specs read are owned by `targets/<target-id>/`, with unchanged bytes and pins.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from enginetailor.models.minicpm import contract as minicpm, dspark_contract as dspark
from enginetailor.models.qwen3_asr import contract as asr
from orchestrate.optimization_intake import load_intake
from orchestrate.campaign.ecosystem import _require_nested_material_in_repo

ROOT = Path(__file__).resolve().parents[1]
MINICPM = ROOT / "targets/minicpm5-2b-m4-bf16-agent-v1"
ASR = ROOT / "targets/qwen3-asr-17b-m2-bf16-offline-v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    relative = Path(path).relative_to(ROOT).as_posix()
    return subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", relative],
                          capture_output=True).returncode == 0


@pytest.mark.parametrize("path,expected", [
    (minicpm.REFERENCE_PATH, minicpm.REFERENCE_SHA256),
    (dspark.REFERENCE_PATH, dspark.REFERENCE_SHA256),
    (asr.REFERENCE_PATH, asr.REFERENCE_SHA256),
    (dspark.TARGET_DIR / "original-output/original.json", dspark.ORIGINAL_SHA256),
])
def test_frozen_oracles_are_tracked_target_files_with_unchanged_pins(path, expected):
    assert path.is_relative_to(ROOT / "targets")
    assert tracked(path)
    assert sha256(path) == expected


def test_dspark_target_spec_semantic_reference_is_target_owned_and_bound():
    delivery = json.loads((MINICPM / "target-spec.dspark.json").read_text())["delivery"]
    reference = ROOT / delivery["semantic_reference"]
    assert reference == dspark.TARGET_DIR / "original-output"
    assert sha256(reference / "receipt.json") == delivery["semantic_receipt_sha256"]
    request = json.loads((reference / "request.json").read_text())
    assert request["worker_sha256"] == dspark.ORIGINAL_WORKER_SHA256


@pytest.mark.parametrize("target", [MINICPM, ASR])
def test_experiment_intake_registers_from_the_target_tree(target):
    experiment = json.loads((target / "experiment.json").read_text())["experiment"]
    intake_path = ROOT / experiment["intake"]
    assert intake_path.parent == target / "ecosystem"
    intake = load_intake(intake_path, expected_sha256=sha256(intake_path))
    _require_nested_material_in_repo(intake, intake_path=intake_path, repo_root=ROOT)
    for artifact in [s.artifact for s in intake.snapshots] + [
            e for d in intake.decisions for e in d.evidence]:
        assert tracked(artifact.resolve(intake_path.parent))


def test_model_and_launcher_code_reads_no_campaign_record():
    paths = [*ROOT.glob("enginetailor/models/minicpm/*.py"), *ROOT.glob("enginetailor/models/qwen3_asr/*.py"),
             *ROOT.glob("orchestrate/target_minicpm*.py"),
             *ROOT.glob("orchestrate/experiment_adapters/mlx_minicpm.py"),
             *ROOT.glob("orchestrate/experiment_adapters/mlx_qwen3_asr.py"),
             MINICPM / "target-spec.dspark.json"]
    offenders = [p.relative_to(ROOT).as_posix() for p in paths if "campaigns/" in p.read_text()]
    assert offenders == []
