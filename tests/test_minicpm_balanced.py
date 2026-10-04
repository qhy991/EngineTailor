"""Counterbalanced timing, source binding and immutable evidence without Metal."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts import measure_minicpm_balanced as balanced


def quartets(ratio=1.0, *, drift=0.0, interior=0.0):
    data = [{"A": [], "B": []} for _ in range(10)]
    for block, position, role, _ in balanced.order():
        value = 100 * math.exp(drift * (4 * block + position) + (interior if position in (1, 2) else 0))
        if role == "B":
            value *= ratio
        data[block][role].append({"metric": value, "cases": {"one": value, "two": value}})
    return data


def test_schedule_balances_time_and_interior_exterior_roles():
    schedule = balanced.order()
    assert len(schedule) == 40
    assert "".join(row[2] for row in schedule) == "ABBABAAB" * 5
    for block in range(10):
        rows = [row for row in schedule if row[0] == block]
        assert [row[1] for row in rows] == [0, 1, 2, 3]
        for role in "AB":
            assert sum(row[1] for row in rows if row[2] == role) == 3
            assert [row[3] for row in rows if row[2] == role] == [0, 1]
    for role in "AB":
        assert sum(row[2] == role and row[1] in (1, 2) for row in schedule) == 10


def test_linear_drift_and_fixed_interior_bias_cancel_without_awarding_gain():
    result = balanced.summarize(quartets(drift=.003, interior=-.012), "aa")
    assert result["calibration_pass"]
    assert result["geometric_ratio"] == pytest.approx(1, abs=1e-12)
    assert result["ABBA_geometric_ratio"] < 1 < result["BAAB_geometric_ratio"]
    assert not balanced.summarize(quartets(drift=.003, interior=-.012), "gain")["gain_pass"]


def test_stable_sub_one_percent_gain_remains_eligible():
    result = balanced.summarize(quartets(.999), "gain")
    assert result["gain_pass"] and .99 < result["upper_95_one_sided"] < 1


def test_identical_source_role_bias_cannot_pass_calibration():
    assert not balanced.summarize(quartets(.994), "aa")["calibration_pass"]


def test_one_case_regression_blocks_aggregate_gain():
    data = quartets(.9)
    for quartet in data:
        for arm in quartet["B"]:
            arm["cases"]["one"] = 104
    result = balanced.summarize(data, "gain")
    assert not result["case_guard_pass"] and not result["gain_pass"]


@pytest.mark.parametrize("tamper", ["missing_quartet", "missing_arm", "missing_case", "nan"])
def test_cannot_trim_or_corrupt_observations(tamper):
    data = quartets(.98)
    if tamper == "missing_quartet":
        data.pop()
    elif tamper == "missing_arm":
        data[0]["A"].pop()
    elif tamper == "missing_case":
        del data[0]["B"][0]["cases"]["one"]
    else:
        data[0]["B"][0]["metric"] = float("nan")
    with pytest.raises(ValueError):
        balanced.summarize(data, "gain")


def test_collection_binds_all_forty_arms_and_never_overwrites(tmp_path, monkeypatch):
    trusted = balanced.trusted
    actual_root = balanced.ROOT
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(balanced, "ROOT", root)
    monkeypatch.setattr(trusted, "ROOT", root)

    def git(*args, cwd=None):
        return subprocess.check_output(["git", *args], cwd=cwd or root, text=True).strip()

    monkeypatch.setattr(trusted, "git", git)
    git("init", "-b", "main")
    git("config", "user.name", "Balanced test")
    git("config", "user.email", "balanced@example.invalid")
    paths = (*trusted.PROTECTED, balanced.PROTOCOL_PATH, "scripts/measure_minicpm_pairs.py", "scripts/measure_minicpm_balanced.py")
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual_root / name, path)
    (root / trusted.REFERENCE).write_text(json.dumps({"snapshot": {"manifest_sha256": "d" * 64},
        "cases": [{"id": "case", "category": "coding"}]}))
    git("add", ".")
    git("commit", "-m", "frozen CPU-only timing fixture")
    commit = git("rev-parse", "HEAD")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", str(tmp_path / "metal.lock"))
    commands = []

    def fake_arm(command, *, cwd, env, log, timeout, descriptor):
        commands.append(command)
        data = {"source_commit": commit, "variant": "candidate", "repeats": 1,
                "trajectory": "frozen-original", "mode": "cold-prefill",
                "reference_sha256": trusted.sha(root / trusted.REFERENCE),
                "suite_sha256": trusted.sha(root / trusted.SUITE),
                "snapshot_manifest_sha256": "d" * 64,
                "category_geomean_latency_ms": 100,
                "samples": [{"id": "case", "category": "coding", "repeat": 0, "latency_ms": 100}]}
        Path(command[-1]).write_text(json.dumps(data))
        log.write_text("fake CPU-only timing\n")
        assert command[command.index("--repeats") + 1] == "1"
        assert env["HF_HUB_OFFLINE"] == "1" and descriptor >= 0 and timeout <= 600
        assert env["PYTHONPATH"] == str(cwd)

    monkeypatch.setattr(trusted, "bounded_arm", fake_arm)
    args = argparse.Namespace(baseline=commit, candidate=commit, mode="aa", arm_timeout=600,
        deadline=(datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat(),
        snapshot=snapshot, output=tmp_path / "measure")
    assert balanced.run(args) == 0
    receipt_path = args.output / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "completed" and receipt["summary"]["calibration_pass"]
    assert len(receipt["arms"]) == len(commands) == 40
    assert len(receipt["artifacts"]) == 80 and not receipt["cleanup_errors"]
    assert receipt["protocol_sha256"] == trusted.sha(root / balanced.PROTOCOL_PATH)
    assert receipt["original_helper_sha256"] == trusted.sha(root / "scripts/measure_minicpm_pairs.py")
    assert receipt["helper_sha256"] == trusted.sha(root / "scripts/measure_minicpm_balanced.py")
    for record in receipt["arms"]:
        assert trusted.sha(args.output / record["output_file"]) == record["output_sha256"]
    assert "source-A" not in git("worktree", "list") and "source-B" not in git("worktree", "list")
    original_receipt = receipt_path.read_bytes()
    with pytest.raises(FileExistsError):
        balanced.run(args)
    assert receipt_path.read_bytes() == original_receipt

    # Dirty trusted collection infrastructure is preserved as a failed receipt,
    # rather than silently measured with a different protocol.
    (root / balanced.PROTOCOL_PATH).write_text("tampered protocol")
    args.output = tmp_path / "tampered"
    assert balanced.run(args) == 1
    failed = json.loads((args.output / "receipt.json").read_text())
    assert failed["status"] == "failed" and not failed["arms"]
    assert "not committed unchanged" in failed["error"]
