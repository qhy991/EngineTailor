"""Statistics, evidence integrity, and bounded child supervision without Metal."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

SPEC = importlib.util.spec_from_file_location("minicpm_pairs", Path(__file__).resolve().parents[1] / "scripts/measure_minicpm_pairs.py")
pairs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pairs)


def blocks(ratios):
    return [{"A": {"metric": 100, "cases": {"a": 100, "b": 100}},
             "B": {"metric": 100 * ratio, "cases": {"a": 100 * ratio, "b": 100 * ratio}}}
            for ratio in ratios]


def test_ten_blocks_alternate_and_balance_ab_ba():
    schedule = pairs.order()
    assert len(schedule) == 20
    assert [arm for _, arm in schedule] == list("ABBA") * 5
    assert all({arm for block, arm in schedule if block == i} == {"A", "B"} for i in range(10))


def test_stable_sub_one_percent_gain_is_eligible():
    result = pairs.summarize(blocks([.999 + (-1) ** i * .00001 for i in range(10)]), "gain")
    assert result["gain_pass"]
    assert .99 < result["upper_95_one_sided"] < 1


def test_positive_point_estimate_without_stability_fails():
    result = pairs.summarize(blocks([.96, 1.03] * 5), "gain")
    assert result["geometric_ratio"] < 1 < result["upper_95_one_sided"]
    assert not result["gain_pass"]


def test_one_case_regression_blocks_an_aggregate_gain():
    data = blocks([.98] * 10)
    for block in data:
        block["B"]["cases"]["a"] = 104
    result = pairs.summarize(data, "gain")
    assert not result["case_guard_pass"] and not result["gain_pass"]


def test_aa_checks_calibration_without_awarding_an_optimization():
    result = pairs.summarize(blocks([.999, 1.001] * 5), "aa")
    assert result["calibration_pass"] and "gain_pass" not in result
    assert not pairs.summarize(blocks([.97] * 10), "aa")["calibration_pass"]


def test_cannot_discard_a_failed_pair():
    with pytest.raises(ValueError, match="ten complete"):
        pairs.summarize(blocks([.9] * 9), "gain")


def arm_data():
    return {"source_commit": "a" * 40, "variant": "candidate", "repeats": 1,
            "trajectory": "frozen-original", "mode": "cold-prefill",
            "reference_sha256": "b" * 64, "suite_sha256": "c" * 64,
            "snapshot_manifest_sha256": "d" * 64,
            "category_geomean_latency_ms": 100,
            "samples": [{"id": "case", "category": "coding", "repeat": 0, "latency_ms": 100}]}


@pytest.mark.parametrize("tamper", ["commit", "suite", "metric", "duplicates", "nan"])
def test_arm_tampering_is_rejected(tamper):
    data = arm_data()
    bindings = {key: data[key] for key in ("reference_sha256", "suite_sha256", "snapshot_manifest_sha256")}
    if tamper == "commit":
        data["source_commit"] = "e" * 40
    elif tamper == "suite":
        data["suite_sha256"] = "0" * 64
    elif tamper == "metric":
        data["category_geomean_latency_ms"] = 50
    elif tamper == "duplicates":
        data["samples"] *= 2
    else:
        data["samples"][0]["latency_ms"] = float("nan")
    with pytest.raises(ValueError):
        pairs.validate_arm(data, commit="a" * 40, variant="candidate", bindings=bindings, categories={"case": "coding"})


def test_arm_timeout_terminates_process_group(tmp_path):
    descriptor = os.open(tmp_path / "lock", os.O_CREAT | os.O_RDWR, 0o600)
    pidfile = tmp_path / "descendant.pid"
    command = ("import pathlib,subprocess,sys,time; "
               "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
               f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid)); time.sleep(30)")
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            pairs.bounded_arm([sys.executable, "-c", command],
                              cwd=tmp_path, env=os.environ.copy(), log=tmp_path / "child.log",
                              timeout=.5, descriptor=descriptor)
        assert time.monotonic() - started < 3
        status = subprocess.run(["ps", "-o", "stat=", "-p", pidfile.read_text()],
                                capture_output=True, text=True).stdout.strip()
        assert not status or status.startswith("Z")
    finally:
        os.close(descriptor)
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_collection_preserves_all_twenty_arms_and_never_overwrites(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(pairs, "ROOT", root)
    # git's default cwd is bound at function definition; explicitly use this fixture.
    def git(*args, cwd=None):
        return subprocess.check_output(["git", *args], cwd=cwd or root, text=True).strip()
    monkeypatch.setattr(pairs, "git", git)
    git("init", "-b", "main")
    git("config", "user.name", "Pair test")
    git("config", "user.email", "pair@example.invalid")
    for name in pairs.PROTECTED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    (root / pairs.REFERENCE).write_text(json.dumps({"snapshot": {"manifest_sha256": "d" * 64},
        "cases": [{"id": "case", "category": "coding"}]}))
    git("add", ".")
    git("commit", "-m", "frozen test reference")
    commit = git("rev-parse", "HEAD")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", str(tmp_path / "metal.lock"))

    def fake_arm(command, *, cwd, env, log, timeout, descriptor):
        data = arm_data()
        data.update(source_commit=commit, reference_sha256=pairs.sha(root / pairs.REFERENCE),
                    suite_sha256=pairs.sha(root / pairs.SUITE))
        Path(command[-1]).write_text(json.dumps(data))
        log.write_text("fake CPU-only timing\n")
        assert command[command.index("--repeats") + 1] == "1"
        assert env["HF_HUB_OFFLINE"] == "1" and descriptor >= 0 and timeout <= 600
    monkeypatch.setattr(pairs, "bounded_arm", fake_arm)
    args = argparse.Namespace(baseline=commit, candidate=commit, mode="aa", baseline_variant="candidate",
                              arm_timeout=600, deadline=None, snapshot=snapshot, output=tmp_path / "measure")
    assert pairs.run(args) == 0
    receipt = json.loads((args.output / "receipt.json").read_text())
    assert receipt["status"] == "completed" and len(receipt["arms"]) == 20
    assert len(receipt["artifacts"]) == 40 and not receipt["cleanup_errors"]
    assert "source-A" not in git("worktree", "list")
    with pytest.raises(FileExistsError):
        pairs.run(args)
