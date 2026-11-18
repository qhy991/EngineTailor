"""The CPU/device lane: the hang in #546 must be impossible to repeat.

The failing behaviour was a CPU contract test that opened the *shared* Metal
lock and waited in a blocking ``flock`` behind another lane's measurement.  These
tests pin the two layers that now prevent it:

* ``scripts/device_lane.py`` — a bounded probe/lease that reports or refuses a
  busy device instead of queuing;
* the root ``conftest.py`` — device tests are skipped unless ``--device`` is
  given, a device session owns the shared locks or skips, and a CPU test that
  touches a shared lock fails immediately.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
import subprocess
import sys
import time

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import conftest as root_conftest  # noqa: E402  (the repository's pytest hooks)
from scripts import device_lane  # noqa: E402

HOLD_LOCK = """
import fcntl, sys, time
handle = open(sys.argv[1], "a+")
fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
print("READY", flush=True)
time.sleep(float(sys.argv[2]))
"""


class _Holder:
    def __init__(self, path: Path, seconds: float = 30.0):
        self.process = subprocess.Popen(
            [sys.executable, "-c", HOLD_LOCK, str(path), str(seconds)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        line = self.process.stdout.readline()
        assert line.strip() == "READY", line

    def __enter__(self):
        return self.process

    def __exit__(self, *exc):
        self.process.kill()
        self.process.wait(timeout=10)


def test_probe_reports_a_held_lock_and_recovers(tmp_path):
    lock = tmp_path / "device.lock"
    with _Holder(lock):
        state = device_lane.probe([lock], max_load=1e9)
        assert not state.available
        assert "held" in state.describe()
        assert state.locks and not state.locks[0].free
    state = device_lane.probe([lock], max_load=1e9)
    assert state.available, state.describe()


def test_probe_load_ceiling_is_a_soft_busy_reason(tmp_path):
    lock = tmp_path / "device.lock"
    state = device_lane.probe([lock], max_load=0.0)
    assert not state.available
    assert any("load 1-minute" in reason for reason in state.reasons)


def test_lease_refuses_a_busy_lock_without_waiting(tmp_path):
    lock = tmp_path / "device.lock"
    with _Holder(lock):
        lease = device_lane.DeviceLease([lock], max_load=1e9, acquire_timeout=0.2)
        started = time.monotonic()
        state = lease.acquire()
        elapsed = time.monotonic() - started
        assert not state.available and not lease.held
        assert elapsed < 2.0, f"bounded lease waited {elapsed:.1f}s"


def test_lease_owns_the_lock_until_release(tmp_path):
    lock = tmp_path / "device.lock"
    lease = device_lane.DeviceLease([lock], max_load=1e9, acquire_timeout=0.2)
    state = lease.acquire()
    assert state.available and lease.held
    contender = (
        "import fcntl,sys\n"
        "handle=open(sys.argv[1],'a+')\n"
        "try: fcntl.flock(handle.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
        "except BlockingIOError: raise SystemExit(0)\n"
        "raise SystemExit(3)\n"
    )
    blocked = subprocess.run([sys.executable, "-c", contender, str(lock)])
    assert blocked.returncode == 0, "a leaked lock would make the lease meaningless"
    lease.release()
    assert device_lane.probe([lock], max_load=1e9).available


def test_cpu_test_cannot_take_a_shared_device_lock(tmp_path, monkeypatch):
    lock = tmp_path / "device.lock"
    monkeypatch.setenv("ENGINETAILOR_TEST_DEVICE_LOCKS", str(lock))
    from orchestrate import lock_run

    with pytest.raises(AssertionError, match="without the 'device' marker"):
        with lock_run.acquired_locks([str(lock)]):
            pytest.fail("a CPU test acquired the shared device lock")


def test_device_marked_item_may_take_the_shared_lock(tmp_path, monkeypatch):
    lock = tmp_path / "device.lock"
    monkeypatch.setenv("ENGINETAILOR_TEST_DEVICE_LOCKS", str(lock))

    class _Marker:
        name = "device"

    class _Item:
        def get_closest_marker(self, name):
            return _Marker() if name == root_conftest.DEVICE_MARKER else None

    from orchestrate import lock_run

    previous = root_conftest._DEVICE_ITEM["item"]
    root_conftest._DEVICE_ITEM["item"] = _Item()
    try:
        with lock_run.acquired_locks([str(lock)], timeout=1) as descriptors:
            assert descriptors
    finally:
        root_conftest._DEVICE_ITEM["item"] = previous


def test_test_phase_timeout_interrupts_a_sleep():
    with pytest.raises(root_conftest._TestTimeout):
        with root_conftest._time_limit(0.05):
            time.sleep(5)


def test_run_tests_rejects_an_invalid_timeout():
    result = subprocess.run(
        ["bash", str(REPO / "scripts/run-tests.sh"), "--timeout", "soon"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 2
    assert "--timeout needs a non-negative number" in result.stderr


def _run_tests(tmp_path, *args, env=None):
    base_env = os.environ.copy()
    base_env.update(env or {})
    return subprocess.run(
        ["bash", str(REPO / "scripts/run-tests.sh"), "--python", sys.executable, *args],
        cwd=REPO, capture_output=True, text=True, timeout=180, env=base_env,
    )


def test_run_tests_device_busy_skips_instead_of_hanging(tmp_path):
    lock = tmp_path / "device.lock"
    probe = {"ENGINETAILOR_TEST_DEVICE_LOCKS": str(lock)}
    with _Holder(lock):
        started = time.monotonic()
        result = _run_tests(
            tmp_path,
            "--device",
            "--tests", "tests/test_mlx_candidate_metal_qk_norm_rope.py",
            env=probe,
        )
        elapsed = time.monotonic() - started
    assert result.returncode == 0, result.stdout + result.stderr
    assert "device busy" in result.stderr, result.stderr
    assert re.search(r"skipping [1-9][0-9]* device tests", result.stderr), result.stderr
    assert elapsed < 60, f"a busy device took {elapsed:.1f}s"


def test_run_tests_device_idle_runs_the_device_lane(tmp_path):
    lock = tmp_path / "device.lock"
    result = _run_tests(
        tmp_path,
        "--device",
        "--tests", "tests/test_mlx_candidate_metal_qk_norm_rope.py",
        env={"ENGINETAILOR_TEST_DEVICE_LOCKS": str(lock)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "device idle" in result.stderr, result.stderr
    assert re.search(r"running [1-9][0-9]* device tests", result.stderr), result.stderr


def test_cpu_only_run_reports_device_skips(tmp_path):
    result = _run_tests(
        tmp_path,
        "--tests", "tests/test_mlx_candidate_metal_qk_norm_rope.py",
        env={"ENGINETAILOR_TEST_DEVICE_LOCKS": str(tmp_path / "device.lock")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r"CPU-only run: skipping [1-9][0-9]* device tests", result.stderr), result.stderr
