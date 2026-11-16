"""Exercise real portable lock ownership without launching an agent or GPU."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "orchestrate" / "lock_run.py"


def test_nested_acquisition_adopts_real_descriptors_without_unlocking_parent(tmp_path):
    from orchestrate.lock_run import acquired_locks, inherited_lock_fds
    lock = tmp_path / 'device.lock'
    with acquired_locks([str(lock)]) as outer:
        with acquired_locks([str(lock)], deadline=time.time() + 1) as inner:
            assert outer != inner
            assert set(inherited_lock_fds([str(lock)])) == set(outer + inner)
            assert_locked(lock)
        assert_locked(lock)
    assert_unlocked(lock)


def test_environment_lock_names_do_not_grant_ownership(tmp_path, monkeypatch):
    from orchestrate.lock_run import inherited_lock_fds
    lock = tmp_path / 'device.lock'
    lock.touch()
    monkeypatch.setenv('ENGINETAILOR_MEASUREMENT_LOCKS', json.dumps([str(lock)]))
    assert inherited_lock_fds() == ()


def test_deadline_releases_partial_lock_set(tmp_path):
    from orchestrate.lock_run import acquired_locks
    first, second = tmp_path / 'a.lock', tmp_path / 'b.lock'
    with second.open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match='deadline'):
            with acquired_locks([str(first), str(second)], deadline=time.time() + .1):
                pytest.fail('contended device admitted')
        assert_unlocked(first)


def test_an_expired_deadline_admits_nothing_even_when_the_lock_is_free(tmp_path):
    # A queue charge that has run out must not start work it can no longer pay
    # for, however idle the accelerator happens to look at this instant.
    from orchestrate.lock_run import LockTimeout, acquired_locks
    lock = tmp_path / 'device.lock'
    with pytest.raises(LockTimeout, match='deadline'):
        with acquired_locks([str(lock)], deadline=time.time() - 1):
            pytest.fail('expired charge admitted')
    assert_unlocked(lock)


def test_an_adopted_descriptor_satisfies_all_or_release_acquisition(tmp_path):
    # Adoption used to exist only on the sorted path and all-or-release only on
    # the ordered one. A nested job under an ordered bound would otherwise spin
    # against its own ancestor until the bound expired.
    from orchestrate.lock_run import acquired_locks
    first, second = tmp_path / 'tmp.lock', tmp_path / 'cache.lock'
    with acquired_locks([str(first), str(second)]):
        with acquired_locks([str(first), str(second)], ordered=True, timeout=.5) as inner:
            assert len(inner) == 2
            assert_locked(first)
            assert_locked(second)


def test_ordered_acquisition_requires_a_bound(tmp_path):
    from orchestrate.lock_run import acquired_locks
    with pytest.raises(ValueError, match='requires a deadline or a timeout'):
        with acquired_locks([str(tmp_path / 'x.lock')], ordered=True):
            pytest.fail('unbounded all-or-release admitted')


def test_a_deadline_and_a_timeout_are_alternatives(tmp_path):
    from orchestrate.lock_run import acquired_locks
    with pytest.raises(ValueError, match='not both'):
        with acquired_locks([str(tmp_path / 'x.lock')], deadline=time.time() + 1, timeout=1):
            pytest.fail('two conflicting bounds admitted')
    result = subprocess.run([sys.executable, str(RUNNER), "--lock", str(tmp_path / 'x.lock'),
                             "--acquire-order=argument", "--acquire-timeout", "1",
                             "--deadline", str(time.time() + 1),
                             "--", sys.executable, "-c", "pass"], capture_output=True, text=True)
    assert result.returncode == 2 and "alternatives" in result.stderr


def test_a_missed_deadline_reports_status_75_rather_than_a_traceback(tmp_path):
    marker = tmp_path / 'child-ran'
    result = subprocess.run([sys.executable, str(RUNNER), "--lock", str(tmp_path / 'device.lock'),
                             "--deadline", str(time.time() - 1), "--",
                             sys.executable, "-c", f"open({str(marker)!r}, 'w')"],
                            capture_output=True, text=True)
    assert result.returncode == 75
    assert "deadline" in result.stderr and "Traceback" not in result.stderr
    assert not marker.exists()


def start_locked(lock: Path, program: str, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(RUNNER), "--lock", str(lock), "--",
         sys.executable, "-c", program, *map(str, args)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_file(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        if process.poll() is not None:
            _, error = process.communicate()
            pytest.fail(f"locked child exited before readiness: {error}")
        time.sleep(0.01)
    assert path.exists(), "child did not become ready"


def assert_locked(path: Path) -> None:
    with path.open("a+") as stream:
        with pytest.raises(BlockingIOError):
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def assert_unlocked(path: Path) -> None:
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


HOLD_PROGRAM = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
"""


def test_lock_serializes_commands_and_propagates_exit_status(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("slot.lock", "ready", "finish"))
    first = start_locked(lock, HOLD_PROGRAM, ready, finish)
    second = None
    try:
        wait_file(ready, first)
        assert_locked(lock)
        second_ready = tmp_path / "second"
        second = start_locked(lock,
            "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('entered'); sys.exit(7)",
            second_ready)
        time.sleep(0.15)
        assert not second_ready.exists()
        finish.touch()
        assert first.wait(timeout=5) == 0
        assert second.wait(timeout=5) == 7
        assert second_ready.exists()
        assert_unlocked(lock)
    finally:
        finish.touch()
        first.wait(timeout=5)
        if second is not None:
            second.wait(timeout=5)


def test_termination_waits_for_child_before_releasing_lock(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("device.lock", "ready", "finish"))
    process = start_locked(lock, HOLD_PROGRAM, ready, finish)
    try:
        wait_file(ready, process)
        process.send_signal(signal.SIGTERM)
        time.sleep(0.15)
        assert process.poll() is None
        assert_locked(lock)
        finish.touch()
        assert process.wait(timeout=5) == 0
        assert_unlocked(lock)
    finally:
        finish.touch()
        process.wait(timeout=5)


def test_signal_is_forwarded_and_exit_status_matches(tmp_path):
    lock, ready = tmp_path / "device.lock", tmp_path / "ready"
    process = start_locked(lock,
        "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)", ready)
    try:
        wait_file(ready, process)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) == 128 + signal.SIGTERM
        assert_unlocked(lock)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=5)


def test_child_retains_lock_if_only_wrapper_is_killed(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("device.lock", "ready", "finish"))
    process = start_locked(lock, HOLD_PROGRAM, ready, finish)
    try:
        wait_file(ready, process)
        process.kill()
        process.wait(timeout=5)
        assert_locked(lock)
    finally:
        finish.touch()
        process.wait(timeout=5)
        # The orphan still inherits stdout; communicate waits for its exit.
        process.communicate(timeout=5)
    assert_unlocked(lock)


def test_multi_device_set_remains_locked_for_entire_child(tmp_path):
    first, second = tmp_path / "a.lock", tmp_path / "b.lock"
    ready, finish = tmp_path / "ready", tmp_path / "finish"
    process = subprocess.Popen(
        [sys.executable, str(RUNNER), "--lock", str(second), "--lock", str(first),
         "--", sys.executable, "-c", HOLD_PROGRAM, str(ready), str(finish)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_file(ready, process)
        assert_locked(first)
        assert_locked(second)
        finish.touch()
        assert process.wait(timeout=5) == 0
        assert_unlocked(first)
        assert_unlocked(second)
    finally:
        finish.touch()
        process.wait(timeout=5)


def test_exec_failure_releases_locks(tmp_path):
    first, second = tmp_path / "a.lock", tmp_path / "b.lock"
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--lock", str(second), "--lock", str(first),
         "--", str(tmp_path / "missing-command")],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 127
    assert_unlocked(first)
    assert_unlocked(second)


def test_worker_and_verifier_shell_scripts_parse():
    for relative in ("orchestrate/spawn.sh", "orchestrate/verify.sh"):
        subprocess.run(["/bin/bash", "-n", str(REPO / relative)], check=True)


@pytest.mark.parametrize("failed_stage", ["smoke", "semantic", None])
def test_verify_requires_semantic_review_and_smoke_before_gate(tmp_path, failed_stage):
    trusted = tmp_path / "trusted"
    tools = trusted / "orchestrate"
    tools.mkdir(parents=True)
    verify = tools / "verify.sh"
    verify.write_text((REPO / "orchestrate" / "verify.sh").read_text())
    worker = tmp_path / "enginetailor-test"
    worker.mkdir()
    (worker / ".task-base").write_text("a" * 40)
    log = tmp_path / "calls.jsonl"
    interpreter = tmp_path / "test-python"
    interpreter.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
args = sys.argv[1:]
with open(os.environ['CALL_LOG'], 'a') as stream:
    stream.write(json.dumps(args) + '\\n')
if args and args[0] == '-c':
    if 'semantic_module' in args[1]:
        print(os.path.join(args[3], 'orchestrate', 'semantic_compare.py'))
    else:
        print('enginetailor.smoke')
if args[:2] == ['-m', 'enginetailor.smoke'] and os.environ['FAILED_STAGE'] == 'smoke':
    sys.exit(3)
if '--check-review' in args and os.environ['FAILED_STAGE'] == 'semantic':
    sys.exit(4)
""")
    interpreter.chmod(0o755)
    env = {
        **os.environ,
        "CALL_LOG": str(log),
        "FAILED_STAGE": failed_stage or "",
        "ENGINETAILOR_PYTHON": str(interpreter),
        "ENGINETAILOR_ACCELERATOR_LOCK": "",
        "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED": "1",
        "ENGINETAILOR_SEMANTIC_BASELINE": "b" * 40,
        "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": "fusion",
        "ENGINETAILOR_MODEL_DIR": str(tmp_path / "snapshot"),
    }
    result = subprocess.run(["/bin/bash", str(verify), "test"], env=env,
                            capture_output=True, text=True, timeout=5)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    semantic = [args for args in calls if "--check-review" in args]
    gates = [args for args in calls if args and args[0].endswith("acceptance_runner.py")]
    assert result.returncode == {"smoke": 3, "semantic": 4, None: 0}[failed_stage]
    if failed_stage == "smoke":
        assert not semantic
    else:
        args = semantic[0]
        assert args[0] == str(tools / "semantic_compare.py")
        assert args[args.index("--baseline") + 1] == "b" * 40
        assert args[args.index("--candidate-variant") + 1] == "fusion"
        assert args[args.index("--snapshot") + 1] == env["ENGINETAILOR_MODEL_DIR"]
    assert len(gates) == (2 if failed_stage is None else 0)



ORDERED_HOLD = """
import os, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(str(os.getpid()))
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
"""


def run_ordered(locks, *args, timeout="5"):
    argv = [sys.executable, str(RUNNER), "--acquire-order=argument", f"--acquire-timeout={timeout}"]
    for lock in locks:
        argv += ["--lock", str(lock)]
    return subprocess.Popen(argv + ["--", sys.executable, "-c", ORDERED_HOLD, *map(str, args)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_canonical_paths_keep_argument_order_and_drop_duplicates(tmp_path):
    from orchestrate.lock_run import canonical_paths
    a, b = tmp_path / "z.lock", tmp_path / "a.lock"
    assert canonical_paths([str(a), str(b), str(a)], ordered=True) == [str(a.resolve()), str(b.resolve())]
    assert canonical_paths([str(a), str(b)], ordered=False) == [str(b.resolve()), str(a.resolve())]


def test_ordered_mode_requires_a_timeout(tmp_path):
    result = subprocess.run([sys.executable, str(RUNNER), "--acquire-order=argument", "--lock", str(tmp_path / "x"),
                             "--", sys.executable, "-c", "pass"], capture_output=True, text=True)
    assert result.returncode == 2 and "must be given together" in result.stderr


def test_ordered_mode_holds_both_locks_for_the_child(tmp_path):
    first, second = tmp_path / "tmp.lock", tmp_path / "cache.lock"
    ready, release = tmp_path / "ready", tmp_path / "release"
    process = run_ordered([first, second], ready, release)
    wait_file(ready, process)
    assert_locked(first)
    assert_locked(second)
    release.write_text("go")
    assert process.wait(timeout=10) == 0
    assert_unlocked(first)
    assert_unlocked(second)


def test_ordered_mode_times_out_before_starting_the_command(tmp_path):
    first, second = tmp_path / "tmp.lock", tmp_path / "cache.lock"
    holder_ready, holder_release = tmp_path / "holder-ready", tmp_path / "holder-release"
    holder = start_locked(second, ORDERED_HOLD, holder_ready, holder_release)
    wait_file(holder_ready, holder)
    marker = tmp_path / "child-ran"
    result = subprocess.run([sys.executable, str(RUNNER), "--acquire-order=argument", "--acquire-timeout=0.5",
                             "--lock", str(first), "--lock", str(second), "--",
                             sys.executable, "-c", f"open({str(marker)!r}, 'w')"], capture_output=True, text=True)
    assert result.returncode == 75 and "within 0.5 s" in result.stderr
    assert not marker.exists()
    assert_unlocked(first)
    holder_release.write_text("go")
    assert holder.wait(timeout=10) == 0


def test_ordered_contender_releases_so_an_inverse_legacy_holder_finishes(tmp_path):
    tmp_lock, cache_lock = tmp_path / "tmp.lock", tmp_path / "cache.lock"
    legacy_has_cache, legacy_release = tmp_path / "legacy-cache", tmp_path / "legacy-release"
    legacy = start_locked(cache_lock, """
import sys, time
from pathlib import Path
Path(sys.argv[1]).write_text("1")
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
""", legacy_has_cache, legacy_release)
    wait_file(legacy_has_cache, legacy)
    contender_ready, contender_release = tmp_path / "contender-ready", tmp_path / "contender-release"
    contender = run_ordered([tmp_lock, cache_lock], contender_ready, contender_release, timeout="20")
    time.sleep(0.5)
    assert not contender_ready.exists()
    assert_unlocked(tmp_lock)
    legacy_release.write_text("go")
    assert legacy.wait(timeout=10) == 0
    wait_file(contender_ready, contender)
    assert_locked(tmp_lock)
    assert_locked(cache_lock)
    contender_release.write_text("go")
    assert contender.wait(timeout=10) == 0
