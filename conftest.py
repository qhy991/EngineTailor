# Root conftest: put the repository root on sys.path so `pytest tests/`
# resolves `enginetailor`, `orchestrate`, `scripts`, `vendor`, and `native` imports
# without requiring an installed package (`python -m pytest` already does this;
# a bare `pytest` invocation does not).
#
# It also owns the CPU/device split.  A test marked ``device`` needs a real
# Metal/MLX device (and sometimes the shared Metal lock), so it is skipped unless
# ``--device`` is given.  With ``--device`` each device test either takes the
# shared locks for its own duration or skips with the reason; a device test never
# queues behind a running measurement.  A test that touches the shared host lock
# without the marker is a bug: it would block behind a measurement lane on a
# shared host (issue #546, a silent 35-minute hang), so the guard below fails it
# immediately instead of waiting.
import contextlib
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

DEVICE_MARKER = "device"
DEFAULT_DEVICE_LOCK_TIMEOUT = 120.0
_DEVICE_ITEM = {"item": None}


def pytest_addoption(parser):
    try:
        parser.addoption(
            "--device",
            action="store_true",
            default=False,
            help="run tests marked 'device' (needs an idle shared accelerator)",
        )
    except ValueError:  # another plugin already defines the flag
        pass
    try:
        parser.addoption(
            "--test-timeout",
            action="store",
            type=float,
            default=0.0,
            metavar="SECONDS",
            help="fail a test phase that exceeds SECONDS (0 disables; default 0)",
        )
    except ValueError:
        pass


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "device: needs a real Metal/MLX device or the shared accelerator lock; "
        "skipped unless --device is given",
    )
    _install_device_lock_guard()


def _emit(text):
    prefix = (
        "run-tests:"
        if os.environ.get("ENGINETAILOR_TEST_RUNNER") == "run-tests.sh"
        else "pytest:"
    )
    print(f"{prefix} {text}", file=sys.stderr, flush=True)


def _configured_locks():
    from scripts.device_lane import configured_locks

    return configured_locks()


def _canonical(path):
    try:
        resolved = Path(path).expanduser().resolve()
    except OSError:
        return False
    for candidate in _configured_locks():
        try:
            if candidate.expanduser().resolve() == resolved:
                return True
        except OSError:
            continue
    return False


def _current_item_is_device():
    item = _DEVICE_ITEM["item"]
    return item is not None and item.get_closest_marker(DEVICE_MARKER) is not None


def _install_device_lock_guard():
    """Bound test lock waits and keep CPU tests off the shared host lock.

    The guard is installed on ``orchestrate.lock_run`` because every in-process
    acquisition path calls through those module globals.  Subprocess ``lock_run``
    invocations are unaffected (they are a separate process by design).
    """
    from orchestrate import lock_run

    if getattr(lock_run, "_enginetailor_test_guard", False):
        return
    lock_run._enginetailor_test_guard = True

    original_adopt = lock_run._adopt_or_open

    def guarded_adopt(path):
        if _canonical(path) and not _current_item_is_device():
            raise AssertionError(
                "test touched the shared device lock "
                f"{path!r} without the 'device' marker; mark the test "
                "'pytest.mark.device' (it is skipped unless --device) or use "
                "pytest's tmp_path for an isolated lock"
            )
        return original_adopt(path)

    original_plan = lock_run._plan

    def bounded_plan(paths, *, deadline=None, timeout=None, ordered=False):
        # A device test may legitimately need the shared lock; it must not wait
        # forever for another lane, so an unbounded request gets a real bound.
        if deadline is None and timeout is None and not ordered:
            timeout = DEFAULT_DEVICE_LOCK_TIMEOUT
        return original_plan(paths, deadline=deadline, timeout=timeout, ordered=ordered)

    lock_run._adopt_or_open = guarded_adopt
    lock_run._plan = bounded_plan


def pytest_collection_modifyitems(config, items):
    device_items = [item for item in items if item.get_closest_marker(DEVICE_MARKER)]
    if not device_items:
        return
    if not config.getoption("--device"):
        reason = "device test skipped by the CPU-only run (pass --device to include it)"
        for item in device_items:
            item.add_marker(pytest.mark.skip(reason=reason))
        _emit(
            f"CPU-only run: skipping {len(device_items)} device tests "
            "(pass --device to include them)"
        )
        return

    from scripts.device_lane import probe

    state = probe()
    if not state.available:
        reason = "device unavailable: " + "; ".join(state.reasons or ["unknown"])
        for item in device_items:
            item.add_marker(pytest.mark.skip(reason=reason))
        _emit(f"{state.describe()}; skipping {len(device_items)} device tests")
        return
    _emit(
        f"{state.describe()}; running {len(device_items)} device tests, each under "
        "the shared lock"
    )


@pytest.fixture(autouse=True)
def _device_test_lease(request):
    """A device test owns the shared accelerator locks for its own duration.

    Taking the lock per test (instead of for the whole session) keeps a long CPU
    suite from blocking another lane for the whole run.  A lane that slips in
    between device tests makes the next one skip; it is never waited for.
    """
    if not (
        request.node.get_closest_marker(DEVICE_MARKER)
        and request.config.getoption("--device")
    ):
        yield
        return
    from scripts.device_lane import DeviceLease

    lease = DeviceLease()
    state = lease.acquire()
    if not state.available:
        pytest.skip("device unavailable: " + "; ".join(state.reasons or ["unknown"]))
    try:
        yield
    finally:
        lease.release()


class _TestTimeout(TimeoutError):
    pass


def _timeout_handler(_signum, _frame):
    raise _TestTimeout(
        f"test phase exceeded {os.environ.get('ENGINETAILOR_TEST_TIMEOUT', '?')} s"
    )


@contextlib.contextmanager
def _time_limit(seconds):
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    _DEVICE_ITEM["item"] = item
    seconds = item.config.getoption("--test-timeout", 0.0)
    os.environ["ENGINETAILOR_TEST_TIMEOUT"] = f"{seconds:g}" if seconds else "0"
    with _time_limit(seconds):
        yield


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_call(item):
    with _time_limit(item.config.getoption("--test-timeout", 0.0)):
        yield


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    with _time_limit(item.config.getoption("--test-timeout", 0.0)):
        yield
