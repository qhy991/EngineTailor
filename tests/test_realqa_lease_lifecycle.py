"""CPU-only private-lease and realQA server lifecycle regression fixtures."""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from enginetailor.models.mlx import bench_realqa as bench
from enginetailor.models.mlx import snapshot

ROOT = Path(__file__).resolve().parents[1]


def wait_for(path, timeout=5):
    until = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert path.exists(), str(path)


@pytest.mark.parametrize("killed_role", ["outer", "gate", "arm"])
@pytest.mark.parametrize("lease_owner", ["canonical", "standalone"])
def test_private_lease_survives_every_forced_intermediate_death(tmp_path, killed_role, lease_owner):
    """Actual capture/capture/server hops; no shared lock, model or GPU."""
    script = tmp_path / "chain.py"
    script.write_text('''import contextlib,json,os,sys,time,subprocess
from pathlib import Path
root,folder,role=sys.argv[1:]; base=Path(folder); sys.path.insert(0,root)
Path(base/(role+'.pid')).write_text(str(os.getpid()))
if role in ('outer','gate'):
    from orchestrate.acceptance_runner import _run_captured
    next_role='gate' if role=='outer' else 'arm'
    from enginetailor.models.mlx import bench_realqa as b
    ownership=b._standalone_metal_lock(base/'private.lock') if role=='outer' and os.environ.get('CPU_STANDALONE_FIXTURE')=='1' else contextlib.nullcontext()
    with ownership:
        code,_=_run_captured([sys.executable,__file__,root,folder,next_role],cwd=Path(root),environment=dict(os.environ),timeout_seconds=8)
    raise SystemExit(code)
if role=='arm':
    from enginetailor.models.mlx import bench_realqa as b
    real=subprocess.Popen
    b.subprocess.Popen=lambda argv,**kw: real([sys.executable,__file__,root,folder,'server'],**kw)
    with open(os.devnull,'w') as log:
        with b._owned_server(folder,root,'same',base/'port',log):
            while not (base/'stop').exists(): time.sleep(.01)
else:
    lock=os.stat(base/'private.lock'); lease=[]
    for fd in range(3,64):
        try:
            st=os.fstat(fd)
            if (st.st_dev,st.st_ino)==(lock.st_dev,lock.st_ino): lease.append(fd)
        except OSError: pass
    (base/'ready').write_text(json.dumps({'pid':os.getpid(),'lease_fds':lease}))
    until=float(os.environ['ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC'])
    while not (base/'stop').exists() and time.monotonic()<until: time.sleep(.01)
''')
    contender_script = tmp_path / "contender.py"
    contender_script.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text('acquired')\n")
    acquired, ready, stop = [tmp_path / name for name in ("acquired", "ready", "stop")]
    processes = []
    identities = {}
    with (tmp_path / "log").open("w") as log:
        try:
            command = [sys.executable, str(script), str(ROOT), str(tmp_path), "outer"]
            environment = dict(os.environ)
            if lease_owner == "canonical":
                command = [sys.executable, "-m", "orchestrate.lock_run", "--lock", str(tmp_path / "private.lock"), "--", *command]
            else:
                environment["CPU_STANDALONE_FIXTURE"] = "1"
            holder = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=log, start_new_session=True)
            processes.append(holder)
            wait_for(ready)
            record = json.loads(ready.read_text())
            assert record["lease_fds"], "lease descriptor was dropped at a real child hop"
            identities = {role: int((tmp_path / (role + ".pid")).read_text()) for role in ("outer", "gate", "arm", "server")}
            os.kill(identities[killed_role], signal.SIGKILL)
            holder.wait(timeout=4)
            contender = subprocess.Popen([sys.executable, "-m", "orchestrate.lock_run", "--lock",
                str(tmp_path / "private.lock"), "--", sys.executable, str(contender_script), str(acquired)],
                cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
            processes.append(contender)
            time.sleep(.15)
            os.kill(record["pid"], 0)
            assert contender.poll() is None and not acquired.exists()
            stop.write_text("normal fixture exit")
            assert contender.wait(timeout=4) == 0
            assert acquired.exists()
        finally:
            stop.write_text("normal fixture exit")
            for process in processes:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=4)
            for role, pid in identities.items():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)


def fake_server_dependencies(tmp_path, monkeypatch):
    closed = []
    runner = SimpleNamespace(variant="fusion", weight_dtypes={"bfloat16": 310}, model=object(),
        mx=SimpleNamespace(device_info=lambda: {"device_name": "Apple M4", "memory_size": bench.LIMIT}),
        memory_stats=lambda: {"peak_bytes": 1024}, reset_peak_memory=lambda: None,
        close=lambda: closed.append(True))
    monkeypatch.setattr(bench, "clean_commit", lambda *_: "same")
    monkeypatch.setattr(bench, "runtime_bindings", lambda *_: {})
    monkeypatch.setattr(bench, "snapshot_identity", lambda *_: {})
    monkeypatch.setattr(bench, "runtime_module", lambda *_: SimpleNamespace(MlxRunner=lambda *a, **k: runner,
        mlx_parameter_dtype_summary=lambda *_: {"bfloat16": 310}))
    monkeypatch.setattr(snapshot, "resolve_snapshot", lambda *_: object())
    monkeypatch.setattr(snapshot, "load_tokenizer", lambda *_: object())
    monkeypatch.setattr(bench, "trusted_inputs", lambda *_: {"eos_token_ids": [2], "cases": []})
    monkeypatch.setattr(bench, "environment_manifest", lambda *a, **k: {"packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}})
    args = SimpleNamespace(runtime_worktree=tmp_path, expected_commit="same", snapshot=tmp_path,
        port_file=tmp_path / "port")
    return args, closed


def test_actual_idle_http_server_expires_and_closes_runner(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + .38))
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="server deadline expired"):
        bench.serve(args)
    assert args.port_file.exists() and closed == [True]
    assert time.monotonic() - started < .8


def test_preparation_failure_after_runner_load_still_closes(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 2))
    def fail(*args): raise RuntimeError("tokenizer failed")
    monkeypatch.setattr(snapshot, "load_tokenizer", fail)
    with pytest.raises(RuntimeError, match="tokenizer failed"):
        bench.serve(args)
    assert closed == [True]


def test_http_close_failure_still_closes_runner(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 2))
    class Server:
        server_port = 12345
        def __init__(self, *args): pass
        def handle_request(self): raise TimeoutError()
        def server_close(self): raise RuntimeError("HTTP close failed")
    monkeypatch.setattr(bench, "HTTPServer", Server)
    with pytest.raises(RuntimeError, match="HTTP close failed"):
        bench.serve(args)
    assert closed == [True]


def test_arm_failure_retains_server_log_and_partial_observations(tmp_path, monkeypatch):
    from orchestrate import semantic_compare
    monkeypatch.setattr(bench, "clean_commit", lambda *_: "same")
    monkeypatch.setattr(bench, "runtime_bindings", lambda *_: {})
    monkeypatch.setattr(bench, "trusted_inputs", lambda *_: {"cases": []})
    monkeypatch.setattr(bench, "snapshot_identity", lambda *_: {})
    monkeypatch.setattr(bench, "swap_state", lambda: {"swapins": 0, "swapouts": 0})
    monkeypatch.setattr(semantic_compare, "evidence_tokenizer", lambda *_: object())
    @contextlib.contextmanager
    def owned(snapshot, root, expected, port_file, log):
        log.write("preserved server failure context\n")
        port_file.write_text("1")
        yield SimpleNamespace(poll=lambda: None, returncode=7)
    monkeypatch.setattr(bench, "_owned_server", owned)
    def fail(*args, **kwargs): raise RuntimeError("request failed")
    monkeypatch.setattr(bench, "json_request", fail)
    output = tmp_path / "arm00.json"
    with pytest.raises(RuntimeError, match="request failed"):
        bench.run_arm(tmp_path, tmp_path, "same", 0, 0, "base", output=output)
    retained = json.loads(Path(str(output) + ".partial.json").read_text())
    assert retained["status"] == "failed" and retained["server_returncode"] == 7
    assert retained["server_log"] == "preserved server failure context\n"
    assert not output.exists()


@pytest.mark.parametrize("deadline", ["nan", "inf", "-inf", "0"])
def test_invalid_or_expired_deadline_prevents_server_start(tmp_path, monkeypatch, deadline):
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", deadline)
    launches = []
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: launches.append(k))
    with pytest.raises((ValueError, TimeoutError)):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None):
            pytest.fail("server launch was permitted")
    assert launches == []


def test_server_preserves_earliest_absolute_deadline_and_inheritable_descriptors(tmp_path, monkeypatch):
    options = []
    process = SimpleNamespace(pid=12345, poll=lambda: None, wait=lambda **k: 0)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", "1500")
    monkeypatch.setattr(bench.time, "monotonic", lambda: 1000.)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: options.append(k) or process)
    monkeypatch.setattr(bench.os, "killpg", lambda *a: None)
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
    assert options[0]["close_fds"] is False and options[0]["start_new_session"] is True
    assert float(options[0]["env"]["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"]) == 1500.


def test_repeated_termination_during_cleanup_does_not_interrupt_reap(tmp_path, monkeypatch):
    signals, waits = [], []
    original = signal.getsignal(signal.SIGTERM)
    class Process:
        pid = 12345
        def poll(self): return None
        def wait(self, **kwargs):
            waits.append(kwargs)
            if len(waits) == 1:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                raise subprocess.TimeoutExpired("fixture", .2)
            return 0
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(bench.os, "killpg", lambda pid, signum: signals.append(signum))
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
    assert signals == [signal.SIGTERM, signal.SIGTERM, signal.SIGKILL]
    assert waits == [{"timeout": .2}, {}]
    assert signal.getsignal(signal.SIGTERM) is original


def test_first_termination_enters_cleanup_and_restores_handlers(tmp_path, monkeypatch):
    calls = []
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=12345,
        poll=lambda: None, wait=lambda **k: calls.append(("wait", k))))
    monkeypatch.setattr(bench.os, "killpg", lambda pid, signum: calls.append(("signal", signum)))
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with pytest.raises(bench._ServerTermination):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert calls == [("signal", signal.SIGTERM), ("signal", signal.SIGTERM),
        ("wait", {"timeout": .2}), ("signal", signal.SIGKILL), ("wait", {})]
    assert signal.getsignal(signal.SIGTERM) is original


def test_surviving_server_group_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=12345, poll=lambda: None, wait=lambda **k: 0))
    monkeypatch.setattr(bench.os, "killpg", lambda *a: None)
    monkeypatch.setattr(bench, "_group_alive", lambda *_: True)
    with pytest.raises(ValueError, match="did not finish cleanup"):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
