"""Bounded native Humanize flame_chase with profile-selected agent roles."""
from __future__ import annotations

from datetime import timedelta
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import Any

from orchestrate.campaign.hmz_runtime import bounded_agent, write_receipt
from orchestrate.campaign.agent_profile import load_profile

AGENTS = {
    "first_chaser": "claude/deepseek-v4.1-flash:xhigh",
    "second_chaser": "claude/claude-opus-5-5:xhigh",
}
ACTIVITY_SECONDS = 600
CLEANUP_SECONDS = 8
EMPTY_SESSIONS = 2


def selected_agents() -> dict[str, str]:
    profile = load_profile()
    return ({role: profile.agent(role).spec() for role in AGENTS} if profile else dict(AGENTS))


class _Manifest:
    def __init__(self, path: Path | None):
        self.files: dict[Path, str] = {}
        if path is None:
            return
        path = path.resolve()
        raw = path.read_bytes()
        entries = json.loads(raw)
        if not isinstance(entries, dict) or not entries:
            raise ValueError("manifest must map absolute file paths to SHA256 digests")
        for name, digest in entries.items():
            if (not isinstance(name, str) or not Path(name).is_absolute()
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("manifest must map absolute file paths to SHA256 digests")
            self.files[Path(name)] = digest
        self.files[path] = hashlib.sha256(raw).hexdigest()
        self.check()

    def check(self) -> None:
        for path, expected in self.files.items():
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ValueError(f"protected input unavailable: {path}") from exc
            if actual != expected:
                raise ValueError(f"protected input changed: {path}")


class _Descendants:
    """Retain process identities so reparented children can still be stopped."""
    def __init__(self):
        import psutil
        self.psutil = psutil
        self.root = psutil.Process()
        self.baseline = set(self.root.children(recursive=True))
        self.children: set[Any] = set()

    def capture(self) -> None:
        for parent in (self.root, *tuple(self.children)):
            try:
                self.children.update(set(parent.children(recursive=True)) - self.baseline)
            except self.psutil.NoSuchProcess:
                pass
        self.children = {child for child in self.children if child.is_running()}

    def close(self) -> list[int]:
        self.capture()
        for child in self.children:
            try:
                child.terminate()
            except self.psutil.NoSuchProcess:
                pass
        _, alive = self.psutil.wait_procs(self.children, timeout=2)
        for child in alive:
            try:
                child.kill()
            except self.psutil.NoSuchProcess:
                pass
        _, alive = self.psutil.wait_procs(alive, timeout=2)
        return [child.pid for child in alive]


def _task(task: str, stop_file: Path, turn_timeout: float) -> str:
    return task.rstrip() + (
        "\n\nNative flame_chase turn contract:\n"
        "Perform exactly one bounded action or one hypothesis from the campaign task, "
        "record its evidence and the next handoff, then end your response so the other "
        "chaser receives its fresh session. Do not run an inner campaign loop or start "
        "a background agent. Run every registered benchmark, gate or semantic collection in the "
        "foreground and end the turn only after it exits; a process left running in the background is "
        "stopped when the turn ends and its result is lost. "
        "Read the current campaign state at the start of every turn. "
        f"This turn has at most {turn_timeout:g} seconds. "
        "If the campaign is terminal, record RESULT.md and HANDOFF.md in the workspace "
        "and return. Only the trusted service or root may create the caller-owned "
        f"closure marker at {stop_file}; do not create or modify it. "
        "An early frontier-closure proposal belongs in the handoff for root review. "
        "Never restart a closed campaign or extend its absolute deadline.\n"
    )


def _validate_resume(path: str, workspace: Path, task: str, agents: dict[str, str] | None = None) -> None:
    from hmz.runtime.epic import read
    epic = Path(path)
    previous = read(epic) if epic.is_dir() else None
    if previous is None:
        raise ValueError("the exact previous Humanize epic is unavailable")
    expected = set()
    for role, spec in (agents or selected_agents()).items():
        backend, _, model_effort = spec.partition("/")
        model, separator, effort = model_effort.partition(":")
        expected.add((role, backend, model, effort if separator else ""))
    actual = {(a.agent, a.backend, a.model, a.effort) for a in previous.agents}
    if (previous.flow != "flame_chase" or Path(previous.workspace).resolve() != workspace
            or previous.task != task or actual != expected or not previous.resumable
            or any(getattr(agent, "provider", "") for agent in previous.agents)):
        raise ValueError("resume epic does not match the pinned flame_chase task and agents")


def run_flame(*, workspace: Path, task: str, deadline: float, receipt_path: Path,
              resume_epic: str | None = None, stop_file: Path | None = None,
              manifest_path: Path | None = None, turn_timeout: float = 7200) -> dict[str, Any]:
    """Run in a dedicated process; retain the lock until agent descendants are gone.

    The caller owns the absolute deadline and closure marker. A receipt records
    observed execution and cleanup, never target qualification or gate success.
    """
    workspace = workspace.resolve()
    receipt_path = receipt_path.resolve()
    stop_file = (stop_file or receipt_path.parent / "campaign.closed").resolve()
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    agents = selected_agents()
    receipt: dict[str, Any] = {
        "schema": 1, "flow": "flame_chase", "pid": os.getpid(),
        "workspace": str(workspace), "deadline": deadline, "resume_epic": resume_epic,
        "epic": None, "epic_status": None, "status": "starting", "started_at": time.time(),
        "stop_file": str(stop_file), "turn_timeout": turn_timeout,
        "roles": {role: {"spec": spec, "session_count": 0, "event_count": 0,
                          "tool_count": 0, "result_count": 0, "failed_count": 0,
                          "observed": False, "consecutive_empty_sessions": 0} for role, spec in agents.items()},
    }
    with (receipt_path.parent / "execution.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_receipt(receipt_path, receipt)
        run = descendants = None
        handlers = {}
        observer_lock = threading.Lock()
        active: dict[str, Any] = {}
        stop_reason = None
        failure = None

        def request_stop(reason: str) -> None:
            nonlocal stop_reason
            if stop_reason is None:
                stop_reason = reason
                if run is not None:
                    run.stop()

        def opened(role, agent, session, where):
            nonlocal failure
            with observer_lock:
                if role not in agents:
                    failure = RuntimeError(f"unexpected flame_chase role: {role}")
                    return
                active.clear()
                active.update(role=role, session=session, started=time.monotonic(),
                              events=0, tools=0, ended=False)
                receipt["roles"][role]["session_count"] += 1
                receipt["active_role"] = role
            if stop_file.exists():
                request_stop("campaign_closed")

        def observe(agent, session, event):
            nonlocal failure
            with observer_lock:
                if active.get("session") is not session:
                    return
                role = receipt["roles"][active["role"]]
                role["event_count"] += 1
                if event.kind in {"text", "reasoning", "thinking", "tool", "result", "failed"}:
                    role["observed"] = True
                    active["events"] += 1
                if event.kind == "tool":
                    role["tool_count"] += 1
                    active["tools"] += 1
                if event.kind in {"result", "failed"} and not active["ended"]:
                    role[event.kind + "_count"] += 1
                    active["ended"] = True
                    role["consecutive_empty_sessions"] = role["consecutive_empty_sessions"] + 1 if not active["tools"] else 0
                    if role["consecutive_empty_sessions"] >= EMPTY_SESSIONS:
                        receipt["stop_reason"] = "role_unhealthy:" + active["role"]
                        failure = RuntimeError(receipt["stop_reason"])

        try:
            if not workspace.is_dir() or not task.strip():
                raise ValueError("workspace must exist and task must be nonempty")
            if not math.isfinite(deadline) or deadline <= time.time():
                raise ValueError("EngineTailor absolute deadline has expired or is invalid")
            if not math.isfinite(turn_timeout) or turn_timeout <= 0:
                raise ValueError("turn timeout must be finite and positive")
            manifest = _Manifest(manifest_path)
            receipt["manifest"] = str(manifest_path.resolve()) if manifest_path else None
            if stop_file.exists():
                receipt.update(status="stopped", stop_reason="campaign_closed")
            else:
                from hmz.sdk import Hmz
                prompt = _task(task, stop_file, turn_timeout)
                if resume_epic is not None:
                    _validate_resume(resume_epic, workspace, prompt, agents)
                descendants = _Descendants()
                run = Hmz(workspace).run(
                    "flame_chase", prompt,
                    agents={role: bounded_agent(spec, role=role, workspace=workspace) for role, spec in agents.items()},
                    budget={"duration": timedelta(seconds=deadline - time.time()), "graceful": False},
                    resume=resume_epic or False,
                )
                run.opened(opened)
                run.watch(observe)
                handlers = {sig: signal.signal(sig, lambda number, frame: request_stop(f"signal:{number}"))
                            for sig in (signal.SIGTERM, signal.SIGINT)}
                run.start()
                started = checked = time.monotonic()
                while True:
                    complete = run.wait(0.2)
                    descendants.capture()
                    now = time.monotonic()
                    if now - checked >= 1:
                        manifest.check()
                        checked = now
                    with observer_lock:
                        receipt["epic"] = str(run.epic) if run.epic else None
                        if failure is not None:
                            raise failure
                        age = now - active.get("started", started)
                        if not active.get("events") and age > ACTIVITY_SECONDS:
                            raise RuntimeError(f"flow activity was not observed within {ACTIVITY_SECONDS} seconds")
                        if active and not active["ended"] and age >= turn_timeout:
                            raise RuntimeError("native flame_chase turn exceeded its wall-time bound")
                        receipt["status"] = "running" if any(
                            role["observed"] for role in receipt["roles"].values()) else "awaiting_activity"
                        write_receipt(receipt_path, receipt)
                    if stop_file.exists():
                        request_stop("campaign_closed")
                    elif time.time() >= deadline:
                        request_stop("deadline")
                    if stop_reason is not None or complete:
                        break
                manifest.check()
                if stop_reason is None:
                    if run.raised is not None:
                        raise run.raised
                    raise RuntimeError("native flame_chase returned before closure or deadline")
                receipt.update(status="stopped", stop_reason=stop_reason)
        except BaseException as exc:
            failure = exc
            receipt.update(status="failed", error=type(exc).__name__)
        finally:
            try:
                if run is not None:
                    descendants.capture()
                    run.stop()
                    closer = threading.Thread(target=run.close, daemon=True)
                    closer.start()
                    until = time.monotonic() + CLEANUP_SECONDS
                    while not run.wait(0.2) and time.monotonic() < until:
                        descendants.capture()
                    closer.join(max(0, until - time.monotonic()))
                    receipt["cleanup_survivors"] = descendants.close()
                    if closer.is_alive() or not run.wait(0) or receipt["cleanup_survivors"]:
                        raise RuntimeError("Humanize or its descendants did not stop within the cleanup bound")
                    receipt["epic"] = str(run.epic) if run.epic else None
                    if run.epic:
                        from hmz.runtime.epic import read
                        epic = read(Path(run.epic))
                        receipt["epic_status"] = epic.how if epic else None
            except BaseException as exc:
                failure = failure or exc
                receipt.update(status="failed", cleanup_error=type(exc).__name__)
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
                receipt["ended_at"] = time.time()
                write_receipt(receipt_path, receipt)
        if failure is not None:
            raise failure
    return receipt


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--resume-epic")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--turn-timeout", type=float, default=7200)
    args = parser.parse_args()
    try:
        with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            run_flame(workspace=args.workspace, task=args.task.read_text(), deadline=args.deadline,
                      receipt_path=args.receipt, resume_epic=args.resume_epic, stop_file=args.stop_file,
                      manifest_path=args.manifest, turn_timeout=args.turn_timeout)
    except Exception:
        print('Humanize host failed; inspect its execution receipt')
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
