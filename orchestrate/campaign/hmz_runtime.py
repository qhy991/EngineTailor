"""Pinned Humanize SDK runner; optional import keeps the default executor unchanged."""
from __future__ import annotations

from datetime import timedelta
import contextlib
import json
import fcntl
import os
from pathlib import Path
import signal
import time
from typing import Any

from .agent_profile import ENV_KEYS, load_profile

FLOW = Path(__file__).with_name("hmz_flow")
# Owner opt-in for Claude workers: "bypass" runs Claude's bypassPermissions
# (--dangerously-skip-permissions) so tools run without approval prompts.
# Under the default workspace-write (acceptEdits) every Bash call asks, and
# the refusal hook below declines every ask, so a Claude worker cannot run
# even its smoke check. Codex is unaffected: its sandbox runs commands.
CLAUDE_PERMISSION_ENV = "ENGINETAILOR_CLAUDE_WORKER_PERMISSION"


def claude_permission() -> str:
    value = os.environ.get(CLAUDE_PERMISSION_ENV, "").strip() or "workspace-write"
    if value not in {"workspace-write", "bypass"}:
        raise ValueError(f"{CLAUDE_PERMISSION_ENV} must be workspace-write or bypass")
    return value


# What a task worker in a linked worktree writes in the shared repository: commits on its
# own task/* branch (objects, the branch ref and its reflog) and the worktrees/ admin
# directory, which holds its own index and the detached source worktrees a gate builds.
# main, base, config and hooks stay read-only.
GIT_WRITE = ("objects", "refs/heads/task", "logs/refs/heads/task", "worktrees")


def _git_write_paths(workspace: Path) -> tuple[str, ...]:
    import subprocess
    try:
        own, common = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
            capture_output=True, text=True, check=True).stdout.split()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return ()
    if Path(own).resolve() == Path(common).resolve():
        return ()
    return tuple(str((Path(common) / name).resolve(strict=True)) for name in GIT_WRITE
                 if (Path(common) / name).is_dir() and not (Path(common) / name).is_symlink())


def _accelerator_lock() -> str | None:
    import stat
    named = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK")
    if not named:
        return None
    lock = Path(named).expanduser()
    try:
        if stat.S_ISREG(lock.lstat().st_mode):
            return str(lock.resolve(strict=True))
    except OSError:
        pass
    raise ValueError("ENGINETAILOR_ACCELERATOR_LOCK must name an existing regular file")


def worker_fence(fence: Any, *, workspace: Path) -> Any:
    """The fence Humanize drew around the task worktree, plus what a task worker must write
    outside it: its git repository's task-branch state and the shared accelerator lock file.

    Humanize's workspace-write fence covers only the workdir. A linked worktree keeps its
    index, objects and refs in the controller repository, and every timed run opens the
    host's Metal lock under ~/.cache, so without these grants no worker can commit or measure.
    """
    lock = _accelerator_lock()
    if fence is None:
        return None
    granted = (*((lock,) if lock else ()), *_git_write_paths(Path(workspace)))
    return fence.granting(write=granted) if granted else fence


def bounded_agent(spec: str, *, role: str | None = None, workspace: Path | None = None) -> Any:
    """Build a bounded driver for the pinned SDK without starting a session.

    The SDK settles a writable flow role to ``bypass`` before constructing its
    agent. Bind the narrower settings at that construction boundary, including
    for every fresh Ralph session, and decline unexpected approval requests.
    """
    backend = spec.partition("/")[0]
    if backend not in {"codex", "claude"}:
        raise ValueError("Humanize agents must use backend/model:effort")
    from dataclasses import replace
    from hmz.coganchor import backends
    from hmz.coganchor.agents import (ClaudeCodeAgent, ClaudeCodeAgentConfig,
                                    CodexAgent, CodexAgentConfig, Moment, Verdict)
    from hmz.runtime.flowing.harnesses import HarnessDriver
    from hmz.runtime.flowing.specs import parse_agents

    parsed, = parse_agents([f"agent={spec}"])
    profile = load_profile() if role is not None else None
    settings = profile.agent(role) if profile else None
    if settings and (parsed.cli, parsed.model, parsed.effort) != (settings.backend, settings.model, settings.effort):
        raise ValueError("Humanize agent differs from the selected profile role")
    base, config_type = ((CodexAgent, CodexAgentConfig) if backend == "codex"
                         else (ClaudeCodeAgent, ClaudeCodeAgentConfig))

    permission = "workspace-write" if backend == "codex" else claude_permission()
    task_workspace = Path(workspace) if workspace is not None else Path.cwd()
    _accelerator_lock()

    def configure(config):
        values = {"permission": permission, "service_tier": "default",
                  "fence": worker_fence(config.fence, workspace=task_workspace)}
        if backend == "codex":
            values["approvals"] = "never"
        elif permission == "bypass":
            # Never route a bypass session back through the refusal hook.
            values["asks"] = False
        return replace(config, **values)

    class BoundedAgent(base):
        @property
        def backend(self):
            return backend

        def __init__(self, config, *, name=None):
            if not isinstance(config, config_type):
                raise TypeError("bounded agent requires the selected backend config")
            self._role_environment = settings.environment({}) if settings else None
            super().__init__(configure(config), name=name)
            self.hooks.on(Moment.PERMISSION_REQUEST, lambda occasion: Verdict(
                refused=True, because="EngineTailor does not grant approval requests"))

        def stands_in(self):
            # SDK account/model fallbacks construct a plain agent and lose this
            # refusal hook. Fail the turn instead of inheriting that behavior.
            return None

        def environment(self):
            return dict(super().environment()) | (self._role_environment or {})

        def hushed(self):
            return super().hushed() | (ENV_KEYS | {"CODEX_HOME", "CLAUDE_CONFIG_DIR"} if settings else frozenset())

        def reconfigure(self, config):
            super().reconfigure(configure(config))

    config = configure(config_type(model=parsed.model, effort=parsed.effort))
    return HarnessDriver(parsed, BoundedAgent, config, backends.named(backend))


def write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, path)


def run_goal(*, workspace: Path, task: str, agent: str, deadline: float,
             receipt_path: Path, resume_epic: str | None = None, flow: str = "goal") -> dict[str, Any]:
    """Run one goal with an external absolute deadline and an exact resume epic.

    This host holds the package execution lock throughout this call.
    A receipt records execution only; it never claims a candidate passed a gate.
    Signal handlers are process-local: call this in a dedicated child process.
    """
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    owner = (receipt_path.parent / "execution.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = {
        "schema": 1, "flow": flow, "pid": os.getpid(), "workspace": str(workspace.resolve()),
        "deadline": deadline, "resume_epic": resume_epic, "epic": None,
        "status": "starting", "started_at": time.time(),
    }
    write_receipt(receipt_path, receipt)
    try:
        from hmz.sdk import Hmz
        remaining = deadline - time.time()
        if remaining <= 0:
            raise ValueError("EngineTailor absolute deadline has expired")
        if resume_epic is not None and not Path(resume_epic).is_dir():
            raise ValueError("The exact previous Humanize epic is unavailable")
        if flow not in {"goal", "ralph_loop"}:
            raise ValueError("unsupported flow")
        run = Hmz(workspace).run(
            FLOW if flow == "goal" else "ralph_loop", task,
            agents={"worker" if flow == "goal" else "agent": bounded_agent(agent, role="worker", workspace=workspace)},
            budget={"duration": timedelta(seconds=remaining), "graceful": False},
            resume=resume_epic or False,
        )
    except Exception as exc:
        receipt.update(status="failed", ended_at=time.time(), error=type(exc).__name__)
        write_receipt(receipt_path, receipt)
        owner.close()
        raise
    turn_events = []
    def observe(agent, session, event):
        if event.kind in {"text", "thinking", "tool", "tool_use", "result"}:
            turn_events.append(event.kind)
    run.watch(observe)
    stopped = False
    progress_blocked = False
    from orchestrate.round_progress import read_records, summarize
    stop_started = None
    observed_goal = False
    from orchestrate.codex_goal_state import goal_was_created
    profile = load_profile()
    goal_home = (profile.agent('worker').config_dir or Path.home() / '.codex') if profile else os.environ.get('CODEX_HOME', Path.home() / '.codex')
    goal_database = Path(goal_home) / 'goals_1.sqlite'
    created_ms = int(receipt["started_at"] * 1000)

    def stop(signum: int, frame: Any) -> None:
        nonlocal stopped, stop_started
        stopped = True
        stop_started = time.monotonic()
        run.stop()

    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    write_receipt(receipt_path, receipt)
    try:
        run.start()
        while True:
            complete = run.wait(0.2)
            observed_goal = observed_goal or (flow == "goal" and goal_was_created(
                database=goal_database, objective=task.rstrip('\n'), created_after_ms=created_ms))
            observed = observed_goal if flow == 'goal' else bool(turn_events)
            if not observed and time.time() - receipt['started_at'] > 60:
                run.stop()
                raise RuntimeError('flow activity was not observed within 60 seconds')
            receipt['goal_observed'] = observed_goal
            receipt['turn_observed'] = bool(turn_events)
            receipt['turn_event_count'] = len(turn_events)
            receipt.update(epic=str(run.epic) if run.epic else None,
                           status="stopping" if stopped else "running" if observed else "awaiting_activity")
            write_receipt(receipt_path, receipt)
            progress = summarize(read_records(workspace))
            receipt['progress'] = progress
            if progress['status'] == 'blocked' and not stopped:
                progress_blocked = True
                stopped = True
                stop_started = time.monotonic()
                run.stop()
            if complete:
                break
            if time.time() >= deadline and not stopped:
                stopped = True
                stop_started = time.monotonic()
                run.stop()
            if stop_started is not None and time.monotonic() - stop_started > 8:
                receipt.update(status="failed", error="harness did not stop within 8 seconds", ended_at=time.time())
                write_receipt(receipt_path, receipt)
                if os.getpgrp() == os.getpid():
                    os.killpg(os.getpgrp(), signal.SIGKILL)
                raise RuntimeError("harness cleanup timed out")
        if flow == "goal" and not stopped and not observed_goal and run.raised is None:
            raise RuntimeError("flow ended without an observed tracked Goal")
        receipt.update(status="blocked" if progress_blocked else "stopped" if stopped else "failed" if run.raised else "returned",
                       ended_at=time.time(), error=type(run.raised).__name__ if run.raised else None)
        write_receipt(receipt_path, receipt)
        return receipt
    except Exception as exc:
        receipt.update(status="failed", ended_at=time.time(), error=type(exc).__name__)
        write_receipt(receipt_path, receipt)
        raise
    finally:
        run.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        owner.close()


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--agent', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--resume-epic')
    parser.add_argument('--flow', choices=['goal', 'ralph_loop'], default='goal')
    args = parser.parse_args()
    # SDK console text can contain remote error bodies. Receipts contain only
    # execution metadata; never copy those bodies into the host log.
    try:
        with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            result = run_goal(workspace=args.workspace, task=args.task.read_text(),
                              agent=args.agent, deadline=args.deadline,
                              receipt_path=args.receipt, resume_epic=args.resume_epic, flow=args.flow)
    except Exception:
        print('Humanize host failed; inspect its execution receipt')
        return 1
    return 1 if result['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
