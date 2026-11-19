#!/usr/bin/env python3
"""#513 第 112 轮：把派单通道探针接进轮询，但只在证明「没有在跑的活」之后才重启。

这不是另一个健康探针。`orchestrate/dispatch_health.sh` 负责回答「通道现在怎么样」，
本脚本只负责回答一个更窄的问题：**这个观测能不能安全地转成一个重启动作？**

判据只有一句：没有能力证明安全时，就只报警、不重启。具体地：

- `alive` / `in_flight` / `never_dispatched`：不动作；
- `unknown/stale_success`：默认不动作。它既可能是正常空闲，也可能是评估器卡住，
  探针没有锚区分别两者；回放显示按 45 分钟自动重启会在 24 小时内触发 10 次，
  所以默认关闭。显式设 `--idle-restart-minutes N` 才会做**一次性**重启，且仍要求
  没有 worker 会话、没有在途评估、没有待投递输入；
- `broken/no_decision`：唯一默认自动重启的情形；要求超过 `--stall-minutes`、
  连续 `--confirmations` 次观测、没有 worker/队列/评估在跑；
- `broken/timeout` 及其它明确失败：只报警。重启不能修代理或模型配置，
  2026-11-17 的 6 小时事故已经付过这个学费；
- 退出码 3（缺 sqlite3 / 库）只报警，不把「读不到」当成「通道死了」。

`dispatch_health.sh` 的判定逻辑一行不改。它会把「@Open-Cake 在已有 ticket 下的
跟进评论」也算成一次没有决策的派单（`broken/no_decision`）——那是探针的盲区，
不是通道故障。本脚本因此额外读 disposition：已 fanout 到 ticket 的消息是 ticket
在处理的活，不是卡住的评估器。

只读：探针、数据库、`ps`、`lsof` 全部只读；唯一的写操作是状态/日志文件，以及
在满足判据后调用维护脚本 `scripts/dsh-superagent restart`（它执行 graceful stop
→ tmux 重建，等价于 owner 手做的三步，但不使用 `pkill -9`）。

轮询形态：launchd `StartInterval` 每 5 分钟跑一次 `--once`。理由见
`docs/DISPATCH-WATCHDOG.md`：它必须活得比 dsh 进程久，且不能住在会被重启杀掉的
tmux/dsh 会话里；`campaign/loop.sh` 是 campaign 生命周期，不是 multi-sa 服务守护。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HOME = Path.home()

DEFAULT_PROFILE = os.environ.get("ENGINETAILOR_DSH_PROFILE", "multi-sa")
DEFAULT_PROJECT = os.environ.get("ENGINETAILOR_DSH_PROJECT", "engine-tailor")
DEFAULT_DB = os.environ.get(
    "ENGINETAILOR_DSH_DB",
    str(HOME / ".dsh" / "state" / DEFAULT_PROFILE / "projects" / DEFAULT_PROJECT / "orchestrator.sqlite"),
)
DEFAULT_HEALTH = str(HERE / "dispatch_health.sh")
DEFAULT_SESSIONS = str(HOME / ".dsh" / "sessions")
DEFAULT_CONTROL = str(HOME / "src" / "multi-superagent" / ".artifacts" / "control" / "profiles" / DEFAULT_PROFILE)
DEFAULT_SERVICE = str(HOME / "src" / "multi-superagent" / "scripts" / "dsh-superagent")
DEFAULT_STATE = str(HOME / ".dsh" / "state" / DEFAULT_PROFILE / "dispatch-watchdog")
DEFAULT_KILL = str(HOME / ".dsh" / "state" / DEFAULT_PROFILE / "STOP-DISPATCH-WATCHDOG")
DEFAULT_URL = os.environ.get("MULTI_SA_URL", "http://127.0.0.1:3084")
DEFAULT_PS = "/bin/ps"
DEFAULT_LSOF = "/usr/sbin/lsof"
DEFAULT_OSASCRIPT = "/usr/bin/osascript"

STATE_VERSION = 1
PROFILE_RE = re.compile(r"(?:^|\s)--profile(?:\s+|=)([A-Za-z0-9_.-]+)(?:\s|$)")
WORKER_LOCK_RE = re.compile(r"/msa-worker-[^/]+/session\.lock$")
TRIGGER_RE = re.compile(r"^trigger/([0-9a-f]+)$")


# --------------------------------------------------------------------------- #
# 时间与输出
# --------------------------------------------------------------------------- #

def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_iso(value: Optional[str]) -> Optional[datetime]:
    """解析数据库里的 ISO8601；兼容 `Z` 和 3/6 位小数秒（Python 3.9 不吃 Z）。"""
    if not value or not isinstance(value, str) or value == "-":
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # Python 3.9 只接受 3 或 6 位小数秒；数据库有 3 位，命令行可能写 2 位。
    match = re.match(r"^(.*\.)(\d+)(.*)$", text)
    if match:
        text = match.group(1) + (match.group(2) + "000000")[:6] + match.group(3)
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def minutes_since(moment: Optional[datetime], when: datetime) -> Optional[int]:
    if moment is None:
        return None
    return int((when - moment).total_seconds() // 60)


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# 健康探针：只调用，不改它
# --------------------------------------------------------------------------- #

@dataclass
class Health:
    status: str
    reason: str
    exit_code: int
    last_ack_at: Optional[str] = None
    last_dispatch_at: Optional[str] = None
    last_dispatch_thread: Optional[str] = None
    last_dispatch_decision: Optional[str] = None
    last_dispatch_age_min: Optional[int] = None
    age_min: Optional[int] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("alive", "idle", "broken", "unknown")


def probe_health(args: argparse.Namespace) -> Health:
    """跑 `dispatch_health.sh --json`；退出码 3 是环境问题，不是通道结论。"""
    command = [str(args.health_script), "--json", "--db", str(args.db)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=args.health_timeout)
    except (OSError, subprocess.SubprocessError) as error:
        return Health("environment", "probe_unavailable", 3, error=str(error))
    if result.returncode == 3:
        return Health("environment", "probe_exit_3", 3,
                      error=(result.stderr or result.stdout).strip()[:500])
    if result.returncode not in (0, 1, 2):
        return Health("environment", f"probe_exit_{result.returncode}", result.returncode,
                      error=(result.stderr or result.stdout).strip()[:500])
    try:
        value = json.loads(result.stdout)
    except (TypeError, ValueError):
        return Health("environment", "probe_unreadable", 3,
                      error=(result.stdout or result.stderr).strip()[:500])
    dispatch = value.get("last_dispatch") or {}
    status = str(value.get("status") or "")
    reason = str(value.get("reason") or "")
    if status not in ("alive", "idle", "broken", "unknown"):
        return Health("environment", f"probe_status_{status or 'missing'}", 3, raw=value,
                      error="dispatch_health returned an unknown status")
    return Health(
        status=status,
        reason=reason,
        exit_code=result.returncode,
        last_ack_at=value.get("last_ack_at"),
        last_dispatch_at=dispatch.get("at"),
        last_dispatch_thread=dispatch.get("thread"),
        last_dispatch_decision=dispatch.get("decision"),
        last_dispatch_age_min=dispatch.get("age_min"),
        age_min=value.get("age_min"),
        raw=value,
    )


# --------------------------------------------------------------------------- #
# 进程与会话锁：证明「有没有在跑的 worker」
# --------------------------------------------------------------------------- #

def run_command(command: Sequence[str], timeout: float = 10.0) -> Tuple[int, str, str]:
    try:
        result = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr
    except (OSError, subprocess.SubprocessError) as error:
        return 127, "", str(error)


def find_dsh_processes(args: argparse.Namespace) -> List[Tuple[int, str]]:
    """找 `bin.js --profile <profile>` 的 dsh 服务进程；不匹配 python 维护脚本。"""
    code, out, _ = run_command([str(args.ps), "-ww", "-ax", "-o", "pid=,command="])
    if code != 0:
        return []
    found: List[Tuple[int, str]] = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, command = int(parts[0]), parts[1]
        if "bin.js" not in command:
            continue
        match = PROFILE_RE.search(command)
        if not match or match.group(1) != args.profile:
            continue
        words = command.split()
        if "plugin" in words:
            continue
        found.append((pid, command))
    return found


def worker_session_locks(args: argparse.Namespace, pids: Sequence[int]) -> Tuple[List[str], bool]:
    """返回目标进程持有的 `msa-worker-* session.lock`。lsof 不可用 -> 不安全。"""
    if not pids:
        return [], True
    if not Path(args.lsof).exists():
        return [], False
    locks: List[str] = []
    ok = True
    for pid in pids:
        code, out, _ = run_command([str(args.lsof), "-p", str(pid), "-Fn"])
        if code not in (0, 1):
            ok = False
            continue
        for line in out.splitlines():
            if line.startswith("n") and WORKER_LOCK_RE.search(line[1:]):
                locks.append(line[1:])
    return sorted(set(locks)), ok


def process_uptime_minutes(args: argparse.Namespace, pid: int) -> Optional[int]:
    code, out, _ = run_command([str(args.ps), "-p", str(pid), "-o", "etime="])
    if code != 0 or not out.strip():
        return None
    text = out.strip()
    # [[dd-]hh:]mm:ss
    days = 0
    if "-" in text:
        day_text, text = text.split("-", 1)
        days = int(day_text) if day_text.isdigit() else 0
    pieces = text.split(":")
    try:
        numbers = [int(piece) for piece in pieces]
    except ValueError:
        return None
    if len(numbers) == 3:
        hours, minutes, seconds = numbers
    elif len(numbers) == 2:
        hours, minutes, seconds = 0, numbers[0], numbers[1]
    else:
        return None
    return days * 24 * 60 + hours * 60 + minutes + (1 if seconds else 0)


def ancestor_pids(args: argparse.Namespace, limit: int = 30) -> List[int]:
    """从当前进程往上找祖先；用来拒绝「在 dsh 里执行重启，把自己杀掉」。"""
    result: List[int] = []
    pid = os.getpid()
    seen = set()
    for _ in range(limit):
        code, out, _ = run_command([str(args.ps), "-p", str(pid), "-o", "ppid="])
        if code != 0 or not out.strip().isdigit():
            break
        parent = int(out.strip())
        if parent <= 1 or parent in seen:
            break
        seen.add(parent)
        result.append(parent)
        pid = parent
    return result


# --------------------------------------------------------------------------- #
# 本地编排库：只读地看「有没有活」
# --------------------------------------------------------------------------- #

@dataclass
class Busy:
    process_pids: List[int] = field(default_factory=list)
    process_uptime_min: Optional[int] = None
    live_sessions: List[str] = field(default_factory=list)
    active_threads: List[str] = field(default_factory=list)
    thread_conflict: bool = False
    thread_detail: List[str] = field(default_factory=list)
    pending_outbox: List[str] = field(default_factory=list)
    pending_effects: List[str] = field(default_factory=list)
    undelivered: List[str] = field(default_factory=list)
    busy_tickets: List[Dict[str, Any]] = field(default_factory=list)
    settled_tickets: List[Dict[str, Any]] = field(default_factory=list)
    handled_dispatch: bool = False
    handled_detail: str = ""
    dispatch_identity_ok: bool = True
    manually_stopped: bool = False
    operation_busy: bool = False
    db_ok: bool = True
    lsof_ok: bool = True
    inside_target: bool = False
    errors: List[str] = field(default_factory=list)

    def blocking_reasons(self) -> List[str]:
        reasons: List[str] = []
        if not self.db_ok:
            reasons.append("db_unreadable")
        if not self.lsof_ok:
            reasons.append("lsof_unavailable")
        if self.live_sessions:
            reasons.append("live_worker_session")
        if self.thread_conflict:
            reasons.append("active_evaluation_or_thread")
        if self.pending_outbox:
            reasons.append("pending_outbox")
        if self.pending_effects:
            reasons.append("pending_effect")
        if self.undelivered:
            reasons.append("undelivered_input")
        if self.busy_tickets:
            reasons.append("busy_ticket")
        if self.operation_busy:
            reasons.append("service_operation")
        return reasons

    def as_dict(self) -> Dict[str, Any]:
        return {
            "process_pids": self.process_pids,
            "process_uptime_min": self.process_uptime_min,
            "live_sessions": self.live_sessions,
            "active_threads": self.active_threads,
            "thread_conflict": self.thread_conflict,
            "thread_detail": self.thread_detail,
            "pending_outbox": self.pending_outbox,
            "pending_effects": self.pending_effects,
            "undelivered": self.undelivered,
            "busy_tickets": self.busy_tickets,
            "settled_tickets": self.settled_tickets,
            "handled_dispatch": self.handled_dispatch,
            "handled_detail": self.handled_detail,
            "dispatch_identity_ok": self.dispatch_identity_ok,
            "manually_stopped": self.manually_stopped,
            "operation_busy": self.operation_busy,
            "db_ok": self.db_ok,
            "lsof_ok": self.lsof_ok,
            "inside_target": self.inside_target,
            "errors": self.errors,
        }


def read_json(text: str) -> Dict[str, Any]:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def connect_readonly(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)


def last_dispatch(triggers: Iterable[sqlite3.Row]) -> Optional[sqlite3.Row]:
    best: Optional[sqlite3.Row] = None
    best_at = ""
    for row in triggers:
        value = read_json(row["value"])
        if value.get("addressed") != "mention":
            continue
        if value.get("human") not in (1, True, "1", "true"):
            continue
        at = str(row["at"] or "")
        if at >= best_at:
            best, best_at = row, at
    return best


def is_busy_assignment(ticket: Dict[str, Any], assignment: Dict[str, Any],
                       when: datetime, launch_grace_min: int) -> Tuple[bool, str]:
    """一条 assignment 在 `when` 是否还有活。判据与 Executor.interrupted 的 settled 口径一致。"""
    if assignment.get("state") == "pending":
        return True, "launch_pending"
    if assignment.get("state") != "running":
        return False, "settled_ended"
    report = assignment.get("report") if isinstance(assignment.get("report"), dict) else None
    started = parse_iso(assignment.get("startedAt") or assignment.get("createdAt"))
    if not report:
        if started is not None and when - started <= timedelta(minutes=launch_grace_min):
            return True, "launch_or_first_turn"
        return False, "stale_running_without_report"
    report_at = parse_iso(report.get("at"))
    delivered = parse_iso(assignment.get("deliveredAt"))
    state = report.get("state")
    if state == "progress":
        return True, "progress_report"
    if delivered is not None and report_at is not None and delivered >= report_at:
        return True, "input_after_report"
    if state in ("waiting", "ready", "blocked", "failed", "dropped"):
        return False, f"settled_{state}"
    return True, f"report_{state or 'unknown'}"


def ticket_activity(ticket: Dict[str, Any], when: datetime, launch_grace_min: int
                    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    if not isinstance(ticket, dict) or ticket.get("ended"):
        return False, "ended", None
    assignments = ticket.get("assignments") or []
    running = next((item for item in reversed(assignments) if item.get("state") == "running"), None)
    latest = assignments[-1] if assignments else None
    target = running or latest
    if not target:
        return False, "no_assignment", None
    busy, reason = is_busy_assignment(ticket, target, when, launch_grace_min)
    detail = {
        "id": ticket.get("id"),
        "title": str(ticket.get("title") or "")[:80],
        "assignment": target.get("id"),
        "assignment_state": target.get("state"),
        "reason": reason,
        "report": (target.get("report") or {}).get("state"),
        "started_at": target.get("startedAt") or target.get("createdAt"),
    }
    return busy, reason, detail


def operation_lock_held(control_dir: str) -> bool:
    lock_path = Path(control_dir) / "operation.lock"
    if not lock_path.exists():
        return False
    try:
        with lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
        return False
    except (OSError, BlockingIOError):
        return True


def collect_busy(args: argparse.Namespace, health: Health, when: datetime,
                 processes: Optional[List[Tuple[int, str]]] = None) -> Busy:
    busy = Busy()
    processes = processes if processes is not None else find_dsh_processes(args)
    busy.process_pids = [pid for pid, _ in processes]
    if len(processes) == 1:
        busy.process_uptime_min = process_uptime_minutes(args, processes[0][0])
    busy.live_sessions, busy.lsof_ok = worker_session_locks(args, busy.process_pids)
    busy.inside_target = any(pid in ancestor_pids(args) for pid in busy.process_pids)
    busy.manually_stopped = (Path(args.control_dir) / "manually-stopped").exists()
    busy.operation_busy = operation_lock_held(args.control_dir)

    try:
        connection = connect_readonly(str(args.db))
        connection.row_factory = sqlite3.Row
        triggers = connection.execute("select id, value, at from trigger").fetchall()
        dispositions = {row["id"]: read_json(row["value"])
                        for row in connection.execute("select id, value from disposition")}
        active_threads = connection.execute("select key, value from thread where active = 1").fetchall()
        tickets = connection.execute("select id, value from ticket where open = 1").fetchall()
        outbox = connection.execute("select id, value from outbox").fetchall()
        effects = connection.execute("select kind, key from effect").fetchall()
        connection.close()
    except sqlite3.Error as error:
        busy.db_ok = False
        busy.errors.append(f"sqlite: {error}")
        return busy

    dispatch = last_dispatch(triggers)
    dispatch_id = str(dispatch["id"]) if dispatch is not None else ""
    if health.status == "broken" and health.reason == "no_decision" and not dispatch_id:
        busy.dispatch_identity_ok = False

    if dispatch_id:
        disposition = dispositions.get(dispatch_id) or {}
        fanout = disposition.get("fanout") or []
        disposition_at = parse_iso(disposition.get("at"))
        if fanout and (disposition_at is None or disposition_at <= when):
            busy.handled_dispatch = True
            busy.handled_detail = f"trigger {dispatch_id} delivered to {len(fanout)} ticket(s)"
        elif disposition.get("decisionId"):
            # 决策已经写下、只是还没有在 decision 表里读到：不把它当成死通道。
            # 如果 decision 行已经可读，就按那一行的 kind 判，不把 timeout 当 handled。
            known = connection.execute(
                "select 1 from decision where id = ?", (disposition["decisionId"],)).fetchone()
            if known is None:
                busy.handled_dispatch = True
                busy.handled_detail = f"trigger {dispatch_id} already has decisionId"

    for row in active_threads:
        key = str(row["key"])
        value = read_json(row["value"])
        busy.active_threads.append(key)
        evaluating = value.get("evaluating") or {}
        ids = list(evaluating.get("triggerIds") or []) + list(value.get("pending") or [])
        ids = [str(item) for item in ids]
        if key != (health.last_dispatch_thread or ""):
            busy.thread_conflict = True
            busy.thread_detail.append(f"{key}: other active thread ({len(ids)} trigger(s))")
            continue
        if ids and dispatch_id and set(ids) != {dispatch_id}:
            busy.thread_conflict = True
            busy.thread_detail.append(f"{key}: same thread also holds {sorted(set(ids) - {dispatch_id})}")
        elif not ids:
            continue

    for row in outbox:
        value = read_json(row["value"])
        if value.get("status") == "pending":
            busy.pending_outbox.append(str(row["id"]))
    for row in effects:
        busy.pending_effects.append(f"{row['kind']}:{row['key']}")

    for row in tickets:
        value = read_json(row["value"])
        undelivered = value.get("undelivered") or []
        if undelivered and not value.get("ended"):
            busy.undelivered.append(str(row["id"]))
        active, reason, detail = ticket_activity(value, when, args.launch_grace_minutes)
        if detail is None:
            continue
        if active:
            busy.busy_tickets.append(detail)
        else:
            busy.settled_tickets.append(detail)
    return busy


# --------------------------------------------------------------------------- #
# 决策：只把证得了安全的状态转成动作
# --------------------------------------------------------------------------- #

@dataclass
class Decision:
    action: str
    reason: str
    detail: str = ""
    restart: bool = False
    alert: bool = False


def default_state() -> Dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "consecutive_broken": 0,
        "consecutive_idle": 0,
        "restart_count": 0,
        "last_restart_at": None,
        "next_restart_after": None,
        "idle_restart_last_ack": None,
        "last_alert": None,
        "updated_at": None,
    }


def load_state(path: Path) -> Dict[str, Any]:
    state = default_state()
    try:
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict) and loaded.get("version") == STATE_VERSION:
            state.update(loaded)
    except (OSError, ValueError):
        pass
    return state


def save_state(path: Path, state: Dict[str, Any], when: datetime) -> None:
    state["updated_at"] = iso(when)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".state-", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(state, stream, indent=1, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def backoff_seconds(count: int, args: argparse.Namespace) -> int:
    exponent = max(0, count - 1)
    return min(args.backoff_base * (2 ** exponent), args.backoff_max)


def kill_switch_active(args: argparse.Namespace) -> bool:
    if args.no_kill_switch:
        return False
    if os.environ.get("DSH_DISPATCH_WATCHDOG", "").strip().lower() in ("off", "0", "false", "disabled"):
        return True
    return Path(args.kill_switch).exists()


def _plan(health: Health, busy: Busy, state: Dict[str, Any], args: argparse.Namespace,
          when: datetime) -> Decision:
    """纯决策：返回动作，并原地更新连续计数/退避状态。执行重启在 tick 里。"""
    if kill_switch_active(args):
        return Decision("disabled", "kill_switch")
    if busy.manually_stopped:
        return Decision("disabled", "manually_stopped")
    if busy.inside_target and not args.dry_run:
        return Decision("alert", "inside_target",
                        "refusing to restart the dsh process from inside its own process tree")
    if len(busy.process_pids) == 0:
        return Decision("alert", "process_absent",
                        "dsh process not found; the existing multi-sa-guard owns start-on-death")
    if len(busy.process_pids) > 1:
        return Decision("alert", "process_multiple",
                        f"refusing to choose among {len(busy.process_pids)} dsh processes")
    if not busy.db_ok:
        return Decision("alert", "db_unreadable", "; ".join(busy.errors)[:300])
    if health.status == "environment" or health.exit_code == 3:
        return Decision("alert", "environment", health.error or health.reason)

    # 刚重启的进程还在 warmup：先给它时间，别把「还没开始」当成「又死了」。
    if busy.process_uptime_min is not None and busy.process_uptime_min < args.warmup_minutes:
        state["consecutive_broken"] = 0
        state["consecutive_idle"] = 0
        return Decision("watch", "warmup", f"process uptime {busy.process_uptime_min} min")

    if health.status == "alive":
        state["consecutive_broken"] = 0
        state["consecutive_idle"] = 0
        state["restart_count"] = 0
        state["next_restart_after"] = None
        return Decision("none", "alive")

    # #584：idle = poller 游标在前进、只是没有新决策。它是健康状态，不是故障，
    # 也不该触发任何重启；旧的 unknown/stale_success opt-in 路径只留给老日志。
    if health.status == "idle":
        state["consecutive_broken"] = 0
        state["consecutive_idle"] = 0
        state["restart_count"] = 0
        state["next_restart_after"] = None
        return Decision("none", "idle")

    if health.status == "unknown":
        state["consecutive_broken"] = 0
        if health.reason != "stale_success":
            state["consecutive_idle"] = 0
            return Decision("none", f"unknown_{health.reason}")
        if args.idle_restart_minutes <= 0:
            state["consecutive_idle"] = 0
            return Decision("none", "stale_success_no_idle_restart")
        if health.last_ack_at and state.get("idle_restart_last_ack") == health.last_ack_at:
            state["consecutive_idle"] = 0
            return Decision("none", "stale_already_refreshed")
        blocking = busy.blocking_reasons()
        if blocking:
            state["consecutive_idle"] = 0
            return Decision("suppressed", "stale_" + ",".join(blocking),
                            "not restarting while work may be in progress")
        if health.age_min is None or health.age_min < args.idle_restart_minutes:
            state["consecutive_idle"] = 0
            return Decision("watch", "stale_too_young",
                            f"last accept {health.age_min} min < {args.idle_restart_minutes}")
        state["consecutive_idle"] = state.get("consecutive_idle", 0) + 1
        if state["consecutive_idle"] < args.idle_confirmations:
            return Decision("watch", "stale_confirming",
                            f"idle confirmation {state['consecutive_idle']}/{args.idle_confirmations}")
        next_after = parse_iso(state.get("next_restart_after"))
        if next_after is not None and when < next_after:
            return Decision("backoff", "idle_backoff", f"next restart after {iso(next_after)}")
        return Decision("restart", "idle_stale",
                        f"no work for {health.age_min} min after last accept", restart=True)

    # broken
    state["consecutive_idle"] = 0
    # #584：探针的 broken 判据从「决策年龄」换成了「游标冻结」，但它仍是
    # 「重启可能修好」的那一种；其它 broken（timeout 等）重启救不了，只报警。
    if health.reason not in ("no_decision", "cursor_frozen"):
        state["consecutive_broken"] = 0
        return Decision("alert", f"broken_{health.reason}",
                        "a restart does not fix a provider/proxy/model failure")
    if busy.handled_dispatch:
        state["consecutive_broken"] = 0
        return Decision("handled", "delivered_to_ticket", busy.handled_detail)
    if not busy.dispatch_identity_ok:
        state["consecutive_broken"] = 0
        return Decision("suppressed", "dispatch_identity_unknown")
    blocking = busy.blocking_reasons()
    if blocking:
        state["consecutive_broken"] = 0
        return Decision("suppressed", "broken_" + ",".join(blocking),
                        "not restarting while a worker/evaluation/queue may be in progress")
    age = health.last_dispatch_age_min
    if age is None or age < args.stall_minutes:
        state["consecutive_broken"] = 0
        return Decision("watch", "no_decision_too_young",
                        f"dispatch age {age} min < {args.stall_minutes}")
    state["consecutive_broken"] = state.get("consecutive_broken", 0) + 1
    if state["consecutive_broken"] < args.confirmations:
        return Decision("watch", "no_decision_confirming",
                        f"confirmation {state['consecutive_broken']}/{args.confirmations}")
    next_after = parse_iso(state.get("next_restart_after"))
    if next_after is not None and when < next_after:
        return Decision("backoff", "no_decision_backoff", f"next restart after {iso(next_after)}")
    return Decision("restart", "no_decision",
                    f"no decision for {age} min on {health.last_dispatch_thread}", restart=True)


def plan(health: Health, busy: Busy, state: Dict[str, Any], args: argparse.Namespace,
         when: datetime) -> Decision:
    """`_plan` 的唯一补充：把 alert 动作标成 alert=True，供 tick 发通知。"""
    decision = _plan(health, busy, state, args, when)
    if decision.action == "alert":
        decision.alert = True
    return decision


# --------------------------------------------------------------------------- #
# 日志、报警、重启
# --------------------------------------------------------------------------- #

def rotate_log(path: Path, max_bytes: int) -> None:
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            os.replace(path, path.with_suffix(path.suffix + ".1"))
    except OSError:
        pass


def emit(args: argparse.Namespace, event: Dict[str, Any], human: str) -> None:
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rotate_log(log_path, args.log_max_bytes)
    with log_path.open("a") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    if args.json:
        print(json.dumps(event, ensure_ascii=False, sort_keys=True))
    else:
        print(human)


def notify(args: argparse.Namespace, state: Dict[str, Any], key: str, message: str,
           when: datetime) -> None:
    """报警：日志是权威记录；--notify 时再发一条桌面通知，同一 key 一小时内不重复。"""
    last = state.get("last_alert") or {}
    last_at = parse_iso(last.get("at")) if isinstance(last, dict) else None
    if isinstance(last, dict) and last.get("key") == key and last_at is not None \
            and (when - last_at) < timedelta(minutes=args.alert_repeat_minutes):
        return
    state["last_alert"] = {"key": key, "at": iso(when), "message": message[:300]}
    if args.notify and Path(args.osascript).exists():
        script = 'display notification {} with title "Dispatch watchdog"'
        command = [str(args.osascript), "-e", script.format(json.dumps(message[:180]))]
        run_command(command, timeout=5)


def restart_command(args: argparse.Namespace) -> List[str]:
    command = [
        str(args.service_script), "restart",
        "--profile", args.profile,
        "--url", args.url,
        "--respect-stop",
        "--stop-timeout", str(args.stop_timeout),
    ]
    if not os.access(str(args.service_script), os.X_OK):
        command.insert(0, sys.executable)
    return command


def perform_restart(args: argparse.Namespace) -> Dict[str, Any]:
    command = restart_command(args)
    code, out, err = run_command(command, timeout=args.restart_timeout)
    return {
        "command": command,
        "exit_code": code,
        "stdout": out.strip()[-2000:],
        "stderr": err.strip()[-2000:],
    }


def record_restart(state: Dict[str, Any], decision: Decision, health: Health,
                   args: argparse.Namespace, when: datetime, ok: bool) -> None:
    state["restart_count"] = int(state.get("restart_count") or 0) + 1
    state["last_restart_at"] = iso(when)
    state["next_restart_after"] = iso(when + timedelta(seconds=backoff_seconds(state["restart_count"], args)))
    state["consecutive_broken"] = 0
    state["consecutive_idle"] = 0
    if ok and decision.reason == "idle_stale" and health.last_ack_at:
        state["idle_restart_last_ack"] = health.last_ack_at


# --------------------------------------------------------------------------- #
# 一次 tick
# --------------------------------------------------------------------------- #

def tick(args: argparse.Namespace) -> int:
    when = parse_iso(args.now) or now_utc()
    state_path = Path(args.state_file)
    lock_path = Path(args.lock_file)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            emit(args, {"at": iso(when), "action": "busy", "reason": "another_tick"},
                 f"{iso(when)} busy: another dispatch-watchdog tick holds the lock")
            return 0
        state = load_state(state_path)
        health = probe_health(args)
        processes = find_dsh_processes(args)
        busy = collect_busy(args, health, when, processes)
        decision = plan(health, busy, state, args, when)

        restart_info: Optional[Dict[str, Any]] = None
        if decision.restart and not args.dry_run:
            restart_info = perform_restart(args)
            ok = restart_info["exit_code"] == 0
            record_restart(state, decision, health, args, when, ok)
            if not ok:
                notify(args, state, "restart_failed",
                       f"dispatch restart failed (exit {restart_info['exit_code']})", when)
        elif decision.alert:
            notify(args, state, decision.reason, decision.detail or decision.reason, when)

        save_state(state_path, state, when)
        event = {
            "at": iso(when),
            "action": decision.action,
            "reason": decision.reason,
            "detail": decision.detail,
            "dry_run": bool(args.dry_run),
            "health": health.raw or {
                "status": health.status, "reason": health.reason,
                "exit_code": health.exit_code, "error": health.error,
            },
            "busy": busy.as_dict(),
            "blocking": busy.blocking_reasons(),
            "state": state,
            "restart": restart_info,
        }
        human = (f"{iso(when)} action={decision.action} reason={decision.reason} "
                 f"status={health.status}/{health.reason} "
                 f"pids={busy.process_pids} workers={len(busy.live_sessions)} "
                 f"busy={','.join(busy.blocking_reasons()) or '-'}"
                 + (" (dry-run)" if args.dry_run and decision.restart else ""))
        emit(args, event, human)
        return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="run one tick (default)")
    parser.add_argument("--loop", action="store_true", help="run ticks every --interval seconds")
    parser.add_argument("--interval", type=int, default=300, help="seconds between ticks in --loop")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="log the decision but never restart (default if neither mode is given)")
    parser.add_argument("--execute", action="store_true", help="allow the restart action")
    parser.add_argument("--json", action="store_true", help="print each tick as one JSON object")
    parser.add_argument("--now", default=None, help="evaluate as of this ISO timestamp (replay/testing)")

    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--health-script", default=DEFAULT_HEALTH)
    parser.add_argument("--service-script", default=DEFAULT_SERVICE)
    parser.add_argument("--sessions-dir", default=DEFAULT_SESSIONS)
    parser.add_argument("--control-dir", default=DEFAULT_CONTROL)
    parser.add_argument("--state-dir", default=DEFAULT_STATE)
    parser.add_argument("--state-file", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--lock-file", default=None)
    parser.add_argument("--kill-switch", default=DEFAULT_KILL)
    parser.add_argument("--no-kill-switch", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ps", default=DEFAULT_PS)
    parser.add_argument("--lsof", default=DEFAULT_LSOF)
    parser.add_argument("--osascript", default=DEFAULT_OSASCRIPT)
    parser.add_argument("--notify", action="store_true", help="desktop notification for alerts")

    parser.add_argument("--stall-minutes", type=int, default=20,
                        help="a broken/no_decision dispatch must be at least this old")
    parser.add_argument("--confirmations", type=int, default=2,
                        help="consecutive broken/no_decision observations before a restart")
    parser.add_argument("--idle-restart-minutes", type=int, default=0,
                        help="opt-in: restart a stale_success channel once after this many minutes with no work; 0 (default) disables")
    parser.add_argument("--idle-confirmations", type=int, default=2)
    parser.add_argument("--warmup-minutes", type=int, default=10)
    parser.add_argument("--launch-grace-minutes", type=int, default=30)
    parser.add_argument("--backoff-base", type=int, default=900, help="first restart cooldown, seconds")
    parser.add_argument("--backoff-max", type=int, default=21600, help="maximum restart cooldown, seconds")
    parser.add_argument("--alert-repeat-minutes", type=int, default=60)
    parser.add_argument("--health-timeout", type=float, default=30)
    parser.add_argument("--restart-timeout", type=float, default=600)
    parser.add_argument("--stop-timeout", type=float, default=120,
                        help="graceful stop timeout passed to the service script")
    parser.add_argument("--log-max-bytes", type=int, default=5_000_000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and args.dry_run:
        parser.error("choose either --execute or --dry-run")
    if not args.execute:
        args.dry_run = True
    state_dir = Path(args.state_dir)
    args.state_file = args.state_file or str(state_dir / "state.json")
    args.log_file = args.log_file or str(state_dir / "watchdog.jsonl")
    args.lock_file = args.lock_file or str(state_dir / "watchdog.lock")
    if args.idle_restart_minutes < 0:
        parser.error("--idle-restart-minutes must be >= 0")
    if args.confirmations < 1 or args.idle_confirmations < 1:
        parser.error("--confirmations and --idle-confirmations must be >= 1")
    if args.backoff_base < 0 or args.backoff_max < args.backoff_base:
        parser.error("--backoff-base must be >= 0 and --backoff-max >= --backoff-base")
    if args.loop:
        while True:
            tick(args)
            time.sleep(max(1, args.interval))
    return tick(args)


if __name__ == "__main__":
    raise SystemExit(main())
