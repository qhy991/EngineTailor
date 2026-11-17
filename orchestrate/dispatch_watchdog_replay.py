#!/usr/bin/env python3
"""#513 第 112 轮：把历史编排库回放成一周的 `dispatch_health.sh` 观测，并验证看门狗不误报。

这不是新判据。它从 `orchestrator.sqlite` 的 trigger/decision/ticket/disposition 重建
每个 5 分钟时刻上探针会给出的 `{status, reason, ...}`，再用
`orchestrate/dispatch_watchdog.py` 的同一个 `plan()` 计算动作。

因此报告能回答两个问题：

1. 今天那三次事故（0 决策 / 52 分钟停摆 / 代理超时）在探针里长什么样？
2. 看门狗若一直在线，会在哪些时刻重启？那些时刻是否正在跑 worker / 在途评估？

回放只读；不重启任何东西。状态机是模拟的，输出写到 `--out` / `--probes-out`。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dispatch_watchdog as watchdog  # noqa: E402

DEFAULT_DB = watchdog.DEFAULT_DB
DEFAULT_SESSIONS = watchdog.DEFAULT_SESSIONS


@dataclass
class Snapshot:
    triggers: List[Dict[str, Any]] = field(default_factory=list)
    decisions: List[Dict[str, Any]] = field(default_factory=list)
    dispositions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    tickets: List[Dict[str, Any]] = field(default_factory=list)
    outbox: List[Dict[str, Any]] = field(default_factory=list)
    effects: List[Dict[str, Any]] = field(default_factory=list)


def iso(moment: datetime) -> str:
    return watchdog.iso(moment)


def load_snapshot(path: str) -> Snapshot:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    snapshot = Snapshot()
    for row in connection.execute("select id, value, at from trigger order by at"):
        value = watchdog.read_json(row["value"])
        snapshot.triggers.append({"id": row["id"], "at": row["at"], "value": value,
                                  "moment": watchdog.parse_iso(row["at"])})
    for row in connection.execute("select id, value, thread from decision order by rowid"):
        value = watchdog.read_json(row["value"])
        snapshot.decisions.append({
            "id": row["id"], "thread": row["thread"], "value": value,
            "at": value.get("at"), "moment": watchdog.parse_iso(value.get("at")),
            "kind": value.get("kind"), "reason": ((value.get("reason") or [{}])[0] or {}).get("code", "-"),
            "trigger_ids": [str(item) for item in (value.get("triggerIds") or [])],
        })
    for row in connection.execute("select id, value from disposition"):
        snapshot.dispositions[str(row["id"])] = watchdog.read_json(row["value"])
    for row in connection.execute("select id, value from ticket order by rowid"):
        snapshot.tickets.append({"id": row["id"], "value": watchdog.read_json(row["value"])})
    for row in connection.execute("select id, value from outbox"):
        snapshot.outbox.append({"id": row["id"], "value": watchdog.read_json(row["value"])})
    for row in connection.execute("select kind, key, value from effect"):
        snapshot.effects.append({"kind": row["kind"], "key": row["key"],
                                 "value": watchdog.read_json(row["value"])})
    connection.close()
    snapshot.triggers.sort(key=lambda item: item["moment"] or datetime.min.replace(tzinfo=timezone.utc))
    snapshot.decisions.sort(key=lambda item: item["moment"] or datetime.min.replace(tzinfo=timezone.utc))
    return snapshot


def latest_dispatch(snapshot: Snapshot, when: datetime) -> Optional[Dict[str, Any]]:
    best = None
    for trigger in snapshot.triggers:
        if trigger["moment"] is None or trigger["moment"] > when:
            continue
        value = trigger["value"]
        if value.get("addressed") != "mention":
            continue
        if value.get("human") not in (1, True, "1", "true"):
            continue
        best = trigger
    return best


def decision_for(snapshot: Snapshot, dispatch_id: str, when: datetime) -> Optional[Dict[str, Any]]:
    best = None
    for decision in snapshot.decisions:
        if decision["moment"] is None or decision["moment"] > when:
            continue
        if dispatch_id in decision["trigger_ids"] or dispatch_id in json.dumps(decision["value"]):
            best = decision
    return best


def health_at(snapshot: Snapshot, when: datetime, grace: int = 15, stale: int = 30
              ) -> Tuple[watchdog.Health, Dict[str, Any]]:
    """与 orchestrate/dispatch_health.sh 的分支逐条相同，只是「现在」由 `when` 给出。"""
    ack = None
    for decision in snapshot.decisions:
        if decision["moment"] is None or decision["moment"] > when:
            continue
        if decision["kind"] == "accept":
            ack = decision
    dispatch = latest_dispatch(snapshot, when)
    age = watchdog.minutes_since(ack["moment"], when) if ack else None
    dispatch_age = watchdog.minutes_since(dispatch["moment"], when) if dispatch else None
    verdict = decision_for(snapshot, dispatch["id"], when) if dispatch else None

    status, reason, alive = "unknown", "never_dispatched", None
    if dispatch is not None:
        if verdict is not None and verdict["kind"] == "accept":
            if age is not None and age >= stale:
                status, reason, alive = "unknown", "stale_success", None
            else:
                status, reason, alive = "alive", "routed", True
        elif verdict is not None and verdict["kind"] == "unavailable":
            status, reason, alive = "broken", str(verdict["reason"]), False
        elif verdict is None:
            if dispatch_age is not None and dispatch_age >= grace:
                status, reason, alive = "broken", "no_decision", False
            else:
                status, reason, alive = "unknown", "in_flight", None
        else:
            label = f"last_dispatch_{verdict['kind']}_{verdict['reason']}"
            if age is not None and age >= stale:
                status, reason, alive = "unknown", label, None
            else:
                status, reason, alive = "alive", label, True

    probe = {
        "last_ack_at": ack["at"] if ack else None,
        "age_min": age,
        "alive": alive,
        "status": status,
        "reason": reason,
        "last_dispatch": {
            "at": dispatch["at"] if dispatch else None,
            "thread": (dispatch["value"].get("channel") or {}).get("thread") if dispatch else None,
            "decision": f"{verdict['kind']}/{verdict['reason']}" if verdict else None,
            "age_min": dispatch_age,
        },
        "stale_minutes": stale,
        "grace_minutes": grace,
    }
    health = watchdog.Health(
        status=status, reason=reason, exit_code={"alive": 0, "broken": 1}.get(status, 2),
        last_ack_at=probe["last_ack_at"], last_dispatch_at=probe["last_dispatch"]["at"],
        last_dispatch_thread=probe["last_dispatch"]["thread"],
        last_dispatch_decision=probe["last_dispatch"]["decision"],
        last_dispatch_age_min=dispatch_age, age_min=age, raw=probe,
    )
    return health, probe


def interval(start: Optional[datetime], end: Optional[datetime], **extra: Any) -> Optional[Dict[str, Any]]:
    if start is None or end is None or end <= start:
        return None
    return {"start": start, "end": end, **extra}


def ticket_intervals(snapshot: Snapshot, now: datetime, launch_grace: int) -> List[Dict[str, Any]]:
    """从 ticket 的 assignments/report/deliveredAt 重建「有活」的区间。

    口径与 `Executor.interrupted` 一致：waiting/ready/blocked/failed 且报告后没有新输入
    = settled，不再算活；progress 或报告后又有输入 = 还在跑。
    """
    result: List[Dict[str, Any]] = []
    for row in snapshot.tickets:
        ticket = row["value"]
        created = watchdog.parse_iso(ticket.get("createdAt"))
        ended = watchdog.parse_iso((ticket.get("ended") or {}).get("at")) or now
        for assignment in ticket.get("assignments") or []:
            start = watchdog.parse_iso(assignment.get("startedAt") or assignment.get("createdAt")) or created
            if start is None:
                continue
            end = watchdog.parse_iso(assignment.get("endedAt")) or ended
            state = assignment.get("state")
            report = assignment.get("report") if isinstance(assignment.get("report"), dict) else None
            report_at = watchdog.parse_iso(report.get("at")) if report else None
            delivered = watchdog.parse_iso(assignment.get("deliveredAt"))
            extra = {"ticket": ticket.get("id"), "title": str(ticket.get("title") or "")[:80],
                     "assignment": assignment.get("id"), "state": state}
            if state == "pending":
                item = interval(start, end, kind="pending_launch", **extra)
                if item:
                    result.append(item)
                continue
            if state != "running":
                continue
            if report is None:
                item = interval(start, min(start + timedelta(minutes=launch_grace), end),
                                kind="launch_or_first_turn", **extra)
                if item:
                    result.append(item)
                continue
            # 从 start 到报告前一直在跑（报告是这一轮工作的终点）。
            item = interval(start, report_at, kind="before_report", **extra)
            if item:
                result.append(item)
            if report.get("state") == "progress":
                item = interval(report_at, end, kind="progress_after_report", **extra)
                if item:
                    result.append(item)
            elif delivered is not None and report_at is not None and delivered >= report_at:
                item = interval(delivered, end, kind="input_after_report", **extra)
                if item:
                    result.append(item)
    return result


def pending_evaluations(snapshot: Snapshot, when: datetime) -> List[Dict[str, Any]]:
    """没有 decision、也没有 fanout 到 ticket 的 trigger：评估器手里真正的活。"""
    pending: List[Dict[str, Any]] = []
    for trigger in snapshot.triggers:
        if trigger["moment"] is None or trigger["moment"] > when:
            continue
        disposition = snapshot.dispositions.get(trigger["id"]) or {}
        fanout_at = watchdog.parse_iso(disposition.get("at"))
        delivered = bool(disposition.get("fanout")) and (fanout_at is None or fanout_at <= when)
        if delivered or disposition.get("decisionId"):
            continue
        if decision_for(snapshot, trigger["id"], when) is not None:
            continue
        value = trigger["value"]
        if value.get("human") not in (1, True, "1", "true"):
            continue
        # 只有带 mention 的才是派单/评估对象；普通评论不是 dispatch_health 的判据。
        if value.get("addressed") != "mention":
            continue
        pending.append(trigger)
    return pending


def busy_at(snapshot: Snapshot, intervals: List[Dict[str, Any]], when: datetime,
            health: watchdog.Health) -> Tuple[watchdog.Busy, Dict[str, Any]]:
    busy = watchdog.Busy(process_pids=[1], db_ok=True, lsof_ok=True)
    blocking: List[Dict[str, Any]] = []
    for item in intervals:
        if item["start"] <= when < item["end"]:
            blocking.append({
                "ticket": item["ticket"], "title": item["title"], "assignment": item["assignment"],
                "kind": item["kind"], "start": iso(item["start"]), "end": iso(item["end"]),
            })
    busy.busy_tickets = blocking

    dispatch = latest_dispatch(snapshot, when)
    dispatch_id = dispatch["id"] if dispatch else ""
    disposition = snapshot.dispositions.get(dispatch_id) or {}
    fanout_at = watchdog.parse_iso(disposition.get("at"))
    if dispatch_id and disposition.get("fanout") and (fanout_at is None or fanout_at <= when):
        busy.handled_dispatch = True
        busy.handled_detail = f"trigger {dispatch_id} delivered to {len(disposition['fanout'])} ticket(s)"
    elif dispatch_id and disposition.get("decisionId"):
        known = any(item["id"] == disposition["decisionId"] and item["moment"] is not None
                    and item["moment"] <= when for item in snapshot.decisions)
        if not known:
            busy.handled_dispatch = True
            busy.handled_detail = f"trigger {dispatch_id} already has decisionId"

    pending = pending_evaluations(snapshot, when)
    for trigger in pending:
        thread = (trigger["value"].get("channel") or {}).get("thread")
        ids = {trigger["id"]}
        if dispatch_id and thread == health.last_dispatch_thread and ids == {dispatch_id}:
            continue
        busy.thread_conflict = True
        busy.thread_detail.append(f"{thread}: pending evaluation for {trigger['id']}")
    if health.last_dispatch_thread and pending:
        busy.active_threads = sorted({(t["value"].get("channel") or {}).get("thread", "?") for t in pending})
    return busy, {"interval_hits": blocking}


def session_mtimes(snapshot: Snapshot, sessions_dir: str) -> Dict[str, datetime]:
    result: Dict[str, datetime] = {}
    root = Path(sessions_dir)
    if not root.is_dir():
        return result
    for ticket in snapshot.tickets:
        ticket_id = str(ticket["id"])
        for match in root.glob(f"*/msa-worker-{ticket_id}/session.v4.jsonl.zstd"):
            try:
                moment = datetime.fromtimestamp(match.stat().st_mtime, timezone.utc)
            except OSError:
                continue
            if ticket_id not in result or moment > result[ticket_id]:
                result[ticket_id] = moment
    return result


def planning_args(base: argparse.Namespace) -> SimpleNamespace:
    """`plan()` 只需要这些字段；回放永远是 dry-run，且没有真实进程/锁。"""
    return SimpleNamespace(
        dry_run=True, no_kill_switch=True, kill_switch="/nonexistent",
        profile=base.profile, project=base.project, db=base.db, url=base.url,
        warmup_minutes=0, idle_restart_minutes=base.idle_restart_minutes,
        idle_confirmations=base.idle_confirmations, stall_minutes=base.stall_minutes,
        confirmations=base.confirmations, backoff_base=base.backoff_base,
        backoff_max=base.backoff_max, alert_repeat_minutes=base.alert_repeat_minutes,
        launch_grace_minutes=base.launch_grace_minutes,
    )


def apply_simulated_restart(state: Dict[str, Any], health: watchdog.Health,
                            reason: str, args: SimpleNamespace, when: datetime) -> None:
    state["restart_count"] = int(state.get("restart_count") or 0) + 1
    state["last_restart_at"] = iso(when)
    delay = watchdog.backoff_seconds(state["restart_count"], args)
    state["next_restart_after"] = iso(when + timedelta(seconds=delay))
    state["consecutive_broken"] = 0
    state["consecutive_idle"] = 0
    if reason == "idle_stale" and health.last_ack_at:
        state["idle_restart_last_ack"] = health.last_ack_at


def replay(snapshot: Snapshot, start: datetime, end: datetime, tick_minutes: int,
           args: SimpleNamespace, sessions: Dict[str, datetime]
           ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    ticks: List[Dict[str, Any]] = []
    restarts: List[Dict[str, Any]] = []
    alerts: List[Dict[str, Any]] = []
    state = watchdog.default_state()
    intervals = ticket_intervals(snapshot, end, args.launch_grace_minutes)
    when = start
    while when <= end:
        health, probe = health_at(snapshot, when)
        busy, busy_detail = busy_at(snapshot, intervals, when, health)
        decision = watchdog.plan(health, busy, state, args, when)
        record = {
            "at": iso(when), "probe": probe, "action": decision.action,
            "reason": decision.reason, "detail": decision.detail,
            "blocking": busy.blocking_reasons(),
            "live_sessions": [],
            "busy": busy_detail,
        }
        ticks.append(record)
        if decision.action == "restart":
            dispatch = latest_dispatch(snapshot, when)
            later = None
            if dispatch is not None:
                for item in snapshot.decisions:
                    if item["moment"] is not None and item["moment"] > when \
                            and (dispatch["id"] in item["trigger_ids"] or dispatch["id"] in json.dumps(item["value"])):
                        later = item
                        break
            worker_hits = [item for item in intervals if item["start"] <= when < item["end"]]
            # 只把「tick 之前 15 分钟内还在写」的会话算作活；tick 之后的写属于下一次
            # 唤醒（通常就是后来那条 follow-up），不是这一刻被杀掉的活。
            session_hits = {ticket: m for ticket, m in sessions.items()
                            if 0 <= (when - m).total_seconds() <= 15 * 60}
            entry = {
                **record,
                "kind": decision.reason,
                "dispatch": dispatch["id"] if dispatch else None,
                "dispatch_age_min": probe["last_dispatch"]["age_min"],
                "worker_busy": worker_hits,
                "session_recent": {key: iso(value) for key, value in session_hits.items()},
                "decision_after_tick": ({
                    "at": later["at"], "kind": later["kind"], "reason": later["reason"],
                    "delta_min": int((later["moment"] - when).total_seconds() // 60),
                } if later else None),
                # 判「误杀」只看 worker 区间；15 分钟内有会话写入可能只是刚结束的
                # settled 轮次，列成 advisory，不冒充活。
                "false_positive": bool(worker_hits),
                "session_advisory": bool(session_hits),
                "interrupted_decision": bool(later),
            }
            restarts.append(entry)
            apply_simulated_restart(state, health, decision.reason, args, when)
        elif decision.action == "alert":
            alerts.append(record)
        when += timedelta(minutes=tick_minutes)
    return ticks, restarts, alerts


def idle_gaps(snapshot: Snapshot, start: datetime, end: datetime, minimum: int = 30
              ) -> List[Dict[str, Any]]:
    points = [d["moment"] for d in snapshot.decisions if d["moment"] and start <= d["moment"] <= end]
    points = sorted(set(points))
    gaps: List[Dict[str, Any]] = []
    anchors = [start] + points + [end]
    for left, right in zip(anchors, anchors[1:]):
        minutes = int((right - left).total_seconds() // 60)
        if minutes >= minimum:
            gaps.append({"start": iso(left), "end": iso(right), "minutes": minutes})
    return gaps


def incident_summary(snapshot: Snapshot, restarts: List[Dict[str, Any]], alerts: List[Dict[str, Any]],
                     start: datetime, end: datetime) -> Dict[str, Any]:
    timeouts = [d for d in snapshot.decisions
                if start <= (d["moment"] or start) <= end and d["kind"] == "unavailable"]
    return {
        "timeout_decisions": [
            {"at": d["at"], "reason": d["reason"], "thread": d["thread"]} for d in timeouts
        ],
        "restarts_during_timeouts": [
            item for item in restarts
            if any(abs((watchdog.parse_iso(item["at"]) - (d["moment"] or start)).total_seconds()) <= 3600
                   for d in timeouts)
        ],
        "alert_reasons": sorted({item["reason"] for item in alerts}),
        "idle_gaps": idle_gaps(snapshot, start, end),
    }


def summarize(ticks: List[Dict[str, Any]], restarts: List[Dict[str, Any]],
              alerts: List[Dict[str, Any]], snapshot: Snapshot, start: datetime, end: datetime
              ) -> Dict[str, Any]:
    status_counts: Dict[str, int] = {}
    action_counts: Dict[str, int] = {}
    reason_counts: Dict[str, int] = {}
    for item in ticks:
        key = f"{item['probe']['status']}/{item['probe']['reason']}"
        status_counts[key] = status_counts.get(key, 0) + 1
        action_counts[item["action"]] = action_counts.get(item["action"], 0) + 1
        if item["action"] in ("restart", "alert", "suppressed", "backoff", "handled"):
            reason_counts[item["reason"]] = reason_counts.get(item["reason"], 0) + 1
    return {
        "window": {"start": iso(start), "end": iso(end)},
        "ticks": len(ticks),
        "probe_states": dict(sorted(status_counts.items())),
        "actions": dict(sorted(action_counts.items())),
        "action_reasons": dict(sorted(reason_counts.items())),
        "restarts": restarts,
        "restart_count": len(restarts),
        "false_positives": [item for item in restarts if item["false_positive"]],
        "session_advisories": [item for item in restarts if item["session_advisory"]],
        "interrupted_decisions": [item for item in restarts if item["interrupted_decision"]],
        "alerts": alerts,
        "incidents": incident_summary(snapshot, restarts, alerts, start, end),
    }


def markdown(report: Dict[str, Any]) -> str:
    lines = ["# Dispatch watchdog replay", ""]
    lines.append(f"Window: `{report['window']['start']}` → `{report['window']['end']}` "
                 f"({report['ticks']} ticks)")
    lines += ["", "## Probe states (reconstructed `dispatch_health.sh --json`)", "",
              "| status/reason | ticks |", "|---|---:|"]
    for key, count in report["probe_states"].items():
        lines.append(f"| `{key}` | {count} |")
    lines += ["", "## Actions", "", "| action | ticks |", "|---|---:|"]
    for key, count in report["actions"].items():
        lines.append(f"| `{key}` | {count} |")
    lines += ["", "## Restart proposals", ""]
    if not report["restarts"]:
        lines.append("None. The watchdog would not have restarted anything in this window.")
    else:
        lines += ["| tick | kind | dispatch age | worker busy | session recent | decision after tick |",
                  "|---|---|---:|---|---|---|"]
        for item in report["restarts"]:
            later = item["decision_after_tick"]
            later_text = f"{later['kind']}/{later['reason']} +{later['delta_min']}m" if later else "-"
            workers = "**YES**" if item["worker_busy"] else "-"
            session = "**YES**" if item["session_recent"] else "-"
            lines.append(f"| `{item['at']}` | `{item['kind']}` | {item['dispatch_age_min']} | "
                         f"{workers} | {session} | {later_text} |")
    lines += ["", f"False positives (a worker interval is busy at the restart tick): "
                  f"**{len(report['false_positives'])}**"]
    lines += [f"Session writes within 15 min before the tick (advisory, not proof of active work): "
              f"**{len(report.get('session_advisories', []))}**"]
    lines += [f"Restarts that would have interrupted a later decision: "
              f"**{len(report['interrupted_decisions'])}**"]
    lines += ["", "## Long decision gaps (>= 30 min)", "",
              "| start | end | minutes | restart proposed inside |", "|---|---|---:|---|"]
    for gap in report["incidents"]["idle_gaps"]:
        inside = [item for item in report["restarts"]
                  if gap["start"] <= item["at"] <= gap["end"]]
        lines.append(f"| `{gap['start']}` | `{gap['end']}` | {gap['minutes']} | "
                     f"{', '.join(item['at'] for item in inside) or '-'} |")
    lines += ["", "## Timeout decisions", ""]
    if report["incidents"]["timeout_decisions"]:
        for item in report["incidents"]["timeout_decisions"]:
            lines.append(f"- `{item['at']}` `{item['reason']}` ({item['thread']})")
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--profile", default=watchdog.DEFAULT_PROFILE)
    parser.add_argument("--project", default=watchdog.DEFAULT_PROJECT)
    parser.add_argument("--url", default=watchdog.DEFAULT_URL)
    parser.add_argument("--days", type=float, default=7.0)
    parser.add_argument("--tick-minutes", type=int, default=5)
    parser.add_argument("--start", default=None, help="ISO start; defaults to now - --days")
    parser.add_argument("--end", default=None, help="ISO end; defaults to now")
    parser.add_argument("--sessions-dir", default=DEFAULT_SESSIONS)
    parser.add_argument("--out", default=None, help="write the JSON report here")
    parser.add_argument("--probes-out", default=None, help="write one reconstructed probe per tick here")
    parser.add_argument("--markdown", default=None, help="write a Markdown summary here")
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    parser.add_argument("--stall-minutes", type=int, default=20)
    parser.add_argument("--confirmations", type=int, default=2)
    parser.add_argument("--idle-restart-minutes", type=int, default=0)
    parser.add_argument("--idle-confirmations", type=int, default=2)
    parser.add_argument("--warmup-minutes", type=int, default=10)
    parser.add_argument("--launch-grace-minutes", type=int, default=30)
    parser.add_argument("--backoff-base", type=int, default=900)
    parser.add_argument("--backoff-max", type=int, default=21600)
    parser.add_argument("--alert-repeat-minutes", type=int, default=60)
    args = parser.parse_args(argv)

    end = watchdog.parse_iso(args.end) or watchdog.now_utc()
    start = watchdog.parse_iso(args.start) or (end - timedelta(days=args.days))
    snapshot = load_snapshot(args.db)
    sessions = session_mtimes(snapshot, args.sessions_dir)
    planning = planning_args(args)
    ticks, restarts, alerts = replay(snapshot, start, end, args.tick_minutes, planning, sessions)
    report = summarize(ticks, restarts, alerts, snapshot, start, end)
    report["settings"] = {
        "stall_minutes": args.stall_minutes, "confirmations": args.confirmations,
        "idle_restart_minutes": args.idle_restart_minutes,
        "idle_confirmations": args.idle_confirmations,
        "launch_grace_minutes": args.launch_grace_minutes,
        "backoff_base": args.backoff_base, "backoff_max": args.backoff_max,
    }

    if args.probes_out:
        path = Path(args.probes_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            for item in ticks:
                stream.write(json.dumps({"at": item["at"], **item["probe"]}, sort_keys=True) + "\n")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    if args.markdown:
        path = Path(args.markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown(report) + "\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
