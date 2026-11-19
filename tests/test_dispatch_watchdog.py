"""#513 第 112 轮：派单看门狗的判据、回放和安全闸回归测试。

测试只碰临时 fixture 库和临时脚本；不碰真实编排库、不启动/停止 dsh、
不发通知、不安装 launchd。
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "orchestrate"))
import dispatch_watchdog as watchdog  # noqa: E402
import dispatch_watchdog_replay as replay  # noqa: E402

HEALTH_SCRIPT = ROOT / "orchestrate" / "dispatch_health.sh"

SCHEMA = """
create table trigger (id text primary key, value text not null, at text not null);
create table disposition (id text primary key, value text not null);
create table decision (id text primary key, thread text not null, value text not null);
create table thread (key text primary key, value text not null, active integer not null default 0);
create table ticket (id text primary key, value text not null, open integer not null default 1);
create table outbox (id text primary key, value text not null);
create table effect (kind text not null, key text not null, value text not null);
create table kv (key text primary key, value text not null);
"""


def ago(minutes: int) -> str:
    moment = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def at(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Fixture:
    def __init__(self, directory: Path):
        self.path = directory / "orchestrator.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        # #584：探针的活信号是 poller 游标；fixture 默认给一条刚前进过的。
        self.db.execute("insert into kv (key, value) values ('github-since', ?)",
                        (json.dumps(ago(0)),))
        self.db.commit()
        self.n = 0

    def close(self):
        self.db.close()

    def trigger(self, minutes_ago: int = 1, thread: str = "github:999",
                addressed: str = "mention", human: int = 1) -> str:
        self.n += 1
        trigger_id = f"trig{self.n:04d}"
        value = {"id": trigger_id, "addressed": addressed, "human": human,
                 "channel": {"thread": thread}, "at": ago(minutes_ago)}
        self.db.execute("insert into trigger (id, value, at) values (?,?,?)",
                        (trigger_id, json.dumps(value), ago(minutes_ago)))
        self.db.commit()
        return trigger_id

    def decide(self, trigger_id: str, kind: str, reason: str | None, minutes_ago: int,
               thread: str = "github:999") -> str:
        self.n += 1
        decision_id = f"dec{self.n:04d}"
        value = {"id": decision_id, "threadKey": thread, "triggerIds": [trigger_id],
                 "at": ago(minutes_ago), "kind": kind}
        if reason:
            value["reason"] = [{"code": reason}]
        self.db.execute("insert into decision (id, thread, value) values (?,?,?)",
                        (decision_id, thread, json.dumps(value)))
        self.db.commit()
        return decision_id

    def accept(self, minutes_ago: int = 3, thread: str = "github:900") -> str:
        trigger_id = self.trigger(minutes_ago, thread=thread)
        self.decide(trigger_id, "accept", "explicitRouted", minutes_ago, thread=thread)
        return trigger_id

    def disposition(self, trigger_id: str, fanout=None, decision_id=None, minutes_ago: int = 1):
        value = {"fanout": fanout or [], "at": ago(minutes_ago)}
        if decision_id:
            value["decisionId"] = decision_id
        self.db.execute("insert or replace into disposition (id, value) values (?,?)",
                        (trigger_id, json.dumps(value)))
        self.db.commit()

    def ticket(self, ticket_id: str = "ticket1", *, assignments=None, open_ticket=True,
               ended=None, undelivered=None, title="ticket"):
        value = {
            "id": ticket_id,
            "title": title,
            "createdAt": ago(120),
            "updatedAt": ago(1),
            "ended": ended,
            "assignments": assignments or [],
            "undelivered": undelivered or [],
        }
        self.db.execute("insert into ticket (id, value, open) values (?,?,?)",
                        (ticket_id, json.dumps(value), 1 if open_ticket else 0))
        self.db.commit()

    def thread(self, key: str, *, pending=None, evaluating=None, active: int = 1):
        value = {"key": key, "pending": pending or [], "subscriptions": []}
        if evaluating:
            value["evaluating"] = evaluating
        self.db.execute("insert or replace into thread (key, value, active) values (?,?,?)",
                        (key, json.dumps(value), active))
        self.db.commit()

    def pending_outbox(self, outbox_id: str = "out1", status: str = "pending"):
        self.db.execute("insert into outbox (id, value) values (?,?)",
                        (outbox_id, json.dumps({"id": outbox_id, "status": status,
                                                "ticketId": "ticket1", "text": "queued"})))
        self.db.commit()

    def effect(self, kind: str = "launch", key: str = "a1"):
        self.db.execute("insert into effect (kind, key, value) values (?,?,?)",
                        (kind, key, json.dumps({"ticketId": "ticket1"})))
        self.db.commit()


def assignment(*, state="running", minutes_ago: int = 10, report=None,
               delivered_after_report: int | None = None, ended: int | None = None):
    started = ago(minutes_ago)
    value = {"id": "a1", "state": state, "createdAt": started, "startedAt": started}
    if report is not None:
        value["report"] = {"state": report, "summary": "x", "at": ago(minutes_ago - 1)}
    if delivered_after_report is not None:
        value["deliveredAt"] = ago(delivered_after_report)
    if ended is not None:
        value["endedAt"] = ago(ended)
    return value


def plan_args(**overrides):
    base = dict(
        dry_run=True, no_kill_switch=True, kill_switch="/nonexistent",
        warmup_minutes=10, idle_restart_minutes=0, idle_confirmations=2,
        stall_minutes=20, confirmations=2, backoff_base=900, backoff_max=21600,
        alert_repeat_minutes=60, launch_grace_minutes=30,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def health(status, reason, *, exit_code=None, age=60, dispatch_age=None,
           thread="github:999", ack="2026-01-01T00:00:00.000Z"):
    return watchdog.Health(
        status=status, reason=reason, exit_code=exit_code if exit_code is not None
        else {"alive": 0, "broken": 1}.get(status, 2),
        last_ack_at=ack, last_dispatch_at="2026-01-01T00:00:00.000Z",
        last_dispatch_thread=thread, last_dispatch_decision=None,
        last_dispatch_age_min=dispatch_age, age_min=age,
        raw={"status": status, "reason": reason},
    )


def clean_busy(**overrides):
    base = dict(process_pids=[123], process_uptime_min=30, live_sessions=[],
                active_threads=[], thread_conflict=False, pending_outbox=[],
                pending_effects=[], undelivered=[], busy_tickets=[],
                settled_tickets=[], handled_dispatch=False, dispatch_identity_ok=True,
                manually_stopped=False, operation_busy=False, db_ok=True,
                lsof_ok=True, inside_target=False)
    base.update(overrides)
    return watchdog.Busy(**base)


class DecisionTests(unittest.TestCase):
    def test_alive_resets_and_does_nothing(self):
        state = watchdog.default_state()
        state["restart_count"] = 3
        decision = watchdog.plan(health("alive", "routed"), clean_busy(), state,
                                 plan_args(), datetime.now(timezone.utc))
        self.assertEqual(("none", "alive"), (decision.action, decision.reason))
        self.assertEqual(0, state["restart_count"])

    def test_idle_is_healthy_and_never_restarts(self):
        """#584：游标在前进、只是没有新决策 —— 看门狗不得把它当故障。"""
        state = watchdog.default_state()
        state["restart_count"] = 2
        decision = watchdog.plan(health("idle", "no_decision", exit_code=0,
                                        age=64, dispatch_age=55),
                                 clean_busy(), state, plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual(("none", "idle"), (decision.action, decision.reason))
        self.assertFalse(decision.restart)
        self.assertEqual(0, state["restart_count"])

    def test_stale_success_is_not_restarted_by_default(self):
        decision = watchdog.plan(health("unknown", "stale_success", age=600),
                                 clean_busy(), watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("none", decision.action)
        self.assertFalse(decision.restart)

    def test_stale_success_opt_in_is_one_shot_and_requires_no_work(self):
        args = plan_args(idle_restart_minutes=45)
        state = watchdog.default_state()
        when = datetime.now(timezone.utc)
        first = watchdog.plan(health("unknown", "stale_success", age=50, ack="a"),
                              clean_busy(), state, args, when)
        second = watchdog.plan(health("unknown", "stale_success", age=55, ack="a"),
                               clean_busy(), state, args, when + timedelta(minutes=5))
        self.assertEqual("watch", first.action)
        self.assertEqual("restart", second.action)
        state["idle_restart_last_ack"] = "a"  # 模拟重启成功后记下这次 accept
        again = watchdog.plan(health("unknown", "stale_success", age=60, ack="a"),
                              clean_busy(), state, args, when + timedelta(minutes=10))
        self.assertEqual("none", again.action)

    def test_stale_success_opt_in_is_suppressed_by_a_live_worker(self):
        args = plan_args(idle_restart_minutes=45)
        decision = watchdog.plan(health("unknown", "stale_success", age=50),
                                 clean_busy(live_sessions=["/x/msa-worker-1/session.lock"]),
                                 watchdog.default_state(), args, datetime.now(timezone.utc))
        self.assertEqual("suppressed", decision.action)
        self.assertFalse(decision.restart)

    def test_timeout_only_alerts(self):
        decision = watchdog.plan(health("broken", "timeout", age=60, dispatch_age=30),
                                 clean_busy(), watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("alert", decision.action)
        self.assertTrue(decision.alert)
        self.assertFalse(decision.restart)

    def test_environment_exit_3_only_alerts(self):
        decision = watchdog.plan(health("environment", "probe_exit_3", exit_code=3),
                                 clean_busy(), watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("alert", decision.action)
        self.assertFalse(decision.restart)

    def test_a_live_worker_suppresses_no_decision(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(live_sessions=["/x/msa-worker-1/session.lock"]),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("suppressed", decision.action)
        self.assertFalse(decision.restart)
        self.assertIn("live_worker_session", decision.reason)

    def test_a_busy_ticket_suppresses_no_decision(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(busy_tickets=[{"id": "t1", "reason": "progress_report"}]),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("suppressed", decision.action)

    def test_pending_outbox_suppresses_no_decision(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(pending_outbox=["o1"]),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("suppressed", decision.action)

    def test_another_active_thread_suppresses_no_decision(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(thread_conflict=True),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("suppressed", decision.action)

    def test_a_handled_followup_is_not_a_dead_channel(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(handled_dispatch=True,
                                            handled_detail="trigger x delivered to 1 ticket"),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual("handled", decision.action)
        self.assertFalse(decision.restart)

    def test_no_decision_restarts_after_two_confirmations_and_waits_for_age(self):
        args = plan_args(stall_minutes=20, confirmations=2)
        state = watchdog.default_state()
        when = datetime.now(timezone.utc)
        young = watchdog.plan(health("broken", "no_decision", dispatch_age=15),
                              clean_busy(), state, args, when)
        self.assertEqual("watch", young.action)
        first = watchdog.plan(health("broken", "no_decision", dispatch_age=20),
                              clean_busy(), state, args, when + timedelta(minutes=5))
        second = watchdog.plan(health("broken", "no_decision", dispatch_age=25),
                               clean_busy(), state, args, when + timedelta(minutes=10))
        self.assertEqual("watch", first.action)
        self.assertEqual("restart", second.action)
        self.assertTrue(second.restart)

    def test_a_frozen_cursor_restarts_through_the_same_gate(self):
        """#584：游标冻结是「重启可能修好」的 broken，走同一套确认与退避。"""
        args = plan_args(stall_minutes=20, confirmations=2)
        state = watchdog.default_state()
        when = datetime.now(timezone.utc)
        young = watchdog.plan(health("broken", "cursor_frozen", dispatch_age=15),
                              clean_busy(), state, args, when)
        first = watchdog.plan(health("broken", "cursor_frozen", dispatch_age=20),
                              clean_busy(), state, args, when + timedelta(minutes=5))
        second = watchdog.plan(health("broken", "cursor_frozen", dispatch_age=25),
                               clean_busy(), state, args, when + timedelta(minutes=10))
        self.assertEqual("watch", young.action)
        self.assertEqual("watch", first.action)
        self.assertEqual("restart", second.action)
        self.assertTrue(second.restart)

    def test_backoff_after_a_restart(self):
        args = plan_args()
        state = watchdog.default_state()
        when = datetime.now(timezone.utc)
        first = watchdog.plan(health("broken", "no_decision", dispatch_age=25),
                              clean_busy(), state, args, when)
        self.assertEqual("watch", first.action)
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(), state, args, when + timedelta(minutes=5))
        self.assertEqual("restart", decision.action)
        watchdog.record_restart(state, decision, health("broken", "no_decision"),
                                args, when + timedelta(minutes=5), ok=True)
        self.assertEqual(15, watchdog.backoff_seconds(1, args) // 60)
        # 退避期内即使又连续两次确认，也不重启。
        later = when + timedelta(minutes=5)
        watchdog.plan(health("broken", "no_decision", dispatch_age=30), clean_busy(),
                      state, args, later)
        watchdog.plan(health("broken", "no_decision", dispatch_age=35), clean_busy(),
                      state, args, later + timedelta(minutes=5))
        blocked = watchdog.plan(health("broken", "no_decision", dispatch_age=40), clean_busy(),
                                state, args, later + timedelta(minutes=10))
        self.assertEqual("backoff", blocked.action)

    def test_kill_switch_and_manual_stop_disable_everything(self):
        with tempfile.TemporaryDirectory() as directory:
            kill = Path(directory) / "STOP"
            kill.write_text("stop")
            disabled = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                     clean_busy(), watchdog.default_state(),
                                     plan_args(kill_switch=str(kill), no_kill_switch=False),
                                     datetime.now(timezone.utc))
            self.assertEqual("disabled", disabled.action)
        stopped = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                clean_busy(manually_stopped=True), watchdog.default_state(),
                                plan_args(), datetime.now(timezone.utc))
        self.assertEqual("disabled", stopped.action)

    def test_process_problems_alert_without_restart(self):
        for busy, reason in ((clean_busy(process_pids=[]), "process_absent"),
                             (clean_busy(process_pids=[1, 2]), "process_multiple")):
            decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                     busy, watchdog.default_state(), plan_args(),
                                     datetime.now(timezone.utc))
            self.assertEqual("alert", decision.action)
            self.assertEqual(reason, decision.reason)

    def test_inside_target_refuses_execute_but_dry_run_still_reports(self):
        busy = clean_busy(inside_target=True)
        executed = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 busy, watchdog.default_state(),
                                 plan_args(dry_run=False), datetime.now(timezone.utc))
        self.assertEqual(("alert", "inside_target"), (executed.action, executed.reason))
        dry = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                            busy, watchdog.default_state(), plan_args(dry_run=True),
                            datetime.now(timezone.utc))
        self.assertNotEqual("alert", dry.action)

    def test_warmup_suppresses(self):
        decision = watchdog.plan(health("broken", "no_decision", dispatch_age=30),
                                 clean_busy(process_uptime_min=3),
                                 watchdog.default_state(), plan_args(),
                                 datetime.now(timezone.utc))
        self.assertEqual(("watch", "warmup"), (decision.action, decision.reason))


class TicketActivityTests(unittest.TestCase):
    def test_a_settled_waiting_report_is_not_busy(self):
        now = datetime.now(timezone.utc)
        ticket = {"id": "t", "title": "x", "ended": None, "assignments": [
            {"state": "running", "startedAt": ago(600),
             "report": {"state": "waiting", "at": ago(500)}}]}
        busy, reason, _ = watchdog.ticket_activity(ticket, now, 30)
        self.assertFalse(busy)
        self.assertEqual("settled_waiting", reason)

    def test_progress_report_is_busy(self):
        now = datetime.now(timezone.utc)
        ticket = {"id": "t", "title": "x", "ended": None, "assignments": [
            {"state": "running", "startedAt": ago(30),
             "report": {"state": "progress", "at": ago(5)}}]}
        busy, reason, _ = watchdog.ticket_activity(ticket, now, 30)
        self.assertTrue(busy)
        self.assertEqual("progress_report", reason)

    def test_input_delivered_after_report_is_busy(self):
        now = datetime.now(timezone.utc)
        ticket = {"id": "t", "title": "x", "ended": None, "assignments": [
            {"state": "running", "startedAt": ago(60),
             "report": {"state": "waiting", "at": ago(30)},
             "deliveredAt": ago(5)}]}
        busy, reason, _ = watchdog.ticket_activity(ticket, now, 30)
        self.assertTrue(busy)
        self.assertEqual("input_after_report", reason)

    def test_a_young_running_assignment_without_report_is_busy(self):
        now = datetime.now(timezone.utc)
        ticket = {"id": "t", "title": "x", "ended": None, "assignments": [
            {"state": "running", "startedAt": ago(5)}]}
        busy, reason, _ = watchdog.ticket_activity(ticket, now, 30)
        self.assertTrue(busy)
        self.assertEqual("launch_or_first_turn", reason)


class CollectBusyTests(unittest.TestCase):
    def scripts(self, directory: Path, *, lock: bool, inside: bool = False) -> tuple:
        ps = directory / "ps"
        ps.write_text("""#!/bin/sh
case "$*" in
  "-p 123 -o etime=") echo "30:00"; exit 0 ;;
  "-p 123 -o ppid=") echo "%s"; exit 0 ;;
  "-ww -ax -o pid=,command=") echo "123 node /tmp/bin.js --profile multi-sa --no-open"; exit 0 ;;
  *) exit 1 ;;
esac
""" % ("123" if inside else "1"))
        lsof = directory / "lsof"
        lsof.write_text("""#!/bin/sh
echo "p123"
%s
exit 0
""" % ('echo "n/tmp/msa-worker-abc/session.lock"' if lock else "true"))
        for path in (ps, lsof):
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return ps, lsof

    def args(self, directory: Path, db: Path, ps: Path, lsof: Path):
        control = directory / "control"
        control.mkdir(exist_ok=True)
        return SimpleNamespace(ps=str(ps), lsof=str(lsof), control_dir=str(control),
                               db=str(db), launch_grace_minutes=30)

    def test_live_session_and_handled_followup_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            trigger = fixture.trigger(30, thread="github:513")
            fixture.disposition(trigger, fanout=["t1"], minutes_ago=1)
            fixture.close()
            ps, lsof = self.scripts(root, lock=True)
            busy = watchdog.collect_busy(
                self.args(root, fixture.path, ps, lsof),
                health("broken", "no_decision", dispatch_age=30),
                datetime.now(timezone.utc), processes=[(123, "node /tmp/bin.js --profile multi-sa")])
            self.assertEqual(1, len(busy.live_sessions))
            self.assertTrue(busy.handled_dispatch)
            self.assertTrue(busy.lsof_ok)
            self.assertIn("live_worker_session", busy.blocking_reasons())

    def test_pending_outbox_effect_and_undelivered_are_seen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.pending_outbox()
            fixture.effect()
            fixture.ticket(undelivered=["i1"])
            fixture.close()
            ps, lsof = self.scripts(root, lock=False)
            busy = watchdog.collect_busy(
                self.args(root, fixture.path, ps, lsof),
                health("broken", "no_decision", dispatch_age=30),
                datetime.now(timezone.utc), processes=[(123, "node /tmp/bin.js --profile multi-sa")])
            self.assertEqual(["out1"], busy.pending_outbox)
            self.assertEqual(1, len(busy.pending_effects))
            self.assertEqual(["ticket1"], busy.undelivered)

    def test_a_zombie_running_ticket_is_not_busy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.ticket(assignments=[{
                "id": "a1", "state": "running", "createdAt": ago(10000),
                "startedAt": ago(9990), "report": {"state": "waiting", "summary": "x", "at": ago(9000)},
            }])
            fixture.close()
            ps, lsof = self.scripts(root, lock=False)
            busy = watchdog.collect_busy(
                self.args(root, fixture.path, ps, lsof),
                health("broken", "no_decision", dispatch_age=30),
                datetime.now(timezone.utc), processes=[(123, "node /tmp/bin.js --profile multi-sa")])
            self.assertEqual([], busy.busy_tickets)
            self.assertEqual(1, len(busy.settled_tickets))
            self.assertNotIn("busy_ticket", busy.blocking_reasons())

    def test_a_same_thread_with_another_trigger_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            dispatch = fixture.trigger(30, thread="github:513")
            fixture.thread("github:513", pending=[dispatch, "other-trigger"])
            fixture.close()
            ps, lsof = self.scripts(root, lock=False)
            busy = watchdog.collect_busy(
                self.args(root, fixture.path, ps, lsof),
                health("broken", "no_decision", dispatch_age=30, thread="github:513"),
                datetime.now(timezone.utc), processes=[(123, "node /tmp/bin.js --profile multi-sa")])
            self.assertTrue(busy.thread_conflict)
            self.assertIn("active_evaluation_or_thread", busy.blocking_reasons())


class ReplayTests(unittest.TestCase):
    def test_reconstructed_probe_matches_the_shell_probe_for_in_flight(self):
        """只钉两条判据一致的那一格：在途（未知）。

        `dispatch_watchdog_replay.py` 重建的是 #584 之前的**决策年龄**判据，
        历史回放没有留存逐时刻的游标；这里只比较不依赖游标的 in_flight。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.accept(2)
            fixture.trigger(1, thread="github:999")
            fixture.close()
            snapshot = replay.load_snapshot(str(fixture.path))
            ours, _ = replay.health_at(snapshot, datetime.now(timezone.utc))
            shell = subprocess.run(["/bin/bash", str(HEALTH_SCRIPT), "--json", "--db", str(fixture.path)],
                                   capture_output=True, text=True)
            self.assertEqual(2, shell.returncode)
            theirs = json.loads(shell.stdout)
            self.assertEqual((theirs["status"], theirs["reason"]),
                             (ours.status, ours.reason))

    def test_a_real_stall_restarts_once_without_live_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            base = datetime.now(timezone.utc).replace(microsecond=0)
            accept = fixture.trigger(60, thread="github:999")
            fixture.decide(accept, "accept", "explicitRouted", 60, thread="github:999")
            dispatch = fixture.trigger(25, thread="github:999")
            fixture.ticket("t1", assignments=[{
                "id": "a1", "state": "ended", "createdAt": at(base - timedelta(minutes=60)),
                "startedAt": at(base - timedelta(minutes=60)),
                "endedAt": at(base - timedelta(minutes=50)),
            }], ended={"at": at(base - timedelta(minutes=50)), "by": "executor", "outcome": "completed"})
            fixture.close()
            snapshot = replay.load_snapshot(str(fixture.path))
            args = replay.planning_args(SimpleNamespace(
                profile="multi-sa", project="engine-tailor", db=str(fixture.path), url="x",
                idle_restart_minutes=0, idle_confirmations=2, stall_minutes=20,
                confirmations=2, backoff_base=900, backoff_max=21600,
                alert_repeat_minutes=60, launch_grace_minutes=30))
            ticks, restarts, _ = replay.replay(snapshot, base - timedelta(minutes=15),
                                               base + timedelta(minutes=5), 5, args, {})
            self.assertEqual(1, len(restarts), [t["action"] for t in ticks])
            self.assertEqual("no_decision", restarts[0]["kind"])
            self.assertFalse(restarts[0]["false_positive"])

    def test_a_busy_worker_prevents_the_same_stall_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            base = datetime.now(timezone.utc).replace(microsecond=0)
            accept = fixture.trigger(60, thread="github:999")
            fixture.decide(accept, "accept", "explicitRouted", 60, thread="github:999")
            fixture.trigger(25, thread="github:999")
            fixture.ticket("t1", assignments=[{
                "id": "a1", "state": "running",
                "createdAt": at(base - timedelta(minutes=40)),
                "startedAt": at(base - timedelta(minutes=40)),
                "report": {"state": "progress", "summary": "x",
                           "at": at(base - timedelta(minutes=5))},
            }])
            fixture.close()
            snapshot = replay.load_snapshot(str(fixture.path))
            args = replay.planning_args(SimpleNamespace(
                profile="multi-sa", project="engine-tailor", db=str(fixture.path), url="x",
                idle_restart_minutes=0, idle_confirmations=2, stall_minutes=20,
                confirmations=2, backoff_base=900, backoff_max=21600,
                alert_repeat_minutes=60, launch_grace_minutes=30))
            _, restarts, _ = replay.replay(snapshot, base - timedelta(minutes=25), base, 5,
                                           args, {})
            self.assertEqual([], restarts)


class InstallerTests(unittest.TestCase):
    def test_installer_writes_a_valid_plist_with_the_kill_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            result = subprocess.run([
                "/bin/bash", str(ROOT / "orchestrate" / "install_dispatch_watchdog.sh"),
                "--home", str(home), "--repo", str(ROOT), "--no-load",
            ], capture_output=True, text=True)
            self.assertEqual(0, result.returncode, result.stderr)
            plist = home / "Library" / "LaunchAgents" / "com.haiyan-mini.dispatch-watchdog.plist"
            self.assertTrue(plist.exists())
            text = plist.read_text()
            self.assertIn("<string>--execute</string>", text)
            self.assertIn("dispatch_health.sh", text)
            self.assertTrue((home / ".local" / "bin" / "dispatch_health.sh").exists())
            self.assertIn("<key>StartInterval</key><integer>300</integer>", text)
            self.assertIn("STOP-DISPATCH-WATCHDOG", result.stdout)
            installed = home / ".local" / "bin" / "dispatch-watchdog"
            self.assertTrue(installed.exists())
            uninstall = subprocess.run([
                "/bin/bash", str(ROOT / "orchestrate" / "install_dispatch_watchdog.sh"),
                "--home", str(home), "--no-load", "--uninstall",
            ], capture_output=True, text=True)
            self.assertEqual(0, uninstall.returncode, uninstall.stderr)
            self.assertFalse(plist.exists())
            self.assertFalse((home / ".local" / "bin" / "dispatch_health.sh").exists())


class TickTests(unittest.TestCase):
    def make_scripts(self, directory: Path) -> tuple:
        health = directory / "health"
        health.write_text("""#!/bin/sh
cat <<'JSON'
{"last_ack_at":"2026-01-01T00:00:00.000Z","age_min":90,"alive":null,
 "status":"broken","reason":"no_decision",
 "last_dispatch":{"at":"2026-01-01T00:00:00.000Z","thread":"github:999","decision":null,"age_min":25},
 "stale_minutes":30,"grace_minutes":15}
JSON
exit 1
""")
        service = directory / "service"
        service.write_text("""#!/bin/sh
echo "$@" > "$RESTART_MARKER"
exit 0
""")
        ps = directory / "ps"
        ps.write_text("""#!/bin/sh
case "$*" in
  "-p 123 -o etime=") echo "30:00"; exit 0 ;;
  "-p 123 -o ppid=") echo "1"; exit 0 ;;
  "-ww -ax -o pid=,command=") echo "123 node /tmp/bin.js --profile multi-sa --no-open"; exit 0 ;;
  *) exit 1 ;;
esac
""")
        lsof = directory / "lsof"
        lsof.write_text("""#!/bin/sh
echo "p123"
exit 0
""")
        for path in (health, service, ps, lsof):
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return health, service, ps, lsof

    def test_execute_restarts_only_after_the_second_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.accept(60)
            fixture.close()
            health, service, ps, lsof = self.make_scripts(root)
            state_dir = root / "state"
            marker = root / "restarted"
            env = {**os.environ, "RESTART_MARKER": str(marker)}
            args = [sys.executable, str(ROOT / "orchestrate" / "dispatch_watchdog.py"),
                    "--execute", "--state-dir", str(state_dir), "--db", str(fixture.path),
                    "--health-script", str(health), "--service-script", str(service),
                    "--ps", str(ps), "--lsof", str(lsof), "--no-kill-switch",
                    "--confirmations", "2", "--stall-minutes", "20",
                    "--idle-restart-minutes", "0"]
            first = subprocess.run(args, capture_output=True, text=True, env=env)
            self.assertEqual(0, first.returncode, first.stderr)
            self.assertFalse(marker.exists())
            second = subprocess.run(args, capture_output=True, text=True, env=env)
            self.assertEqual(0, second.returncode, second.stderr)
            self.assertTrue(marker.exists())
            self.assertIn("restart", marker.read_text())


if __name__ == "__main__":
    unittest.main()
