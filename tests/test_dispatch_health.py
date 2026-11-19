"""#425 第 81 轮 / #584 第 136 轮：派单通道心跳探针的回归测试。

每条用例自建一个与真库同 schema 的 fixture 库喂给 `--db`，**不碰真库、不碰网络**
—— 一条依赖「此刻通道恰好是什么状态」的测试，红起来的原因会和被测行为无关。

钉住的局面全部来自真实出现过的记录，不是想象的边界。

第 136 轮（#584）把判死信号从「决策年龄」换成 `kv['github-since']` 的 poller 游标：

- 15:19:03Z：restarter 读到 `poll_age=6m`（游标 6 分钟前前进过），而探针按「最近一次
  派单距今 > 15 分钟没有决策」报 `broken/no_decision` —— 同一分钟两个相反结论。
  正确结论是 `idle`（退出码 0）：没有决策只是没有新事件。
- 12:51:40Z：游标冻结，探针按决策年龄只给 `unknown`；游标才是 broken 的证据。
- **红线**：游标冻结仍然是 `broken` 且非零退出，不因为「安静」放宽。
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "orchestrate" / "dispatch_health.sh"

# 与 ~/.dsh/state/<profile>/projects/<project>/orchestrator.sqlite 同构（用到的部分）。
SCHEMA = """
CREATE TABLE trigger (id TEXT PRIMARY KEY, value TEXT NOT NULL, at TEXT NOT NULL);
CREATE TABLE decision (id TEXT PRIMARY KEY, thread TEXT NOT NULL, value TEXT NOT NULL);
CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def iso(minutes_ago: int) -> str:
    """相对此刻的 UTC 时间戳，秒级 —— 真库里 trigger.at 就是这个精度。"""
    moment = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=minutes_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def epoch(stamp: str) -> int:
    return int(datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
               .replace(tzinfo=datetime.timezone.utc).timestamp())


class Fixture:
    """造一个编排库：派单 trigger + 可选的裁决 decision + poller 游标。"""

    def __init__(self, directory: Path):
        self.path = directory / "orchestrator.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self.n = 0
        # 默认给一个刚前进过的游标：多数用例测的是决策分支，不是游标缺失。
        self.cursor(minutes_ago=0)

    def set_cursor(self, value: str) -> None:
        self.db.execute("insert or replace into kv (key, value) values ('github-since', ?)",
                        (json.dumps(value),))
        self.db.commit()

    def cursor(self, minutes_ago: int) -> None:
        self.set_cursor(iso(minutes_ago))

    def clear_cursor(self) -> None:
        self.db.execute("delete from kv where key='github-since'")
        self.db.commit()

    def dispatch(self, minutes_ago: int, thread: str = "github:999",
                 addressed: str = "mention", human: int = 1,
                 at: str | None = None) -> str:
        self.n += 1
        trigger_id = f"trig{self.n:04d}"
        moment = at or iso(minutes_ago)
        self.db.execute(
            "insert into trigger (id, value, at) values (?,?,?)",
            (trigger_id, json.dumps({
                "id": trigger_id, "addressed": addressed, "human": human,
                "channel": {"thread": thread}, "at": moment,
            }), moment))
        self.db.commit()
        return trigger_id

    def decide(self, trigger_id: str, kind: str, reason: str | None,
               minutes_ago: int, thread: str = "github:999",
               at: str | None = None) -> None:
        self.n += 1
        moment = at or iso(minutes_ago)
        value = {"id": f"dec{self.n:04d}", "threadKey": thread,
                 "triggerIds": [trigger_id], "at": moment, "kind": kind}
        if reason:
            value["reason"] = [{"code": reason}]
        self.db.execute("insert into decision (id, thread, value) values (?,?,?)",
                        (value["id"], thread, json.dumps(value)))
        self.db.commit()

    def accept(self, minutes_ago: int, thread: str = "github:900",
               at: str | None = None) -> None:
        """一次历史上的成功路由（给 last_ack_at 用）。"""
        trigger_id = self.dispatch(minutes_ago, thread=thread, at=at)
        self.decide(trigger_id, "accept", "explicitRouted", minutes_ago, thread=thread, at=at)


class HealthProbeTests(unittest.TestCase):
    def probe(self, fixture: Fixture, *arguments, env=None):
        return subprocess.run(
            ["/bin/bash", str(SCRIPT), "--json", "--db", str(fixture.path), *arguments],
            capture_output=True, text=True, env=env)

    def report(self, fixture: Fixture, *arguments, env=None):
        result = self.probe(fixture, *arguments, env=env)
        return json.loads(result.stdout), result.returncode

    def test_a_routed_dispatch_is_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            report, code = self.report(fixture)
            self.assertEqual("alive", report["status"])
            self.assertIs(True, report["alive"])
            self.assertEqual(0, code)

    def test_tonights_shape_is_broken_with_the_real_reason(self):
        """今晚的真实局面：派单进来了，裁决是 unavailable/timeout。

        GitHub 那头看到的只有「没人说话」，本地看到的是**为什么**。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            trigger = fixture.dispatch(minutes_ago=20, thread="github:423")
            fixture.decide(trigger, "unavailable", "timeout", 18, thread="github:423")
            report, code = self.report(fixture)
            self.assertEqual("broken", report["status"])
            self.assertIs(False, report["alive"])
            self.assertEqual("timeout", report["reason"])
            self.assertEqual("github:423", report["last_dispatch"]["thread"])
            self.assertEqual(1, code)

    def test_an_undecided_dispatch_is_unknown_not_alive(self):
        """在途 ≠ 活。

        第一版把它判成 alive 并打印「派出去会被接」——而今晚最近 9 次派单全部
        timeout，一条尚未裁决的派单恰恰最可能也是 timeout。预言成功就是答错。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.dispatch(minutes_ago=5, thread="github:425")
            report, code = self.report(fixture)
            self.assertEqual("unknown", report["status"])
            self.assertIsNone(report["alive"])
            self.assertEqual("in_flight", report["reason"])
            self.assertEqual(2, code)

    def test_an_undecided_dispatch_past_the_grace_is_idle_when_the_cursor_moves(self):
        """#584 的现场：没有决策 + 游标在前进 = 空闲，不是 broken。

        15:19:03Z 的真实形状（见 RealIncidentReplayTests）：最近一次派单 55 分钟
        没有决策，旧判据报 `broken/no_decision`；游标 6 分钟前前进过，所以通道
        是活的。空闲必须从故障里分出来。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.cursor(minutes_ago=6)
            fixture.dispatch(minutes_ago=40, thread="github:425")
            report, code = self.report(fixture)
            self.assertEqual("idle", report["status"])
            self.assertIs(True, report["alive"])
            self.assertEqual("no_decision", report["reason"])
            self.assertEqual(0, code)

    def test_an_undecided_dispatch_with_a_frozen_cursor_is_still_broken(self):
        """红线：游标冻结 + 没有决策仍然是 broken 且非零退出。

        这条与上一条只差游标年龄；把「空闲」从故障里分出来不等于放宽报警。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.cursor(minutes_ago=25)
            fixture.dispatch(minutes_ago=40, thread="github:425")
            report, code = self.report(fixture)
            self.assertEqual("broken", report["status"])
            self.assertIs(False, report["alive"])
            self.assertEqual("cursor_frozen", report["reason"])
            self.assertEqual(1, code)

    def test_the_grace_is_configurable_and_anchored(self):
        """实测健康期 trigger→decision 延迟 0.76–6.63 分钟（8 次样本）。

        默认 15 分钟 ≈ 上界两倍。阈值可调，但默认值有锚、不是拍的。
        过了宽限、游标又在前进 → idle（#584），不是 broken。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.cursor(minutes_ago=6)
            fixture.dispatch(minutes_ago=10, thread="github:425")
            self.assertEqual("unknown", self.report(fixture)[0]["status"])
            tightened, code = self.report(fixture, "--grace-minutes", "5")
            self.assertEqual("idle", tightened["status"])
            self.assertEqual(0, code)
            self.assertEqual(15, json.loads(self.probe(fixture).stdout)["grace_minutes"])

    def test_a_long_quiet_with_poller_moving_is_idle_not_dead(self):
        """很久没人派单 + 游标在前进 = 空闲，不是通道死。

        #421 里 GitHub 信号的原病是「没人说话」既可能坏了也可能没人派过单；
        #584 的病是反过来的误报：把「没有新事件」报成死。游标把两者分开。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=300)
            report, code = self.report(fixture)
            self.assertEqual("idle", report["status"])
            self.assertEqual("no_recent_decision", report["reason"])
            self.assertEqual(0, code)
            self.assertIn("空闲", self.plain(fixture))

    def test_a_fresh_accept_is_alive_even_though_nothing_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            report, _ = self.report(fixture)
            self.assertEqual("alive", report["status"])

    def test_an_empty_board_reports_unknown_not_a_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            report, code = self.report(fixture)
            self.assertEqual("unknown", report["status"])
            self.assertIsNone(report["last_ack_at"])
            self.assertIsNone(report["age_min"])
            self.assertEqual("never_dispatched", report["reason"])
            self.assertEqual(2, code)

    def test_non_dispatch_chatter_is_not_mistaken_for_a_dispatch(self):
        """owner 自己的关单评论没有 mention，不是派单，不该拿它判通道。"""
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.dispatch(minutes_ago=1, thread="github:418", addressed=None)
            report, _ = self.report(fixture)
            self.assertEqual("github:900", report["last_dispatch"]["thread"])
            self.assertEqual("alive", report["status"])

    def test_a_bot_mention_is_not_a_human_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.dispatch(minutes_ago=1, thread="github:500", human=0)
            report, _ = self.report(fixture)
            self.assertEqual("github:900", report["last_dispatch"]["thread"])

    def test_a_frozen_cursor_is_broken_even_when_the_last_dispatch_was_accepted(self):
        """决策年龄会落后于事实：12:51:40Z 冻结时最近一次 accept 是 09:47。

        只看决策会把它降级成 unknown/stale_success；游标冻结才是 broken 的证据。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=200)
            fixture.cursor(minutes_ago=22)
            report, code = self.report(fixture)
            self.assertEqual("broken", report["status"])
            self.assertEqual("cursor_frozen", report["reason"])
            self.assertEqual(1, code)

    def test_an_unreadable_cursor_is_unknown_not_broken(self):
        """没有游标就没有活信号：未知，不是猜。"""
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.clear_cursor()
            report, code = self.report(fixture)
            self.assertEqual("unknown", report["status"])
            self.assertIsNone(report["alive"])
            self.assertEqual("cursor_unavailable", report["reason"])
            self.assertEqual(2, code)

    def test_the_cursor_threshold_is_configurable(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.cursor(minutes_ago=10)
            self.assertEqual("alive", self.report(fixture)[0]["status"])
            tightened, code = self.report(fixture, "--cursor-minutes", "5")
            self.assertEqual("broken", tightened["status"])
            self.assertEqual("cursor_frozen", tightened["reason"])
            self.assertEqual(1, code)

    def test_the_cursor_threshold_follows_the_restarter(self):
        """#584 要求两个工具给同一个答案：探针默认跟随 DSH_RESTARTER_STALE。

        restarter 调到 40m，探针在 25m 就不该报 broken；显式覆盖仍然优先。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.cursor(minutes_ago=25)
            relaxed = dict(os.environ, DSH_RESTARTER_STALE="2400")
            report, code = self.report(fixture, env=relaxed)
            self.assertEqual("alive", report["status"])
            self.assertEqual(40, report["cursor_minutes"])
            self.assertEqual(0, code)
            explicit = dict(relaxed, ENGINETAILOR_DISPATCH_CURSOR_MINUTES="20")
            tightened, code = self.report(fixture, env=explicit)
            self.assertEqual("broken", tightened["status"])
            self.assertEqual(1, code)

    def plain(self, fixture: Fixture) -> str:
        return subprocess.run(["/bin/bash", str(SCRIPT), "--db", str(fixture.path)],
                              capture_output=True, text=True).stdout

    def test_the_contract_keys_the_owner_asked_for_are_always_present(self):
        """#425 要的是 {last_ack_at, age_min, alive}。三个键任何状态下都得在。

        #584 又加了游标三键；它们是判死的证据，所以任何状态下也必须可读。
        """
        with tempfile.TemporaryDirectory() as directory:
            for build in (lambda f: None,
                          lambda f: f.accept(minutes_ago=3),
                          lambda f: f.dispatch(minutes_ago=40),
                          lambda f: f.clear_cursor()):
                sub = Path(directory) / f"case{id(build)}"
                sub.mkdir()
                fixture = Fixture(sub)
                build(fixture)
                report, _ = self.report(fixture)
                for key in ("last_ack_at", "age_min", "alive", "cursor_at",
                            "cursor_age_min", "status", "reason"):
                    self.assertIn(key, report)


class RealIncidentReplayTests(unittest.TestCase):
    """用 2026-11-19 的真实时刻回放 #584 的两个现场（固定「此刻」）。"""

    def probe_at(self, fixture: Fixture, now: str):
        env = dict(os.environ, ENGINETAILOR_DISPATCH_NOW=str(epoch(now)))
        return subprocess.run(
            ["/bin/bash", str(SCRIPT), "--json", "--db", str(fixture.path)],
            capture_output=True, text=True, env=env)

    def test_1519Z_quiet_channel_is_idle_not_broken(self):
        """15:19:03Z：游标 6m、最近一次派单 55m 没有决策、最近 accept 60m。

        旧判据：broken/no_decision（退出码 1）——owner 因此重启了通道。
        正确判据：idle（退出码 0）。owner 引用的 `age=64m` 是他们几分钟后再跑
        探针时读到的决策年龄；差的是那 4 分钟，不改变结论。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            # 真实记录：github:582 的 accept 在 14:18:22.262Z；最近一次 mention 派单
            # （trigger 581, github:582）在 14:23:41Z 且没有决策；restarter 15:19:03Z
            # 读到 poll_age=6m。
            fixture.accept(minutes_ago=0, thread="github:582",
                           at="2026-11-19T14:18:22.262Z")
            fixture.dispatch(minutes_ago=0, thread="github:582",
                             at="2026-11-19T14:23:41.000Z")
            fixture.set_cursor("2026-11-19T15:13:03.000Z")
            result = self.probe_at(fixture, "2026-11-19T15:19:03Z")
            report = json.loads(result.stdout)
            self.assertEqual(0, result.returncode)
            self.assertEqual("idle", report["status"])
            self.assertEqual("no_decision", report["reason"])
            self.assertEqual(6, report["cursor_age_min"])
            self.assertEqual(60, report["age_min"])          # 决策年龄：次级信息
            self.assertEqual(55, report["last_dispatch"]["age_min"])

    def test_the_125140Z_freeze_is_broken(self):
        """12:51:40Z 冻结：22 分钟后（13:13:58Z）游标仍未前进。

        旧判据按决策年龄只给 unknown/stale_success（退出码 2）；
        游标冻结才是 broken（退出码 1）。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            # 真实记录：冻结前最近一次派单 trigger 562（09:32:46Z），
            # accept 在 09:47:28.876Z；游标停在 12:51:40Z。
            fixture.accept(minutes_ago=0, thread="github:576",
                           at="2026-11-19T09:47:28.876Z")
            fixture.dispatch(minutes_ago=0, thread="github:576",
                             at="2026-11-19T09:32:46.000Z")
            fixture.set_cursor("2026-11-19T12:51:40.000Z")
            result = self.probe_at(fixture, "2026-11-19T13:13:58Z")
            report = json.loads(result.stdout)
            self.assertEqual(1, result.returncode)
            self.assertEqual("broken", report["status"])
            self.assertEqual("cursor_frozen", report["reason"])
            self.assertEqual(22, report["cursor_age_min"])


class EnvironmentTests(unittest.TestCase):
    def test_a_missing_db_is_an_environment_error_not_a_dead_channel(self):
        """缺库 → 3，不是 1。

        把「我读不到」报成「通道死了」，就是 #421 那个病换一种形式：
        用一个看起来确定的结论盖住「其实不知道」。
        """
        result = subprocess.run(
            ["/bin/bash", str(SCRIPT), "--json", "--db", "/nonexistent/orchestrator.sqlite"],
            capture_output=True, text=True)
        self.assertEqual(3, result.returncode)
        self.assertIn("not found", result.stderr)
        self.assertEqual("", result.stdout.strip())


class ReadOnlyTests(unittest.TestCase):
    """只读是纪律：本脚本读的是**正在被编排进程使用的**库。"""

    def test_the_probe_does_not_modify_the_database(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=3)
            fixture.dispatch(minutes_ago=1)
            fixture.db.close()
            before = hashlib.sha256(fixture.path.read_bytes()).hexdigest()
            subprocess.run(["/bin/bash", str(SCRIPT), "--json", "--db", str(fixture.path)],
                           capture_output=True, text=True)
            self.assertEqual(before, hashlib.sha256(fixture.path.read_bytes()).hexdigest())

    def test_the_database_is_opened_read_only(self):
        source = SCRIPT.read_text()
        self.assertIn("mode=ro", source)
        for forbidden in ("insert ", "update ", "delete ", "drop "):
            self.assertNotIn(forbidden, source.lower(),
                             f"health probe must not contain {forbidden!r}")

    def test_the_probe_never_writes_to_github(self):
        """看得见不等于有权处置（同 scripts/dispatch_preflight.py）。"""
        source = SCRIPT.read_text()
        for forbidden in ("gh issue", "gh pr", "gh api"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
