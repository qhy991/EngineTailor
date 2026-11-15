"""#425 第 81 轮：派单通道心跳探针的回归测试。

每条用例自建一个与真库同 schema 的 fixture 库喂给 `--db`，**不碰真库、不碰网络**
—— 一条依赖「此刻通道恰好是什么状态」的测试，红起来的原因会和被测行为无关。

钉住的局面全部来自本轮取证里真实出现过的记录，不是想象的边界。
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "orchestrate" / "dispatch_health.sh"

# 与 ~/.dsh/state/<profile>/projects/<project>/orchestrator.sqlite 同构。
SCHEMA = """
CREATE TABLE trigger (id TEXT PRIMARY KEY, value TEXT NOT NULL, at TEXT NOT NULL);
CREATE TABLE decision (id TEXT PRIMARY KEY, thread TEXT NOT NULL, value TEXT NOT NULL);
"""


def iso(minutes_ago: int) -> str:
    """相对此刻的 UTC 时间戳，秒级 —— 真库里 trigger.at 就是这个精度。"""
    import datetime
    moment = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=minutes_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


class Fixture:
    """造一个编排库：派单 trigger + 可选的裁决 decision。"""

    def __init__(self, directory: Path):
        self.path = directory / "orchestrator.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self.n = 0

    def dispatch(self, minutes_ago: int, thread: str = "github:999",
                 addressed: str = "mention", human: int = 1) -> str:
        self.n += 1
        trigger_id = f"trig{self.n:04d}"
        self.db.execute(
            "insert into trigger (id, value, at) values (?,?,?)",
            (trigger_id, json.dumps({
                "id": trigger_id, "addressed": addressed, "human": human,
                "channel": {"thread": thread}, "at": iso(minutes_ago),
            }), iso(minutes_ago)))
        self.db.commit()
        return trigger_id

    def decide(self, trigger_id: str, kind: str, reason: str | None,
               minutes_ago: int, thread: str = "github:999") -> None:
        self.n += 1
        value = {"id": f"dec{self.n:04d}", "threadKey": thread,
                 "triggerIds": [trigger_id], "at": iso(minutes_ago), "kind": kind}
        if reason:
            value["reason"] = [{"code": reason}]
        self.db.execute("insert into decision (id, thread, value) values (?,?,?)",
                        (value["id"], thread, json.dumps(value)))
        self.db.commit()

    def accept(self, minutes_ago: int, thread: str = "github:900") -> None:
        """一次历史上的成功路由（给 last_ack_at 用）。"""
        trigger_id = self.dispatch(minutes_ago, thread=thread)
        self.decide(trigger_id, "accept", "explicitRouted", minutes_ago, thread=thread)


class HealthProbeTests(unittest.TestCase):
    def probe(self, fixture: Fixture, *arguments):
        return subprocess.run(
            ["/bin/bash", str(SCRIPT), "--json", "--db", str(fixture.path), *arguments],
            capture_output=True, text=True)

    def report(self, fixture: Fixture, *arguments):
        result = self.probe(fixture, *arguments)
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

    def test_an_undecided_dispatch_past_the_grace_is_broken(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.dispatch(minutes_ago=40, thread="github:425")
            report, code = self.report(fixture)
            self.assertEqual("broken", report["status"])
            self.assertEqual("no_decision", report["reason"])
            self.assertEqual(1, code)

    def test_the_grace_is_configurable_and_anchored(self):
        """实测健康期 trigger→decision 延迟 0.76–6.63 分钟（8 次样本）。

        默认 15 分钟 ≈ 上界两倍。阈值可调，但默认值有锚、不是拍的。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=315)
            fixture.dispatch(minutes_ago=10, thread="github:425")
            self.assertEqual("unknown", self.report(fixture)[0]["status"])
            tightened, code = self.report(fixture, "--grace-minutes", "5")
            self.assertEqual("broken", tightened["status"])
            self.assertEqual(1, code)
            self.assertEqual(15, json.loads(self.probe(fixture).stdout)["grace_minutes"])

    def test_a_long_quiet_with_no_dispatch_is_unknown_not_dead(self):
        """五小时没人派单 ≠ 通道死。没有锚的量写「未知」。

        这正是 #421 里 GitHub 信号的原病：「没人说话」既可能是坏了，
        也可能是根本没人派过单，而它分不出来。
        """
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.accept(minutes_ago=300)
            report, code = self.report(fixture)
            self.assertEqual("unknown", report["status"])
            self.assertIsNone(report["alive"])
            self.assertEqual(2, code)
            self.assertIn("未被测过", self.plain(fixture))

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

    def plain(self, fixture: Fixture) -> str:
        return subprocess.run(["/bin/bash", str(SCRIPT), "--db", str(fixture.path)],
                              capture_output=True, text=True).stdout

    def test_the_contract_keys_the_owner_asked_for_are_always_present(self):
        """#425 要的是 {last_ack_at, age_min, alive}。三个键任何状态下都得在。"""
        with tempfile.TemporaryDirectory() as directory:
            for build in (lambda f: None,
                          lambda f: f.accept(minutes_ago=3),
                          lambda f: f.dispatch(minutes_ago=40)):
                sub = Path(directory) / f"case{id(build)}"
                sub.mkdir()
                fixture = Fixture(sub)
                build(fixture)
                report, _ = self.report(fixture)
                for key in ("last_ack_at", "age_min", "alive"):
                    self.assertIn(key, report)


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
