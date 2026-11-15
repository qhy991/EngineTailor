"""#420 第 79 轮：派单预检的回归测试。

全部用 fixture 喂纯函数 `analyze()`，**不碰网络** —— 一条依赖 GitHub 可达性的
测试，红起来的原因会和被测行为无关（第 67/75 轮各吃过一次无效红证的亏）。

每条测试钉的都是取证里真实出现过的局面，而不是想象出来的边界。
"""
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "dispatch_preflight", ROOT / "scripts" / "dispatch_preflight.py")
preflight = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preflight)

NOW = datetime(2026, 11, 15, 18, 30, tzinfo=timezone.utc)
AGENT = "Open-Cake"
OWNER = "qhy991"


def stamp(**delta) -> str:
    return (NOW - timedelta(**delta)).isoformat().replace("+00:00", "Z")


def issue(number, title, *, minutes_ago=60, body="", comments=(), state="OPEN"):
    return {"number": number, "title": title, "state": state,
            "createdAt": stamp(minutes=minutes_ago), "body": body,
            "comments": [{"author": {"login": login}, "createdAt": at, "body": text}
                         for login, at, text in comments]}


def dispatch(number, title, *, minutes_ago=60, acked_after=None, state="OPEN"):
    """一条点名承接方的派单；acked_after 给出接单发生在创建后几分钟。"""
    comments = []
    if acked_after is not None:
        comments.append((AGENT, stamp(minutes=minutes_ago - acked_after), "收到"))
    return issue(number, title, minutes_ago=minutes_ago,
                 body=f"@{AGENT} 请继续推进。", comments=comments, state=state)


class RoundParsingTests(unittest.TestCase):
    def test_round_number_comes_from_the_title(self):
        self.assertEqual(79, preflight.round_of("第 79 轮：给轮次 issue 增生加护栏"))
        self.assertEqual(74, preflight.round_of("第 74 轮：继续推进（仓库迁移后首单）"))

    def test_a_title_without_a_round_is_not_invented(self):
        self.assertIsNone(preflight.round_of("旧仓库名必须一直空着"))
        self.assertIsNone(preflight.round_of(""))


class DispatchDetectionTests(unittest.TestCase):
    def test_a_mention_only_in_a_comment_still_counts(self):
        """#414 的正文里没有 mention —— owner 事后补在评论里。

        只看正文会把它漏成「不是派单」，于是今晚最该被发现的那条反而不在列表里。
        """
        row = issue(414, "第 75 轮：继续推进（模型超时后重派）",
                    body="第 74 轮因执行器模型请求超时中断，已停止。",
                    comments=[(OWNER, stamp(minutes=55), f"@{AGENT} 请接单")])
        self.assertTrue(preflight.is_dispatch(row, AGENT))

    def test_an_issue_that_never_names_the_agent_is_not_a_dispatch(self):
        row = issue(404, "旧仓库名必须一直空着", body="记一笔，别被占用。")
        self.assertFalse(preflight.is_dispatch(row, AGENT))


class ChannelLivenessTests(unittest.TestCase):
    def test_a_live_channel_with_nothing_pending_is_cleared(self):
        rows = [dispatch(402, "第 72 轮：继续推进", minutes_ago=10, acked_after=2)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertEqual("CLEAR", report["verdict"])
        self.assertFalse(report["channel_down"])

    def test_tonights_shape_is_reported_as_channel_down(self):
        """今晚的真实局面：承接方 14:18 之后再没说过话，派单一条接一条没人接。"""
        rows = [
            dispatch(411, "第 74 轮：继续推进", minutes_ago=263, acked_after=7),
            dispatch(414, "第 75 轮：继续推进（模型超时后重派）", minutes_ago=90),
            dispatch(416, "第 76 轮：换模型后继续推进", minutes_ago=71),
            dispatch(418, "第 78 轮：限流恢复后继续推进", minutes_ago=58),
        ]
        report = preflight.analyze(rows, AGENT, NOW, want_round=79)
        self.assertEqual("CHANNEL-DOWN", report["verdict"])
        self.assertTrue(report["channel_down"])
        self.assertEqual([414, 416, 418],
                         [row["number"] for row in report["unacked_open_dispatches"]])
        advice = "\n".join(preflight.advise(report))
        self.assertIn("问题不在 issue 上", advice)

    def test_a_dispatch_still_inside_the_sla_is_not_yet_late(self):
        """接单实测 1–7 分钟。2 分钟就报警会把护栏变成狼来了。"""
        rows = [dispatch(421, "第 80 轮：继续推进", minutes_ago=2)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=81)
        self.assertEqual([], report["unacked_open_dispatches"])
        self.assertFalse(report["channel_down"])
        self.assertEqual("CLEAR", report["verdict"])

    def test_never_having_spoken_is_the_deadest_case_not_the_clearest(self):
        """样本里从没见过承接方发言 + 有超时未接的派单 = 判死。

        第一版把 silent=None 当成「正常」，等于把最死的局面报成全清。
        静默时长此时**未知**，按纪律写「未知」，不编一个数。
        """
        rows = [dispatch(416, "第 76 轮：换模型后继续推进", minutes_ago=71)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertTrue(report["channel_down"])
        self.assertIsNone(report["silent_minutes"])
        self.assertIn("未知", "\n".join(preflight.advise(report)))

    def test_an_acked_dispatch_is_never_pending(self):
        rows = [dispatch(411, "第 74 轮：继续推进", minutes_ago=263, acked_after=7)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertEqual([], report["unacked_open_dispatches"])

    def test_old_backlog_does_not_masquerade_as_a_pending_dispatch(self):
        """板上躺着几天前就 open 的单，它们提到承接方但不是「等接单」。

        不设窗口的话 CHANNEL-DOWN 永远为真，护栏从信号退化成噪声 —— 这是本轮
        在真板子上跑出来的第一版的实际缺陷（#211/#229/… 被列成「未接单」）。
        """
        rows = [
            dispatch(211, "老单：某个方向", minutes_ago=12300),
            dispatch(229, "老单：另一个方向", minutes_ago=11140),
            dispatch(402, "第 72 轮：继续推进", minutes_ago=10, acked_after=2),
        ]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertEqual([], report["unacked_open_dispatches"])
        self.assertEqual("CLEAR", report["verdict"])

    def test_a_closed_dispatch_is_not_pending(self):
        rows = [dispatch(415, "第 75 轮：继续推进", minutes_ago=90, state="CLOSED")]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertEqual([], report["unacked_open_dispatches"])


class DuplicateRoundTests(unittest.TestCase):
    def test_an_open_issue_for_the_same_round_is_a_duplicate(self):
        """owner 关这些单时的原话就是「避免同一轮次两条并列」。"""
        rows = [dispatch(414, "第 75 轮：继续推进（模型超时后重派）",
                         minutes_ago=90, acked_after=3)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=75)
        self.assertEqual("DUPLICATE", report["verdict"])
        self.assertEqual([414], [row["number"] for row in report["same_round_open"]])
        advice = "\n".join(preflight.advise(report))
        self.assertIn("issue comment 414", advice)
        self.assertIn("不要再开一条", advice)

    def test_a_duplicate_is_reported_even_when_it_was_acked(self):
        """接了单也还是两条并列 —— 重复判的是「同轮几条」，不是「接没接」。"""
        rows = [dispatch(414, "第 75 轮：继续推进", minutes_ago=30, acked_after=3)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=75)
        self.assertEqual([414], [row["number"] for row in report["same_round_open"]])

    def test_a_different_round_is_not_a_duplicate(self):
        rows = [dispatch(414, "第 75 轮：继续推进", minutes_ago=30, acked_after=3)]
        report = preflight.analyze(rows, AGENT, NOW, want_round=80)
        self.assertEqual([], report["same_round_open"])

    def test_a_dead_channel_is_still_announced_under_a_duplicate(self):
        """两件事可以同时成立。只报重复，就等于建议「去 #N 评论」——

        而通道死的时候那条评论同样不会被接。漏掉这一半就是答错。
        """
        rows = [
            dispatch(414, "第 75 轮：继续推进", minutes_ago=90),
            dispatch(416, "第 76 轮：换模型后继续推进", minutes_ago=71),
        ]
        report = preflight.analyze(rows, AGENT, NOW, want_round=75)
        self.assertEqual("DUPLICATE", report["verdict"])
        self.assertTrue(report["channel_down"])
        advice = "\n".join(preflight.advise(report))
        self.assertIn("issue comment 414", advice)
        self.assertIn("都不会被接", advice)


class ReadOnlyTests(unittest.TestCase):
    def test_the_tool_cannot_create_close_or_comment(self):
        """开不开单是判断，不是脚本的事（同 triage.py 的纪律）。

        这条不是风格检查：一个能自己建单的「防增生」工具就是增生的新来源。
        """
        source = (ROOT / "scripts" / "dispatch_preflight.py").read_text()
        invocations = [line.strip() for line in source.splitlines()
                       if '"issue"' in line or "'issue'" in line]
        for line in invocations:
            self.assertNotIn('"create"', line, line)
            self.assertNotIn('"close"', line, line)
            self.assertNotIn('"comment"', line, line)
        # 唯一允许出现的 gh 子命令是只读的 list / api GET
        self.assertIn('[GH, "issue", "list"', source)


if __name__ == "__main__":
    unittest.main()
