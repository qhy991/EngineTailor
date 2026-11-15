"""#420 第 79 轮：派单前的只读预检 —— 给「轮次 issue 增生」加护栏。

**取证结论（见 `runs/dispatch-preflight-20261116/RESULT.md`）**：轮次 issue 不是
被任何东西「重开」的 —— 仓内没有任何创建 issue 的代码，唯一的 workflow 只跑
`pull_request_target` 且从不建单，今晚 7 条派单的作者全是 `type=User`。
它们是**人手一条一条开的重试探针**：派单没有失败信号，「没接单」和「正在做」
长得一模一样，所以每换一个猜测（mention 位置 / 模型 / 供应商 / 限流）就得新开
一条 issue 去试，而真正的约束是承接方从 14:18 起就不在了。**六次探针、零信息、
六条永久 open。**

所以护栏不是「禁止建单」（那是 owner 的权力），而是**在开单之前把通道死活变成
可观测的**，让探针根本不必要。本脚本只读、**不建单、不关单、不评论** ——
开不开单是判断，不是脚本的事（同 `experiments/board-triage-20261115/triage.py`）。

判据锚点：承接方历史上 **8 次接单全部在创建后 1–7 分钟内**（#370 +3、#373 +1、
#378 +1、#383 +5、#389 +4、#392 +1、#402 +2、#411 +7）。默认阈值取 15 分钟
≈ 实测上界的两倍。**这个数有锚，不是拍的**；样本 8 条也如实写在这里。

用法
    python scripts/dispatch_preflight.py --round 79     # 开第 79 轮之前先跑
    python scripts/dispatch_preflight.py --json
退出码
    0 = 可以开单    1 = 先别开（同轮已有 / 通道死）
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

GH = "/opt/homebrew/bin/gh"
REPO = "qhy991/EngineTailor-internal"
AGENT = "Open-Cake"

# 实测接单上界 7 分钟（8 次样本）；取两倍做余量。
ACK_SLA = timedelta(minutes=15)
ACK_SAMPLES = "8 次接单实测 1–7 分钟（#370/#373/#378/#383/#389/#392/#402/#411）"

# 只有**最近**的派单能说明通道现在的死活。板上还躺着一批几天前就 open 的单，
# 它们提到了承接方但不是「等接单」—— 把它们算进来会让 CHANNEL-DOWN 永远为真，
# 护栏就从信号退化成噪声。
PENDING_WINDOW = timedelta(hours=24)


def when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def round_of(title: str) -> int | None:
    """从标题里取轮次号。owner 关单时的原话就是「避免同一轮次两条并列」。"""
    found = re.search(r"第\s*(\d{1,4})\s*轮", title or "")
    return int(found.group(1)) if found else None


def is_dispatch(issue: dict, agent: str) -> bool:
    """派单 = 任何地方点了承接方的名。

    #414 的正文里没有 mention（owner 事后补在评论里），所以只看正文会漏掉它。
    """
    haystack = [issue.get("title") or "", issue.get("body") or ""]
    haystack += [c.get("body") or "" for c in issue.get("comments", [])]
    return any(f"@{agent}".casefold() in text.casefold() for text in haystack)


def acked_at(issue: dict, agent: str) -> datetime | None:
    """承接方在本单上说过话的最早时间。说过＝接了，没说过＝没接。"""
    stamps = [when(c["createdAt"]) for c in issue.get("comments", [])
              if c.get("author", {}).get("login") == agent]
    return min(stamps) if stamps else None


def analyze(issues: list[dict], agent: str, now: datetime,
            sla: timedelta = ACK_SLA, want_round: int | None = None,
            window: timedelta = PENDING_WINDOW) -> dict:
    """纯函数：给定板子快照，回答「现在该不该开这一单」。

    不碰网络，所以测试里可以用 fixture 把每种局面都摆出来。
    """
    dispatches = [i for i in issues if is_dispatch(i, agent)]

    activity = [when(c["createdAt"]) for i in issues for c in i.get("comments", [])
                if c.get("author", {}).get("login") == agent]
    last_seen = max(activity) if activity else None
    silent = (now - last_seen) if last_seen else None

    unacked = []
    for issue in dispatches:
        if issue.get("state", "OPEN").upper() != "OPEN":
            continue
        if acked_at(issue, agent) is not None:
            continue
        age = now - when(issue["createdAt"])
        if sla <= age <= window:
            unacked.append({"number": issue["number"], "title": issue.get("title", ""),
                            "round": round_of(issue.get("title", "")),
                            "age_minutes": round(age.total_seconds() / 60)})
    unacked.sort(key=lambda row: row["number"])

    same_round = [row for row in unacked if want_round is not None
                  and row["round"] == want_round]
    # 同轮次的 open 单即使已接单也算重复 —— owner 要避免的是「两条并列」。
    if want_round is not None:
        for issue in dispatches:
            if (issue.get("state", "OPEN").upper() == "OPEN"
                    and round_of(issue.get("title", "")) == want_round
                    and not any(row["number"] == issue["number"] for row in same_round)):
                same_round.append({"number": issue["number"],
                                   "title": issue.get("title", ""),
                                   "round": want_round,
                                   "age_minutes": round(
                                       (now - when(issue["createdAt"])).total_seconds() / 60)})
        same_round.sort(key=lambda row: row["number"])

    # silent 为 None＝样本里从没见过承接方发言。那不是「正常」，那是最死的一种：
    # 配上「有超时未接的派单」就足以判死。此时静默时长**未知**，不编一个数出来。
    channel_down = bool(unacked) and (silent is None or silent >= sla)

    if same_round:
        verdict = "DUPLICATE"
    elif channel_down:
        verdict = "CHANNEL-DOWN"
    else:
        verdict = "CLEAR"

    return {
        "agent": agent,
        "verdict": verdict,
        # 独立于 verdict 暴露：同轮重复与通道死可以同时成立，而「去已有单上评论」
        # 在通道死的时候同样不会被接 —— 只报其中一个就是漏掉另一半。
        "channel_down": channel_down,
        "last_agent_activity": last_seen.isoformat() if last_seen else None,
        "silent_minutes": round(silent.total_seconds() / 60) if silent else None,
        "sla_minutes": round(sla.total_seconds() / 60),
        "sla_anchor": ACK_SAMPLES,
        "unacked_open_dispatches": unacked,
        "pending_window_hours": round(window.total_seconds() / 3600),
        "same_round_open": same_round,
        "want_round": want_round,
    }


def advise(report: dict) -> list[str]:
    """把判定翻成「下一步敲什么」。每一条都指向已有的单，不指向新开一条。"""
    lines = []
    if report["same_round_open"]:
        rows = report["same_round_open"]
        lines.append(f"第 {report['want_round']} 轮已经有 open 单："
                     + "、".join(f"#{row['number']}" for row in rows))
        lines.append("不要再开一条。要补充指令就评论在已有那条上：")
        lines.append(f"  {GH} issue comment {rows[0]['number']} --repo {REPO} --body '<指令>'")
    if report["channel_down"]:
        if lines:
            lines.append("")
        silent = (f"已静默 {report['silent_minutes']} 分钟"
                  if report["silent_minutes"] is not None
                  else "静默时长未知（样本内从未见过它发言）")
        lines.append(f"而且：承接方 @{report['agent']} {silent}"
                     f"（阈值 {report['sla_minutes']}，锚点：{report['sla_anchor']}）。")
        lines.append("未接单的 open 派单："
                     + "、".join(f"#{row['number']}({row['age_minutes']}m)"
                                 for row in report["unacked_open_dispatches"]))
        lines.append("**问题不在 issue 上 —— 再开一条、或往已有那条上评论，都不会被接。**")
        lines.append("先确认执行器活着；活过来之后在已有的单上评论重派即可。")
    if not lines:
        lines.append("通道正常、无同轮重复 —— 可以开单。")
    return lines


def fetch(repo: str, limit: int) -> list[dict]:
    """两次 gh 调用：一次拿 open 单，一次拿最近评论（按 issue 号归并）。"""
    listing = subprocess.run(
        [GH, "issue", "list", "--repo", repo, "--state", "open", "--limit", str(limit),
         "--json", "number,title,body,createdAt,state"],
        capture_output=True, text=True, timeout=180)
    if listing.returncode != 0:
        raise SystemExit(f"gh issue list 失败：{listing.stderr.strip()[:300]}")
    issues = {row["number"]: {**row, "comments": []} for row in json.loads(listing.stdout)}

    comments = subprocess.run(
        [GH, "api", f"repos/{repo}/issues/comments?per_page=100&sort=created&direction=desc"],
        capture_output=True, text=True, timeout=180)
    if comments.returncode != 0:
        raise SystemExit(f"gh api issues/comments 失败：{comments.stderr.strip()[:300]}")
    for row in json.loads(comments.stdout):
        number = int(str(row.get("issue_url", "")).rsplit("/", 1)[-1] or 0)
        if number in issues:
            issues[number]["comments"].append({
                "author": {"login": row.get("user", {}).get("login")},
                "createdAt": row.get("created_at"),
                "body": row.get("body") or "",
            })
    return list(issues.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="派单前只读预检（不建单、不关单、不评论）")
    parser.add_argument("--round", type=int, default=None, help="打算开的轮次号")
    parser.add_argument("--agent", default=AGENT)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--sla-minutes", type=int, default=round(ACK_SLA.total_seconds() / 60))
    parser.add_argument("--window-hours", type=int,
                        default=round(PENDING_WINDOW.total_seconds() / 3600),
                        help="多久以内的派单才算「等接单」（更早的是积压，不是信号）")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = analyze(fetch(args.repo, args.limit), args.agent,
                     datetime.now(timezone.utc),
                     timedelta(minutes=args.sla_minutes), args.round,
                     timedelta(hours=args.window_hours))
    report["advice"] = advise(report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"承接方 : @{report['agent']}")
        print(f"最后活动: {report['last_agent_activity'] or '（样本内无）'}"
              + (f"（静默 {report['silent_minutes']} 分钟）" if report["silent_minutes"] else ""))
        print(f"判定   : {report['verdict']}")
        print()
        for line in report["advice"]:
            print(line)
    return 0 if report["verdict"] == "CLEAR" else 1


if __name__ == "__main__":
    sys.exit(main())
