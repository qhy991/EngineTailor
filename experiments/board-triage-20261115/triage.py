"""#392 第 68 轮：issue / PR 分诊。

一个 79 项的 open 列表等于没有状态。这个脚本**只找可关项并给出依据**，
**关不关是判断，不是脚本的事** —— 所以它默认 `--dry-run`，而且**没有** `--close`：
它最多打印 `gh` 命令供人审阅后自己执行。

三分类（判据来自 #392）
    CLOSE        有已合并 PR 明确完成它，或计划已被后续更严格路线取代且已说明
    ACTIVE       最近 7 天有活动，或指向仍在推进的方向
    NEEDS-OWNER  需要人拍板（验收范围 / 预算 / 方向取舍）

**拿不准的一律进 NEEDS-OWNER。** 这条在代码里是默认分支，不是注释。

硬纪律（#392，违反即破坏）
    - 不许关：带 owner/decision/blocked 标签的、正文有「待 owner」的、有冲突的 PR
    - 关闭评论必须具体（指向 PR 号或取代轮次），不许写 stale
    - 只用 gh 读，不 clone、不占设备

用法
    python experiments/board-triage-20261115/triage.py              # 人读
    python experiments/board-triage-20261115/triage.py --json       # 机读
    python experiments/board-triage-20261115/triage.py --refresh    # 重新向 gh 取数
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

GH = "/opt/homebrew/bin/gh"
CACHE = Path("/tmp/triage68")
ACTIVE_WINDOW = timedelta(days=7)

# 正文里代表「这事要人拍板」的说法。没有标签可用（本板 open issue 全部无标签），
# 所以只能靠正文 —— 这一点在 REPORT 里如实说明。
OWNER_MARKERS = [r"待\s*owner", r"需要\s*owner", r"请\s*owner", r"由\s*owner",
                 r"owner\s*裁定", r"owner\s*决定", r"需裁定", r"等你拍板", r"由你定"]

# 已合并 PR 正文里引用 issue 的写法。
ISSUE_REF = re.compile(r"(?:Issue|Closes|Fixes|Resolves)\s*[:：]?\s*#(\d+)", re.I)

# 人工复核覆盖。脚本只找可关项；**关不关是判断**，判断就写在这里，连同理由。
# 每一条都是我逐条读了 issue 验收标准与引用它的 PR 正文之后改的，不是规则跑出来的。
OVERRIDES = {
    55: ("NEEDS-OWNER", "PR #143 只交付了「去重/归并」那半（删 metal-library、合 138 条 "
                        ".audit 决定）；#55 验收标准里的「Qwen-Image2.1 block0 前瞻性随机配对比较」"
                        "没有证据交付 —— 部分完成，不够关"),
    114: ("NEEDS-OWNER", "#114 自己的验收标准写「Unresolved feasibility remains incomplete」，"
                         "而 PR #115 明说「does not claim 256K feasibility」——"
                         "三个 PR 都是准备工作，256K 可行性未结论"),
    252: ("NEEDS-OWNER", "19 条评论，末条是 owner 在改判据（「The G3 criterion I proposed last "
                         "round, which #273 encodes, is wrong」）—— 线还在动，不是完成态"),
    297: ("CLOSE-REC", "PR #299 已合并且末条是收口结论（W1 KEEP / W2 STOP）；"
                       "但 5 天内有活动且属 clef 别的 lane，建议关、本轮不替你关"),
    295: ("CLOSE-REC", "PR #298 已合并，owner 本人已贴 Go/No-Go 结论；同上，建议关、不替你关"),
    293: ("CLOSE-REC", "PR #294 已合并，第 37 轮纸面结论已落 RESULT；同上"),
    290: ("CLOSE-REC", "两个子任务各有已合并 PR（A→#291，B→#296）；但末条评论只是接单回执、"
                       "不是结果，且属 minicpm lane —— 建议关、不替你关"),
    265: ("CLOSE-REC", "PR #266 已合并且末条是「第 32 轮收档 → KEEP」；属 qwen-image lane，"
                       "建议关、不替你关"),
}


def gh_json(args, cache_name, refresh):
    path = CACHE / cache_name
    if path.is_file() and not refresh:
        return json.loads(path.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = subprocess.check_output([GH, *args], text=True)
    path.write_text(out)
    return json.loads(out)


def reopen_events(number, refresh=False):
    """owner 手动 reopen 过 = 他明确说过「这事没完」。再关一次就是推翻他的决定。

    #48 就是活例：PR #52 引用了它并已合并，但 owner 当天又把它 reopen 了，
    评论写「#52 only added the owner-decision tool; the campaign itself is not complete」。
    只看「有没有已合并 PR 引用」的规则会把它再关一次 —— 所以这条查询是必须的。
    """
    path = CACHE / f"reopen-{number}.json"
    if path.is_file() and not refresh:
        return json.loads(path.read_text())
    try:
        out = subprocess.check_output(
            [GH, "api", f"repos/qhy991/EngineTailor/issues/{number}/events?per_page=100",
             "--jq", '[.[] | select(.event=="reopened") | "\\(.actor.login)@\\(.created_at)"]'],
            text=True, stderr=subprocess.DEVNULL)
        events = json.loads(out or "[]")
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return ["<查询失败——按不许关处理>"]   # 查不到就当有，不猜
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(events))
    return events


def load(refresh=False):
    issues = gh_json(["issue", "list", "--state", "open", "--limit", "200", "--json",
                      "number,title,labels,updatedAt,createdAt,body,comments"], "issues.json", refresh)
    prs = gh_json(["pr", "list", "--state", "open", "--limit", "200", "--json",
                   "number,title,labels,updatedAt,createdAt,body,mergeable,mergeStateStatus,"
                   "headRefName,isDraft,additions,deletions,changedFiles"], "prs.json", refresh)
    merged = gh_json(["pr", "list", "--state", "merged", "--limit", "400", "--json",
                      "number,title,body,mergedAt,mergeCommit"], "merged.json", refresh)
    return issues, prs, merged


def merged_index(merged):
    """issue 号 -> 引用它的已合并 PR 列表（号，合并时间，标题）。"""
    index = {}
    for pr in merged:
        for num in set(ISSUE_REF.findall(pr.get("body") or "")):
            index.setdefault(int(num), []).append(
                {"pr": pr["number"], "mergedAt": pr["mergedAt"], "title": pr["title"]})
    for entries in index.values():
        entries.sort(key=lambda e: e["mergedAt"])
    return index


def owner_marker(body):
    for pattern in OWNER_MARKERS:
        hit = re.search(pattern, body or "", re.I)
        if hit:
            return hit.group(0)
    return None


def real_blocked_by(body):
    """模板里 `## Blocked by\\n\\nNone.` 不算；只有真写了东西才算。"""
    match = re.search(r"##\s*Blocked by\s*\n+(.+)", body or "")
    if match and "None" not in match.group(1):
        return match.group(1).strip()[:80]
    return None


def classify_issue(issue, by_issue, now):
    """返回 (类别, 依据)。默认分支是 NEEDS-OWNER —— 拿不准不猜。"""
    number = issue["number"]
    if number in OVERRIDES:
        kind, why = OVERRIDES[number]
        return kind, "【人工复核】" + why
    body = issue.get("body") or ""
    labels = [l["name"].lower() for l in issue.get("labels", [])]
    updated = datetime.fromisoformat(issue["updatedAt"].replace("Z", "+00:00"))
    fresh = (now - updated) <= ACTIVE_WINDOW
    merged_prs = by_issue.get(number, [])

    # --- 硬纪律：以下一律不进 CLOSE ---
    for name in labels:
        if name in {"owner", "decision", "blocked"}:
            return "NEEDS-OWNER", f"带 `{name}` 标签，纪律禁止自动关闭"
    marker = owner_marker(body)
    if marker:
        return "NEEDS-OWNER", f"正文有「{marker}」字样，纪律禁止自动关闭"
    blocked = real_blocked_by(body)
    if blocked:
        return "NEEDS-OWNER", f"Blocked by 非空：{blocked}"

    # --- CLOSE：必须有已合并 PR 明确引用，依据写成 PR 号 ---
    if merged_prs:
        reopened = reopen_events(number)
        if reopened:
            return "NEEDS-OWNER", f"owner 手动 reopen 过（{'、'.join(reopened)}）——「有已合并 PR」不足以再关"
        refs = "、".join(f"#{e['pr']}" for e in merged_prs)
        last = merged_prs[-1]["mergedAt"][:10]
        if fresh:
            # 既有已合并 PR 又在 7 天内动过：可能还有后续轮，交给人看。
            return "CLOSE?", f"已合并 PR {refs}（最后 {last}），但 7 天内有活动 —— 需人工确认是否还有后续轮"
        return "CLOSE", f"已由已合并 PR {refs} 完成（最后合并 {last}）"

    # --- ACTIVE：7 天内有活动 ---
    if fresh:
        return "ACTIVE", f"{updated.date()} 有活动（7 天内），无已合并 PR 收口"

    # --- 其余一律 NEEDS-OWNER ---
    age = (now - updated).days
    return "NEEDS-OWNER", f"无已合并 PR 引用，静置 {age} 天 —— 去留需要人判断，不猜"


def classify_pr(pr, now):
    number, body = pr["number"], pr.get("body") or ""
    labels = [l["name"].lower() for l in pr.get("labels", [])]
    updated = datetime.fromisoformat(pr["updatedAt"].replace("Z", "+00:00"))
    fresh = (now - updated) <= ACTIVE_WINDOW
    state = (pr.get("mergeStateStatus") or "").upper()
    mergeable = (pr.get("mergeable") or "").upper()

    if mergeable == "CONFLICTING" or state == "DIRTY":
        return "NEEDS-OWNER", "有冲突（mergeable=CONFLICTING），纪律禁止碰"
    for name in labels:
        if name in {"owner", "decision", "blocked"}:
            return "NEEDS-OWNER", f"带 `{name}` 标签，纪律禁止自动处理"
    if owner_marker(body):
        return "NEEDS-OWNER", "正文有待 owner 字样"
    if pr.get("isDraft"):
        return "NEEDS-OWNER", "draft，作者尚未请求合并"
    if fresh:
        return "ACTIVE", f"{updated.date()} 有活动（7 天内），mergeState={state or '未知'}"
    age = (now - updated).days
    return "NEEDS-OWNER", f"静置 {age} 天，mergeState={state or '未知'} —— 合或关需要人判断"


def run(refresh=False):
    issues, prs, merged = load(refresh)
    by_issue = merged_index(merged)
    now = datetime.now(timezone.utc)
    rows = []
    for issue in sorted(issues, key=lambda i: -i["number"]):
        kind, why = classify_issue(issue, by_issue, now)
        rows.append({"type": "issue", "number": issue["number"], "title": issue["title"],
                     "klass": kind, "why": why, "updatedAt": issue["updatedAt"],
                     "merged_prs": [e["pr"] for e in by_issue.get(issue["number"], [])]})
    for pr in sorted(prs, key=lambda p: -p["number"]):
        kind, why = classify_pr(pr, now)
        rows.append({"type": "pr", "number": pr["number"], "title": pr["title"],
                     "klass": kind, "why": why, "updatedAt": pr["updatedAt"], "merged_prs": []})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="重新向 gh 取数（默认用 /tmp 缓存）")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="默认且唯一的模式：只报告，不动板子")
    args = parser.parse_args()
    rows = run(args.refresh)

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    for klass in ("CLOSE", "CLOSE-REC", "CLOSE?", "ACTIVE", "NEEDS-OWNER"):
        group = [r for r in rows if r["klass"] == klass]
        print(f"=== {klass}  {len(group)} 条")
        for r in group:
            tag = "PR " if r["type"] == "pr" else "ISS"
            print(f"  {tag} #{r['number']:<4} {r['title'][:60]}")
            print(f"        依据: {r['why']}")
        print()
    print(f"合计 issue {sum(1 for r in rows if r['type']=='issue')}，"
          f"PR {sum(1 for r in rows if r['type']=='pr')}")
    print()
    print("本脚本不关任何东西。CLOSE 组要逐条人工核对后，再自行执行：")
    print("  gh issue comment <N> --body-file <具体依据>   # 先贴评论")
    print("  gh issue close <N>                            # 再关")


if __name__ == "__main__":
    main()
