"""Render the #392 full board table into REPORT.md's §6 (one line per item).

Reads the triage classification and emits the complete 80-issue + 17-PR table.
The narrative sections of REPORT.md are written by hand; this fills the ledger.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRIAGE = HERE / "triage.py"

# 每条 NEEDS-OWNER 要「需要什么决定」。按组给，组内逐条列号。
# 组的划分来自 issue 自己的标题/正文，不是我编的方向。
DECISION_GROUPS = [
    ("A. qwen-image / apxinf-metal 早期轮单",
     [207, 204, 203, 201, 195, 192, 186, 184, 182, 180, 179, 169, 168, 167, 166, 164, 210, 43, 27],
     "该 lane 现在跑到第 41/42 轮（#305/#306 仍 ACTIVE）。这些是第 4–15 轮及其派单执行单，"
     "大多已被后续轮取代但**没有一条写明被谁取代** —— 需要你定：**是否按「轮次已推进」整组关闭**，"
     "还是逐条要求补取代说明。"),
    ("B. 长跑 campaign 单（早已停机）",
     [34, 48, 51, 72, 70],
     "都是 10–24 小时 campaign 的发起单，最后活动在 10 月中。**需要你定：标成「未完成/已终止」并关，"
     "还是仍要续跑**。#48 你本人 reopen 过（「the campaign itself is not complete」），"
     "所以这组我一条都没动。"),
    ("C. Q4 机制对照线",
     [54, 55, 56, 57],
     "#55 的验收标准要求「Qwen-Image2.1 block0 前瞻性随机配对比较」，PR #143 只交付了去重/归并那半。"
     "**需要你定：这条线还做不做** —— 要做则 #55 未完成不能关；不做则四条一起标记终止。"),
    ("D. Clef 影像 / vision tower",
     [90, 104, 98, 102, 107],
     "对应 PR #93 / #106 / #103 都还开着（#93、#106 可合但 CI 红；#103 有冲突）。"
     "**需要你定：vision 这条线是继续合还是封存**。"),
    ("E. 基础设施缺陷",
     [149, 153, 154, 148, 145],
     "#153 是 #152 关闭时**明确拆出来的独立缺陷**（same-slug redispatch 复用 HEAD 超前的 worktree），"
     "至今无 PR。**需要你定：是否还修**，以及 PR #150（可合，CI 红）合不合。"),
    ("F. TTS / ASR 归档线",
     [20, 26, 53, 77],
     "对应 PR #21 / #40 / #71 / #85 都开着且多数有冲突。"
     "**需要你定：这几条归档 PR 是合、是关、还是重做**。"),
    ("G. 需要你拍板方向的活口",
     [392, 252, 232, 211, 208, 114],
     "#252 你上次在改 G3 判据（「the G3 criterion I proposed last round is wrong」），线还在动；"
     "#114 自己的验收标准写着 256K 可行性未结论；#232/#208/#211 是方向单。"
     "**这组每条都要你给方向，不是关不关的问题**。"),
]

PR_NOTE = ("17 个 open PR **一个都没动**（纪律：有冲突的不许碰）。"
           "9 个 CONFLICTING、8 个 MERGEABLE 但 CI 红（本仓 CI 红是计费问题，不是代码问题）。")


def load_rows():
    out = subprocess.check_output([sys.executable, str(TRIAGE), "--json"], text=True)
    return json.loads(out)


def main():
    rows = load_rows()
    decided = {}
    for title, numbers, text in DECISION_GROUPS:
        for n in numbers:
            decided[n] = (title, text)

    order = {"CLOSE": 0, "CLOSE-REC": 1, "ACTIVE": 2, "NEEDS-OWNER": 3}
    print("| # | 标题（前 60 字） | 分类 | 依据 |")
    print("|---|---|---|---|")
    for row in sorted(rows, key=lambda r: (r["type"] != "issue", order.get(r["klass"], 9), -r["number"])):
        tag = "PR " if row["type"] == "pr" else ""
        title = row["title"][:60].replace("|", "\\|")
        why = row["why"].replace("|", "\\|")
        group = decided.get(row["number"])
        if group and row["klass"] == "NEEDS-OWNER":
            why += f"｜决定组 **{group[0][0]}**"
        print(f"| {tag}#{row['number']} | {title} | **{row['klass']}** | {why} |")

    print()
    print("## 需要什么决定（NEEDS-OWNER 分组）")
    print()
    for title, numbers, text in DECISION_GROUPS:
        present = [n for n in numbers if any(r["number"] == n and r["klass"] == "NEEDS-OWNER"
                                             and r["type"] == "issue" for r in rows)]
        print(f"### {title}")
        print(f"**{len(present)} 条**：{'、'.join('#%d' % n for n in sorted(present, reverse=True))}")
        print()
        print(text)
        print()
    print("### PR")
    print(PR_NOTE)


if __name__ == "__main__":
    main()
