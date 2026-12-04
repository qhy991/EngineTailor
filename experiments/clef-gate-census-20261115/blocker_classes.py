"""把 gate_census.py 的普查结果，分成 owner 做决定真正要分开看的三类。

owner 要决定的是「78.125% 能不能从 opt-in 变正式验收」。
对这个决定有用的不是「一共 46 条被拦」，而是：

  A 类 —— 恢复 DATA_ROOT 且 27 份受信证据齐了，就自动解除；
  B 类 —— 在 DATA_ROOT 下，但**不在 BINDINGS 里**：就算把受信证据全恢复，
          这些文件仍然要另外造，而且**没有哈希可以对**，要 owner 重新背书；
  C 类 —— 跟 DATA_ROOT 无关：恢复数据也不会消失。

只读，无副作用。用法：
    python experiments/clef-gate-census-20261115/blocker_classes.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from enginetailor.models.clef_flash import protocol_contract as pc  # noqa: E402

CENSUS = Path(__file__).resolve().parent / "gate_census.py"

# #300 的 RESULT 记过的阻拦（§5 + 第 4 行）。用来判定「哪些是它没记的」。
RECORDED_BY_300 = {"data-root", "deadline"}


def load_census():
    out = subprocess.check_output([sys.executable, str(CENSUS), "--json"], cwd=ROOT, text=True)
    return json.loads(out)


def classify(req):
    """返回 (类, 该条是否 #300 记过)。"""
    if req == "deadline":
        return "C", True
    if req == "bindings":
        return "A", True          # 27 份受信证据本身
    if req.startswith("data:"):
        rel = req[5:]
        if rel.startswith("<"):
            return "C", False     # 运行期才定，要编译契约才能解析
        return ("A", True) if rel in pc.BINDINGS else ("B", False)
    if req.startswith("repo:"):
        return "C", False
    if req.startswith("env:"):
        return "C", False
    return "C", False


def covered_by_revision(req):
    """「换成仓内冻结 suite + probability drift」能替代掉的，只有受信语料本身。

    范围由真实常量推出，不写死路径：冻结 stock 语料在 `CAMPAIGN_PATH/original`，
    评测 suite 与评分器在 `TARGET_PATH` 下，外加它们的哈希绑定 `bindings`。
    `bootstrap/` 下的环境钉死、snapshot 清单、计时 suite、A/A 标定都**不在**此列。
    """
    if req == "bindings":
        return True
    if not req.startswith("data:"):
        return False
    rel = req[5:]
    return (rel == pc.CAMPAIGN_PATH
            or rel.startswith(pc.CAMPAIGN_PATH + "/original")
            or rel.startswith(pc.TARGET_PATH))


def main():
    census = load_census()
    classes = {"A": {}, "B": {}, "C": {}}
    novel = {}
    for gate in census["gates"]:
        for req in gate["blocked"]:
            cls, recorded = classify(req)
            classes[cls].setdefault(req, []).append(gate["gate"])
            if not recorded:
                novel.setdefault(req, []).append(gate["gate"])

    titles = {
        "A": "A 类 —— 恢复 DATA_ROOT + 27 份受信证据即自动解除",
        "B": "B 类 —— 在 DATA_ROOT 下，但不在 BINDINGS 里（要另造，且无哈希可对）",
        "C": "C 类 —— 与 DATA_ROOT 无关，恢复数据也不会消失",
    }
    for cls in ("A", "B", "C"):
        print(f"### {titles[cls]}   共 {len(classes[cls])} 条")
        for req, gates in sorted(classes[cls].items()):
            print(f"  - {req}")
            print(f"      挡住: {', '.join(sorted(set(gates)))}")
        print()

    print(f"=== #300 没记过的阻拦项：{len(novel)} 条")
    for req, gates in sorted(novel.items()):
        print(f"  - {req}   挡住 {', '.join(sorted(set(gates)))}")
    print()

    blocked_gates = [g["gate"] for g in census["gates"] if g["blocked"]]
    print(f"被拦子 gate {len(blocked_gates)}/5；被拦条目合计 "
          f"{sum(len(g['blocked']) for g in census['gates'])}")
    print(f"去重后不同的阻拦项 {len(classes['A']) + len(classes['B']) + len(classes['C'])} 条")

    print()
    print("=== 若改用「仓内冻结 suite + probability drift」替代受信语料")
    print("    这里把「修订」限定成一件事：**替换受信语料**（冻结 stock 输出 +")
    print("    评测 suite + 它们的哈希绑定），改判为 probability drift。")
    print("    它**不碰**环境/解释器钉死、snapshot 清单、计时 suite、A/A 标定、")
    print("    请求账本、编译契约、deadline、前序 gate 回执 —— 这些照旧要满足。")
    print()
    for gate in census["gates"]:
        remaining = [r for r in gate["blocked"] if not covered_by_revision(r)]
        verdict = "仍跑不起来" if remaining else "可跑"
        print(f"  {gate['gate']:<16} {verdict}")
        for r in remaining:
            print(f"      残留: {r}")


if __name__ == "__main__":
    main()
