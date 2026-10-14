"""Render the closed DSpark case from durable evidence (CPU, no model runs).

Usage: python scripts/render_minicpm_dspark_case.py
Requires Pillow and a font covering the selected language. Override the default
macOS font with ENGINETAILOR_CASE_FONT on another platform. SVG and PNG share
the same layout; the JSON preserves metric scopes and source hashes.
"""
import hashlib
import html
import json
import os
import statistics
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets"
CAMPAIGN = ROOT / "campaigns/minicpm5-m4-dspark-24h"
FONT = os.environ.get(
    "ENGINETAILOR_CASE_FONT",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)

# Editorial names and dispositions are reviewed against complete terminal reports.
# Six source draws below supply their own values; support/profile/feasibility
# work deliberately has no source-gain value.
LABELS = {
    "preparation": ("基线与官方草稿准备", "Baseline and official draft", "measure"),
    "native-bringup": ("首次原生实现", "First native implementation", "reject"),
    "block-parity": ("八行验证正确性修复", "Eight-row correctness repair", "support"),
    "residual-profile": ("实际验证路径剖析", "Verification-path profile", "measure"),
    "row-grid-batch": ("残差与归一化行批处理", "Residual / norm row batching", "reject"),
    "batched-m1-projections": ("批量单行投影", "Batched M1 projections", "gain"),
    "official-draft-graph": ("完整官方草稿图编译", "Whole official draft graph", "reject"),
    "tapped-prefill-graph": ("带隐藏状态的预填充编译", "Tapped prefill compilation", "reject"),
    "native-attention": ("原生注意力执行形状", "Native attention geometry", "reject"),
    "markov-subgraph": ("草稿依赖链局部编译", "Markov subgraph compilation", "reject"),
    "norm-padding-layout": ("归一化输出填充布局", "Norm output padding layout", "filter"),
    "final-qualification": ("精确版本最终资格验证", "Exact-tip final qualification", "measure"),
}
NOTES = {
    "preparation": ("冻结完整回答与独立参考；无源码收益", "Frozen answers and independent oracle; no source gain"),
    "native-bringup": ("中文一致率 167/171，低于 98%", "Chinese agreement 167/171; below 98%"),
    "block-parity": ("中文 168/171；功能接纳，默认关闭", "Chinese 168/171; capability admitted, default OFF"),
    "residual-profile": ("开启耗时为关闭的 2.23 倍；验证占墙钟 82.24%", "ON costs 2.23x OFF; verification wall share 82.24%"),
    "row-grid-batch": ("一对慢 0.96%；独立复测也未过", "One pair 0.96% slower; independent draw also fails"),
    "batched-m1-projections": ("五对均改善；独立收益中位数 67.85%", "All five pairs improve; independent median gain 67.85%"),
    "official-draft-graph": ("两对变慢，未满足所有配对均改善", "Two pairs slower; all-positive rule fails"),
    "tapped-prefill-graph": ("一对慢 1.95%，未满足稳定性规则", "One pair 1.95% slower; stability rule fails"),
    "native-attention": ("总体更快，但一道中文题慢 15.81%", "Aggregate faster; one Chinese case 15.81% slower"),
    "markov-subgraph": ("三对变慢；一道题慢 7.16%", "Three pairs slower; one case 7.16% slower"),
    "norm-padding-layout": ("筛选中位数慢 0.14%；未写运行时源码", "Screen median 0.14% slower; no runtime edit"),
    "final-qualification": ("32 个完整回答、640 个输出及独立验证通过", "32 full answers, 640 outputs and independent checks pass"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evidence():
    bindings = {}

    def bind(path):
        bindings[str(path.relative_to(ROOT))] = digest(path)
        return path

    state = json.loads(bind(CAMPAIGN / "FINAL-CAMPAIGN-STATE.json").read_text())
    snapshot = json.loads(bind(CAMPAIGN / "FINAL-STATE-SNAPSHOT.json").read_text())
    receipt = ROOT / snapshot["receipt"]
    assert digest(bind(receipt)) == snapshot["receipt_sha256"]
    independent = json.loads(bind(CAMPAIGN / "measurement-review/BATCHED-M1-INDEPENDENT-RECEIPT-REVIEW-20261006.json").read_text())
    gain = statistics.median(x["gain"] for x in independent["independent_recomputed_pairs"]) * 100
    assert round(gain, 6) == 67.845717
    rows = []
    for slug, task in state["tasks"].items():
        name = slug.removeprefix("minicpm-dspark-")
        zh, en, kind = LABELS[name]
        run = ROOT / "runs" / slug
        for filename in ["RESULT.md", "META.md", ".task-contract.json"]:
            bind(run / filename)
        stamp = datetime.fromisoformat(task["dispatched_utc"].replace("Z", "+00:00")) + timedelta(hours=8)
        row = dict(slug=slug, label_zh=zh, label_en=en, kind=kind,
                   start_shanghai=stamp.strftime("%m-%d %H:%M"),
                   verdict=task["result"]["verdict"], gate=task["result"]["gate"],
                   note_zh=NOTES[name][0], note_en=NOTES[name][1],
                   source_gain=None)
        pair_path = run / "evidence/source-pair.json"
        if pair_path.exists():
            pair = json.loads(bind(pair_path).read_text())
            assert len(pair["pairs"]) == 5
            assert pair["candidate_commit"] == task["result"]["candidate_commit"]
            before = pair["summary"]["base"]["equal_category_geomean_request_latency_ms"]
            after = pair["summary"]["candidate"]["equal_category_geomean_request_latency_ms"]
            row["source_gain"] = dict(scope="worker exact-source ON vs ON; not cumulative",
                                      before_ms=before, after_ms=after,
                                      median_pair_gain_pct=pair["median_gain"] * 100,
                                      all_pairs_positive=pair["all_pairs_positive"],
                                      case_guard_passed=pair["case_guard_passed"])
        rows.append(row)
    assert len(rows) == len(LABELS) == 12
    assert sum(r["source_gain"] is not None for r in rows) == 6
    assert snapshot["scientific_completion"] is False
    return dict(schema_version=1, campaign=state["name"], timezone="Asia/Shanghai",
                source_search_status=snapshot["status"],
                target_commit=snapshot["target_commit"],
                publication_status=snapshot["publication_status"],
                terminal_tasks=12, performance_directions=7,
                source_candidates_with_complete_draw=6, adopted_source_gains=1,
                independent_gain_pct=gain, unresolved_methods=18,
                public_costs=snapshot["qualification_note"]["modes"]["joint_benchmark"],
                rows=rows, evidence_sha256=bindings,
                limits=["Not a SGLang or llama.cpp rerun or comparison.",
                        "Unmeasured tasks have null gain, not zero gain.",
                        "Pair median gain differs from the ratio of aggregate metrics.",
                        "Rejected-source draws cannot be added to accepted gains.",
                        "Public OFF/ON costs do not admit default ON."])


class Canvas:
    def __init__(self, language):
        self.language = language
        self.width, self.height = 1600, 1460
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1460" viewBox="0 0 1600 1460" role="img">']
        self.svg.append('<title>MiniCPM5 M4 DSpark experiment</title>')
        self.image = Image.new("RGB", (1600, 1460), "#f5f7fb")
        self.draw = ImageDraw.Draw(self.image)

    def rect(self, x, y, w, h, fill, radius=10):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')
        self.draw.rounded_rectangle((x, y, x+w, y+h), radius=radius, fill=fill)

    def text(self, x, y, value, size=22, color="#26364b", limit=1520):
        # All text is placed from the top edge, identically in both formats.
        font = ImageFont.truetype(FONT, size)
        assert self.draw.textlength(value, font=font) <= limit, (value, limit)
        self.svg.append(f'<text x="{x}" y="{y+size}" font-family="Arial Unicode MS, Noto Sans CJK SC, sans-serif" font-size="{size}" fill="{color}">{html.escape(value)}</text>')
        self.draw.text((x, y), value, font=font, fill=color, anchor="lt")

    def save(self):
        self.svg.append("</svg>")
        (OUT / f"minicpm-dspark-{self.language}.svg").write_text("\n".join(self.svg) + "\n")
        self.image.save(OUT / f"minicpm-dspark-{self.language}.png")


def render(data, lang):
    zh = lang == "zh"
    c = Canvas(lang)
    c.rect(0, 0, 1600, 1460, "#f5f7fb", 0)
    c.text(40, 30, "MiniCPM5 / Apple M4：真实的 DSpark 优化实验" if zh else "MiniCPM5 / Apple M4: a real DSpark optimization", 38)
    c.text(40, 85, "2026 年 10 月 6—7 日 · BF16 · 16 道真实问题 · 每次新建缓存 · 上海时间" if zh else "6–7 October 2026 · BF16 · 16 real questions · fresh KV · Shanghai time", 24)
    cards = [
        ("12 项归档任务" if zh else "12 archived tasks", "7 个性能方向；1 项源码收益接纳" if zh else "7 performance directions; 1 gain adopted"),
        (f"{data['independent_gain_pct']:.2f}%", "开启模式源码优化的独立收益中位数" if zh else "Independent median source gain, ON vs ON"),
        ("交付通过，搜索未完成" if zh else "Delivered; search incomplete", "18 个方法仍未解决；默认关闭" if zh else "18 methods unresolved; default OFF"),
    ]
    for i, (title, body) in enumerate(cards):
        x = 40 + i * 510
        c.rect(x, 135, 495, 106, "#ffffff")
        c.text(x+18, 151, title, 29, limit=462)
        c.text(x+18, 196, body, 20, limit=462)
    c.text(40, 260, "任务派发顺序与真实处置；各行比较范围不同，收益不能累加" if zh else "Dispatch order and actual decisions; row scopes differ and gains cannot be added", 23)
    c.rect(40, 303, 1520, 42, "#24344a", 6)
    c.text(55, 310, "派发时间" if zh else "Start", 21, "#ffffff", 145)
    c.text(215, 310, "方向" if zh else "Direction", 21, "#ffffff")
    c.text(635, 310, "证据与结果" if zh else "Evidence and result", 21, "#ffffff")
    palette = {"measure": "#edf2fa", "reject": "#fff0ec", "support": "#e8f5ed", "gain": "#dcf3e5", "filter": "#fff6dd"}
    for i, row in enumerate(data["rows"]):
        y = 352 + i * 66
        c.rect(40, y, 1520, 60, palette[row["kind"]], 6)
        c.text(55, y+16, row["start_shanghai"], 19, limit=147)
        c.text(215, y+15, f"{i+1:02d}  {row['label_'+lang]}", 22, limit=400)
        c.text(635, y+6, row["note_"+lang], 21, limit=900)
        gain = row["source_gain"]
        if gain is not None:
            detail = (f"开启模式源码配对：{gain['before_ms']:.1f} → {gain['after_ms']:.1f} 毫秒" if zh else
                      f"Worker source ON vs ON: {gain['before_ms']:.1f} → {gain['after_ms']:.1f} ms")
        else:
            detail = "未获得源码性能收益接纳" if zh else "No source performance-gain admission"
        c.text(635, y+32, detail, 18, "#556478", limit=900)
    y = 1160
    c.text(40, y, "最终交付版本：另一次完整硬件测量" if zh else "Delivered version: a separate complete hardware measurement", 28)
    costs = data["public_costs"]["normal_eos"]
    off = costs["off"]["equal_category_geomean_request_latency_ms"]
    on = costs["on"]["equal_category_geomean_request_latency_ms"]
    c.rect(40, y+48, 1520, 130, "#ffffff")
    c.text(60, y+65, f"正常结束：关闭 {off:.2f} → 开启 {on:.2f} 毫秒" if zh else f"Normal EOS: OFF {off:.2f} → ON {on:.2f} ms", 27)
    reduction = 100 * (1 - on / off)
    c.text(60, y+111, f"完整耗时降 {reduction:.2f}%；部分检索题变慢，默认开启协议未接纳" if zh else f"{reduction:.2f}% lower aggregate cost; retrieval regressions; default-ON protocol not admitted", 23)
    c.text(40, 1370, "类别等权几何平均含预填充；粉色为拒绝，黄色为筛选停止；功能与诊断不算性能收益。" if zh else "Category-balanced geomean includes prefill. Red: reject. Amber: screen stop. Support is not a gain.", 21)
    c.text(40, 1410, "证据：12 项归档报告、两轮固定配对、精确提交硬件收据；无框架重测或极限性能声明。" if zh else "Evidence: 12 archives, fixed paired draws and exact-commit hardware receipt; no framework or ceiling claim.", 21)
    c.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_evidence()
    (OUT / "minicpm-dspark-data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    for language in ["en", "zh"]:
        render(data, language)
    print("12 archived tasks, 6 complete source draws, 1 adopted gain; bilingual figures rendered")
