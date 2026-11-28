"""Generate the owner review page: ruler correction (a) + stage 2 spec (b). Numbers come from the judge ledger."""
import json, math
from pathlib import Path

LEDGER = Path.home() / "Research/minimax-h3-judge/ledger/trials.jsonl"
rows = [json.loads(l) for l in open(LEDGER)]
t23 = next(r for r in rows if r["trial"] == 23)
t24 = next(r for r in rows if r["trial"] == 24)
cells = ["s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night"]
saved = {c: t23["cells"][c]["baseline_median_s"] - t23["cells"][c]["candidate_median_s"] for c in cells}
m4 = t24["cells"]["m4-water-107"]
m4_saved = m4["baseline_median_s"] - m4["candidate_median_s"]

# ---------------------------------------------------------------- chart data
gain_rows = [  # label, sub, value %, estimated?
    ("22 帧 suite", "6 个 cell 合计 · trial 23", -t23["suite_change"] * 100, False),
    ("s4 · 1344×768×22", "单 cell · trial 23", -t23["cells"]["s4-water"]["change"] * 100, False),
    ("m4 · 1344×768×107", "milestone · trial 24", -m4["change"] * 100, False),
    ("s1 生产镜头 · 243 帧", "估计 · 14.5 s / 2169 s", 14.5 / 2169 * 100, True),
    ("其余 5 镜 · 362 帧", "估计 · 16.2 s / 53–70 min", 16.2 / 3180 * 100, True),
]
# tip composition (s): fixed(+audio VAE), linear part of denoise, attention part, video VAE decode
comp = [
    ("s2 · 896×512×22", "N≈4.4k · 实测", 5.98, 16.76, 5.80, 5.17),
    ("s4 · 1344×768×22", "N≈9.1k · 实测", 7.61, 33.84, 24.40, 10.28),
    ("m4 · 1344×768×107", "N≈34.5k · 实测", 8.06, 127.2, 347.4, 55.57),
    ("243 帧 · 1344×768", "N≈73k · 估计", 3.3, 297.0, 1723.0, 127.8),
    ("362 帧 · 1344×768", "N≈110k · 估计", 8.0, 406.0, 3559.0, 188.0),
]
SEG = [("固定开销", "s1"), ("denoise 线性部分", "s2"), ("denoise 注意力", "s3"), ("视频 VAE 解码", "s4")]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def chart_gain():
    W, H = 720, 300
    left, right, top, rowh = 200, 70, 22, 50
    xmax = 30.0
    sx = lambda v: left + (W - left - right) * v / xmax
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="g1t">',
           '<title id="g1t">同一个约 16 秒的常数，在不同长度下的提速占比</title>',
           '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           '<rect width="6" height="6" class="hatch-bg"/><line x1="0" y1="0" x2="0" y2="6" class="hatch-ln"/></pattern></defs>']
    for t in range(0, 31, 10):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + rowh * len(gain_rows) - 8}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{top + rowh * len(gain_rows) + 10}" class="tick" text-anchor="middle">{t}%</text>')
    for i, (lab, sub, v, est) in enumerate(gain_rows):
        y = top + i * rowh
        w = max(sx(v) - left, 2)
        fill = 'url(#hatch)' if est else 'var(--s1)'
        out.append(f'<text x="{left - 12}" y="{y + 15}" class="rlab" text-anchor="end">{esc(lab)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 31}" class="rsub" text-anchor="end">{esc(sub)}</text>')
        out.append(f'<rect x="{left}" y="{y + 6}" width="{w:.1f}" height="24" rx="4" fill="{fill}" class="{"est" if est else ""}">'
                   f'<title>{esc(lab)}：−{v:.2f}%{"（估计）" if est else ""}</title></rect>')
        vt = f"−{v:.2f}%" if not est else (f"≈ −{v:.1f}%" if v >= 0.6 else "≈ −0.4…−0.5%")
        if w > 140:
            out.append(f'<text x="{left + w - 10:.1f}" y="{y + 23}" class="seg" text-anchor="end">{vt}</text>')
        else:
            out.append(f'<text x="{left + w + 8:.1f}" y="{y + 23}" class="val">{vt}</text>')
    out.append('</svg>')
    return "\n".join(out)


def chart_comp():
    W, rowh, top = 720, 54, 30
    left, right = 170, 26
    H = top + rowh * len(comp) + 8
    span = W - left - right
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="g2t">',
           '<title id="g2t">tip 的每进程时间构成随 token 数 N 的变化（100% 堆叠）</title>']
    for t in (0, 25, 50, 75, 100):
        x = left + span * t / 100
        out.append(f'<text x="{x:.1f}" y="{top - 10}" class="tick" text-anchor="middle">{t}%</text>')
    for i, (lab, sub, *vals) in enumerate(comp):
        y = top + i * rowh
        tot = sum(vals)
        out.append(f'<text x="{left - 12}" y="{y + 16}" class="rlab" text-anchor="end">{esc(lab)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 32}" class="rsub" text-anchor="end">{esc(sub)}</text>')
        x = left
        for (name, slot), v in zip(SEG, vals):
            w = span * v / tot
            gw = max(w - 2, 0.6)
            out.append(f'<rect x="{x:.1f}" y="{y + 4}" width="{gw:.1f}" height="30" fill="var(--{slot})">'
                       f'<title>{esc(lab)} · {name}：{v:.1f} s（{100 * v / tot:.1f}%）</title></rect>')
            if w >= 52:
                cls = "seg" if slot in ("s1", "s2") else "segk"
                out.append(f'<text x="{x + gw / 2:.1f}" y="{y + 24}" class="{cls}" text-anchor="middle">{100 * v / tot:.0f}%</text>')
            x += w
        out.append(f'<text x="{W - right}" y="{y + 49}" class="rsub" text-anchor="end">合计 {tot:,.0f} s</text>')
    out.append('</svg>')
    return "\n".join(out)


def chart_timeline():
    base = (m4["baseline_median_s"] - 473.66 - 55.56, 127.0, 346.7, 55.56)
    tip = (m4["candidate_median_s"] - 474.56 - 55.57, 127.2, 347.4, 55.57)
    W, H = 720, 180
    left, right, top = 92, 20, 24
    xmax = 640.0
    sx = lambda v: left + (W - left - right) * v / xmax
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="g3t">',
           '<title id="g3t">m4-water-107 单进程时间线：基线 vs tip（trial 24）</title>']
    for t in range(0, 601, 100):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{top + 98}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{top + 114}" class="tick" text-anchor="middle">{t} s</text>')
    for i, (lab, vals, tot) in enumerate((("基线 h3.c", base, m4["baseline_median_s"]), ("tip fa12c653", tip, m4["candidate_median_s"]))):
        y = top + i * 50
        out.append(f'<text x="{left - 10}" y="{y + 22}" class="rlab" text-anchor="end">{lab}</text>')
        acc = 0.0
        for (name, slot), v in zip(SEG, vals):
            x0, x1 = sx(acc), sx(acc + v)
            out.append(f'<rect x="{x0:.1f}" y="{y + 4}" width="{max(x1 - x0 - 2, 0.8):.1f}" height="28" fill="var(--{slot})">'
                       f'<title>{lab} · {name}：{v:.1f} s</title></rect>')
            acc += v
        out.append(f'<text x="{sx(acc) + 8:.1f}" y="{y + 23}" class="val">{tot:.1f} s</text>')
    out.append(f'<text x="{left}" y="{top + 146}" class="note">差值 {m4_saved:.2f} s 全部在最前面的固定开销里；denoise 与 VAE 两条一样长。</text>')
    out.append('</svg>')
    return "\n".join(out)


def chart_roofline():
    W, H = 720, 370
    left, right, top, bottom = 64, 24, 34, 48
    x0, x1 = 1.0, 5.0      # log10 FLOP/B: 10 .. 100k
    y0, y1 = 0.0, math.log10(400)  # log10 TOPS: 1 .. 400
    sx = lambda a: left + (W - left - right) * (math.log10(a) - x0) / (x1 - x0)
    sy = lambda p: top + (H - top - bottom) * (1 - (math.log10(p) - y0) / (y1 - y0))
    bw = 1.094  # TB/s
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="g4t">',
           '<title id="g4t">denoise 两类 kernel 的 roofline 位置（s2，kernel-census-a）</title>']
    for d in (10, 100, 1000, 10000, 100000):
        x = sx(d)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{H - bottom}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - bottom + 16}" class="tick" text-anchor="middle">{d:,}</text>')
    for p in (1, 10, 100):
        y = sy(p)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W - right}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{p}</text>')
    out.append(f'<text x="{(left + W - right) / 2:.0f}" y="{H - 10}" class="axl" text-anchor="middle">算术强度（FLOP / byte，对数）</text>')
    out.append(f'<text x="16" y="{top + 8}" class="axl">TOPS</text>')
    for peak, cls, lab in ((125, "roof-b", "BF16 峰值 125 TF"), (236, "roof-i", "int8 峰值 236 TOPS")):
        ridge = peak / bw
        pts = [(10, 10 * bw), (ridge, peak), (100000, peak)]
        d = " ".join(f"{'M' if k == 0 else 'L'}{sx(a):.1f},{sy(p):.1f}" for k, (a, p) in enumerate(pts))
        out.append(f'<path d="{d}" class="{cls}"/>')
        out.append(f'<text x="{sx(100000) - 4:.1f}" y="{sy(peak) + 15:.1f}" class="roofl" text-anchor="end">{lab}</text>')
    out.append(f'<text x="{sx(18):.1f}" y="{sy(18 * bw) - 10:.1f}" class="roofl" transform="rotate(-33 {sx(18):.1f} {sy(18 * bw) - 10:.1f})">带宽 ≈1.09 TB/s</text>')
    pts = [("int8 GEMM", 7000, 212.5, "s2", "已达 212 TOPS（90%）", False),
           ("注意力 SDPA（BF16）", 2200, 107.2, "s3", "已达 107 TF（86%）", False),
           ("int8 注意力上限", 2200, 236 * 0.86, "s3", "若在 int8 路径上同效率：≈203 TOPS", True)]
    for name, ai, perf, slot, txt, hollow in pts:
        x, y = sx(ai), sy(perf)
        if hollow:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" class="hollow" style="stroke:var(--{slot})"><title>{name}：{txt}</title></circle>')
        else:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="var(--{slot})" class="ring"><title>{name}：{txt}</title></circle>')
        anchor, dx = ("end", -12) if name.startswith("int8 GEMM") else ("start", 12)
        if hollow:
            out.append(f'<text x="{x + dx:.1f}" y="{y - 26:.1f}" class="ptl" text-anchor="{anchor}">{name}</text>')
            out.append(f'<text x="{x + dx:.1f}" y="{y - 11:.1f}" class="rsub" text-anchor="{anchor}">{txt}</text>')
        else:
            out.append(f'<text x="{x + dx:.1f}" y="{y + 22:.1f}" class="ptl" text-anchor="{anchor}">{name}</text>')
            out.append(f'<text x="{x + dx:.1f}" y="{y + 37:.1f}" class="rsub" text-anchor="{anchor}">{txt}</text>')
    x, ya, yb = sx(2200), sy(107.2) - 9, sy(236 * 0.86) + 9
    out.append(f'<line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" class="arrow"/>')
    out.append('</svg>')
    return "\n".join(out)


cost_rows = [  # label, minutes lo, hi, note, highlight
    ("今天 · 6×22 帧 suite × 2 对", 21, 21, "trial 23 实测 1236 s", False),
    ("R1 · suite 护栏 + m4 × 2 对", 58, 58, "m4 每对 ≈ 18.2 min", False),
    ("R1 · suite 护栏 + m4 × 3 对（推荐）", 76, 76, "A/A 两次后定阈值", True),
    ("R1 · m4 × 5 对（稳定性规则）", 112, 112, "每对都正、中位数 > 0", False),
    ("R3 · 362 帧 5 步代理 × 2 对 + 护栏", 101, 101, "denoise × 4 重加权，估计", False),
    ("生产锚点 · 362 帧 × 1 对", 106, 140, "单进程 53–70 min", False),
    ("全 episode（1×243 + 5×362）× 1 对", 600, 770, "不可作逐候选准入", False),
]


def cost_table():
    mx = 770.0
    out = ['<table class="cost"><thead><tr><th>准入方案（每次 trial）</th><th class="num">GPU 时长</th><th class="barcol">相对今天</th><th>说明</th></tr></thead><tbody>']
    for lab, lo, hi, note, hl in cost_rows:
        val = f"{lo} min" if lo == hi else f"{lo}–{hi} min"
        if lo >= 300:
            val = f"{lo / 60:.0f}–{hi / 60:.1f} h"
        w = 100 * math.log10(1 + hi) / math.log10(1 + mx)
        out.append(f'<tr class="{"hl" if hl else ""}"><td>{esc(lab)}</td><td class="num">{val}</td>'
                   f'<td class="barcol"><span class="mini" style="width:{w:.0f}%"></span></td><td class="muted">{esc(note)}</td></tr>')
    out.append('</tbody></table><p class="cap">条宽为对数刻度。m4 单进程实测：基线 554.35 s、tip 538.19 s（trial 24）。</p>')
    return "\n".join(out)


def gain_table():
    out = ['<table><thead><tr><th>形状</th><th class="num">省下的秒数</th><th class="num">基线耗时</th><th class="num">提速</th><th>来源</th></tr></thead><tbody>']
    for c in cells:
        v = t23["cells"][c]
        out.append(f'<tr><td>{c}</td><td class="num">{saved[c]:.2f} s</td><td class="num">{v["baseline_median_s"]:.2f} s</td>'
                   f'<td class="num">−{-v["change"] * 100:.2f}%</td><td class="muted">trial 23</td></tr>')
    out.append(f'<tr><td>m4-water-107</td><td class="num">{m4_saved:.2f} s</td><td class="num">{m4["baseline_median_s"]:.2f} s</td>'
               f'<td class="num">−{-m4["change"] * 100:.2f}%</td><td class="muted">trial 24（1 对）</td></tr>')
    out.append('<tr><td>s1 生产镜头 243 帧</td><td class="num">≈14.5 s</td><td class="num">≈2169 s</td><td class="num">≈ −0.67%</td><td class="muted">bring-up 实测长片耗时</td></tr>')
    out.append('<tr><td>其余 5 镜 362 帧</td><td class="num">≈16.2 s</td><td class="num">53–70 min</td><td class="num">≈ −0.4…−0.5%</td><td class="muted">未实测；OBJECTIVE 估 53 min，拟合模型 ≈70 min</td></tr>')
    out.append('<tr><td><b>生产 episode 合计</b></td><td class="num">≈95 s</td><td class="num">5.0–6.4 h</td><td class="num"><b>≈ −0.4…−0.5%</b></td><td class="muted">owner 线性外推的 −0.9% 是上界</td></tr>')
    out.append('</tbody></table>')
    return "\n".join(out)


def comp_table():
    out = ['<table><thead><tr><th>形状</th><th class="num">固定</th><th class="num">线性</th><th class="num">注意力</th><th class="num">VAE 解码</th><th class="num">合计</th></tr></thead><tbody>']
    for lab, sub, *vals in comp:
        tot = sum(vals)
        cellsv = "".join(f'<td class="num">{v:,.1f} s<br><span class="muted">{100 * v / tot:.1f}%</span></td>' for v in vals)
        out.append(f'<tr><td>{esc(lab)}<br><span class="muted">{esc(sub)}</span></td>{cellsv}<td class="num">{tot:,.0f} s</td></tr>')
    out.append('</tbody></table>')
    return "\n".join(out)


legend = '<div class="legend">' + "".join(f'<span><i style="background:var(--{s})"></i>{n}</span>' for n, s in SEG) + '</div>'

CSS = r"""
/* Layout: one reading column, a review memo. Conclusions first; parts A → B → C follow the owner's order (diagnosis, ruler, stage 2). */
:root{
  --paper:#f5f6f8; --sheet:#ffffff; --ink:#15181d; --muted:#596170; --rule:#d8dce3; --soft:#eceef2;
  --tally:#b8432d; --tally-soft:#f7e3de; --code:#eef0f4;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --surface:#ffffff;
  --f-display:"Space Grotesk","Noto Sans SC","PingFang SC",system-ui,sans-serif;
  --f-body:"Inter","Noto Sans SC","PingFang SC",system-ui,sans-serif;
  --f-mono:"JetBrains Mono","SFMono-Regular",Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --paper:#121417; --sheet:#1a1d21; --ink:#eceef1; --muted:#a8afbb; --rule:#30353d; --soft:#23272d;
  --tally:#e2785f; --tally-soft:#3a2420; --code:#23272d;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --surface:#1a1d21; color-scheme:dark}}
:root[data-theme="dark"]{
  --paper:#121417; --sheet:#1a1d21; --ink:#eceef1; --muted:#a8afbb; --rule:#30353d; --soft:#23272d;
  --tally:#e2785f; --tally-soft:#3a2420; --code:#23272d;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --surface:#1a1d21; color-scheme:dark}
body{background:var(--paper);color:var(--ink);font:15px/1.7 var(--f-body)}
.wrap{max-width:880px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:28px}
header{display:grid;gap:10px}
.eyebrow{font:600 12px/1.4 var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:700 30px/1.25 var(--f-display);margin:0;text-wrap:balance}
h2{font:700 21px/1.35 var(--f-display);margin:0;text-wrap:balance}
h3{font:600 16px/1.4 var(--f-display);margin:18px 0 4px}
p{margin:0}
.lede{color:var(--muted);max-width:68ch}
.status{display:flex;flex-wrap:wrap;gap:8px}
.pill{font:600 12px/1 var(--f-mono);padding:6px 9px;border-radius:999px;background:var(--soft);color:var(--muted)}
.pill.tally{background:var(--tally-soft);color:var(--tally)}
section{background:var(--sheet);border:1px solid var(--rule);border-radius:10px;padding-block:22px;padding-left:22px;padding-right:22px;display:grid;gap:14px;min-width:0}
.concl{counter-reset:c;list-style:none;margin:0;padding:0;display:grid;gap:12px}
.concl li{counter-increment:c;display:grid;grid-template-columns:2.2em 1fr;gap:6px;align-items:start}
.concl li::before{content:counter(c);font:700 15px/1.7 var(--f-mono);color:var(--tally)}
.concl b{font-weight:650}
.num,td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.fig{display:grid;gap:8px;min-width:0}
.fig svg{width:100%;height:auto;display:block}
.cap{font-size:13px;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg text{font-family:var(--f-body)}
.tick{font-size:11px;fill:var(--muted)}
.rlab{font-size:13px;fill:var(--ink);font-weight:600}
.rsub{font-size:11px;fill:var(--muted)}
.val{font-size:13px;fill:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.seg{font-size:12px;fill:#ffffff;font-weight:700}
.segk{font-size:12px;fill:#15181d;font-weight:700}
.note{font-size:12px;fill:var(--muted)}
.axl{font-size:12px;fill:var(--muted)}
.ptl{font-size:13px;fill:var(--ink);font-weight:600}
.roofl{font-size:11px;fill:var(--muted)}
.grid{stroke:var(--rule);stroke-width:1}
.roof-b{fill:none;stroke:var(--muted);stroke-width:2}
.roof-i{fill:none;stroke:var(--muted);stroke-width:2;stroke-dasharray:6 5}
.ring{stroke:var(--surface);stroke-width:2}
.hollow{fill:var(--surface);stroke-width:2.5}
.arrow{stroke:var(--s3);stroke-width:2;stroke-dasharray:3 3}
.hatch-bg{fill:var(--surface)}
.hatch-ln{stroke:var(--s1);stroke-width:2.4}
rect.est{stroke:var(--s1);stroke-width:1.2}
.tablewrap{overflow-x:auto;min-width:0}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font:600 12px/1.4 var(--f-mono);color:var(--muted);letter-spacing:.03em}
td.muted,.muted{color:var(--muted)}
tr.hl td{background:var(--soft)}
td.barcol{width:22%}
.mini{display:block;height:8px;border-radius:4px;background:var(--s1)}
code,.mono{font-family:var(--f-mono);font-size:12.5px;background:var(--code);padding:1px 5px;border-radius:4px}
details{border-top:1px solid var(--rule);padding-top:10px}
summary{cursor:pointer;font-weight:600;color:var(--ink)}
summary:focus-visible,a:focus-visible{outline:2px solid var(--tally);outline-offset:2px}
details[open] summary{margin-bottom:10px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.cols>div{min-width:0}
.box{border:1px solid var(--rule);border-radius:8px;padding:14px;display:grid;gap:6px}
.box.pick{border-color:var(--tally)}
.tag{font:600 11px/1 var(--f-mono);color:var(--tally);letter-spacing:.06em}
ol.steps{margin:0;padding-left:1.4em;display:grid;gap:8px}
ul{margin:0;padding-left:1.2em;display:grid;gap:6px}
.decide{display:grid;gap:10px}
.decide>div{display:grid;grid-template-columns:3.2em 1fr;gap:8px;align-items:start;border-bottom:1px solid var(--rule);padding-bottom:10px}
.decide .id{font:700 13px/1.6 var(--f-mono);color:var(--tally)}
@media (max-width:560px){h1{font-size:24px}section{padding-left:16px;padding-right:16px}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
"""

HTML = f"""<title>MiniMax-H3 第二阶段提案</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500;700&family=Noto+Sans+SC:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
  <div class="eyebrow">minimax-h3-native-m5ultra · 给 owner 审阅 · 2026-11-28</div>
  <h1>先修量尺，再造门：case 修正提案与 Stage 2 规格</h1>
  <p class="lede">两份提案：(a) 把判题量尺改到生产形状上；(b) 第二阶段怎么在修正后的量尺上标定 oracle 参照门、再做优化。<b>未开新预算</b>，下面每一项都等 owner 拍板。</p>
  <div class="status"><span class="pill tally">待 owner 决定 7 项</span><span class="pill">未开新预算</span><span class="pill">tip fa12c653 = main 8a01611f</span><span class="pill">base@4cc364c7 已刷新</span></div>
</header>

<section>
  <h2>结论</h2>
  <ol class="concl">
    <li><span><b>上阶段的收益是一个每进程常数，约 16 秒。</b>trial 23 六个 cell 省下 14.50 / 16.15 / 16.20 / 17.81 / 15.70 / 16.03 s，107 帧的 milestone 省 {m4_saved:.2f} s。它在 22 帧 suite 上是 −28.66%，107 帧 −2.92%，按实测长片耗时折到生产 episode（1×243 + 5×362 帧，1344×768）约 <b>−0.4% 到 −0.5%</b>。tip 剩下的每进程固定开销只有 2.8 s（t2v）到 7.6 s（fl2va），在 362 帧镜头里约 0.2%，可以视为已清零。</span></li>
    <li><span><b>量尺错在两处，第二处比第一处更要紧。</b>一是每个短 cell 各付一次常数，固定成本被成倍放大；二是成本构成随 token 数 N 改变：N≈4.4k（s2）时注意力只占 17%，N≈34.5k（m4）占 65%，N≈110k（362 帧）估计占 86%。22 帧 suite 里 6 个 cell 有 5 个是 896×512，而生产全是 1344×768。</span></li>
    <li><span><b>(a) 推荐 R1：m4-water-107 升为准入门槛（3 对），22 帧 suite 降为不回退护栏，另加一个 362 帧生产锚点，只在阶段起止各跑一次。</b>每次准入约 76 分钟 GPU（今天 21 分钟）。把整个生产 episode 放进 suite，每对要 10–13 小时，做不了逐候选准入。</span></li>
    <li><span><b>阈值要重新标定，后果先说清：</b>如果沿用 max(3%, 3×A/A) 的底线，本阶段整个 tip 在 m4 上只有 −2.92%，过不了。这就是修正后的量尺对上阶段工作的定价。</span></li>
    <li><span><b>Stage 2 只剩一个大杠杆：注意力的精度。</b>s2 上 int8 GEMM 已到 int8 峰值的 90%，SDPA 已到 BF16 峰值的 86%。把注意力放到 int8 路径（236 vs 125 TOPS），上限约为生产时长的 −40%（上界，未扣量化与 softmax 开销）。它改变数值，必须先有 oracle 参照门。</span></li>
    <li><span><b>门必须在修正后的量尺上标定（m4 与 362 帧锚点），不能在 22 帧上标定。</b>注意力的数值误差随 N 增长，22 帧上定的阈值到生产会偏松。按 owner 的顺序，R（修尺）→ G（造门）→ O（优化）→ Q（验收）。粗估 72 小时窗口、约 30 个任务、约 45 GPU 小时，<b>预算未开</b>。</span></li>
  </ol>
</section>

<section>
  <h2>A · 诊断：16 秒常数在不同长度下值多少</h2>
  <div class="fig">{chart_gain()}
    <p class="cap">实心为 judge 实测；斜线为估计。243 帧耗时取 bring-up 实测长片（2169 s/进程）；362 帧未实测，取 53–70 min 区间（OBJECTIVE 估计 53 min；按下面的两项拟合约 70 min）。</p>
  </div>
  <p>suite 是 6 个短 cell 的耗时之和，每个 cell 各付一次常数。所以 −28.66% 衡量的是“6 份常数对 6 份 22 帧工作量”的比例，也就是 22 帧短片里固定成本有多大，而不是生产工作量的提速。s4 的像素是 896×512 的 2.25 倍，只多省 1.7 s，这正说明省下的是常数而不是随形状变化的工作。</p>
  <div class="fig">{chart_timeline()}
    {legend}
  </div>
  <details><summary>逐 cell 数据表</summary><div class="tablewrap">{gain_table()}</div></details>
</section>

<section>
  <h2>A · 诊断：成本构成随 N 的迁移</h2>
  <div class="fig">{legend}{chart_comp()}
    <p class="cap">tip 的每进程时间。s2/s4/m4 为 trial 23/24 实测分段；denoise 中“线性 / 注意力”的拆分来自两项拟合 t = g·N + a·N²（用 s2 与 m4 定参，预测 s4 误差 1.2%，预测 243 帧 denoise 比 bring-up 实测低 9%）。243/362 帧为外推。</p>
  </div>
  <div class="fig">{chart_roofline()}
    <p class="cap">s2 上的 kernel 普查（kernel-census-a，逐 dispatch GPU 时间戳）：GEMM 790 ms/步 → 2·N·385.3M·50 = 1.68e14 FLOP → 212 TOPS；SDPA 254 ms/步 → 4·N²·7168·50 = 2.72e13 FLOP → 107 TF。峰值取 OBJECTIVE 的 236 TOPS / 125 TF；带宽斜线取 inkling2 campaign 在同一台 M5 Ultra 上的实测只读锚点 1.09 TB/s。两类 kernel 都在平顶上，精度不变时剩余空间约 10–14%。</p>
  </div>
  <details><summary>构成数据表</summary><div class="tablewrap">{comp_table()}</div></details>
</section>

<section>
  <h2>B · 提案 (a)：case 修正</h2>
  <div class="cols">
    <div class="box"><span class="tag">R0 · 现状</span><p>准入 = 6×22 帧 suite 增益 &gt; 3%。m4 只是 milestone。固定成本占每个 cell 的 30–50%；生产里约 0.5%。</p></div>
    <div class="box pick"><span class="tag">R1 · 推荐（owner 的最低要求）</span><p>准入 = <b>m4-water-107 × 3 对</b>的增益 &gt; noise.m4；22 帧 suite 只做护栏（每 cell ≤ +noise.cell，suite 不回退，不要求增益）；全部运行逐字节一致，或通过新门。</p></div>
    <div class="box"><span class="tag">R3 · 备选</span><p>用 362 帧、5 步的生产 N 代理 cell，把 denoise 段乘 4 重加权到 20 步。直接测到生产 N 下的构成，但每次约 101 分钟，且重加权要先证明逐步代价均匀。</p></div>
  </div>
  <h3>为什么 m4 够用、又不完全够</h3>
  <ul>
    <li>m4 是生产分辨率（1344×768）、fl2va 模式，5 个 362 帧镜头约占 episode 时长的 90%，类型对得上。</li>
    <li>它仍把固定成本放大约 8 倍（m4 上 1.5% 对生产 0.2%），并把注意力低估约 25%（65% 对 86%）。所以要加 362 帧锚点：阶段起点和最终验收各跑 1 对，检查 m4 的排序和生产一致。</li>
  </ul>
  <h3>每次 trial 的 GPU 代价</h3>
  <div class="tablewrap">{cost_table()}</div>
  <h3>落地步骤（全部走 owner-delegated infra，需 fresh opus 审阅、re-pin、A/A）</h3>
  <ol class="steps">
    <li>judge 增加 <code>admission</code> 档（suite 护栏 + m4 × K 对），<code>decide</code> 规则改为以 m4 为增益门槛；<code>gate_judge</code> 的 ADMITTED 重推导随之更新；OBJECTIVE 写入修正。</li>
    <li>把 judge 的 lane_branch 对齐到 stage 2 集成分支，消除 main 与 lane 两份 <code>gate_judge.py</code> 不一致（本阶段因此多花了一个恢复任务）。</li>
    <li>A/A：在 tip 上跑两次新档（各 3 对 m4），定 noise.m4 与 noise.cell，并重新给 tip 打分。约 2.5 GPU 小时。</li>
    <li><b>owner 亲自做</b>：冻结一个 362 帧生产锚点的捕获（改 testdata，manager 无权），2 次逐字节一致，再跑 1 对 A/A。约 4–5 GPU 小时。</li>
  </ol>
</section>

<section>
  <h2>C · 提案 (b)：Stage 2 规格</h2>
  <p><b>目标：</b>在不改模型计算量的前提下（--layers / --reuse / --core-reuse / --token-reduction 照旧禁用），缩短 owner 生产 episode 的生成时间；度量用修正后的量尺，数值改动的候选用 oracle 参照门把关。种子 = tip fa12c653（main 8a01611f）。</p>
  <h3>阶段与退出条件（顺序即 owner 要求的顺序）</h3>
  <ol class="steps">
    <li><b>R · 修尺子。</b>完成 (a) 的四步，再在 m4 形状做一次 kernel 普查，确认 N≈34.5k 时注意力 ≥ 60%。退出：阈值钉死、tip 重新打分、普查结论成立；否则先重新规划。</li>
    <li><b>G · 造 oracle 门，在修正后的量尺上标定。</b>
      <ul>
        <li><b>oracle</b>：lane 内一个受保护的高精度模式（BF16 权重与激活、FP32 累加，注意力尽量用 FP32），重复运行逐字节一致；在 s2、m4、362 锚点上各冻结一次输出作参照。</li>
        <li><b>度量</b>：比较的是“候选离 oracle 多远”减去“原 int8 引擎离 oracle 多远”。三类候选：M1 帧级（judge 侧直接用已收集的帧对比，最可信，但很可能像 Layer N 一样饱和在 ~25 dB）；M4 算子级（在 oracle 轨迹上截取生产形状的真实激活，喂给候选的 kernel，与 FP32 参考比较；入口仿照 prepare 步骤）；M2 单步状态级（以 oracle 状态为输入，敏感但本质是以 oracle 为老师的 teacher forcing，见 D4）。推荐 M4 为主、M1 兜底，外加首/中/尾帧的独立画面审阅。</li>
        <li><b>对照</b>：正例 = 原引擎、各 --use-slower-bf16-* 回退、逐字节一致的改路由、一个 BF16 flash 注意力；反例 = 按张量定标的 int8 注意力（已知会坏）、4/6 bit QK、单 block 1/2/5/10% 扰动（前/中/后段）、--layers 46。</li>
        <li><b>锚点</b>：在 m4 与 362 锚点上，最差正例与最好反例的超额误差分开 ≥ 3 倍，并报告 s2→m4→362 的 N 依赖（这就是不能在 22 帧上标定的证据）。</li>
        <li>退出：校准报告提交 + fresh opus 同意阈值 + owner 批准 → 接入 judge 并做 A/A。若没有任何一类度量能分开，记为 STOP，Stage 2 退回“仅逐字节一致”，并提前结束以免空耗预算。</li>
      </ul></li>
    <li><b>O · 优化，按生产占比排序。</b>见下表。</li>
    <li><b>Q · 验收。</b>新准入档跑精确 tip + 362 帧锚点 1 对（可选再加 243 帧 1 对）+ 画面审阅，然后 promote。</li>
  </ol>
  <h3>方向排序（以 362 帧镜头的估计构成计）</h3>
  <div class="tablewrap"><table><thead><tr><th>方向</th><th class="num">生产占比</th><th>当前效率</th><th class="num">上限</th><th>需要新门</th></tr></thead><tbody>
    <tr class="hl"><td>int8 注意力（NA 236 TOPS）</td><td class="num">≈86%</td><td>SDPA BF16 ≈86% 峰值</td><td class="num">≈ −40%（上界）</td><td>是</td></tr>
    <tr><td>BF16 注意力新 kernel（NAX flash）</td><td class="num">≈86%</td><td>同上</td><td class="num">≈ −8…−12%</td><td>是（累加顺序变了）</td></tr>
    <tr><td>视频 VAE 解码</td><td class="num">≈4.5%</td><td>95.8% 在 MPSGraph</td><td class="num">≈ −2%</td><td>视实现而定</td></tr>
    <tr><td>int8 GEMM</td><td class="num">≈10%</td><td>≈90% int8 峰值</td><td class="num">≈ −1%</td><td>是</td></tr>
    <tr><td>剩余固定开销（含 parked 的 memory-type）</td><td class="num">≈0.2%</td><td>—</td><td class="num">≈0</td><td>建议直接关闭</td></tr>
  </tbody></table></div>
  <h3>预算请求（未开，供 owner 核定）</h3>
  <div class="tablewrap"><table><thead><tr><th>阶段</th><th class="num">墙钟</th><th class="num">GPU</th><th class="num">任务</th><th>主要成本</th></tr></thead><tbody>
    <tr><td>R 修尺子</td><td class="num">≈10 h</td><td class="num">≈7 h</td><td class="num">3–4</td><td>A/A、362 帧捕获与 A/A、m4 普查</td></tr>
    <tr><td>G 造门</td><td class="num">≈18 h</td><td class="num">≈12 h</td><td class="num">6–8</td><td>oracle 在 362 帧上单次约 2 h；对照 × 形状</td></tr>
    <tr><td>O 优化</td><td class="num">≈36 h</td><td class="num">≈20 h</td><td class="num">12–16</td><td>int8 注意力 kernel；每次准入约 76 min</td></tr>
    <tr><td>Q 验收</td><td class="num">≈6 h</td><td class="num">≈5 h</td><td class="num">1–2</td><td>新档 + 362 帧锚点</td></tr>
    <tr><td><b>合计</b></td><td class="num"><b>≈72 h</b></td><td class="num"><b>≈45 h</b></td><td class="num"><b>≈30</b></td><td>建议任务上限 35；kernel 类候选用 opus-high actor 或 flash/agy-neon 对打</td></tr>
  </tbody></table></div>
  <h3>风险</h3>
  <ul>
    <li>oracle 门可能像 Layer N、Layer T 一样标定失败。G 阶段的退出条件就是为了在那时及早止损。</li>
    <li>int8 注意力在 N≈110k 时，110k 个 key 上的 softmax 会放大 QK 量化误差，可能需要按块定标与平滑，也可能过不了门。</li>
    <li>每次准入 76 分钟，24 小时内最多约 10 次准入。</li>
    <li>本阶段两次非逐字节一致都出现在加了并发显存或 GPU 活动的候选上，新 kernel 需先通过 8 次连续的 pair-1 状态 s4 精确运行。</li>
  </ul>
</section>

<section>
  <h2>需要 owner 决定</h2>
  <div class="decide">
    <div><span class="id">D1</span><p>采用 R1（推荐）还是 R3；m4 的对数 K（推荐 3）。</p></div>
    <div><span class="id">D2</span><p>m4 阈值的形式：沿用 max(3%, 3×A/A)（本阶段 tip 会过不了），还是改用 A/A 推导的更低底线，或 5 对稳定性规则（每次准入约 112 分钟）。</p></div>
    <div><span class="id">D3</span><p>冻结一个 362 帧生产锚点（改 testdata，需 owner 亲自做），用哪个镜头。</p></div>
    <div><span class="id">D4</span><p>“teacher-forced 取消”是否也排除以 oracle 为老师的单步评估（M2）。若排除，敏感度只能靠 M4 算子级。</p></div>
    <div><span class="id">D5</span><p>oracle 的定义：用现有 BF16 回退路径，还是新建 FP32 注意力 / 累加路径（更准，但要开发与审阅）。</p></div>
    <div><span class="id">D6</span><p>非逐字节一致候选的画面审阅由谁做：fresh opus 视觉审阅，还是 owner 本人。</p></div>
    <div><span class="id">D7</span><p>预算：窗口时长、任务上限、模型池与单任务成本上限。</p></div>
  </div>
</section>

<section>
  <h2>本轮已执行</h2>
  <ul>
    <li><b>base 刷新已完成。</b>57 个未分类路径：保留 48 个（35 recipes、3 个 campaign 测试、headroom 包的 10 个 .py），排除 9 个（inkling2 与 minimax 的 judge 和采集脚本、inkling2 规则文件、dispatch_health 事件回放）。<code>enginetailor/headroom/__main__.py</code> 加了 <code>if __name__ == "__main__"</code>，smoke 不再中途退出。recover-promotion-base 成功：base@4cc364c7（main 80416f80），promotion 状态 <code>promoted</code>。</li>
    <li><b>base-metal 有一个既有问题，未触碰。</b><code>orchestrate.recipe_gate</code> 要求 inkling2 与 minimax 的 Apple 源码要么有 recipe 指针、要么被显式排除；这在本次改动之前（main 8a01611f）和上次 base 同步的源（56c0aa03）上都已失败。promotion 只刷新 generic base。</li>
    <li><b>teacher-forced Layer T 已按 owner 决定取消</b>，记入 owner 决策文件；续跑改用 oracle 参照门（见 C）。</li>
    <li>副产品：tip 在 m4 上的峰值内存从 24.1 GB 降到 11.9 GB（预备好的 int8 权重 + 文本编码器缓冲复用），对 64 GB 机器有用。</li>
  </ul>
</section>
</div>
"""

out = Path("/Users/infini-studio/Research/EngineTailor-internal/campaigns/minimax-h3-native-m5ultra/PROPOSAL-20261128-ruler-and-stage2.html")
out.write_text(HTML)
print(out, len(HTML))
