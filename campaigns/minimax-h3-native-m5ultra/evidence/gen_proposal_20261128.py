"""Owner review page, revision 2 (2026-11-28): option B (production-shape judge set) — composition, per-trial cost,
dependencies, old-ledger disposition, stage 2 spec. Measured numbers come from the judge ledger; the 362-frame cost is
a model (two-term denoise fit + the measured 243-frame long take) and is labelled as such everywhere.
Revision 1 of this page (ruler options R0/R1/R3) is in git at 874db3f4."""
import json, math
from pathlib import Path

LEDGER = Path.home() / "Research/minimax-h3-judge/ledger/trials.jsonl"
rows = [json.loads(l) for l in open(LEDGER)]
t23 = next(r for r in rows if r["trial"] == 23)
t24 = next(r for r in rows if r["trial"] == 24)
m4 = t24["cells"]["m4-water-107"]
M4_BASE, M4_TIP = m4["baseline_median_s"], m4["candidate_median_s"]          # 554.35 / 538.19
M4_SAVED = M4_BASE - M4_TIP                                                    # 16.16 s, the stage-1 constant
M4_DENOISE, M4_VAE = 473.66, 55.56                                             # baseline arm stage split, trial 24
FIXED_BASE = M4_BASE - M4_DENOISE - M4_VAE                                     # 25.13 s per fl2va process
VAE_PER_FRAME = M4_VAE / 107
LT_243_PROCESS, LT_243_DENOISE = 2169.0, 2020.07                               # bring-up long take 1344x768x243

# ---------------------------------------------------------------- sequence length, straight from vendored h3.c
# h3_host.c: latent_t = ((F-5)/17)*5+2; audio_t = llround(F*40/24), 2 rows each; one 1344x768 latent frame = 24*42
# rows; fl2va adds one 1008-row condition frame. N(m4) = 34.5k was the fit's anchor; other shapes are offsets from it.
G, A = 3.672e-3, 2.915e-7          # denoise_s = G*N + A*N^2 (fit on s2 and m4; predicts s4-22 within 1.2%)
N_M4 = 34_500
lat = lambda F: 2 if F <= 5 else ((F - 5) // 17) * 5 + 2
aud = lambda F: int(math.floor(F * 40 / 24 + 0.5))
n_fl2va = lambda F: N_M4 + (lat(F) - lat(107)) * 1008 + 2 * (aud(F) - aud(107))
N_362, N_243F = n_fl2va(362), n_fl2va(243)
N_243T = 172 + 2 * aud(243) + lat(243) * 1008     # s1 is t2v: 172 text rows (from s1-22's sequence 3382), no cond frame
fit = lambda N: G * N + A * N * N
# The fit under-predicts the measured 243-frame denoise; the excess is assumed to grow linearly in N beyond m4.
# mid: the 243 run read as fl2va tokens; high: read as t2v tokens (fewer tokens -> larger excess). low: no excess.
s_mid = (LT_243_DENOISE / fit(N_243F) - 1) * (N_362 - N_M4) / (N_243F - N_M4)
s_high = (LT_243_DENOISE / fit(N_243T) - 1) * (N_362 - N_M4) / (N_243T - N_M4)
k = lambda N, s: 1 + s * max(0.0, N - N_M4) / (N_362 - N_M4)
run_s = lambda F, s: FIXED_BASE + VAE_PER_FRAME * F + fit(n_fl2va(F)) * k(n_fl2va(F), s)
R362 = {"low": run_s(362, 0.0), "mid": run_s(362, s_mid), "high": run_s(362, s_high)}    # baseline run, s
LIN_362 = M4_BASE * 362 / 107                                                              # linear extrapolation

# ---------------------------------------------------------------- per-trial cost (minutes)
WARM, OVH = 0.7, 1.0
PAIR = {  # owner reference, measured-based (mid), low, high
    "m4": (19.0, (M4_BASE + M4_TIP) / 60, (M4_BASE + M4_TIP) / 60, (M4_BASE + M4_TIP) / 60),
    "p362": (61.0,) + tuple((2 * R362[x] - M4_SAVED) / 60 for x in ("mid", "low", "high")),
    "p243": (18.2 * 243 / 107,) + ((2 * LT_243_PROCESS - 14.5) / 60,) * 3,
}


def trial_min(m4=0, p362=0, p243=0):
    return tuple(WARM + OVH + m4 * PAIR["m4"][i] + p362 * PAIR["p362"][i] + p243 * PAIR["p243"][i] for i in range(4))


COMPOSITIONS = [  # key, label, sub, (m4, p362, p243), note, chosen
    ("today", "今天 · full 档", "6×22 帧 × 2 对", None, "trial 23 实测 1236 s；今天每个候选还要加 fast 档，judge 合计约 40 min", False),
    ("screen", "v3 初筛 screen", "预热 + m4 × 1 对", (1, 0, 0), "worker 迭代时用；trial 24 实测 19.7 min", False),
    ("b1", "v3 准入 admission（选定 B-1）", "预热 + m4 × 2 对 + p362 × 1 对", (2, 1, 0), "m4 第 1 对回退或不一致即停，输家只付 20 min", True),
    ("b0", "备选 B-0", "预热 + p362 × 1 对", (0, 1, 0), "没有初筛，每个输家也付满一个长片", False),
    ("b2", "备选 B-2", "B-1 + p243 × 1 对", (2, 1, 1), "t2v 只占 episode 9%，按需加测即可", False),
    ("b3", "备选 B-3", "B-1 + 第 2 对 p362", (2, 2, 0), "仅当 A/A 显示顺序效应 > 门槛/3 时启用", False),
    ("qual", "阶段验收 qualification", "m4 × 2 + p362 × 2 + p243 × 1", (2, 2, 1), "只在阶段末跑一次，episode 加权", False),
    ("aa", "A/A（R 阶段一次）", "m4 × 3 + p362 × 2（AB+BA）", (3, 2, 0), "定 noise.m4、noise.p362 与顺序效应", False),
]
cost = {}
for key, lab, sub, comp, note, chosen in COMPOSITIONS:
    cost[key] = (1236.4 / 60,) * 4 if comp is None else trial_min(*comp)
EPISODE = trial_min(0, 5, 1)  # 6 shots x 1 pair, all production shapes (table only)

TODAY_TASK_H, TODAY_JUDGE_H = 3.5, 40 / 60
WORKER_H = TODAY_TASK_H - TODAY_JUDGE_H
task_h = lambda i: WORKER_H + (cost["screen"][i] + cost["b1"][i]) / 60
per_day = lambda i: 24 * 60 / cost["b1"][i]
TIP_V3 = -M4_SAVED / R362["mid"]

# ---------------------------------------------------------------- stage 2 budget (GPU hours), owner-ref vs mid
def hours(owner_min, mid_min):
    return owner_min / 60, mid_min / 60


run362_o, run362_m = 61.0 / 2, R362["mid"] / 60
run243_o, run243_m = PAIR["p243"][0] / 2, LT_243_PROCESS / 60
m4run = M4_BASE / 60
lin362_m = G * N_362 / 60                                   # GEMM-bound part of denoise, minutes
oracle362_o, oracle362_m = run362_o * 1.08, run362_m + 0.9 * lin362_m   # BF16 GEMM ~1.9x slower; attention unchanged
step362_m = fit(N_362) * k(N_362, s_mid) / 20 / 60
BUDGET = []
freeze = hours(2 * run362_o + 2 * run243_o + 0.7 + m4run, 2 * run362_m + 2 * run243_m + 0.7 + m4run)
aa = hours(cost["aa"][0], cost["aa"][1])
rescore = hours(cost["b1"][0], cost["b1"][1])
BUDGET.append(("R 建 v3 量尺", "3–4", freeze[0] + aa[0] + rescore[0] + 0.5, freeze[1] + aa[1] + rescore[1] + 0.5, 3.0, 1.0,
               "冻结 2 个长片、A/A、tip 重测、m4 kernel 普查"))
g_o = 2 * oracle362_o + 2 * 11 + 6 * run362_o + 10 * m4run + 10 * 4 * step362_m * 0.4 + 30 + cost["b1"][0]
g_m = 2 * oracle362_m + 2 * 11 + 6 * run362_m + 10 * m4run + 10 * 4 * step362_m + 30 + cost["b1"][1]
BUDGET.append(("G 造 oracle 门", "6–8", g_o / 60, g_m / 60, 6.0, 1.3, "oracle 冻结、362 帧上 6 个对照、单步与算子级度量、接入后 A/A"))
o_o = 9 * cost["b1"][0] + 20 * cost["screen"][0] + 8 * 60
o_m = 9 * cost["b1"][1] + 20 * cost["screen"][1] + 10 * 60
BUDGET.append(("O 优化", "10–12", o_o / 60, o_m / 60, 4.0, 1.25, "约 9 次准入、20 次初筛、worker 自测"))
q_o = cost["qual"][0] + 2 * run243_o * 1.08
q_m = cost["qual"][1] + 2 * run243_m * 1.08
BUDGET.append(("Q 验收", "1–2", q_o / 60, q_m / 60, 2.0, 1.0, "阶段验收档 + 243 帧 oracle 冻结 + 画面审阅"))
wall = lambda gpu, fixed, mult: gpu * mult + fixed
TOT_O = sum(b[2] for b in BUDGET)
TOT_M = sum(b[3] for b in BUDGET)
WALL_O = sum(wall(b[2], b[4], b[5]) for b in BUDGET)
WALL_M = sum(wall(b[3], b[4], b[5]) for b in BUDGET)


def pct(x):
    return f"{x:+.2%}".replace("-", "−")


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def h_or_min(m):
    return f"{m:.0f} min" if m < 60 else f"{m / 60:.1f} h"


# ---------------------------------------------------------------- chart 1: why 61 min/pair is low
def chart_price():
    W, H = 720, 380
    left, right, top, bottom = 58, 150, 26, 50
    fmax, ymax = 380.0, 90.0
    sx = lambda f: left + (W - left - right) * f / fmax
    sy = lambda m: top + (H - top - bottom) * (1 - m / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="c1t">',
           '<title id="c1t">1344×768 单进程耗时随帧数的变化：按帧线性外推 vs 两项拟合模型</title>']
    for m in (0, 30, 60, 90):
        out.append(f'<line x1="{left}" y1="{sy(m):.1f}" x2="{W - right}" y2="{sy(m):.1f}" class="grid"/>')
        out.append(f'<text x="{left - 8}" y="{sy(m) + 4:.1f}" class="tick" text-anchor="end">{m}</text>')
    for f in (0, 107, 243, 362):
        out.append(f'<text x="{sx(f):.1f}" y="{H - bottom + 18}" class="tick" text-anchor="middle">{f}</text>')
    out.append(f'<text x="{(left + W - right) / 2:.0f}" y="{H - 12}" class="axl" text-anchor="middle">生成帧数（24 fps）</text>')
    out.append(f'<text x="14" y="{top - 8}" class="axl">每次运行（min）</text>')
    fs = list(range(22, 363, 17))  # h3.c aligns frame counts to 17k+5, so only these lengths exist
    lo = [(f, run_s(f, 0.0) / 60) for f in fs]
    hi = [(f, run_s(f, s_high) / 60) for f in fs]
    mid = [(f, run_s(f, s_mid) / 60) for f in fs]
    band = "M" + " L".join(f"{sx(f):.1f},{sy(v):.1f}" for f, v in lo) + " L" + \
           " L".join(f"{sx(f):.1f},{sy(v):.1f}" for f, v in reversed(hi)) + " Z"
    out.append(f'<path d="{band}" class="band"/>')
    out.append('<path d="M' + " L".join(f"{sx(f):.1f},{sy(v):.1f}" for f, v in mid) + '" class="mod"/>')
    out.append(f'<path d="M{sx(0):.1f},{sy(0):.1f} L{sx(362):.1f},{sy(LIN_362 / 60):.1f}" class="lin"/>')
    out.append(f'<line x1="{sx(362):.1f}" y1="{top}" x2="{sx(362):.1f}" y2="{H - bottom}" class="mark"/>')
    # direct labels at the right edge
    ym, yl = sy(R362["mid"] / 60), sy(LIN_362 / 60)
    out.append(f'<text x="{sx(362) + 10:.1f}" y="{ym - 4:.1f}" class="ptl">模型 ≈{R362["mid"] / 60:.0f} min</text>')
    out.append(f'<text x="{sx(362) + 10:.1f}" y="{ym + 12:.1f}" class="rsub">区间 {R362["low"] / 60:.0f}–{R362["high"] / 60:.0f} min</text>')
    out.append(f'<text x="{sx(362) + 10:.1f}" y="{yl - 4:.1f}" class="ptl">线性 {LIN_362 / 60:.0f} min</text>')
    out.append(f'<text x="{sx(362) + 10:.1f}" y="{yl + 12:.1f}" class="rsub">= 61 min/对 的算法</text>')
    pts = [(22, 95.66, "s4 · 22 帧：1.6 min", None, "start", 6, 176),
           (107, M4_BASE, f"m4 · 107 帧：{M4_BASE / 60:.1f} min", None, "middle", 0, 236),
           (243, LT_243_PROCESS, f"243 帧长片：{LT_243_PROCESS / 60:.1f} min", "bring-up 实测", "end", -12, None)]
    for f, s, lab, sub, anchor, dx, ylab in pts:
        x, y = sx(f), sy(s / 60)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="dot"><title>{lab}（实测）</title></circle>')
        if ylab is None:
            out.append(f'<text x="{x + dx:.1f}" y="{y - 26:.1f}" class="ptl" text-anchor="{anchor}">{lab}</text>')
            out.append(f'<text x="{x + dx:.1f}" y="{y - 11:.1f}" class="rsub" text-anchor="{anchor}">{sub}</text>')
        else:
            out.append(f'<line x1="{x:.1f}" y1="{ylab + 6}" x2="{x:.1f}" y2="{y - 7:.1f}" class="leader"/>')
            out.append(f'<text x="{x + dx:.1f}" y="{ylab:.1f}" class="ptl" text-anchor="{anchor}">{lab}</text>')
    x243 = sx(243)
    out.append(f'<text x="{x243 + 10:.1f}" y="{sy(M4_BASE * 243 / 107 / 60) + 16:.1f}" class="rsub">线性只给 {M4_BASE * 243 / 107 / 60:.0f} min</text>')
    for f in fs:  # hover hit areas, one per valid length
        x0 = sx(max(0, f - 8.5))
        x1 = sx(min(fmax, f + 8.5))
        out.append(f'<rect x="{x0:.1f}" y="{top}" width="{x1 - x0:.1f}" height="{H - top - bottom}" class="hit">'
                   f'<title>{f} 帧：线性 {M4_BASE * f / 107 / 60:.1f} min · 模型 {run_s(f, s_mid) / 60:.1f} min'
                   f'（{run_s(f, 0) / 60:.1f}–{run_s(f, s_high) / 60:.1f}）</title></rect>')
    out.append('</svg>')
    return "\n".join(out)


# ---------------------------------------------------------------- chart 2: per-trial cost, two prices
def chart_cost():
    keys = ["today", "screen", "b1", "b0", "b2", "b3", "qual", "aa"]
    W, rowh, top = 720, 52, 18
    left, right = 210, 70
    H = top + rowh * len(keys) + 26
    xmax = 7.5
    sx = lambda h: left + (W - left - right) * h / xmax
    lab = {k: (l, s, c) for k, l, s, _, _, c in COMPOSITIONS}
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="c2t">',
           '<title id="c2t">每次 trial 的 GPU 时长：owner 参考价 vs 实测外推价</title>']
    for t in range(0, 8):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{top + rowh * len(keys) - 6}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{top + rowh * len(keys) + 10}" class="tick" text-anchor="middle">{t} h</text>')
    for i, key in enumerate(keys):
        y = top + i * rowh
        l, s, chosen = lab[key]
        out.append(f'<text x="{left - 12}" y="{y + 16}" class="rlab{" pick" if chosen else ""}" text-anchor="end">{esc(l)}</text>')
        out.append(f'<text x="{left - 12}" y="{y + 32}" class="rsub" text-anchor="end">{esc(s)}</text>')
        for j, (idx, slot) in enumerate(((0, "s1"), (1, "s2"))):
            v = cost[key][idx] / 60
            yy = y + 4 + j * 19
            w = max(sx(v) - left, 2)
            name = "owner 参考价" if idx == 0 else "实测外推价"
            out.append(f'<rect x="{left}" y="{yy}" width="{w:.1f}" height="16" rx="4" fill="var(--{slot})">'
                       f'<title>{esc(l)} · {name}：{h_or_min(cost[key][idx])}</title></rect>')
            out.append(f'<text x="{left + w + 6:.1f}" y="{yy + 12.5}" class="val">{h_or_min(cost[key][idx])}</text>')
    out.append('</svg>')
    return "\n".join(out)


# ---------------------------------------------------------------- chart 3: composition vs N (tip, per process)
comp = [
    ("s2 · 896×512×22", "N≈4.4k · 实测", 5.98, 16.76, 5.80, 5.17),
    ("m4 · 1344×768×107", "N≈34.5k · 实测", 8.06, 127.2, 347.4, 55.57),
    ("243 帧 · 1344×768", f"N≈{N_243T / 1000:.0f}k · 实测总量", 3.3, G * N_243T, LT_243_DENOISE - G * N_243T, 127.8),
    ("362 帧 · 1344×768", f"N≈{N_362 / 1000:.0f}k · 模型", FIXED_BASE - M4_SAVED, G * N_362,
     fit(N_362) * k(N_362, s_mid) - G * N_362, VAE_PER_FRAME * 362),
]
SEG = [("固定开销", "s1"), ("denoise 线性部分", "s2"), ("denoise 注意力", "s3"), ("视频 VAE 解码", "s4")]
ATT_362 = comp[3][4] / sum(comp[3][2:])


def chart_comp():
    W, rowh, top = 720, 54, 30
    left, right = 170, 26
    H = top + rowh * len(comp) + 8
    span = W - left - right
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="c3t">',
           '<title id="c3t">tip 的每进程时间构成随 token 数 N 的变化（100% 堆叠）</title>']
    for t in (0, 25, 50, 75, 100):
        x = left + span * t / 100
        anchor = "end" if t == 100 else "middle"
        out.append(f'<text x="{x:.1f}" y="{top - 10}" class="tick" text-anchor="{anchor}">{t}%</text>')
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
                       f'<title>{esc(lab)} · {name}：{v:,.1f} s（{100 * v / tot:.1f}%）</title></rect>')
            if w >= 52:
                cls = "seg" if slot in ("s1", "s2") else "segk"
                out.append(f'<text x="{x + gw / 2:.1f}" y="{y + 24}" class="{cls}" text-anchor="middle">{100 * v / tot:.0f}%</text>')
            x += w
        out.append(f'<text x="{W - right}" y="{y + 49}" class="rsub" text-anchor="end">合计 {tot:,.0f} s</text>')
    out.append('</svg>')
    return "\n".join(out)


legend_comp = '<div class="legend">' + "".join(f'<span><i style="background:var(--{s})"></i>{n}</span>' for n, s in SEG) + '</div>'
legend_cost = ('<div class="legend"><span><i style="background:var(--s1)"></i>owner 参考价（m4 19 min/对，362 帧 61 min/对）</span>'
               f'<span><i style="background:var(--s2)"></i>实测外推价（362 帧 ≈{PAIR["p362"][1] / 60:.1f} h/对）</span></div>')
legend_price = ('<div class="legend"><span><i class="ln dash"></i>按帧线性外推（参考价的算法）</span>'
                '<span><i class="ln solid"></i>两项拟合模型（阴影 = 区间）</span><span><i class="dt"></i>实测</span></div>')


def cost_table():
    out = ['<table><thead><tr><th>trial 组成</th><th class="num">参考价</th><th class="num">实测外推</th><th class="num">区间</th><th>说明</th></tr></thead><tbody>']
    for key, lab, sub, comp_, note, chosen in COMPOSITIONS:
        o, m, lo, hi = cost[key]
        rng = "—" if abs(hi - lo) < 1 else f"{h_or_min(lo)}–{h_or_min(hi)}"
        out.append(f'<tr class="{"hl" if chosen else ""}"><td>{esc(lab)}<br><span class="muted">{esc(sub)}</span></td>'
                   f'<td class="num">{h_or_min(o)}</td><td class="num">{h_or_min(m)}</td><td class="num">{rng}</td><td class="muted">{esc(note)}</td></tr>')
    out.append(f'<tr><td>整集 6 镜 × 1 对（仅作对照）<br><span class="muted">p243 + 5 × p362</span></td><td class="num">{h_or_min(EPISODE[0])}</td>'
               f'<td class="num">{h_or_min(EPISODE[1])}</td><td class="num">{h_or_min(EPISODE[2])}–{h_or_min(EPISODE[3])}</td>'
               '<td class="muted">5 个 362 帧镜头计算形状完全相同，测 1 个乘 5 即可；逐镜头跑不增加信息</td></tr>')
    out.append('</tbody></table>')
    out.append(f'<p class="cap">每对 = 1 次基线 + 1 次候选。预热（s1 22 帧，不计时）{WARM} min，构建与 prepare {OVH:.0f} min（trial 24 实测 62 s）。'
               f'm4 每对 {PAIR["m4"][1]:.1f} min 为 trial 24 实测；243 帧每对 {PAIR["p243"][1]:.0f} min 来自 bring-up 实测 2169 s/进程；'
               f'362 帧每对 {PAIR["p362"][1]:.0f} min（{PAIR["p362"][2]:.0f}–{PAIR["p362"][3]:.0f}）为模型值，尚未实测。</p>')
    return "\n".join(out)


def cadence_table():
    o, m = 0, 1
    return f"""<table><thead><tr><th></th><th class="num">今天</th><th class="num">v3 · 参考价</th><th class="num">v3 · 实测外推</th></tr></thead><tbody>
<tr><td>每个候选的 judge 时长</td><td class="num">≈40 min</td><td class="num">{h_or_min(cost["screen"][o] + cost["b1"][o])}</td><td class="num">{h_or_min(cost["screen"][m] + cost["b1"][m])}</td></tr>
<tr><td>一个候选任务（worker 部分 {WORKER_H:.1f} h 不变）</td><td class="num">≈3.5 h</td><td class="num">≈{task_h(o):.1f} h</td><td class="num">≈{task_h(m):.1f} h</td></tr>
<tr><td>初筛就被拒的候选</td><td class="num">≈3.2 h</td><td class="num">≈{WORKER_H + cost["screen"][o] / 60:.1f} h</td><td class="num">≈{WORKER_H + cost["screen"][m] / 60:.1f} h</td></tr>
<tr><td>GPU 串行上限：每 24 h 准入次数</td><td class="num">≈36</td><td class="num">≈{per_day(o):.0f}</td><td class="num">≈{per_day(m):.0f}</td></tr>
<tr><td>准入里每多 1 对 362 帧</td><td class="num">—</td><td class="num">+{PAIR["p362"][o] / 60:.1f} h</td><td class="num">+{PAIR["p362"][m] / 60:.1f} h</td></tr>
</tbody></table>"""


def budget_table():
    out = ['<table><thead><tr><th>阶段</th><th class="num">任务</th><th class="num">GPU · 参考价</th><th class="num">GPU · 实测外推</th><th class="num">墙钟 · 实测外推</th><th>主要成本</th></tr></thead><tbody>']
    for name, tasks, go, gm, fixed, mult, note in BUDGET:
        out.append(f'<tr><td>{name}</td><td class="num">{tasks}</td><td class="num">≈{go:.0f} h</td><td class="num">≈{gm:.0f} h</td>'
                   f'<td class="num">≈{wall(gm, fixed, mult):.0f} h</td><td class="muted">{note}</td></tr>')
    out.append(f'<tr><td><b>合计</b></td><td class="num"><b>≈20–26</b></td><td class="num"><b>≈{TOT_O:.0f} h</b></td><td class="num"><b>≈{TOT_M:.0f} h</b></td>'
               f'<td class="num"><b>≈{WALL_M:.0f} h</b></td><td class="muted">参考价下墙钟约 {WALL_O:.0f} h；建议任务上限 30</td></tr>')
    out.append('</tbody></table>')
    return "\n".join(out)


CSS = r"""
/* One reading column, a review memo. Conclusions first; then cost, composition, dependencies, ledger, stage 2, decisions. */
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
.wrap{max-width:900px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:28px}
header{display:grid;gap:10px}
.eyebrow{font:600 12px/1.4 var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:700 30px/1.25 var(--f-display);margin:0;text-wrap:balance}
h2{font:700 21px/1.35 var(--f-display);margin:0;text-wrap:balance}
h3{font:600 16px/1.4 var(--f-display);margin:18px 0 4px}
p{margin:0}
.lede{color:var(--muted);max-width:70ch}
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
.legend i.ln{width:22px;height:0;border-radius:0;border-top:2px solid var(--s1);vertical-align:4px}
.legend i.ln.dash{border-top-style:dashed}
.legend i.ln.solid{border-top-color:var(--s2)}
.legend i.dt{width:10px;height:10px;border-radius:50%;background:var(--ink)}
svg text{font-family:var(--f-body)}
.tick{font-size:11px;fill:var(--muted)}
.rlab{font-size:13px;fill:var(--ink);font-weight:600}
.rlab.pick{fill:var(--tally)}
.rsub{font-size:11px;fill:var(--muted)}
.val{font-size:12px;fill:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.seg{font-size:12px;fill:#ffffff;font-weight:700}
.segk{font-size:12px;fill:#15181d;font-weight:700}
.axl{font-size:12px;fill:var(--muted)}
.ptl{font-size:13px;fill:var(--ink);font-weight:600}
.grid{stroke:var(--rule);stroke-width:1}
.mark{stroke:var(--muted);stroke-width:1;stroke-dasharray:2 4}
.leader{stroke:var(--muted);stroke-width:1}
.band{fill:var(--s2);opacity:.18}
.mod{fill:none;stroke:var(--s2);stroke-width:2}
.lin{fill:none;stroke:var(--s1);stroke-width:2;stroke-dasharray:6 5}
.dot{fill:var(--ink);stroke:var(--surface);stroke-width:2}
.hit{fill:transparent}
.roof-b{fill:none;stroke:var(--muted);stroke-width:2}
.tablewrap{overflow-x:auto;min-width:0}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font:600 12px/1.4 var(--f-mono);color:var(--muted);letter-spacing:.03em}
td.muted,.muted{color:var(--muted)}
tr.hl td{background:var(--soft)}
code,.mono{font-family:var(--f-mono);font-size:12.5px;background:var(--code);padding:1px 5px;border-radius:4px}
pre{font-family:var(--f-mono);font-size:12.5px;line-height:1.6;background:var(--code);padding:12px 14px;border-radius:8px;margin:0;overflow-x:auto}
details{border-top:1px solid var(--rule);padding-top:10px}
summary{cursor:pointer;font-weight:600;color:var(--ink)}
summary:focus-visible,a:focus-visible{outline:2px solid var(--tally);outline-offset:2px}
details[open] summary{margin-bottom:10px}
ol.steps{margin:0;padding-left:1.4em;display:grid;gap:8px}
ul{margin:0;padding-left:1.2em;display:grid;gap:6px}
.decide{display:grid;gap:10px}
.decide>div{display:grid;grid-template-columns:3.2em 1fr;gap:8px;align-items:start;border-bottom:1px solid var(--rule);padding-bottom:10px}
.decide .id{font:700 13px/1.6 var(--f-mono);color:var(--tally)}
.who{font:600 11px/1 var(--f-mono);padding:3px 6px;border-radius:4px;background:var(--soft);color:var(--muted);white-space:nowrap}
.who.owner{background:var(--tally-soft);color:var(--tally)}
@media (max-width:560px){h1{font-size:24px}section{padding-left:16px;padding-right:16px}}
"""

o_b1, m_b1 = cost["b1"][0], cost["b1"][1]
HTML = f"""<title>MiniMax-H3 第二阶段提案</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500;700&family=Noto+Sans+SC:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
  <div class="eyebrow">minimax-h3-native-m5ultra · 给 owner 审阅 · 2026-11-28 · 第 2 版（方案 B）</div>
  <h1>判题集改为生产形状：组成、代价、依赖与 Stage 2 规格</h1>
  <p class="lede">owner 选了方案 B：判题集不再是 6×22 帧，改为生产形状。下面是组成（manager 定）、每次 trial 的代价、要改的东西和归属、旧 ledger 的处置，以及在新量尺上标定 oracle 参照门的 Stage 2 规格。<b>未开新预算，未做任何 GPU 工作，未改 judge、testdata 或 judge.json。</b></p>
  <div class="status"><span class="pill tally">待 owner 决定 7 项</span><span class="pill tally">362 帧耗时未实测：先测再定价</span><span class="pill">未开新预算</span><span class="pill">第 1 版见 git 874db3f4</span></div>
</header>

<section>
  <h2>结论</h2>
  <ol class="concl">
    <li><span><b>组成（manager 定）：准入 = 1 个 362 帧生产长片 × 1 对 + m4-water-107 × 2 对 + 1 次不计时的 22 帧预热。</b>长片 <code>p4-water-362</code> 是 s4-water 原样延长到 1344×768×362（fl2va，沿用 m4 已冻结的锚点）。m4 的第 1 对兼作初筛，回退或不一致就停。243 帧 t2v 镜头 <code>p1-establish-243</code> 只进阶段验收。不再有计时的 22 帧 cell，也不再求和。</span></li>
    <li><span><b>参考价里 362 帧那一项偏低约 2.5 倍。</b>61 min/对是 m4 按帧数线性外推的结果，但注意力随 N² 增长：bring-up 实测的 243 帧长片单进程 2169 s，已是线性外推（{M4_BASE * 243 / 107:.0f} s）的 {LT_243_PROCESS / (M4_BASE * 243 / 107):.1f} 倍。按两项拟合，362 帧（N≈{N_362 / 1000:.0f}k）单次约 <b>{R362["mid"] / 60:.0f} min（{R362["low"] / 60:.0f}–{R362["high"] / 60:.0f}）</b>，一对约 <b>{PAIR["p362"][1] / 60:.1f} h</b>。R 阶段冻结时的第一次 p362 基线运行就是实测；owner 也可以先单独授权这一次运行（约 {R362["mid"] / 60:.0f} min GPU）来定价。若单次超过 90 min，本提案重新报价。</span></li>
    <li><span><b>每次准入：参考价 {h_or_min(o_b1)}，实测外推 {h_or_min(m_b1)}。</b>worker 迭代只用初筛（≈20 min，和今天的 fast 一样），任务末尾提交一次准入。候选任务从 3.5 h 变为约 {task_h(1):.1f} h（参考价 {task_h(0):.1f} h）；GPU 只能串行跑，每天最多约 {per_day(1):.0f} 次准入。准入里每多 1 对 362 帧就多 {PAIR["p362"][1] / 60:.1f} h，所以 1 对就是节奏允许的上限。</span></li>
    <li><span><b>pinned baseline 的二进制建议不动，失效的是它在 v2 上的数字。</b>baseline commit 9fd52a1e / 二进制 8040a0c6 / 源 digest 6fe9b940 与 cell 无关，留着可以让 v2、v3 共用同一个基线。失效的是 judge.json 里的参考中位数和噪声带。冻结捕获要出 v3：s1、m4 条目沿用并各复核 1 次，新增 2 个长片。judge.json 需要 owner 改两次（安装 v3、A/A 后写入噪声）。其余改动集中在一次 owner 授权的 infra 提交里，共 13 项，见 C。</span></li>
    <li><span><b>旧 ledger：trial 1–24 原样保留，作为量尺 v2 的记录，不重写。</b>新 trial 从 25 继续编号，带 <code>ruler: "v3"</code>。v2 的 ADMITTED 不计入 v3。v2 的配置和捕获按 sha 归档，<code>gate_judge</code> 保留 v2 路径，fa12c653 的 v2 判定仍可复算。tip 在 v3 上重新打分，预计 {pct(TIP_V3)}，落在噪声内。</span></li>
    <li><span><b>Stage 2 顺序：R 建 v3 量尺 → G 在 m4 与 362 帧上标定 oracle 参照门 → O 优化（int8 注意力优先，362 帧上注意力约占 {ATT_362:.0%}）→ Q episode 加权验收。</b>按 owner 确认的读法，取消的是以 stock int8 为参照的那一套，以 oracle 为老师的单步评估保留。粗估 GPU 约 {TOT_M:.0f} h（参考价约 {TOT_O:.0f} h），墙钟约 {WALL_M / 24:.1f} 天，任务 20–26 个。<b>预算未开</b>，等 R 的第一个实测数再定。</span></li>
  </ol>
</section>

<section>
  <h2>A · 每次 trial 的代价</h2>
  <h3>为什么 61 min/对偏低</h3>
  <div class="fig">{legend_price}{chart_price()}
    <p class="cap">基线臂单进程耗时。模型 = 固定开销 {FIXED_BASE:.1f} s + 视频 VAE {VAE_PER_FRAME:.3f} s/帧 + denoise（t = g·N + a·N²，g = 3.672e-3，a = 2.915e-7，在 s2 与 m4 上定参，预测 s4-22 误差 1.2%）。
    N 按 vendored h3.c 计算：文本行 + 2 × round(F·40/24) 音频行 + latent_t × 1008 视频行，fl2va 另加 1008 行条件帧。拟合对 243 帧实测偏低 5–9%，阴影的上沿把这部分超额按 N 线性外推，下沿不外推。实测点：s4-22 为 trial 1/23 基线，m4 为 trial 24 基线，243 帧为 bring-up 长片探针（t2v）。</p>
  </div>
  <h3>两种价格下的各档 trial</h3>
  <div class="fig">{legend_cost}{chart_cost()}</div>
  <details><summary>代价数据表</summary><div class="tablewrap">{cost_table()}</div></details>
  <h3>对迭代节奏的影响（组成 B-1）</h3>
  <div class="tablewrap">{cadence_table()}</div>
  <p class="cap">"今天"取 owner 给的 3.5 h（其中 judge 约 40 min）。准入期间 worker 只是等待（request 超时要从 2 h 改到 ≥ 6 h）。每日上限只算 judge 占用 GPU，worker 自测还会再挤占一部分。</p>
</section>

<section>
  <h2>B · 组成与准入规则（manager 定）</h2>
  <div class="tablewrap"><table><thead><tr><th>cell</th><th>形状 · 模式</th><th>角色</th><th class="num">对数</th><th>逐字节检查</th></tr></thead><tbody>
    <tr><td><code>s1-establish</code></td><td>896×512×22 · t2v</td><td>预热，不计时；也是 t2v 路径的正确性检查</td><td class="num">1 次候选</td><td>是</td></tr>
    <tr><td><code>m4-water-107</code></td><td>1344×768×107 · fl2va</td><td>第 1 对 = 初筛与提前停止；两对中位数只报告，不设门槛（107 帧不是生产形状）</td><td class="num">2</td><td>是</td></tr>
    <tr class="hl"><td><code>p4-water-362</code>（新）</td><td>1344×768×362 · fl2va</td><td><b>唯一的增益门槛</b>；代表 5 个 362 帧镜头（计算形状相同）</td><td class="num">1</td><td>是</td></tr>
    <tr><td><code>p1-establish-243</code>（新）</td><td>1344×768×243 · t2v</td><td>只在阶段验收；候选改了 t2v 专属路径时按需加测</td><td class="num">验收 1</td><td>是</td></tr>
    <tr><td>其余 5 个 22 帧 cell</td><td>896×512 / 1344×768 · 22</td><td>不再判题，只留给 lane 本地开发用</td><td class="num">—</td><td>—</td></tr>
  </tbody></table></div>
  <pre>screen         预热 + m4 第 1 对                                   → SCREENED / REJECTED
               REJECTED：任一运行不逐字节一致，或 m4 change &gt; +noise.m4
admission      先跑 screen 部分，REJECTED 即停（输家只付 20 min）
               再跑 m4 第 2 对、p362 一对
               ADMITTED：全部逐字节一致（G 批准后：或通过 oracle 门）
                         且 p362 change &lt; −bar.p362             （唯一的增益判断，不求和）
               m4 两对中位数只报告，不设门槛
qualification  episode 加权 (Δ243 + 5·Δ362) / (T243 + 5·T362)，只在阶段末

提交准入的前提（写进任务模板）：初筛里 m4 已有超出 noise.m4 的收益；
专为长序列设计的 kernel 可由 manager 豁免</pre>
  <ul>
    <li><b>为什么是 362 而不是 243 当门槛：</b>episode 是 1×243 + 5×362 帧，362 帧镜头约占 episode 时长的 {5 * R362["mid"] / (LT_243_PROCESS + 5 * R362["mid"]):.0%}。t2v 与 fl2va 走同一个 DiT，t2v 只少了条件帧与 VAE 编码，所以 p362 的计时覆盖了 t2v 的计算路径；t2v 的正确性由预热检查。</li>
    <li><b>为什么保留 m4、又不让它设门槛：</b>初筛只要 20 min，能先拦下不一致和明显回退的候选，不必为它们付 {PAIR["p362"][1] / 60:.1f} h 的长片。没有收益的候选靠提交前提挡在准入之外：收益集中在注意力上的候选，在 m4 上至少能看到 p362 收益的 {comp[1][4] / sum(comp[1][2:]) / ATT_362:.0%}（注意力占比 {comp[1][4] / sum(comp[1][2:]):.0%} 对 {ATT_362:.0%}），所以这个前提不会误拦真正的长片收益。但 107 帧本身也不是生产形状，一个只在长序列上占优的 kernel 不应因 m4 而被拒，所以 m4 不设通过门槛。它还给出 107 与 362 两个 N 点，能看出收益随长度变大还是变小。</li>
    <li><b>顺序效应：</b>只有 1 对时 AB/BA 无法在同一 trial 内抵消。先按 trial 编号奇偶交替顺序；A/A 用 AB+BA 两对实测顺序效应，若超过 bar/3，准入改为 B-3（+{PAIR["p362"][1] / 60:.1f} h）。上阶段的页缓存顺序效应约 5 s/进程，在 362 帧上只占 0.1%。</li>
    <li><b>门槛：</b>bar.p362 与 noise.m4 都由 v3 的 A/A 给出，形式见 D1。</li>
  </ul>
</section>

<section>
  <h2>C · 依赖清单与归属</h2>
  <div class="tablewrap"><table><thead><tr><th>#</th><th>依赖</th><th>要改什么</th><th>是否失效</th><th>谁做</th></tr></thead><tbody>
    <tr><td>1</td><td><code>testdata/h3-cases.json</code></td><td>v3：新增 <code>production_cells</code>（p4-water-362、p1-establish-243）；m4 与 6 个 22 帧 cell 保留</td><td>出新版本</td><td><span class="who owner">owner</span> manager 起草 diff</td></tr>
    <tr><td>2</td><td><code>testdata/h3-baseline-capture.json</code></td><td>v3：s1、m4 条目沿用（同一 stock 二进制，各复核 1 次）；2 个长片各跑 2 次并要求逐字节一致；v2 文件按 sha 归档，只供复算</td><td>v2 只供复算</td><td><span class="who owner">owner</span> 跑 freeze，≈{freeze[1]:.1f} h GPU（参考价 {freeze[0]:.1f} h）</td></tr>
    <tr><td>3</td><td><code>freeze.py</code></td><td>加 <code>--cells</code> 增量模式：只冻新 cell，沿用已冻的锚点。不加的话整套重冻，GPU 多约 1.2 h</td><td>改</td><td><span class="who">infra 提交</span></td></tr>
    <tr><td>4</td><td>参考存储（reference store）</td><td>加入 2 个长片的基线帧，约 1.9 GB；旧 store 照 freeze 的规则移到一边</td><td>扩充</td><td><span class="who owner">owner</span> 随 2 一起</td></tr>
    <tr class="hl"><td>5</td><td>pinned baseline<br><span class="muted">9fd52a1e / 8040a0c6 / 6fe9b940</span></td><td>不变。它是引擎版本，与判哪些 cell 无关；不动它就不用重建，v2 与 v3 共用一个基线</td><td><b>不失效</b></td><td>—</td></tr>
    <tr><td>6</td><td>judge.json 里的 v2 数字</td><td><code>reference_baseline_medians_s</code>（trial 1）、<code>noise</code>（cell 1.5% / suite 3%）→ v3 A/A 给出的 noise.m4、noise.p362、bar.p362、长片参考中位数</td><td>失效</td><td><span class="who owner">owner</span> 第二次编辑</td></tr>
    <tr><td>7</td><td>judge.json 其余字段</td><td>pins（judge 与 evaluator 的新 sha）、<code>lane_branch</code> → stage 2 集成分支、<code>ruler: "v3"</code>、（若批 D2）incumbent 策略；baseline、prepare_max_bytes、memory_guard 不变</td><td>改</td><td><span class="who owner">owner</span> 安装 manager 起草的 <code>judge.json.v3-proposed</code> 与逐字段 diff；v2 配置 1b87bdc6 归档</td></tr>
    <tr><td>8</td><td><code>orchestrate/minimax_h3_judge.py</code></td><td>TIERS → screen / admission / qualification / aa；decide v3（p362 是唯一的增益门槛，m4 只用于提前停止，不求和）；每行写 ruler；request 默认超时 2 h → 6 h，各档 budget 重设；准入内提前停止；逐字节一致的运行在哈希后删帧；可选的 incumbent 计时臂</td><td>改</td><td><span class="who">infra 提交</span> fresh opus 审阅 + re-pin + A/A</td></tr>
    <tr><td>9</td><td><code>gate_judge.py</code></td><td>按 ruler 分支：v3 行用 admission 档和 v3 cell；保留 v2 分支，<code>--commit fa12c653</code> 仍复算出 v2 的 ADMITTED；重钉 <code>JUDGE_CONFIG_SHA256</code></td><td>改</td><td><span class="who">infra 提交</span> main 与 lane 只能有一份</td></tr>
    <tr><td>10</td><td><code>contracts / smoke / gate / runner / bench</code></td><td>注册 production cell，扩大 <code>cell()</code> 的查找范围；smoke 的 <code>FROZEN_CELLS</code> 与 capture 的 cell 集合检查；runner <code>--cell</code> 目前只接受 6 个 22 帧 cell；lane 本地 gate 默认不跑长片</td><td>改</td><td><span class="who">infra 提交</span></td></tr>
    <tr><td>11</td><td>lane 对齐</td><td>从 main（已含新 gate_judge）开 stage 2 集成分支，judge 指向它；旧 lane <code>owner/minimax-h3-native-engine</code> 冻结，不再合入</td><td>改</td><td><span class="who owner">owner</span> 随 7 一起</td></tr>
    <tr><td>12</td><td><code>OBJECTIVE.md</code>、<code>TEMPLATE-native.md</code></td><td>workload_coverage v3（episode 权重：362 镜 ≈{5 * R362["mid"] / (LT_243_PROCESS + 5 * R362["mid"]):.2f}，243 镜 ≈{LT_243_PROCESS / (LT_243_PROCESS + 5 * R362["mid"]):.2f}）；删掉"长片不判"；worker 只用 screen，任务末尾提交 admission 并等待；任务墙钟 +3 h</td><td>改</td><td><span class="who">infra 提交</span></td></tr>
    <tr><td>13</td><td>磁盘</td><td>不删帧时每次准入 ≈3.6 GB、验收 ≈7.3 GB（362 帧 PPM 每次 1.12 GB）；按 8 的删帧规则每次 &lt; 0.1 GB；oracle 参考帧 ≈2.2 GB</td><td>—</td><td>judge</td></tr>
  </tbody></table></div>
  <h3>R 阶段的执行顺序</h3>
  <ol class="steps">
    <li>owner 批准本提案（D1–D7）。</li>
    <li>infra 提交（owner 授权，manager 写，fresh opus 审阅）：第 3、8、9、10、12 项，外加测试，其中必须包括"trial 23 在 v2 上仍复算为 ADMITTED"。</li>
    <li>owner：h3-cases.json v3（第 1 项）。</li>
    <li>owner：增量冻结（第 2、4 项）。<b>第一次 p362 基线运行就是定价</b>：单次超过 90 min 或峰值内存超过 84 GB 就停下，重新提案。</li>
    <li>owner：安装 judge.json v3（第 7、11 项），归档 v2 的配置与捕获，写 <code>ruler-v2-manifest.json</code>。</li>
    <li>A/A（候选 = 基线 commit）：m4 × 3 对 + p362 × 2 对（AB+BA），≈{aa[1]:.0f} h（参考价 {aa[0]:.0f} h）。之后 owner 写入噪声（第 6 项），重钉配置。</li>
    <li>tip fa12c653 在 v3 上重新打分，结果追加到 CLOSURE-REPORT；在 m4 形状上做一次 kernel 普查，确认注意力占比 ≥ 60%。</li>
  </ol>
</section>

<section>
  <h2>D · 旧 ledger（trial 1–24）的处置</h2>
  <ul>
    <li><b>原样保留。</b><code>~/Research/minimax-h3-judge/ledger/trials.jsonl</code> 的 24 行不重写，也不补字段；没有 <code>ruler</code> 字段的行一律按 v2 解读。</li>
    <li><b>同一文件，从 25 继续编号。</b>trial 号保持全局唯一，证据链接不用改；v3 judge 每行写 <code>ruler: "v3"</code>。</li>
    <li><b>判定不跨量尺。</b>v2 的 ADMITTED（包括 trial 23 的 −28.66%）在 v3 上不算数。tip 在 R 阶段第 7 步重新打分，预计 {pct(TIP_V3)}（{M4_SAVED:.1f} s / {R362["mid"]:.0f} s）。它仍是 Stage 2 的种子：逐字节一致、无回退，峰值内存从 24.1 GB 降到 11.9 GB。</li>
    <li><b>保留复算能力。</b>归档 v2 的 judge.json（1b87bdc6；lane 副本钉的 22550557）和 v2 capture 的 sha，写入 <code>ruler-v2-manifest.json</code>；<code>gate_judge</code> 保留 v2 分支。</li>
    <li><b>CLOSURE-REPORT 加注</b>：−28.66% 标为"量尺 v2（6×22 帧求和）"，v3 分数出来后追加。</li>
    <li><b>trial 目录</b>（24 个，17 GB）：所有 <code>receipt.json</code> 都保留；帧只留 trial 23（final-qualification-a-full-1）、trial 24（-milestone-1）和 A/A（aa-v2-full-1），其余删帧约省 14 GB。需 owner 同意（D6）。</li>
  </ul>
</section>

<section>
  <h2>E · Stage 2 规格（提案，预算未开）</h2>
  <p><b>目标：</b>在不改模型计算量的前提下（--layers / --reuse / --core-reuse / --token-reduction 照旧禁用），缩短 owner 生产 episode 的生成时间。度量用 v3 量尺；数值有变化的候选必须过 oracle 参照门。种子 = tip fa12c653（main 8a01611f）。</p>
  <h3>阶段与退出条件</h3>
  <ol class="steps">
    <li><b>R · 建 v3 量尺。</b>完成 C 中的 7 步。退出：p362 实测价在 90 min 以内，A/A 给出噪声与顺序效应，tip 重新打分，普查确认注意力占比。任一不成立就重新规划。</li>
    <li><b>G · 造 oracle 门，在 v3 cell 上标定。</b>
      <ul>
        <li><b>oracle</b>（D4）：推荐"BF16 权重与激活 + 现有 NAX BF16 注意力（FP32 累加）"，用现有 <code>--use-slower-bf16-*</code> 回退去掉 int8 GEMM。362 帧单次约 {oracle362_m:.0f} min；重复运行要逐字节一致；在 m4、p362 上各冻结一次，验收前再冻结 p243。</li>
        <li><b>度量</b>：超额误差 = d(候选, oracle) − d(stock, oracle)。三类：M1 帧级，直接用准入运行的帧，<b>不额外花 GPU</b>；M2 单步级，以 oracle 状态为输入，在前、中、后段抽 4 步，362 帧上每个候选约 {4 * step362_m:.0f} min；M4 算子级，在 oracle 轨迹上截取生产 N 的真实激活，几分钟。</li>
        <li><b>对照</b>：正例 = stock、各 bf16 回退、逐字节一致的改路由、一个 BF16 flash 注意力；反例 = 按张量定标的 int8 注意力、4/6 bit QK、单 block 1/2/5% 扰动（前/中/后段）、--layers 46。在 p362 上跑 6 个，其余在 m4 上跑。</li>
        <li><b>标定在 v3 上做</b>：阈值定在 p362 上，再在 m4 上复核。s2 只用来展示 s2→m4→p362 的 N 趋势，不用来定阈值，因为注意力误差随 N 增长，短 cell 上定的阈值到生产会偏松。通过条件：至少一类度量在 p362 上让最差正例与最好反例分开 ≥ 3 倍。</li>
        <li>退出：校准报告 + fresh opus 同意阈值 + owner 批准 → 接入 judge 并做一次 A/A。若没有任何度量能分开，记为 STOP：Stage 2 只做逐字节一致的候选，并提前收尾。</li>
      </ul></li>
    <li><b>O · 优化，按生产占比排序。</b>计时对照臂按 D2 设定；每个候选先初筛，再准入。</li>
    <li><b>Q · 验收。</b>跑阶段验收档（episode 加权），p362 与 p243 过 oracle 门，做画面审阅（D5），然后 promote。</li>
  </ol>
  <h3>方向排序（以 362 帧镜头的模型构成计）</h3>
  <div class="fig">{legend_comp}{chart_comp()}
    <p class="cap">tip 的每进程时间。s2、m4 为 trial 23/24 实测分段；243 帧为 bring-up 实测总量，denoise 内部按拟合拆分；362 帧为模型值。</p>
  </div>
  <div class="tablewrap"><table><thead><tr><th>方向</th><th class="num">362 帧占比</th><th>当前效率（s2 kernel 普查）</th><th class="num">上限</th><th>需要 oracle 门</th></tr></thead><tbody>
    <tr class="hl"><td>int8 注意力（236 vs 125 TOPS）</td><td class="num">≈{ATT_362:.0%}</td><td>SDPA BF16 ≈86% 峰值</td><td class="num">≈ −40%（上界）</td><td>是</td></tr>
    <tr><td>BF16 注意力新 kernel（NAX flash）</td><td class="num">≈{ATT_362:.0%}</td><td>同上</td><td class="num">≈ −8…−12%</td><td>是（累加顺序变了）</td></tr>
    <tr><td>视频 VAE 解码</td><td class="num">≈{comp[3][5] / sum(comp[3][2:]):.0%}</td><td>95.8% 在 MPSGraph</td><td class="num">≈ −2%</td><td>视实现而定</td></tr>
    <tr><td>int8 GEMM</td><td class="num">≈{comp[3][3] / sum(comp[3][2:]):.0%}</td><td>≈90% int8 峰值</td><td class="num">≈ −1%</td><td>是</td></tr>
    <tr><td>剩余固定开销</td><td class="num">≈{comp[3][2] / sum(comp[3][2:]):.1%}</td><td>—</td><td class="num">≈0</td><td>建议直接关闭</td></tr>
  </tbody></table></div>
  <p class="cap">−2% 与 −1% 的方向单独很可能过不了 bar.p362，应打包成一个候选再送判。</p>
  <h3>预算估计（未开，供 owner 核定）</h3>
  <div class="tablewrap">{budget_table()}</div>
  <p class="cap">GPU 串行，并行 worker 不能缩短 GPU 受限的阶段。G 的 oracle 若选新建 FP32 注意力路径（D4 的另一选项），362 帧单次约 4–5 h，G 阶段 GPU 约翻一倍。</p>
  <h3>风险</h3>
  <ul>
    <li>oracle 门可能像 Layer N、Layer T 一样标定失败；G 的退出条件就是为此及早止损。</li>
    <li>在 N≈{N_362 / 1000:.0f}k 时，int8 注意力要在 {N_362 / 1000:.0f}k 个 key 上做 softmax，QK 量化误差会被放大，可能需要按块定标与平滑，也可能过不了门。</li>
    <li>362 帧的耗时与峰值内存都是外推值；R 的第 4 步先测。</li>
    <li>上阶段两次非逐字节一致，都出现在加了并发显存或 GPU 活动的候选上。新 kernel 需先连续 8 次精确通过 pair-1 状态的 s4 运行。</li>
  </ul>
</section>

<section>
  <h2>需要 owner 决定</h2>
  <div class="decide">
    <div><span class="id">D1</span><p>p362 增益门槛的形式：推荐 bar.p362 = max(1%, 3×A/A 波动)，或沿用 max(3%, 3×A/A)。3% 在 362 帧上是 {0.03 * R362["mid"]:.0f} s，会把 VAE 这类约 −2% 的杠杆拦在外面。</p></div>
    <div><span class="id">D2</span><p>计时对照臂：推荐用当前 incumbent（最近一次 v3 ADMITTED 的集成 tip），正确性仍以冻结的 stock capture 为准；或继续用 stock。和 stock 比，测到的是累计收益而不是这个候选的增量：一个比 tip 慢、但比 stock 快的候选也会被接纳。每次准入 3 h，这种误判代价很高。</p></div>
    <div><span class="id">D3</span><p>冻结方式：推荐增量冻结（要改 freeze.py，第 3 项）；或整套重冻（不改 freeze.py，GPU 多约 1.2 h）。</p></div>
    <div><span class="id">D4</span><p>oracle 的定义：推荐 BF16 权重/激活 + 现有 NAX BF16 注意力（FP32 累加），362 帧单次约 {oracle362_m:.0f} min；或新建 FP32 注意力路径，更准，但单次约 4–5 h，还要开发与审阅。</p></div>
    <div><span class="id">D5</span><p>非逐字节一致候选的画面审阅：fresh opus 视觉审阅，还是 owner 本人。</p></div>
    <div><span class="id">D6</span><p>旧 trial 目录删帧（保留 trial 23、24 与 A/A 的帧，所有 receipt 都保留），约省 14 GB。</p></div>
    <div><span class="id">D7</span><p>预算：等 p362 的实测价出来后，再核定窗口、任务上限、模型池与单任务成本上限。可以先只授权一次 p362 基线运行（约 {R362["mid"] / 60:.0f} min GPU）用于定价，其余等报价后再批。</p></div>
  </div>
</section>
</div>
"""

out = Path(__file__).resolve().parents[1] / "PROPOSAL-20261128-ruler-and-stage2.html"
out.write_text(HTML)
print(out, len(HTML))
print(f"N362={N_362} N243f={N_243F} N243t={N_243T} s_mid={s_mid:.4f} s_high={s_high:.4f}")
print("R362 min:", {k_: round(v / 60, 1) for k_, v in R362.items()}, "lin362 min", round(LIN_362 / 60, 1))
print("pair min:", {k_: tuple(round(x, 1) for x in v) for k_, v in PAIR.items()})
print("cost min:", {k_: tuple(round(x) for x in v) for k_, v in cost.items()}, "episode", tuple(round(x) for x in EPISODE))
print(f"task_h owner={task_h(0):.2f} mid={task_h(1):.2f} per_day owner={per_day(0):.1f} mid={per_day(1):.1f} tip_v3={TIP_V3:+.3%} att362={ATT_362:.3f}")
print("budget:", [(b[0], round(b[2], 1), round(b[3], 1), round(wall(b[3], b[4], b[5]), 1)) for b in BUDGET], round(TOT_O), round(TOT_M), round(WALL_O), round(WALL_M))
print(f"freeze h {freeze}, aa h {aa}, oracle362 {oracle362_o:.0f}/{oracle362_m:.0f} min, step362 {step362_m:.1f} min")
