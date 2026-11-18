#!/usr/bin/env python3
"""dlite verify forward shape grid (issue #524): rows R x batch B x ctx on the M4 target.

The contract is `runs/dlite-verify-shape-grid-20261118/META.md` (committed and pushed
before any device run). This file implements it without changing a threshold:

* grid, inputs, timing (5 warm + 30 timed, `mx.synchronize()` around each rep,
  `mx.eval(argmax, taps)`), two fresh processes per ctx in forward and reverse order;
* guards G1-G3, the anchor drift rule, per-point swapout and the RSS cap;
* decisions D1-D4, including the 2000-draw rep-resampling bootstrap for D1.

B = 1 calls the production `Target.forward` with the production `_GdnTaps` installed, as
`Engine.__init__` does (the draft weights are not loaded: the verify forward never reads
them). B > 1 calls `batch_forward`, the probe's line-for-line copy of `Target.forward`
with `toks[None]` replaced by a `[B, R]` batch. The cache is put back with the production
`_snapshot`/`_restore` after every rep, outside the timed region.

Segments are timed in isolation on operands captured from one real forward at the same
shape: every `nn.Linear` call of the 32 layers, each GDN layer's `gated_delta_kernel`
operands (the production taps plus the pre-forward state), each full-attention SDPA call,
and lm_head on a `[B*R, 2560]` input. MLX may run independent kernels concurrently, which
would hide the serial dependence the real forward has, so each op's first input is chained
to the previous op's output by adding a zero read from it. The chain itself is timed as a
`glue_*` control; segment values are the raw chained medians.

    python3 probe/dlite_verify_shape_grid.py                 # plan; no MLX, no device
    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      <py> probe/dlite_verify_shape_grid.py --window --model DIR --draft DIR --archive DIR
    python3 probe/dlite_verify_shape_grid.py --summarize --archive DIR
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CTXS = (512, 4096)
JUDGE_CTX = 4096
ROW_RS = (1, 2, 4, 8, 12, 16, 24, 32)
BATCH_BS = (2, 4)
BATCH_RS = (1, 4, 8)
SEG_SHAPES = ((1, 1), (1, 8), (1, 32), (4, 8))
SEGMENTS = ("linear", "gdn", "sdpa", "lm_head")
GLUE = ("glue_linear", "glue_gdn", "glue_sdpa")
ANCHOR = (1, 8)
MAX_B = max(BATCH_BS)
TOKEN_MARGIN = 32
WARM, TIMED = 5, 30

D1_RS = (8, 12, 16, 24, 32)
D1_BREAK_EVEN_MS_PER_ROW = 1.3869
D1_BOOT = 2000
D1_SEED = 524
D2_OPEN_T2, D2_OPEN_T4, D2_CLOSED_T2 = 1.6, 2.5, 1.3
DRAFT_MS, SELECT_MS = 17.365, 0.965
D3_RS = (1, 8, 32)
D3_SHARE = 0.5
D4_TOLERANCE = 0.10
PROJ_BYTES_GB, DRAM_GBPS = 7.14, 97.5
PROJ_FLOOR_MS = PROJ_BYTES_GB / DRAM_GBPS * 1e3
PROJ_DEFECT_FRACTION = 0.95
PRIOR_PROJECTION_MS = {"dlite-batch-verify": (74.0, 78.0), "dlite-verify-split": (57.0, 60.0)}

G2_MIN_AGREEMENT = 0.99
ANCHOR_MAX_DRIFT = 0.03
RSS_CAP_MB = 12 * 1024.0
PROCESS_TIMEOUT_S = 20 * 60.0
WINDOW_BUDGET_S = 75 * 60.0
PREFLIGHT_SWAP_MB, PREFLIGHT_DISK_GB, PREFLIGHT_MAX_LOAD = 3000.0, 15.0, 4.0
SCHEDULE = ((512, "fwd"), (4096, "fwd"), (512, "rev"), (4096, "rev"))


@dataclass(frozen=True)
class Item:
    kind: str           # "fwd": the whole verify forward; "seg": the four segments + glue
    B: int
    R: int

    def series(self):
        return ("fwd",) if self.kind == "fwd" else SEGMENTS + GLUE


# ---------------------------------------------------------------------------
# Pure helpers (no MLX; exercised by tests/test_dlite_verify_shape_grid.py)
# ---------------------------------------------------------------------------

def grid_items():
    """META section 1 in grid order: row scan, batch scan, then the segment shapes."""
    fwd = [Item("fwd", 1, r) for r in ROW_RS] + [Item("fwd", b, r) for b in BATCH_BS for r in BATCH_RS]
    return fwd + [Item("seg", b, r) for b, r in SEG_SHAPES]


def process_items(direction):
    items = grid_items()
    if direction == "fwd":
        return items
    if direction == "rev":
        return items[::-1]
    raise ValueError(f"direction must be fwd or rev, not {direction!r}")


def select_cases(cases, ctx, count=MAX_B):
    """Cases whose prompt holds at least ctx + 32 tokens, first `count` by case id."""
    eligible = sorted((c for c in cases if len(c["prompt_token_ids"]) >= ctx + TOKEN_MARGIN),
                      key=lambda c: c["id"])
    if len(eligible) < count:
        raise ValueError(f"ctx {ctx}: only {len(eligible)} cases hold ctx + {TOKEN_MARGIN} tokens")
    return eligible[:count]


def median_iqr(values):
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return statistics.median(values), q3 - q1


def ols_slope(xs, ys):
    mx_, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx_) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx_) ** 2 for x in xs)


def anchor_drift(start_ms, end_ms):
    return abs(end_ms - start_ms) / start_ms


def top1_agreement(batch_top1, ref_top1):
    if len(batch_top1) != len(ref_top1) or not ref_top1:
        raise ValueError("top-1 lists must be non-empty and the same length")
    return sum(a == b for a, b in zip(batch_top1, ref_top1)) / len(ref_top1)


def g2_point_ok(per_sequence):
    """per_sequence: [{"agree": n, "total": R}]; the point passes at >= 0.99 over its B*R rows."""
    agree = sum(s["agree"] for s in per_sequence)
    total = sum(s["total"] for s in per_sequence)
    return agree / total >= G2_MIN_AGREEMENT


def process_void_reasons(receipt, guard=None):
    """Reasons a whole process is VOID (META sections 2-3). Empty list: the process stands."""
    reasons = []
    if guard is not None:
        if guard.get("aborted_reason"):
            reasons.append(f"guard: {guard['aborted_reason']}")
        elif guard.get("returncode") != 0:
            reasons.append(f"process exited {guard.get('returncode')}")
        rss = guard.get("max_sample_rss_mb")
        if rss is not None and rss > RSS_CAP_MB:
            reasons.append(f"sampled RSS {rss:.0f} MB > {RSS_CAP_MB:.0f} MB")
    if receipt is None:
        return reasons or ["no process receipt"]
    start = median_iqr(receipt["anchor_start"]["reps_ms"])[0]
    end = median_iqr(receipt["anchor_end"]["reps_ms"])[0]
    if anchor_drift(start, end) > ANCHOR_MAX_DRIFT:
        reasons.append(f"anchor drift {anchor_drift(start, end):.4f} > {ANCHOR_MAX_DRIFT}")
    bad_g3 = [f"({i['B']},{i['R']})" for i in receipt["items"] if i["kind"] == "fwd" and not i["g3_equal"]]
    if bad_g3:
        reasons.append("G3 restore mismatch at " + ",".join(bad_g3))
    if receipt["peak_memory_mb"] > RSS_CAP_MB:
        reasons.append(f"MLX peak {receipt['peak_memory_mb']:.0f} MB > {RSS_CAP_MB:.0f} MB")
    return reasons


def batch_void(receipts_by_ctx):
    """{ctx: reason} for batch data voided by G1 (every ctx) or G2 (that ctx)."""
    void = {}
    g1_fail = [(ctx, r["direction"]) for ctx, rs in receipts_by_ctx.items() for r in rs if not r["g1"]["equal"]]
    for ctx, rs in receipts_by_ctx.items():
        if g1_fail:
            void[ctx] = "G1: batch forward differs from Target.forward at (1,8) in " + str(g1_fail)
            continue
        bad = [(r["direction"], i["B"], i["R"]) for r in rs for i in r["items"]
               if i["kind"] == "fwd" and i["B"] > 1 and not g2_point_ok(i["g2"])]
        if bad:
            void[ctx] = f"G2: top-1 agreement < {G2_MIN_AGREEMENT} at {bad}"
    return void


def point_table(receipts, batch_void_reason=None):
    """{(series, B, R): point} for one ctx from its valid process receipts.

    A point's value is the mean of the per-process medians and needs both processes with a
    zero swapout delta; otherwise it is VOID with the reason.
    """
    table = {}
    for item in grid_items():
        for name in item.series():
            entries = [i for r in receipts for i in r["items"]
                       if (i["kind"], i["B"], i["R"]) == (item.kind, item.B, item.R)]
            point = {"medians": [], "iqrs": [], "reps": [], "void": None}
            for e in entries:
                med, iqr = median_iqr(e["series"][name]["reps_ms"])
                point["medians"].append(med)
                point["iqrs"].append(iqr)
                point["reps"].append(e["series"][name]["reps_ms"])
            if len(entries) != 2:
                point["void"] = f"{len(entries)} valid process(es), need 2"
            elif any(e["swapouts_delta"] != 0 for e in entries):
                point["void"] = "swapout delta " + str([e["swapouts_delta"] for e in entries])
            elif item.B > 1 and batch_void_reason:
                point["void"] = batch_void_reason
            point["value"] = None if point["void"] else sum(point["medians"]) / 2
            point["diff"] = None if point["void"] else point["medians"][0] - point["medians"][1]
            table[(name, item.B, item.R)] = point
    return table


def value(table, name, b, r):
    point = table.get((name, b, r))
    return None if point is None else point["value"]


def bootstrap_slope(rep_sets, rs, n_boot=D1_BOOT, seed=D1_SEED):
    """95% CI of the OLS slope of v(1,R) on R, resampling each process's reps with replacement.

    rep_sets[R] holds one rep list per process; each draw takes the median of a resample of
    every list, averages the processes, then fits the slope.
    """
    rng = random.Random(seed)
    slopes = []
    for _ in range(n_boot):
        ys = [statistics.fmean(statistics.median(rng.choices(reps, k=len(reps))) for reps in rep_sets[r])
              for r in rs]
        slopes.append(ols_slope(rs, ys))
    slopes.sort()
    lo = slopes[int(0.025 * (n_boot - 1))]
    hi = slopes[min(n_boot - 1, int(round(0.975 * (n_boot - 1))))]
    return lo, hi


def d1_verdict(ci_lo, ci_hi, line=D1_BREAK_EVEN_MS_PER_ROW):
    if ci_hi < line:
        return "REOPEN"
    if ci_lo > line:
        return "PARK_CONFIRMED"
    return "INCONCLUSIVE"


def judge_d1(table, n_boot=D1_BOOT, seed=D1_SEED):
    points = [table[("fwd", 1, r)] for r in D1_RS]
    if any(p["void"] for p in points):
        return {"verdict": "NOT_JUDGED", "reason": "a D1 point is VOID"}
    m_hi = ols_slope(D1_RS, [p["value"] for p in points])
    lo, hi = bootstrap_slope({r: p["reps"] for r, p in zip(D1_RS, points)}, D1_RS, n_boot, seed)
    return {"m_hi": m_hi, "ci95": [lo, hi], "line": D1_BREAK_EVEN_MS_PER_ROW, "n_boot": n_boot,
            "seed": seed, "verdict": d1_verdict(lo, hi)}


def d2_verdict(t2, t4):
    if t2 >= D2_OPEN_T2 and t4 >= D2_OPEN_T4:
        return "OPEN"
    if t2 < D2_CLOSED_T2:
        return "CLOSED"
    return "MARGINAL"


def throughput_ratio(b, v1, vb):
    return b * v1 / vb


def round_projection(b, v1, vb):
    """Reference only: round-level throughput ratio with draft+select scaling with B (worst) or not (best)."""
    fixed = DRAFT_MS + SELECT_MS
    return {"worst": b * (fixed + v1) / (b * fixed + vb), "best": b * (fixed + v1) / (fixed + vb)}


def judge_d2(table):
    v1, v2, v4 = (value(table, "fwd", b, 8) for b in (1, 2, 4))
    if None in (v1, v2, v4):
        return {"verdict": "NOT_JUDGED", "reason": "a D2 point is VOID"}
    t2, t4 = throughput_ratio(2, v1, v2), throughput_ratio(4, v1, v4)
    return {"T2": t2, "T4": t4, "verdict": d2_verdict(t2, t4),
            "round_projection": {"B2": round_projection(2, v1, v2), "B4": round_projection(4, v1, v4)}}


def judge_d3(table, m_hi, d4):
    out = {}
    fwd = [value(table, "fwd", 1, r) for r in D3_RS]
    if None not in fwd:
        fwd_slope = ols_slope(D3_RS, fwd)
        out["fwd_slope"] = fwd_slope
        attributable = all(d4["shapes"].get(f"1x{r}", {}).get("reconciled") for r in D3_RS) and not d4["defect"]
        out["segments_attributable"] = attributable
        out["segments"] = {}
        for name in SEGMENTS:
            ys = [value(table, name, 1, r) for r in D3_RS]
            if None in ys:
                out["segments"][name] = {"verdict": "NOT_JUDGED"}
                continue
            slope = ols_slope(D3_RS, ys)
            carries = slope >= D3_SHARE * fwd_slope
            out["segments"][name] = {"slope": slope, "share_of_fwd_slope": slope / fwd_slope,
                                     "carries_per_row_cost": carries if attributable else None}
    v1, v2 = value(table, "fwd", 1, 8), value(table, "fwd", 2, 8)
    if None not in (v1, v2) and m_hi is not None:
        per_row = (v2 - v1) / 8
        out["batch_per_row_ms"] = per_row
        out["batch_cheaper_than_rows"] = per_row < D3_SHARE * m_hi
    return out


def nearest_prior(projection_ms):
    def distance(rng):
        lo, hi = rng
        return 0.0 if lo <= projection_ms <= hi else min(abs(projection_ms - lo), abs(projection_ms - hi))
    return min(PRIOR_PROJECTION_MS, key=lambda name: distance(PRIOR_PROJECTION_MS[name]))


def judge_d4(table):
    shapes, defect = {}, []
    for b, r in SEG_SHAPES:
        segs = {name: value(table, name, b, r) for name in SEGMENTS}
        fwd = value(table, "fwd", b, r)
        key = f"{b}x{r}"
        if None in segs.values() or fwd is None:
            shapes[key] = {"reconciled": None, "reason": "VOID point"}
            continue
        total = sum(segs.values())
        rel = total / fwd - 1.0
        shapes[key] = {"segments_ms": segs, "sum_ms": total, "fwd_ms": fwd, "rel_diff": rel,
                       "reconciled": abs(rel) <= D4_TOLERANCE,
                       "projection_vs_floor": segs["linear"] / PROJ_FLOOR_MS}
        if segs["linear"] < PROJ_DEFECT_FRACTION * PROJ_FLOOR_MS:
            defect.append(key)
    out = {"shapes": shapes, "floor_ms": PROJ_FLOOR_MS, "defect": defect}
    proj18 = value(table, "linear", 1, 8)
    if proj18 is not None:
        out["projection_1x8_ms"] = proj18
        out["consistent_with"] = nearest_prior(proj18)
    return out


def summarize(receipts_by_ctx):
    """Point tables for every ctx and D1-D4 judged on ctx 4096 only."""
    void = batch_void(receipts_by_ctx)
    tables = {ctx: point_table(rs, void.get(ctx)) for ctx, rs in receipts_by_ctx.items()}
    out = {"batch_void": void, "points": {}, "decisions": {}}
    for ctx, table in tables.items():
        out["points"][str(ctx)] = {f"{n}:{b}x{r}": {k: v for k, v in p.items() if k != "reps"}
                                   for (n, b, r), p in table.items()}
    judge = tables.get(JUDGE_CTX)
    if judge is not None:
        d1 = judge_d1(judge)
        d4 = judge_d4(judge)
        out["decisions"] = {"D1": d1, "D2": judge_d2(judge), "D3": judge_d3(judge, d1.get("m_hi"), d4),
                            "D4": d4}
    out["d4_ctx512"] = judge_d4(tables[512]) if 512 in tables else None
    return out


# ---------------------------------------------------------------------------
# Device code (MLX imported inside; only runs under --process)
# ---------------------------------------------------------------------------

def batch_forward(target, toks, cache, capture, last_only=False):
    """Target.forward line for line, with toks [B, R] instead of toks[None]."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    inner, layers = target.inner, target.layers
    h = inner.embed_tokens(toks)
    fa = create_attention_mask(h, cache[inner.fa_idx])
    ssm = create_ssm_mask(h, cache[inner.ssm_idx])
    caps, last = {}, len(layers) - 1
    for i, (layer, c) in enumerate(zip(layers, cache)):
        h = layer(h, mask=ssm if layer.is_linear else fa, cache=c)
        if capture and i in target.want and i != last:
            caps[i] = h
    if last_only:
        h = h[:, -1:]
        caps = {i: v[:, -1:] for i, v in caps.items()}
    out = inner.norm(h)
    if capture and last in target.want:
        caps[last] = out
    logits = inner.embed_tokens.as_linear(out)
    return logits, (mx.stack([caps[i] for i in target.order], axis=2) if capture else None)


def batch_prefill(target, toks, cache):
    """Target.prefill for a [B, T] batch: T-1 tokens in 512-token chunks, then the last one."""
    from enginetailor.models.qwen35_dlite.engine import PREFILL_STEP
    n = toks.shape[1]
    for s in range(0, n - 1, PREFILL_STEP):
        batch_forward(target, toks[:, s:min(s + PREFILL_STEP, n - 1)], cache, capture=False, last_only=True)
        _eval_cache(cache)
    batch_forward(target, toks[:, -1:], cache, capture=False, last_only=True)
    _eval_cache(cache)


def _eval_cache(cache):
    import mlx.core as mx
    mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])


def _chain(x, prev):
    """x plus a zero read of prev, so this op cannot start before the previous one ends."""
    if prev is None:
        return x
    return x + (prev[(0,) * prev.ndim] * 0).astype(x.dtype)


def _time_reps(step, after=None):
    """WARM + TIMED reps of `step()`; `after(i, result)` runs outside the timed region."""
    import mlx.core as mx
    warm, reps = [], []
    for i in range(WARM + TIMED):
        mx.synchronize()
        t0 = time.perf_counter()
        result = step()
        mx.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        (warm if i < WARM else reps).append(dt)
        if after is not None:
            after(i, result)
        del result
    return {"warm_ms": warm, "reps_ms": reps}


class Probe:
    def __init__(self, model, capture_ids, cases, ctx):
        import mlx.core as mx
        from enginetailor.models.qwen35_dlite import engine
        self.mx, self.engine, self.ctx, self.cases = mx, engine, ctx, cases
        self.target = engine.Target(model, capture_ids)
        self.taps = engine._GdnTaps(self.target.layers)
        n_gdn = sum(1 for g in self.taps.gdns if g is not None)
        n_fa = len(self.target.layers) - n_gdn
        self.expected_counts = (5 * n_gdn + 4 * n_fa + 3 * len(self.target.layers), n_gdn, n_fa)
        self.toks = {b: mx.array([c["prompt_token_ids"][:ctx + max(ROW_RS)] for c in cases[:b]],
                                 dtype=mx.int32) for b in (1,) + BATCH_BS}
        mx.eval(list(self.toks.values()))

    @classmethod
    def load(cls, model_dir, draft_dir, ctx):
        """The pinned model through mlx_lm.load with Engine's cache limit; no draft weights."""
        import mlx.core as mx
        from mlx_lm import load
        from enginetailor.models.qwen35_dlite import contract, engine
        mx.set_cache_limit(engine.CACHE_LIMIT)
        identity = contract.model_identity(model_dir, draft_dir)
        data, workload_sha256 = contract.workload()
        t0 = time.perf_counter()
        # The pinned snapshot sits on an exFAT (FSKit) volume read at ~36 MB/s; loading it on
        # the GPU stream hit the Metal command-buffer timeout (launch 2). The CPU stream does
        # the same reads and the same sanitize ops without a command buffer waiting on IO.
        with mx.stream(mx.cpu):
            model, _ = load(str(model_dir))
        load_s = time.perf_counter() - t0
        ids = json.loads((Path(draft_dir) / "config.json").read_text())["dlite_config"]["target_layer_ids"]
        probe = cls(model, ids, select_cases(data["cases"], ctx), ctx)
        probe.identity, probe.workload_sha256, probe.load_s = identity, workload_sha256, load_s
        return probe

    def setup(self):
        """G2 references (each case alone at B=1), then the B=1 and batch caches."""
        mx, t, ctx = self.mx, self.target, self.ctx
        t0 = time.perf_counter()
        self.refs = {}
        for idx, case in enumerate(self.cases):
            cache = t.make_cache()
            t.prefill(mx.array(case["prompt_token_ids"][:ctx], dtype=mx.int32), cache, capture=False)
            _eval_cache(cache)
            snap = self.engine._snapshot(cache)
            for r in BATCH_RS:
                logits, chs = t.forward(mx.array(case["prompt_token_ids"][ctx:ctx + r], dtype=mx.int32),
                                        cache, capture=True)
                mx.eval(logits, chs)
                self.refs[(idx, r)] = logits
                self.engine._restore(cache, snap, r)
            if idx == 0:
                self.caches = {1: (cache, snap)}
        for b in BATCH_BS:
            cache = t.make_cache()
            batch_prefill(t, self.toks[b][:, :ctx], cache)
            self.caches[b] = (cache, self.engine._snapshot(cache))
        self.setup_s = time.perf_counter() - t0

    def forward_fn(self, b, r):
        mx, t, ctx = self.mx, self.target, self.ctx
        cache, _ = self.caches[b]
        if b == 1:
            toks = mx.contiguous(self.toks[1][0, ctx:ctx + r])
            mx.eval(toks)
            return lambda: t.forward(toks, cache, capture=True)
        toks = mx.contiguous(self.toks[b][:, ctx:ctx + r])
        mx.eval(toks)
        return lambda: batch_forward(t, toks, cache, capture=True)

    def g1(self):
        mx, (cache, snap) = self.mx, self.caches[1]
        toks = mx.contiguous(self.toks[1][:, self.ctx:self.ctx + ANCHOR[1]])
        prod, prod_chs = self.target.forward(toks[0], cache, capture=True)
        mx.eval(prod, prod_chs)
        self.engine._restore(cache, snap, ANCHOR[1])
        bat, bat_chs = batch_forward(self.target, toks, cache, capture=True)
        mx.eval(bat, bat_chs)
        self.engine._restore(cache, snap, ANCHOR[1])
        return {"equal": bool(mx.array_equal(prod, bat[0]).item()),
                "taps_equal": bool(mx.array_equal(prod_chs, bat_chs[0]).item()),
                "max_abs_dlogit": float(mx.abs(prod.astype(mx.float32) - bat[0].astype(mx.float32)).max().item())}

    def time_forward(self, b, r):
        """One forward point: timings, G3 (rep 0 vs rep 1 logits), and G2 from rep 0 when B > 1."""
        mx, (cache, snap) = self.mx, self.caches[b]
        step_fwd = self.forward_fn(b, r)
        state = {"first": None, "g3_equal": None, "g2": None}

        def step():
            logits, chs = step_fwd()
            mx.eval(mx.argmax(logits, axis=-1), chs)
            return logits

        def after(i, logits):
            self.engine._restore(cache, snap, r)
            if i == 0:
                state["first"] = logits
                if b > 1:
                    state["g2"] = self.g2(logits, r)
            elif i == 1:
                state["g3_equal"] = bool(mx.array_equal(state["first"], logits).item())
                state["first"] = None

        timing = _time_reps(step, after)
        return {"series": {"fwd": timing}, "g3_equal": state["g3_equal"], "g2": state["g2"]}

    def g2(self, logits, r):
        mx, out = self.mx, []
        for i in range(logits.shape[0]):
            ref = self.refs[(i, r)]
            got = logits[i]
            out.append({"case": self.cases[i]["id"], "total": r,
                        "agree": round(top1_agreement(mx.argmax(got, axis=-1).tolist(),
                                                      mx.argmax(ref, axis=-1).tolist()) * r),
                        "max_abs_dlogit": float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())})
        return out

    def capture(self, b, r):
        """Operands of every linear, GDN recurrence and SDPA call in one real forward at (b, r)."""
        import mlx.nn as nn
        from mlx_lm.models import qwen3_next
        from mlx_lm.models.gated_delta import compute_g
        mx, (cache, snap) = self.mx, self.caches[b]
        fwd = self.forward_fn(b, r)
        linears, sdpas = [], []
        stock_linear, stock_sdpa = nn.Linear.__call__, qwen3_next.scaled_dot_product_attention

        def linear(module, x):
            linears.append((module, x))
            return stock_linear(module, x)

        def sdpa(queries, keys, values, cache, scale, mask, sinks=None):
            sdpas.append((queries, keys, values, scale, mask))
            return stock_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

        nn.Linear.__call__, qwen3_next.scaled_dot_product_attention = linear, sdpa
        try:
            logits, chs = fwd()
            mx.eval(logits, chs, [x for _, x in linears], [s[:3] for s in sdpas])
        finally:
            nn.Linear.__call__, qwen3_next.scaled_dot_product_attention = stock_linear, stock_sdpa
        gdns = []
        for i, (gdn, s) in enumerate(zip(self.taps.gdns, snap)):
            if gdn is None:
                continue
            q, k, v, a, bb = self.taps.rec_taps[i]
            g = compute_g(gdn.A_log, a, gdn.dt_bias)
            beta = mx.sigmoid(bb)
            mx.eval(g, beta)
            gdns.append((q, k, v, g, beta, s[1]))
        self.engine._restore(cache, snap, r)
        weight = self.target.inner.embed_tokens.weight
        head_in = mx.random.normal((b * r, weight.shape[1]), key=mx.random.key(r)).astype(weight.dtype)
        mx.eval(head_in)
        return linears, gdns, sdpas, head_in

    def time_segments(self, b, r):
        mx = self.mx
        from mlx_lm.models.gated_delta import gated_delta_kernel
        linears, gdns, sdpas, head_in = self.capture(b, r)
        if (len(linears), len(gdns), len(sdpas)) != self.expected_counts:
            raise RuntimeError(f"capture counts {len(linears)}/{len(gdns)}/{len(sdpas)}, "
                               f"expected {self.expected_counts}")
        if any(tuple(x.shape[:-1]) != (b, r) for _, x in linears):
            raise RuntimeError("a captured linear input is not [B, R, in]")
        head = self.target.inner.embed_tokens

        def run(fn):
            def step():
                out = fn()
                mx.eval(out)
                return None
            return step

        def linear_chain(with_op):
            prev = None
            for module, x in linears:
                x = _chain(x, prev)
                prev = module(x) if with_op else x
            return prev

        def gdn_chain(with_op):
            prev = None
            for q, k, v, g, beta, state in gdns:
                q = _chain(q, prev)
                prev = gated_delta_kernel(q, k, v, g, beta, state)[0] if with_op else q
            return prev

        def sdpa_chain(with_op):
            prev = None
            for q, k, v, scale, mask in sdpas:
                q = _chain(q, prev)
                prev = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask) if with_op else q
            return prev

        series = {
            "linear": _time_reps(run(lambda: linear_chain(True))),
            "gdn": _time_reps(run(lambda: gdn_chain(True))),
            "sdpa": _time_reps(run(lambda: sdpa_chain(True))),
            "lm_head": _time_reps(run(lambda: head.as_linear(head_in))),
            "glue_linear": _time_reps(run(lambda: linear_chain(False))),
            "glue_gdn": _time_reps(run(lambda: gdn_chain(False))),
            "glue_sdpa": _time_reps(run(lambda: sdpa_chain(False))),
        }
        meta = {"linear_weight_bytes": sum(m.weight.nbytes for m, _ in linears),
                "lm_head_weight_bytes": head.weight.nbytes,
                "gdn_dtypes": [str(x.dtype) for x in gdns[0]],
                "gdn_shapes": [list(x.shape) for x in gdns[0]],
                "sdpa_shapes": [list(x.shape) for x in sdpas[0][:3]],
                "sdpa_mask": sdpas[0][4] if isinstance(sdpas[0][4], (str, type(None))) else "array"}
        return {"series": series, "capture": meta}


def run_process(args):
    from enginetailor.models.qwen35_dlite import window
    import mlx.core as mx
    from importlib import metadata
    started = time.time()
    probe = Probe.load(Path(args.model), Path(args.draft), args.ctx)
    probe.setup()
    receipt = {"schema": "enginetailor.dlite_verify_shape_grid.process.v1", "ctx": args.ctx,
               "direction": args.direction, "started_unix": started, "pid": os.getpid(),
               "mlx": mx.__version__, "mlx_lm": metadata.version("mlx-lm"), "identity": probe.identity,
               "workload_sha256": probe.workload_sha256, "cases": [c["id"] for c in probe.cases],
               "load_s": probe.load_s, "setup_s": probe.setup_s, "capture_counts": probe.expected_counts,
               "warm": WARM, "timed": TIMED}
    receipt["g1"] = probe.g1()
    receipt["anchor_start"] = probe.time_forward(*ANCHOR)["series"]["fwd"]
    items = []
    for item in process_items(args.direction):
        before = window.swapouts()
        t0 = time.perf_counter()
        result = probe.time_forward(item.B, item.R) if item.kind == "fwd" else probe.time_segments(item.B, item.R)
        after = window.swapouts()
        items.append({"kind": item.kind, "B": item.B, "R": item.R, "wall_s": time.perf_counter() - t0,
                      "swapouts_delta": None if None in (before, after) else after - before, **result})
        print(json.dumps({"item": [item.kind, item.B, item.R], "wall_s": items[-1]["wall_s"]}), flush=True)
    receipt["items"] = items
    receipt["anchor_end"] = probe.time_forward(*ANCHOR)["series"]["fwd"]
    receipt["peak_memory_mb"] = mx.get_peak_memory() / 2 ** 20
    receipt["elapsed_s"] = time.time() - started
    Path(args.out).write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return 0


# ---------------------------------------------------------------------------
# Window driver (runs inside one outer lock_run; never takes a lock itself)
# ---------------------------------------------------------------------------

def _host_snapshot():
    from enginetailor.models.qwen35_dlite import window
    uptime = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    return {**window.host_facts(), "uptime": uptime}


def _git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def run_window(args):
    from enginetailor.models.qwen35_dlite import contract, window
    archive = Path(args.archive).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    driver = {"schema": "enginetailor.dlite_verify_shape_grid.window.v1", "commit": _git_head(),
              "started_unix": time.time(), "python": sys.executable, "processes": []}
    t0 = time.monotonic()
    driver["identity"] = contract.model_identity(args.model, args.draft, full=True)
    driver["hash_s"] = time.monotonic() - t0
    driver["preflight"] = window.preflight(archive, disk_gb=PREFLIGHT_DISK_GB, swap_mb=PREFLIGHT_SWAP_MB,
                                           max_load=PREFLIGHT_MAX_LOAD)
    driver["preflight"]["uptime"] = _host_snapshot()["uptime"]
    manifest = archive / "window.json"
    if not driver["preflight"]["ok"]:
        driver["outcome"] = "PREFLIGHT_FAIL"
        manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        print(json.dumps(driver["preflight"], indent=1))
        return 3
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONNOUSERSITE": "1"}
    limits = window.Limits(timeout_s=PROCESS_TIMEOUT_S, rss_cap_mb=RSS_CAP_MB)
    for ctx, direction in SCHEDULE:
        for attempt in ("", "-rerun"):
            label = f"ctx{ctx}-{direction}{attempt}"
            if time.monotonic() - started > WINDOW_BUDGET_S - PROCESS_TIMEOUT_S:
                driver["processes"].append({"label": label, "skipped": "window budget"})
                break
            out = archive / f"{label}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--process", "--ctx", str(ctx),
                   "--direction", direction, "--model", str(args.model), "--draft", str(args.draft),
                   "--out", str(out)]
            host = _host_snapshot()
            guard = window.run_guarded(cmd, cwd=ROOT, env=env, label=label, log_dir=archive / "guard",
                                       limits=limits, phase="run")
            receipt = json.loads(out.read_text()) if out.exists() else None
            reasons = process_void_reasons(receipt, guard)
            entry = {"label": label, "ctx": ctx, "direction": direction, "host_before": host,
                     "guard": guard, "receipt": out.name if receipt else None, "void": reasons}
            driver["processes"].append(entry)
            manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"label": label, "void": reasons, "elapsed_s": guard["elapsed_s"]}), flush=True)
            if not reasons:
                break
    driver["elapsed_s"] = time.monotonic() - started
    driver["outcome"] = "DONE"
    manifest.write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
    return summarize_archive(archive)


def summarize_archive(archive):
    archive = Path(archive).expanduser()
    driver = json.loads((archive / "window.json").read_text())
    by_ctx = {}
    for entry in driver["processes"]:
        if entry.get("receipt") and not entry["void"]:
            by_ctx.setdefault(entry["ctx"], []).append(json.loads((archive / entry["receipt"]).read_text()))
    summary = summarize(by_ctx)
    summary["valid_processes"] = {str(c): [r["direction"] for r in rs] for c, rs in by_ctx.items()}
    summary["void_processes"] = [{"label": e["label"], "void": e["void"]} for e in driver["processes"]
                                 if e.get("void")]
    (archive / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary["decisions"], indent=1, sort_keys=True))
    return 0


def plan():
    return {"grid": [[i.kind, i.B, i.R] for i in grid_items()], "ctxs": CTXS, "schedule": SCHEDULE,
            "warm": WARM, "timed": TIMED, "d1_line": D1_BREAK_EVEN_MS_PER_ROW,
            "d2": [D2_OPEN_T2, D2_OPEN_T4, D2_CLOSED_T2], "d4_floor_ms": PROJ_FLOOR_MS,
            "limits": {"rss_mb": RSS_CAP_MB, "process_s": PROCESS_TIMEOUT_S, "window_s": WINDOW_BUDGET_S}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--window", action="store_true", help="run the whole grid (caller holds both locks)")
    mode.add_argument("--process", action="store_true", help="one measured process (spawned by --window)")
    mode.add_argument("--summarize", action="store_true", help="recompute summary.json from an archive")
    ap.add_argument("--model", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    ap.add_argument("--draft")
    ap.add_argument("--archive")
    ap.add_argument("--ctx", type=int, choices=CTXS)
    ap.add_argument("--direction", choices=("fwd", "rev"))
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.process:
        return run_process(args)
    if args.window:
        return run_window(args)
    if args.summarize:
        return summarize_archive(args.archive)
    print(json.dumps(plan(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
