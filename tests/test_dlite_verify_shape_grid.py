"""CPU tests for the #524 verify shape-grid probe (no MLX, no device).

They bind the pre-registered grid, inputs, guards and D1-D4 rules of
runs/dlite-verify-shape-grid-20261118/META.md so an edit cannot move a threshold silently.
"""
from __future__ import annotations

import random
import unittest

from probe import dlite_verify_shape_grid as p


def reps(center, spread=0.0, n=p.TIMED, seed=0):
    rng = random.Random(seed)
    return [center + rng.uniform(-spread, spread) for _ in range(n)]


def receipt(direction, fwd_ms, seg_ms=None, *, swap=0, g1=True, g2_agree=None, g3=True,
            anchor=(100.0, 100.0), peak=9000.0, spread=0.0, seed=0):
    """Synthetic process receipt. fwd_ms(B, R) and seg_ms(name, B, R) give per-rep centers."""
    seg_ms = seg_ms or (lambda name, b, r: 1.0)
    items = []
    for k, item in enumerate(p.process_items(direction)):
        entry = {"kind": item.kind, "B": item.B, "R": item.R, "swapouts_delta": swap}
        if item.kind == "fwd":
            entry["series"] = {"fwd": {"reps_ms": reps(fwd_ms(item.B, item.R), spread, seed=seed + k)}}
            entry["g3_equal"] = g3
            agree = item.R if g2_agree is None else g2_agree(item.B, item.R)
            entry["g2"] = [{"agree": agree, "total": item.R}] * item.B if item.B > 1 else None
        else:
            entry["series"] = {n: {"reps_ms": reps(seg_ms(n, item.B, item.R))} for n in item.series()}
        items.append(entry)
    return {"direction": direction, "items": items, "g1": {"equal": g1},
            "anchor_start": {"reps_ms": reps(anchor[0])}, "anchor_end": {"reps_ms": reps(anchor[1])},
            "peak_memory_mb": peak}


def linear_fwd(base=90.0, per_row=1.6, batch=None):
    batch = batch or {}
    return lambda b, r: batch.get((b, r), base + per_row * r)


class Grid(unittest.TestCase):
    def test_grid_is_the_meta_table(self):
        fwd = {(i.B, i.R) for i in p.grid_items() if i.kind == "fwd"}
        self.assertEqual(fwd, {(1, r) for r in (1, 2, 4, 8, 12, 16, 24, 32)}
                         | {(b, r) for b in (2, 4) for r in (1, 4, 8)})
        self.assertEqual([(i.B, i.R) for i in p.grid_items() if i.kind == "seg"],
                         [(1, 1), (1, 8), (1, 32), (4, 8)])
        self.assertEqual(p.CTXS, (512, 4096))
        self.assertEqual((p.WARM, p.TIMED), (5, 30))
        self.assertEqual(sorted(p.SCHEDULE), [(512, "fwd"), (512, "rev"), (4096, "fwd"), (4096, "rev")])

    def test_reverse_process_runs_the_same_items_backwards(self):
        self.assertEqual(p.process_items("rev"), p.process_items("fwd")[::-1])
        with self.assertRaises(ValueError):
            p.process_items("sideways")

    def test_cases_need_ctx_plus_32_tokens_and_sort_by_id(self):
        cases = [{"id": i, "prompt_token_ids": [0] * n} for i, n in
                 [("d", 9000), ("a", 4096), ("c", 4128), ("b", 5000), ("e", 4127), ("f", 20000)]]
        self.assertEqual([c["id"] for c in p.select_cases(cases, 4096)], ["b", "c", "d", "f"])
        with self.assertRaises(ValueError):
            p.select_cases(cases, 8192)


class Aggregation(unittest.TestCase):
    def test_point_is_mean_of_process_medians_with_their_difference(self):
        a = receipt("fwd", lambda b, r: 100.0)
        b = receipt("rev", lambda b, r: 104.0)
        point = p.point_table([a, b])[("fwd", 1, 8)]
        self.assertAlmostEqual(point["value"], 102.0)
        self.assertAlmostEqual(point["diff"], -4.0)

    def test_median_not_mean_of_reps(self):
        a = receipt("fwd", lambda b, r: 100.0)
        a["items"][3]["series"]["fwd"]["reps_ms"][0] = 10_000.0
        point = p.point_table([a, receipt("rev", lambda b, r: 100.0)])
        self.assertAlmostEqual(point[("fwd", 1, a["items"][3]["R"])]["value"], 100.0)

    def test_swapout_or_missing_process_voids_the_point(self):
        good, swapped = receipt("fwd", linear_fwd()), receipt("rev", linear_fwd(), swap=3)
        self.assertIn("swapout", p.point_table([good, swapped])[("fwd", 1, 8)]["void"])
        self.assertIsNone(p.point_table([good])[("fwd", 1, 8)]["value"])


class Guards(unittest.TestCase):
    def test_anchor_drift_boundary_is_three_percent(self):
        self.assertEqual(p.process_void_reasons(receipt("fwd", linear_fwd(), anchor=(100.0, 103.0))), [])
        self.assertTrue(p.process_void_reasons(receipt("fwd", linear_fwd(), anchor=(100.0, 103.1))))

    def test_g3_peak_memory_and_guard_abort_void_the_process(self):
        self.assertIn("G3", p.process_void_reasons(receipt("fwd", linear_fwd(), g3=False))[0])
        self.assertTrue(p.process_void_reasons(receipt("fwd", linear_fwd(), peak=12289.0)))
        self.assertTrue(p.process_void_reasons(receipt("fwd", linear_fwd()), {"aborted_reason": "rss", "returncode": -9}))
        self.assertEqual(p.process_void_reasons(None), ["no process receipt"])

    def test_top1_agreement_and_g2_threshold(self):
        self.assertAlmostEqual(p.top1_agreement([1, 2, 3, 4], [1, 2, 0, 4]), 0.75)
        self.assertTrue(p.g2_point_ok([{"agree": 99, "total": 100}]))
        self.assertFalse(p.g2_point_ok([{"agree": 98, "total": 100}]))
        self.assertFalse(p.g2_point_ok([{"agree": 8, "total": 8}, {"agree": 7, "total": 8}]))

    def test_g1_voids_batch_points_at_every_ctx_and_g2_only_its_ctx(self):
        ok = [receipt("fwd", linear_fwd()), receipt("rev", linear_fwd())]
        g1_bad = [receipt("fwd", linear_fwd(), g1=False), receipt("rev", linear_fwd())]
        self.assertEqual(set(p.batch_void({512: g1_bad, 4096: ok})), {512, 4096})
        g2_bad = [receipt("fwd", linear_fwd(), g2_agree=lambda b, r: r - 1 if (b, r) == (4, 8) else r),
                  receipt("rev", linear_fwd())]
        void = p.batch_void({512: g2_bad, 4096: ok})
        self.assertEqual(set(void), {512})
        table = p.point_table(g2_bad, void[512])
        self.assertIsNotNone(table[("fwd", 2, 4)]["void"])
        self.assertIsNone(table[("fwd", 1, 8)]["void"])


class Decisions(unittest.TestCase):
    def table(self, fwd, seg=None, spread=0.0):
        return p.point_table([receipt("fwd", fwd, seg, spread=spread, seed=1),
                              receipt("rev", fwd, seg, spread=spread, seed=99)])

    def test_d1_slope_and_verdicts(self):
        self.assertEqual(p.D1_RS, (8, 12, 16, 24, 32))
        self.assertAlmostEqual(p.D1_BREAK_EVEN_MS_PER_ROW, 1.3869)
        d1 = p.judge_d1(self.table(linear_fwd(per_row=1.8)), n_boot=200)
        self.assertAlmostEqual(d1["m_hi"], 1.8)
        self.assertEqual(d1["verdict"], "PARK_CONFIRMED")
        self.assertEqual(p.judge_d1(self.table(linear_fwd(per_row=1.0)), n_boot=200)["verdict"], "REOPEN")
        self.assertEqual(p.d1_verdict(1.30, 1.40), "INCONCLUSIVE")
        self.assertEqual(p.d1_verdict(1.0, 1.3869), "INCONCLUSIVE")

    def test_d1_ci_comes_from_resampled_reps(self):
        noisy = p.judge_d1(self.table(linear_fwd(per_row=1.39), spread=6.0), n_boot=400)
        lo, hi = noisy["ci95"]
        self.assertLess(lo, noisy["m_hi"])
        self.assertGreater(hi, noisy["m_hi"])
        self.assertGreater(hi - lo, 0.05)
        self.assertEqual(noisy["verdict"], "INCONCLUSIVE")
        self.assertEqual(p.judge_d1(self.table(linear_fwd(per_row=1.39), spread=6.0), n_boot=400)["ci95"],
                         noisy["ci95"])
        flat = p.judge_d1(self.table(linear_fwd(per_row=1.39)), n_boot=50)
        self.assertAlmostEqual(flat["ci95"][0], flat["ci95"][1])

    def test_d2_thresholds(self):
        self.assertEqual(p.d2_verdict(1.6, 2.5), "OPEN")
        self.assertEqual(p.d2_verdict(1.59, 3.0), "MARGINAL")
        self.assertEqual(p.d2_verdict(1.9, 2.49), "MARGINAL")
        self.assertEqual(p.d2_verdict(1.3, 1.0), "MARGINAL")
        self.assertEqual(p.d2_verdict(1.29, 3.9), "CLOSED")
        d2 = p.judge_d2(self.table(linear_fwd(batch={(2, 8): 110.0, (4, 8): 140.0})))
        v1 = 90.0 + 1.6 * 8
        self.assertAlmostEqual(d2["T2"], 2 * v1 / 110.0)
        self.assertAlmostEqual(d2["T4"], 4 * v1 / 140.0)
        self.assertEqual(d2["verdict"], "OPEN")
        proj = d2["round_projection"]["B2"]
        self.assertAlmostEqual(proj["best"], 2 * (18.33 + v1) / (18.33 + 110.0))
        self.assertAlmostEqual(proj["worst"], 2 * (18.33 + v1) / (2 * 18.33 + 110.0))

    def seg(self, gdn_per_row):
        def ms(name, b, r):
            return {"linear": 74.0, "gdn": 4.0 + gdn_per_row * r, "sdpa": 2.0, "lm_head": 13.0}.get(name, 0.5)
        return ms

    def test_d3_segment_share_and_batch_clause(self):
        fwd = linear_fwd(base=93.0, per_row=1.6, batch={(2, 8): 93.0 + 12.8 + 4.0})
        table = self.table(fwd, self.seg(gdn_per_row=1.2))
        d1 = p.judge_d1(table, n_boot=50)
        d3 = p.judge_d3(table, d1["m_hi"], p.judge_d4(table))
        self.assertAlmostEqual(d3["fwd_slope"], 1.6)
        self.assertTrue(d3["segments_attributable"])
        self.assertTrue(d3["segments"]["gdn"]["carries_per_row_cost"])
        self.assertFalse(d3["segments"]["linear"]["carries_per_row_cost"])
        self.assertAlmostEqual(d3["batch_per_row_ms"], 0.5)
        self.assertTrue(d3["batch_cheaper_than_rows"])
        below = p.judge_d3(self.table(fwd, self.seg(gdn_per_row=0.79)), 1.6, p.judge_d4(table))
        self.assertFalse(below["segments"]["gdn"]["carries_per_row_cost"])
        at = p.judge_d3(self.table(fwd, self.seg(gdn_per_row=0.8)), 1.6, p.judge_d4(table))
        self.assertTrue(at["segments"]["gdn"]["carries_per_row_cost"])
        self.assertFalse(p.judge_d3(table, 0.9, p.judge_d4(table))["batch_cheaper_than_rows"])

    def test_d4_reconcile_tolerance_floor_and_prior(self):
        self.assertAlmostEqual(p.PROJ_FLOOR_MS, 73.2, places=1)
        seg = self.seg(gdn_per_row=0.0)   # sum = 74 + 4 + 2 + 13 = 93
        ok = p.judge_d4(self.table(lambda b, r: 93.0 / 1.0999, seg))
        self.assertTrue(all(s["reconciled"] for s in ok["shapes"].values()))
        off = p.judge_d4(self.table(lambda b, r: 93.0 / 1.1001, seg))
        self.assertFalse(any(s["reconciled"] for s in off["shapes"].values()))
        self.assertEqual(ok["defect"], [])
        self.assertEqual(ok["consistent_with"], "dlite-batch-verify")
        low = p.judge_d4(self.table(linear_fwd(), lambda n, b, r: 69.0 if n == "linear" else 1.0))
        self.assertEqual(len(low["defect"]), 4)
        self.assertEqual(p.nearest_prior(58.5), "dlite-verify-split")
        self.assertEqual(p.nearest_prior(66.0), "dlite-verify-split")
        self.assertEqual(p.nearest_prior(68.0), "dlite-batch-verify")
        self.assertEqual(p.judge_d4(self.table(linear_fwd(), lambda n, b, r: 69.6 if n == "linear" else 1.0))["defect"], [])

    def test_d3_withholds_attribution_when_d4_fails(self):
        table = self.table(linear_fwd(), lambda n, b, r: 69.0 if n == "linear" else 1.0)
        d3 = p.judge_d3(table, 1.6, p.judge_d4(table))
        self.assertFalse(d3["segments_attributable"])
        self.assertIsNone(d3["segments"]["gdn"]["carries_per_row_cost"])

    def test_summarize_judges_ctx_4096_only(self):
        fast = [receipt("fwd", linear_fwd(per_row=1.0)), receipt("rev", linear_fwd(per_row=1.0))]
        slow = [receipt("fwd", linear_fwd(per_row=2.0)), receipt("rev", linear_fwd(per_row=2.0))]
        out = p.summarize({512: fast, 4096: slow})
        self.assertAlmostEqual(out["decisions"]["D1"]["m_hi"], 2.0)


if __name__ == "__main__":
    unittest.main()
