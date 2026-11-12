"""CPU tests for the Qwen3.5-4B + DLite baseline driver: case selection, plan, pins, A/A summary."""
import contextlib
import io
import json
import random
import unittest

from enginetailor.models.qwen35_dlite import baseline, bench, contract


class CaseSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.sha = contract.workload()

    def test_timing_selects_the_ten_weighted_cells(self):
        cases = baseline.select_cases(self.data, "timing")
        self.assertEqual(len(cases), 10)
        self.assertTrue(all(case["timing"] for case in cases))
        self.assertAlmostEqual(sum(case["weight"] for case in cases), 1.0)

    def test_all_selects_26_and_guards_selects_16(self):
        self.assertEqual(len(baseline.select_cases(self.data, "all")), 26)
        guards = baseline.select_cases(self.data, "guards")
        self.assertEqual(len(guards), 16)
        self.assertFalse(any(case["timing"] for case in guards))

    def test_group_selection_counts_match_the_frozen_groups(self):
        self.assertEqual(len(baseline.select_cases(self.data, "group:long")), 10)
        self.assertEqual(len(baseline.select_cases(self.data, "group:short")), 16)

    def test_explicit_ids_stay_in_workload_order(self):
        cases = baseline.select_cases(self.data, "code-en-test,tool-zh-search")
        self.assertEqual([case["id"] for case in cases], ["tool-zh-search", "code-en-test"])

    def test_unknown_and_empty_selection_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown case"):
            baseline.select_cases(self.data, "no-such-case")
        with self.assertRaisesRegex(ValueError, "selected no case"):
            baseline.select_cases(self.data, "group:nope")

    def test_weights_only_claim_the_weighted_metric_for_the_full_timing_set(self):
        timing = baseline.select_cases(self.data, "timing")
        subset = baseline.select_cases(self.data, "group:long")
        self.assertTrue(baseline.weighted_available(self.data, timing))
        self.assertFalse(baseline.weighted_available(self.data, subset))
        self.assertAlmostEqual(sum(baseline.weights_for(timing).values()), 1.0)
        guards = baseline.select_cases(self.data, "guards")
        self.assertEqual(baseline.weights_for(guards), {case["id"]: 0.0 for case in guards})


class PlanTests(unittest.TestCase):
    def plan(self, *extra):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = baseline.main(["--plan", "--baseline-ref", "HEAD", *extra])
        self.assertEqual(code, 0)
        return json.loads(buffer.getvalue())

    def test_plan_binds_commit_cases_and_limits_without_a_model(self):
        plan = self.plan("--cases", "timing")
        self.assertEqual(plan["baseline_commit"], baseline.git("rev-parse", "HEAD"))
        self.assertEqual(plan["arms"], ["baseline", "twin"])
        self.assertEqual(len(plan["cases"]), 10)
        self.assertTrue(plan["weighted_available"])
        self.assertEqual(plan["limits"]["visit_timeout_s"], 900.0)
        self.assertEqual(plan["limits"]["rss_cap_mb"], 10240.0)
        self.assertIn("--visit", plan["visit_argv"])
        self.assertFalse(plan["admission"])

    def test_plan_records_a_subset_as_not_weighted(self):
        plan = self.plan("--cases", "group:long", "--arms", "baseline", "--rounds", "3")
        self.assertFalse(plan["weighted_available"])
        self.assertEqual(plan["arms"], ["baseline"])
        self.assertEqual(plan["rounds"], 3)

    def test_invalid_arms_are_refused(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            baseline.parse_arms("twin")
        with self.assertRaisesRegex(ValueError, "baseline"):
            baseline.parse_arms("baseline,candidate")


class BlockOrderTests(unittest.TestCase):
    def test_palindrome_keeps_one_visit_per_arm_and_reverses_the_second_half(self):
        arms = ["baseline", "twin"]
        order = baseline.block_order(arms, random.Random(7))
        self.assertEqual(len(order), 4)
        self.assertEqual(sorted(order[:2]), arms)
        self.assertEqual(order[2:], order[:2][::-1])

    def test_single_arm_still_runs_two_visits(self):
        self.assertEqual(baseline.block_order(["baseline"], random.Random(1)),
                         ["baseline", "baseline"])


class PinsTests(unittest.TestCase):
    def test_pins_bind_the_frozen_workload_and_oracle_without_a_model(self):
        binding = baseline.pins(baseline_ref="HEAD")
        self.assertEqual(binding["schema"], "enginetailor.qwen35_dlite.pins.v1")
        self.assertEqual(binding["baseline"]["commit"], baseline.git("rev-parse", "HEAD"))
        self.assertEqual(binding["workload"]["cases"], 26)
        self.assertEqual(binding["oracle"]["sha256"], binding["oracle"]["expected_sha256"])
        originals = contract.TARGET_DIR / "reference/originals.json"
        self.assertEqual(binding["originals"]["sha256"], contract.sha256(originals))
        self.assertIsNone(binding["model"])
        self.assertEqual(set(binding["runtime"]), {"mlx", "mlx-lm", "coremltools"})


def make_block(number, weights, baseline_ms=100.0, twin_ms=100.0, valid=True):
    times = {"baseline": {case: baseline_ms for case in weights},
             "twin": {case: twin_ms for case in weights}}
    order = ["baseline", "twin", "twin", "baseline"]
    calls = [dict(times[arm]) for arm in order]
    visits = [{"arm": arm, "peak_bytes": {case: 11_000_000_000 for case in weights},
               "mean_accept": 1.0, "guard": {}} for arm in order]
    return {"block": number, "order": order, "calls": calls, "visits": visits,
            "stable": True, "valid": valid}


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = contract.workload()
        cls.cases = baseline.select_cases(cls.data, "timing")
        cls.weights = baseline.weights_for(cls.cases)
        cls.stats = bench.rank_stats()

    def test_aa_summary_reports_weighted_cells_and_usable_calibration(self):
        blocks = [make_block(index, self.weights) for index in range(5)]
        summary = baseline.summarize(blocks, self.weights, ["baseline", "twin"], self.stats)
        self.assertEqual(summary["valid_blocks"], 5)
        self.assertTrue(summary["all_stable"])
        self.assertTrue(summary["calibration"]["usable"])
        self.assertAlmostEqual(summary["per_arm"]["baseline"]["weighted_ms"], 100.0)
        self.assertAlmostEqual(summary["per_arm"]["twin"]["weighted_ms"], 100.0)
        self.assertEqual(summary["per_arm"]["baseline"]["per_case"]["tool-zh-search"]["samples"], 5)
        self.assertEqual(summary["per_arm"]["baseline"]["peak_bytes"]["tool-zh-search"], 11_000_000_000)

    def test_contaminated_blocks_do_not_enter_the_summary(self):
        blocks = [make_block(index, self.weights) for index in range(5)]
        blocks[2]["valid"] = False
        blocks[2]["contaminated"] = True
        summary = baseline.summarize(blocks, self.weights, ["baseline", "twin"], self.stats)
        self.assertEqual(summary["valid_blocks"], 4)
        self.assertEqual(summary["contaminated_blocks"], 1)
        self.assertEqual(summary["per_arm"]["baseline"]["per_case"]["tool-zh-search"]["samples"], 4)

    def test_single_arm_reports_no_calibration(self):
        blocks = [make_block(index, self.weights) for index in range(3)]
        for block in blocks:
            block["order"] = ["baseline", "baseline"]
            block["calls"] = [dict(block["calls"][0]), dict(block["calls"][3])]
            block["visits"] = [block["visits"][0], block["visits"][3]]
        summary = baseline.summarize(blocks, self.weights, ["baseline"], self.stats)
        self.assertIsNone(summary["calibration"])
        self.assertAlmostEqual(summary["per_arm"]["baseline"]["weighted_ms"], 100.0)

    def test_pair_maps_order_to_abba(self):
        block = make_block(1, self.weights)
        self.assertEqual(baseline.stats_pair(block, ["baseline", "twin"])["order"], "ABBA")
        block["order"] = ["twin", "baseline", "baseline", "twin"]
        self.assertEqual(baseline.stats_pair(block, ["baseline", "twin"])["order"], "BAAB")


if __name__ == "__main__":
    unittest.main()
