"""CPU tests for the round-93 Jev SDPA dispatch probe (no MLX, no device).

The probe itself is a device script; these tests bind its pure decision and
accounting rules so a later edit cannot silently move the pre-registered
thresholds or the median-vs-sum ledger.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "probe" / "jev_sdpa_dispatch.py"


def load_probe():
    spec = importlib.util.spec_from_file_location("jev_sdpa_dispatch_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ProbeMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_probe()

    def test_causal_offset_is_right_aligned(self):
        self.assertEqual(self.p.causal_offset(1393, 1393), 0)
        self.assertEqual(self.p.causal_offset(1393, 2786), 1393)
        self.assertEqual(self.p.causal_offset(2786, 2786), 0)
        with self.assertRaises(ValueError):
            self.p.causal_offset(2786, 1393)

    def test_wavefront_total_is_six_layers_of_two_chunks(self):
        total = self.p.wavefront_sdpa_totals(10.0, 20.0)
        self.assertEqual(total["raw_ms"], 6 * 30.0)
        self.assertAlmostEqual(total["lane_ms"], 180.0 * self.p.LANE_SCALE)

    def test_swap_parse(self):
        self.assertAlmostEqual(
            self.p.parse_swap_used_mib("total = 7168.00M  used = 5913.69M  free = 1254.31M"),
            5913.69,
        )
        self.assertAlmostEqual(
            self.p.parse_swap_used_mib("total = 2.00G  used = 1.50G  free = 0.50G"),
            1536.0,
        )
        with self.assertRaises(ValueError):
            self.p.parse_swap_used_mib("garbage")

    def test_decision_requires_the_derived_c3_budget(self):
        # 65.6 lane / 0.69732 = 94.07 raw is the exact C3 requirement.
        required_raw = self.p.SDPA_REQUIRED_LANE_MS / self.p.LANE_SCALE
        self.assertAlmostEqual(self.p.SDPA_REQUIRED_LANE_MS, 65.6, places=6)
        at_line = self.p.decide(required_raw + 0.5)
        self.assertEqual(at_line["verdict"], "CANDIDATE")
        just_below = self.p.decide(required_raw - 5.0)
        self.assertEqual(just_below["verdict"], "MARGINAL")

    def test_decision_closes_when_saving_is_small_or_negative(self):
        self.assertEqual(self.p.decide(0.0)["verdict"], "CLOSE")
        self.assertEqual(self.p.decide(-50.0)["verdict"], "CLOSE")
        self.assertEqual(self.p.decide(10.0)["verdict"], "CLOSE")
        marginal = self.p.decide(40.0 / self.p.LANE_SCALE)
        self.assertEqual(marginal["verdict"], "MARGINAL")

    def test_decision_reports_both_lane_and_raw(self):
        report = self.p.decide(100.0)
        self.assertAlmostEqual(report["saved_lane_ms"], 100.0 * self.p.LANE_SCALE)
        self.assertAlmostEqual(
            report["upper_bound_total_lane_ms"],
            100.0 * self.p.LANE_SCALE + self.p.OTHER_ITEMS_LANE_MS,
        )

    def test_swap_gate_never_exceeds_the_owner_red_line(self):
        # Round 93 gate is the default; round 94 allows a light run up to 8 GiB
        # but the red line itself can never be raised by a caller.
        self.assertEqual(self.p.SWAP_LIMIT_MIB, 3072.0)
        self.assertEqual(self.p.SWAP_RED_LINE_MIB, 8192.0)
        self.assertFalse(self.p.swap_allows(6388.0))
        self.assertTrue(self.p.swap_allows(6388.0, 8192.0))
        self.assertFalse(self.p.swap_allows(8300.0, 8192.0))
        with self.assertRaises(ValueError):
            self.p.swap_allows(0.0, 9000.0)

    def test_thresholds_are_the_round_92_ledger(self):
        self.assertEqual(self.p.C3_THRESHOLD_LANE_MS, 114.7)
        self.assertEqual(self.p.OTHER_ITEMS_LANE_MS, 49.1)
        self.assertEqual(self.p.SDPA_SCREEN_LANE_MS, 60.0)
        self.assertEqual(self.p.A2_SDPA_MEDIAN_MS, 13.38)
        # 6 FA layers x 2 chunks x the A2 median: the round-92 number the probe
        # replaces with a sum over units.
        self.assertAlmostEqual(self.p.A2_SDPA_MEDIAN_MS * 12, 160.56)


if __name__ == "__main__":
    unittest.main()
