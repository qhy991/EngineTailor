"""CPU tests for the round-95 Jev gated-delta price probe (no MLX, no device).

The probe is a device script; these tests bind its pre-registered thresholds and
ledger arithmetic so a later edit cannot silently move the decision rule.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "probe" / "jev_gated_delta_price.py"


def load_probe():
    spec = importlib.util.spec_from_file_location("jev_gated_delta_price_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ProbeMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_probe()

    def test_units_are_eighteen_gdn_layers_times_two_chunks(self):
        self.assertEqual(self.p.GDN_LAYERS, 18)
        self.assertEqual(self.p.UNITS, 36)
        self.assertEqual(self.p.CHUNK, 1393)
        self.assertEqual(self.p.HEADS, 16)
        self.assertEqual(self.p.DIM, 128)

    def test_price_uses_the_round_89_lane_scale_and_unit_count(self):
        report = self.p.price(3.91, 1.91)
        self.assertAlmostEqual(report["saved_unit_ms"], 2.0)
        self.assertAlmostEqual(report["saved_raw_ms"], 72.0)
        self.assertAlmostEqual(report["saved_lane_ms"], 72.0 * 0.69732)
        self.assertEqual(report["units"], 36)

    def test_a2_ledger_reproduces_98_2_lane_ms(self):
        # The number this round exists to price: 3.91 ms/unit x 36 x 0.69732.
        self.assertAlmostEqual(self.p.A2_GATED_DELTA_MEDIAN_MS * 36 * self.p.LANE_SCALE, 98.15, places=2)

    def test_verdict_buckets_are_pinned(self):
        # 10 / 30 / 90.175 lane boundaries from META.md section 3.
        self.assertEqual(self.p.classify(-5.0), "CLOSE")
        self.assertEqual(self.p.classify(9.9), "CLOSE")
        self.assertEqual(self.p.classify(10.0), "MARGINAL")
        self.assertEqual(self.p.classify(29.9), "MARGINAL")
        self.assertEqual(self.p.classify(30.0), "ENABLE-CLASS")
        self.assertEqual(self.p.classify(90.0), "ENABLE-CLASS")
        self.assertEqual(self.p.classify(90.175), "A4-CLASS")
        self.assertAlmostEqual(self.p.A4_LANE_MS, 90.175, places=6)
        self.assertAlmostEqual(self.p.A4_LANE_MS, 0.05 * 1803.5, places=6)

    def test_price_verdict_is_monotone_in_the_saving(self):
        # A bigger saving must never fall into a weaker bucket.
        order = ["CLOSE", "MARGINAL", "ENABLE-CLASS", "A4-CLASS"]
        last = 0
        for chunked in (3.91, 3.0, 2.2, 1.6, 1.0, 0.4):
            verdict = self.p.price(3.91, chunked)["verdict"]
            self.assertGreaterEqual(order.index(verdict), last)
            last = order.index(verdict)

    def test_swap_gate_cannot_be_raised_above_the_red_line(self):
        self.assertEqual(self.p.SWAP_RED_LINE_MIB, 8192.0)
        self.assertEqual(self.p.SWAP_LIMIT_MIB, 8192.0)
        self.assertTrue(self.p.swap_allows(6316.0))
        self.assertFalse(self.p.swap_allows(8300.0))
        with self.assertRaises(ValueError):
            self.p.swap_allows(0.0, 9000.0)

    def test_swap_parse(self):
        self.assertAlmostEqual(
            self.p.parse_swap_used_mib("total = 7168.00M  used = 6316.00M  free = 852.00M"),
            6316.0,
        )
        self.assertAlmostEqual(
            self.p.parse_swap_used_mib("total = 2.00G  used = 1.50G  free = 0.50G"),
            1536.0,
        )
        with self.assertRaises(ValueError):
            self.p.parse_swap_used_mib("garbage")

    def test_kitchen_sink_rounding_is_not_hidden(self):
        # 0.9 ms/unit is 22.6 lane -> MARGINAL, not ENABLE: the bucket must use
        # the lane projection, not a rounded "about 1 ms".
        report = self.p.price(3.91, 3.01)
        self.assertAlmostEqual(report["saved_lane_ms"], 36 * 0.9 * 0.69732)
        self.assertEqual(report["verdict"], "MARGINAL")


if __name__ == "__main__":
    unittest.main()
