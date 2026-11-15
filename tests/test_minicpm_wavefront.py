"""Weight-free checks of the MiniCPM5 fp16 ANE wavefront configuration."""
from __future__ import annotations

import unittest

from enginetailor.models.minicpm import wavefront


class LayerSetTest(unittest.TestCase):
    def test_repaired_tail_only_above_37(self):
        # Round 35 (#285): the repaired saturation set forms the ordering
        # tail. Every K <= 37 selects exactly the membership the pre-refit
        # receipts describe; K > 37 brings the repaired layers in, in the
        # order they were measured.
        for k in (0, 1, 20, 32, 37):
            layers = wavefront.ane_layers_for_k(k)
            self.assertEqual(len(layers), k)
            for tail in wavefront.OVER_BUDGET:
                self.assertNotIn(tail, layers)
        for k, want_tail in ((38, (1,)), (39, (1, 7)), (40, (1, 7, 8)),
                             (41, (1, 7, 8, 40)), (42, (1, 7, 8, 40, 41))):
            self.assertEqual(wavefront.ane_layers_for_k(k)[-len(want_tail):],
                             list(want_tail))

    def test_k32_membership_unchanged_by_the_refit(self):
        # The refit must not move any layer inside the K=32 default set.
        expected = [0, 2, 3, 4, 5, 6] + list(range(9, 35))
        self.assertEqual(wavefront.ane_layers_for_k(32), expected)
        self.assertEqual(len(expected), 32)

    def test_k34_membership_is_the_k32_set_plus_two(self):
        # Round 36 (issue #290): the K=34 default extends the K=32 set by
        # exactly layers 35 and 36; the repaired tail stays out.
        expected = [0, 2, 3, 4, 5, 6] + list(range(9, 37))
        self.assertEqual(wavefront.ane_layers_for_k(34), expected)
        self.assertEqual(len(expected), 34)

    def test_nested_sets(self):
        for k in range(42):
            self.assertEqual(wavefront.ane_layers_for_k(k),
                             wavefront.ane_layers_for_k(42)[:k])

    def test_out_of_range(self):
        for bad in (-1, 43):
            with self.assertRaises(ValueError):
                wavefront.ane_layers_for_k(bad)


class ConfigTest(unittest.TestCase):
    def test_default_enabled_k34(self):
        # Round 36 (issue #290): the shipped default moved from K=32 to K=34.
        self.assertEqual(wavefront.wavefront_config({}), (True, 34))

    def test_off_switch(self):
        self.assertEqual(wavefront.wavefront_config(
            {wavefront.ENV_ENABLE: "0"}), (False, 34))

    def test_k_from_env(self):
        self.assertEqual(wavefront.wavefront_config(
            {wavefront.ENV_K: "20"}), (True, 20))

    def test_bad_k(self):
        with self.assertRaises(ValueError):
            wavefront.wavefront_config({wavefront.ENV_K: "abc"})


class CensusBlindSpotTest(unittest.TestCase):
    """Issue #288: the corr criterion is necessary but not sufficient.

    Device measurements from runs/minicpm5-285-sdown-refit-20261110/RESULT.md
    sections 2-3. L01 at the fixed s_down=8 scale read corr 0.999408 (passes the
    shipped criterion) with rel-RMSE 0.073513, while the clean-layer controls
    (L00/L02/L09/L22) sat at 0.003229-0.004172. The fitted-scale program later
    measured 0.999999 / 0.001950, so this is a criterion fixture, not a claim
    that L01 is currently unsafe.
    """

    L01_AT_S8 = (0.999408, 0.073513)     # (corr, rel-RMSE) that corr admits
    CLEAN_BAND = (0.003229, 0.004172)    # clean-layer controls, same census

    def test_corr_alone_admits_the_l01_saturation_fixture(self):
        corr, rel = self.L01_AT_S8
        self.assertTrue(wavefront.census_ok(True, corr))
        self.assertGreater(rel, wavefront.CENSUS_REL_RMSE_REPORT)

    def test_report_band_separates_the_clean_band_from_the_fixture(self):
        low, high = self.CLEAN_BAND
        self.assertLess(low, high)
        # Headroom on both sides: well above the clean band, well below L01.
        self.assertGreater(wavefront.CENSUS_REL_RMSE_REPORT, 2 * high)
        self.assertLess(wavefront.CENSUS_REL_RMSE_REPORT, self.L01_AT_S8[1] / 2)
        for rel in self.CLEAN_BAND:
            self.assertLessEqual(rel, wavefront.CENSUS_REL_RMSE_REPORT)

    def test_non_finite_is_never_ok_even_with_perfect_corr(self):
        self.assertFalse(wavefront.census_ok(False, 1.0))

    def test_report_flags_only_corr_passing_band_breaches(self):
        rows = [
            {"layer": 1, "ok": True, "rel_rmse": self.L01_AT_S8[1]},
            {"layer": 0, "ok": True, "rel_rmse": self.CLEAN_BAND[0]},
            {"layer": 7, "ok": False, "rel_rmse": 0.935818},   # corr already failed
        ]
        self.assertEqual([1], wavefront.census_band_breaches(rows))

    def test_over_budget_is_the_guard_the_census_is_not(self):
        """L01's exclusion at supported K comes from the static table.

        The census never sees L01 at K <= 37, so the table -- not the
        criterion -- is what keeps it out. The s_down=8 fixture above is a real
        program the shipped criterion admits; the table is what kept it off the
        Neural Engine then, so the table is load-bearing, not a cached census
        conclusion.
        """
        self.assertIn(1, wavefront.OVER_BUDGET)
        self.assertNotIn(1, wavefront.ane_layers_for_k(wavefront.DEFAULT_K))
        self.assertIn(1, wavefront.ane_layers_for_k(wavefront.DEFAULT_K + 4))
        self.assertEqual(wavefront.clean_layers()[-len(wavefront.OVER_BUDGET):],
                         list(wavefront.OVER_BUDGET))


if __name__ == "__main__":
    unittest.main()
