"""Weight-free checks of the MiniCPM5 fp16 ANE wavefront configuration."""
from __future__ import annotations

from pathlib import Path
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
    """Issue #288: correlation alone is necessary but not sufficient.

    Device measurements, all tracked in this repository:

    - L01 at the fixed s_down=8 scale read corr 0.999408 (passes a corr-only
      criterion) with rel-RMSE 0.073513, 18x the clean-layer band
      (runs/minicpm5-285-sdown-refit-20261110/RESULT.md sections 2-3).
    - The 42-layer census bounds every in-budget fp16 ANE layer at rel-RMSE
      0.0049 and the refitted tail at 0.001005-0.004789
      (runs/minicpm5-wf-aney-kbudget-20261110/RESULT.md sections 4-6).
    - The recorded K=32 activation census (this suite loads it below) is 32/32
      with worst rel-RMSE 0.004482
      (runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json).

    The shipped criterion now requires corr >= 0.99 AND rel-RMSE <= 0.02. On
    every recorded census that is a no-op; it rejects only the corr-passing,
    out-of-band fixture above.
    """

    L01_AT_S8 = (0.999408, 0.073513)     # (corr, rel-RMSE) that corr admits
    CLEAN_BAND = (0.003229, 0.004172)    # clean-layer controls, same census
    WORST_IN_BUDGET = 0.0049             # L09, 42-layer table
    FITTED_TAIL = (0.001005, 0.001950, 0.003146, 0.003993, 0.004789)
    # The K=32 acceptance census summary, as recorded in the tracked reports:
    # 32 rows, every row finite and corr >= 0.99, worst rel-RMSE 0.004482, and
    # census_band_rejects empty.  runs/minicpm-census-residual-gate-20261115
    # /RESULT.md:45-46 and runs/minicpm5-wf-k32-deliver/RESULT.md.
    #
    # Only the summary is repository content.  The per-row receipt
    # (runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json) is host
    # state that docs/ARCHIVE.md keeps on the producing host, and it is not in
    # this checkout -- so re-verifying all 32 rows is an operator check, not a
    # pytest gate.  scripts/check_minicpm_k32_census.py does that against a
    # real receipt; see docs/gates-host-checks.md.
    K32_ROWS = 32
    K32_WORST_REL_RMSE = 0.004482

    def test_corr_alone_admitted_the_l01_saturation_fixture(self):
        corr, rel = self.L01_AT_S8
        # The historical criterion's verdict, kept as the fixture's definition.
        self.assertTrue(corr >= wavefront.CENSUS_MIN_CORR)
        self.assertGreater(rel, wavefront.CENSUS_REL_RMSE_MAX)
        # The shipped criterion rejects it now.
        self.assertFalse(wavefront.census_ok(True, corr, rel))

    def test_recorded_k32_census_worst_case_still_passes_the_shipped_criterion(self):
        """The recorded K=32 acceptance census must stay admitted.

        The criterion is only a no-op on that census while its worst row
        clears the band.  Pinning the recorded worst rel-RMSE keeps that
        true: tightening CENSUS_REL_RMSE_MAX below 0.004482, or raising
        CENSUS_MIN_CORR past the census corr floor, fails here.
        """
        self.assertTrue(wavefront.census_ok(True, 0.99, self.K32_WORST_REL_RMSE))
        self.assertEqual(wavefront.census_band_rejects(
            [{"layer": 0, "finite": True, "corr": 0.99,
              "rel_rmse": self.K32_WORST_REL_RMSE, "ok": True}]), [])
        # The census set is the K=32 selection, so its size is the gate's own
        # membership rule rather than a number from the receipt.
        self.assertEqual(len(wavefront.ane_layers_for_k(32)), self.K32_ROWS)

    def test_the_k32_receipt_is_host_state_not_a_repository_input(self):
        """This suite must not regress to reading an untracked receipt.

        Round 100 (#475): the suite used to load
        runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json, which
        docs/ARCHIVE.md keeps on the producing host.  It is absent from a
        clean checkout, so the gate was UNRUNNABLE.  Re-verifying the 32 rows
        moved to scripts/check_minicpm_k32_census.py.
        """
        root = Path(__file__).resolve().parents[1]
        receipt = root / "runs/minicpm5-wf-k32-deliver/evidence/acceptance-run2.json"
        self.assertFalse(receipt.is_file(),
                         "the per-row receipt is host state; pin its summary instead")
        checker = root / "scripts/check_minicpm_k32_census.py"
        self.assertTrue(checker.is_file(),
                        "the operator check that verifies the real receipt must exist")

    def test_fitted_tail_and_clean_extremes_pass(self):
        for rel in (self.CLEAN_BAND + (self.WORST_IN_BUDGET,) + self.FITTED_TAIL):
            self.assertTrue(wavefront.census_ok(True, 0.99999, rel), rel)

    def test_bound_has_margin_on_both_sides(self):
        self.assertGreater(wavefront.CENSUS_REL_RMSE_MAX, 4 * self.WORST_IN_BUDGET)
        self.assertLess(wavefront.CENSUS_REL_RMSE_MAX, self.L01_AT_S8[1] / 3)

    def test_non_finite_is_never_ok_even_with_perfect_corr(self):
        self.assertFalse(wavefront.census_ok(False, 1.0, 0.0))
        self.assertFalse(wavefront.census_ok(False, 1.0, 1.0))

    def test_band_rejection_names_only_the_corr_passing_breach(self):
        rows = [
            {"layer": 1, "finite": True, "corr": self.L01_AT_S8[0],
             "rel_rmse": self.L01_AT_S8[1], "ok": False},
            {"layer": 0, "finite": True, "corr": 0.99999,
             "rel_rmse": self.CLEAN_BAND[0], "ok": True},
            {"layer": 7, "finite": True, "corr": 0.643522,
             "rel_rmse": 0.935818, "ok": False},     # corr already failed
            {"layer": 8, "finite": False, "corr": 0.0,
             "rel_rmse": float("inf"), "ok": False},  # finiteness already failed
        ]
        self.assertEqual([row["layer"] for row in wavefront.census_band_rejects(rows)],
                         [1])

    def test_over_budget_is_selection_tail_not_the_only_guard(self):
        """The table still controls membership, but it is no longer alone.

        L01 never enters a supported K's census (K <= 37), so the table is what
        decides membership there. Since the residual criterion rejects the
        s_down=8 L01 fixture on its own, the table is no longer the only thing
        that would keep a wrongly scaled L01 off the Neural Engine.
        """
        self.assertIn(1, wavefront.OVER_BUDGET)
        self.assertNotIn(1, wavefront.ane_layers_for_k(wavefront.DEFAULT_K))
        self.assertIn(1, wavefront.ane_layers_for_k(wavefront.DEFAULT_K + 4))
        self.assertEqual(wavefront.clean_layers()[-len(wavefront.OVER_BUDGET):],
                         list(wavefront.OVER_BUDGET))


if __name__ == "__main__":
    unittest.main()
