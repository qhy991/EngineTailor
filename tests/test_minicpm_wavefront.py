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


if __name__ == "__main__":
    unittest.main()
