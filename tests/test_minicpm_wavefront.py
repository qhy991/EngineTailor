"""Weight-free checks of the MiniCPM5 fp16 ANE wavefront configuration."""
from __future__ import annotations

import unittest

from enginetailor.models.minicpm import wavefront


class LayerSetTest(unittest.TestCase):
    def test_over_budget_never_on_ane(self):
        for k in (0, 1, 20, 32, 37):
            layers = wavefront.ane_layers_for_k(k)
            self.assertEqual(len(layers), k)
            for banned in wavefront.OVER_BUDGET:
                self.assertNotIn(banned, layers)

    def test_k32_matches_the_measured_map(self):
        # The owner's measured K=32 placement (issue #252 round 31).
        expected = [0, 2, 3, 4, 5, 6] + list(range(9, 35))
        self.assertEqual(wavefront.ane_layers_for_k(32), expected)
        self.assertEqual(len(expected), 32)

    def test_nested_sets(self):
        for k in range(37):
            self.assertEqual(wavefront.ane_layers_for_k(k),
                             wavefront.ane_layers_for_k(37)[:k])

    def test_out_of_range(self):
        for bad in (-1, 38, 42):
            with self.assertRaises(ValueError):
                wavefront.ane_layers_for_k(bad)


class ConfigTest(unittest.TestCase):
    def test_default_enabled_k32(self):
        self.assertEqual(wavefront.wavefront_config({}), (True, 32))

    def test_off_switch(self):
        self.assertEqual(wavefront.wavefront_config(
            {wavefront.ENV_ENABLE: "0"}), (False, 32))

    def test_k_from_env(self):
        self.assertEqual(wavefront.wavefront_config(
            {wavefront.ENV_K: "20"}), (True, 20))

    def test_bad_k(self):
        with self.assertRaises(ValueError):
            wavefront.wavefront_config({wavefront.ENV_K: "abc"})


if __name__ == "__main__":
    unittest.main()
