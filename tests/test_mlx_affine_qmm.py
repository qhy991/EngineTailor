"""CPU-only contract checks for the promoted MLX affine-qmm runtime backend."""

from __future__ import annotations

import unittest

from enginetailor.backends import mlx_affine_qmm as qmm


class MlxAffineQmmTests(unittest.TestCase):
    def test_env_default_is_enabled(self):
        self.assertTrue(qmm.enabled_from_env({}))
        self.assertTrue(qmm.enabled_from_env({qmm.ENV_VAR: ""}))
        self.assertTrue(qmm.enabled_from_env({qmm.ENV_VAR: "1"}))
        self.assertTrue(qmm.enabled_from_env({qmm.ENV_VAR: "true"}))

    def test_env_zero_selects_rollback(self):
        for value in ("0", "false", "off", "no", " FALSE "):
            with self.subTest(value=value):
                self.assertFalse(qmm.enabled_from_env({qmm.ENV_VAR: value}))

    def test_env_invalid_value_fails_closed(self):
        with self.assertRaises(ValueError):
            qmm.enabled_from_env({qmm.ENV_VAR: "maybe"})

    def test_parse_mode_and_roundtrip(self):
        self.assertEqual(qmm.parse_mode("qmm-bm64-bk32-bn32"), (64, 32, 32))
        self.assertEqual(qmm.mode_for_tiles((64, 32, 32)), "qmm-bm64-bk32-bn32")
        self.assertEqual(qmm.parse_mode(qmm.mode_for_tiles((32, 64, 16))),
                         (32, 64, 16))

    def test_parse_mode_rejects_illegal_tiles(self):
        for mode in (
            "qmm-bm0-bk32-bn32",
            "qmm-bm64-bk16-bn32",
            "qmm-bm64-bk33-bn32",
            "qmm-bm64-bk32-bn33",
            "not-a-mode",
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                qmm.parse_mode(mode)

    def test_disabled_receipt_does_not_need_mlx(self):
        receipt = qmm.install_from_env({qmm.ENV_VAR: "0"})
        self.assertFalse(receipt["enabled"])
        self.assertFalse(receipt["installed"])
        self.assertEqual(receipt["tiles"], None)
        self.assertEqual(receipt["tiled_calls"], 0)

    def test_source_instantiates_header_template(self):
        self.assertIn("qmm_t_impl", qmm.SOURCE)
        self.assertIn("BM", qmm.SOURCE)
        self.assertEqual(len(qmm.ROOT_HEADERS), 3)


if __name__ == "__main__":
    unittest.main()
