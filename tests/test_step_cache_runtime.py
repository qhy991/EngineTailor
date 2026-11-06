"""Ratio resolution and rollback for the round-10 step-cache runtime entry.

The owner's KEEP integration contract (issue #195) is: default tier 0.25,
``QWENIMG_STEP_CACHE_RATIO`` override, and ``0``/off/none meaning stock
behavior.  These checks pin that contract without a GPU draw; the two
end-to-end rollback proofs (env-off RGB equals the frozen stock RGB, default
draw RGB equals the measured candidate RGB) are in RESULT.md.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / "experiments/qwen-image21-step-cache-20261106/generate.py"
ENV_NAME = "QWENIMG_STEP_CACHE_RATIO"


def _load_generate():
    spec = importlib.util.spec_from_file_location("qwen_image21_step_cache_generate",
                                                  GENERATE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


generate = _load_generate()


class RatioTokenTests(unittest.TestCase):
    def test_rollback_tokens_resolve_to_none(self):
        for token in ("0", "0.0", "off", "none", "null", "", " 0 ", "OFF"):
            with self.subTest(token=token):
                self.assertIsNone(generate.parse_ratio_token(token))

    def test_valid_tiers(self):
        self.assertEqual(generate.parse_ratio_token("0.25"), 0.25)
        self.assertEqual(generate.parse_ratio_token("0.5"), 0.5)
        self.assertEqual(generate.parse_ratio_token("0.01"), 0.01)

    def test_invalid_ratios_raise(self):
        for token in ("-0.1", "0", "1", "1.0", "1.5", "abc"):
            # "0" is a rollback token, so it is valid; the rest are not.
            if token == "0":
                continue
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    generate.parse_ratio_token(token)


class ResolutionOrderTests(unittest.TestCase):
    def test_default_tier_without_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_NAME, None)
            ratio, info = generate.resolve_ratio(None)
        self.assertEqual(ratio, 0.25)
        self.assertEqual(info["source"], "default-tier")
        self.assertFalse(info["rollback"])

    def test_env_overrides_default(self):
        with mock.patch.dict(os.environ, {ENV_NAME: "0.5"}, clear=False):
            ratio, info = generate.resolve_ratio(None)
        self.assertEqual(ratio, 0.5)
        self.assertEqual(info["source"], "env")

    def test_env_off_rolls_back(self):
        with mock.patch.dict(os.environ, {ENV_NAME: "0"}, clear=False):
            ratio, info = generate.resolve_ratio(None)
        self.assertIsNone(ratio)
        self.assertEqual(info["source"], "env")
        self.assertTrue(info["rollback"])

    def test_cli_wins_over_env(self):
        with mock.patch.dict(os.environ, {ENV_NAME: "0.5"}, clear=False):
            ratio, info = generate.resolve_ratio("0.25")
        self.assertEqual(ratio, 0.25)
        self.assertEqual(info["source"], "cli")

    def test_cli_off_rolls_back_even_when_env_requests_a_tier(self):
        with mock.patch.dict(os.environ, {ENV_NAME: "0.5"}, clear=False):
            ratio, info = generate.resolve_ratio("0")
        self.assertIsNone(ratio)
        self.assertEqual(info["source"], "cli")
        self.assertTrue(info["rollback"])

    def test_invalid_cli_token_exits(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_NAME, None)
            with self.assertRaises(SystemExit):
                generate.resolve_ratio("2.0")

    def test_invalid_env_token_exits(self):
        with mock.patch.dict(os.environ, {ENV_NAME: "banana"}, clear=False):
            with self.assertRaises(SystemExit):
                generate.resolve_ratio(None)


class PromptSuiteTests(unittest.TestCase):
    def test_a007_prompts_and_seeds_are_frozen(self):
        class Args:
            prompt = None
            prompt_id = None
            seed = None

        args = Args()
        prompt, seed = generate.choose_prompt(args)
        self.assertEqual(seed, 42)
        self.assertEqual(prompt, generate.PROMPTS[0]["prompt"])
        self.assertIn("exactly three ceramic cups", prompt)

        args.prompt_id = "poster-zh"
        prompt, seed = generate.choose_prompt(args)
        self.assertEqual(seed, 43)
        self.assertIn("今日咖啡", prompt)
        self.assertIn("COFFEE", prompt)

    def test_prompt_and_prompt_id_are_mutually_exclusive(self):
        class Args:
            prompt = "x"
            prompt_id = "poster-zh"
            seed = None

        with self.assertRaises(SystemExit):
            generate.choose_prompt(Args())


class ParserTests(unittest.TestCase):
    def test_snapshot_and_output_are_required(self):
        with self.assertRaises(SystemExit):
            generate.parser().parse_args([])
        args = generate.parser().parse_args(
            ["--snapshot", "/tmp/s", "--output", "/tmp/o.png"])
        self.assertEqual(args.steps, 40)
        self.assertIsNone(args.step_cache_ratio)


if __name__ == "__main__":
    unittest.main()
