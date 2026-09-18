"""The control plane names omoe modules as data; those names must resolve.

Commit 119fdb9 moved every model lane into ``omoe/models/<lane>/`` and updated
the machine-readable control plane but not all of its fixtures, its exporter
profile, or ``guard.py``.  Nothing failed at import time, so the drift was only
visible when a campaign actually dispatched.  These checks are deliberately
cheap (no torch, no GPU, no network) so they can run as a pre-push gate.
"""

from __future__ import annotations

import importlib
import unittest
from pathlib import Path

from orchestrate.change_policy import is_whole_file_protected
from orchestrate.exporter.profiles import profile
from orchestrate.guard import MODEL_SPECS, _MODEL_MODULE_RE

ROOT = Path(__file__).resolve().parents[1]


class ModuleLayout(unittest.TestCase):
    def test_every_model_specs_path_exists(self):
        for relative in MODEL_SPECS:
            with self.subTest(path=relative):
                self.assertTrue(
                    (ROOT / relative).is_file(), f"MODEL_SPECS names a missing file: {relative}"
                )

    def test_every_model_module_is_registered(self):
        """A lane's model module must be in MODEL_SPECS or guard.py rejects it."""
        for path in sorted(ROOT.glob("omoe/models/*/model*.py")):
            relative = path.relative_to(ROOT).as_posix()
            with self.subTest(path=relative):
                self.assertTrue(_MODEL_MODULE_RE.match(relative))
                self.assertIn(
                    relative,
                    MODEL_SPECS,
                    f"{relative} is an unregistered oracle module; add a MODEL_SPECS entry",
                )

    def test_model_modules_are_not_whole_file_protected(self):
        """Oracles are frozen per-function by MODEL_SPECS, not sealed whole-file.

        Sealing them whole-file silently disables the optimization loop: every
        candidate edit to a lane is auto-rejected before the gate ever runs.
        """
        for relative in MODEL_SPECS:
            if _MODEL_MODULE_RE.match(relative):
                with self.subTest(path=relative):
                    self.assertFalse(
                        is_whole_file_protected(relative),
                        f"{relative} is whole-file protected; the lane cannot be optimized",
                    )

    def test_every_exporter_profile_source_exists(self):
        for name in ("qwen3", "llama"):
            for relative in profile(name).source_files:
                with self.subTest(profile=name, path=relative):
                    self.assertTrue(
                        (ROOT / relative).exists(),
                        f"export profile {name!r} names a missing source: {relative}",
                    )

    def test_registered_model_families_import(self):
        """serve_openai cannot load a model if these lazy imports are stale."""
        for module, symbol in (
            ("omoe.models.qwen3.model", "Qwen3"),
            ("omoe.models.llama.model", "Llama"),
        ):
            with self.subTest(module=module):
                self.assertTrue(hasattr(importlib.import_module(module), symbol))


if __name__ == "__main__":
    unittest.main()
