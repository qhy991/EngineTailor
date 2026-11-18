"""Regression tests for the baseline environment binding in test_inventory.py.

Written as ``unittest.TestCase`` (not bare ``def test_*`` functions) because the
repository's CI collector today is ``python -m unittest discover``; tests that
only pytest can see would be silent there (see runs/test-inventory-20261118).

The property under test: a baseline is a statement about one environment.  A
run on another interpreter, platform, pytest version or plugin set must be
refused instead of being compared, because a different environment turns
platform-only failures into "new" ones and hides environment-only ones.
"""

import io
import json
import platform
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_inventory():
    path = REPO_ROOT / "scripts" / "test_inventory.py"
    spec = spec_from_file_location("et_test_inventory", path)
    module = module_from_spec(spec)
    # dataclasses resolves field annotations through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


inventory = _load_inventory()


class BaselineEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.junit = self.root / "junit.xml"
        self.baseline = self.root / "baseline.json"
        self.write_junit(1)

    # -- helpers ---------------------------------------------------------

    def write_junit(self, failures, prefix="test_fail"):
        cases = "".join(
            f'<testcase classname="tests.test_sample" name="{prefix}_{index}">'
            f'<failure message="boom">E   AssertionError: boom</failure>'
            f"</testcase>"
            for index in range(failures)
        )
        self.junit.write_text(
            f'<testsuites><testsuite name="pytest" tests="{failures}" '
            f'failures="{failures}" errors="0" skipped="0">{cases}'
            f"</testsuite></testsuites>",
            encoding="utf-8",
        )

    def run_inventory(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = inventory.main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_baseline(self):
        code, _, err = self.run_inventory(
            [
                "baseline",
                "--root",
                str(self.root),
                "--junit",
                str(self.junit),
                "--write",
                str(self.baseline),
            ]
        )
        self.assertEqual(code, 0, err)
        return json.loads(self.baseline.read_text(encoding="utf-8"))

    def check_baseline(self):
        return self.run_inventory(
            [
                "baseline",
                "--root",
                str(self.root),
                "--junit",
                str(self.junit),
                "--check",
                str(self.baseline),
            ]
        )

    def mutate(self, **changes):
        data = json.loads(self.baseline.read_text(encoding="utf-8"))
        data.update(changes)
        self.baseline.write_text(json.dumps(data), encoding="utf-8")

    def mutate_environment(self, **changes):
        data = json.loads(self.baseline.read_text(encoding="utf-8"))
        data["environment"].update(changes)
        self.baseline.write_text(json.dumps(data), encoding="utf-8")

    # -- recording -------------------------------------------------------

    def test_recorded_environment_identifies_this_interpreter(self):
        data = self.write_baseline()
        self.assertEqual(data["schema"], 2)
        environment = data["environment"]
        self.assertEqual(environment["python"], platform.python_version())
        self.assertEqual(environment["platform"], platform.platform())
        self.assertEqual(
            environment["platform_key"],
            f"{platform.system()}/{platform.machine()}",
        )
        self.assertEqual(environment["pytest"], inventory._pytest_version())
        self.assertIsInstance(environment["pytest_plugins"], list)
        for entry in environment["pytest_plugins"]:
            self.assertIn("=", entry)

    # -- same-environment behaviour is unchanged (positive control) ------

    def test_same_environment_check_passes(self):
        self.write_baseline()
        code, out, err = self.check_baseline()
        self.assertEqual(code, 0, err)
        self.assertIn("new:      0", out)

    def test_new_failure_in_the_same_environment_still_fails(self):
        self.write_baseline()
        self.write_junit(2)
        code, out, err = self.check_baseline()
        self.assertEqual(code, 1, err)
        self.assertIn("new:      1", out)

    def test_python_patch_change_alone_is_not_a_mismatch(self):
        data = self.write_baseline()
        major, minor, _ = data["environment"]["python"].split(".")
        patch = "999" if platform.python_version().split(".")[-1] != "999" else "998"
        self.mutate_environment(python=f"{major}.{minor}.{patch}")
        code, out, err = self.check_baseline()
        self.assertEqual(code, 0, err)
        self.assertIn("new:      0", out)

    # -- cross-environment refusal --------------------------------------

    def _assert_refused(self, needle):
        code, out, err = self.check_baseline()
        self.assertEqual(code, 2, err)
        self.assertIn("refusing to compare", err)
        self.assertIn(needle, err)
        # A refused comparison must not print a pass/fail verdict about tests.
        self.assertNotIn("new:", out)

    def test_python_series_mismatch_is_refused(self):
        data = self.write_baseline()
        major = data["environment"]["python"].split(".")[0]
        self.mutate_environment(python=f"{int(major) + 1}.0.0")
        self._assert_refused("python:")

    def test_platform_version_bump_alone_is_not_a_mismatch(self):
        data = self.write_baseline()
        self.mutate_environment(
            platform=data["environment"]["platform"] + "-os-patch-level"
        )
        code, out, err = self.check_baseline()
        self.assertEqual(code, 0, err)
        self.assertIn("new:      0", out)

    def test_platform_mismatch_is_refused(self):
        data = self.write_baseline()
        self.mutate_environment(
            platform_key=data["environment"]["platform_key"] + "-other-platform"
        )
        self._assert_refused("platform key:")

    def test_pytest_version_mismatch_is_refused(self):
        data = self.write_baseline()
        self.mutate_environment(
            pytest=data["environment"]["pytest"] + "-different-version"
        )
        self._assert_refused("pytest:")

    def test_plugin_set_mismatch_is_refused(self):
        data = self.write_baseline()
        self.mutate_environment(
            pytest_plugins=list(data["environment"]["pytest_plugins"])
            + ["pytest-invented=1.0"]
        )
        self._assert_refused("pytest plugins:")

    def test_missing_platform_key_is_refused(self):
        self.write_baseline()
        data = json.loads(self.baseline.read_text(encoding="utf-8"))
        del data["environment"]["platform_key"]
        self.baseline.write_text(json.dumps(data), encoding="utf-8")
        self._assert_refused("platform key:")

    def test_missing_environment_is_refused(self):
        self.write_baseline()
        data = json.loads(self.baseline.read_text(encoding="utf-8"))
        del data["environment"]
        self.baseline.write_text(json.dumps(data), encoding="utf-8")
        self._assert_refused("environment:")

    def test_old_schema_is_refused(self):
        self.write_baseline()
        self.mutate(schema=1)
        code, out, err = self.check_baseline()
        self.assertEqual(code, 2, err)
        self.assertIn("unsupported baseline schema", err)
        self.assertNotIn("new:", out)

    def test_missing_plugin_list_is_refused(self):
        self.write_baseline()
        data = json.loads(self.baseline.read_text(encoding="utf-8"))
        del data["environment"]["pytest_plugins"]
        self.baseline.write_text(json.dumps(data), encoding="utf-8")
        self._assert_refused("pytest plugins:")


if __name__ == "__main__":
    unittest.main()
