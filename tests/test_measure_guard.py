"""CPU tests for the measurement-path guard: arms, out dirs, host preflight, criteria.

The failure this suite reproduces is the one that cost a full ABBA run: a driver
compares its passed ``--baseline`` string against the full ``HEAD`` recorded by
the arm child, so a short SHA fails after the arm has run.  ``launch`` must pass
the resolved full SHA and must make an interrupted ``--out`` rerunnable.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from enginetailor.tools import measure_guard as guard

DRIVER = textwrap.dedent(
    """
    import argparse, json, pathlib, subprocess, sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo")
    parser.add_argument("--baseline")
    parser.add_argument("--out")
    parser.add_argument("--mode", default="ok")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    recorded = subprocess.check_output(
        ["git", "-C", args.repo, "rev-parse", args.baseline], text=True
    ).strip()
    # This is the abba_driver comparison that reported "timed arm source differs":
    # the child records the full commit while the parent still holds the raw string.
    if args.baseline != recorded:
        print("timed arm source differs", file=sys.stderr)
        sys.exit(4)
    if args.mode == "partial":
        (out / "partial.txt").write_text("half a run")
        sys.exit(1)
    (out / "report.json").write_text(json.dumps({"ok": True}))
    """
)


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr or proc.stdout)
    return proc.stdout.strip()


def capture(function, *args, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = function(*args, **kwargs)
    return code, buffer.getvalue()


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def make_repo(self) -> tuple[Path, str, str]:
        repo = self.tmp / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.name", "test")
        git(repo, "config", "user.email", "test@example.invalid")
        (repo / "a.txt").write_text("a")
        git(repo, "add", "a.txt")
        git(repo, "commit", "-qm", "first")
        baseline = git(repo, "rev-parse", "HEAD")
        (repo / "b.txt").write_text("b")
        git(repo, "add", "b.txt")
        git(repo, "commit", "-qm", "second")
        return repo, baseline, git(repo, "rev-parse", "HEAD")

    def make_driver(self) -> Path:
        path = self.tmp / "driver.py"
        path.write_text(DRIVER)
        return path

    def make_criteria(self) -> Path:
        path = self.tmp / "criteria.md"
        path.write_text("# run\n\n## 3. 判据\n\n- five positive blocks\n- median gain > floor\n")
        return path


class ArmTests(TempDirTest):
    def test_short_sha_resolves_to_the_full_commit(self):
        repo, full, head = self.make_repo()
        self.assertEqual(guard.resolve_commit(repo, full[:8]), full)
        self.assertEqual(guard.resolve_commit(repo, "HEAD"), head)

    def test_unknown_revision_is_refused_before_anything_runs(self):
        repo, _, _ = self.make_repo()
        with self.assertRaises(guard.GuardError) as caught:
            guard.resolve_commit(repo, "deadbeef")
        self.assertIn("cannot resolve", str(caught.exception))
        self.assertIn("full 40-hex SHA", str(caught.exception))

    def test_arm_report_marks_a_resolved_short_sha(self):
        repo, full, head = self.make_repo()
        result = guard.check_arms(repo, full[:8], "HEAD")
        self.assertEqual(result["candidate"]["commit"], head)
        self.assertTrue(result["ok"])
        self.assertEqual(result["baseline"]["commit"], full)
        self.assertTrue(result["baseline"]["resolved_from_short"])
        self.assertFalse(result["candidate"]["resolved_from_short"])

    def test_same_arm_is_refused_unless_explicitly_allowed(self):
        repo, full, _ = self.make_repo()
        self.assertFalse(guard.check_arms(repo, full, full)["ok"])
        self.assertTrue(guard.check_arms(repo, full, full, require_distinct=False)["ok"])

    def test_check_arms_cli_exit_codes(self):
        repo, full, _ = self.make_repo()
        code, printed = capture(guard.main, ["check-arms", "--repo", str(repo), "--baseline", full[:8]])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["baseline"]["commit"], full)
        code, _ = capture(guard.main, ["check-arms", "--repo", str(repo), "--baseline", "not-a-ref"])
        self.assertEqual(code, 3)


class OutputDirTests(TempDirTest):
    def test_classification(self):
        self.assertEqual(guard.classify_out(self.tmp / "absent")["kind"], "absent")

        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(guard.classify_out(empty)["kind"], "empty")

        partial = self.tmp / "partial"
        partial.mkdir()
        (partial / "block-0-A.json").write_text("{}")
        self.assertEqual(guard.classify_out(partial)["kind"], "partial")

        complete = self.tmp / "complete"
        complete.mkdir()
        (complete / "report.json").write_text("{}")
        self.assertEqual(guard.classify_out(complete)["kind"], "complete")

        blocked = self.tmp / "file"
        blocked.write_text("not a directory")
        self.assertEqual(guard.classify_out(blocked)["kind"], "blocked")

    def test_a_completed_guard_sidecar_is_complete_without_report_json(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "block-0-A.json").write_text("{}")
        sidecar = guard.out_sidecar(out)
        sidecar.mkdir()
        (sidecar / "guard.json").write_text(json.dumps({"state": "completed", "exit_code": 0}))
        self.assertEqual(guard.classify_out(out)["kind"], "complete")

    def test_quarantine_preserves_the_partial_run_and_its_sidecar(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "block-0-A.json").write_text("evidence")
        sidecar = guard.out_sidecar(out)
        sidecar.mkdir()
        (sidecar / "guard.json").write_text("{}")
        plan = guard.prepare_out(out, moment=datetime(2026, 11, 13, tzinfo=timezone.utc))
        self.assertEqual(plan["action"], "quarantined")
        self.assertEqual(len(plan["quarantined"]), 2)
        self.assertFalse(out.exists())
        self.assertFalse(sidecar.exists())
        moved = {Path(row["from"]).name: Path(row["to"]) for row in plan["quarantined"]}
        self.assertEqual((moved["run"] / "block-0-A.json").read_text(), "evidence")
        self.assertIn("20261113T000000Z", moved["run"].name)

    def test_a_completed_run_is_refused_without_an_explicit_flag(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "report.json").write_text("{}")
        with self.assertRaises(guard.GuardError) as caught:
            guard.prepare_out(out)
        self.assertIn("--replace-complete", str(caught.exception))
        plan = guard.prepare_out(out, replace_complete=True)
        self.assertEqual(plan["action"], "quarantined")
        self.assertFalse(out.exists())

    def test_absent_out_is_used_without_creating_it(self):
        out = self.tmp / "fresh"
        self.assertEqual(guard.prepare_out(out)["action"], "use")
        self.assertFalse(out.exists())

    def test_dangerous_paths_are_refused(self):
        with self.assertRaises(guard.GuardError):
            guard.prepare_out(Path.cwd())
        target = self.tmp / "target"
        target.mkdir()
        link = self.tmp / "link"
        link.symlink_to(target)
        with self.assertRaises(guard.GuardError):
            guard.prepare_out(link)

    def test_check_out_cli_classifies_and_quarantines(self):
        out = self.tmp / "run"
        out.mkdir()
        (out / "partial.txt").write_text("x")
        code, printed = capture(guard.main, ["check-out", "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["out"]["kind"], "partial")
        code, printed = capture(guard.main, ["check-out", "--out", str(out), "--quarantine"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)["action"], "quarantined")


class CriteriaTests(TempDirTest):
    def test_json_requires_metric_and_decision_rule(self):
        valid = self.tmp / "criteria.json"
        valid.write_text(json.dumps({"metric": "ms", "decision_rule": "5/5 positive"}))
        self.assertTrue(guard.validate_criteria(valid)["ok"])
        invalid = self.tmp / "bad.json"
        invalid.write_text(json.dumps({"metric": "ms"}))
        self.assertFalse(guard.validate_criteria(invalid)["ok"])
        broken = self.tmp / "broken.json"
        broken.write_text("{")
        self.assertFalse(guard.validate_criteria(broken)["ok"])

    def test_markdown_needs_a_nonempty_criteria_section(self):
        good = self.tmp / "good.md"
        good.write_text("## 2. 预注册判据\n\n阈值与测法同时落盘。\n")
        self.assertTrue(guard.validate_criteria(good)["ok"])
        empty = self.tmp / "empty-section.md"
        empty.write_text("## 判据\n\n## 其他\n\n正文\n")
        self.assertFalse(guard.validate_criteria(empty)["ok"])
        unrelated = self.tmp / "unrelated.md"
        unrelated.write_text("# notes\n\nnothing here\n")
        self.assertFalse(guard.validate_criteria(unrelated)["ok"])

    def test_missing_and_empty_files_are_refused(self):
        self.assertFalse(guard.validate_criteria(self.tmp / "missing.md")["ok"])
        blank = self.tmp / "blank.md"
        blank.write_text("   \n")
        self.assertFalse(guard.validate_criteria(blank)["ok"])


class HostTests(TempDirTest):
    def test_swap_parsing_covers_macos_formats(self):
        self.assertEqual(guard.parse_swap_used_mib("total = 4096.00M  used = 893.56M  free = 0.00M"), 893.56)
        self.assertEqual(guard.parse_swap_used_mib("total = 4.00G  used = 1.50G"), 1536.0)
        self.assertIsNone(guard.parse_swap_used_mib(None))
        self.assertIsNone(guard.parse_swap_used_mib("nothing"))

    def test_worktree_list_parser(self):
        text = "worktree /a\nHEAD 1\n\nworktree /b\nHEAD 2\n"
        self.assertEqual(guard.parse_worktree_list(text), ["/a", "/b"])

    def test_cache_state_counts_packages_and_bytes(self):
        cache = self.tmp / "cache"
        package = cache / "a.mlpackage"
        package.mkdir(parents=True)
        (package / "w.bin").write_bytes(b"x" * 1024)
        compiled = cache / "b.mlmodelc"
        compiled.mkdir()
        (compiled / "c.bin").write_bytes(b"y" * 2048)
        row = guard.cache_state(cache)
        self.assertTrue(row["exists"])
        self.assertEqual(row["packages"], 2)
        self.assertEqual(row["mlpackage"], 1)
        self.assertEqual(row["mlmodelc"], 1)
        self.assertEqual(row["bytes"], 3072)

    def clean_patches(self):
        return [
            mock.patch.object(guard, "disk_free_gib", return_value=100.0),
            mock.patch.object(guard, "swap_used_mib", return_value=100.0),
            mock.patch.object(guard, "load1", return_value=1.0),
            mock.patch.object(guard, "thermal_pressure", return_value=0),
            mock.patch.object(guard, "lock_holders", return_value=[
                {"path": "/tmp/lock", "exists": True, "holder_pids": []}
            ]),
            mock.patch.object(guard, "cache_state", return_value={
                "path": "/cache", "exists": True, "bytes": 2 ** 30, "gib": 1.0,
                "files": 10, "mlpackage": 32, "mlmodelc": 0, "packages": 32,
            }),
            mock.patch.object(guard, "worktree_report", return_value={
                "count": 5, "paths": [], "error": None
            }),
        ]

    def test_clean_host_passes(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
        self.assertTrue(result["ok"], result["failures"])

    def test_each_gate_fails_closed(self):
        cases = {
            "disk": {"disk_free_gib": 1.0},
            "swap": {"swap_used_mib": 9000.0},
            "load": {"load1": 9.0},
            "thermal": {"thermal_pressure": 2},
            "lock": {"lock_holders": [{"path": "/tmp/lock", "exists": True, "holder_pids": [42]}]},
            "cache-missing": {"cache_state": {
                "path": "/cache", "exists": False, "bytes": 0, "gib": 0.0,
                "files": 0, "mlpackage": 0, "mlmodelc": 0, "packages": 0,
            }},
        }
        for label, override in cases.items():
            with self.subTest(label=label):
                patches = self.clean_patches()
                for patch in patches:
                    patch.start()
                    self.addCleanup(patch.stop)
                with mock.patch.object(guard, next(iter(override)), return_value=next(iter(override.values()))):
                    result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
                self.assertFalse(result["ok"], label)

    def test_cache_package_floor_and_worktree_gate(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        thresholds = guard.HostThresholds(min_cache_packages=64)
        result = guard.preflight(repo=self.tmp, disk_path=self.tmp,
                                 thresholds=thresholds, caches=["/cache"])
        self.assertFalse(result["ok"])
        self.assertIn("32 package(s)", " ".join(result["failures"]))

        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 30, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"],
                                     thresholds=guard.HostThresholds(max_worktrees=20))
        self.assertFalse(result["ok"])
        self.assertIn("30 worktrees", " ".join(result["failures"]))
        with mock.patch.object(guard, "worktree_report", return_value={
            "count": 30, "paths": [], "error": None
        }):
            result = guard.preflight(repo=self.tmp, disk_path=self.tmp, caches=["/cache"])
        self.assertTrue(result["ok"])
        self.assertIn("prune-merged-worktrees", " ".join(result["warnings"]))

    def test_preflight_cli_exit_codes(self):
        patches = self.clean_patches()
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        code, printed = capture(
            guard.main,
            ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp),
             "--cache", "/cache", "--min-cache-packages", "32"],
        )
        self.assertEqual(code, 0, printed)
        self.assertTrue(json.loads(printed)["ok"])

        with mock.patch.object(guard, "disk_free_gib", return_value=1.0):
            code, printed = capture(
                guard.main,
                ["preflight", "--repo", str(self.tmp), "--disk-path", str(self.tmp)],
            )
        self.assertEqual(code, 3)
        self.assertFalse(json.loads(printed)["ok"])


class LaunchTests(TempDirTest):
    def launch(self, repo: Path, out: Path, driver: Path, *extra: str, criteria: Path | None = None):
        argv = [
            "launch", "--repo", str(repo), "--out", str(out),
            "--baseline", extra[0] if extra else "HEAD",
            "--candidate", "HEAD", "--skip-preflight",
        ]
        if criteria is not None:
            argv += ["--criteria", str(criteria)]
        argv += ["--", sys.executable, str(driver), "--repo", str(repo),
                 "--baseline", "{baseline}", "--out", "{out}"]
        return capture(guard.main, argv)

    def test_short_sha_fails_through_the_driver_but_passes_through_the_guard(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()

        direct_out = self.tmp / "direct"
        direct = subprocess.run(
            [sys.executable, str(driver), "--repo", str(repo), "--baseline", full[:8],
             "--out", str(direct_out)], capture_output=True, text=True,
        )
        self.assertEqual(direct.returncode, 4)
        self.assertIn("timed arm source differs", direct.stderr)

        guarded_out = self.tmp / "guarded"
        code, printed = self.launch(repo, guarded_out, driver, full[:8], criteria=criteria)
        self.assertEqual(code, 0, printed)
        self.assertTrue((guarded_out / "report.json").is_file())
        receipt = json.loads((guard.out_sidecar(guarded_out) / "guard.json").read_text())
        self.assertEqual(receipt["state"], "completed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["arms"]["baseline"]["commit"], full)
        self.assertIn(full, receipt["command"])

    def test_missing_criteria_blocks_the_run_but_is_recordable(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        out = self.tmp / "no-criteria"
        code, _ = self.launch(repo, out, driver, full)
        self.assertEqual(code, 3)
        self.assertFalse(out.exists())

        out = self.tmp / "skip-criteria"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-criteria", "--skip-preflight", "--",
            sys.executable, str(driver), "--repo", str(repo),
            "--baseline", "{baseline}", "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        receipt = json.loads((guard.out_sidecar(out) / "guard.json").read_text())
        self.assertTrue(receipt["criteria"]["skipped"])

    def test_a_partial_rerun_is_quarantined_and_succeeds(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "rerun"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-preflight", "--criteria", str(criteria), "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}", "--mode", "partial",
        ]
        code, _ = capture(guard.main, argv)
        self.assertEqual(code, 1)
        self.assertTrue((out / "partial.txt").is_file())

        code, printed = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 0, printed)
        self.assertFalse((out / "partial.txt").exists())
        moved = list(self.tmp.glob("rerun.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertTrue((moved[0] / "partial.txt").is_file())

    def test_a_completed_run_is_refused_then_can_be_replaced(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "complete"
        code, _ = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 0)
        report = out / "report.json"
        original = report.read_bytes()

        code, printed = self.launch(repo, out, driver, full, criteria=criteria)
        self.assertEqual(code, 3)
        self.assertIn("completed run", printed)
        self.assertEqual(report.read_bytes(), original)

        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--skip-preflight", "--criteria", str(criteria),
            "--replace-complete", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        moved = list(self.tmp.glob("complete.attempt-*"))
        self.assertEqual(len(moved), 1)
        self.assertEqual((moved[0] / "report.json").read_bytes(), original)

    def test_preflight_refusal_happens_before_the_out_dir_is_touched(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "host-refused"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--criteria", str(criteria), "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        with mock.patch.object(guard, "preflight", return_value={
            "ok": False, "failures": ["synthetic host gate"], "facts": {}, "thresholds": {},
        }):
            code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("synthetic host gate", printed)
        self.assertFalse(out.exists())
        self.assertFalse(guard.out_sidecar(out).exists())

    def test_dry_run_resolves_and_creates_nothing(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "dry"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full[:8],
            "--candidate", "HEAD", "--criteria", str(criteria), "--skip-preflight",
            "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        payload = json.loads(printed)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["arms"]["baseline"]["commit"], full)
        self.assertIn(full, payload["command"])
        self.assertFalse(out.exists())
        self.assertFalse(guard.out_sidecar(out).exists())

    def test_dry_run_reports_a_failing_host_gate_without_refusing(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        out = self.tmp / "dry-host"
        argv = [
            "launch", "--repo", str(repo), "--out", str(out), "--baseline", full,
            "--candidate", "HEAD", "--criteria", str(criteria), "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        with mock.patch.object(guard, "preflight", return_value={
            "ok": False, "failures": ["synthetic host gate"], "facts": {}, "thresholds": {},
        }):
            code, printed = capture(guard.main, argv)
        self.assertEqual(code, 0, printed)
        payload = json.loads(printed)
        self.assertFalse(payload["preflight"]["ok"])
        self.assertFalse(out.exists())

    def test_dry_run_refuses_a_dangerous_out_path(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        argv = [
            "launch", "--repo", str(repo), "--out", str(Path.cwd()),
            "--baseline", full, "--candidate", "HEAD", "--criteria", str(criteria),
            "--skip-preflight", "--dry-run", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "{out}",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("refusing", printed)

    def test_command_must_use_the_guarded_placeholders(self):
        repo, full, _ = self.make_repo()
        driver = self.make_driver()
        criteria = self.make_criteria()
        argv = [
            "launch", "--repo", str(repo), "--out", str(self.tmp / "bad"),
            "--baseline", full, "--criteria", str(criteria), "--skip-preflight", "--",
            sys.executable, str(driver), "--repo", str(repo), "--baseline", "{baseline}",
            "--out", "somewhere-else",
        ]
        code, printed = capture(guard.main, argv)
        self.assertEqual(code, 3)
        self.assertIn("{out}", printed)


if __name__ == "__main__":
    unittest.main()
