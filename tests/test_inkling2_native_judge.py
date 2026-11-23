"""The native judge refuses unsafe trials, records every outcome, and guards each engine process."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_native_judge as judge  # noqa: E402


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


class NativeSubmitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        (self.repo / "engine").mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "lane")
        _git(self.repo, "config", "user.email", "t@t")
        _git(self.repo, "config", "user.name", "t")
        (self.repo / "gate.py").write_text("trusted\n")
        (self.repo / "engine" / "model.py").write_text("v1\n")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", "lane")
        baseline = root / "b.json"
        baseline.write_text("{}")
        self.config = {"repository": str(self.repo), "lane_branch": "lane", "evidence_root": str(root / "ev"),
                       "engine_path": "engine", "quick_baseline": str(baseline), "full_baseline": str(baseline),
                       "lane_python": sys.executable, "model_dir": "/nonexistent", "memory_ceiling_gb": 84,
                       "engine_python_home": "/nonexistent", "engine_site_packages": "/nonexistent",
                       "evaluator_paths": ["gate.py"]}
        _git(self.repo, "checkout", "-qb", "task")

    def tearDown(self):
        subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)
        self.tmp.cleanup()

    def commit(self, name, text):
        (self.repo / name).write_text(text)
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", name)
        return _git(self.repo, "rev-parse", "HEAD")

    def test_engine_edit_is_measured_but_evaluator_edit_is_refused(self):
        rigged = self.commit("gate.py", "rigged\n")
        record = judge.submit(self.config, rigged, "fast", "rigged")
        self.assertEqual(record["status"], "refused")
        self.assertIn("trusted evaluator", record["reason"])
        self.assertEqual(record["trial"], 1)

    def test_running_omlx_server_refuses_before_any_engine_starts(self):
        candidate = self.commit("engine/model.py", "v2\n")
        with mock.patch.object(judge.base, "omlx_servers", return_value=[4242]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched") as run:
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "full", "busy")
        run.assert_not_called()
        self.assertEqual((record["status"], record["verdict"]), ("refused", "NO_RESULT"))

    def test_engine_crash_is_an_error_row_not_a_lost_trial(self):
        candidate = self.commit("engine/model.py", "v3\n")
        with mock.patch.object(judge.base, "omlx_servers", return_value=[]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "run_watched", return_value=1):
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "fast", "crash")
        self.assertEqual(record["status"], "error")
        self.assertIn("native_e2e exited 1", record["reason"])
        self.assertTrue(record["overlay_sha256"])


class WatchTests(unittest.TestCase):
    def test_footprint_ceiling_and_swap_growth_abort(self):
        w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=90.0), \
                mock.patch.object(judge.base, "free_gb", return_value=20.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=w.swap_start):
            with self.assertRaises(MemoryError):
                w.check(1, 84.0)
        w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=40.0), \
                mock.patch.object(judge.base, "free_gb", return_value=20.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=w.swap_start + 3.0):
            with self.assertRaises(MemoryError):
                w.check(1, 84.0)

    def test_parked_swap_alone_is_not_an_abort(self):
        with mock.patch.object(judge.base, "swap_used_gb", return_value=9.0):
            w = judge.Watched({"max_swap_growth_gb": 2.0})
        with mock.patch.object(judge.base, "footprint_gb", return_value=60.0), \
                mock.patch.object(judge.base, "free_gb", return_value=10.0), \
                mock.patch.object(judge.base, "swap_used_gb", return_value=9.2):
            w.check(1, 84.0)
        self.assertEqual(w.max_rss, 60.0)


if __name__ == "__main__":
    unittest.main()
