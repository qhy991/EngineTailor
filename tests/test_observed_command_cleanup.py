"""The observation must survive a failing cleanup (round 119, issue #529).

`_observe_command` rewrites its receipt on every exit path, but round 118 found
a `KeyError: 'returncode'` about one run in three inside a loaded batch run:
when `_stop_group` itself failed (the `ps` snapshot raised BlockingIOError /
EAGAIN), the observation lost `returncode`, the cleanup error replaced the real
`TimeoutExpired`, and the measured child was left running.

These tests pin all three properties and need only the standard library, so
`unittest discover` (today's CI runner) collects them instead of waiting for
the pytest switch planned for round 120. They assert the receipt the failure
path actually writes, not the pre-registered wording.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrate.campaign import target_qualify as qualify

SLEEP = [sys.executable, "-c", "import time; time.sleep(30)"]


def process_state(pid):
    """`ps` STAT for `pid`: '' when gone, 'Z…' when an unreaped zombie."""
    return subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                          capture_output=True, text=True).stdout.strip()


class ObservedCommandCleanupTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="r119-observed-"))
        self.addCleanup(shutil.rmtree, self.directory, True)

    def observe(self, timeout=0.5):
        """Run a command that must time out; return (receipt row, raised error)."""
        receipt = {"status": "failed", "target_commit": "exact-fixture-source", "commands": {}}
        receipt_path = self.directory / "receipt.json"
        raised = None
        try:
            qualify._observe_command(SLEEP, checkout=self.directory, log_path=self.directory / "gate.log",
                                     timeout=timeout, receipt=receipt, action="gate",
                                     receipt_path=receipt_path)
        except BaseException as exc:  # noqa: BLE001 - the failure is the subject
            raised = exc
        else:
            self.fail("a timing-out command must not return normally")
        row = json.loads(receipt_path.read_text())["commands"]["gate"]
        self.addCleanup(self._reap, row.get("pid"))
        return row, raised

    @staticmethod
    def _reap(pid):
        if isinstance(pid, int):
            subprocess.run(["kill", "-9", str(pid)], capture_output=True)

    def test_a_failed_scan_still_reaps_the_child_and_records_the_timeout(self):
        def unavailable():
            raise BlockingIOError(35, "Resource temporarily unavailable")

        with mock.patch.object(qualify, "_process_rows", unavailable):
            row, raised = self.observe()

        self.assertIsInstance(raised, subprocess.TimeoutExpired)
        self.assertEqual((row["status"], row["error_type"]), ("failed", "TimeoutExpired"))
        self.assertTrue(row["timed_out"])
        self.assertNotIn("cleanup_error_type", row)
        self.assertIsNotNone(row["returncode"])
        self.assertFalse(process_state(row["pid"]), "the measured child must not survive its timeout")

    def test_a_failing_cleanup_keeps_the_original_error_and_records_returncode(self):
        def broken(process):
            raise BlockingIOError(35, "cleanup scan failed")

        with mock.patch.object(qualify, "_stop_group", broken):
            row, raised = self.observe()

        # The command's own failure, not the cleanup failure, reaches the caller.
        self.assertIsInstance(raised, subprocess.TimeoutExpired)
        self.assertEqual(row["error_type"], "TimeoutExpired")
        self.assertEqual(row["cleanup_error_type"], "BlockingIOError")
        self.assertIn("returncode", row)
        self.assertIsNotNone(row["returncode"])
        self.assertFalse(process_state(row["pid"]), "the fallback must reap a child cleanup dropped")

    def test_a_completed_command_is_unchanged(self):
        receipt = {"status": "failed", "target_commit": "exact-fixture-source", "commands": {}}
        receipt_path = self.directory / "receipt.json"
        code = qualify._observe_command([sys.executable, "-c", "print('ok')"], checkout=self.directory,
                                        log_path=self.directory / "gate.log", timeout=10, receipt=receipt,
                                        action="gate", receipt_path=receipt_path)
        row = json.loads(receipt_path.read_text())["commands"]["gate"]
        self.assertEqual((code, row["status"], row["returncode"]), (0, "completed", 0))
        self.assertNotIn("timed_out", row)
        self.assertNotIn("cleanup_error_type", row)


if __name__ == "__main__":
    unittest.main()
