"""CPU tests for the Qwen3.5-4B + DLite window guard: limits, preflight, heartbeat, hard timeout."""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from enginetailor.models.qwen35_dlite import window


def limits(**overrides):
    values = {"timeout_s": 5.0, "heartbeat_s": 0.2, "stall_heartbeats": 0,
              "rss_cap_mb": None, "swap_used_cap_mb": None, "swap_growth_cap_mb": None,
              "disk_min_gb": None, "thermal_abort": None}
    values.update(overrides)
    return window.Limits(**values)


class PureTests(unittest.TestCase):
    def test_cputime_formats(self):
        self.assertEqual(window.parse_cputime("0:01.23"), 1.23)
        self.assertEqual(window.parse_cputime("01:02.34"), 62.34)
        self.assertEqual(window.parse_cputime("1:02:03"), 3723.0)
        self.assertEqual(window.parse_cputime("2-01:02:03"), 2 * 86400 + 3723.0)
        self.assertIsNone(window.parse_cputime(""))
        self.assertIsNone(window.parse_cputime("n/a"))

    def test_limits_report_each_breach(self):
        sample = {"rss_mb": 11_000.0, "swap_used_mb": 5_000.0, "disk_free_gb": 7.0, "thermal": 2}
        breaches = window.check_limits(sample, limits(rss_cap_mb=10_240.0, swap_used_cap_mb=4_096.0,
                                                      disk_min_gb=8.0, thermal_abort=2))
        self.assertEqual({item["code"] for item in breaches}, {"rss", "swap_used", "disk", "thermal"})

    def test_swap_growth_is_relative_to_the_run_start(self):
        sample = {"rss_mb": 100.0, "swap_used_mb": 1_700.0, "disk_free_gb": 50.0, "thermal": 0}
        breaches = window.check_limits(sample, limits(swap_growth_cap_mb=512.0), start_swap_used_mb=1_000.0)
        self.assertEqual([item["code"] for item in breaches], ["swap_growth"])
        self.assertEqual(window.check_limits(sample, limits(swap_growth_cap_mb=800.0),
                                             start_swap_used_mb=1_000.0), [])

    def test_clean_sample_has_no_breach(self):
        self.assertEqual(window.check_limits({"rss_mb": 1, "swap_used_mb": 1, "disk_free_gb": 100,
                                              "thermal": 0}, limits()), [])


class PreflightTests(unittest.TestCase):
    def fake_run(self, *, swap="3500.00M", disk_kb=10 * 1024 * 1024, thermal="0"):
        def run(argv, timeout=15):
            if argv[-1] == "vm.swapusage":
                return f"total = 4096.00M  used = {swap}  free = 0.00M  (encrypted)"
            if argv[-1] == "hw.memsize":
                return "17179869184"
            if argv[0] == "/usr/bin/vm_stat":
                return "Swapouts:                               42\n"
            if argv[0] == "df":
                return ("Filesystem 1024-blocks Used Available Capacity iused ifree %iused Mounted on\n"
                        f"/dev/disk3s1 1000 1 {disk_kb} 10% 0 0 0% /\n")
            if argv[0] == "/usr/bin/notifyutil":
                return f"{thermal}\n"
            return None
        return run

    def test_high_swap_low_disk_and_thermal_fail_closed(self):
        result = window.preflight(".", run=self.fake_run(swap="3500.00M", thermal="2"), load=1.0)
        self.assertFalse(result["ok"])
        text = " ".join(result["failures"])
        self.assertIn("swap used", text)
        self.assertIn("free disk", text)
        self.assertIn("thermal pressure", text)

    def test_clean_host_passes(self):
        result = window.preflight(".", run=self.fake_run(swap="1000.00M",
                                                         disk_kb=20 * 1024 * 1024), load=1.0)
        self.assertTrue(result["ok"], result["failures"])
        self.assertEqual(result["facts"]["swap_used_mb"], 1000.0)
        self.assertAlmostEqual(result["disk_free_gb"], 20.0)

    def test_load_threshold_is_inclusive(self):
        result = window.preflight(".", run=self.fake_run(swap="100.00M",
                                                         disk_kb=20 * 1024 * 1024), load=4.0)
        self.assertFalse(result["ok"])
        self.assertIn("1-min load", " ".join(result["failures"]))


class CliTests(unittest.TestCase):
    def test_preflight_cli_exits_nonzero_on_a_failed_check(self):
        failed = {"ok": False, "failures": ["synthetic"], "facts": {}, "disk_free_gb": 1.0,
                  "thresholds": {}}
        buffer = io.StringIO()
        with mock.patch.object(window, "preflight", return_value=failed):
            with contextlib.redirect_stdout(buffer):
                code = window.main(["--preflight"])
        self.assertEqual(code, 2)
        self.assertIn("synthetic", buffer.getvalue())

    def test_preflight_cli_exits_zero_when_clean(self):
        clean = {"ok": True, "failures": [], "facts": {}, "disk_free_gb": 20.0,
                 "thresholds": {}}
        buffer = io.StringIO()
        with mock.patch.object(window, "preflight", return_value=clean):
            with contextlib.redirect_stdout(buffer):
                code = window.main(["--preflight"])
        self.assertEqual(code, 0)


class GuardProcessTests(unittest.TestCase):
    def run_child(self, code, **overrides):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        receipt = window.run_guarded([sys.executable, "-c", code], cwd=tmp.name,
                                     env=os.environ.copy(), label="test", log_dir=tmp.name,
                                     limits=limits(**overrides))
        return Path(tmp.name), receipt

    def test_timeout_kills_the_process_group(self):
        _, receipt = self.run_child("import time; time.sleep(30)", timeout_s=0.6)
        self.assertTrue(receipt["timed_out"])
        self.assertIn("timeout", receipt["aborted_reason"])
        self.assertLess(receipt["elapsed_s"], 15.0)
        self.assertNotEqual(receipt["returncode"], 0)
        self.assertTrue(receipt["group_gone"])

    def test_sigterm_resistant_child_is_killed(self):
        previous = window.TERMINATE_GRACE_S
        window.TERMINATE_GRACE_S = 0.5
        self.addCleanup(setattr, window, "TERMINATE_GRACE_S", previous)
        _, receipt = self.run_child("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
                                    timeout_s=0.6)
        self.assertIn("timeout", receipt["aborted_reason"])
        self.assertLess(receipt["elapsed_s"], 20.0)
        self.assertTrue(receipt["group_gone"])

    def test_stalled_child_is_stopped_after_three_heartbeats(self):
        _, receipt = self.run_child("import time; time.sleep(30)", timeout_s=10.0,
                                    stall_heartbeats=3)
        self.assertIn("CPU delta 0", receipt["aborted_reason"])
        self.assertLess(receipt["elapsed_s"], 6.0)

    def test_rss_cap_stops_a_runaway_child(self):
        _, receipt = self.run_child("import time\nx = bytearray(256 * 1024 * 1024)\ntime.sleep(30)",
                                    timeout_s=10.0, rss_cap_mb=64.0)
        self.assertIn("rss", receipt["aborted_reason"])
        self.assertLess(receipt["elapsed_s"], 6.0)

    def test_heartbeat_records_child_cpu_and_rss(self):
        directory, receipt = self.run_child(
            "import time\nt = time.time() + 1.0\nwhile time.time() < t: pass", timeout_s=10.0)
        self.assertIsNone(receipt["aborted_reason"])
        self.assertEqual(receipt["returncode"], 0)
        self.assertGreaterEqual(receipt["heartbeats"], 2)
        lines = [json.loads(line) for line in (directory / "test.heartbeat.jsonl").read_text().splitlines()]
        self.assertGreaterEqual(len(lines), 2)
        self.assertTrue(all(line["child_pid"] == receipt["child_pid"] for line in lines))
        self.assertTrue(all(line["child_cputime_s"] is not None for line in lines))
        self.assertTrue(all(line["rss_mb"] is not None for line in lines))
        self.assertTrue(all(line["elapsed_s"] >= 0 for line in lines))


if __name__ == "__main__":
    unittest.main()
