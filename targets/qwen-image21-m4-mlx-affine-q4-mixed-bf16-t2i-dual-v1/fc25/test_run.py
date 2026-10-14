"""CPU checks for the reproduction command's failure and cleanup behavior."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import importlib.util
import os
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("snapshot_run", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
POLICY = run.read(HERE / "protocol.json")["resources"]


class ReproductionTests(TestCase):
    def test_existing_output_rejected_before_preflight(self):
        with TemporaryDirectory() as directory, patch.object(run, "check") as check:
            with self.assertRaisesRegex(ValueError, "new output"):
                run.main(
                    [
                        "bench",
                        "--snapshot",
                        directory,
                        "--size",
                        "512x512",
                        "--implementation",
                        "fc25",
                        "--output",
                        directory,
                    ]
                )
            check.assert_not_called()

    def test_timeout_reaps_child_and_preserves_failed_process(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "draw"
            with (Path(directory) / "lease").open("a") as lease:
                with self.assertRaisesRegex(ValueError, "process failed"):
                    run.timed_child(
                        [sys.executable, "-c", "import time; time.sleep(30)"],
                        output,
                        POLICY,
                        1,
                        lease.fileno(),
                    )
            result = run.read(output.with_suffix(".process.json"))
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["resource_abort_reason"], "image_timeout")
            with self.assertRaises(ProcessLookupError):
                os.kill(result["pid"], 0)

    def test_monitor_failure_reaps_child_without_success_label(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "draw"
            with (Path(directory) / "lease").open("a") as lease:
                with patch.object(
                    run,
                    "swap_bytes",
                    side_effect=[0, RuntimeError("missing telemetry")],
                ):
                    with self.assertRaisesRegex(RuntimeError, "missing telemetry"):
                        run.timed_child(
                            [sys.executable, "-c", "import time; time.sleep(30)"],
                            output,
                            POLICY,
                            60,
                            lease.fileno(),
                        )
            result = run.read(output.with_suffix(".process.json"))
            self.assertEqual(result["status"], "failed")
            self.assertIn("missing telemetry", result["monitor_error"])
            with self.assertRaises(ProcessLookupError):
                os.kill(result["pid"], 0)


if __name__ == "__main__":
    main()
