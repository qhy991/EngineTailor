"""CPU tests for the dlite gate path: command construction, receipt parsing and PASS/rollback decision."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments/dlite-prefill-ane-20261113/run_gate.py"
SPEC = importlib.util.spec_from_file_location("dlite_run_gate", MODULE_PATH)
run_gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_gate)


def measurement(**overrides):
    value = {"source_commit": "abc123", "workload_sha256": "wl", "oracle_sha256": "or",
             "negative_control": False, "numeric": {"passed": True},
             "speculative_consistency": {"passed": True}}
    value.update(overrides)
    return value


def parsed(value, verdict="GATE PASS"):
    return {"measurement": value, "verdict": verdict, "control_verdict": None}


class ParseTests(unittest.TestCase):
    def test_measurement_and_verdict_are_extracted(self):
        text = "\n".join(["progress", "MEASUREMENT_JSON " + json.dumps(measurement()), "GATE PASS"])
        result = run_gate.parse_output(text)
        self.assertEqual(result["verdict"], "GATE PASS")
        self.assertEqual(result["measurement"]["source_commit"], "abc123")

    def test_last_verdict_wins_and_bad_json_is_not_invented(self):
        text = "\n".join(["GATE FAIL", "GATE PASS", "MEASUREMENT_JSON {oops", "CONTROL PASS"])
        result = run_gate.parse_output(text)
        self.assertEqual(result["verdict"], "GATE PASS")
        self.assertEqual(result["control_verdict"], "CONTROL PASS")
        self.assertIsNone(result["measurement"])

    def test_commands_name_the_registered_module_and_control(self):
        gate = run_gate.gate_command("/python", "/model", "/draft")
        control = run_gate.gate_command("/python", "/model", "/draft", negative=True)
        self.assertEqual(gate[1:3], ["-m", "enginetailor.models.qwen35_dlite.gate_final"])
        self.assertNotIn("--negative-control", gate)
        self.assertEqual(control[-1], "--negative-control")


class DecisionTests(unittest.TestCase):
    def decide(self, gate_run=None, gate_parsed=None, control_run=None, control_parsed=None, **overrides):
        expected = {"expected_commit": "abc123", "workload_sha256": "wl", "oracle_sha256": "or"}
        expected.update(overrides)
        return run_gate.decide(gate_run or {"returncode": 0}, gate_parsed or parsed(measurement()),
                               control_run, control_parsed, **expected)

    def test_gate_and_control_pass(self):
        control = measurement(negative_control=True, numeric={"passed": False},
                              speculative_consistency=None)
        decision, reasons, incomplete = self.decide(
            control_run={"returncode": 0}, control_parsed=parsed(control, "CONTROL PASS"))
        self.assertEqual((decision, reasons, incomplete), ("PASS", [], False))

    def test_gate_verdict_fail_is_fail(self):
        decision, reasons, _ = self.decide(gate_parsed=parsed(measurement(numeric={"passed": False}),
                                                              "GATE FAIL"))
        self.assertEqual(decision, "FAIL")
        self.assertIn("gate verdict", " ".join(reasons))

    def test_pin_mismatch_is_fail(self):
        decision, reasons, _ = self.decide(gate_parsed=parsed(measurement(source_commit="other")))
        self.assertEqual(decision, "FAIL")
        self.assertIn("source", " ".join(reasons))

    def test_timeout_is_incomplete_and_names_the_abort(self):
        decision, reasons, incomplete = self.decide(gate_run={"aborted_reason": "timeout after 2700 s"})
        self.assertEqual((decision, incomplete), ("INCOMPLETE", True))
        self.assertIn("timeout", " ".join(reasons))

    def test_missing_measurement_is_incomplete(self):
        decision, _, incomplete = self.decide(gate_parsed={"measurement": None, "verdict": "GATE PASS"})
        self.assertEqual((decision, incomplete), ("INCOMPLETE", True))

    def test_passed_gate_without_control_is_incomplete(self):
        decision, reasons, incomplete = self.decide()
        self.assertEqual((decision, incomplete), ("INCOMPLETE", True))
        self.assertIn("negative control", " ".join(reasons))

    def test_control_that_does_not_reject_is_fail(self):
        control = measurement(negative_control=True, numeric={"passed": True},
                              speculative_consistency=None)
        decision, reasons, _ = self.decide(control_run={"returncode": 0},
                                           control_parsed=parsed(control, "CONTROL PASS"))
        self.assertEqual(decision, "FAIL")
        self.assertIn("control verdict", " ".join(reasons))


class DryRunTests(unittest.TestCase):
    def test_dry_run_prints_the_window_command_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gate"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = run_gate.main(["--dry-run", "--model", "/model", "--draft", "/draft",
                                      "--out", str(out), "--baseline-ref", "HEAD"])
            plan = json.loads(buffer.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(plan["control_command"][-1], "--negative-control")
            self.assertIn("--acquire-timeout", plan["lock_run_command"])
            self.assertIn("600", plan["lock_run_command"])
            self.assertIn("gate_final", " ".join(plan["gate_command"]))
            self.assertEqual(plan["caps"]["timeout_s"], 2700.0)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
