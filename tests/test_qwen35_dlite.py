"""CPU checks for the Qwen3.5-4B + DLite rule, frozen workload, registration and paired bench."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from enginetailor.models.qwen35_dlite import bench, contract, gate


def oracle_case(case_id, language, n, margin=2.0):
    ids = list(range(n))
    return {"id": case_id, "language": language, "trajectory": ids, "fp32_argmax": ids, "fp32_margin": [margin] * n}


def shifted(ids, positions):
    return [t + 1 if i in positions else t for i, t in enumerate(ids)]


class Qwen35DliteRuleTests(unittest.TestCase):
    def setUp(self):
        self.cases = [oracle_case("zh", "zh", 100), oracle_case("en", "en", 100)]
        self.exact = {c["id"]: list(c["fp32_argmax"]) for c in self.cases}

    def test_exact_and_two_percent_drift_pass(self):
        self.assertTrue(gate.score(self.cases, self.exact)["passed"])
        two = {k: shifted(v, {0, 1}) for k, v in self.exact.items()}
        self.assertTrue(gate.score(self.cases, two)["passed"])

    def test_three_percent_in_one_language_fails_even_when_overall_passes(self):
        result = gate.score(self.cases, {"zh": shifted(self.exact["zh"], {0, 1, 2}), "en": self.exact["en"]})
        self.assertGreaterEqual(result["agreement"], gate.THRESHOLD)
        self.assertFalse(result["passed"])

    def test_corrupted_control_is_rejected(self):
        bad = {k: [(t + 1) % contract.VOCAB for t in v] for k, v in self.exact.items()}
        result = gate.score(self.cases, bad)
        self.assertFalse(result["passed"])
        self.assertEqual(result["matched"], 0)

    def test_confident_agreement_counts_only_high_margin_positions(self):
        cases = [oracle_case("zh", "zh", 10, margin=0.1), oracle_case("en", "en", 10)]
        result = gate.score(cases, {"zh": shifted(list(range(10)), {0}), "en": list(range(10))})
        self.assertEqual((result["confident_matched"], result["confident_total"]), (10, 10))

    def test_missing_cases_and_length_mismatch_are_refused(self):
        with self.assertRaises(ValueError):
            gate.score(self.cases, {"zh": self.exact["zh"]})
        with self.assertRaises(ValueError):
            gate.score(self.cases, {"zh": self.exact["zh"][:-1], "en": self.exact["en"]})


class Qwen35DliteWorkloadTests(unittest.TestCase):
    def test_frozen_workload_matches_its_recorded_hashes(self):
        data, sha = contract.workload()
        self.assertEqual(sha, hashlib.sha256(contract.WORKLOAD_PATH.read_bytes()).hexdigest())
        timing = [c for c in data["cases"] if c["timing"]]
        self.assertEqual(len(timing), 10)
        self.assertAlmostEqual(sum(c["weight"] for c in timing), 1.0)

    def test_tampered_prompt_ids_are_refused(self):
        data = json.loads(contract.WORKLOAD_PATH.read_text())
        data["cases"][0]["prompt_token_ids"][0] += 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workload.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "differ from their recorded hash"):
                contract.workload(path)

    def test_oracle_and_calibration_bind_the_frozen_workload(self):
        _, sha = contract.workload()
        ref = contract.TARGET_DIR / "reference"
        oracle = json.loads((ref / "oracle.json").read_text())
        calibration = json.loads((ref / "calibration.json").read_text())
        self.assertEqual(oracle["workload_sha256"], sha)
        self.assertEqual(calibration["oracle_sha256"], contract.sha256(ref / "oracle.json"))
        self.assertTrue(calibration["stock_single_row"]["passed"])
        self.assertTrue(calibration["engine_8_row_verify"]["passed"])
        self.assertFalse(calibration["corrupted_control"]["passed"])

    def test_registered_gate_pins_the_frozen_oracle(self):
        from enginetailor.models.qwen35_dlite import gate_final
        self.assertEqual(gate_final.ORACLE_SHA256, contract.sha256(gate_final.ORACLE))


class Qwen35DliteRegistrationTests(unittest.TestCase):
    def test_gate_is_registered_and_measurement_is_protected(self):
        from orchestrate.change_policy import is_whole_file_protected
        from orchestrate.gate_registry import GATES
        capability = GATES["enginetailor.models.qwen35_dlite.gate_final"]
        self.assertEqual(capability.smoke_module, "enginetailor.models.qwen35_dlite.smoke")
        self.assertEqual(capability.precisions, frozenset({"bf16"}))
        for name in ("contract.py", "reference.py", "gate.py", "gate_final.py", "bench.py", "smoke.py"):
            self.assertTrue(is_whole_file_protected(f"enginetailor/models/qwen35_dlite/{name}"), name)
        self.assertTrue(is_whole_file_protected("targets/qwen35-4b-dlite-m4-bf16-v1/reference/oracle.json"))
        self.assertFalse(is_whole_file_protected("enginetailor/models/qwen35_dlite/engine.py"))

    def test_pair_maps_palindromic_visits_to_abba(self):
        block = {"order": ["candidate", "baseline", "twin", "twin", "baseline", "candidate"],
                 "calls": [{"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}, {"x": 5}, {"x": 6}]}
        self.assertEqual(bench.pair(block, "baseline", "candidate"),
                         {"order": "BAAB", "calls": [{"x": 1}, {"x": 2}, {"x": 5}, {"x": 6}]})
        self.assertEqual(bench.pair(block, "baseline", "twin")["order"], "ABBA")


if __name__ == "__main__":
    unittest.main()
