"""CPU checks that the dlite regression checklist covers the frozen 26 cases without gaps."""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKLIST = ROOT / "experiments/dlite-prefill-ane-20261113/regression.json"
WORKLOAD = ROOT / "targets/qwen35-4b-dlite-m4-bf16-v1/workload.json"


class RegressionChecklistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checklist = json.loads(CHECKLIST.read_text())
        cls.workload = json.loads(WORKLOAD.read_text())

    def test_schema_and_workload_binding(self):
        self.assertEqual(self.checklist["schema"], "enginetailor.dlite_prefill.regression.v1")
        self.assertEqual(self.checklist["target"], "qwen35-4b-dlite-m4-bf16-v1")
        digest = hashlib.sha256(WORKLOAD.read_bytes()).hexdigest()
        self.assertEqual(self.checklist["workload"]["sha256"], digest)
        self.assertEqual(self.checklist["workload"]["cases"], 26)

    def test_every_workload_case_appears_once_with_its_identity(self):
        frozen = {case["id"]: case for case in self.workload["cases"]}
        listed = {case["id"]: case for case in self.checklist["cases"]}
        self.assertEqual(set(frozen), set(listed))
        for case_id, case in frozen.items():
            row = listed[case_id]
            self.assertEqual(row["weight"], case["weight"], case_id)
            self.assertEqual(row["timing"], bool(case["timing"]), case_id)
            self.assertEqual(row["group"], case["group"], case_id)
            self.assertEqual(row["language"], case["language"], case_id)
            self.assertEqual(row["prompt_tokens"], case["prompt_tokens"], case_id)
        self.assertEqual(sum(1 for row in listed.values() if row["timing"]), 10)
        self.assertEqual(sum(1 for row in listed.values() if not row["timing"]), 16)

    def test_phases_carry_keep_stop_and_resource_caps(self):
        self.assertEqual(set(self.checklist["phases"]), {"P0a", "P0b", "P1"})
        for name, phase in self.checklist["phases"].items():
            self.assertTrue(phase["keep"], name)
            self.assertTrue(phase["stop"], name)
            self.assertIn("rss_gb", phase["caps"], name)
            self.assertIn("disk_gb", phase["caps"], name)
            self.assertLessEqual(phase["caps"]["rss_gb"], 10, name)

    def test_abort_rules_cover_the_required_hard_and_soft_conditions(self):
        hard = {rule["code"] for rule in self.checklist["abort"]["hard"]}
        soft = {rule["code"] for rule in self.checklist["abort"]["soft"]}
        for code in ("rss_over_cap", "swap_used", "swap_growth", "disk", "thermal",
                     "visit_timeout_twice", "lock_wait", "stall"):
            self.assertIn(code, hard)
        for code in ("visit_timeout_once", "gate_fail", "semantic_fail", "case_regression",
                     "predicted_gain_below_stop", "compile_time"):
            self.assertIn(code, soft)

    def test_heartbeat_and_void_bounds_are_pinned(self):
        heartbeat = self.checklist["heartbeat"]
        self.assertEqual(heartbeat["interval_s"], 30)
        self.assertEqual(heartbeat["stall_heartbeats"], 3)
        self.assertEqual(heartbeat["stall_seconds"], 90)
        for field in ("child_cputime_s", "child_cpu_delta_s", "rss_mb", "swap_used_mb",
                      "swapouts", "disk_free_gb", "elapsed_s"):
            self.assertIn(field, heartbeat["fields"])
        self.assertEqual(self.checklist["void"]["block_swapouts_mb_max"], 1024)
        self.assertEqual(self.checklist["void"]["block_swap_growth_mb_max"], 256)

    def test_admission_and_rollback_name_the_registered_checks(self):
        admission = " ".join(self.checklist["admission"]["candidate_source_admission"])
        self.assertIn("gate_final", admission)
        self.assertIn("bench.py", admission)
        self.assertIn("26", admission)
        self.assertIn("3%", admission)
        self.assertIn("installed rollback path", admission)
        self.assertIn("revert", self.checklist["rollback"]["on_failure"])

    def test_docs_exist_and_name_the_operational_shell(self):
        gate = (ROOT / "experiments/dlite-prefill-ane-20261113/GATE.md").read_text()
        regression = (ROOT / "experiments/dlite-prefill-ane-20261113/REGRESSION.md").read_text()
        self.assertIn("gate_final", gate)
        self.assertIn("CONTROL PASS", gate)
        self.assertIn("回滚", gate)
        self.assertIn("45", gate)
        self.assertIn("心跳", regression)
        self.assertIn("RSS", regression)
        self.assertIn("swap", regression)
        self.assertIn("3%", regression)


if __name__ == "__main__":
    unittest.main()
