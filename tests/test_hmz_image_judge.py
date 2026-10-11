"""CPU tests for native image request boundaries; no model or paid agent runs."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from orchestrate import hmz_image_judge as j


class ImageJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.root_patch = patch.object(j, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.temporary.cleanup)
        campaign = self.root / j.CAMPAIGN
        campaign.mkdir(parents=True)
        for source in j.REQUIRED_SOURCES:
            path = self.root / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# CPU fixture\n")
        j.g.write_json(campaign / "CLOCK.json", j.CLOCK)
        protocol = j.g.protocol_template()
        protocol.update(status="frozen", reviewer="CPU fixture only")
        j.g.write_json(campaign / "PROTOCOL.json", protocol)
        interpreter = self.root / "image-venv/bin/python"
        j.g.write_json(campaign / "INVENTORY.json", {"python": str(interpreter)})
        repository = self.root / "candidate-workspace"
        repository.mkdir()
        self.config_path = campaign / "hmz-config.json"
        self.raw = {"schema_version": 1, "kind": "hmz.qwen-image21.dual-v1",
            "repository": str(repository), "seed_commit": "1" * 40, "mutable_paths": [j.g.ENTRY],
            "evidence_root": str(campaign / "hmz-evaluations"), "max_attempts": 6,
            "reserved_final_attempts": 1, "ready_path": j.CAMPAIGN + "/READY.json",
            "clock": j.g.pin_file(self.root, campaign / "CLOCK.json"),
            "protocol": j.g.pin_file(self.root, campaign / "PROTOCOL.json"),
            "runtime_inventory": j.g.pin_file(self.root, campaign / "INVENTORY.json"),
            "trusted_sources": {source: j.g.file_hash(self.root / source) for source in j.REQUIRED_SOURCES},
            "review_command": ["/hmz/bin/python", str(self.root / "orchestrate/hmz_image_review.py"),
                "--evidence", "{evidence}", "--worktree", "{worktree}", "--deadline", "{deadline}",
                "--python", "/hmz/bin/python"]}
        self.config = self.write_config()
        self.candidate = "2" * 40

    def write_config(self):
        j.g.write_json(self.config_path, self.raw)
        return j.load_config(self.config_path, j.g.file_hash(self.config_path))

    def readiness(self, *, calibration=None):
        binding = {name: {"path": f"campaigns/cpu/{name}.json", "sha256": "a" * 64}
                   for name in j.g.PIN_NAMES}
        binding.update(schema_version=1, candidate_entry=j.g.ENTRY, numerical_policy=j.g.POLICY,
                       gate_mode="gain", task_intent="evaluation", calibration=calibration,
                       protocol=self.config["protocol"], runtime_inventory=self.config["runtime_inventory"])
        pin_path = self.root / j.CAMPAIGN / "BINDING.json"
        j.g.write_json(pin_path, binding)
        ready = {"kind": "qwen-image21.hmz-ready", "status": "approved", "reviewer": "CPU reviewer",
                 "config_sha256": self.config["_sha256"], "binding": j.g.pin_file(self.root, pin_path)}
        path = self.root / self.config["ready_path"]
        j.g.write_json(path, ready)
        return {"binding": binding, "ready": ready, "ready_raw": path.read_text(),
                "ready_sha256": j.g.file_hash(path), "binding_pin": ready["binding"]}

    def events(self):
        return j.read_events(Path(self.config["evidence_root"]) / "requests.jsonl")

    def test_config_rejects_changed_clock_source_hash_and_allowlist(self):
        with self.assertRaises(ValueError):
            j.load_config(self.config_path, "0" * 64)
        self.raw["mutable_paths"].append("other.py")
        with self.assertRaisesRegex(ValueError, "fixed image scope"):
            self.write_config()
        self.raw["mutable_paths"] = [j.g.ENTRY]
        clock_path = self.root / j.CAMPAIGN / "CLOCK.json"
        j.g.write_json(clock_path, {**j.CLOCK, "start_utc": "2026-10-11T01:00:00Z"})
        self.raw["clock"] = j.g.pin_file(self.root, clock_path)
        with self.assertRaisesRegex(ValueError, "clock changed"):
            self.write_config()

    def test_pending_ready_never_reserves_or_launches_a_model(self):
        with patch.object(j, "check_time"), patch.object(j, "supervise", side_effect=AssertionError("GPU started")):
            result = j.request_action(self.config, "screen", self.candidate, "first")
        self.assertEqual(result["status"], "pending")
        self.assertEqual(self.events(), [])

    def test_trusted_source_change_is_rejected_before_model_execution(self):
        (self.root / "orchestrate/hmz_image_judge.py").write_text("# changed\n")
        with self.assertRaises(ValueError):
            j.load_config(self.config_path, self.config["_sha256"])

    def test_ready_compiles_each_action_without_lowering_evaluation_requirements(self):
        readiness = self.readiness()
        with patch.object(j.g, "compile_binding", return_value=readiness["binding"]) as compile_binding:
            for action, intent, mode, change in (("screen", "exploration", "gain", "candidate"),
                    ("submit", "evaluation", "gain", "candidate"), ("final", "evaluation", "qualify", "measurement")):
                j.compile_ready(self.config, action)
                values = compile_binding.call_args.kwargs
                self.assertEqual((values["task_intent"], values["mode"], values["change_class"]), (intent, mode, change))
                self.assertEqual(values["integration_policy"], "archive_only")

    def test_bad_ready_and_candidate_failures_consume_attempts_and_preserve_final(self):
        self.readiness()
        with patch.object(j, "check_time"), patch.object(j, "compile_ready", side_effect=ValueError("unapproved READY")):
            for number in range(5):
                result = j.request_action(self.config, "screen", self.candidate, f"failure-{number}")
                self.assertEqual(result["status"], "failed")
            with self.assertRaisesRegex(ValueError, "final reservation"):
                j.request_action(self.config, "submit", self.candidate, "sixth-screen")
            final = j.request_action(self.config, "final", self.candidate, "final")
            self.assertEqual(final["status"], "failed")
        self.assertEqual(sum(row["event"] == "reserved" for row in self.events()), 6)
        self.assertEqual(sum(row["event"] == "terminal" for row in self.events()), 6)

    def test_stage_progression_allows_calibration_addition_but_no_source_retry(self):
        ready = self.readiness()
        j.claim_source(self.config, "screen-id", "screen", "source-hash", ready, self.candidate)
        with self.assertRaisesRegex(ValueError, "blindly retried"):
            j.claim_source(self.config, "different-round", "screen", "source-hash", ready, "3" * 40)
        ready["binding"]["calibration"] = {"path": "campaigns/cpu/calibration.json", "sha256": "b" * 64}
        j.claim_source(self.config, "submit-id", "submit", "source-hash", ready, self.candidate)
        with j.ledger_lock(self.config) as ledger:
            j.append_event(ledger, {"event": "terminal", "request_id": "submit-id", "candidate": self.candidate, "status": "eligible"})
        j.claim_source(self.config, "final-id", "final", "source-hash", ready, self.candidate)
        changed = copy.deepcopy(ready)
        changed["binding"]["reference"]["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "authority changed"):
            j.claim_source(self.config, "other-id", "submit", "other-source", changed, self.candidate)

    def test_final_requires_exact_independently_eligible_commit(self):
        with self.assertRaisesRegex(ValueError, "exact independently eligible"):
            j.claim_source(self.config, "final", "final", "source", self.readiness(), self.candidate)

    def test_source_allowlist_rejects_protected_file_or_symlink(self):
        def allowed(repository, *args):
            if args[0] == "rev-parse":
                return self.candidate
            if args[0] == "diff":
                return j.g.ENTRY
            return f"100644 blob {'e' * 40}\t{j.g.ENTRY}"
        with patch.object(j, "git", side_effect=allowed):
            self.assertEqual(len(j.validate_candidate(self.config, self.candidate)), 64)
        with patch.object(j, "git", side_effect=[self.candidate, j.g.ENTRY + "\norchestrate/guard.py"]), \
             self.assertRaisesRegex(ValueError, "protected source"):
            j.validate_candidate(self.config, self.candidate)
        with patch.object(j, "git", side_effect=[self.candidate, j.g.ENTRY, f"120000 blob {'e' * 40}\t{j.g.ENTRY}"]), \
             self.assertRaisesRegex(ValueError, "ordinary, committed"):
            j.validate_candidate(self.config, self.candidate)

    def test_clock_does_not_restart_for_a_new_round(self):
        cutoff = j.epoch(j.CLOCK["source_search_cutoff_utc"])
        with self.assertRaises(TimeoutError):
            j.check_time("screen", cutoff)
        j.check_time("final", cutoff)
        with self.assertRaises(TimeoutError):
            j.check_time("final", j.epoch(j.CLOCK["hard_end_utc"]))

    def test_freeze_uses_detached_commit_and_leaves_worker_checkout_untouched(self):
        original = Path(self.config["repository"]) / "worker.txt"
        original.write_text("unchanged")
        directory = self.root / "freeze"
        directory.mkdir()
        binding = self.readiness()["binding"]
        def create_checkout(argv, **kwargs):
            self.assertEqual(argv[3:6], ["worktree", "add", "--detach"])
            self.assertEqual(argv[-1], self.candidate)
            Path(argv[-2]).mkdir()
        with patch.object(j.subprocess, "run", side_effect=create_checkout):
            checkout = j.freeze(self.config, self.candidate, directory, binding, "freeze-test")
        self.assertEqual(original.read_text(), "unchanged")
        self.assertEqual((checkout / ".task-base").read_text().strip(), self.config["seed_commit"])
        contract = json.loads((checkout / ".task-contract.json").read_text())
        self.assertEqual(contract["acceptance"]["qwen_image21"], binding)
        self.assertEqual(contract["candidate_commit"], self.candidate)

    def test_timeout_kills_the_execution_process_group(self):
        directory = self.root / "timeout"
        directory.mkdir()
        j.g.write_json(directory / "request.json", {"fixture": True})
        process = unittest.mock.Mock(pid=54321)
        process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 1), 0, 0]
        with patch.object(j.subprocess, "Popen", return_value=process), patch.object(j.os, "killpg") as kill, \
             self.assertRaises(subprocess.TimeoutExpired):
            j.supervise(self.config, {"action": "screen"}, directory)
        self.assertEqual([call.args for call in kill.call_args_list], [(54321, signal.SIGTERM), (54321, signal.SIGKILL)])

    def test_submit_requires_collect_review_gate_and_control_before_eligibility(self):
        directory = self.root / "submission"
        directory.mkdir()
        checkout = directory / "checkout"
        checkout.mkdir()
        evidence = checkout / "runs/fixture/semantic"
        evidence.mkdir(parents=True)
        (evidence / "review.json").write_text("{}")
        binding = self.readiness()["binding"]
        source = {"selection": "candidate", "commit": self.candidate}
        performance, actions, control_pass = {"stable_positive_gain": True}, [], [True]
        def command(config, argv, log, **kwargs):
            if "--collect" in argv:
                actions.append("collect")
            elif "--evidence" in argv:
                actions.append("review")
            else:
                negative = "--negative-control" in argv
                actions.append("control" if negative else "gate")
                destination = checkout / "runs/qwen-image21-gate" / str(len(actions))
                destination.mkdir(parents=True)
                j.g.write_json(destination / "gate-result.json", {"status": "pass", "binding": binding,
                    "source": source, "negative_control": negative})
                if not negative:
                    (destination / "timing").mkdir()
                    j.g.write_json(destination / "timing/receipt.json", {"rows": [], "summary": performance})
                log.write_text(("CONTROL PASS\n" if control_pass[0] else "CONTROL FAIL\n") if negative else "GATE PASS\n")
        request = {"action": "submit", "checkout": str(checkout), "binding": binding}
        with patch.object(j, "check_time"), patch.object(j, "check_frozen"), patch.object(j, "load_config"), \
             patch.object(j.g, "validate_binding", return_value={}), patch.object(j.g, "metal_lease", return_value=nullcontext(17)), \
             patch.object(j.g, "candidate_source", return_value=source), patch.object(j.g, "performance_summary", return_value=performance), \
             patch.object(j.semantic, "review_directory", return_value=evidence), patch.object(j.semantic, "check_review") as check_review, \
             patch.object(j.sys, "prefix", str(Path(self.config["_python"]).parent.parent)), \
             patch.object(j.sys, "executable", self.config["_python"]), patch.object(j, "command", side_effect=command):
            result = j.execute(self.config, request, directory)
            self.assertEqual(actions, ["collect", "review", "gate", "control"])
            check_review.assert_called_once()
            control_pass[0] = False
            with self.assertRaisesRegex(ValueError, "unique PASS receipt"):
                j.execute(self.config, request, directory)
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["completed_model_images"], 25)
        self.assertFalse(result["source_integrated"])


if __name__ == "__main__":
    unittest.main()
