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

    def test_scoped_policy_rejects_batches_and_submit_before_reservation(self):
        config = {**self.config, "measurement_policy": j.SCOPED_POLICY}
        for action, cases, reason in (("submit", ["composition-en-512x512"], "shared"),
                ("screen", None, "shared"), ("screen", ["unknown"], "shared"),
                ("screen", ["composition-en-512x512", "poster-zh-512x512"], "shared"),
                ("screen", ["composition-en-512x512"] * 3, "shared"),
                ("screen", ["composition-en-512x512"], "")):
            with self.subTest(action=action, cases=cases), patch.object(j, "check_time"), \
                 patch.object(j, "supervise") as launch, self.assertRaises(ValueError):
                j.request_action(config, action, self.candidate, "bad-scope", cases=cases, rationale=reason)
            launch.assert_not_called()
        self.assertEqual(self.events(), [])

    def test_scoped_final_and_screen_generate_only_selected_images_without_qualification(self):
        config = {**self.config, "measurement_policy": j.SCOPED_POLICY}
        for action in ("screen", "final"):
            for cases in (["composition-en-1024x576"],
                          ["composition-en-512x512", "poster-zh-1024x576"]):
                request = {"action": action, "checkout": str(self.root), "binding": {"reference": {}},
                           "cases": cases, "rationale": "Changed shared denoiser; test both affected shapes"}
                with self.subTest(action=action, cases=cases), patch.object(j, "check_time"), \
                     patch.object(j, "check_frozen"), patch.object(j, "load_config"), \
                     patch.object(j.g, "validate_binding", return_value={}) as binding, \
                     patch.object(j.g, "metal_lease", return_value=nullcontext(17)), \
                     patch.object(j.g, "candidate_source", return_value={}), \
                     patch.object(j.g, "corpus_cases", return_value={case: {} for case in cases}), \
                     patch.object(j.g, "verify_runtime"), patch.object(j.g, "validate_timed_image") as pixels, \
                     patch.object(j.g, "run_image", return_value={"wall_seconds": 42}) as generate, \
                     patch.object(j.sys, "prefix", str(Path(config["_python"]).parent.parent)), \
                     patch.object(j.sys, "executable", config["_python"]), \
                     patch.object(j, "command", side_effect=AssertionError("batch qualification launched")):
                    result = j.execute(config, request, self.root)
                self.assertEqual([call.kwargs["case_id"] for call in generate.call_args_list], cases)
                self.assertEqual(pixels.call_count, len(cases))
                self.assertFalse(binding.call_args.kwargs["require_calibration"])
                self.assertEqual(result["completed_model_images"], len(cases))
                self.assertEqual(result["status"], "archive_only")
                self.assertEqual(result["stable_speedup"], "unknown")
                self.assertFalse(result["source_integrated"])

    def test_scoped_separate_shapes_allowed_but_same_shape_cannot_be_rerolled(self):
        config = {**self.config, "measurement_policy": j.SCOPED_POLICY}
        ready = self.readiness()
        small, wide = ["composition-en-512x512"], ["composition-en-1024x576"]
        j.claim_source(config, "small", "screen", "source", ready, self.candidate, small)
        j.claim_source(config, "wide", "screen", "source", ready, self.candidate, wide)
        with self.assertRaisesRegex(ValueError, "blindly retried"):
            j.claim_source(config, "reroll", "screen", "source", ready, self.candidate, small)
        with self.assertRaisesRegex(ValueError, "scoped-screened"):
            j.claim_source(config, "final", "final", "source", ready, self.candidate, small)
        with j.ledger_lock(config) as ledger:
            j.append_event(ledger, {"event": "terminal", "candidate": self.candidate, "status": "archive_only"})
        j.claim_source(config, "final", "final", "source", ready, self.candidate, small)

    def test_scoped_final_compiles_as_exploration_with_original_oracle(self):
        config = {**self.config, "measurement_policy": j.SCOPED_POLICY}
        readiness = self.readiness()
        with patch.object(j.g, "compile_binding", return_value=readiness["binding"]) as compile_binding:
            j.compile_ready(config, "final")
        self.assertEqual(compile_binding.call_args.kwargs["task_intent"], "exploration")
        self.assertEqual(compile_binding.call_args.kwargs["integration_policy"], "archive_only")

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

    def amend_budget(self, limit=64):
        previous = self.root / j.CAMPAIGN / "previous-config.json"
        previous.write_bytes(self.config_path.read_bytes())
        with j.ledger_lock(self.config) as ledger:
            snapshot = self.root / j.CAMPAIGN / "ledger-before.jsonl"
            snapshot.write_bytes(ledger.read_bytes())
            events = j.read_events(ledger)
        starts = [row for row in events if row["event"] == "reserved"]
        review = {"kind": "qwen-image21.attempt-budget-amendment", "status": "approved",
                  "reviewer": "CPU reviewer", "user_instruction": "Increase screening quota",
                  "previous_config": j.g.pin_file(self.root, previous), "previous_max_attempts": 6,
                  "max_attempts": limit, "reserved_final_attempts": 1, "attempts_used": len(starts),
                  "ledger_snapshot": j.g.pin_file(self.root, snapshot),
                  "reopened_final_request_ids": [row["request_id"] for row in starts if row["action"] == "final"]}
        approval = self.root / j.CAMPAIGN / "budget-approval.json"
        j.g.write_json(approval, review)
        self.raw.update(max_attempts=limit, measurement_policy=j.SCOPED_POLICY,
                        budget_amendment=j.g.pin_file(self.root, approval))
        return self.write_config()

    def completed_six(self):
        self.raw["measurement_policy"] = j.SCOPED_POLICY
        self.config = self.write_config()
        for number in range(6):
            request = j.reserve(self.config, "final" if number == 5 else "screen", self.candidate, f"r{number}")
            with j.ledger_lock(self.config) as ledger:
                j.append_event(ledger, {"event": "terminal", "request_id": request, "status": "failed"})

    def test_amendment_preserves_failed_counts_and_reopens_only_historical_final(self):
        self.completed_six()
        before = (Path(self.config["evidence_root"]) / "requests.jsonl").read_bytes()
        amended = self.amend_budget()
        j.reserve(amended, "screen", "3" * 40, "seventh")
        self.assertEqual(j.budget_state(amended, self.events()), (7, 64, False))
        self.assertTrue((Path(amended["evidence_root"]) / "requests.jsonl").read_bytes().startswith(before))
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(self.config, "screen", self.candidate, "old-contract-still-closed")
        j.reserve(amended, "final", "3" * 40, "new-final")
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(amended, "screen", "4" * 40, "after-new-final")

    def test_amended_cap_reserves_final_and_never_resets_original_clock(self):
        self.completed_six()
        amended = self.amend_budget(8)
        j.reserve(amended, "screen", self.candidate, "seventh")
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(amended, "screen", self.candidate, "eighth-screen")
        j.reserve(amended, "final", "3" * 40, "eighth-final")
        self.assertEqual(j.budget_state(amended, self.events()), (8, 8, True))
        with self.assertRaises(TimeoutError):
            j.check_time("screen", j.epoch(j.CLOCK["source_search_cutoff_utc"]))

    def test_budget_change_requires_approval_and_complete_unchanged_history(self):
        self.raw["max_attempts"] = 64
        with self.assertRaisesRegex(ValueError, "pinned owner amendment"):
            self.write_config()
        self.raw["max_attempts"] = 6
        self.raw["measurement_policy"] = j.SCOPED_POLICY
        self.config = self.write_config()
        j.reserve(self.config, "screen", self.candidate, "in-flight")
        with self.assertRaisesRegex(ValueError, "completed, fully retained"):
            self.amend_budget()

    def test_amendment_rejects_history_rewrite_or_clock_change(self):
        self.completed_six()
        amended = self.amend_budget()
        ledger = Path(amended["evidence_root"]) / "requests.jsonl"
        original = ledger.read_bytes()
        ledger.write_bytes(original.replace(b'"failed"', b'"eligible"', 1))
        with self.assertRaisesRegex(ValueError, "ledger prefix"):
            j.reserve(amended, "screen", self.candidate, "rewritten-history")
        ledger.write_bytes(original)
        self.raw["clock"] = {"path": "other-clock.json", "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "fixed campaign scope"):
            j.validate_budget_amendment(self.raw)


    def continue_after_final(self):
        self.completed_six()
        self.config = self.amend_budget()
        request = j.reserve(self.config, "final", self.candidate, "later-final")
        with j.ledger_lock(self.config) as ledger:
            j.append_event(ledger, {"event": "terminal", "request_id": request, "status": "failed"})
            snapshot = self.root / j.CAMPAIGN / "continuation-ledger.jsonl"
            snapshot.write_bytes(ledger.read_bytes())
        previous = self.root / j.CAMPAIGN / "continuation-previous.json"
        previous.write_bytes(self.config_path.read_bytes())
        events = self.events()
        review = {"kind": "qwen-image21.owner-continuation", "status": "approved",
            "reviewer": "CPU fixture", "user_instruction": "Continue within original remaining budget",
            "previous_config": j.g.pin_file(self.root, previous),
            "ledger_snapshot": j.g.pin_file(self.root, snapshot), "attempts_used": 7,
            "start_utc": j.CLOCK["start_utc"], "hard_end_utc": j.CLOCK["hard_end_utc"],
            "source_search_cutoff_utc": "2026-10-11T12:13:14Z",
            "reopened_final_request_ids": [row["request_id"] for row in events
                if row["event"] == "reserved" and row["action"] == "final"]}
        approval = self.root / j.CAMPAIGN / "continuation.json"
        j.g.write_json(approval, review)
        self.raw["continuation_amendment"] = j.g.pin_file(self.root, approval)
        return self.write_config(), approval

    def test_continuation_reopens_only_completed_history_and_retains_hard_end(self):
        config, _ = self.continue_after_final()
        self.assertEqual(j.budget_state(config, self.events()), (7, 64, False))
        now = j.epoch("2026-10-11T09:20:00Z")
        j.check_time("screen", now, config=config)
        with self.assertRaises(TimeoutError):
            j.check_time("screen", now, config=self.config)
        with self.assertRaises(TimeoutError):
            j.check_time("screen", j.epoch("2026-10-11T12:13:14Z"), config=config)
        with self.assertRaises(TimeoutError):
            j.check_time("final", j.epoch(j.CLOCK["hard_end_utc"]), config=config)
        j.reserve(config, "screen", "4" * 40, "new-direction")
        j.reserve(config, "final", "4" * 40, "new-final")
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(config, "screen", "5" * 40, "after-final")

    def test_continuation_rejects_scope_clock_reserve_and_history_changes(self):
        config, approval = self.continue_after_final()
        original = json.loads(approval.read_text())
        for key, value in [("hard_end_utc", "2026-10-11T13:43:14Z"),
                           ("source_search_cutoff_utc", "2026-10-11T12:30:00Z"),
                           ("attempts_used", 0), ("reopened_final_request_ids", [])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                j.g.write_json(approval, {**original, key: value})
                self.raw["continuation_amendment"] = j.g.pin_file(self.root, approval)
                self.write_config()
        j.g.write_json(approval, original)
        self.raw["continuation_amendment"] = j.g.pin_file(self.root, approval)
        config = self.write_config()
        ledger = Path(config["evidence_root"]) / "requests.jsonl"
        ledger.write_bytes(ledger.read_bytes().replace(b'"failed"', b'"eligible"', 1))
        with self.assertRaisesRegex(ValueError, "prefix"):
            j.validate_continuation(config)


class FlameJudgeTests(unittest.TestCase):
    write_config = ImageJudgeTests.write_config
    events = ImageJudgeTests.events

    def setUp(self):
        ImageJudgeTests.setUp(self)
        self.campaign = "campaigns/new-flame-cpu-test"
        campaign = self.root / self.campaign
        (campaign / "hmz").mkdir(parents=True)
        self.clock = {"start_utc": "2026-10-11T10:40:32Z", "source_search_cutoff_utc": "2026-10-11T22:10:32Z",
                      "hard_end_utc": "2026-10-11T22:40:32Z", "budget_hours": 12}
        j.g.write_json(campaign / "CLOCK.json", self.clock)
        service = self.root / "orchestrate/hmz_image_service.py"
        service.write_text("# trusted CPU service\n")
        self.raw["trusted_sources"]["orchestrate/hmz_image_service.py"] = j.g.file_hash(service)
        self.raw.update(schema_version=2, kind=j.FLAME_KIND, campaign=self.campaign,
                        task_branch="task/new-flame", max_attempts=64, measurement_policy=j.SCOPED_POLICY,
                        evidence_root=str(campaign / "hmz-evaluations"),
                        clock=j.g.pin_file(self.root, campaign / "CLOCK.json"),
                        ready_path=self.campaign + "/hmz/READY.json",
                        completion_marker=self.campaign + "/hmz/COMPLETED.json")
        self.config_path = campaign / "hmz/config.json"
        self.approval_path = campaign / "hmz/LAUNCH.json"
        self.approve()

    def approve(self):
        review = {"schema_version": 1, "kind": "qwen-image21.flame-launch-approval", "status": "approved",
                  "reviewer": "CPU fixture", "user_instruction": "Start new fixed twelve-hour campaign",
                  **{key: self.raw[key] for key in j.LAUNCH_FIELDS}}
        j.g.write_json(self.approval_path, review)
        self.raw["launch_approval"] = j.g.pin_file(self.root, self.approval_path)
        self.config = self.write_config()
        return self.config

    def readiness(self):
        binding = {name: {"path": f"campaigns/cpu/{name}.json", "sha256": "a" * 64}
                   for name in j.g.PIN_NAMES}
        binding.update(protocol=self.config["protocol"], runtime_inventory=self.config["runtime_inventory"], calibration=None)
        pin_path = self.root / self.campaign / "hmz/BINDING.json"
        j.g.write_json(pin_path, binding)
        ready = {"kind": "qwen-image21.hmz-ready", "status": "approved", "reviewer": "CPU reviewer",
                 "config_sha256": self.config["_sha256"], "binding": j.g.pin_file(self.root, pin_path)}
        path = self.root / self.config["ready_path"]
        j.g.write_json(path, ready)
        return {"binding": binding, "ready": ready, "ready_raw": path.read_text(),
                "ready_sha256": j.g.file_hash(path), "binding_pin": ready["binding"]}

    def test_launch_approval_binds_every_scope_field(self):
        original = copy.deepcopy(self.raw)
        for key in j.LAUNCH_FIELDS:
            with self.subTest(field=key):
                self.raw = copy.deepcopy(original)
                self.raw[key] = "changed" if isinstance(self.raw[key], str) else None
                with self.assertRaises((ValueError, TypeError)):
                    self.write_config()
        self.raw = original
        self.raw.pop("launch_approval")
        with self.assertRaises(ValueError):
            self.write_config()

    def test_new_clock_never_uses_or_resets_old_clock(self):
        self.assertEqual(j.deadline("screen", self.config), j.epoch(self.clock["source_search_cutoff_utc"]))
        j.check_time("screen", j.epoch(self.clock["start_utc"]), config=self.config)
        with self.assertRaises(TimeoutError):
            j.check_time("screen", j.epoch(self.clock["source_search_cutoff_utc"]), config=self.config)
        j.check_time("final", j.epoch(self.clock["source_search_cutoff_utc"]), config=self.config)
        with self.assertRaises(TimeoutError):
            j.check_time("final", j.epoch(self.clock["hard_end_utc"]), config=self.config)
        with self.assertRaises(TimeoutError):
            j.check_time("screen", j.epoch(self.clock["start_utc"]) - 1, config=self.config)
        for key, value in [("hard_end_utc", "2026-10-11T23:40:32Z"),
                           ("source_search_cutoff_utc", "2026-10-11T22:20:32Z"), ("budget_hours", 13)]:
            with self.subTest(field=key):
                path = self.root / self.campaign / "CLOCK.json"
                j.g.write_json(path, {**self.clock, key: value})
                self.raw["clock"] = j.g.pin_file(self.root, path)
                with self.assertRaisesRegex(ValueError, "twelve hours"):
                    self.approve()

    def test_new_authorization_cannot_reopen_old_campaign_or_use_amendments(self):
        original = copy.deepcopy(self.raw)
        for changes in ({"campaign": j.CAMPAIGN}, {"measurement_policy": None},
                        {"max_attempts": 65}, {"task_branch": "main"},
                        {"budget_amendment": {}}, {"continuation_amendment": {}}):
            with self.subTest(changes=changes):
                self.raw = {**original, **changes}
                with self.assertRaises(ValueError):
                    self.approve()

    def test_config_ready_evidence_and_completion_paths_are_campaign_scoped(self):
        original = copy.deepcopy(self.raw)
        for key, value in [("ready_path", j.CAMPAIGN + "/READY.json"),
                           ("evidence_root", str(self.root / j.CAMPAIGN / "hmz-evaluations")),
                           ("completion_marker", self.campaign + "/hmz/../COMPLETED.json"),
                           ("completion_marker", self.campaign + "/hmz/config.json"),
                           ("completion_marker", self.campaign + "/hmz/STOP.json")]:
            with self.subTest(field=key, value=value):
                self.raw = {**original, key: value}
                with self.assertRaises(ValueError):
                    self.approve()
        self.raw = original
        self.approve()
        self.config_path = self.root / self.campaign / "outside-config.json"
        with self.assertRaisesRegex(ValueError, "campaign/hmz"):
            self.write_config()

    def test_ready_rejects_binding_from_old_campaign(self):
        ready = self.readiness()["ready"]
        ready["binding"]["path"] = j.CAMPAIGN + "/BINDING.json"
        j.g.write_json(self.root / self.config["ready_path"], ready)
        with self.assertRaisesRegex(ValueError, "escaped"):
            j.compile_ready(self.config, "screen")

    def test_fresh_ledger_reserves_final_and_closes_without_old_prefix(self):
        self.assertEqual(j.budget_state(self.config, []), (0, 64, False))
        for number in range(63):
            j.reserve(self.config, "screen", self.candidate, f"screen-{number}")
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(self.config, "screen", self.candidate, "overflow")
        j.reserve(self.config, "final", self.candidate, "final")
        self.assertEqual(j.budget_state(self.config, self.events()), (64, 64, True))
        with self.assertRaisesRegex(ValueError, "final reservation"):
            j.reserve(self.config, "final", self.candidate, "again")
        with patch.object(j.time, "time", return_value=j.epoch(self.clock["start_utc"]) + 1):
            self.assertEqual(j.preflight(self.config)["status"], "closed")

    def test_screen_dedup_is_per_source_and_resolution(self):
        ready = self.readiness()
        j.claim_source(self.config, "one", "screen", "same", ready, self.candidate, ["composition-en-512x512"])
        with self.assertRaisesRegex(ValueError, "blindly retried"):
            j.claim_source(self.config, "reroll", "screen", "same", ready, self.candidate, ["poster-zh-512x512"])
        j.claim_source(self.config, "wide", "screen", "same", ready, self.candidate, ["poster-zh-1024x576"])

    def test_final_cannot_end_new_campaign_before_cutoff_or_consume_quota(self):
        self.readiness()
        with patch.object(j.time, "time", return_value=j.epoch(self.clock["start_utc"]) + 1), \
             patch.object(j, "supervise") as launch:
            with self.assertRaisesRegex(TimeoutError, "last thirty minutes"):
                j.request_action(self.config, "final", self.candidate, "premature-final",
                                 cases=["composition-en-512x512"], rationale="Affected path")
        launch.assert_not_called()
        self.assertEqual(self.events(), [])
        self.assertFalse((self.root / self.config["completion_marker"]).exists())

    def test_final_requires_exact_previously_screened_cases(self):
        ready = self.readiness()
        with j.ledger_lock(self.config) as ledger:
            j.append_event(ledger, {"event": "terminal", "action": "screen", "status": "archive_only",
                                   "candidate": self.candidate, "cases": ["composition-en-512x512"]})
        with self.assertRaisesRegex(ValueError, "same exact candidate and cases"):
            j.claim_source(self.config, "different-scene", "final", "same", ready, self.candidate,
                           ["poster-zh-512x512"])
        with self.assertRaisesRegex(ValueError, "same exact candidate and cases"):
            j.claim_source(self.config, "unscreened-wide", "final", "same", ready, self.candidate,
                           ["composition-en-512x512", "poster-zh-1024x576"])
        j.claim_source(self.config, "final", "final", "same", ready, self.candidate,
                       ["composition-en-512x512"])

    def test_new_ledger_rejects_transplanted_old_history(self):
        with self.assertRaisesRegex(ValueError, "another configuration"):
            j.budget_state(self.config, [{"event": "reserved", "request_id": "old", "action": "screen",
                                         "config_sha256": "old-configuration"}])

    def test_final_terminal_writes_completion_marker_even_on_failure(self):
        self.readiness()
        with patch.object(j, "check_time"), patch.object(j, "compile_ready", side_effect=ValueError("CPU failure")):
            result = j.request_action(self.config, "final", self.candidate, "final",
                                      cases=["composition-en-512x512"], rationale="Affected small path")
        marker = json.loads((self.root / self.config["completion_marker"]).read_text())
        self.assertEqual(marker["request_id"], result["request_id"])
        self.assertEqual(marker["status"], "failed")
        self.assertTrue(j.budget_state(self.config, self.events())[2])

    def test_stop_blocks_direct_requests_and_preflight(self):
        (self.config_path.parent / "STOP.json").write_text("{}")
        with self.assertRaises(InterruptedError):
            j.check_time("final", config=self.config)
        self.assertEqual(j.preflight(self.config)["status"], "closed")
        self.assertEqual(self.events(), [])

    def test_flame_never_enters_twenty_five_image_branch(self):
        ImageJudgeTests.test_scoped_final_and_screen_generate_only_selected_images_without_qualification(self)
        ImageJudgeTests.test_scoped_policy_rejects_batches_and_submit_before_reservation(self)


if __name__ == "__main__":
    unittest.main()
