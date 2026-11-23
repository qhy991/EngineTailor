"""Inkling2 judge: every outcome is one ledger row; the judge alone decides admission."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_judge as judge  # noqa: E402

NOISE = {"ttft": 0.02, "suite": 0.03}


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = {"evidence_root": self.tmp.name}

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, **fields):
        base = {"utc": "2026-11-23T00:00:00Z", "round": "r", "tier": "full", "status": "measured",
                "verdict": "ADMITTED", "suite_request_latency_s": 700.0,
                "cells": {"e1k/o1024": {"tpot_ms": 19.0, "ttft_s": 0.4}}}
        return {**base, **fields}

    def test_rows_are_numbered_and_mirrored_in_csv(self):
        self.assertEqual(judge.append_trial(self.config, self.record(round="a")), 1)
        self.assertEqual(judge.append_trial(self.config, self.record(round="b", status="error",
                                                                     verdict="NO_RESULT")), 2)
        ledger = Path(self.tmp.name) / "ledger"
        trials = judge.read_trials(ledger)
        self.assertEqual([t["trial"] for t in trials], [1, 2])
        rows = list(csv.DictReader((ledger / "trials.csv").open()))
        self.assertEqual([r["round"] for r in rows], ["a", "b"])
        self.assertEqual(rows[0]["e1k/o1024:tpot_ms"], "19.0")

    def test_concurrent_appends_never_interleave(self):
        threads = [threading.Thread(target=judge.append_trial,
                                    args=(self.config, self.record(round=f"r{i}"))) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        trials = judge.read_trials(Path(self.tmp.name) / "ledger")
        self.assertEqual(sorted(t["trial"] for t in trials), list(range(1, 13)))

    def test_progress_tracks_only_admitted_full_trials(self):
        judge.append_trial(self.config, self.record(round="a", suite_request_latency_s=720.0))
        judge.append_trial(self.config, self.record(round="b", tier="fast", verdict="SCREENED",
                                                    suite_request_latency_s=100.0))
        judge.append_trial(self.config, self.record(round="c", verdict="REJECTED",
                                                    suite_request_latency_s=600.0))
        judge.append_trial(self.config, self.record(round="d", suite_request_latency_s=690.0))
        rows = list(csv.DictReader((Path(self.tmp.name) / "ledger" / "progress.csv").open()))
        self.assertEqual([r["best_admitted_suite_s"] for r in rows], ["720.0", "720.0", "720.0", "690.0"])
        self.assertEqual(judge.best(self.config)["round"], "d")


class DecisionTests(unittest.TestCase):
    def measured(self, **fields):
        base = {"status": "measured", "garbled": 0, "gate": "PASS", "control": "PASS", "semantic": "PASS",
                "suite_change": -0.05,
                "cell_changes": {"e1k/o1024": {"ttft_s": 0.0, "tpot_ms": -0.05}}}
        return {**base, **fields}

    def test_fast_never_admits(self):
        self.assertEqual(judge.decide("fast", self.measured(), NOISE)[0], "SCREENED")

    def test_full_admits_on_semantic_correctness_and_a_gain(self):
        self.assertEqual(judge.decide("full", self.measured(), NOISE)[0], "ADMITTED")
        self.assertEqual(judge.decide("full", self.measured(semantic="FAIL"), NOISE)[0], "REJECTED")
        self.assertEqual(judge.decide("full", self.measured(garbled=1), NOISE)[0], "REJECTED")
        self.assertEqual(judge.decide("full", self.measured(suite_change=-0.02), NOISE)[0], "NOT_SIGNIFICANT")

    def test_the_teacher_forced_gate_is_recorded_and_never_gates(self):
        """Owner 2026-11-23: admission is semantic correctness. A FAILed, ABORTed (memory) or
        missing gate/control is ledger evidence, not a veto -- re-gating on either fails here."""
        for field in ("gate", "control"):
            for value in ("FAIL", "ABORTED", "NO_VERDICT"):
                verdict, reason = judge.decide("full", self.measured(**{field: value}), NOISE)
                self.assertEqual(verdict, "ADMITTED", f"{field}={value} must not gate")
                self.assertIn(f"{field}={value}", reason)
        verdict, reason = judge.decide(
            "full", self.measured(semantic="FAIL", gate="ABORTED", control="ABORTED"), NOISE)
        self.assertEqual(verdict, "REJECTED")
        self.assertIn("gate=ABORTED", reason)
        self.assertIn("control=ABORTED", reason)

    def test_a_ttft_regression_beyond_noise_rejects_a_suite_gain(self):
        regressed = self.measured(cell_changes={"e100k/o1024": {"ttft_s": 0.03, "tpot_ms": -0.1}})
        self.assertEqual(judge.decide("full", regressed, NOISE)[0], "REJECTED")

    def test_per_cell_decode_noise_does_not_reject(self):
        noisy = self.measured(cell_changes={"e1k/o8192": {"ttft_s": 0.0, "tpot_ms": 0.15}},
                              cells={"e1k/o8192": {"step_change": 0.27}})
        self.assertEqual(judge.decide("full", noisy, NOISE)[0], "ADMITTED")

    def test_step_time_is_generation_over_forwards_actually_run(self):
        record = {"out_tokens": 1024, "usage": {"generation_duration": 20.0},
                  "mtp": {"cycles": 600, "mtp_tokens": 900}}
        self.assertAlmostEqual(judge.step_ms(record), 20000 / (600 + 124))

    def test_unmeasured_outcomes_are_no_result(self):
        self.assertEqual(judge.decide("full", {"status": "memory_abort", "reason": "rss"}, NOISE),
                         ("NO_RESULT", "rss"))


class SubmitTests(unittest.TestCase):
    """The submit path records refused and failed trials; no model is ever started here."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "lane")
        _git(self.repo, "config", "user.email", "t@t")
        _git(self.repo, "config", "user.name", "t")
        (self.repo / "evaluator.py").write_text("print('trusted')\n")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", "lane")
        baseline = root / "baseline.json"
        baseline.write_text("{}")
        self.config = {"repository": str(self.repo), "lane_branch": "lane",
                       "evidence_root": str(root / "evidence"), "overlay_path": "overlay",
                       "quick_baseline": str(baseline), "full_baseline": str(baseline),
                       "lane_python": sys.executable, "key_env_file": str(root / "key.env"),
                       "memory_ceiling_gb": 40, "evaluator_paths": ["evaluator.py"]}

    def tearDown(self):
        subprocess.run(["git", "-C", str(self.repo), "worktree", "prune"], capture_output=True)
        self.tmp.cleanup()

    def commit(self, name, text):
        (self.repo / name).write_text(text)
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-qm", name)
        return _git(self.repo, "rev-parse", "HEAD")

    def test_candidate_that_edits_an_evaluator_is_refused_and_recorded(self):
        _git(self.repo, "checkout", "-qb", "task")
        candidate = self.commit("evaluator.py", "print('rigged')\n")
        record = judge.submit(self.config, candidate, "fast", "rigged", None)
        self.assertEqual(record["status"], "refused")
        self.assertIn("trusted evaluator", record["reason"])
        self.assertEqual(record["trial"], 1)

    def test_busy_device_is_refused_before_any_server_starts(self):
        _git(self.repo, "checkout", "-qb", "task")
        candidate = self.commit("candidate.txt", "x\n")
        with mock.patch.object(judge, "omlx_servers", return_value=[4242]), \
                mock.patch.object(judge, "acquired_locks") as locks, \
                mock.patch.object(judge, "Server") as server:
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "full", "busy", None)
        server.assert_not_called()
        self.assertEqual(record["status"], "refused")
        self.assertEqual(record["verdict"], "NO_RESULT")
        receipt = json.loads((Path(record["evidence"]) / "receipt.json").read_text())
        self.assertEqual(receipt["trial"], record["trial"])

    def test_candidate_not_on_the_lane_is_rejected_as_an_error_row(self):
        _git(self.repo, "checkout", "-q", "--orphan", "stray")
        candidate = self.commit("other.txt", "y\n")
        record = judge.submit(self.config, candidate, "fast", "stray", None)
        self.assertEqual(record["status"], "error")
        self.assertIn("no history with the lane", record["reason"])

    def test_candidate_forked_from_an_older_lane_commit_is_accepted_for_measurement(self):
        _git(self.repo, "checkout", "-qb", "task")
        candidate = self.commit("candidate.txt", "x\n")
        _git(self.repo, "checkout", "-q", "lane")
        self.commit("lane-moved.txt", "z\n")
        with mock.patch.object(judge, "omlx_servers", return_value=[7]), \
                mock.patch.object(judge, "acquired_locks") as locks:
            locks.return_value.__enter__.return_value = ()
            record = judge.submit(self.config, candidate, "fast", "older", None)
        self.assertEqual(record["status"], "refused")
        self.assertIn("device not clean", record["reason"])

    def test_reused_round_identifier_cannot_overwrite_evidence(self):
        _git(self.repo, "checkout", "-qb", "task")
        candidate = self.commit("candidate.txt", "x\n")
        with mock.patch.object(judge, "omlx_servers", return_value=[1]), \
                mock.patch.object(judge, "acquired_locks") as locks:
            locks.return_value.__enter__.return_value = ()
            judge.submit(self.config, candidate, "fast", "same", None)
            second = judge.submit(self.config, candidate, "fast", "same", None)
        self.assertEqual(second["status"], "error")
        self.assertEqual(second["trial"], 2)


class MemoryGuardTests(unittest.TestCase):
    """The ceiling is phys_footprint (includes Metal/KV), plus machine-wide free memory and swap."""

    def server(self, swap_start: float = 0.0):
        s = judge.Server.__new__(judge.Server)
        s.max_rss = 0.0
        s.guard = {}
        s.swap_start = swap_start
        s.server_pid = lambda: 4242
        return s

    def test_footprint_over_ceiling_aborts(self):
        with mock.patch.object(judge, "footprint_gb", return_value=85.0), \
                mock.patch.object(judge, "free_gb", return_value=20.0), \
                mock.patch.object(judge, "swap_used_gb", return_value=0.0):
            with self.assertRaises(MemoryError):
                self.server().check_memory(84.0)

    def test_reference_peak_below_ceiling_passes(self):
        s = self.server()
        with mock.patch.object(judge, "footprint_gb", return_value=76.0), \
                mock.patch.object(judge, "free_gb", return_value=5.0), \
                mock.patch.object(judge, "swap_used_gb", return_value=0.0):
            s.check_memory(84.0)
        self.assertEqual(s.max_rss, 76.0)

    def test_machine_swap_occupancy_over_the_absolute_ceiling_aborts(self):
        with mock.patch.object(judge, "footprint_gb", return_value=30.0), \
                mock.patch.object(judge, "free_gb", return_value=10.0), \
                mock.patch.object(judge, "swap_used_gb", return_value=5.0):
            with self.assertRaises(MemoryError):
                self.server(swap_start=5.0).check_memory(84.0)

    def test_low_free_alone_is_not_an_abort(self):
        # 2026-11-23 trial 1: free 0.51 GB, no paging, measured.
        with mock.patch.object(judge, "footprint_gb", return_value=73.7), \
                mock.patch.object(judge, "free_gb", return_value=0.51), \
                mock.patch.object(judge, "swap_used_gb", return_value=0.0):
            self.server().check_memory(84.0)

    def test_swap_occupancy_alone_is_not_an_abort(self):
        # 2026-11-23 trial 3: 1.68 GB already parked, +0.22 GB during the run.
        s = self.server(swap_start=1.68)
        with mock.patch.object(judge, "footprint_gb", return_value=43.7), \
                mock.patch.object(judge, "free_gb", return_value=1.58), \
                mock.patch.object(judge, "swap_used_gb", return_value=1.90):
            s.check_memory(84.0)
        self.assertEqual(s.max_swap_growth, 0.22)

    def test_swap_growth_during_a_low_free_trial_aborts(self):
        # 2026-11-23 trial 2: 0.00 -> 1.68 GB paged during the run, free 0.10 GB.
        with mock.patch.object(judge, "footprint_gb", return_value=70.9), \
                mock.patch.object(judge, "free_gb", return_value=0.10), \
                mock.patch.object(judge, "swap_used_gb", return_value=1.68):
            with self.assertRaises(MemoryError) as caught:
                self.server(swap_start=0.0).check_memory(84.0)
        self.assertIn("+1.68 GB since trial start", str(caught.exception))

    def test_guard_thresholds_come_from_the_memory_guard_config(self):
        s = self.server(swap_start=0.0)
        s.guard = {"max_swap_growth_gb": 4.0, "min_free_gb": 0.05}
        with mock.patch.object(judge, "footprint_gb", return_value=70.0), \
                mock.patch.object(judge, "free_gb", return_value=0.5), \
                mock.patch.object(judge, "swap_used_gb", return_value=1.68):
            s.check_memory(84.0)


if __name__ == "__main__":
    unittest.main()
