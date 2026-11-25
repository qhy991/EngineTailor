"""The judge queue accepts only id/commit/tier/arm, runs each request once, and writes receipts."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_judge_service as service  # noqa: E402

COMMIT = "a" * 40


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(service, "QUEUE", Path(self.tmp.name) / "q")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def drop(self, name, body):
        service.inbox().mkdir(parents=True, exist_ok=True)
        path = service.inbox() / f"{name}.json"
        path.write_text(json.dumps(body))
        return path

    def test_parse_rejects_numbers_and_unknown_fields(self):
        with self.assertRaises(ValueError):
            service.parse(self.drop("x-1", {"id": "x-1", "candidate": COMMIT, "tier": "fast",
                                            "suite_request_latency_s": 1.0}))
        with self.assertRaises(ValueError):
            service.parse(self.drop("x-2", {"id": "x-2", "candidate": "deadbeef", "tier": "fast"}))
        with self.assertRaises(ValueError):
            service.parse(self.drop("x-3", {"id": "other", "candidate": COMMIT, "tier": "fast"}))
        with self.assertRaises(ValueError):
            service.parse(self.drop("x-4", {"id": "x-4", "candidate": COMMIT, "tier": "huge"}))
        ok = service.parse(self.drop("x-5", {"id": "x-5", "candidate": COMMIT, "tier": "full", "arm": "F2"}))
        self.assertEqual(ok["arm"], "F2")

    def run_service_once(self, submit):
        until = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=2)
        with mock.patch.object(service.judge, "load_config", return_value={"evidence_root": self.tmp.name}), \
                mock.patch.object(service.judge, "submit", side_effect=submit):
            service.serve(Path("cfg"), until, poll_seconds=0.2)

    def test_each_request_runs_once_and_gets_a_receipt(self):
        calls = []

        def submit(config, candidate, tier, round_id, arm):
            calls.append(round_id)
            return {"trial": len(calls), "round": round_id, "tier": tier, "status": "measured",
                    "verdict": "SCREENED", "cells": {}}
        self.drop("w-1", {"id": "w-1", "candidate": COMMIT, "tier": "fast"})
        self.drop("w-2", {"id": "w-2", "candidate": COMMIT, "tier": "full", "arm": "F2"})
        self.run_service_once(submit)
        self.assertEqual(calls, ["w-1", "w-2"])
        r1 = json.loads((service.receipts() / "w-1.json").read_text())
        self.assertEqual((r1["status"], r1["trial_status"], r1["trial"], r1["verdict"]),
                         ("done", "measured", 1, "SCREENED"))
        self.run_service_once(submit)          # a second pass must not re-run anything
        self.assertEqual(calls, ["w-1", "w-2"])

    def test_bad_request_is_rejected_without_stopping_the_queue(self):
        calls = []
        self.drop("a-1", {"id": "a-1", "candidate": "nope", "tier": "fast"})
        self.drop("b-1", {"id": "b-1", "candidate": COMMIT, "tier": "fast"})
        self.run_service_once(lambda c, cand, tier, rid, arm: calls.append(rid) or
                              {"trial": 1, "status": "measured", "verdict": "SCREENED", "cells": {}})
        self.assertEqual(json.loads((service.receipts() / "a-1.json").read_text())["status"], "rejected")
        self.assertEqual(calls, ["b-1"])

    def test_native_engine_dispatches_to_the_native_judge(self):
        calls = []

        def native_submit(config, candidate, tier, round_id):
            calls.append((candidate, tier, round_id))
            return {"trial": 1, "status": "measured", "verdict": "SCREENED", "cells": {}}
        self.drop("n-1", {"id": "n-1", "candidate": COMMIT, "tier": "fast"})
        until = service.dt.datetime.now(service.dt.timezone.utc) + service.dt.timedelta(seconds=2)
        from orchestrate import inkling2_native_judge as native
        with mock.patch.object(service.judge, "load_config", return_value={"evidence_root": self.tmp.name}), \
                mock.patch.object(native, "submit", side_effect=native_submit), \
                mock.patch.object(service.judge, "submit") as omlx_submit:
            service.serve(Path("cfg"), until, poll_seconds=0.2, engine="native")
        omlx_submit.assert_not_called()
        self.assertEqual(calls, [(COMMIT, "fast", "n-1")])
        self.assertEqual(json.loads((service.QUEUE / "status.json").read_text())["engine"], "native")

    def test_client_refuses_without_a_running_service_and_on_duplicate_ids(self):
        self.assertEqual(service.request("c-1", COMMIT, "fast", None, False, 1), 2)
        service.QUEUE.mkdir(parents=True)
        (service.QUEUE / "status.json").write_text(json.dumps({"status": "running"}))
        service.inbox().mkdir(parents=True)
        self.assertEqual(service.request("c-1", COMMIT, "fast", None, False, 1), 0)
        self.assertEqual(service.request("c-1", COMMIT, "fast", None, False, 1), 3)


class CampaignDeadlineTests(unittest.TestCase):
    """The followed window is the latest stage's, wherever that stage keeps its budget."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.campaign = Path(self.tmp.name) / "c"
        self.campaign.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def budget(self, directory, deadline):
        path = self.campaign / directory / "budget.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"deadline_utc": deadline}))

    def state(self, *deadlines):
        (self.campaign / "campaign_state.json").write_text(json.dumps(
            {"continuations": [{"stage": f"s{i}", "deadline_utc": d} for i, d in enumerate(deadlines)]}))

    def test_none_without_any_record(self):
        self.assertIsNone(service.campaign_deadline(self.campaign))

    def test_a_later_stage_budget_outranks_the_first_continuation_budget(self):
        # The stage-3 shape: continuation/ holds stage 2, continuation-stage3/ holds stage 3.
        self.budget("continuation", "2026-11-25T09:34:14Z")
        self.budget("continuation-stage3", "2026-11-26T08:42:39Z")
        self.assertEqual(service.campaign_deadline(self.campaign),
                         service._utc("2026-11-26T08:42:39Z"))

    def test_the_state_row_alone_extends_past_a_stale_budget(self):
        self.budget("continuation", "2026-11-25T09:34:14Z")
        self.state("2026-11-25T09:34:14Z", "2026-11-26T08:42:39Z")
        self.assertEqual(service.campaign_deadline(self.campaign),
                         service._utc("2026-11-26T08:42:39Z"))

    def test_unreadable_records_are_skipped_not_fatal(self):
        (self.campaign / "continuation").mkdir()
        (self.campaign / "continuation" / "budget.json").write_text("{not json")
        (self.campaign / "campaign_state.json").write_text("{half")
        self.budget("continuation-stage3", "2026-11-26T08:42:39Z")
        self.assertEqual(service.campaign_deadline(self.campaign),
                         service._utc("2026-11-26T08:42:39Z"))

    def test_serve_follows_the_later_stage_when_the_until_is_stale(self):
        stale = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)
        live = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=1)
        self.budget("continuation", stale.isoformat())
        self.budget("continuation-stage3", live.isoformat())
        with mock.patch.object(service, "QUEUE", Path(self.tmp.name) / "q"), \
                mock.patch.object(service.judge, "load_config", return_value={"evidence_root": self.tmp.name}):
            service.serve(Path("cfg"), stale, poll_seconds=0.2, campaign=self.campaign)
            status = json.loads((service.QUEUE / "status.json").read_text())
        self.assertEqual(service._utc(status["until"]), live)
        self.assertTrue(status["until_source"].startswith("campaign:"))


if __name__ == "__main__":
    unittest.main()
