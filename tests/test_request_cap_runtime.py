"""CPU-only request accounting and unchanged-comparator controls."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROPOSAL = Path(__file__).resolve().parents[1]


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FAMILY = PROPOSAL / "enginetailor/models/clef_flash"
budget = load("enginetailor.models.clef_flash.request_budget", FAMILY / "request_budget.py")
gate = load("enginetailor.models.clef_flash.explore_gate", FAMILY / "explore_gate.py")
from enginetailor.models.clef_flash.review import expected_answer


def fixture():
    cases, labels, outputs = [], {}, []
    probability = math.exp(2) / (math.exp(2) + 1)
    for index, cid in enumerate(budget.CASE_IDS):
        question = {"type": "choice", "criteria": {"a": "first", "b": "second"}}
        record = {"state": {"index": index}, "questions": {"decision": question}}
        encoded = {"input_ids": [1, 2, 3], "media": None,
                   "questions": [{"question_id": "decision", "question_type": 1,
                                  "option_ids": ["a", "b"], "question_span": [0, 1],
                                  "option_spans": [[1, 2], [2, 3]]}]}
        probabilities = {"a": probability, "b": 1 - probability}
        cases.append({"id": cid, "record": record, "suite": "mock"})
        labels[cid] = {"gold": {"decision": "a"}, "language": "zh" if cid.endswith("zh") else "en", "category": "mock"}
        outputs.append({"id": cid, "status": "ok", "encoded": encoded, "logits": [[2.0, 0.0]],
                        "probabilities": {"decision": probabilities},
                        "systemone": {"model": "mock", "answers": {"decision": expected_answer(question, probabilities)},
                                      "usage": {"input_tokens": 3, "output_tokens": 0}}})
    scope = {"round_id": "mock-round", "contract_sha256": "1" * 64,
             "baseline_commit": "a" * 40, "candidate_commit": "b" * 40,
             "amendment_path": "campaigns/mock/amendment.md", "amendment_sha256": "2" * 64,
             "original_manifest_sha256": "3" * 64, "environment_sha256": "4" * 64,
             "protocol_sha256": "5" * 64, "limits": dict(budget.LIMITS),
             "cases": [{"id": c["id"], "request_sha256": "6" * 64,
                        "record_sha256": budget.digest(c["record"]),
                        "encoded_sha256": budget.digest(o["encoded"])} for c, o in zip(cases, outputs)]}
    scope["schedule"] = budget.schedule(scope)
    return scope, cases, labels, outputs


class RequestCapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = Path(self.temp.name).resolve() / "round.jsonl"
        self.scope, self.cases, self.labels, self.outputs = fixture()
        self.env = patch.dict(os.environ, {"ENGINETAILOR_REQUEST_BUDGET": str(self.ledger), "ENGINETAILOR_REQUEST_ROLE": "worker"})
        self.env.start()
        self.addCleanup(self.env.stop)
        budget.initialize(self.ledger, self.scope)
        self.calls = 0

    def predict(self, model, record):
        budget.require_authorized_call(record)
        self.calls += 1
        return copy.deepcopy(self.outputs[record["state"]["index"]])

    def run_arm(self, role, arm, predict=None):
        os.environ["ENGINETAILOR_REQUEST_ROLE"] = role
        return gate.execute_requests(None, predict or self.predict, lambda: None,
            lambda: {"active": 10, "cache": 0, "peak": 10},
            checkout_commit=self.scope["baseline_commit" if arm == "A" else "candidate_commit"],
            ledger=self.ledger, scope=self.scope, role=role, arm=arm, cases=self.cases)

    def next_claim(self):
        events = budget.verify(self.ledger, self.scope)
        request = self.scope["schedule"][len(events)]
        return budget.claim(self.ledger, self.scope, role=request["role"], arm=request["arm"],
            purpose=request["purpose"], case_id=request["case_id"], source_commit=request["source_commit"])

    def test_worker_and_verifier_share_twenty_requests(self):
        self.assertEqual(len(self.run_arm("worker", "A")), 7)
        self.assertEqual(len(self.run_arm("worker", "B")), 9)
        self.assertEqual(self.calls, 16)
        self.assertEqual(len(self.run_arm("verifier", "B")), 2)
        self.assertEqual(len(self.run_arm("verifier", "A")), 2)
        self.assertEqual(self.calls, 20)
        with self.assertRaises(budget.RequestBudgetError):
            budget.claim(self.ledger, self.scope, role="verifier", arm="A", purpose="timed",
                         case_id=budget.ANCHOR_ID, source_commit=self.scope["baseline_commit"])
        self.assertEqual(self.calls, 20)

    def test_no_replay_or_batch_reset(self):
        self.run_arm("worker", "A")
        self.assertEqual(len(budget.initialize(self.ledger, self.scope)), 7)
        with self.assertRaises(budget.RequestBudgetError):
            self.run_arm("worker", "A")
        self.assertEqual(self.calls, 7)

    def test_failed_inference_is_spent(self):
        def failed(model, record):
            budget.require_authorized_call(record)
            self.calls += 1
            raise RuntimeError("mock inference error")
        rows = self.run_arm("worker", "A", failed)
        self.assertEqual(rows[0]["status"], "error")
        self.assertEqual(len(budget.verify(self.ledger, self.scope)), 1)
        self.assertEqual(self.calls, 1)

    def test_direct_or_twice_used_request_is_rejected(self):
        record = next(c["record"] for c in self.cases if c["id"] == budget.ANCHOR_ID)
        with self.assertRaises(budget.RequestBudgetError):
            self.predict(None, record)
        event = self.next_claim()
        with budget.authorized_call(event):
            self.predict(None, record)
            with self.assertRaises(budget.RequestBudgetError):
                self.predict(None, record)
        with self.assertRaises(budget.RequestBudgetError):
            with budget.authorized_call(event):
                self.predict(None, record)
        self.assertEqual(self.calls, 1)

    def test_changed_input_cannot_redeem_claim(self):
        event = self.next_claim()
        with self.assertRaises(budget.RequestBudgetError):
            with budget.authorized_call(event):
                self.predict(None, self.cases[0]["record"])
        self.assertEqual(self.calls, 0)

    def test_tamper_and_truncation_fail_closed(self):
        self.next_claim()
        before = self.ledger.read_bytes()
        self.ledger.write_bytes(before.replace(b'"purpose":"warmup"', b'"purpose":"timed"', 1))
        with self.assertRaises(budget.RequestBudgetError):
            budget.verify(self.ledger, self.scope)
        self.ledger.write_bytes(before.splitlines(keepends=True)[0])
        with self.assertRaises(budget.RequestBudgetError):
            budget.verify(self.ledger, self.scope)

    def test_deleted_ledger_cannot_reset(self):
        self.next_claim()
        self.ledger.unlink()
        with self.assertRaises(budget.RequestBudgetError):
            budget.initialize(self.ledger, self.scope)

    def test_changed_scope_or_verifier_early_rejected(self):
        changed = copy.deepcopy(self.scope)
        changed["candidate_commit"] = "c" * 40
        changed["schedule"] = budget.schedule(changed)
        with self.assertRaises(budget.RequestBudgetError):
            budget.initialize(self.ledger, changed)
        with self.assertRaises(budget.RequestBudgetError):
            budget.claim(self.ledger, self.scope, role="verifier", arm="B", purpose="warmup",
                         case_id=budget.ANCHOR_ID, source_commit=self.scope["candidate_commit"])

    def test_saved_controls_have_no_model_calls(self):
        result = gate.corruption_controls(self.cases, self.labels, self.outputs, self.outputs)
        self.assertEqual([x["mutation"] for x in result], ["swap", "nan", "missing_id"])
        self.assertEqual(self.calls, 0)
        self.assertEqual(budget.verify(self.ledger, self.scope), [])

    def test_six_case_metric_not_full_or_repeated_block_metric(self):
        arms = {side: {"rows": [{"id": cid, "purpose": "timed", "request_ms": t} for cid in budget.CASE_IDS[:6]]}
                for side, t in (("A", 100.0), ("B", 90.0))}
        report = gate.performance(arms, "worker", .04, True)
        self.assertEqual(report["metric"], "screen6_geomean_request_ms")
        self.assertEqual(len(report["case_gains"]), 6)
        # The registered acceptance rule is "no individual regression>3%"
        # (campaigns/clef-flash9b-m1pro-mlx-10h-20261010/OBJECTIVE.md:36;
        # explore_gate.performance admits max(-gain) <= .03), so a 1% single-case
        # regression must NOT raise.  The probe uses 5% so it is unambiguously
        # past the bar: exactly 3% is admitted, and 103 would sit on the
        # boundary and only fail through float representation.
        arms["B"]["rows"][0]["request_ms"] = 105
        with self.assertRaises(ValueError):
            gate.performance(arms, "worker", .04, True)

    def verifier_observations(self, growth=0):
        original = next(r for r in self.outputs if r["id"] == budget.ANCHOR_ID)
        return {side: {"rows": [dict(copy.deepcopy(original), purpose=purpose, request_ms=1.0,
                                      active=100 + (growth if purpose == "timed" else 0),
                                      cache=0, peak=100 + max(growth, 0))
                                for purpose in ("warmup", "timed")]}
                for side in ("A", "B")}

    def test_verifier_memory_boundary_passes_without_new_requests(self):
        for growth in (0, 2 * 1024**2):
            gate.compare_observations(self.cases, self.labels, self.outputs,
                                      self.verifier_observations(growth), "verifier")
        self.assertEqual(self.calls, 0)
        self.assertEqual(budget.verify(self.ledger, self.scope), [])

    def test_verifier_memory_growth_rejected_in_either_arm(self):
        for side in ("A", "B"):
            arms = self.verifier_observations()
            arms[side]["rows"][1]["active"] += 2 * 1024**2 + 1
            with self.subTest(side=side), self.assertRaisesRegex(ValueError, "exceeds 2 MiB"):
                gate.compare_observations(self.cases, self.labels, self.outputs, arms, "verifier")

    def test_memory_fields_reject_negative_noninteger_and_nonfinite(self):
        for key in ("active", "cache", "peak"):
            for value in (-1, True, 0.0, float("nan"), float("inf")):
                arms = self.verifier_observations()
                arms["B"]["rows"][0][key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "nonnegative integers"):
                    gate.compare_observations(self.cases, self.labels, self.outputs, arms, "verifier")


if __name__ == "__main__":
    unittest.main()
