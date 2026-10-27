"""Execution rebinding must not change frozen scientific evidence."""
import hashlib
import json
from datetime import datetime, timezone
from unittest import mock
import pytest
from enginetailor.models.clef_flash import protocol_contract as protocol, explore_gate, request_budget


def test_frozen_evidence_and_caps_unchanged():
    assert hashlib.sha256(json.dumps(protocol.BINDINGS, sort_keys=True).encode()).hexdigest() == "d780ff9eba1f7e1f8917fcbf0041673466cfba3f972553cfd8852efdd559695d"
    assert protocol.CAMPAIGN_PATH.endswith("12h-20261010")
    assert request_budget.LIMITS == {"total": 20, "worker": 16, "verifier": 4}


def test_extended_deadline():
    with mock.patch.object(protocol, "datetime") as clock:
        clock.now.return_value = datetime(2026, 10, 11, 2, tzinfo=timezone.utc)
        assert protocol.remaining_seconds(600) == 600
        clock.now.return_value = protocol.DEADLINE
        with pytest.raises(ValueError, match="deadline"):
            protocol.remaining_seconds(600)
    assert protocol.DEADLINE.isoformat() == "2026-10-11T09:24:14+00:00"


def test_current_ledger_mirror_accepted_old_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(explore_gate, "ROOT", tmp_path / "checkout")
    for campaign, valid in ((protocol.EXECUTION_CAMPAIGN_PATH, True), (protocol.CAMPAIGN_PATH, False)):
        ledger = tmp_path / campaign / "request-budgets" / "test-round.jsonl"
        ledger.parent.mkdir(parents=True)
        monkeypatch.setenv("ENGINETAILOR_REQUEST_BUDGET", str(ledger))
        if valid:
            explore_gate.mirror_evidence()
        else:
            with pytest.raises(ValueError, match="noncanonical"):
                explore_gate.mirror_evidence()


def test_explore_context_checks_real_execution_directory_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "DATA_ROOT", tmp_path)
    amendment = tmp_path / "cap.md"
    amendment.write_text("fixed request cap")
    performance = tmp_path / protocol.CAMPAIGN_PATH / "amendments/PERFORMANCE-SHARE-v3.md"
    performance.parent.mkdir(parents=True)
    performance.write_text("fixed performance policy")
    from enginetailor.models.clef_flash.contract import sha256
    monkeypatch.setattr(explore_gate, "PERFORMANCE_AMENDMENT_SHA256", sha256(performance))
    contract = {"request_protocol": {
        "validation_protocol_version": 2, "validation_scope": "exploration",
        "model_request_limit": 20, "worker_request_limit": 16, "verifier_request_limit": 4,
        "protocol_amendment_path": "cap.md", "protocol_amendment_sha256": sha256(amendment),
        "performance_amendment_path": str(performance.relative_to(tmp_path)),
        "performance_amendment_sha256": sha256(performance), "round_id": "fresh-round"}}
    monkeypatch.setenv("ENGINETAILOR_REQUEST_ROUND", "fresh-round")
    monkeypatch.setenv("ENGINETAILOR_REQUEST_ROLE", "worker")
    with mock.patch("orchestrate.task_contract.verify_compiled_contract", return_value=contract), \
            mock.patch.object(protocol, "validate_environment", side_effect=RuntimeError("reached environment check")):
        for campaign, message in ((protocol.EXECUTION_CAMPAIGN_PATH, "reached environment check"),
                                  (protocol.CAMPAIGN_PATH, "canonical campaign")):
            monkeypatch.setenv("ENGINETAILOR_REQUEST_BUDGET", str(tmp_path / campaign / "request-budgets/fresh-round.jsonl"))
            with pytest.raises((RuntimeError, ValueError), match=message):
                explore_gate.context()
