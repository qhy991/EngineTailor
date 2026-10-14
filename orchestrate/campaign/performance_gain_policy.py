"""Registered quartet source admission; two complete draws and full semantic review."""
from __future__ import annotations
import json
import math
from pathlib import Path

from orchestrate.gate_registry import capability
from . import commit_pin, verification_evidence, performance_gain_review as reviews


def selection(contract):
    args = contract["acceptance"]["argv"]
    found = [arg.split("=", 1)[1] for arg in args if arg.startswith("--selection=")]
    if len(found) != 1 or found[0] not in {"off", "on"}:
        raise ValueError("compiled task must pin one exact primary selection")
    return found[0]


def confirmation(repo, task):
    from enginetailor.models.minicpm import performance_contract as pins
    from enginetailor.models.minicpm import bench_performance_pair as bench, gate_performance_gain as gate
    from enginetailor.models.minicpm.contract import sha256_file
    pins.require_frozen()
    material, error = commit_pin.validate_task_material(task)
    if not material:
        raise ValueError("performance task material: " + error)
    candidate, verification = task["candidate_commit"], task["verify"]
    if verification.get("green") is not True or verification.get("candidate_commit") != candidate:
        raise ValueError("performance requires exact independent green candidate")
    evidence = verification["evidence"]
    verification_evidence.validate_record(repo, evidence, task, candidate)
    receipt_path = repo / evidence["path"]
    receipt = json.loads(receipt_path.read_bytes())
    contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
    module = contract["acceptance"]["gate_module"]
    if (receipt["selected_gate"] != module or capability(module).source_gain_protocol != pins.PROTOCOL_ID):
        raise ValueError("performance receipt lacks exact registered source authority")
    mode = selection(contract)
    from . import performance_calibration as calibration
    calibration_proof = calibration.confirm(repo, task, contract, mode)
    entries = [json.loads(line[len("MEASUREMENT_JSON "):]) for line in (receipt_path.parent/"stdout.log").read_text().splitlines()
               if line.startswith("MEASUREMENT_JSON ")]
    scoped = [r for r in entries if r.get("trusted_gate_sha256") == sha256_file(gate.__file__)]
    faithful, controls = [r for r in scoped if r.get("corrupt") is False], [r for r in scoped if r.get("corrupt") is True]
    if len(faithful) != 1 or len(controls) != 1:
        raise ValueError("performance needs exactly one fresh faithful draw and corrupt control")
    actual, control = faithful[0], controls[0]
    for record in (actual, control):
        expected = {"source_commit": candidate, "base_commit": task["base_commit"], "selection": mode,
                    "dspark_default_on": False, "default_on_admission": False,
                    "source_default_active": mode == "off"}
        if any(record.get(k) != value for k, value in expected.items()):
            raise ValueError("performance raw source pair/selection binding mismatch")
    if (actual.get("passed") is not True or control.get("control_passed") is not True
            or control.get("source_pair") is not None or actual["quality"].get("passed") is not True
            or control["quality"].get("control_passed") is not True):
        raise ValueError("performance numerical/corrupt control is incomplete or red")
    independent = actual["source_pair"]
    _, worker, review_path, raw_path, slug = reviews.worker_review(task, contract, mode)
    cases = json.loads(pins.REFERENCE_PATH.read_bytes())["cases"]
    originals = {r["id"]: r for r in json.loads((pins.ORIGINAL_PATH/"original.json").read_bytes())["answers"]}
    if len(originals) != 16 or set(originals) != {r["id"] for r in cases}:
        raise ValueError("performance original answer coverage differs")
    computed = {}
    bindings = {role: independent[role+"_runtime_bindings"] for role in ("base", "candidate")}
    for label, draw in (("worker", worker), ("independent", independent)):
        expected = {"base_commit": task["base_commit"], "candidate_commit": candidate, "selection": mode,
                    "mode": "gain", "protocol_id": pins.PROTOCOL_ID, "reference_sha256": pins.REFERENCE_SHA256,
                    "original_sha256": pins.ORIGINAL_SHA256, "original_worker_sha256": pins.ORIGINAL_WORKER_SHA256,
                    "benchmark_sha256": sha256_file(bench.__file__), "dspark_default_on": False,
                    "producer_bindings": bench.producers(),
                    "tpot_scope": bench.TPOT_SCOPE,
                    "default_on_admission": False, "source_default_active": mode == "off"}
        if any(draw.get(k) != value for k, value in expected.items()):
            raise ValueError(label+" performance producer/corpus/source/protocol mismatch")
        if draw["environment_sha256"] != independent["environment_sha256"] or draw["environment"] != independent["environment"]:
            raise ValueError("both source draws must use identical pinned environment")
        if any(draw[key] != calibration_proof[key] for key in ("identity", "environment", "environment_sha256",
                                                              "base_runtime_bindings", "producer_bindings", "tpot_scope")):
            raise ValueError(label+" source draw differs from prior A/A environment/input/base/producer binding")
        if any(draw[role+"_runtime_bindings"] != bindings[role] for role in bindings):
            raise ValueError("both source draws must use SAME immutable runtime bytes")
        result = bench.decide(draw["arms"], task["base_commit"], candidate, cases, mode,
                              expected_identity=calibration_proof["identity"], expected_bindings=bindings,
                              expected_environment=calibration_proof["environment"])
        if result["incremental_gain_passed"] is not True:
            raise ValueError(label+" complete forty-arm draw misses prospective stability/guard rule")
        for key in ("statistical", "timing_guards", "identity", "environment", "environment_sha256", "incremental_gain_passed"):
            if draw[key] != result[key]:
                raise ValueError(label+" performance summary differs from complete raw arms")
        computed[label] = result
    computed["reviews"] = reviews.complete_reviews(repo, task, evidence["sha256"], worker, independent,
                                                   review_path, raw_path, slug, originals)
    computed["reviews"]["performance_calibration"] = calibration_proof
    return computed


def decide(summary, verify_green, repo, task, min_e2e_gain):
    if not summary.get("present") or summary.get("task_done") is not True:
        return {"action": "wait", "reason": "performance source gain awaits complete RESULT/TASK-DONE"}
    if summary.get("verdict") not in {"ENABLE", "WIN"} or summary.get("gate") != "PASS" or not verify_green:
        return {"action": "archive", "reason": "performance source gain needs worker and independent PASS"}
    try:
        contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
        mode = selection(contract)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"action": "archive", "reason": "performance task selection refused: "+str(exc)}
    if (summary.get("default_on") is not (mode == "off") or summary.get("strategic_merge") is not False
            or summary.get("win_bar_met") is not True or summary.get("has_regression") is not False
            or summary.get("metric_level") not in {"L2", "L3"}):
        return {"action": "archive", "reason": "performance source gain requires explicit OFF activation/manualON selection, stable gain and guardrails; no strategic fallback"}
    metric = summary.get("metric_delta") or {}
    before, after = metric.get("before"), metric.get("after")
    if (metric.get("direction") != "lower" or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (before, after))
            or after >= before):
        return {"action": "archive", "reason": "performance source gain lacks positive complete-answer latency gain"}
    if summary["verdict"] == "WIN" and (before-after)/before < min_e2e_gain:
        return {"action": "archive", "reason": "major WIN bar missed; any independently stable positive ENABLE is eligible"}
    try:
        computed = confirmation(repo, task)
    except reviews.ReviewRequired as exc:
        return {"action": "escalate", "reason": "performance full-output review required; retain existing dual draws: "+str(exc)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"action": "archive", "reason": "performance source evidence refused: "+str(exc)}
    return {"action": "merge", "reason": "both immutable forty-arm source draws pass prospective stability and full review; defaultOFF retained",
            "source_gain_evidence": computed["reviews"]}
