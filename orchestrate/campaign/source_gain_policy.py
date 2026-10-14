"""Controller-only interpretation for a registered manual-path gain authority.

No worker metadata can opt in. Exact immutable contract registration and fresh
source/tool/input/raw-output-bound independent execution supply the authority.
Historical support/default-ON decisions remain in merge.decide unchanged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from orchestrate.gate_registry import capability
from . import commit_pin, verification_evidence


def selected(task):
    try:
        contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
        registered = capability(contract["acceptance"]["gate_module"])
        return registered.incremental_source_gain or registered.source_gain_protocol is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def confirmation(repo, task):
    """Recompute both preserved draws, then validate their full answer reviews."""
    from . import source_gain_review as review_binding
    material, error = commit_pin.validate_task_material(task)
    if not material:
        raise ValueError("source-gain task material: " + error)
    verification = task["verify"]
    candidate = task["candidate_commit"]
    if verification.get("green") is not True or verification.get("candidate_commit") != candidate:
        raise ValueError("source gain lacks exact independent green candidate")
    evidence = verification["evidence"]
    verification_evidence.validate_record(repo, evidence, task, candidate)
    receipt_path = repo / evidence["path"]
    receipt = json.loads(receipt_path.read_bytes())
    module = receipt["selected_gate"]
    if not capability(module).incremental_source_gain:
        raise ValueError("receipt does not select incremental source-gain authority")
    contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
    if contract["acceptance"]["gate_module"] != module:
        raise ValueError("source-gain receipt/task authority differs")
    # Registration supplies interpretation only. Neither reported booleans nor
    # point metrics replace either complete, prospectively fixed five-pair draw.
    from enginetailor.models.minicpm import bench_dspark_pair, gate_dspark_gain
    from enginetailor.models.minicpm.contract import sha256_file
    from enginetailor.models.minicpm.dspark_contract import REFERENCE_PATH, REFERENCE_SHA256, ORIGINAL_SHA256
    gate_hash = sha256_file(gate_dspark_gain.__file__)
    rows = [json.loads(line[len("MEASUREMENT_JSON "):])
            for line in (receipt_path.parent / "stdout.log").read_text().splitlines()
            if line.startswith("MEASUREMENT_JSON ")]
    scoped = [r for r in rows if r.get("trusted_gate_sha256") == gate_hash]
    faithful = [r for r in scoped if r.get("corrupt") is False]
    controls = [r for r in scoped if r.get("corrupt") is True]
    if len(faithful) != 1 or len(controls) != 1:
        raise ValueError("source gain requires exactly one independent faithful/control result")
    actual, control = faithful[0], controls[0]
    for record in (actual, control):
        if record.get("source_commit") != candidate or record.get("base_commit") != task["base_commit"]:
            raise ValueError("source gain raw commit pairing mismatch")
        if record.get("default_on") is not False or record.get("default_on_admission") is not False:
            raise ValueError("incremental source gain cannot select default ON")
    if actual.get("passed") is not True or control.get("control_passed") is not True or control.get("source_pair") is not None:
        raise ValueError("source gain numerical/control authority is red or incomplete")
    if actual["quality"].get("passed") is not True or control["quality"].get("control_passed") is not True:
        raise ValueError("source gain final numerical components are not green")
    paired = actual["source_pair"]
    worker_review, primary, review_path, raw_path, slug = review_binding.worker_review(task, contract)
    if sha256_file(REFERENCE_PATH) != REFERENCE_SHA256:
        raise ValueError("source gain frozen oracle bytes changed")
    original_path = REFERENCE_PATH.parent.parent / "original-output/original.json"
    if sha256_file(original_path) != ORIGINAL_SHA256:
        raise ValueError("source gain frozen originals changed")
    cases = json.loads(REFERENCE_PATH.read_bytes())["cases"]
    originals = {r["id"]: r for r in json.loads(original_path.read_bytes())["answers"]}
    if set(originals) != {r["id"] for r in cases} or len(originals) != 16:
        raise ValueError("source gain original answer coverage differs")
    computed = {}
    for label, draw in (("worker", primary), ("independent", paired)):
        if (draw.get("base_commit") != task["base_commit"] or draw.get("candidate_commit") != candidate
                or draw.get("reference_sha256") != REFERENCE_SHA256
                or draw.get("original_sha256") != ORIGINAL_SHA256
                or draw.get("benchmark_sha256") != sha256_file(bench_dspark_pair.__file__)
                or draw.get("default_on") is not False or draw.get("default_on_admission") is not False):
            raise ValueError(label + " source gain benchmark/corpus/source binding mismatch")
        bindings = {role: paired[role + "_runtime_bindings"] for role in ("base", "candidate")}
        for role in bindings:
            if draw[role + "_runtime_bindings"] != bindings[role]:
                raise ValueError(label + " source gain runtime binding differs from independent execution")
        result = bench_dspark_pair.decide(draw["arms"], task["base_commit"], candidate, cases,
            expected_identity=paired["identity"], expected_bindings=bindings)
        if result["incremental_gain_passed"] is not True:
            raise ValueError(label + " fixed five source pairs miss stable positive gain")
        for key in ("pairs", "median_gain", "all_pairs_positive", "case_ratios", "case_guard_passed",
                    "summary", "incremental_gain_passed", "identity"):
            if draw[key] != result[key]:
                raise ValueError(label + " source gain summary differs from complete rows")
        computed[label] = result
    computed["reviews"] = review_binding.complete_reviews(repo, task, evidence["sha256"],
        primary, paired, review_path, raw_path, slug, originals, cases)
    return computed


def decide(summary, verify_green, repo, task, min_e2e_gain):
    """Interpret a manual-path ENABLE/WIN without a support-only fallback."""
    contract = json.loads(Path(task["task_material"]["contract_snapshot"]).read_bytes())
    if capability(contract["acceptance"]["gate_module"]).source_gain_protocol is not None:
        from . import performance_gain_policy
        return performance_gain_policy.decide(summary, verify_green, repo, task, min_e2e_gain)
    from . import source_gain_review as review_binding
    if not summary.get("present") or summary.get("task_done") is not True:
        return {"action": "wait", "reason": "incremental source gain awaits complete RESULT/TASK-DONE"}
    if summary.get("verdict") not in {"ENABLE", "WIN"} or summary.get("gate") != "PASS" or not verify_green:
        return {"action": "archive", "reason": "incremental source gain requires worker and independent gate PASS"}
    if (summary.get("default_on") is not False or summary.get("strategic_merge") is not False
            or summary.get("win_bar_met") is not True or summary.get("has_regression") is not False
            or summary.get("metric_level") not in {"L2", "L3"}):
        return {"action": "archive", "reason": "incremental source gain needs explicit defaultOFF/non-strategic stable performance and guardrails"}
    metric = summary.get("metric_delta") or {}
    before, after = metric.get("before"), metric.get("after")
    if (metric.get("direction") != "lower" or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (before, after))
            or after >= before):
        return {"action": "archive", "reason": "incremental source gain lacks finite strictly positive measured latency improvement"}
    gain = (before - after) / before
    if summary["verdict"] == "WIN" and gain < min_e2e_gain:
        return {"action": "archive", "reason": "major WIN bar missed; positive source gains may report ENABLE"}
    try:
        computed = confirmation(repo, task)
    except review_binding.ReviewRequired as exc:
        return {"action": "escalate", "reason": "incremental source gain review required; retain both draws: " + str(exc)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"action": "archive", "reason": "incremental source gain evidence refused: " + str(exc)}
    return {"action": "merge", "reason": "incremental manualON source gain stable in both fixed five-pair draws; defaultOFF preserved; median fresh pair gain=" + format(computed["independent"]["median_gain"], ".6%"),
            "source_gain_evidence": computed["reviews"]}
