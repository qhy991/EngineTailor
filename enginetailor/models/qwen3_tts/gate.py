"""Fail-closed TTS numerical authority, pending independent owner admission.

Calibration reports contain observations, never a PASS. An independently
reviewed criteria file must bind that report before faithful/control runs.
Full free-running audio-pair review is required in addition to teacher replay.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path

from .contract import (SCHEMA, add_runtime_args, read_json, read_suite, sha256,
                       source_binding, verify_artifacts, verify_collection,
                       verify_runtime_provenance, write_json, read_authority, validate_authority)
from .loader import load
from .reference import infer


def metrics(reference, candidate):
    import numpy as np
    import torch
    result = {}
    for label in ("talker_logits", "predictor_logits"):
        left, right = reference[label], candidate[label]
        if not left or len(left) != len(right) or any(a.shape != b.shape for a, b in zip(left, right)):
            raise ValueError(f"missing or shape-drifted {label}")
        if any(not torch.isfinite(tensor).all() for tensor in left + right):
            raise ValueError(f"non-finite {label}")
        matches = sum(int((a.argmax(-1) == b.argmax(-1)).sum()) for a, b in zip(left, right))
        count = sum(a.shape[0] for a in left)
        result[label.replace("_logits", "_top1")] = matches / count
        result[label.replace("_logits", "_steps")] = count
    a, b = reference["waveform"], candidate["waveform"]
    if a.shape != b.shape or reference["sample_rate"] != candidate["sample_rate"] or not np.isfinite(b).all():
        raise ValueError("identical-input decoder shape/rate/finiteness failure")
    delta = a.astype(np.float64) - b.astype(np.float64)
    result["waveform_rmse"] = float(np.sqrt(np.mean(delta ** 2)))
    result["waveform_max_abs"] = float(np.abs(delta).max())
    result["candidate_waveform_rms"] = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
    return result


def meets(values, thresholds):
    return (values["talker_top1"] >= thresholds["min_talker_top1"]
            and values["predictor_top1"] >= thresholds["min_predictor_top1"]
            and values["waveform_rmse"] <= thresholds["max_waveform_rmse"]
            and values["waveform_max_abs"] <= thresholds["max_waveform_max_abs"]
            and values["candidate_waveform_rms"] > 0)


def validate_review(review, baseline, candidate, baseline_dir, candidate_dir):
    if review.get("schema") != SCHEMA or not str(review.get("reviewer", "")).strip():
        raise ValueError("an identified independent audio reviewer is required")
    if review.get("baseline_manifest_sha256") != sha256(Path(baseline_dir) / "manifest.json") or review.get("candidate_manifest_sha256") != sha256(Path(candidate_dir) / "manifest.json"):
        raise ValueError("audio review is not bound to the complete output pair")
    if review.get("candidate_commit") != candidate["provenance"]["source"]["commit"]:
        raise ValueError("audio review candidate commit mismatch")
    required = {case["id"] for case in baseline["cases"]}
    pairs = review.get("cases", [])
    if len(pairs) != len(required) or {pair["id"] for pair in pairs} != required:
        raise ValueError("audio review must cover every complete pair")
    for pair in pairs:
        if pair.get("verdict") != "pass" or pair.get("observed_full_pair") is not True or not pair.get("reasoning", "").strip() or not pair.get("observation_evidence", "").strip():
            raise ValueError(f"{pair['id']}: full observed audio pair review is unresolved")
        checks = pair.get("checks", {})
        for key in ("speech_content", "language", "speaker", "instruction", "missing_speech", "truncation", "artifacts"):
            if checks.get(key) != "pass":
                raise ValueError(f"{pair['id']}: unresolved audio check {key}")


def read_frozen(args):
    if not args.baseline_manifest_sha256 or sha256(Path(args.baseline) / "manifest.json") != args.baseline_manifest_sha256:
        raise ValueError("the original corpus manifest requires its independent immutable digest pin")
    baseline = verify_artifacts(args.baseline)
    suite = read_suite(args.suite)
    if baseline["status"] != "frozen" or baseline["path"] != "reference" or baseline["suite_sha256"] != sha256(args.suite) or len(baseline["cases"]) != 8:
        raise ValueError("a complete frozen original corpus is required")
    if [case["input"] for case in baseline["cases"]] != suite["cases"]:
        raise ValueError("frozen input identity mismatch")
    for case in baseline["cases"]:
        if not case["ended_on_eos"] or case["clipped_samples"] or case["rms"] <= 0:
            raise ValueError("frozen audio is incomplete, clipped or silent")
    return baseline, suite


def replay_suite(args, baseline, suite, path, output):
    import numpy as np
    import torch
    from . import candidate
    from .reference import decode
    tts, provenance = load(args)
    if provenance["source"]["dirty"]:
        raise ValueError("gate requires an exact committed source tree")
    for key in ("checkpoint_manifest_sha256", "upstream_manifest_sha256", "environment_manifest_sha256", "versions", "device", "precision", "attention"):
        if provenance[key] != baseline["provenance"][key]:
            raise ValueError(f"frozen provenance mismatch: {key}")
    records = {}
    for case in suite["cases"]:
        trajectory = torch.load(Path(args.baseline) / case["id"] / "trajectory.pt", map_location="cpu", weights_only=True)
        _, _, captured = infer(tts, case, suite["generation"], path=path,
                               trajectory=trajectory, capture_logits=True)
        original = next(row for row in baseline["cases"] if row["id"] == case["id"])
        if captured["effective_talker_arguments"] != original["effective_talker_arguments"] or any(kwargs != original["effective_predictor_arguments"][0] for kwargs in captured["effective_predictor_arguments"]):
            raise ValueError("teacher replay concealed a change to effective sampling/stopping settings")
        # Replay must actually consume the same complete trajectory.
        if not torch.equal(captured["talker_sequence"], trajectory["talker_sequence"]) or len(captured["predictor_sequences"]) != len(trajectory["predictor_sequences"]) or any(not torch.equal(a, b) for a, b in zip(captured["predictor_sequences"], trajectory["predictor_sequences"])):
            raise ValueError("Talker/code-predictor teacher forcing failed")
        inputs = [{"audio_codes": item["audio_codes"].to("mps")} for item in trajectory["codec_inputs"]]
        with torch.inference_mode():
            wavs, rate = (decode if path == "reference" else candidate.decode)(tts, inputs)
        captured["waveform"] = np.asarray(wavs[0], dtype=np.float32)
        captured["sample_rate"] = int(rate)
        records[case["id"]] = captured
        torch.save({key: captured[key] for key in ("talker_logits", "predictor_logits")}, output / f"{path}-{case['id']}.pt")
        np.save(output / f"{path}-{case['id']}.npy", captured["waveform"], allow_pickle=False)
        print(f"REPLAY {path} {case['id']} talker={len(captured['talker_logits'])} predictor={len(captured['predictor_logits'])}", flush=True)
    del tts
    gc.collect()
    torch.mps.empty_cache()
    return records, provenance


def calibration(args):
    baseline, suite = read_frozen(args)
    verify_collection(args.baseline)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    left, provenance = replay_suite(args, baseline, suite, "reference", output)
    # Separate load and replay: same-source A/A, not a candidate acceptance run.
    second = output / "second"
    second.mkdir()
    right, _ = replay_suite(args, baseline, suite, "reference", second)
    report = {"schema": SCHEMA, "status": "calibration_observations_only",
              "baseline_manifest_sha256": sha256(Path(args.baseline) / "manifest.json"),
              "suite_sha256": sha256(args.suite), "provenance": provenance,
              "cases": {key: metrics(left[key], right[key]) for key in left},
              "thresholds": None, "review_status": "pending",
              "artifacts": {str(path.relative_to(output)): sha256(path) for path in output.rglob("*") if path.is_file()}}
    write_json(output / "calibration.json", report)
    print(f"CALIBRATION OBSERVED {output / 'calibration.json'}; criteria and audio review pending")


def validate_criteria(path, args, baseline):
    criteria = read_json(path)
    if criteria.get("schema") != SCHEMA or criteria.get("status") != "independently_reviewed" or not criteria.get("reviewer") or not criteria.get("reasoning"):
        raise ValueError("independently reviewed calibration criteria are required")
    report_path = Path(criteria["calibration_report"])
    if sha256(report_path) != criteria["calibration_report_sha256"]:
        raise ValueError("calibration report hash mismatch")
    report = read_json(report_path)
    if report.get("status") != "calibration_observations_only" or report.get("baseline_manifest_sha256") != sha256(Path(args.baseline) / "manifest.json") or report.get("suite_sha256") != sha256(args.suite) or set(report.get("cases", {})) != {case["id"] for case in baseline["cases"]}:
        raise ValueError("calibration observations are not bound to this corpus")
    for relative, digest in report["artifacts"].items():
        if sha256(report_path.parent / relative) != digest:
            raise ValueError("calibration raw artifact mismatch")
    # Candidate source may change; every oracle/runtime/protocol file stays fixed.
    current_files = source_binding()["files"]
    for name, digest in report["provenance"]["source"]["files"].items():
        if not name.endswith("/candidate.py") and current_files.get(name) != digest:
            raise ValueError(f"calibrated protected source changed: {name}")
    thresholds = criteria["thresholds"]
    if set(thresholds) != {"min_talker_top1", "min_predictor_top1", "max_waveform_rmse", "max_waveform_max_abs"}:
        raise ValueError("unknown or missing numerical criteria")
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in thresholds.values()):
        raise ValueError("numerical criteria must be finite")
    if not 0 < thresholds["min_talker_top1"] <= 1 or not 0 < thresholds["min_predictor_top1"] <= 1 or thresholds["max_waveform_rmse"] < 0 or thresholds["max_waveform_max_abs"] < 0:
        raise ValueError("invalid numerical criteria")
    if not all(meets(values, thresholds) for values in report["cases"].values()):
        raise ValueError("criteria do not admit the measured same-source A/A")
    return thresholds


def gate(args):
    authority = read_authority(args.authority_receipt, args.authority_sha256)
    baseline, suite = read_frozen(args)
    if not args.criteria or not args.candidate_outputs or not args.audio_review:
        raise ValueError("GATE BLOCKED: calibrated criteria, complete candidate outputs and observed full audio review are mandatory")
    if not args.criteria_sha256 or sha256(args.criteria) != args.criteria_sha256:
        raise ValueError("reviewed numerical criteria require their independent immutable digest pin")
    thresholds = validate_criteria(args.criteria, args, baseline)
    verify_collection(args.baseline)
    candidate_outputs = verify_collection(args.candidate_outputs)
    binding = source_binding()
    validate_authority(authority, baseline, args.baseline, args.suite, args.criteria, binding)
    if candidate_outputs["path"] != "candidate" or candidate_outputs["suite_sha256"] != baseline["suite_sha256"] or candidate_outputs["provenance"]["source"] != binding or len(candidate_outputs["cases"]) != 8:
        raise ValueError("candidate full outputs are not bound to this exact candidate")
    if [case["input"] for case in candidate_outputs["cases"]] != suite["cases"] or any(not case["ended_on_eos"] or case["clipped_samples"] or case["rms"] <= 0 for case in candidate_outputs["cases"]):
        raise ValueError("candidate natural completion/audio safety failed")
    verify_runtime_provenance(baseline["provenance"], candidate_outputs["provenance"])
    for original, candidate_case in zip(baseline["cases"], candidate_outputs["cases"]):
        if original["effective_talker_arguments"] != candidate_case["effective_talker_arguments"] or any(kwargs != original["effective_predictor_arguments"][0] for kwargs in original["effective_predictor_arguments"] + candidate_case["effective_predictor_arguments"]):
            raise ValueError(f"candidate changed effective generation policy: {original['id']}")
    validate_review(read_json(args.audio_review), baseline, candidate_outputs, args.baseline, args.candidate_outputs)
    # Canonical verification uses one pinned environment for faithful/control.
    # Keep separate exclusive receipts under its fixed root.
    output = Path(args.out) / ("negative-control" if args.negative_control else "faithful")
    output.mkdir(parents=True, exist_ok=False)
    left, provenance = replay_suite(args, baseline, suite, "reference", output)
    right, _ = replay_suite(args, baseline, suite, "candidate", output)
    faithful = {key: metrics(left[key], right[key]) for key in left}
    # Corrupt captured ACTUAL candidate outputs, then call the same judge.
    import numpy as np
    controls = {}
    for key in right:
        controls[key] = {}
        for stage in ("talker", "predictor", "waveform"):
            # Each independent control preserves the other two actual outputs.
            # A decoder conviction must never mask an insensitive token judge.
            broken = dict(right[key])
            if stage == "waveform":
                broken["waveform"] = np.zeros_like(right[key]["waveform"])
            else:
                label = f"{stage}_logits"
                broken[label] = [tensor.roll(1, -1) for tensor in right[key][label]]
            values = metrics(left[key], broken)
            stage_rejected = (values[f"{stage}_top1"] < thresholds[f"min_{stage}_top1"]
                              if stage != "waveform" else
                              (values["waveform_rmse"] > thresholds["max_waveform_rmse"]
                               or values["waveform_max_abs"] > thresholds["max_waveform_max_abs"]
                               or values["candidate_waveform_rms"] <= 0))
            controls[key][stage] = {"metrics": values, "stage_convicted": stage_rejected}
    convicted = all(control["stage_convicted"] for stages in controls.values() for control in stages.values())
    passed = all(meets(values, thresholds) for values in faithful.values())
    write_json(output / "gate.json", {"schema": SCHEMA, "provenance": provenance,
        "authority_sha256": args.authority_sha256,
        "criteria_sha256": sha256(args.criteria), "audio_review_sha256": sha256(args.audio_review),
        "baseline_manifest_sha256": sha256(Path(args.baseline) / "manifest.json"),
        "candidate_manifest_sha256": sha256(Path(args.candidate_outputs) / "manifest.json"),
        "faithful": faithful, "negative_control": controls, "control_convicted": convicted,
        "numerical_pass": passed, "artifacts": {str(path.relative_to(output)): sha256(path) for path in output.rglob("*") if path.is_file()}})
    if not convicted:
        raise ValueError("negative control was not convicted")
    if args.negative_control:
        print("CONTROL PASS")
    elif passed:
        print("GATE PASS")
    else:
        raise ValueError("numerical gate failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--baseline", default=os.environ.get("ENGINETAILOR_TTS_BASELINE"))
    parser.add_argument("--baseline-manifest-sha256", default=os.environ.get("ENGINETAILOR_TTS_BASELINE_MANIFEST_SHA256"))
    parser.add_argument("--criteria", default=os.environ.get("ENGINETAILOR_TTS_CRITERIA"))
    parser.add_argument("--criteria-sha256", default=os.environ.get("ENGINETAILOR_TTS_CRITERIA_SHA256"))
    parser.add_argument("--authority-receipt", default=os.environ.get("ENGINETAILOR_TTS_AUTHORITY_RECEIPT"))
    parser.add_argument("--authority-sha256", default=os.environ.get("ENGINETAILOR_TTS_AUTHORITY_SHA256"))
    parser.add_argument("--candidate-outputs", default=os.environ.get("ENGINETAILOR_TTS_CANDIDATE_OUTPUTS"))
    parser.add_argument("--audio-review", default=os.environ.get("ENGINETAILOR_TTS_AUDIO_REVIEW"))
    parser.add_argument("--out", default=os.environ.get("ENGINETAILOR_TTS_GATE_OUT"))
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    try:
        if not args.baseline or not args.out:
            raise ValueError("frozen --baseline and new --out are required")
        (calibration if args.calibrate else gate)(args)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.exit(2, f"GATE BLOCKED/FAIL: {error}\n")


if __name__ == "__main__":
    main()
