"""Trusted input, provenance and artifact rules for this one TTS target."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import wave

SCHEMA = "enginetailor.qwen3_tts.v1"
AUTHORITY_SCHEMA = "enginetailor.qwen3_tts.authority.v1"
POLICY = "Full observed audio pairs; frozen originals; separate Talker and predictor teacher replay; identical-input codec decode; independently calibrated numeric criteria; independently convicted Talker, predictor and waveform corruption controls; no unobserved quality claim."
POLICY_SHA256 = hashlib.sha256(POLICY.encode()).hexdigest()
SUITE = Path(__file__).with_name("testdata") / "utterances.json"
GENERATION = {
    "non_streaming_mode": True, "max_new_tokens": 512,
    "do_sample": True, "top_k": 50, "top_p": 1.0,
    "temperature": 0.9, "repetition_penalty": 1.05,
    "subtalker_dosample": True, "subtalker_top_k": 50,
    "subtalker_top_p": 1.0, "subtalker_temperature": 0.9,
    "eos_token_id": 2150,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    # Exclusive creation makes originals and receipts write-once.
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_suite(path=SUITE):
    suite = read_json(path)
    if suite.get("schema") != SCHEMA or suite.get("generation") != GENERATION:
        raise ValueError("suite generation settings differ from the trusted protocol")
    cases = suite.get("cases", [])
    if len(cases) != 8 or len({case["id"] for case in cases}) != 8:
        raise ValueError("the workload requires eight distinct real utterances")
    if [case["language"] for case in cases].count("Chinese") != 4 or [case["language"] for case in cases].count("English") != 4:
        raise ValueError("the workload requires four Chinese and four English utterances")
    for index, case in enumerate(cases):
        if case["speaker"] != "Vivian" or case["seed"] != 42 + index or not case["text"].strip():
            raise ValueError("speaker, seed or real text violates the pinned workload")
        if not isinstance(case["instruct"], str):
            raise ValueError("every case needs an explicit instruction string")
    return suite


def source_binding():
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    # TASK/RESULT and measurement outputs are ordinary worker artifacts. Only
    # the runtime/protocol/test source in this bounded closure must be clean.
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--",
        "enginetailor/models/qwen3_tts", "tests/test_qwen3_tts_bootstrap.py"], cwd=repo, text=True).splitlines()
    files = {str(path.relative_to(repo)): sha256(path) for path in sorted(Path(__file__).parent.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
    return {"commit": commit, "dirty": dirty, "files": files}


def verify_files(root, manifest, *, checkpoint=False):
    root = Path(root).resolve()
    entries = manifest["files"]
    expected = {entry["path"]: entry for entry in entries}
    if checkpoint:
        # The owner projection maps the original pristine config to config.json.
        config_source = manifest.get("execution_config_source", "config.json")
        expected["config.json"] = expected[config_source]
        expected.pop("config.json.pristine", None)
    else:
        actual = {str(path.relative_to(root)) for path in (root / "qwen_tts").rglob("*")
                  if path.is_file() and path.suffix in {".py", ".so", ".dylib"}}
        if not actual or not actual.issubset(expected) or "LICENSE" not in expected:
            raise ValueError("upstream manifest must cover every imported Python file and LICENSE")
    for relative, entry in expected.items():
        path = root / relative
        if not path.is_file() or sha256(path) != entry["sha256"] or path.stat().st_size != entry["size"]:
            raise ValueError(f"content pin mismatch: {path}")
    # Unmanifested checkpoint payloads could be consumed by HF loading.
    if checkpoint:
        payloads = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and path.suffix in {".json", ".txt", ".safetensors", ".bin", ".model"}}
        if payloads - set(expected):
            raise ValueError(f"unmanifested checkpoint files: {sorted(payloads - set(expected))}")


def add_runtime_args(parser):
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_TTS_SNAPSHOT"))
    parser.add_argument("--upstream", default=os.environ.get("ENGINETAILOR_TTS_UPSTREAM"))
    parser.add_argument("--checkpoint-manifest", default=os.environ.get("ENGINETAILOR_TTS_CHECKPOINT_MANIFEST"))
    parser.add_argument("--upstream-manifest", default=os.environ.get("ENGINETAILOR_TTS_UPSTREAM_MANIFEST"))
    parser.add_argument("--environment-manifest", default=os.environ.get("ENGINETAILOR_TTS_ENVIRONMENT_MANIFEST"))
    parser.add_argument("--environment-manifest-sha256", default=os.environ.get("ENGINETAILOR_TTS_ENVIRONMENT_MANIFEST_SHA256"))
    parser.add_argument("--suite", default=os.environ.get("ENGINETAILOR_TTS_SUITE", str(SUITE)))


def require_runtime_args(args):
    for name in ("snapshot", "upstream", "checkpoint_manifest", "upstream_manifest", "environment_manifest"):
        value = getattr(args, name)
        if not value or not Path(value).exists():
            raise ValueError(f"explicit existing --{name.replace('_', '-')} is required")
    read_suite(args.suite)
    if not args.environment_manifest_sha256 or sha256(args.environment_manifest) != args.environment_manifest_sha256:
        raise ValueError("the installed runtime environment manifest needs its independent SHA256 pin")


def geomean(values):
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("latencies must be finite and positive")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def verify_artifacts(directory):
    directory = Path(directory)
    record = read_json(directory / "manifest.json")
    if record.get("schema") != SCHEMA or record.get("status") not in {"collected", "frozen"}:
        raise ValueError("collection is incomplete or has an unknown schema")
    for relative, digest in record["artifacts"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts or sha256(directory / relative) != digest:
            raise ValueError(f"artifact binding failed: {relative}")
    return record


def verify_runtime_provenance(original, other):
    for key in ("checkpoint_manifest_sha256", "upstream_manifest_sha256", "versions",
                "environment_manifest_sha256", "device", "precision", "attention", "effective_generation_configs"):
        if other[key] != original[key]:
            raise ValueError(f"full-output runtime provenance differs from frozen originals: {key}")


def verify_collection(directory):
    """Recompute output metadata; a manifest's self-reported stats are evidence."""
    import numpy as np
    import torch
    directory = Path(directory)
    record = verify_artifacts(directory)
    expected = {"protocol.json"}
    for case in record["cases"]:
        expected.update(f"{case['id']}/{name}" for name in (
            "waveform.float32.npy", "codec.int64.npy", "trajectory.pt", "audio.wav", "case.json"))
        if read_json(directory / case["id"] / "case.json") != case:
            raise ValueError("case metadata differs from the artifact")
        waveform = np.load(directory / case["id"] / "waveform.float32.npy", allow_pickle=False)
        codes = np.load(directory / case["id"] / "codec.int64.npy", allow_pickle=False)
        trajectory = torch.load(directory / case["id"] / "trajectory.pt", map_location="cpu", weights_only=True)
        if waveform.dtype != np.float32 or waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("invalid full float waveform")
        peak = float(np.abs(waveform).max())
        rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
        if case["samples"] != waveform.size or case["duration_seconds"] != waveform.size / case["sample_rate"] or case["peak"] != peak or case["rms"] != rms or case["clipped_samples"] != int((np.abs(waveform) >= 1).sum()):
            raise ValueError("waveform metadata does not describe actual output")
        if codes.dtype != np.int64 or codes.shape != (case["codec_frames"], 16) or not np.array_equal(codes, trajectory["codec_inputs"][0]["audio_codes"].numpy()):
            raise ValueError("codec artifact/trajectory identity mismatch")
        sequence = trajectory["talker_sequence"]
        if sequence.shape != (1, case["generated_tokens"]) or int(sequence[0, -1]) != case["last_token"] or case["ended_on_eos"] != (int(sequence[0, -1]) == 2150):
            raise ValueError("finish reason does not match actual trajectory")
        if case["codec_frames"] != case["generated_tokens"] - 1 or not np.array_equal(sequence[0, :-1].numpy(), codes[:, 0]):
            raise ValueError("Talker prefix does not match full first-codebook frames")
        predictors = trajectory["predictor_sequences"]
        if len(predictors) != len(codes) or any(tensor.shape != (1, 15) for tensor in predictors) or not np.array_equal(np.concatenate([tensor.numpy() for tensor in predictors]), codes[:, 1:]):
            raise ValueError("predictor trajectories do not match the fifteen remaining codebooks")
        if len(case["effective_predictor_arguments"]) != len(predictors):
            raise ValueError("predictor settings do not cover every frame")
        with wave.open(str(directory / case["id"] / "audio.wav"), "rb") as stream:
            if stream.getnchannels() != 1 or stream.getsampwidth() != 2 or stream.getframerate() != case["sample_rate"] or stream.getnframes() != waveform.size:
                raise ValueError("listening WAV metadata differs from full float waveform")
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        if not np.array_equal(pcm, (np.clip(waveform, -1, 1) * 32767).astype("<i2")):
            raise ValueError("listening PCM does not represent the numerical waveform")
    if set(record["artifacts"]) != expected:
        raise ValueError("collection must bind every full output artifact exactly")
    protocol = read_json(directory / "protocol.json")
    if protocol["provenance"] != record["provenance"] or protocol["suite_sha256"] != record["suite_sha256"] or protocol["path"] != record["path"]:
        raise ValueError("pre-generation protocol and output provenance mismatch")
    return record


def read_authority(path, digest):
    if not path or not digest or sha256(path) != digest:
        raise ValueError("compiled task must pin the exact independent authority receipt bytes")
    receipt = read_json(path)
    if receipt.get("schema") != AUTHORITY_SCHEMA or receipt.get("status") != "independently_reviewed" or not receipt.get("reviewer") or not receipt.get("evidence") or receipt.get("policy_sha256") != POLICY_SHA256:
        raise ValueError("unreviewed or policy-drifted TTS authority")
    return receipt


def validate_authority(receipt, baseline, baseline_dir, suite_path, criteria_path, binding):
    if receipt.get("baseline_manifest_sha256") != sha256(Path(baseline_dir) / "manifest.json") or receipt.get("suite_sha256") != sha256(suite_path) or receipt.get("criteria_sha256") != sha256(criteria_path):
        raise ValueError("authority corpus/suite/criteria binding differs from compiled task")
    if receipt.get("reference_commit") != baseline["provenance"]["source"]["commit"]:
        raise ValueError("authority original source commit mismatch")
    verify_runtime_provenance(baseline["provenance"], receipt["runtime_provenance"])
    expected = receipt["protected_source_files"]
    current = {key: value for key, value in binding["files"].items() if not key.endswith("/candidate.py")}
    if expected != current:
        raise ValueError("authority protected source closure differs from this candidate")
    criteria = read_json(criteria_path)
    if receipt.get("calibration_report_sha256") != criteria["calibration_report_sha256"] or sha256(criteria["calibration_report"]) != receipt["calibration_report_sha256"]:
        raise ValueError("authority calibration binding mismatch")
