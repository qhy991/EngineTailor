"""Trusted real-trajectory MiniCPM5 gate; semantic review remains separate."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

from .contract import REFERENCE_PATH, ROOT, SUITE_PATH, sha256_file, validate_corpus


def score(cases, predictions):
    expected_ids = {case["id"] for case in cases}
    if len(expected_ids) != len(cases) or set(predictions) != expected_ids:
        raise ValueError("prediction must cover every reference case exactly once")
    rows = []
    languages = {lang: {"matched": 0, "total": 0} for lang in ("zh", "en")}
    for case in cases:
        expected = case["token_ids"]
        actual = predictions[case["id"]]
        if len(actual) != len(expected):
            raise ValueError("teacher-forced trajectory length mismatch")
        matched = sum(a == b for a, b in zip(actual, expected, strict=True))
        lang = languages[case["language"]]
        lang["matched"] += matched
        lang["total"] += len(expected)
        rows.append({"id": case["id"], "matched": matched, "total": len(expected),
                     "agreement": matched / len(expected),
                     "mismatch_steps": [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]})
    matched = sum(row["matched"] for row in rows)
    total = sum(row["total"] for row in rows)
    if not total or any(not row["total"] for row in languages.values()):
        raise ValueError("both language populations must be nonempty")
    for row in languages.values():
        row["agreement"] = row["matched"] / row["total"]
    passed = matched * 100 >= total * 98 and all(
        row["matched"] * 100 >= row["total"] * 98 for row in languages.values())
    return {"passed": passed, "matched": matched, "total": total,
            "agreement": matched / total, "languages": languages, "cases": rows}


def collect_teacher_forced(engine, cases, *, corrupt=False):
    predictions = {}
    timings = []
    for case in cases:
        started = time.perf_counter()
        session = engine.new_session()
        actual = [session.prefill_top1(case["prompt_token_ids"])]
        # Always consume original reference tokens, never candidate predictions.
        for original_token in case["token_ids"][:-1]:
            actual.append(session.decode_top1(original_token))
        engine.synchronize()
        if corrupt:
            actual = [(token + 1) % 130560 for token in actual]
        predictions[case["id"]] = actual
        elapsed = (time.perf_counter() - started) * 1000
        timings.append({"id": case["id"], "latency_ms": elapsed,
                        "tokens": len(actual), "ms_per_token": elapsed / len(actual)})
        del session
        print(json.dumps({"case": case["id"], "tokens": len(actual),
                          "latency_ms": elapsed}), flush=True)
    return predictions, timings


def run(snapshot, *, variant="candidate", corrupt=False):
    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, snapshot)
    from .engine import Engine
    engine = Engine(snapshot, variant=variant)
    try:
        predictions, timings = collect_teacher_forced(engine, corpus["cases"], corrupt=corrupt)
    finally:
        engine.close()
    result = score(corpus["cases"], predictions)
    # Exercise the same scorer on deliberately damaged outputs on every faithful run.
    negative = score(corpus["cases"], {c["id"]: [(t + 1) % 130560 for t in c["token_ids"]]
                                               for c in corpus["cases"]})
    result.update({"schema_version": 1, "variant": variant, "corrupt": corrupt,
                   "reference_sha256": sha256_file(REFERENCE_PATH),
                   "suite_sha256": corpus["suite_sha256"],
                   "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"],
                   "negative_control_rejected": not negative["passed"],
                   "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "timings": timings,
                   "timing_samples_ms_per_token": [t["ms_per_token"] for t in timings]})
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    passed = not result["passed"] if corrupt else result["passed"] and not negative["passed"]
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if passed else " FAIL"), flush=True)
    return result, 0 if passed else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--candidate-variant", choices=("public", "candidate"), default="candidate")
    parser.add_argument("--negative-control", "--corrupt", dest="corrupt", action="store_true")
    args = parser.parse_args()
    if not args.snapshot:
        parser.error("--snapshot or ENGINETAILOR_MODEL_DIR is required")
    _, code = run(args.snapshot, variant=args.candidate_variant, corrupt=args.corrupt)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
