"""Median-five complete-request benchmark; results alone do not admit source."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics

from .collect import write_case
from .contract import SCHEMA, add_runtime_args, geomean, read_suite, sha256, write_json
from .loader import load
from .reference import infer


def benchmark(args):
    suite = read_suite(args.suite)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tts, provenance = load(args)
    write_json(out / "protocol.json", {"schema": SCHEMA, "suite": suite,
        "suite_sha256": sha256(args.suite), "provenance": provenance,
        "path": args.path, "repeats": 5, "warmup_suite_repeats": args.warmup,
        "timing": "synchronized complete generate_custom_voice including codec; artifacts written after timer",
        "startup_and_compile": "load_seconds separate; no compilation enabled; warmup excluded"})
    for _ in range(args.warmup):
        for case in suite["cases"]:
            _, _, observed = infer(tts, case, suite["generation"], path=args.path)
            if int(observed["talker_sequence"][0, -1]) != 2150:
                raise ValueError("warmup reached a non-EOS stop")
    rows = {case["id"]: [] for case in suite["cases"]}
    for repeat in range(5):
        repeat_out = out / f"repeat-{repeat + 1}"
        repeat_out.mkdir()
        for case in suite["cases"]:
            wavs, rate, captured = infer(tts, case, suite["generation"], path=args.path)
            record = write_case(repeat_out / case["id"], case, wavs, rate, captured)
            if not record["ended_on_eos"] or record["clipped_samples"] or record["rms"] <= 0:
                raise ValueError("benchmark output incomplete, clipped or silent")
            rows[case["id"]].append(record)
            print(f"BENCH repeat={repeat + 1} case={case['id']} seconds={record['end_to_end_seconds']:.3f} frames={record['codec_frames']} duration={record['duration_seconds']:.3f}", flush=True)
    medians = {key: statistics.median(row["end_to_end_seconds"] for row in values) for key, values in rows.items()}
    report = {"schema": SCHEMA, "status": "measurement_only_audio_review_pending",
        "provenance": provenance, "suite_sha256": sha256(args.suite), "path": args.path,
        "metric": "geometric_mean_of_case_median5_text_to_waveform_seconds",
        "metric_value": geomean(list(medians.values())), "case_medians": medians,
        "samples": rows, "artifacts": {str(path.relative_to(out)): sha256(path) for path in out.rglob("*") if path.is_file()}}
    write_json(out / "benchmark.json", report)
    print(f"BENCH GEOMEAN seconds={report['metric_value']:.6f}; no quality or speedup claim")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--out", default=os.environ.get("ENGINETAILOR_TTS_BENCH_OUT"))
    parser.add_argument("--path", choices=["reference", "candidate"], default="candidate")
    parser.add_argument("--warmup", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    if not args.out:
        parser.error("a new --out or ENGINETAILOR_TTS_BENCH_OUT directory is required")
    benchmark(args)


if __name__ == "__main__":
    main()
