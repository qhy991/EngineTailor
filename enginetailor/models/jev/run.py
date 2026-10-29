"""Run, collect or time complete serial Jev image/text requests from local assets."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

from .contract import workload


def source_identity():
    root = Path(__file__).resolve().parents[3]
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root, text=True)
    if status:
        raise ValueError("collection requires a clean committed source checkout")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict", "collect", "bench"])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--arm", choices=["oracle", "stock", "candidate"], default="stock")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--split", choices=["gate", "timing"], default="gate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.command == "predict":
        if args.request is None:
            parser.error("predict requires --request")
        cases = [{"id": "request", "record": json.loads(args.request.read_text())}]
        binding = None
        commit = None
    else:
        if args.workload is None or args.output is None:
            parser.error("collect and bench require --workload and --output")
        if args.command == "bench" and (args.arm == "oracle" or args.repeats < 1):
            parser.error("bench requires a BF16 arm and positive repeats")
        commit = source_identity()
        cases, binding = workload(args.workload, args.split)
    if args.arm == "oracle":
        from .reference import Reference
        engine = Reference(args.model)
    else:
        from .engine import Engine
        engine = Engine(args.model)
    if binding is not None:
        binding["model"] = {key: engine.identity[key] for key in ("model", "revision", "files")}
    rows = []
    for case in cases:
        if args.command == "bench":
            engine.predict(case["record"])
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                row = engine.predict(case["record"])
                samples.append(1000 * (time.perf_counter() - start))
        else:
            row = engine.predict(case["record"])
        if "tokens" in case and (row["n_tokens"] != case["tokens"] or row["input_sha256"] != case["input_sha256"]):
            raise ValueError(f"actual request differs from workload preprocessing: {case['id']}")
        row["id"] = case["id"]
        if args.command == "bench":
            row.update(samples_ms=samples, median_ms=statistics.median(samples))
        rows.append(row)
    if args.command == "predict":
        print(json.dumps(rows[0], ensure_ascii=False, allow_nan=False))
        return
    if source_identity() != commit:
        raise ValueError("source changed during collection")
    receipt = {"schema": "enginetailor.jev.collection.v1", "arm": args.arm,
               "precision": engine.identity["precision"], "source_commit": commit,
               "binding": binding, "runtime": engine.identity, "host": platform.platform(), "cases": rows}
    if args.command == "bench":
        receipt.update(timing="complete request: image opening, hashing, preprocessing, forward, probability materialization and synchronization; model load excluded",
                       warmup_per_case=1, repeats=args.repeats, comparison="none; no speedup claim")
    write_new(args.output, receipt)
    print(json.dumps({"output": str(args.output), "cases": len(rows), "arm": args.arm}))


if __name__ == "__main__":
    main()
