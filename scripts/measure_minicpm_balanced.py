"""Prospective MiniCPM v2 collector: ten counterbalanced ABBA/BAAB quartets.

Owns the Metal lock. All forty immutable arms use the unchanged benchmark.
This tool records evidence; source admission also needs independent confirmation
and the existing numerical, semantic and source guards.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import measure_minicpm_pairs as trusted

PROTOCOL_ID = "minicpm-balanced-quartets-v2"
PROTOCOL_PATH = "campaigns/minicpm5-m4-agent-18h/measurement-review/TIMING-AMENDMENT-20261004.md"


def order():
    records = []
    for block in range(10):
        counts = {"A": 0, "B": 0}
        for position, arm in enumerate("ABBA" if block % 2 == 0 else "BAAB"):
            occurrence = counts[arm]
            counts[arm] += 1
            records.append((block, position, arm, occurrence))
    return records


def summarize(quartets, mode):
    if len(quartets) != 10:
        raise ValueError("exactly ten complete quartets are required")
    blocks = []
    for quartet in quartets:
        if set(quartet) != {"A", "B"} or any(len(quartet[arm]) != 2 for arm in "AB"):
            raise ValueError("every quartet requires two complete observations per role")
        ids = set(quartet["A"][0]["cases"])
        if not ids or any(set(arm["cases"]) != ids for role in "AB" for arm in quartet[role]):
            raise ValueError("case identities differ within a quartet")
        blocks.append({role: {
            "metric": trusted.geometric([arm["metric"] for arm in quartet[role]]),
            "cases": {key: trusted.geometric([arm["cases"][key] for arm in quartet[role]]) for key in ids},
        } for role in "AB"})
    result = trusted.summarize(blocks, mode)
    result.update(protocol_id=PROTOCOL_ID, statistical_unit="four-arm quartet",
                  arm_count=40, quartet_count=10,
                  interval_assumption="independent approximately normal quartet log-ratios; df=9",
                  ABBA_geometric_ratio=trusted.geometric(result["paired_ratios"][::2]),
                  BAAB_geometric_ratio=trusted.geometric(result["paired_ratios"][1::2]))
    return result


def run(args):
    baseline, candidate = trusted.pin(args.baseline), trusted.pin(args.candidate)
    if args.mode == "aa" and baseline != candidate:
        raise ValueError("A/A requires the same exact commit and candidate selection")
    if not math.isfinite(args.arm_timeout) or not 0 < args.arm_timeout <= 600:
        raise ValueError("arm timeout must be positive and at most600 seconds")
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("absolute deadline must include a timezone")
    end = deadline.timestamp()
    snapshot = args.snapshot.expanduser().resolve()
    if not (snapshot / "config.json").is_file():
        raise ValueError("snapshot must be an existing local checkpoint")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 2, "protocol_id": PROTOCOL_ID, "status": "failed",
               "mode": args.mode, "baseline": baseline, "candidate": candidate,
               "baseline_variant": "candidate", "candidate_variant": "candidate",
               "helper_sha256": trusted.sha(__file__),
               "original_helper_sha256": trusted.sha(trusted.__file__),
               "protocol_path": PROTOCOL_PATH,
               "protocol_sha256": trusted.sha(ROOT / PROTOCOL_PATH),
               "started_unix": time.time(), "deadline": args.deadline,
               "arm_timeout": args.arm_timeout, "arms": [], "cleanup_errors": []}
    trees, descriptor, handlers = {}, None, {}
    try:
        bindings_files = (*trusted.PROTECTED, PROTOCOL_PATH, "scripts/measure_minicpm_pairs.py", "scripts/measure_minicpm_balanced.py")
        protected = {path: trusted.sha(ROOT / path) for path in bindings_files}
        for path, digest in protected.items():
            blob = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(f"trusted measurement file is not committed unchanged: {path}")
        for arm, commit in (("A", baseline), ("B", candidate)):
            tree = output / ("source-" + arm)
            trusted.git("worktree", "add", "--detach", str(tree), commit)
            trees[arm] = tree
            if trusted.git("status", "--porcelain", cwd=tree) or any(trusted.sha(tree / p) != protected[p] for p in trusted.PROTECTED):
                raise ValueError("source checkout is dirty or modified the trusted benchmark/corpus")
        corpus = json.loads((ROOT / trusted.REFERENCE).read_text())
        categories = {case["id"]: case["category"] for case in corpus["cases"]}
        bindings = {"reference_sha256": protected[trusted.REFERENCE], "suite_sha256": protected[trusted.SUITE],
                    "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"]}
        receipt.update(bindings=bindings, protected_files=protected, snapshot=str(snapshot))
        lock = Path(os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "~/.cache/enginetailor/metal-measure.lock")).expanduser()
        lock.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)

        def interrupted(signum, _frame):
            raise InterruptedError(f"received signal {signum}")

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[sig] = signal.signal(sig, interrupted)
        while True:
            if time.time() >= end:
                raise TimeoutError("absolute deadline reached waiting for Metal lock")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        quartets = [{"A": [], "B": []} for _ in range(10)]
        for index, (block, position, arm, occurrence) in enumerate(order()):
            remaining = min(args.arm_timeout, end - time.time())
            if remaining <= 0:
                raise TimeoutError("absolute deadline reached before next arm")
            destination = output / f"{index:02d}-quartet{block:02d}-pos{position}-{arm}{occurrence}.json"
            command = [sys.executable, "-m", "enginetailor.models.minicpm.bench", "--snapshot", str(snapshot),
                       "--candidate-variant", "candidate", "--repeats", "1", "--output", str(destination)]
            record = {"index": index, "quartet": block, "position": position, "arm": arm,
                      "occurrence": occurrence, "command": command, "output_file": destination.name,
                      "source_commit": baseline if arm == "A" else candidate, "started_unix": time.time()}
            receipt["arms"].append(record)
            env = dict(os.environ, PYTHONPATH=str(trees[arm]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            trusted.bounded_arm(command, cwd=trees[arm], env=env, log=destination.with_suffix(".log"),
                                timeout=remaining, descriptor=descriptor)
            if trusted.git("rev-parse", "HEAD", cwd=trees[arm]) != record["source_commit"] or trusted.git("status", "--porcelain", cwd=trees[arm]):
                raise ValueError("measured source checkout changed during an arm")
            record.update(finished_unix=time.time(), output_sha256=trusted.sha(destination))
            quartets[block][arm].append(trusted.validate_arm(json.loads(destination.read_text()),
                commit=record["source_commit"], variant="candidate", bindings=bindings, categories=categories))
        receipt.update(status="completed", summary=summarize(quartets, args.mode))
    except BaseException as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if descriptor is not None:
            os.close(descriptor)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for tree in trees.values():
            try:
                trusted.git("worktree", "remove", str(tree))
            except subprocess.CalledProcessError as exc:
                receipt["cleanup_errors"].append(str(exc))
        receipt["finished_unix"] = time.time()
        receipt["artifacts"] = {p.name: trusted.sha(p) for p in output.iterdir() if p.is_file()}
        with (output / "receipt.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(receipt.get("summary", {"error": receipt.get("error")}), indent=2))
    key = "calibration_pass" if args.mode == "aa" else "gain_pass"
    return 0 if receipt["status"] == "completed" and receipt["summary"][key] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "mode"):
        parser.add_argument("--" + name, required=True, **({"choices": ("aa", "gain")} if name == "mode" else {}))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm-timeout", type=float, default=600)
    parser.add_argument("--deadline", required=True, help="absolute ISO-8601 timestamp with timezone")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
